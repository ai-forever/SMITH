"""Build an exact inner-product FAISS index from a prepared JSONL corpus."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unicodedata


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def passages(rows, tokenizer, settings):
    seen = set()
    for row in rows:
        doc_id = row.get("id", row.get("paper_id"))
        if not isinstance(doc_id, str) or not doc_id or doc_id in seen:
            raise ValueError(f"Missing or duplicate document ID: {doc_id!r}")
        seen.add(doc_id)
        title, text = row.get("title", ""), row["text"]
        parent_id = row.get("parent_id", doc_id)
        if settings["passage_mode"] == "rows":
            yield {"id": doc_id, "paper_id": parent_id, "title": title, "text": text}, row.get("embedding_text", text)
            continue
        if settings["passage_mode"] != "science":
            raise ValueError(f"Unknown passage mode: {settings['passage_mode']}")
        title = " ".join(title.split()).replace('"', "'")
        title_tokens = len(tokenizer(title, add_special_tokens=False)["input_ids"])
        budget = settings["max_tokens"] - title_tokens - 8
        overlap = settings["overlap_tokens"]
        if budget <= overlap or overlap < 0:
            raise ValueError(f"Invalid chunk budget for {doc_id}")
        spans = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)["offset_mapping"]
        for start in range(0, len(spans), budget - overlap):
            end = min(start + budget, len(spans))
            body = text[spans[start][0]:spans[end - 1][1]].strip()
            contents = f'"{title}"\n{body}'
            yield {"paper_id": parent_id, "title": title, "text": body, "contents": contents}, " ".join(contents.split())
            if end == len(spans):
                break


def build_index(config, corpus, output, batch_size, device):
    import faiss
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    settings = json.loads(config.read_text(encoding="utf-8"))["index"]
    if settings.get("released_vectors"):
        raise ValueError("This configuration uses published vectors. Follow its README.")
    source = {"revision": settings["revision"]}
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    if settings.get("backend") == "sentence_transformers":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(settings["model"], device=device, **source)
        model.max_seq_length = settings["max_tokens"]
        dtype = next(model.parameters()).dtype
        tokenizer = model.tokenizer

        def encode_batch(texts):
            return model.encode(texts, batch_size=len(texts), normalize_embeddings=True,
                                show_progress_bar=False)
    else:
        tokenizer = AutoTokenizer.from_pretrained(settings["model"], padding_side="left", **source)
        model = AutoModel.from_pretrained(settings["model"], dtype=dtype, **source).eval().to(device)

        def encode_batch(texts):
            inputs = tokenizer(texts, padding=True, truncation=True, max_length=settings["max_tokens"],
                               return_tensors="pt").to(device)
            with torch.inference_mode():
                hidden = model(**inputs).last_hidden_state
                return torch.nn.functional.normalize(hidden[:, -1], p=2, dim=-1).float().cpu().numpy()

    def encode(texts):
        texts = [unicodedata.normalize("NFC", text).strip() for text in texts]
        return encode_batch(texts)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp)
        index, batch, count = None, [], 0

        def add(texts, index):
            vectors = np.ascontiguousarray(encode(texts), dtype=np.float32)
            if (vectors.ndim != 2 or vectors.shape[0] != len(texts)
                    or vectors.shape[1] != settings.get("dimension", vectors.shape[1])
                    or not np.isfinite(vectors).all()):
                raise ValueError(f"Invalid vectors at batch ending on row {count}")
            if index is None:
                index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
            return index

        with (stage / "passages.jsonl").open("w", encoding="utf-8") as file:
            for row, text in passages(read_jsonl(corpus), tokenizer, settings):
                row.setdefault("id", f"passage_{count}")
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
                batch.append(text)
                count += 1
                if len(batch) == batch_size:
                    index = add(batch, index)
                    batch.clear()
            if batch:
                index = add(batch, index)
        if not count:
            raise ValueError("Empty corpus")
        faiss.write_index(index, str(stage / "index.faiss"))
        with corpus.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        manifest = {"rows": index.ntotal, "dimension": index.d, "corpus_sha256": digest,
                    "dtype": str(dtype), "index": settings}
        (stage / "index.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.output.exists():
        parser.error("output already exists")
    build_index(args.config, args.corpus, args.output, args.batch_size, args.device)


if __name__ == "__main__":
    main()
