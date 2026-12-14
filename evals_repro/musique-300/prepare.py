"""Reproduce the 300-question MuSiQue cohort and align its labels to the index."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download


def load_rows(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def paragraphs(path):
    for row in load_rows(path):
        for para in row["paragraphs"]:
            title = " ".join(para["title"].split())
            text = " ".join(para["paragraph_text"].split())
            full_text = f"{title}. {text}" if title and text else title or text
            if full_text:
                yield (row["id"], para["is_supporting"],
                       {"id": f"{row['id']}::para_{para['idx']}", "title": title, "text": text,
                        "embedding_text": full_text})


def partition(rows, stride, rank):
    return (row for i, row in enumerate(rows) if i % stride == rank)


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare(settings, source_paths, output):
    dev = source_paths["validation"]
    train = source_paths["train"]
    questions = {row["id"]: " ".join(row["question"].split()) for row in load_rows(dev)}
    cohort = [
        qid for topology, size in settings["topology_counts"].items()
        for qid in sorted(q for q in questions if q.startswith(f"{topology}__"))[:size]
    ]
    if len(cohort) != sum(settings["topology_counts"].values()):
        raise ValueError("The validation cohort is incomplete")
    cohort_set = set(cohort)
    canonical = {}
    qrels = defaultdict(set)

    def collect(records):
        for qid, supporting, row in records:
            key = hashlib.sha1(row["embedding_text"].encode()).digest()
            if key not in canonical:
                canonical[key] = row["id"]
                yield row
            if qid in cohort_set and supporting:
                qrels[qid].add(canonical[key])

    def corpus():
        yield from collect(paragraphs(dev))
        stride = settings["train_row_stride"]
        for rank in range(stride):
            yield from collect(partition(paragraphs(train), stride, rank))

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp)
        write_jsonl(stage / "papers.jsonl", corpus())
        digest = hashlib.sha256("\n".join(canonical.values()).encode()).hexdigest()
        if len(canonical) != settings["expected_corpus_rows"] or digest != settings["expected_corpus_id_sha256"]:
            raise ValueError(f"Corpus row IDs do not match the release recipe: {digest}")
        if set(qrels) != cohort_set or sum(map(len, qrels.values())) != settings["expected_qrel_pairs"]:
            raise ValueError("The rewritten MuSiQue qrels are incomplete")
        write_jsonl(stage / "questions.jsonl", ({"id": qid, "question": questions[qid]} for qid in cohort))
        write_jsonl(stage / "qrels.jsonl", (
            {"id": qid, "document_ids": sorted(qrels[qid]), "coverage": "complete",
             "subset": qid.split("__", 1)[0]} for qid in cohort
        ))
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out already exists")
    settings = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
    source = settings["source"]
    paths = {split: Path(hf_hub_download(source["repo"], source[split], repo_type="dataset",
                                        revision=source["revision"])) for split in ("validation", "train")}
    prepare(settings, paths, args.out)


if __name__ == "__main__":
    main()
