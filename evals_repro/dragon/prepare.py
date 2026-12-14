"""Reproduce the 100-query DRAGON 1.15.0 retrieval cohort."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory


CONFIG = Path(__file__).with_name("config.json")


def load_table(source, filename, local_dir):
    import pyarrow.parquet as pq

    repo = source["repo"]
    if local_dir is None:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(repo, filename, repo_type="dataset", revision=source["revision"]))
    else:
        path = local_dir / f"{repo.split('/')[-1]}.parquet"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != source["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {repo}")
    return pq.read_table(path).to_pylist()


def text_ids(value):
    if isinstance(value, (tuple, list)):
        for part in value:
            yield from text_ids(part)
    else:
        yield int(value)


def prepare(output, local_dir):
    if output.exists():
        raise FileExistsError(output)
    config = json.loads(CONFIG.read_bytes())
    sources = {
        name: load_table(source, config["parquet"], local_dir)
        for name, source in config["sources"].items()
    }
    texts = {int(row["id"]): row["text"].strip() for row in sources["public-texts"]}
    mapping = {int(row["id"]): int(row["public_id"]) for row in sources["private-texts"]}
    if (len(texts) != config["corpus_size"] or len(mapping) != len(texts)
            or set(texts) != set(mapping.values())
            or any(texts[int(row["public_id"])] != row["text"].strip() for row in sources["private-texts"])):
        raise ValueError("Public and private DRAGON texts do not match")

    public_questions = {str(int(row["id"])): row["question"].strip() for row in sources["public-questions"]}
    cohort = set(config["query_ids"])
    questions, qrels = {}, {}
    for row in sources["private-qa"]:
        query_id = str(int(row["public_id"]))
        if query_id not in cohort:
            continue
        if query_id in questions or public_questions[query_id] != row["question"].strip():
            raise ValueError(f"Unmatched DRAGON question {query_id}")
        questions[query_id] = {"id": query_id, "question": public_questions[query_id]}
        gold = sorted({mapping[gold_id] for gold_id in text_ids(ast.literal_eval(row["text_ids"]))})
        if not gold:
            raise ValueError(f"DRAGON question has no gold texts: {query_id}")
        qrels[query_id] = {"id": query_id, "document_ids": list(map(str, gold)), "coverage": "complete"}
    if set(questions) != cohort:
        raise ValueError("The fixed DRAGON cohort does not match the release")
    papers = ({"id": str(paper_id), "title": "", "text": text} for paper_id, text in sorted(texts.items()))
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix=".dragon-", dir=output.parent) as temp:
        stage = Path(temp) / "prepared"
        stage.mkdir()
        artifacts = {
            "papers": papers,
            "questions": (questions[key] for key in config["query_ids"]),
            "qrels": (qrels[key] for key in config["query_ids"]),
        }
        for name, rows in artifacts.items():
            with (stage / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for the three JSONL files")
    parser.add_argument("--source-dir", type=Path, help="Offline four-file snapshot, with Hub repo names as stems")
    args = parser.parse_args()
    prepare(args.out, args.source_dir)


if __name__ == "__main__":
    main()
