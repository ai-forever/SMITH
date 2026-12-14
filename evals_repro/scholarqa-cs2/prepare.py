"""Reproduce the reviewed ScholarQA-CS2 legacy-dev pilot inputs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen


HERE = Path(__file__).resolve().parent


def checked_bytes(path, expected):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return payload


def release_bytes(config, source_file):
    if source_file is not None:
        return checked_bytes(source_file, config["sha256"])
    with urlopen(config["url"], timeout=60) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != config["sha256"]:
        raise ValueError("ScholarQA source SHA-256 mismatch")
    return payload


def prepare(output, shared_papers, source_file=None):
    if output.exists():
        raise FileExistsError(output)
    config = json.loads((HERE / "config.json").read_bytes())
    original = json.loads(release_bytes(config["questions_source"], source_file))
    selected = set(config["case_ids"])
    questions = [
        {"id": row["case_id"], "question": row["initial_prompt"]}
        for row in original
        if row["case_id"] in selected
    ]
    if [row["id"] for row in questions] != config["case_ids"]:
        raise ValueError("Legacy release did not reproduce the fixed question cohort")

    with shared_papers.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != config["corpus"]["papers_sha256"]:
        raise ValueError("Expected the pinned DeepScholar-Bench arXiv papers.jsonl")
    facts = checked_bytes(HERE / "facts.jsonl", config["fact_key_sha256"])

    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix=".scholarqa-", dir=output.parent) as temp:
        stage = Path(temp) / "prepared"
        stage.mkdir()
        with (stage / "questions.jsonl").open("w", encoding="utf-8") as handle:
            for question in questions:
                handle.write(json.dumps(question, ensure_ascii=False) + "\n")
        (stage / "facts.jsonl").write_bytes(facts)
        try:
            os.link(shared_papers, stage / "papers.jsonl")
        except OSError:
            shutil.copyfile(shared_papers, stage / "papers.jsonl")
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-papers", type=Path, required=True, help="Prepared DeepScholar-Bench papers.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--legacy-source", type=Path, help="Offline copy of the exact public legacy release")
    args = parser.parse_args()
    prepare(args.output, args.shared_papers.resolve(), args.legacy_source)


if __name__ == "__main__":
    main()
