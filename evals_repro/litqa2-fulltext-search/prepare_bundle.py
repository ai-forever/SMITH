"""Reconstruct the frozen LitQA2 questions, full-text panel and qrels."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from prepare_questions import prepare

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--workers", default=8, type=int)
    parser.add_argument("--asta-source", type=Path, help="Cached pinned AstaBench task source")
    parser.add_argument("--lab-source", type=Path, help="Cached pinned LAB-Bench question parquet")
    args = parser.parse_args()
    if args.bundle.exists():
        raise FileExistsError(args.bundle)
    args.cache.mkdir(parents=True, exist_ok=True)
    metadata_path = HERE / "accepted_metadata.json"
    records = args.cache / "records"
    subprocess.run(
        [sys.executable, str(HERE / "fetch_pmc.py"), str(metadata_path), str(records),
         "--workers", str(args.workers)],
        check=True,
    )
    paper_path = args.cache / "papers.jsonl"
    recovered = json.loads(metadata_path.read_text(encoding="utf-8"))
    with paper_path.open("w", encoding="utf-8") as output:
        for pmcid in sorted(recovered):
            row = json.loads((records / f"{pmcid}.json").read_text(encoding="utf-8"))
            if row.get("id") != pmcid:
                raise RuntimeError(f"Unable to reconstruct frozen paper {pmcid}")
            output.write(json.dumps(row, ensure_ascii=False) + "\n")

    args.papers = paper_path
    args.review_manifest = HERE / "review.json"
    args.split = "test"
    args.bundle.parent.mkdir(parents=True, exist_ok=True)
    digests = json.loads((HERE / "sha256.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(dir=args.bundle.parent) as temp:
        args.output = Path(temp) / "bundle"
        prepare(args)
        for name, expected in digests.items():
            with (args.output / name).open("rb") as handle:
                actual = hashlib.file_digest(handle, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"{name} did not match the recorded bundle SHA-256")
        args.output.rename(args.bundle)



if __name__ == "__main__":
    main()
