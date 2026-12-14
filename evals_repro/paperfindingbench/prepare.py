"""Rebuild the screened PaperFindingBench bundle from pinned Hugging Face releases."""

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


COLUMNS = ["corpusid", "title", "abstract", "year", "publication_date", "authors",
           "venue", "journal_name", "fields_of_study", "external_ids"]


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def pinned_path(source, entry, local=None, *, gated=False):
    if local is None:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(repo_id=source["repo"], repo_type="dataset",
                                    filename=entry["path"], revision=source["revision"],
                                    token=True if gated else None))
    else:
        path = local
    if ("bytes" in entry and path.stat().st_size != entry["bytes"]) or digest(path) != entry["sha256"]:
        raise ValueError(f"Pinned source changed: {entry['path']}")
    return path


def encode(row):
    return json.dumps(row, ensure_ascii=False) + "\n"


def corpus_rows(source, files, screen):
    cutoff = dt.date.fromisoformat(source["publication_date_cutoff_exclusive"])
    venue_match = re.compile(screen["venue_pattern"], re.I)
    topic_match = re.compile(screen["topic_pattern"], re.I)
    excluded = re.compile(screen["excluded_pattern"], re.I)
    fields_allowed = set(screen["fields"])
    previous_id = 0
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=COLUMNS):
            identifiers = batch.column("corpusid").to_numpy()
            if identifiers[0] <= previous_id or np.any(identifiers[1:] <= identifiers[:-1]):
                raise ValueError(f"Pinned CorpusIDs are not globally increasing at {path.name}")
            previous_id = int(identifiers[-1])
            fields = batch.column("fields_of_study")
            matches = pc.equal(pc.list_flatten(fields), screen["required_field"])
            rows_to_keep = pc.filter(pc.list_parent_indices(fields), matches).to_numpy()
            keep = np.zeros(batch.num_rows, dtype=np.bool_)
            keep[rows_to_keep] = True
            for row in batch.filter(pa.array(keep)).to_pylist():
                fields = set(row["fields_of_study"])
                venue = row.get("venue") or row.get("journal_name") or ""
                ids = row.get("external_ids") or {}
                date, year = row.get("publication_date"), row.get("year")
                if fields - fields_allowed or not (venue_match.search(venue) or ids.get("arxiv")):
                    continue
                if date:
                    try:
                        if dt.date.fromisoformat(date) >= cutoff:
                            continue
                    except ValueError:
                        continue
                elif year is None or not 1800 <= year < cutoff.year:
                    continue
                title = " ".join((row.get("title") or "").split())
                abstract = " ".join((row.get("abstract") or "").split())
                if (not title or not abstract or not topic_match.search(f"{title} {abstract}")
                        or excluded.search(f"{title} {venue} {abstract}")):
                    continue
                authors = [author["name"] for author in row.get("authors") or [] if author.get("name")]
                yield {"id": str(row["corpusid"]), "title": title,
                       "text": "\n".join((f"Authors: {', '.join(authors[:25])}",
                                          f"Published: {date or year}", f"Venue: {venue}",
                                          f"Abstract: {abstract}")),
                       "metadata": {"authors": authors, "venue": venue, "year": year,
                                    "publication_date": date, "arxiv": ids.get("arxiv"),
                                    "doi": ids.get("doi"), "fields_of_study": sorted(fields)}}
        print(f"Read {path.name}", flush=True)


def corpus_id(value):
    match = re.fullmatch(r"(?:CorpusId:\s*)?([0-9]+)", str(value).strip(), re.I)
    if not match:
        raise ValueError("Invalid Semantic Scholar CorpusID in pinned qrels")
    return match[1]


def question_rows(source, task_path):
    raw = json.loads(task_path.read_bytes())
    if len(raw) != source["source_count"]:
        raise ValueError("Unexpected official test split size")
    keys = ("relevance_criteria", "venue_must_be_one_of", "author_must_be_one_of", "year_must_be_in_range")
    for position in source["screened_test_row_positions_zero_based"]:
        item = raw[position]
        query_id = item["input"]["query_id"]
        subset = query_id.partition("_")[0]
        question = {"id": query_id, "question": item["input"]["query"].strip(), "subset": subset}
        criteria = item["scorer_criteria"]
        if subset == "semantic":
            question["reference"] = {key: criteria[key] for key in keys if criteria.get(key) is not None}
        papers = criteria.get("known_to_be_good") if subset == "semantic" else criteria["corpus_ids"]
        qrel = ({"id": query_id, "document_ids": list(dict.fromkeys(map(corpus_id, papers))),
                 "coverage": "partial" if subset == "semantic" else "complete"} if papers else None)
        yield question, qrel


def prepare(config, output, benchmark_source, corpus_source):
    if output.exists():
        raise FileExistsError(output)
    benchmark, corpus = config["benchmark"], config["corpus"]
    task_path = pinned_path(benchmark, benchmark, benchmark_source, gated=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp)
        files = (pinned_path(corpus, f, corpus_source / Path(f["path"]).name if corpus_source else None)
                 for f in corpus["files"])
        with (stage / "papers.jsonl").open("w", encoding="utf-8") as handle:
            for row in corpus_rows(corpus, files, config["screen"]):
                handle.write(encode(row))
        with (stage / "questions.jsonl").open("w", encoding="utf-8") as questions, (
            stage / "qrels.jsonl"
        ).open("w", encoding="utf-8") as qrels:
            for question, qrel in question_rows(benchmark, task_path):
                questions.write(encode(question))
                if qrel is not None:
                    qrels.write(encode(qrel))
        for name, sha256 in config["output_sha256"].items():
            if digest(stage / name) != sha256:
                raise ValueError(f"Prepared {name} differs from the frozen experiment")
        manifest = {"dataset": config["dataset"], "variant": config["variant"],
                    "expected": config["expected"], "sha256": config["output_sha256"]}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark-source", type=Path, help="Authorized local AstaBench task file")
    parser.add_argument("--corpus-source", type=Path, help="Local directory with pinned Parquet shards")
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
    prepare(config, args.output, args.benchmark_source, args.corpus_source)


if __name__ == "__main__":
    main()
