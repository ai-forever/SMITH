"""Reproduce the screened DeepScholar-Bench arXiv bundle."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime
from email.utils import parsedate_to_datetime
import hashlib
import json
from pathlib import Path
import re
import tempfile


CONFIG = Path(__file__).with_name("config.json")
ARXIV_ID = re.compile(r"(?:[\w.-]+/\d{7}|\d{4}\.\d{4,5})(?:v\d+)?")


def canonical_id(raw_id):
    value = raw_id.strip().removeprefix("arXiv:")
    value = re.split(r"arxiv\.org/(?:abs|pdf|html)/", value, maxsplit=1)[-1].removesuffix(".pdf")
    if not ARXIV_ID.fullmatch(value):
        raise ValueError(f"Unrecognized arXiv ID: {raw_id!r}")
    return "arxiv:" + re.sub(r"v\d+$", "", value)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_files(source, cache, source_dir):
    for record in source["files"]:
        if source_dir is None:
            from huggingface_hub import hf_hub_download

            path = Path(hf_hub_download(
                source["repo"], record.get("path", record["filename"]),
                repo_type="dataset", revision=source["revision"], cache_dir=cache,
            ))
        else:
            path = source_dir / record["filename"]
        if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
            raise ValueError(f"Checksum mismatch: {path}")
        yield path


def allowed_topic(categories, title, abstract, screen, blocked_topics):
    return (
        not screen["exclude_categories"].intersection(categories)
        and not any(category.startswith(screen["exclude_category_prefixes"]) for category in categories)
        and not blocked_topics.search(f"{title} {abstract}")
    )


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def bundle_questions(path, config, screen, blocked_topics):
    ids, omitted, dates, questions = set(), [], [], []
    for row in csv_rows(path):
        paper_id = canonical_id(row["arxiv_id"])
        if paper_id in ids:
            raise ValueError(f"Duplicate target paper: {paper_id}")
        ids.add(paper_id)
        title = " ".join(row["title"].split())
        abstract = " ".join(row["abstract"].split())
        categories = [category.strip() for category in row["categories"].split(",")]
        dates.append(datetime.fromisoformat(row["published_date"]))
        if not allowed_topic(categories, title, abstract, screen, blocked_topics):
            omitted.append(paper_id)
            continue
        questions.append({
            "id": paper_id,
            "question": (
                "Write a related work section for the research paper below. "
                "Find and cite the relevant prior papers.\n\n"
                f"Title: {title}\nAbstract: {abstract}"
            ),
        })
    if (
        len(ids) != config["benchmark"]["source_question_count"]
        or sorted(omitted) != config["benchmark"]["excluded_question_ids"]
        or min(dates).isoformat() != config["corpus"]["revision_cutoff_exclusive"]
    ):
        raise ValueError("The question cohort or corpus cutoff differs from the frozen run")
    return questions


def bundle_papers(shards, screen, blocked_topics, cutoff):
    import pyarrow.parquet as pq

    columns = ["id", "title", "abstract", "versions", "categories"]
    for path in shards:
        for batch in pq.ParquetFile(path).iter_batches(columns=columns):
            for row in batch.to_pylist():
                categories = (row["categories"] or "").split()
                versions = row["versions"]
                if not screen["allow_corpus_categories"].intersection(categories) or not versions:
                    continue
                if max(parsedate_to_datetime(version["created"]) for version in versions) >= cutoff:
                    continue
                title = " ".join((row["title"] or "").split())
                abstract = " ".join((row["abstract"] or "").split())
                if title and abstract and allowed_topic(categories, title, abstract, screen, blocked_topics):
                    yield {"paper_id": canonical_id(row["id"]), "title": title, "text": abstract}


def bundle_qrels(path, question_ids):
    gold = defaultdict(set)
    for row in csv_rows(path):
        parent_id = canonical_id(row["parent_paper_arxiv_id"])
        target = row["cited_paper_arxiv_link"]
        if parent_id in question_ids and target:
            gold[parent_id].add(canonical_id(target))
    return [
        {"id": query_id, "document_ids": sorted(document_ids), "coverage": "partial"}
        for query_id, document_ids in sorted(gold.items())
    ]


def write_jsonl(path, records):
    with path.open("wb") as stream:
        for row in records:
            stream.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))


def prepare(config, output, cache, benchmark_source, corpus_source):
    if output.exists():
        raise FileExistsError(output)
    benchmark_inputs = {
        path.name: path for path in source_files(config["benchmark"], cache, benchmark_source)
    }
    screen = {
        **config["screen"],
        "allow_corpus_categories": set(config["screen"]["allow_corpus_categories"]),
        "exclude_categories": set(config["screen"]["exclude_categories"]),
        "exclude_category_prefixes": tuple(config["screen"]["exclude_category_prefixes"]),
    }
    blocked_topics = re.compile(screen["title_abstract_filter"], re.IGNORECASE)
    questions = bundle_questions(
        benchmark_inputs["papers_with_related_works.csv"], config, screen, blocked_topics
    )
    question_ids = {row["id"] for row in questions}
    qrels = bundle_qrels(benchmark_inputs["important_citations.csv"], question_ids)
    cutoff = datetime.fromisoformat(config["corpus"]["revision_cutoff_exclusive"])
    paper_ids = set()

    def checked_papers():
        shards = source_files(config["corpus"], cache, corpus_source)
        for paper in bundle_papers(shards, screen, blocked_topics, cutoff):
            paper_id = paper["paper_id"]
            if paper_id in paper_ids or paper_id in question_ids:
                raise ValueError(f"Duplicate or target paper in corpus: {paper_id}")
            paper_ids.add(paper_id)
            yield paper

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "bundle"
        stage.mkdir()
        write_jsonl(stage / "papers.jsonl", checked_papers())
        write_jsonl(stage / "questions.jsonl", questions)
        write_jsonl(stage / "qrels.jsonl", qrels)
        counts = {
            "papers": len(paper_ids),
            "questions": len(questions),
            "questions_with_qrels": len(qrels),
            "qrel_pairs": sum(len(row["document_ids"]) for row in qrels),
            "reachable_qrel_pairs": sum(len(paper_ids.intersection(row["document_ids"])) for row in qrels),
        }
        hashes = {name: digest(stage / name) for name in config["output_sha256"]}
        if counts != config["expected"] or hashes != config["output_sha256"]:
            raise ValueError(f"The prepared bundle differs from the frozen run: {counts}, {hashes}")
        stage.rename(output)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the three JSONL files")
    parser.add_argument("--cache-dir", type=Path, help="Optional Hugging Face Hub cache override")
    parser.add_argument("--benchmark-source", type=Path, help="Local copy of the two pinned CSVs")
    parser.add_argument("--corpus-source", type=Path, help="Local copy of all pinned Parquet shards")
    args = parser.parse_args()
    csv.field_size_limit(2**30)
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    counts = prepare(config, args.output, args.cache_dir, args.benchmark_source, args.corpus_source)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
