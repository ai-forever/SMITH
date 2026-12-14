#!/usr/bin/env python3
"""Prepare LitQA2-FullText-Search using the released AstaBench split and qrels."""

import argparse
import ast
from contextlib import ExitStack
import hashlib
import io
import json
from pathlib import Path
import tempfile
from urllib.request import urlopen


ASTA_REVISION = "b0f436711e052cec1f216c296e804c70e4ec529b"
LAB_REVISION = "5c77cec648430f30611808808861eb86f81d5eaa"
ASTA_SOURCE = (
    f"https://raw.githubusercontent.com/allenai/asta-bench/{ASTA_REVISION}"
    "/astabench/evals/paper_finder/paper_finder_utils.py"
)
LAB_SOURCE = (
    f"https://huggingface.co/datasets/futurehouse/lab-bench/resolve/{LAB_REVISION}"
    "/LitQA2/train-00000-of-00001.parquet"
)
INSERTED_BEFORE = "2024-10-17"
SPLIT_SIZES = {"validation": 10, "test": 75}


def read_release(url, digest, local_path):
    if local_path is not None:
        contents = local_path.read_bytes()
    else:
        with urlopen(url, timeout=30) as response:
            contents = response.read()
    if hashlib.sha256(contents).hexdigest() != digest:
        raise ValueError(f"Unexpected source SHA-256 for {url}")
    return contents


def load_labels(contents, split):
    names = {"litqa2_query_ids_in_vespa_fulltext", "litqa2_ids_mapping"}
    values = {}
    for node in ast.parse(contents).body:
        if isinstance(node, ast.Assign):
            for name in node.targets:
                if isinstance(name, ast.Name) and name.id in names:
                    values[name.id] = ast.literal_eval(node.value)

    split_ids = set(values["litqa2_query_ids_in_vespa_fulltext"][split])
    mapping = {
        row_id: label
        for row_id, label in values["litqa2_ids_mapping"].items()
        if label["query_id"] in split_ids
    }
    if (
        len(split_ids) != SPLIT_SIZES[split]
        or {label["query_id"] for label in mapping.values()} != split_ids
        or len(mapping) != len(split_ids)
        or any(len(label["corpus_ids"]) != 1 for label in mapping.values())
    ):
        raise ValueError("AstaBench split or labels differ from the expected release")
    return mapping


def write_jsonl(output, row):
    output.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_papers(papers_file, output, gold_ids, id_namespace):
    present_gold_ids = set()
    count = 0
    for line_no, line in enumerate(papers_file, 1):
        if not line.strip():
            continue
        paper = json.loads(line)
        paper_id = str(paper["id"])
        numeric_id = paper_id.removeprefix("PMC")
        has_expected_prefix = paper_id.startswith("PMC") == (id_namespace == "pmcid")
        if (
            not has_expected_prefix
            or not numeric_id.isascii()
            or not numeric_id.isdecimal()
            or str(int(numeric_id)) != numeric_id
            or not isinstance(paper["title"], str)
            or not paper["title"].strip()
            or not isinstance(paper["text"], str)
            or not paper["text"].strip()
        ):
            raise ValueError(f"Invalid full-text paper at line {line_no}")
        if paper_id in gold_ids:
            present_gold_ids.add(paper_id)
        result = {"id": paper_id, "title": paper["title"].strip(), "text": paper["text"].strip()}
        if "metadata" in paper:
            result["metadata"] = paper["metadata"]
        write_jsonl(output, result)
        count += 1
    if not count:
        raise ValueError("The reviewed paper corpus is empty")
    return count, present_gold_ids


def prepare(args):
    import pyarrow.parquet as pq

    if args.output.exists():
        raise FileExistsError(args.output)
    review = json.loads(args.review_manifest.read_text(encoding="utf-8"))
    date_basis = review.get("corpus_date_basis", "asta_insertion")
    id_namespace = review["id_namespace"]
    if (
        review["inserted_before"] != INSERTED_BEFORE
        or date_basis not in {"asta_insertion", "electronic_publication"}
        or id_namespace not in {"semantic_scholar_corpus_id", "pmcid"}
        or review["representation"] != "full_text"
        or not review["corpus_revision"]
        or not review["corpus_variant"]
    ):
        raise ValueError("The review manifest must describe a cutoff-compatible full-text corpus")

    asta = read_release(
        ASTA_SOURCE,
        "42c7424d55de5ca72b77a1c25799a34d2c1d8d9bb55db255f293ece82576abf6",
        args.asta_source,
    )
    labels = load_labels(asta, args.split)
    official_ids = {label["query_id"] for label in labels.values()}
    reviewed_ids = set(review["include_query_ids"])
    if reviewed_ids - official_ids or not reviewed_ids:
        raise ValueError("Supply a nonempty list of reviewed query IDs for the selected split")

    release = read_release(
        LAB_SOURCE,
        "3e578fdaaa4728a77e884954dbf85ae0e3899791631a3be0838313b3e2334114",
        args.lab_source,
    )
    questions = {}
    qrels = {}
    for row in pq.read_table(io.BytesIO(release), columns=["id", "question"]).to_pylist():
        label = labels.get(row["id"])
        if label is None or label["query_id"] not in reviewed_ids:
            continue
        query_id = label["query_id"]
        if query_id in questions or not row["question"].strip():
            raise ValueError(f"Invalid question for {query_id}")
        source_id = label["corpus_ids"][0]
        document_id = source_id
        if id_namespace == "pmcid":
            document_id = review["qrel_crosswalk"].get(source_id) or f"s2:{source_id}"
        questions[query_id] = {"id": query_id, "question": row["question"].strip(), "subset": args.split}
        qrels[query_id] = {
            "id": query_id,
            "document_ids": [document_id],
            "coverage": "complete",
        }
    if questions.keys() != reviewed_ids:
        raise ValueError("AstaBench query IDs do not all join to the FutureHouse release")

    gold_ids = {row["document_ids"][0] for row in qrels.values()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix=".litqa2-") as tmp:
        staged = Path(tmp) / "bundle"
        staged.mkdir()
        with ExitStack() as stack:
            papers_file = stack.enter_context(args.papers.open(encoding="utf-8"))
            papers = stack.enter_context((staged / "papers.jsonl").open("w", encoding="utf-8"))
            questions_file = stack.enter_context((staged / "questions.jsonl").open("w", encoding="utf-8"))
            qrels_file = stack.enter_context((staged / "qrels.jsonl").open("w", encoding="utf-8"))
            paper_count, present_gold_ids = write_papers(papers_file, papers, gold_ids, id_namespace)
            for query_id in sorted(questions, key=lambda query_id: int(query_id.split("_")[-1])):
                write_jsonl(questions_file, questions[query_id])
                write_jsonl(qrels_file, qrels[query_id])

        manifest = {
            "benchmark": "LitQA2-FullText-Search",
            "variant": review["corpus_variant"],
            "split": args.split,
            "question_revision": LAB_REVISION,
            "qrels_revision": ASTA_REVISION,
            "corpus_revision": review["corpus_revision"],
            "corpus_id_namespace": id_namespace,
            "corpus_date_basis": date_basis,
            "corpus_date_cutoff_exclusive": INSERTED_BEFORE,
            "corpus_inserted_before": INSERTED_BEFORE if date_basis == "asta_insertion" else None,
            "qrel_crosswalk": review.get("qrel_crosswalk"),
            "corpus_selection": review.get("corpus_selection"),
            "qrels_coverage": "complete",
            "headline_metric": "recall@30",
            "counts": {
                "official_questions": len(official_ids),
                "questions": len(questions),
                "papers": paper_count,
                "qrels": len(qrels),
                "questions_with_gold_in_corpus": sum(
                    row["document_ids"][0] in present_gold_ids for row in qrels.values()
                ),
            },
            "safety_filters": {
                "query_policy": "explicit reviewed subset of the official split",
                "corpus_policy": "reviewed input full-text snapshot",
                "review_manifest_sha256": hashlib.sha256(args.review_manifest.read_bytes()).hexdigest(),
                "excluded_questions": len(official_ids - reviewed_ids),
            },
        }
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staged.rename(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLIT_SIZES, default="test")
    parser.add_argument("--papers", type=Path, required=True, help="Reviewed full-text JSONL")
    parser.add_argument("--review-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--asta-source", type=Path, help="Local copy of the pinned AstaBench source")
    parser.add_argument("--lab-source", type=Path, help="Local copy of the pinned LAB-Bench parquet")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
