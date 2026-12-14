"""Score document recall from prepared qrels and ordered agent predictions."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from build_index import read_jsonl


def by_id(rows):
    result = {}
    for row in rows:
        key = row["id"]
        if key in result:
            raise ValueError(f"Duplicate ID: {key}")
        result[key] = row
    return result


def score(qrels, predictions, documents, cutoffs, *, promote=False, citation_cap=None):
    if not qrels:
        raise ValueError("No qrels")
    if set(qrels) - set(predictions):
        raise ValueError("Missing predictions for labeled questions")
    universe = set(documents.values())
    grouped = defaultdict(list)

    def parents(ids):
        return list(dict.fromkeys(documents[hit] for hit in ids if hit in documents))

    for qid, labels in qrels.items():
        gold = set(labels["document_ids"])
        if not gold:
            raise ValueError(f"{qid}: empty relevance set")
        prediction = predictions[qid]
        failed = bool(prediction.get("failed"))
        cited = [] if failed else prediction["citations"]
        retrieved = set() if failed else set(prediction["retrieved"])
        if citation_cap is not None:
            cited = cited[:citation_cap]
        ranking = [hit for hit in cited if hit in retrieved]
        if promote and not failed:
            ranking.extend(prediction["baseline"])
        docs = parents(ranking)
        metrics = {"corpus_reachability": len(gold & universe) / len(gold),
                   "retrieved_gold_recall": len(gold.intersection(parents(retrieved))) / len(gold),
                   "failed_fraction": int(failed)}
        for k in cutoffs:
            metrics[f"recall@{k}"] = len(gold.intersection(docs[:k])) / len(gold)
        grouped[(labels["coverage"], None)].append(metrics)
        if "subset" in labels:
            grouped[(labels["coverage"], labels["subset"])].append(metrics)
    return [{"coverage": coverage, "subset": subset, "questions": len(rows),
             **{key: mean(row[key] for row in rows) for key in rows[0]}}
            for (coverage, subset), rows in grouped.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qrels", type=Path)
    parser.add_argument("passages", type=Path, help="Indexed passages or released-vector corpus JSONL")
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--k", type=int, nargs="+", default=[10])
    parser.add_argument("--citation-cap", type=int)
    parser.add_argument("--promote", action="store_true", help="Append original-question baseline hits")
    args = parser.parse_args()
    if any(k < 1 for k in args.k) or (args.citation_cap is not None and args.citation_cap < 1):
        parser.error("Cutoffs must be positive")
    documents = {
        row["id"]: row.get("paper_id", row.get("parent_id", row["id"]))
        for row in by_id(read_jsonl(args.passages)).values()
    }
    result = score(by_id(read_jsonl(args.qrels)), by_id(read_jsonl(args.predictions)),
                   documents, args.k, promote=args.promote, citation_cap=args.citation_cap)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
