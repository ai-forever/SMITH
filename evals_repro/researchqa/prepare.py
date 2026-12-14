#!/usr/bin/env python3
"""Replay the frozen ResearchQA pilot bundle against public source records."""

import argparse
from collections import Counter
import gzip
import hashlib
from html import unescape
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


HERE = Path(__file__).resolve().parent
TAGS = re.compile(r"<[^>]*>")


def get(url):
    request = Request(url, headers={"User-Agent": "SMITH-ResearchQA-Reproduction/1.0"})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=90) as response:
                return response.read()
        except HTTPError as error:
            if error.code not in {429, 500, 502, 503, 504} or attempt == 3:
                raise
            delay = error.headers.get("Retry-After", "")
            time.sleep(int(delay) if delay.isdigit() else 2 ** (attempt + 1))
        except (URLError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(2 ** (attempt + 1))


def checked(raw, expected, label):
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"{label} failed SHA-256 verification")
    return raw


def local(name, expected):
    return checked((HERE / name).read_bytes(), expected, name)


def json_line(value):
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n").encode()


def paper_line(paper_id, title, text):
    return json_line({"paper_id": paper_id, "title": title, "text": text})


def load_lock(corpus):
    rows = gzip.decompress(local(corpus["lock"], corpus["lock_sha256"])).decode().splitlines()
    entries = {}
    counts = Counter()
    for line in rows:
        paper_id, source, license_url, digest = line.split("\t")
        if paper_id in entries:
            raise ValueError(f"Duplicate paper ID in corpus lock: {paper_id}")
        entries[paper_id] = (source, license_url, digest)
        counts[source.partition(":")[0]] += 1
    expected = {**corpus["crossref_journal_issns"], "arxiv": corpus["arxiv_papers"]}
    if counts != expected or len(entries) != corpus["papers"]:
        raise ValueError("Corpus lock does not match configured source counts")
    return entries


def normalize(text):
    return " ".join((text or "").split())


def fetch_crossref(corpus, entries, accept, mailto):
    for issn in corpus["crossref_journal_issns"]:
        pending = {key for key, entry in entries.items() if entry[0] == issn}
        params = {
            "filter": f"type:journal-article,until-pub-date:{corpus['cutoff_inclusive']},has-abstract:true",
            "rows": 1000,
            "select": "DOI,title,abstract",
            "cursor": "*",
        }
        if mailto:
            params["mailto"] = mailto
        while pending:
            url = f"https://api.crossref.org/journals/{issn}/works?{urlencode(params)}"
            result = json.loads(get(url))["message"]
            items = result["items"]
            for row in items:
                paper_id = row["DOI"].lower()
                if paper_id not in pending:
                    continue
                title = normalize((row.get("title") or [""])[0])
                text = normalize(unescape(TAGS.sub(" ", row.get("abstract") or "")))
                if accept(paper_id, title, text):
                    pending.remove(paper_id)
            cursor = result.get("next-cursor")
            if len(items) < params["rows"] or not cursor:
                break
            if cursor == params["cursor"]:
                raise RuntimeError(f"Crossref cursor stalled for journal {issn}")
            params["cursor"] = cursor
        print(f"Crossref {issn}: {len(pending)} frozen papers still unmatched", file=sys.stderr)


def fetch_arxiv(corpus, entries, accept, source_dir):
    from pyarrow.parquet import ParquetFile

    pending = {
        source.removeprefix("arxiv:"): key
        for key, (source, _, _) in entries.items() if source.startswith("arxiv:")
    }
    total = corpus["arxiv_shards"]
    for index in range(total):
        if not pending:
            break
        filename = f"train-{index:05d}-of-{total:05d}.parquet"
        if source_dir is None:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(
                repo_id=corpus["arxiv_repo"], repo_type="dataset", filename=filename,
                revision=corpus["arxiv_revision"],
            )
        else:
            path = source_dir / filename
        source = ParquetFile(path)
        # Read the text columns only for row groups with locked papers.
        for group in range(source.num_row_groups):
            ids = source.read_row_group(group, columns=["id"]).column("id").to_pylist()
            positions = [pos for pos, identifier in enumerate(ids) if identifier in pending]
            if positions:
                records = source.read_row_group(group, columns=["id", "title", "abstract"]).take(positions)
                for row in records.to_pylist():
                    identifier = row["id"]
                    if accept(pending[identifier], normalize(row["title"]), normalize(row["abstract"])):
                        del pending[identifier]
    print(f"arXiv: {len(pending)} frozen papers still unmatched", file=sys.stderr)


def prepare(args):
    config = json.loads((HERE / "config.json").read_text())
    corpus = config["corpus"]
    entries = load_lock(corpus)
    accepted = {}
    changed = set()

    def accept(paper_id, title, text):
        row = paper_line(paper_id, title, text)
        if hashlib.sha256(row).hexdigest() != entries[paper_id][2]:
            changed.add(paper_id)
            return False
        accepted[paper_id] = row
        changed.discard(paper_id)
        return True

    if args.output.exists():
        raise FileExistsError(args.output)
    if args.papers is None:
        fetch_crossref(corpus, entries, accept, args.mailto)
        fetch_arxiv(corpus, entries, accept, args.arxiv_dir)
    else:
        seen = set()
        with args.papers.open(encoding="utf-8") as handle:
            for raw in handle:
                row = json.loads(raw)
                paper_id = row["paper_id"]
                if paper_id not in entries or paper_id in seen:
                    raise ValueError(f"Unrecognized or duplicate mirror ID: {paper_id}")
                seen.add(paper_id)
                accept(paper_id, row["title"], row["text"])
    if len(accepted) != len(entries):
        missing = entries.keys() - accepted.keys() - changed
        sample = sorted(missing | changed)[:10]
        raise ValueError(
            f"Public snapshot replay incomplete: {len(missing)} missing and {len(changed)} changed "
            f"papers. First unmatched IDs: {sample}. Use a mirror that passes the corpus lock."
        )

    query_pin = config["questions"]
    raw_queries = args.questions.read_bytes() if args.questions else get(query_pin["url"])
    query_rows = json.loads(checked(raw_queries, query_pin["sha256"], "ResearchQA test.json"))
    selected = {row["id"]: row["query"].strip() for row in query_rows if row["id"] in query_pin["ids"]}
    if set(selected) != set(query_pin["ids"]):
        raise ValueError("ResearchQA test artifact does not contain the five frozen IDs")
    facts = local("facts.jsonl", config["facts_sha256"])
    qrels = local("qrels.jsonl", config["qrels_sha256"])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        papers = stage / "papers.jsonl"
        with papers.open("wb") as handle:
            for paper_id in entries:
                handle.write(accepted[paper_id])
        with papers.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != corpus["papers_jsonl_sha256"]:
                raise ValueError("Prepared corpus SHA-256 does not match the recorded fingerprint")
        with (stage / "questions.jsonl").open("wb") as handle:
            for question_id in query_pin["ids"]:
                handle.write(json_line({"id": question_id, "question": selected[question_id]}))
        (stage / "facts.jsonl").write_bytes(facts)
        (stage / "qrels.jsonl").write_bytes(qrels)
        shutil.copyfile(HERE / "config.json", stage / "manifest.json")
        stage.rename(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the verified bundle")
    parser.add_argument("--questions", type=Path, help="Local copy of the exact official test.json")
    parser.add_argument("--papers", type=Path, help="Verified mirror in paper_id/title/text JSONL format")
    parser.add_argument("--arxiv-dir", type=Path, help="Local copy of the pinned Parquet shards")
    parser.add_argument("--mailto", help="Contact email for the Crossref polite API pool")
    args = parser.parse_args()
    prepare(args)


if __name__ == "__main__":
    main()
