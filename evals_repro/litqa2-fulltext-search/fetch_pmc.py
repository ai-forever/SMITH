#!/usr/bin/env python3
"""Extract reviewed PMCIDs from the pinned PMC Large JSONL with HTTP ranges."""

import argparse
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from html import unescape
from http.client import IncompleteRead
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


REVISION = "4cc72d8582650e206f1daedcc574aa5c72c705a6"
SIZE = 54_081_147_842
SOURCE = f"https://huggingface.co/datasets/nefelipar/pmc-large/resolve/{REVISION}/train.jsonl"
HEADER = re.compile(rb'(?:^|\n)(\{\s*"pmcid"\s*:\s*"PMC(\d+)")')
BLOCK = 128 * 1024
LICENSES = {"CC BY", "CC BY-SA", "CC0", "CC BY 4.0", "CC BY-SA 4.0"}
EXCLUDED_BODY_TOPICS = re.compile(
    r"bioweapon|biological warfare|gain[- ]of[- ]function (?:virolog|virus|pathogen)|"
    r"enhanced pathogen|pathogen engineering|synthesis screening|"
    r"pathogen dissemination|weaponized pathogen",
    re.IGNORECASE,
)


def extract_range(start, length):
    stop = min(start + length, SIZE) - 1
    expected = f"bytes {start}-{stop}/{SIZE}"
    last_error = None
    for delay in (0, 1, 3, 10, 25):
        if delay:
            time.sleep(delay)
        url = f"{SOURCE}?byte_offset={start}&length={length}"
        if delay:
            url += f"&fresh={time.time_ns()}"
        request = Request(url, headers={"Range": f"bytes={start}-{stop}"})
        try:
            with urlopen(request, timeout=30) as response:
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError(f"Incorrect response for {expected}")
                block = response.read(stop - start + 1)
            if len(block) == stop - start + 1:
                return block
            last_error = ValueError(f"Short range response with {len(block)} bytes")
        except HTTPError as exc:
            if exc.code != 429 and exc.code < 500:
                raise
            last_error = exc
        except (URLError, TimeoutError, IncompleteRead, ConnectionResetError) as exc:
            last_error = exc
    raise OSError(f"Could not retrieve {expected}") from last_error


def next_header(start):
    length = BLOCK
    while True:
        block = extract_range(start, length)
        header = HEADER.search(block)
        if header is not None:
            return int(header[2]), start + header.start(1)
        if start + len(block) == SIZE:
            return None
        length *= 2
        if length > 4 * 1024 * 1024:
            raise ValueError(f"No record boundary near offset {start}")


def find_record(target, anchors):
    idx = bisect_right(anchors, (target, SIZE))
    low = anchors[idx - 1][1] if idx else 0
    high = anchors[idx][1] if idx < len(anchors) else SIZE
    if idx and anchors[idx - 1][0] == target:
        return low
    while low < high:
        middle = (low + high) // 2
        header = next_header(middle)
        if header is None or header[0] > target:
            high = middle
        elif header[0] < target:
            low = header[1] + 1
        else:
            return header[1]
    return None


def read_record(position, target):
    length = BLOCK
    while length <= 4 * 1024 * 1024:
        chunk = extract_range(position, length)
        line, newline, _ = chunk.partition(b"\n")
        if newline or position + len(chunk) == SIZE:
            row = json.loads(line)
            if row["pmcid"] != f"PMC{target}":
                raise ValueError(f"Unexpected record at offset {position}")
            return row
        length *= 2
    raise ValueError(f"Approved record exceeds bound: PMC{target}")


def normalized_title(title):
    return "".join(character for character in unescape(title).casefold() if character.isalnum())


def approved_paper(pmcid, record, anchors):
    target = int(pmcid.removeprefix("PMC"))
    position = find_record(target, anchors)
    if position is None:
        return {"pmcid": pmcid, "reason": "not_in_snapshot"}
    row = read_record(position, target)
    meta = row["metadata"]
    if meta["license_kind"] not in LICENSES:
        return {"pmcid": pmcid, "reason": "snapshot_license_excluded"}
    date = meta["epub"]
    if not date or date < "2022" or date >= "2024-10-17" or date in {"2024", "2024-10"}:
        return {"pmcid": pmcid, "reason": "snapshot_publication_date_excluded"}
    if not row["text"] or not meta["article_title"]:
        return {"pmcid": pmcid, "reason": "incomplete_full_text_record"}
    if normalized_title(meta["article_title"]) != normalized_title(record["title"]):
        return {"pmcid": pmcid, "reason": "title_changed_since_metadata_review"}
    if EXCLUDED_BODY_TOPICS.search(row["text"]):
        return {"pmcid": pmcid, "reason": "body_scope_excluded"}
    return {
        "id": pmcid,
        "title": meta["article_title"],
        "text": row["text"],
        "metadata": {
            "pmcid": pmcid,
            "doi": meta["doi"],
            "pmid": meta["pmid"],
            "publication_date": meta["epub"],
            "journal": meta["journal_title"],
            "article_type": meta["article_type"],
            "license": meta["license_kind"],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviewed_metadata", type=Path, help="Reviewed PMCIDs and their catalog metadata")
    parser.add_argument("work_dir", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    metadata = json.loads(args.reviewed_metadata.read_text(encoding="utf-8"))
    if not metadata or any(
        not re.fullmatch(r"PMC[1-9][0-9]*", pmcid) or not record.get("title")
        for pmcid, record in metadata.items()
    ):
        raise ValueError("Expected reviewed PMCIDs and titles")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    pending = [pmcid for pmcid in metadata if not (args.work_dir / f"{pmcid}.json").exists()]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        if pending:
            anchors = list(pool.map(next_header, (SIZE * i // 32 for i in range(32))))
            if None in anchors or anchors != sorted(set(anchors)):
                raise ValueError("Pinned file did not pass the ordering check")

            def save(pmcid):
                result = approved_paper(pmcid, metadata[pmcid], anchors)
                path = args.work_dir / f"{pmcid}.json"
                pending_path = path.with_suffix(".tmp")
                pending_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
                pending_path.replace(path)
                return "id" in result

            for idx, accepted in enumerate(pool.map(save, pending), 1):
                print(f"{idx}/{len(pending)} {int(accepted)}", flush=True)


if __name__ == "__main__":
    main()
