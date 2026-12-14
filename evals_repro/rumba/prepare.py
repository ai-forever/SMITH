"""Reproduce the RUMBA Russian hard157 message-pair retrieval cohort."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


CONFIG = Path(__file__).with_name("config.json")


def load_release(config, source_file):
    if source_file is None:
        with urlopen(config["url"], timeout=120) as response:
            payload = response.read()
    else:
        payload = source_file.read_bytes()
    if hashlib.sha256(payload).hexdigest() != config["sha256"]:
        raise ValueError("RUMBA source SHA-256 mismatch")
    return json.loads(payload)


def date(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def session_id(user_id, session_index):
    return f"rumba:ru:{user_id}:session:{session_index}"


def normalize(release, cohort):
    pair_rows = []
    questions, qrels = {}, {}
    for entry in release:
        dialog = str(entry["dialogue_id"])
        user_id = f"user_{dialog}"
        conversation = entry["conversation"]
        sessions = sorted(
            int(key.split("_")[1]) for key in conversation
            if key.startswith("session_") and not key.endswith("_date_time")
        )
        latest = max((date(conversation[f"session_{i}_date_time"]) for i in sessions), default=None)
        for session in sessions:
            parent = session_id(user_id, session)
            messages = conversation[f"session_{session}"]
            for offset in range(0, len(messages), 2):
                user, *assistant = messages[offset:offset + 2]
                if user["speaker"] != "user" or (assistant and assistant[0]["speaker"] != "assistant"):
                    raise ValueError(f"Unexpected speaker order for {parent}")
                answer = assistant[0]["text"] if assistant else ""
                pair_rows.append({
                    "id": f"{parent}::pair:{offset // 2:06d}",
                    "title": "",
                    "text": f"user: {user['text']}\nassistant: {answer}",
                    "parent_id": parent,
                })
        for index, row in enumerate(entry["qa"]):
            key = f"{dialog}|q{index}"
            if key not in cohort:
                continue
            semantic, _, temporal = map(str.strip, row["category"].split(","))
            if (semantic in {"Abstention", "DeleteInfo"} or temporal != "atemporal"
                    or (latest is not None and latest > date(row["question_date"]))):
                raise ValueError(f"Pinned RUMBA question is no longer eligible: {key}")
            labels = list(dict.fromkeys(int(value.removeprefix("D")) for value in map(str, row["evidence"])))
            if not labels or not set(labels).issubset(sessions) or key in questions:
                raise ValueError(f"Invalid RUMBA evidence for {key}")
            questions[key] = {"id": key, "question": row["question"], "user_id": user_id}
            qrels[key] = {"id": key, "document_ids": [session_id(user_id, i) for i in labels],
                          "coverage": "complete"}
    if set(questions) != cohort:
        raise ValueError("The fixed RUMBA cohort does not match the release")
    numeric = {key: str(i) for i, key in enumerate(sorted(row["id"] for row in pair_rows))}
    if len(numeric) != len(pair_rows):
        raise ValueError("Duplicate RUMBA pair IDs")
    for row in pair_rows:
        row["id"] = numeric[row["id"]]
    return pair_rows, questions, qrels


def prepare(output, source_file):
    if output.exists():
        raise FileExistsError(output)
    config = json.loads(CONFIG.read_bytes())
    release = load_release(config["source"], source_file)
    papers, questions, qrels = normalize(release, set(config["query_ids"]))
    if len(papers) != config["corpus_size"]:
        raise ValueError("The fixed RUMBA corpus size did not match")
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix=".rumba-", dir=output.parent) as temp:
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
    parser.add_argument("--source-file", type=Path, help="Offline copy of the exact pinned source JSON")
    args = parser.parse_args()
    prepare(args.out, args.source_file)


if __name__ == "__main__":
    main()
