"""Convert published Tevatron vector shards from a pinned Hub snapshot to FAISS."""

import argparse
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

from build_index import read_jsonl


class VectorUnpickler(pickle.Unpickler):
    """Allow only the NumPy array constructors needed by the release format."""

    def find_class(self, module, name):
        allowed = {
            ("numpy", "ndarray"), ("numpy", "dtype"),
            ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
            ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
            ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"Unexpected global in vector shard: {module}.{name}")
        return super().find_class(module, name)


def ordered_ids(lookup):
    import numpy as np

    if isinstance(lookup, dict):
        if all(isinstance(key, (int, np.integer)) for key in lookup):
            return map(str, (lookup[row] for row in range(len(lookup))))
        ordered = sorted(lookup.items(), key=lambda item: int(item[1]))
        if any(int(row) != idx for idx, (_, row) in enumerate(ordered)):
            raise ValueError("Vector IDs are missing row positions")
        return map(str, (doc_id for doc_id, _ in ordered))
    return map(str, lookup)


def import_index(config, corpus, output):
    import faiss
    from huggingface_hub import hf_hub_download
    import numpy as np

    settings = json.loads(config.read_text(encoding="utf-8"))["index"]
    source = settings["released_vectors"]
    expected_ids = {row["id"] for row in read_jsonl(corpus)}
    seen = set()
    index = None
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp)
        with (stage / "index_ids.jsonl").open("w", encoding="utf-8") as file:
            for number in range(1, source["shards"] + 1):
                filename = f"{source['subdir']}/corpus.shard{number}_of_{source['shards']}.pkl"
                path = hf_hub_download(source["repo"], filename, repo_type="dataset", revision=source["revision"])
                with open(path, "rb") as shard:
                    vectors, lookup = VectorUnpickler(shard).load()
                vectors = np.asarray(vectors, dtype=np.float32, order="C")
                ids = list(ordered_ids(lookup))
                if vectors.shape != (len(ids), settings["dimension"]):
                    raise ValueError(f"{filename}: vectors do not match the row IDs or dimension")
                keys = set(ids)
                if len(keys) != len(ids) or seen & keys:
                    raise ValueError(f"{filename}: duplicate row IDs")
                if keys - expected_ids:
                    raise ValueError(f"{filename}: index contains IDs missing from corpus")
                seen.update(keys)
                if index is None:
                    index = faiss.IndexFlatIP(vectors.shape[1])
                index.add(vectors)
                for doc_id in ids:
                    file.write(json.dumps(doc_id) + "\n")
                del vectors, lookup, ids, keys
        if index is None or not seen or expected_ids != seen:
            raise ValueError("The corpus and index must cover the same IDs")
        if settings.get("rows", index.ntotal) != index.ntotal:
            raise ValueError("Unexpected number of index rows")
        faiss.write_index(index, str(stage / "index.faiss"))
        manifest = {"rows": index.ntotal, "dimension": index.d, "index": settings}
        (stage / "index.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    import_index(args.config, args.corpus, args.output)


if __name__ == "__main__":
    main()
