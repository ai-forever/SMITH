# TRuST

TRuST contains 324 Russian web-search questions and 1,946 positive
question–document judgments in its official evidence tier. This reproduction
uses the publisher's test corpus of 2,721,219 passages and the four released
Qwen3-Embedding-8B vector shards, all pinned to the same dataset revision.
The corpus ID and vector ID remain passage-level. A passage ID of the form
`<document>_<chunk>` maps to its parent document for scoring.

## Prepare and import

From the repository root, use Python 3.11 or later with PyArrow. The [shared
reproduction requirements](../requirements.txt) also cover index import.

```bash
python evals_repro/trust/prepare.py ./trust-bundle --snapshot-dir ./trust-source
python evals_repro/import_index.py evals_repro/trust/config.json \
  ./trust-bundle/papers.jsonl ./trust-index
```

Preparation downloads or reuses the pinned question, evidence, and corpus files
and verifies their SHA-256 digests. It decrypts locally with the publisher's
public canary, and confirms that every TREC qrel agrees with the official QA file. Keep
`qrels.jsonl` outside model inputs. Use `questions.jsonl` as task input and
the passage index for retrieval. Pass `--qrels-only` for a check that skips
the passage Parquet files.

The four source vector shards total about 45 GB. Allow additional space for the
imported index and the reconstructed passage file. Use the Qwen query prefix,
last-token pooling, and normalized query vectors recorded in
[config.json](config.json) when searching the released inner-product index.
For evidence metrics, convert retrieved or cited passage IDs to parent
documents, deduplicate in ranking order, and compare them to the official
`evidence_docs` qrels. Preserve every official judgment, including any target
whose parent is absent from the passage collection.

See the [pinned TRuST release](https://huggingface.co/datasets/t-tech/TRuST/tree/074a7ac05ddf2e79ac31f96e225c069057ff1095)
for benchmark terms and the [official evaluator](https://huggingface.co/datasets/t-tech/TRuST/blob/074a7ac05ddf2e79ac31f96e225c069057ff1095/scripts/evaluate_run.py)
for its scoring procedures.
