# DeepScholar-Bench

This reproduction uses a fixed arXiv title-and-abstract search corpus. Each question supplies a target paper’s title and abstract and asks for a related-work section. The reported retrieval metric scores the agent’s ordered citations against the important arXiv references released with the benchmark. [DeepScholar-Bench data and MIT license](https://huggingface.co/datasets/deepscholar-bench/DeepScholarBench/tree/45ead8ce889214ff45ca8514b5ecca899fd99fc8)

## Prepare the data

Run from the repository root with Python 3.11 or later. Use the [shared dependencies](../requirements.txt). Data preparation only needs PyArrow and `huggingface_hub`, and the first run downloads about 2.7 GB from Hugging Face.

```bash
python evals_repro/deepscholar-bench/prepare.py --output ./data/deepscholar-bench
python evals_repro/build_index.py \
  evals_repro/deepscholar-bench/config.json \
  ./data/deepscholar-bench/papers.jsonl ./data/deepscholar-index
```

Preparation checks every input file and all three generated JSONL files against the hashes in [config.json](config.json). For an offline run, provide the downloaded CSV directory with `--benchmark-source` and the directory containing the Parquet shards with `--corpus-source`.

The corpus comes from a pinned, independently collected arXiv metadata snapshot. The adapter limits candidates to the configured subject categories and excludes papers whose latest revision is at or after the first benchmark paper’s publication. The archived screen applies category and title-and-abstract exclusions before indexing or prompting and omits five of 63 questions. The resulting 461,302 abstracts yield 461,595 Qwen-tokenized passages. The snapshot is released as CC0 metadata. Individual papers retain their own licenses. [arXiv metadata snapshot](https://huggingface.co/datasets/librarian-bots/arxiv-metadata-snapshot/tree/c428226b689a0e17db2cd55265133b9eca15d97f)

## Score

The 58-question cohort includes 57 questions with partial reference labels. There are 685 labeled question-paper pairs and 640 of them are present in the frozen corpus. Keep all labeled pairs in the denominator, including the 45 pairs whose paper is absent. Leave the unlabeled question out of the macro average. For each rank cutoff, map valid retrieved passage IDs from the final answer to paper IDs, de-duplicate papers in citation order and divide the number of matching labels by the number of gold references.

| Model | Partial reference recall@5 | Partial reference recall@10 |
| --- | ---: | ---: |
| SMITH-Exp v1 | 13.47% | 17.91% |
| DeepSeek-V4.1-Flash-1214 | 21.09% | 29.51% |

These scores measure the screened, abstract-only experiment on a fixed corpus. The upstream leaderboard uses a broader open-web setting.
