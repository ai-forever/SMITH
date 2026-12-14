# PaperFindingBench

The screened test cohort contains 126 of the 267 official questions. It includes 32 specific-paper, 35 metadata, and 59 semantic-search queries. The experiment uses one frozen abstract index for both models. [PaperFindingBench task and scoring](https://github.com/allenai/asta-bench/blob/b0f436711e052cec1f216c296e804c70e4ec529b/astabench/evals/paper_finder/README.md)

## Prepare the data and index

Run from the repository root with Python 3.11 or later and the [shared dependencies](../requirements.txt). Sign in to Hugging Face with an account that has accepted the AstaBench dataset terms. Preparation uses the authenticated Hugging Face SDK for the test split and downloads about 7 GB of public Parquet shards for the corpus. [Gated AstaBench task files and terms](https://huggingface.co/datasets/allenai/asta-bench/tree/a600dc767f850385f4664772e3ba7a7f8be17d5e/tasks/paper_finder_bench)

```bash
hf auth login
python evals_repro/paperfindingbench/prepare.py --output ../smith-repro-data/paperfindingbench
python evals_repro/build_index.py \
  evals_repro/paperfindingbench/config.json \
  ../smith-repro-data/paperfindingbench/papers.jsonl ../smith-repro-data/paperfindingbench-index
```

[config.json](config.json) pins the task file, selected test row positions, every corpus shard, embedding model, and expected output hashes. For offline preparation, pass the authorized task JSON via `--benchmark-source` and the directory of verified Parquet files via `--corpus-source`. Keep the generated test questions, references, qrels and judging records private under the AstaBench terms. Give the agent only the `question` field of each question row. The `reference` field and qrels are for scoring.

This corpus uses a public metadata and abstract mirror of the November 3, 2026 Semantic Scholar bulk release. The screen selects independently of the questions' gold documents. It keeps general ML, NLP, information retrieval and computer vision papers from the configured fields and venues or arXiv, with the configured topic exclusions. A paper must have a title and abstract and an exact publication date before June 1, 2025, or a year through 2024 when the date is missing. AstaBench uses an earlier insertion cutoff in its own search interface. This variant has 15,792 papers and 15,901 passages. Searchable text contains the title, up to 25 authors, date or year, venue, and abstract. Citation edges and historical citation counts are unavailable for this variant. [Tablinum redistribution of Semantic Scholar metadata](https://huggingface.co/datasets/tablinum/tablinum-s2-papers/tree/f0e56274de2bf7b3c105b33c52a9cf3acc784c10)

## Run and score

Use this checkout's search harness with the model and agent settings pinned in [config.json](config.json). Use the same Qwen3-Embedding-8B revision and query prefix as the index. The experiment uses the v4.3 prompt, the `search_index` tool and the citations-only `answer` tool. Allow 25 searches with up to 10 passages per search and keep the remaining budget out of the model's messages. Apply the ten-citation cap for serving backends that support the constraint. Record the ranked answer citations and model-visible search passages. [SMITH harness integration](../../AGENTS.md)

For labeled questions, discard final citations to passages absent from the model's search observations. Map the remaining passages to paper IDs and de-duplicate papers in citation order. Compute macro recall@5 and recall@10 within each label subset. Use all originally labeled papers in each denominator, including absent papers. The semantic subset's document labels are partial. Across all label subsets, 19 of 832 gold query–paper pairs are reachable in the screen and 737 are absent from the source mirror. Treat document results as a comparison on this corpus, with a low recall ceiling.

For the 59 semantic questions, freeze the positive relevance criteria from the pinned task rubric before viewing traces. Give the masked gpt-6.1-terra judge the question, criteria, and exact observed text behind the first ten final passage citations, grouped by paper ID. Ask it to identify the single paper supporting the largest number of criteria and break ties in citation order. A criterion counts only when the cited passages from that paper jointly establish every material detail. Average the supported fraction per question and report the fraction of questions with all criteria supported. A failed trace or a prediction without eligible cited evidence contributes zero. This measure scores relevance evidence of returned papers. AstaBench's official adjusted F1 uses its own relevance grader and estimates the total number of relevant documents.

## Results

| Model | Specific recall@5 / @10 | Metadata recall@5 / @10 | Semantic known-reference recall@5 / @10 | Semantic criterion recall | All semantic criteria supported | Failed traces (126) | Failed semantic traces (59) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SMITH-v1 | 12.50% / 12.50% | 0.86% / 0.86% | 9.09% / 9.09% | 63.08% | 47.46% | 17 | 12 |
| DeepSeek-V4.1-Flash-1214 | 16.67% / 16.67% | 1.12% / 1.12% | 9.09% / 9.09% | 79.41% | 55.93% | 14 | 0 |

Document results use the final ranking after visible-citation validation. Semantic criteria use the first ten final passage citations.
