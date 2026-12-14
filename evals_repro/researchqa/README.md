# ResearchQA atmospheric-science pilot

This pilot uses five atmospheric-science questions from the [official ResearchQA
test release](https://huggingface.co/datasets/realliyifei/ResearchQA/tree/bf8a4cfef073ecfc0275c57acf8ca960e4dc79d6)
and 18,009 pre-2022 paper abstracts. Three questions share a source survey, so
the results describe this small cohort. The five questions are dated in
2022–2023. An earlier Swiss Alps question was left outside this cohort to keep
one historically valid index for all five. The official retrieval experiments
used a broader Google Scholar corpus. [ResearchQA methodology](https://arxiv.org/html/2509.00496#S4)

## Prepare the corpus

Use Python 3.11 or later with `pyarrow` and `huggingface_hub`. From the
repository root, run the following.

```bash
python evals_repro/researchqa/prepare.py data/researchqa
```

The script verifies the official test artifact, then prepares the frozen corpus
from five [Crossref journal feeds](https://www.crossref.org/documentation/retrieve-metadata/rest-api/)
and a [pinned arXiv metadata snapshot](https://huggingface.co/datasets/librarian-bots/arxiv-metadata-snapshot/tree/c428226b689a0e17db2cd55265133b9eca15d97f).
It can use local copies of the benchmark JSON and arXiv Parquet shards with
`--questions` and `--arxiv-dir`. Add `--mailto` to identify a contact address
to Crossref. The first run may download several gigabytes of arXiv data.

The original collection selected papers independently of the rubrics. It used
journal articles and primary-category arXiv atmospheric abstracts through
December 31, 2021, subject to declared CC BY, CC BY-SA or CC0 licenses, a
title and abstract safety screen, and exclusions for source-survey leakage.
DOIs are deduplicated and the journal record takes precedence.

The compressed corpus lock records the original row order, each DOI, its
source locator, its declared license URL and its normalized paper-row SHA-256.
The live Crossref API is mutable. Preparation succeeds only if every
title and abstract matches the frozen lock and the combined checksum in
`config.json`. If Crossref has changed a record, a mirror of the original
records can be supplied as `--papers PATH` and is subject to the same checks.
A historical abstract archive is not bundled, so reconstruction can become
unavailable if neither the live feeds nor a mirror can recover an exact row.

The output directory contains these JSONL files.

- `papers.jsonl` contains `paper_id`, `title` and `text`.
- `questions.jsonl` contains `id` and official question text.
- `facts.jsonl` contains the separate, frozen fact key.
- `qrels.jsonl` contains one partial label set. Neither of its two known
  papers appears in the frozen corpus, so use fact recall for comparison.

## Build the retrieval index

```bash
python evals_repro/build_index.py evals_repro/researchqa/config.json \
  data/researchqa/papers.jsonl data/researchqa-index
```

The config pins Qwen3-Embedding-8B and the query instruction. The experiment
uses title-aware 512-token chunking with 64-token overlap and a normalized
inner-product index. The frozen corpus produced 22,870 passage rows. Run both
models on the same passages and only the five question IDs and texts. Use the
SMITH v4.3 search protocol with up to 25 searches, up to 10 snippets per search,
and an IDs-only final-response tool. Keep the remaining search count hidden.

## Judge retrieved evidence

The 35 necessary facts were fixed by `gpt-6.1-terra` before model inference
and carry one-based pointers to the official rubric items. For each
question and run, give the judge the question, frozen facts and exact passage
texts exposed in the search responses. Use opaque submission labels. Exclude
model metadata, chain of thought, and evidence the agent never saw. Count a
fact as supported when one or more provided passages entail it. Require the
judge to return the supporting passage IDs. Record insufficient evidence as
missing and explicit refutation as contradicted.

Compute each question's fraction of supported facts and average those fractions
over the five fixed questions. Assign zero on a failed or missing trace and
report failure counts. All-facts coverage is the proportion of questions with
every required fact supported. Use the same key and judging criteria for both
models. Model sampling and judge variation can change the repeated scores.

| Model | Macro fact recall | All facts supported | Failed traces |
| --- | ---: | ---: | ---: |
| SMITH-v1 | 49.05% | 0/5 | 0/5 |
| DeepSeek-V4.1-Flash-1214 | 40.71% | 0/5 | 0/5 |
