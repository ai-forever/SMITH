# LitQA2-FullText-Search on a reviewed PMC panel

This experiment uses eight screened questions from the official 75-question
LitQA2-FullText-Search test split. It pairs SMITH-v1 and DeepSeek-V4.1-Flash-1214
on the same passages and question inputs. The corpus is a frozen panel of
open-access papers from PMC Large. Its electronic-publication cutoff of
2024-10-17 approximates AstaBench's insertion cutoff. The appropriate comparison
is between the two runs on this panel. The AstaBench leaderboard uses a
different corpus and a top-30 paper-ranking operating point.

The NCBI PMC title queries in `catalog_criteria.json` define the candidate panel
independently of the benchmark's target paper IDs. The panel was narrowed by
publication date and subject scope, then checked against the pinned full-text
snapshot for availability, title, source license, date and subject. The
`accepted_metadata.json` file freezes the approved selection for reproduction.
The release distributes bibliographic identifiers and metadata. Article text is
available from the pinned source with per-article licenses recorded in each
reconstructed paper record.

## Prepare and index

Run from the SMITH checkout root with Python 3.11 or later and PyArrow. The
shared index builder's requirements are in the [reproduction overview](../README.md).

```bash
python evals_repro/litqa2-fulltext-search/prepare_bundle.py \
  ./litqa2-pmc-bundle --cache ./litqa2-pmc-cache
python evals_repro/build_index.py \
  evals_repro/litqa2-fulltext-search/config.json \
  ./litqa2-pmc-bundle/papers.jsonl ./litqa2-pmc-index
```

Preparation range-reads the approved articles from the pinned PMC Large JSONL,
checks the output hashes, and emits `papers.jsonl`, `questions.jsonl`, and
`qrels.jsonl`. In-progress article results persist in the specified cache.
The qrels use PMCIDs cross-referenced to the official Semantic Scholar Corpus
IDs. Missing target papers remain in the qrels and count toward the denominator.
Keep qrels separate from the model input.

## Evaluation details

Use the model revisions, embedder, text window, search prompt, decoding and
tool policy specified in [config.json](config.json). The AIJ search agent uses
the SMITH v4.3 prompt with the citations-only answer tool. It can call
`search_index` at most 25 times, with up to 10 passages visible per call and
no remaining-step count.

For Recall@10, keep citations to tool-observed passages, map passage IDs to
papers, and retain the first occurrence of each paper. Check whether the gold
paper appears among the first ten papers. Average across all eight questions
and score failed traces as zero.

## Observed results

The frozen panel contains 99 papers. One target is reachable across the eight
questions, so macro paper Recall@10 has a ceiling of 12.5%. Both models found
that target and completed all eight traces.

| Model | Paper Recall@10 |
| --- | ---: |
| SMITH-v1 | 12.5% |
| DeepSeek-V4.1-Flash-1214 | 12.5% |

## Sources

- [LitQA2-FullText-Search task and scoring](https://github.com/allenai/asta-bench/blob/b0f436711e052cec1f216c296e804c70e4ec529b/astabench/evals/paper_finder/task.py)
- [LAB-Bench LitQA2 questions](https://huggingface.co/datasets/futurehouse/lab-bench/tree/5c77cec648430f30611808808861eb86f81d5eaa/LitQA2)
- [PMC Large snapshot](https://huggingface.co/datasets/nefelipar/pmc-large/tree/4cc72d8582650e206f1daedcc574aa5c72c705a6)
- [NCBI PMC bibliographic metadata](https://pmc.ncbi.nlm.nih.gov/tools/get-metadata/)
