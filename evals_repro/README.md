# SMITH evaluation recipes

Each recipe pins the upstream data and describes how to rebuild the question
cohort, retrieval index and relevance labels for one evaluation. Run the
commands from the repository root in Python 3.11 or 3.12.

| Benchmark | Evaluation cohort | Relevance signal |
| --- | --- | --- |
| [MuSiQue-300](musique-300/README.md) | 300 stratified validation questions | Gold paragraphs |
| [BrowseComp-Plus](browsecomp-plus/README.md) | 830 test questions | Document qrels |
| [TRuST](trust/README.md) | 324 test questions | Document qrels |
| [DRAGON](dragon/README.md) | 100 hard questions | Document qrels |
| [RUMBA](rumba/README.md) | 157 hard Russian questions | Session qrels |
| [DeepScholar-Bench](deepscholar-bench/README.md) | Screened arXiv subset | Partial reference sets |
| [ScholarQA-CS2](scholarqa-cs2/README.md) | Legacy development pilot | Frozen necessary facts |
| [ResearchQA](researchqa/README.md) | Pre-2022 atmospheric-science corpus pilot | Frozen necessary facts |
| [PaperFindingBench](paperfindingbench/README.md) | 126 screened test questions | Document qrels and semantic criteria |
| [LitQA2-FullText-Search](litqa2-fulltext-search/README.md) | Screened PMC full-text pilot | One gold paper per question |

## Setup

```bash
python -m pip install -r evals_repro/requirements.txt
```

Preparation writes user-selected output directories. Store generated files
outside version control and follow the source datasets' terms. Install a
CUDA-enabled PyTorch build for GPU encoding, or pass `--device cpu` to the
builder for float32 CPU inference. CPU and CUDA kernels can differ
numerically. Builds use exact flat inner-product search. Plan RAM and disk
for roughly four bytes per dimension per indexed row, plus the corpus and
temporary inputs. The released-vector recipes reuse published embeddings.

## Artifacts and scoring

`questions.jsonl` contains the question ID and text. Keep `qrels.jsonl`,
other relevance tiers and frozen judge facts away from the evaluated model.
Use the recipe's query encoder revision, tokenizer, query instruction, and
any per-question corpus constraint. In rebuilt indexes, FAISS row `i` maps to
line `i+1` of `passages.jsonl`. In imported indexes it maps to line `i+1` of
`index_ids.jsonl`, which joins to the prepared corpus by ID.

The shared scorer accepts JSONL prediction records with `id`, ordered
`citations`, and the union of `retrieved` passage IDs. Mark an invalid run
with `"failed": true`. For recipes using baseline promotion, add the ordered
`baseline` hits from a single search with the original question and pass
`--promote`. The scorer filters citations against what the model saw,
collapses passages to their parent IDs before the metric cutoff, and keeps
unreachable gold in the denominator. The optional `--citation-cap` limits the
raw final citation list before filtering and collapse.

```bash
python evals_repro/score.py artifacts/musique-300/qrels.jsonl \
  artifacts/musique-300-index/passages.jsonl artifacts/predictions.jsonl --k 10
```

The [SMITH-v1 release tag](https://github.com/ai-forever/SMITH/tree/v1) describes
its citation-only protocol and visible search budget. The science pilots use
v4.3 citation-only, up to 25 searches, at most 10 hits per search, temperature
0, and a hidden remaining-search count. For those pilots use
[SMITH-v1](https://huggingface.co/ai-forever/SMITH-v1/tree/d014aeb0b1d90b22d27ba9f7603894025c056640)
and [DeepSeek V4.1 Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe)
at the revisions given in the individual configs. Collapse question whitespace
before model inference. For necessary-fact evaluation, follow the benchmark's
blinded judging instructions.
