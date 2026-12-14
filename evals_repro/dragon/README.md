# DRAGON 1.15.0

This reproduces the 100-query retrieval cohort over the full 542-text Russian
news corpus from [DRAGON](https://github.com/RussianNLP/DRAGON). The cohort was
frozen across question types by ascending Qwen3-Embedding-4B baseline
Recall@10, then ascending MRR@10 and lexical query ID.

Run these commands from the repository root.

```bash
python evals_repro/dragon/prepare.py --out repro/dragon
python evals_repro/build_index.py evals_repro/dragon/config.json repro/dragon/papers.jsonl repro/dragon-index
```

Preparation fetches the four immutable Hub parquet snapshots and verifies
their checksums. The upstream `private-qa` and `private-texts` snapshot names
refer to the scoring split. It validates question and text identity between
the two ID namespaces and joins labels to public text IDs. To prepare
offline, give `--source-dir` a directory containing the four parquet files
named by Hub repository basename, such as
`hist-rag-bench-public-questions.parquet`.

Use `questions.jsonl` as agent input, `papers.jsonl` for indexing, and
`qrels.jsonl` for scoring. Build one normalized Qwen3-Embedding-4B vector per
public news text with an empty document prefix and a 2,048-token limit.
Embed search queries with the same encoder and an empty query prefix. Limit
agent-visible snippets to 2,048 retriever tokens. Preserve numeric public
text IDs in both tool results and final citations.

The paired retrieval protocol used the v4.3 prompt with corpus-ID-only
answers, at most six searches and ten hits per search. For each query, score
the first ten final cited IDs against the gold public IDs. Report macro
Recall@10 and MRR@10 over the 100 frozen queries, with empty rankings
contributing zero.
