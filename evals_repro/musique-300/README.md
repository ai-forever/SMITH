# MuSiQue-300

This recipe uses the pinned [MuSiQue answerable release](https://huggingface.co/datasets/bdsaglam/musique/tree/22873a405dd809893b22ada0b499299fb612d2df).
The validation cohort contains the lexicographically first 100 two-hop, 75
three-hop topology 1, 25 three-hop topology 2, and 50/25/25 four-hop topology
1/2/3 queries. The searchable corpus uses the validation and training
paragraphs independently of that question selection.

From the repository root, after installing the [shared requirements](../README.md):

```bash
python evals_repro/musique-300/prepare.py --out artifacts/musique-300
python evals_repro/build_index.py evals_repro/musique-300/config.json \
  artifacts/musique-300/papers.jsonl artifacts/musique-300-index
```

Preparation collapses whitespace in titles and paragraphs and embeds
`title. paragraph`. It reads validation first, in release order, then reads
training in four interleaved partitions in partition order. Exact-text
deduplication keeps the first paragraph ID for each text. Validation positives
come from upstream `is_supporting`; they are mapped to the retained IDs before
scoring. The recipe checks the ordered SHA-256 of all 101,958 index IDs, and
all 900 positive judgments point to indexed paragraphs.

Use the query instruction in `config.json` with Qwen3-Embedding-4B and search
the flat inner-product index. Keep the final submitted paragraph ranking
ordered, resolve any application-specific ID aliases before scoring, and
compute macro Recall@10 over the 300 questions against `qrels.jsonl`. The
`subset` field records the topology.

The release used v4.3 citation-only, six searches, up to 10 hits per search,
and a visible remaining search count. See the [release tag](https://github.com/ai-forever/SMITH/tree/v1).
