# RUMBA Russian hard157

This reproduces the FRIDA512 message-pair index for the fixed 157-question
Russian [RUMBA](https://github.com/ai-forever/RUMBA) cohort. Its atemporal
questions exclude Abstention, DeleteInfo, and queries with later conversation
sessions. The cohort was selected by incomplete session recall@10 from an
earlier Qwen3-Embedding-4B baseline.

Run these commands from the repository root.

```bash
python evals_repro/rumba/prepare.py --out repro/rumba
python evals_repro/build_index.py evals_repro/rumba/config.json repro/rumba/papers.jsonl repro/rumba-index
```

Preparation verifies the pinned upstream Russian LoCoMo-format JSON and
extracts 18,279 user/assistant message pairs over all dialogues. Give
`--source-file` a local copy of that snapshot to prepare offline. The
prepared files contain questions, pair rows, and separately scored parent
session qrels. No question dates or session timestamps are included in model
inputs.

Embed each pair exactly as its `text` field, using normalized 1,536-dimensional
[FRIDA](https://huggingface.co/ai-forever/FRIDA/tree/850455b605544a944739b25f81ddf812b6e3d0d5)
Sentence Transformer vectors. FRIDA uses its first-token pooling and a
512-token encoder limit. The released document and query settings use empty
prefixes. Search results show pair text with the 16,384-token display cap.
The numeric passage IDs are the zero-based ranks of original pair IDs in
lexical order.

For every agent and baseline search, restrict FAISS results to the question's
`user_id` before taking the top ten pairs. In `papers.jsonl`, an eligible
`parent_id` starts with `rumba:ru:<user_id>:session:`. The shared index stores
that same parent ID as `paper_id` in its passage map. To filter a global flat
index, retrieve enough hits to get ten for the designated user or exhaust
the index. Pass only the question text and eligible search hits to the agent.

Use v4.3 corpus-ID-only answers and a 25-search cap. Map final cited pair IDs
to parent sessions and deduplicate in first-citation order. Report macro
Recall@10 using the set of cited parent sessions and each query's released
session qrels. Empty or failed rankings contribute zero.
