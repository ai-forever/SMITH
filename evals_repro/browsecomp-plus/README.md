# BrowseComp-Plus

This recipe uses all **830** questions in the [official test split](https://huggingface.co/datasets/Tevatron/browsecomp-plus/tree/144cff8e35b5eaef7e526346aa60774a9deb941f) and the [100,195-document corpus](https://huggingface.co/datasets/Tevatron/browsecomp-plus-corpus/tree/b27b02bc3e45511b8b82a13e6f90ce761df726f6). The query, corpus and vector revisions are independent pins in `config.json`.

## Prepare and import the index

From the repository root, use `pyarrow` and `huggingface_hub` from the shared reproduction requirements.

```bash
bcp_local="$(mktemp -d)"
python evals_repro/browsecomp-plus/prepare.py "$bcp_local/bundle"
python evals_repro/import_index.py evals_repro/browsecomp-plus/config.json \
  "$bcp_local/bundle/papers.jsonl" "$bcp_local/index"
```

Preparation reads the corpus document IDs and title/body text. It uses the official XOR procedure locally on query text and the document IDs in the two label tiers. The published answers, inline labeled document text, URLs and negative lists are excluded from the conversion. Keep the decoded bundle on the evaluation machine and out of shared repositories, model training data and public logs. The script can use pre-downloaded pinned artifacts with `--cache-dir` and `--local-files-only`. [Official preparation instructions](https://github.com/texttron/BrowseComp-Plus#download-the-dataset)

The bundle contains `papers.jsonl`, `questions.jsonl`, `qrels_evidence_docs.jsonl` and `qrels_gold_docs.jsonl`. Each qrels file contains the released positive IDs for one of the two label tiers. Keep both label files outside the model-facing inputs. The index importer reuses the four [published Qwen3-Embedding-8B vector shards](https://huggingface.co/datasets/Tevatron/browsecomp-plus-indexes/tree/b3f37f70c33829eb09d04784a54277a31871fd63/qwen3-embedding-8b), preserving document IDs. Use the query instruction in `config.json` and the matching pinned embedder at retrieval time.

## Legacy release metric

The SMITH-v1 release comparison uses **macro Recall@10 against the evidence-docs tier**. For each query, place the agent's submitted IDs first in their submitted order, then append the one-shot dense retrieval ranking for the original question. Deduplicate IDs while preserving their first occurrence and retain the first ten. The score for each query is the number of these IDs found in the released evidence-docs list divided by the size of that list. Average over all 830 questions. The embedder-only baseline scores the original-question retrieval ranking directly. The gold-docs tier can be reported separately. [SMITH-v1 release](https://huggingface.co/ai-forever/SMITH-Exp/tree/v1) · [BrowseComp-Plus label definitions](https://github.com/texttron/BrowseComp-Plus#evaluating-retrieval-effectiveness)

The legacy run used SMITH v4.3 with an IDs-only final-response tool, at most 25 searches, at most 10 snippets per search, and the remaining search count visible to the agent. Apply the same corpus and visible snippet length to both models. The published comparison used DeepSeek V4.1 Flash-1017.
