# ScholarQA-CS2

This reproduction uses 13 reviewed questions from the [public ScholarQA legacy
development release](https://github.com/allenai/asta-bench/blob/b0f436711e052cec1f216c296e804c70e4ec529b/astabench/evals/sqa/data.json)
and 461,302 arXiv titles and abstracts from the shared DeepScholar-Bench
corpus. The corpus freezes revisions before April 8, 2025 at 16:56:10 UTC.
The experiment measures evidence retrieval for this pilot. The full AstaBench
test uses different rubrics, corpus access and scoring.

## Prepare and replay

From the repository root, prepare the DeepScholar-Bench corpus first.

```bash
python evals_repro/deepscholar-bench/prepare.py --output repro/deepscholar --cache-dir repro/downloads
python evals_repro/scholarqa-cs2/prepare.py --shared-papers repro/deepscholar/papers.jsonl --output repro/scholarqa
python evals_repro/build_index.py evals_repro/scholarqa-cs2/config.json repro/scholarqa/papers.jsonl repro/science-index
```

Reuse the DeepScholar index if already built with the same corpus and index
settings. The adapter verifies the released corpus and legacy source hashes.
The outputs are `papers.jsonl` with `paper_id`, `title` and `text`,
`questions.jsonl` with `id` and `question`, and the separately pinned
`facts.jsonl`. Pass only the question text to each retrieval agent.

Run each question independently with the [SMITH harness](../../AGENTS.md).
The paired pilot used the v4.3 prompt, the
`custom_tool_strategy_corpus_ids_only` final response and v2 search
observations. Both models used 25 allowed searches, at most 10 results per
search, and no search countdown in the conversation. Serve the pinned weight
revisions [SMITH-Exp](https://huggingface.co/ai-forever/SMITH-Exp/tree/d014aeb0b1d90b22d27ba9f7603894025c056640)
and [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe).

## Judge retrieved evidence

The frozen key has 24 necessary facts across six questions. Seven of the
13 pilot questions had no defensible jointly necessary key within the
reviewed scope. The key was built from primary literature before either run,
and each fact has source URLs for provenance.

For every scored question and run, assign a random packet identifier and
give an independent `gpt-6.1-terra` judge the question, fact IDs and claims,
and the exact passages visible to the agent across all searches. Include the
passage IDs. Keep the model identity and key source URLs out of this packet.
Treat the evidence as data and resolve each claim using only text in the
packet.

Have the judge give each fact one verdict of `supported`, `missing`, or
`contradicted`. Support requires one or more visible passage IDs that
jointly establish the claim. Validate that the verdicts cover every frozen
fact exactly once and that every cited ID appeared in the packet.

A question's fact recall is its supported-fact count divided by its frozen
fact count. Report the mean across the six keyable questions and the
fraction of those questions with every fact supported. Missing or failed
runs contribute zero. Report the denominator alongside either metric.
