# n8n support evaluation

`n8n_cases.json` contains 16 source-checked cases tied to documentation commit `115fb52f4080da31c411ca4e88ac9cb339b81eeb`: 12 development cases and four final holdout cases. The first four holdout cases exposed workflow defects and were moved into development before the final assessment. The evidence chunks were selected from the pinned source. These cases were assembled with AI-assisted source inspection and still need independent human review before making an accuracy claim.

Build the index first (see the project README), then run comparable retrieval experiments:

```bash
python -m flow_atlas.evaluation.evaluation_pipeline benchmark --strategy semantic --split dev --cases evaluation/n8n_cases.json --output evaluation/results/n8n-semantic-dev.json
python -m flow_atlas.evaluation.evaluation_pipeline benchmark --strategy hybrid --split dev --cases evaluation/n8n_cases.json --output evaluation/results/n8n-hybrid-dev.json
python -m flow_atlas.evaluation.evaluation_pipeline benchmark --strategy rerank --split dev --cases evaluation/n8n_cases.json --output evaluation/results/n8n-rerank-dev.json
```

Each report records the active collection, source commit, case count, errors, per-case retrieved IDs and source paths, and metric denominators. Chunk Hit@k and MRR require exact evidence chunks; source Hit@k and source MRR allow another chunk from the same source page. Both views matter because a page can span several chunks. Unanswerable cases are excluded from retrieval averages and should be assessed with `--generate --guarded` for correct abstention. `--ragas` adds optional offline model-based scoring.

Run `--split holdout` once after selecting a default strategy. Do not tune the default on the holdout. A source update or rechunking invalidates these chunk IDs; recheck the evidence before comparing new results.

Every chat submission writes metadata to `runtime/observability.sqlite`, including failures, stage timing, model usage, cost estimates, and retrieved source IDs. Raw questions, answers, and passages are excluded. `RAG_EVAL_CAPTURE=1` optionally retains the older `evaluation/interactions.jsonl` output. The chat UI does not capture question or answer text for review. The permission-restricted `evaluation/review_interactions.jsonl` store and `record_review_interaction()` helper remain available for an explicit, consented offline review workflow. Redaction is best effort; users should not submit credentials or customer data. `triage` reads SQLite by default, joins consented review text by request ID when present, and flags failures and retries. A candidate is never ground truth until independently reviewed against its source.

```bash
python -m flow_atlas.evaluation.evaluation_pipeline triage
python -m flow_atlas.evaluation.evaluation_pipeline purge-review --request-id REQUEST_ID
python -m flow_atlas.evaluation.evaluation_pipeline purge-review --older-than-days 30
```

The purge command removes matching records from both the review store and candidate queue. Run the 30-day purge as a local maintenance step; this demo has no background scheduler.
