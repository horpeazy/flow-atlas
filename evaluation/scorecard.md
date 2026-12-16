# n8n support retrieval scorecard

**Corpus:** n8n documentation commit `115fb52f4080da31c411ca4e88ac9cb339b81eeb`; 1,531 indexed pages and 12,657 chunks after removing front matter and external includes. **Evaluation:** 12 source-checked development cases (10 answerable, two unanswerable) and four fresh holdout cases (three answerable, one unanswerable). Cases were assembled with AI-assisted source inspection; independent human review is still needed before treating these as accuracy estimates.

## Development comparison, top 3

| Strategy | Exact evidence Hit@3 | Source page Hit@3 | Exact evidence MRR | p50 retrieval | p95 retrieval | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Semantic | 8/10 | 10/10 | 0.533 | 1.30 s | 1.64 s | 0/12 |
| Hybrid BM25 + vector | 7/10 | 8/10 | 0.650 | 1.35 s | 3.94 s | 0/12 |
| CrossEncoder rerank | 7/10 | 8/10 | 0.650 | 1.42 s | 10.97 s | 0/12 |

The rerank p95 includes model startup. Twelve cases are too few for a broad performance claim. Exact evidence metrics use source-checked chunk IDs; source-page metrics count any chunk from the referenced page. Both views matter because a page can span several chunks. Hybrid improved rank on some exact-term cases but missed two relevant pages that semantic found. **Semantic remains the default** because it had the highest source coverage and simpler latency profile on this set.

## Final guarded holdout

The semantic strategy answered all three answerable cases and abstained on the private-instance password request: **3/3 accepted answers, 1/1 correct abstention, 0/4 errors**. Source-page and exact-evidence Hit@3 were both **3/3**. These outcomes measure workflow status and source retrieval, not independent human verification of every generated claim. The final holdout was run once after the default strategy and workflow changes were selected.

An earlier four-case holdout exposed two defects and was moved into development: a request for an actual private workflow ID received a generic answer, and one structured judge response exceeded its token cap. The router now returns `private_data_unavailable` without retrieval or generation for requests for private instance values. The judge token cap was raised from 180 to 350. Both were confirmed in a replay before selecting the fresh final holdout.

## Reproduce and limits

See the [evaluation instructions](README.md). Raw per-case reports are generated under `evaluation/results/` and excluded from Git because they include retrieved passages and generated answers. Future work: independent human case review, larger and more diverse questions, version-conflict cases, calibrated answer-support scoring, token cost capture, and latency measurement under concurrent traffic.
