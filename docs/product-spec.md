# Spec: n8n operations support assistant

**Status:** Local assistant, bounded planning, and single-instance deployment controls implemented. Public launch remains gated on a domain, TLS certificate, provider spend controls, license review, dependency risk review, restore rehearsal, and human evaluation.
**Scope:** Provide Flow Atlas, a read-only assistant for people operating n8n workflows, on a single hosted instance for public visitors. Preserve the reproducible local application and a bounded path for multi-step design questions without adding provider calls to ordinary questions.
**Design context:** [System design](system-design.md) · [Production design review](design-review.md)

## 1. Objective and users

An operations or support engineer can ask how to configure, operate, or troubleshoot n8n and receive a concise answer backed by links to the official documentation. They can also ask for a multi-step workflow design and receive an actionable, evidence-grounded plan with assumptions and clearly identified gaps. The assistant must disclose when the indexed documentation does not support a capability, especially when product version or Cloud versus self-hosted deployment changes the instructions.

This is a conversion of the existing Python application. Keep its ingestion, retrieval, guarded-answer, evaluation, and Streamlit architecture where useful. Replace the NASA corpus, terminology, fixtures, and claims. The engineering result should be demonstrable through a repeatable index build, reviewed questions, a strategy comparison, and captured failure cases.

### Assumptions

1. The initial corpus is a pinned Git commit from the [official n8n documentation repository](https://github.com/n8n-io/n8n-docs), not a live crawl. Preserve its license and source attribution after checking the license at the chosen commit.
2. The application is an independent documentation assistant, with no n8n account access, workflow execution, or user data ingestion.
3. Python, Streamlit, OpenAI embeddings and generation, and local Chroma remain the first-release stack. A replicated or account-connected deployment is outside this release.
4. Semantic search is the baseline. Hybrid search and reranking are candidates to evaluate, not presumed improvements.
5. The public release runs one application instance behind a TLS proxy, with metadata-only telemetry and server-side request admission.
6. The planned-answer path is a design extension to the existing read-only assistant. It reuses the router call and pinned index; it does not connect to or modify a user's n8n instance.
7. A broad request should receive an explicit, configurable blueprint when safe assumptions suffice. Clarification comes first only when a missing choice prevents a useful or safe plan.

The implementation uses `flow_atlas/ingestion/n8n_ingest.py` as the index builder; `flow_atlas/ingestion/embedding_pipeline.py` is a compatibility entry point. The source-checked benchmark contains 12 development cases and four fresh holdout cases. The cases need independent human review before the project can claim measured answer accuracy. The [scorecard](../evaluation/scorecard.md) records observed results and one failure-driven workflow change.

## 2. User journeys and required behavior

| ID | Journey | Acceptance criteria |
| --- | --- | --- |
| U1 | Ask a supported setup or troubleshooting question | Show an answer with numbered citations linked to the actual indexed n8n pages; show the corpus revision. Each citation resolves to one retrieved chunk and its source URL. |
| U2 | Ask about a specific node, setting, or error string | Search can use both semantic similarity and exact terms. Results retain page title and heading. The user can inspect the cited sources. |
| U3 | Ask an ambiguous question | If deployment type or version materially changes the answer, ask for that detail or state the assumption clearly. Never merge conflicting instructions into one answer. |
| U4 | Ask an unsupported or out-of-scope question | Abstain when documentation is insufficient. Decline unrelated factual topics without claiming to search external sources. |
| U5 | Continue a conversation | Use recent history only to resolve references in the current question; retrieved evidence for the current answer still comes from the active index. |
| U6 | Submit feedback and revisit chats | Record every submitted interaction's operational metadata and optional thumbs feedback. After the first message, save question, answer, and source text automatically in that browser profile's local storage. Show the current chat in the sidebar and allow reopening or deletion without registering. Server-side telemetry excludes raw chat text. A separate consented offline workflow can add redacted text for review. A candidate requires human evidence review before it becomes a benchmark case. |
| U7 | Ask for a multi-step workflow design, such as a sales agent | Route to a bounded planning path. Break the goal into at most four evidence questions, retrieve for each, and return an ordered blueprint with citations, assumptions, required user choices, and any unsupported steps. Do not reject the entire plan because one noncritical step lacks evidence. |
| U8 | Ask a simple question after a planning answer | Classify the current information need using recent history. Keep a factual follow-up on the single-question path unless it requires a new multi-step design. Do not run the planner just because earlier turns used it. |
| U9 | Ask for an unsafe or impossible plan | Do not fabricate n8n capabilities or claim to have built or deployed the workflow. Explain the unsupported core step or private-data limit and offer only supported alternatives. |

The chat view streams the final text in readable chunks after answer verification. Retrieval and verification remain behind a loading indicator so unverified documentation claims are not shown.

## 3. Source and index contract

- **Source selection:** Allowlist documentation paths from a pinned repository commit. Exclude non-documentation, generated artifacts, and pages that cannot be reliably mapped to a public source URL. Record the inclusion rule and commit SHA in a corpus manifest.
- **Parsing:** Preserve meaningful prose, headings, links, and code examples. Remove unsupported MDX directives or embeds as needed. Do not execute source content. Inspect a sample of parsed pages before indexing the corpus.
- **Chunking:** Use [`MarkdownHeaderTextSplitter`](https://reference.langchain.com/python/langchain-text-splitters/markdown/MarkdownHeaderTextSplitter) to retain section boundaries and [`RecursiveCharacterTextSplitter`](https://reference.langchain.com/python/langchain-text-splitters/character/RecursiveCharacterTextSplitter) for oversized sections. Chunk size and overlap are configuration values recorded in the manifest. Avoid splitting a command from the explanation that gives it meaning.
- **Chunk metadata:** Every chunk has a stable ID, source path, public URL, page title, heading path, source commit, content hash, and any explicitly documented version/deployment applicability. Missing applicability means “unspecified,” not “all versions.”
- **Embedding:** Use the existing OpenAI `text-embedding-3-small` path, batch requests, and record the model in the manifest. Reusing an index with a different embedding model is rejected.
- **Build and promotion:** Write a new staging collection. Verify source count, nonempty chunks, required metadata, valid source URLs, and benchmark references before making it active. A failed build leaves the previous active collection available. Store the active collection ID and manifest together so a response cannot mix revisions.
- **Attribution:** Show that the product is independent and link to the source repository and its license. Do not imply endorsement by n8n.

## 4. Retrieval and answer contract

### Implemented direct and single-question paths

1. Validate the input and resolve any stated deployment/version context.
2. Run semantic retrieval as the default baseline. Keep a single retrieval interface so the index backend can be changed without rewriting the answer workflow.
3. Provide a hybrid option using a [`bm25s`](https://bm25s.github.io/) lexical index over the **same active corpus**, dense retrieval from Chroma, and rank fusion. Exact terms such as node names and error strings must remain searchable. The lexical index must be rebuilt or invalidated when the active corpus changes.
4. Provide a rerank experiment using [`sentence-transformers` `CrossEncoder.rank`](https://www.sbert.net/docs/package_reference/cross_encoder/model.html) over a bounded candidate set. Record model name, candidate count, and latency. The deployed default changes only if held-out evidence supports it.
5. Apply metadata filters only where the source documents state applicability. If applicable instructions conflict, ask for context or abstain rather than selecting one silently.
6. Generate from retrieved evidence and return a cited answer. Validate that every displayed citation maps to a retrieved chunk and valid source URL. The existing model-based evidence and answer judges remain additional guards, with bounded retries; they are not treated as independent proof of truth.
7. On insufficient evidence, missing required context, a failed guard, or unavailable dependencies, return a clear uncertainty or error state. Do not claim a verified answer after a judge or retrieval failure.
8. Bound input length, retrieved context, candidate count, retries, model calls, and timeout. Record the stage that failed or fell back.

### Selective planning path

1. Extend the **existing structured router call** to return exactly one of `direct`, `private`, `single_rag`, and `planned_rag`. `direct` and `single_rag` must run their current provider-call and retrieval sequence without a planning call. Requests that ask for a design, comparison, or coordinated multi-step workflow use `planned_rag`. Routing uses recent history only to resolve the current turn's intent; it must not keep later simple follow-ups on the planning path automatically.
2. Generate one validated plan containing the user's goal, explicit assumptions, at most four component questions, and the evidence needed for each. State a useful default architecture when unspecified CRM, channel, or deployment choices can safely remain assumptions. Ask a focused clarification first only if the missing choice blocks a safe plan.
3. Retrieve from the same pinned corpus **per component**. Batch embeddings and vector queries where supported; bound lexical candidates and any reranking. Dedupe and diversify by page and heading so glossary entries and link-only “Related resources” passages cannot fill every evidence slot. Allow at most one bounded expansion for missing coverage using the existing embeddings. Keep chunk IDs, source URLs, source commit, and applicability attached to each component's passages.
4. Use one batched evidence-assessment call to build a matrix whose component status is `supported`, `partial`, `missing`, or `conflicting`; validate its chunk IDs and active commit deterministically. A plan step may cite more than one page. Factual claims about n8n behavior require indexed support; proposed workflow choices must be labeled as recommendations. Do not present a source link as support for a claim that appears only on another page.
5. Compose an ordered blueprint with purpose, components, implementation steps, citations, assumptions, and unresolved choices. If a component is missing, return the supported parts as an incomplete plan and identify that gap, including when the missing component is required. If sources conflict in a way that changes the recommendation, explain the limit or ask for the necessary context. The assistant cannot create, publish, or execute a workflow.
6. Run one verification pass for factual support, applicability, citation mapping, and plan completeness. A rejected generated plan becomes a deterministic evidence outline citing supported components, never an unverified blueprint or autonomous retry. Failure states distinguish `partial_plan`, `unverified_plan`, `insufficient_core_evidence`, `conflicting_evidence`, and dependency errors in telemetry and user-facing language.
7. Bound planning calls, component count, candidate count, and context size independently from the simple path. The implemented maximum is one route call, one planner call, four component questions, one batched embedding call, one batched evidence-assessment call, one synthesis call, and one verification call: at most six application-level provider calls. A 45-second elapsed check runs between stages; individual provider calls can exceed it. A hard wall-time and USD cap require additional work.

This path is a deterministic, inspectable workflow rather than a general-purpose autonomous agent. The current UI dispatches multi-step design requests to it; the release checks below still require measured evidence.

### Search backend decision

The first release uses the repository's local Chroma `PersistentClient` for a single-instance demo. This is **not** a claim that the local deployment meets multi-instance availability or operations requirements. Chroma also has [server and Cloud clients](https://docs.trychroma.com/docs/run-chroma/clients). A later hosted deployment may use Chroma Cloud, [Pinecone](https://docs.pinecone.io/guides/search/hybrid-search), or [Qdrant](https://qdrant.tech/documentation/search/hybrid-queries/) after comparing operational needs and measured retrieval results. Changing vendors is not an acceptance criterion for this conversion.

## 5. Evaluation and learning contract

- Replace NASA benchmark cases with **at least 12 reviewed n8n cases** spanning setup, node configuration, troubleshooting, exact error/setting names, Cloud versus self-hosted context, and unanswerable questions. Reserve **at least four** as a sealed holdout before tuning strategies. Each case records a question, expected answer or abstention, source page(s), applicability context, review status, and corpus commit. Chunk IDs may be added after indexing but must be revalidated after rechunking.
- Compare semantic, hybrid, and reranked retrieval on the same corpus and question set. Report Hit@k, Precision@k, Recall@k, MRR, case count, errors, latency, and model cost where available. Measure citation correctness, answer support, abstention, false acceptance, and false rejection on the reviewed answer cases.
- Show per-case results, including failures. Do not report an aggregate score without its denominator and error count. Run Ragas offline or on an explicitly sampled path; its scores are diagnostic, not ground truth.
- Store metadata for every submitted interaction in local SQLite with request ID, status, strategy, source IDs, retries, stage duration, token usage, estimated cost, and feedback. Store raw question/answer text only with separate consent in a restricted review store with a documented deletion path. Sample some apparently successful answers as well as failures. Human review is required before promotion to a regression case.
- Document at least one observed retrieval or answer failure and the evidence-led change made in response. If no strategy improves the holdout, retain semantic as the default and report that result honestly.
- Add at least **12 human-reviewed planning development cases and four separate human-reviewed holdout cases** across build-a-workflow, multi-system integration, ambiguous requirements, partial documentation, conflicting applicability, and impossible/private requests. The observed sales-agent question is a candidate for review, not automatic ground truth. Each case records expected components, required sources, allowable assumptions, required clarification, and expected partial or abstention behavior.
- Evaluate the four-way router separately with a confusion matrix, including simple follow-ups after planning answers. Track false escalation of simple questions and false routing of planning questions to `single_rag`. Compare the same warm-run set of at least 30 direct/single-question prompts before and after the change: no added provider call on those paths, and p95 latency no more than 10% above baseline under the same conditions. Report p50, p95, call count, and estimated cost even if the gate fails.
- Evaluate planned answers by expected-component coverage, evidence coverage per component, citation validity, unsupported-claim rate, useful handling of partial evidence, and whether assumptions and needed user choices are explicit. Report counts and per-case failures on development and untouched holdout sets. A model judge is diagnostic; human review determines whether a plan is useful and supported.

## 6. Technology and project structure

| Concern | First-release choice | Existing code to reuse or change |
| --- | --- | --- |
| UI | Streamlit | Adapt `chat.py`; move live Ragas scoring out of the normal response path. |
| Ingestion and chunking | Python + `langchain-text-splitters` | Adapt `flow_atlas/ingestion/embedding_pipeline.py`; replace NASA path rules and custom splitting. |
| Embeddings and generation | Official OpenAI Python SDK; Pydantic for structured model outputs | Reuse `flow_atlas/assistant/llm_client.py`, `flow_atlas/assistant/rag_workflow.py`, and embedding calls. |
| Planning workflow | Pydantic typed plan and evidence matrix; bounded OpenAI calls | Implemented in `flow_atlas/assistant/planned_workflow.py` and dispatched by `flow_atlas/assistant/rag_workflow.py`. |
| Vector store | Local Chroma | Reuse `flow_atlas/retrieval/rag_client.py`; add active-revision handling. |
| Lexical and hybrid retrieval | `bm25s` plus explicit rank fusion | Replace custom BM25 in `flow_atlas/retrieval/retrieval_strategies.py`; preserve comparable strategy outputs. |
| Reranking | `sentence-transformers` CrossEncoder, benchmark gated | Replace LLM-based ordering in `flow_atlas/retrieval/retrieval_strategies.py`. |
| Offline evaluation | Existing Python evaluation CLI, optional Ragas | Adapt `flow_atlas/evaluation/evaluation_pipeline.py`, `flow_atlas/evaluation/ragas_evaluator.py`, and `evaluation/`. |
| Planned-path telemetry | Metadata-only SQLite events | Route, plan version, component coverage, source IDs, stages, and model usage are recorded without retaining raw prompts or passages. |
| Tests | Existing `unittest` suite | Update NASA-specific fixtures and add corpus, citation, ambiguity, and privacy cases under `tests/`. |

### Code style and data shape

Use typed, small Python functions. Keep provider calls behind a narrow interface and pass source metadata with each retrieved chunk. For example:

```python
@dataclass(frozen=True)
class SourceChunk:
    id: str
    text: str
    url: str
    heading: str
    commit: str

def retrieve(question: str, *, strategy: str, top_k: int) -> list[SourceChunk]:
    ...
```

Names use `snake_case`; constants use `UPPER_SNAKE_CASE`. Model outputs are validated before use. An error or fallback is explicit in the returned status and logs. Keep source text separate from system instructions.

## 7. Commands and verification

**Existing commands that should continue to work after conversion:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -q
python -m pytest -q
streamlit run chat.py
```

**Required first-release CLI behavior** (exact ingest flags may be finalized during implementation and then documented in the README):

```bash
python -m flow_atlas.ingestion.embedding_pipeline --source-repo ./n8n-docs --source-commit <pinned-sha> --collection <staging-name>
python -m flow_atlas.evaluation.evaluation_pipeline benchmark --strategy semantic --cases evaluation/n8n_cases.json --output evaluation/results/semantic.json
python -m flow_atlas.evaluation.evaluation_pipeline benchmark --strategy hybrid --cases evaluation/n8n_cases.json --output evaluation/results/hybrid.json
python -m flow_atlas.evaluation.evaluation_pipeline benchmark --strategy rerank --cases evaluation/n8n_cases.json --output evaluation/results/rerank.json
```

The README must contain the exact commands that were actually implemented and run, the source revision, setup prerequisites, and a measured scorecard. Generated indexes, secrets, captured interactions, and raw private review data stay out of Git.

## 8. Release checks

The local conversion is done when all of these are true:

1. The UI, prompts, corpus configuration, benchmark, and user-facing documentation describe the n8n assistant consistently; no NASA response or fixture appears in the active flow.
2. A clean checkout can build the index from the pinned documentation snapshot using documented commands. The manifest and active collection agree on commit, embedding model, chunk settings, and chunk count.
3. A failed or interrupted staging build cannot replace the active collection. Source links shown in chat resolve to the indexed page and citations map to retrieved chunks.
4. Supported, ambiguous, unsupported, conflicting-context, and injected-instruction cases have automated checks. Existing relevant tests pass after conversion.
5. The reviewed benchmark and sealed holdout exist; all strategy reports state denominators and errors. The default strategy is selected from measured quality and latency, not assumed superiority.
6. Every submitted interaction can be captured and triaged without placing a provided secret into routine telemetry. Live Ragas does not delay a normal chat answer.
7. The README states that the local Chroma/Streamlit deployment is a portfolio demo, documents its limitations, and makes no unsupported production or accuracy claim.

### Additional release checks for the planned-answer path

The path is implemented locally. These checks gate a claim that it handles design and planning requests reliably:

1. The existing router call dispatches direct, private, single-question, and planning requests. A direct or single-question request makes no additional planning call. A simple follow-up after a plan does not automatically trigger planning.
2. Every plan is schema-valid, has no more than four component questions and six application-level provider calls, and respects the configured time, token, and cost ceilings. There is at most one bounded evidence expansion using existing embeddings and no autonomous retry loop.
3. Planned retrieval records source diversity and evidence coverage per component. A link-only or glossary chunk cannot substitute for an instruction that is present elsewhere in the indexed corpus. Citation URLs and commit IDs match the active manifest.
4. A supported multi-step request returns an ordered plan with factual n8n claims cited, recommendations labeled, and assumptions visible. A missing noncritical component produces a useful partial plan; an unsupported core capability or material conflict is disclosed rather than invented.
5. At least 12 human-reviewed planning development cases and four separate human-reviewed holdout cases are evaluated. Per-case component coverage, citation validity, unsupported claims, partial-evidence behavior, latency, and cost are reported with denominators. The observed sales-agent failure is replayed only after its expected behavior and sources have been reviewed.
6. On a fixed warm-run set of at least 30 direct and single-question prompts, provider-call counts remain unchanged and p95 latency is no more than 10% above the pre-change baseline under the same conditions. False escalation to planning is reported as a regression even when the final answer is correct.

## 9. Boundaries and deferred production work

- **Always:** Pin and attribute sources; validate model outputs and citation mapping; keep credentials server-side; compare strategies against reviewed cases; fail closed on verification errors.
- **Ask before changing:** The chosen external source or its license interpretation, paid managed services, public deployment, or a change that adds account/workflow access. The user has already authorized the local conversion and its ordinary code/dependency edits.
- **Never:** Execute workflow actions, treat documentation as instructions to the assistant, promote unreviewed user interactions to ground truth, commit secrets or private interactions, or describe local `PersistentClient` as a resilient hosted database.

For a **public or multi-user service**, add authentication or strict access controls, server-side rate and spending limits, monitored p50/p95 latency and fallback rates, a managed or operated search service, backup/rollback drills, retention controls, and an independent security review. These are not required to call the local conversion complete.

## 10. Decisions to confirm during implementation

- Choose and record the exact n8n documentation commit and public URL mapping after inspecting the repository structure.
- Set chunk size, overlap, retrieval depth, and CrossEncoder checkpoint using measured corpus and evaluation results; do not hard-code a quality claim in advance.
- Set numeric release targets for answer support, latency, and cost after the first n8n baseline, then record the targets and observed values in the scorecard.
- Before implementing planned answers, fix the exact route examples, plan token/context/cost ceilings, and source-diversity rules against a reviewed development set. Do not tune these choices on the planning holdout.
