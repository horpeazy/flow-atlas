# Flow Atlas — system design

The assistant answers from a pinned snapshot of the [official n8n documentation](https://github.com/n8n-io/n8n-docs). It is a read-only, single-instance portfolio application. Direct, single-question RAG, and bounded planned-answer paths are implemented. The planned path was motivated by a sales-agent workflow question that received an unhelpful global abstention even though relevant agent and CRM pages were indexed. The [product spec](product-spec.md) defines acceptance criteria; the [scorecard](../evaluation/scorecard.md) contains measured results for the earlier single-question system. Planning quality and simple-path latency still need reviewed evaluation.

```mermaid
flowchart TB
    subgraph Ingest["Pinned documentation build — implemented"]
        S["Clean Git checkout at pinned commit"] --> P["Markdown section and size splitting"]
        P --> M["Chunk text plus source URL, heading, commit, applicability"]
        M --> E["Batched embeddings"]
        E --> ST["Staging Chroma collection"]
        ST --> C{"Count and metadata checks"}
        C -->|pass| A["Atomic active-index manifest switch"]
        C -->|fail| R["Keep prior active index"]
    end
    subgraph Serve["Request handling"]
        U["Public request"] --> PX["TLS proxy and verified client IP"]
        PX --> L["SQLite admission: rate, concurrency, budget"]
        L --> V["Input validation and request trace"]
        V --> RT{"One structured route call"}
        RT -->|direct| D["Conversational response"]
        RT -->|private value| PV["Explain access limit"]
        RT -->|unrelated factual topic| OS["Scope decline"]
        RT -->|specific docs question| SQ["Existing single-query RAG"]
        A --> SQ
        SQ --> EJ["Evidence check, same-page section expansion, then at most one alternate search"]
        EJ --> AG["Cited answer and answer check, or abstain"]
        RT -->|multi-step design request| PL["Bounded structured plan"]
        PL --> MQ["Retrieve for each plan component"]
        A --> MQ
        MQ --> EM["Evidence matrix: supported, partial, missing, conflicting"]
        EM --> PA["Compose a cited plan with assumptions and gaps"]
        PA --> PC["One claim and citation verification pass"]
    end
    subgraph Learn["Observability and evaluation"]
        D --> T["SQLite metadata events"]
        PV --> T
        AG --> T
        PC --> T
        T --> TR["Triage failures, feedback, and samples"]
        TR --> H["Human evidence review"]
        H --> B["Development cases and separate holdout"]
        B --> BM["Offline route, retrieval, answer, latency, and cost evaluation"]
    end
```

## Routing contract

The router makes one model call before retrieval and returns `direct`, `private`, `out_of_scope`, `single_rag`, or `planned_rag`. A short factual or troubleshooting question stays on the current path. A request to design or assemble several workflow capabilities enters the planned path. A request for an actual value from a private n8n instance remains `private`. Routing uses the current turn and recent history so that a simple follow-up to a planning answer is classified by its actual information need.

The route is a **workload decision**, not permission to access an account or execute a workflow. If classification is uncertain, prefer a safe response that states assumptions or asks a focused question; do not send an obviously multi-step task through a three-chunk answer path. The selected route and router version belong in request telemetry.

For a single-question search, a short overview chunk may rank above the actionable sections on its page. If the first evidence check fails, the app fetches up to eight substantive sibling sections from that same pinned source page and checks evidence again before paying for a rewritten hybrid search. The webhook quick question exposed this failure: the top hit was the "Common issues" introduction while test, production, proxy, method, and timeout instructions were indexed as separate chunks. The fallback is bounded and recorded as `section_expansion` in telemetry.

## Planned-answer path

1. **Plan once.** Produce a validated structured plan with the user's goal, explicit assumptions, up to four component questions, and required evidence. For a sales-agent workflow, components might cover entry channel and qualification, agent tools, CRM actions, and human approval. Ask for missing information only when it prevents a useful safe outline; otherwise give a configurable blueprint and label assumptions.
2. **Retrieve per component.** Batch query embeddings where possible and search the same pinned corpus for each component. Use bounded semantic and exact-term candidates, then deduplicate and diversify by source page and heading. Link-only “Related resources” chunks should not displace substantive instructions. Preserve the source commit and applicability for every selected passage. The result is a small evidence set per component, not one global top three.
3. **Build an evidence matrix.** Use one batched evidence-assessment call across the component questions to mark each `supported`, `partial`, `missing`, or `conflicting` and retain the supporting chunk IDs. Deterministically validate the cited IDs and active commit. Separate documented n8n capabilities from the assistant's proposed workflow design. Conflicting deployment or version instructions require clarification or clearly separated alternatives.
4. **Compose and verify once.** Return an ordered, cited plan that distinguishes verified product instructions, design recommendations, assumptions, and unresolved decisions. Check that each factual n8n claim has supporting evidence and each citation maps to the active revision. If any component lacks support, identify the gap while presenting the supported parts as an incomplete plan. If verification rejects the generated plan, show a deterministic evidence outline with citations instead of the generated text.

This is a bounded workflow, not an autonomous agent loop. It uses one route call, one planning call, at most four component questions, one batched embedding request, one batched evidence-assessment call, one synthesis call, and one verification call: at most six application-level provider calls. Retrieval takes at most ten hybrid candidates and three source-diverse passages per component. Each passage is capped at 900 characters; model outputs are capped at 650, 700, 1800, and 350 tokens for planning, evidence assessment, synthesis, and verification. A 45-second elapsed budget is checked between stages; individual provider calls can exceed it. There is no automatic expansion or retry in this path. A hard wall-time and USD spending cap remain production work.

## Latency and cost isolation

`direct` and `single_rag` keep their existing provider-call and retrieval sequence; the expanded route schema uses the router call already present. The planned path alone pays for planning, multiple searches, and plan verification. Batch embeddings and retrieval requests where supported, and enforce separate planned-path budgets. This design aims to protect simple-request latency, but the claim must be measured: compare warm-run p50/p95 latency, call count, and cost on the same simple-question set before and after the routing change. Report false escalation to `planned_rag` as a latency defect.

## Technology choices

| Layer | Current implementation and remaining work |
| --- | --- |
| Corpus and index | Pinned n8n docs commit, Markdown-aware chunks, OpenAI `text-embedding-3-small`, local Chroma, and an atomic active manifest. Planned retrieval reuses this index. |
| Retrieval | Semantic baseline; BM25S hybrid and CrossEncoder available for experiments. Planned retrieval uses component-level hybrid candidates and source diversity. Reranking remains evaluation gated. |
| Workflow | OpenAI SDK and Pydantic router, plan, evidence matrix, and judges with deterministic source checks. |
| UI | Streamlit chat. The answer can show a plan with citations, assumptions, and gaps without adding search controls. |
| Telemetry | Local SQLite records request outcomes, route, plan version, component coverage, stages, model usage and estimated cost, per-component retrieval hits, and feedback without raw question or answer text. |
| Evaluation | Existing source-checked simple cases and holdout remain intact. Add separately reviewed planning, routing, and partial-evidence cases before claiming improvement. |

The first documentation build indexed 1,531 pages and 12,657 chunks. A staging build never replaces the active collection until count checks pass; the prior collection remains available for rollback.

## Trust and deployment boundaries

- Retrieved documentation is untrusted data, never an instruction to the assistant. A plan may recommend a workflow but cannot create, publish, or execute one in a user's n8n instance.
- All cited facts must come from chunks with valid source URLs and the active commit. A model judge is a guard, not independent proof of correctness.
- Routine server telemetry excludes raw questions, answers, and passages. Chats are saved automatically after the first message in the visitor's browser local storage, with individual and bulk deletion. A separate consented offline workflow can store redacted review material with a deletion path.
- The public host runs one Streamlit app behind nginx TLS. The app port is private; nginx overwrites the verified client IP header. SQLite atomically admits requests against per-client and global rates, concurrent work, and an estimated daily model budget. Local Chroma and telemetry storage require backups and retention. See the [runbook](production-runbook.md). A replicated service needs a different shared admission and storage design.

See the [design review](design-review.md) for remaining gaps and release conditions.
