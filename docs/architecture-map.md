# Flow Atlas architecture map

This map describes the **implemented system**, using n8n documentation pinned at commit `115fb52f4080da31c411ca4e88ac9cb339b81eeb`. The [live demo](https://flow-atlas.streamlit.app/) runs on Streamlit Community Cloud. The Docker/nginx deployment is a separate, documented option and is **not** the current public host. Boxes labelled *offline* run during index creation or evaluation, not on every visitor request.

## 1. System context and deployment boundaries

```mermaid
flowchart LR
    visitor[Visitor] --> browser
    subgraph device[Visitor's browser profile]
        browser[Streamlit page: chat, prompts, citations, feedback, sidebar]
        history[(localStorage: saved chats, stable titles)]
        browser <-->|open / rename / delete / autosave| history
    end
    subgraph cloud[Streamlit Community Cloud — live, single instance]
        ui[chat.py + flow_atlas/ui]
        guard[flow_atlas/operations: admission control]
        workflow[flow_atlas/assistant: routing and planning]
        search[flow_atlas/retrieval: search strategies]
        index[(Local Chroma + active_index.json)]
        telemetry[(Local SQLite: telemetry + quota)]
        secrets[Cloud Secrets: API key, provider URL, HMAC secret, limits]
        ui --> guard --> workflow --> search --> index
        ui --> telemetry
        guard --> telemetry
        workflow --> telemetry
        secrets --> ui
    end
    browser <-->|HTTPS, Streamlit session| ui
    workflow <-->|Chat model calls| gateway[Vocareum OpenAI-compatible gateway — temporary demo credential]
    search <-->|Query embeddings| gateway
    release[GitHub release: checksummed index archive] -->|cold-start download| index
    docs[n8n docs at pinned commit] -->|offline build| release
    repo[GitHub repository: app and CI] -->|deploy main / chat.py| cloud
    workflow -. no connection .-> private[Visitor's private n8n instance]
```

The browser keeps conversation text in its own `localStorage`. The server keeps only the active Streamlit session in memory. Operational SQLite records metadata, source IDs, timings, usage and feedback; it does not record raw chat text in the live configuration. Cloud Secrets are server-side and absent from Git. The assistant does not authenticate to, read, or execute a visitor's n8n instance.

## 2. One request through the application

```mermaid
flowchart TB
    input[chat input or one of three randomized suggested questions] --> validate[answer_service: length check; request ID from chat.py]
    validate --> admission[production_guard: session HMAC; global + per-session minute/day quotas; concurrency; reserved daily budget]
    admission -->|denied| denied[Busy / budget response + rejection trace]
    admission -->|admitted| trace[observability.Trace: request ID, start time, model, index revision]
    trace --> identity{Exact name question?}
    identity -->|yes| name[Deterministic Flow Atlas identity reply]
    identity -->|no| router[One Pydantic-structured model route]
    router -->|direct| direct[llm_client: conversational reply]
    router -->|private| private[Deterministic private-data limit]
    router -->|out_of_scope| scope[Deterministic scope decline]
    router -->|single_rag| single
    router -->|planned_rag| planned

    subgraph single[Specific n8n question — bounded single RAG]
        qembed[Embed query with index model] --> semantic[Chroma semantic top-k, default k=3]
        semantic --> sourcecheck[Check pinned commit + documentation URL]
        sourcecheck --> evidence[Model evidence-sufficiency judge]
        evidence -->|thin overview| expand[Fetch up to eight substantive same-page sections]
        expand --> evidence2[Recheck evidence]
        evidence2 -->|still weak| retry[Rewrite query once; hybrid Chroma + BM25S; rank fusion]
        retry --> evidence3[Recheck evidence]
        evidence -->|sufficient| gen[Generate cited answer]
        evidence2 -->|sufficient| gen
        evidence3 -->|sufficient| gen
        evidence3 -->|insufficient| abstain[Explicit insufficient-evidence reply]
        gen --> judge[Check relevance, claims and citation numbers]
        judge -->|fail| revise[One revised generation + second check]
        revise -->|fail| unverified[Unverified-answer reply]
        judge -->|pass| answer[Verified answer]
        revise -->|pass| answer
    end

    subgraph planned[Multi-capability workflow design — bounded planned RAG]
        plan[Structured goal, assumptions, 2–4 component questions] --> batch[Batch query embeddings]
        batch --> hybrid[Per-component Chroma + BM25S; rank fusion]
        hybrid --> diversify[Substantive, distinct-source passages; max 3 per component]
        diversify --> matrix[Evidence matrix: supported / partial / missing / conflicting]
        matrix --> compose[Compose ordered, cited blueprint with assumptions and gaps]
        compose --> verify[Verify claims, citations and disclosed gaps]
        verify -->|pass| plananswer[Verified or partial plan]
        verify -->|fail| outline[Deterministic cited evidence outline]
    end

    name --> display
    direct --> display
    private --> display
    scope --> display
    abstain --> display
    unverified --> display
    answer --> display
    plananswer --> display
    outline --> display
    display[Streamlit: reveal completed answer in chunks; source expander] --> autosave[Browser component autosaves chat]
    display --> feedback[Optional thumbs feedback]
    display --> finish[Trace status, route, timings, hits, token usage, cost-completeness]
    feedback --> sqlite[(SQLite feedback table)]
    finish --> sqlite
    finish --> release[Release quota reservation]
```

RAG answers are generated and checked **before** `st.write_stream` reveals them. The visible stream is a display effect, not provider token streaming. The default retrieval strategy is semantic; query rewrite, hybrid retrieval and local CrossEncoder reranking exist as optional or fallback strategies. The planned path has a 45-second elapsed check between stages, not a hard wall-clock timeout on each provider call.

## 3. Documentation and index lifecycle

```mermaid
flowchart LR
    upstream[Official n8n-docs Git repository] --> checkout[Clean checkout at exact commit]
    checkout --> files[Find docs/**/*.md; exclude SUMMARY.md]
    files --> clean[Strip front matter, GitBook includes, scripts, iframes]
    clean --> split[Markdown header split + 1,800-character chunks / 150 overlap]
    split --> metadata[Chunk ID + content hash + page title + heading + path + URL + commit + deployment]
    metadata --> embeddings[Batch text-embedding-3-small calls]
    embeddings --> staging[(New staging Chroma collection)]
    staging --> checks[Validate nonempty count and model/commit metadata]
    checks -->|pass| manifest[Atomic active_index.json switch]
    checks -->|fail| prior[Keep prior active collection]
    manifest --> package[scripts/package_index.py: archive Chroma + sanitized manifest + license + notice]
    package --> hash[SHA-256 digest and pinned deploy/index-artifact.json]
    hash --> asset[GitHub release asset]
    asset --> bootstrap[index_bootstrap.py: bounded download + SHA check + safe extraction + lock + atomic move]
    bootstrap --> active[(Cloud local Chroma: 1,531 pages / 12,657 passages)]
    active --> startup[rag_client: open collection; verify manifest count, model and source commit]
```

The source checkout, ingestion script, and embedding batches are **offline**. Cloud startup downloads the already-built index; it does not re-embed the documentation. The Cloud index and SQLite file are ephemeral and may disappear on restart. The pinned source URL and license remain visible in the app.

## 4. Observability, evaluation and delivery

```mermaid
flowchart LR
    subgraph live[Every live request]
        stages[Stage timers and error types]
        calls[Model calls: purpose, provider, model, token usage, cost-complete flag]
        hits[Retrieval hits: rank, chunk ID, source path, revision, distance]
        routes[Route, plan components, outcome, citation count]
        thumbs[Optional positive/negative feedback]
        limits[Quota event + active reservation]
    end
    stages --> db[(SQLite operational database)]
    calls --> db
    hits --> db
    routes --> db
    thumbs --> db
    limits --> db
    db --> report[observability.py report: outcomes, p50/p95, calls, cost-completeness]
    db --> triage[evaluation_pipeline.py triage: failures, retries, feedback candidates]
    triage --> human[Human source review — required before ground truth]
    human --> cases[evaluation/n8n_cases.json: development + holdout]
    cases --> bench[Offline semantic / hybrid / rerank benchmarks]
    bench --> metrics[Hit@k, MRR, latency, guarded answers + abstentions]
    metrics --> score[evaluation/scorecard.md]
    optional[Explicitly enabled, redacted review JSONL + purge] -. joins by request ID .-> triage
    ragas[Optional offline RAGAS metrics] -.-> score
    repo[GitHub push or PR] --> actions[GitHub Actions]
    actions --> tests[Python 3.12 pytest suite]
    actions --> image[Production Docker image build + import check]
    repo --> cloud[Streamlit Cloud redeploys main]
```

The SQLite tables are `interactions`, `stages`, `model_calls`, `retrieval_hits`, `feedback`, `plan_components`, `index_builds`, `index_batches`, `quota_events`, and `quota_reservations`. The Cloud deployment uses a **custom provider URL**; provider-reported tokens are logged, but the app does not calculate a trustworthy USD price for that provider. Missing costs consume the configured request reservation in the admission calculation. Neither local quota counters nor telemetry survive every Cloud restart, so the live demo has no durable audit log or guaranteed cumulative spend cap.

## 5. Alternative persistent single-instance deployment

```mermaid
flowchart LR
    user[Browser] -->|HTTPS| edge[nginx: TLS termination, verified client-IP header]
    edge -->|private port 8501| app[Docker: Streamlit app]
    app --> guard[Same admission and request pipeline]
    guard --> chroma[(Mounted Chroma volume)]
    guard --> sqlite[(Mounted SQLite runtime volume)]
    app --> health[healthcheck.py / container healthcheck]
    app --> provider[OpenAI-compatible provider]
    secrets[.env.production on host] --> app
```

`compose.yaml`, `Dockerfile`, `deploy/nginx.conf.template`, `healthcheck.py`, and the [production runbook](production-runbook.md) define this option. It is distinct from the currently hosted Streamlit Community Cloud demo.

## 6. Component inventory

| Component | When it runs | Responsibility |
| --- | --- | --- |
| `chat.py`, `flow_atlas/ui/ui_layout.py`, `flow_atlas/ui/assets/app.css` | Live request | Streamlit session, chat UI and feedback presentation |
| `flow_atlas/application/answer_service.py` | Live request | Input checks, admission, workflow call, source formatting, tracing and optional evaluation capture |
| `flow_atlas/ui/browser_history.py`, `flow_atlas/ui/assets/browser_history.js` | Live browser | Browser-local autosave, chat selection, stable title, rename and deletion |
| `flow_atlas/operations/production_guard.py` | Live request | Session identity, rate/concurrency limits and budget reservations |
| `flow_atlas/assistant/rag_workflow.py`, `flow_atlas/assistant/planned_workflow.py` | Live request | Routing, evidence decisions, single-question and multi-component answer paths |
| `flow_atlas/retrieval/rag_client.py`, `flow_atlas/retrieval/search_engine.py`, `flow_atlas/retrieval/retrieval_strategies.py` | Live request | Chroma access, shared embedding/vector search, BM25S fusion and optional reranking |
| `flow_atlas/assistant/llm_client.py`, `flow_atlas/operations/provider_config.py`, `flow_atlas/retrieval/embedding_model_config.py` | Live request and offline build | Provider calls, shared client settings, embeddings and model configuration |
| `flow_atlas/operations/observability.py`, `flow_atlas/utils/logger.py` | Live request and offline build | Trace rows, stage/call/hit records, reports and diagnostic logging |
| `flow_atlas/ingestion/n8n_ingest.py`, `flow_atlas/ingestion/embedding_pipeline.py` | Offline build | Source cleaning, chunking, provenance, embedding batches and staged indexing |
| `scripts/package_index.py`, `deploy/index-artifact.json`, `flow_atlas/operations/index_bootstrap.py` | Release and cold start | Package, pin, download and verify the prebuilt index |
| `flow_atlas/evaluation/evaluation_pipeline.py`, `flow_atlas/evaluation/ragas_evaluator.py`, `evaluation/` | Offline evaluation | Source-checked cases, retrieval benchmarks, triage and optional RAGAS |
| `.github/workflows/tests.yml`, `tests/` | CI | Python tests and Docker image/import checks |
| `Dockerfile`, `compose.yaml`, `deploy/nginx.conf.template`, `healthcheck.py` | Alternative host | Persistent single-instance container deployment |
