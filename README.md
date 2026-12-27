# Flow Atlas

**A documentation-grounded assistant for n8n operations.** Ask about setup, nodes, integrations, troubleshooting, or a multi-step workflow design. Flow Atlas retrieves from a pinned copy of the official n8n docs, cites the source pages it used, and declines to invent steps when evidence is missing.

**[Try the live demo](https://flow-atlas.streamlit.app/)** · [Deployment notes](docs/streamlit-community-cloud.md)

This is an independent portfolio project. It is not affiliated with or endorsed by n8n. The public demo runs on Streamlit Community Cloud with a temporary, quota-limited model credential; see the [demo limits](docs/streamlit-community-cloud.md#demo-limits). The [single-instance production runbook](docs/production-runbook.md) describes a deployment with persistent storage.

## What it does

- **Answers with traceable sources.** Ingestion preserves page titles, section headings, source paths, and the documentation commit so citations point to a reproducible revision.
- **Handles different request shapes.** A router sends simple conversation to a direct path, specific n8n questions to retrieval, and multi-step design requests to a bounded planner that researches up to four components.
- **Checks evidence before display.** The pipeline can expand a section, retry retrieval, verify citations and answers, or abstain. Verified replies appear in the chat incrementally; this display step does not reduce retrieval or verification latency.
- **Keeps chat history local.** Conversations save automatically in the visitor's browser profile, with rename and deletion controls. No account is required. Server-side operational telemetry excludes raw chat text.
- **Measures behavior and cost.** SQLite records request outcomes, stage timings, retrieval hits, model token usage when reported by the provider, estimated cost, and feedback. Offline evaluation compares retrieval strategies and surfaces failures for review.

## Architecture

```mermaid
flowchart LR
  D["Pinned n8n docs"] --> I["Section-aware ingestion"] --> C["Chroma index + manifest"]
  Q["Question"] --> R{"Route"}
  R -->|Conversation| A["Direct reply"]
  R -->|Specific question| S["Retrieve + evidence check"]
  R -->|Workflow design| P["Plan + retrieve per component"]
  C --> S
  C --> P
  S --> V["Generate + verify"]
  P --> V
  A --> U["Streamlit chat"]
  V --> U
  U --> B["Browser-local chat history"]
  R --> O["SQLite operational telemetry"]
  S --> O
  P --> O
  V --> O
```

The active index is built from n8n documentation commit `115fb52f4080da31c411ca4e88ac9cb339b81eeb`. The recorded local build contains **1,531 pages and 12,657 passages**. The app uses Python, Streamlit, Chroma, OpenAI models, BM25S, and an optional CrossEncoder. See the [complete architecture map](docs/architecture-map.md) for the live request path, index lifecycle, telemetry, evaluation, and deployment boundaries. The [system design](docs/system-design.md) and [product spec](docs/product-spec.md) cover routing, evidence checks, privacy, and failure behavior.

## Repository layout

```text
chat.py                 Streamlit Cloud entry point
healthcheck.py          Container health check
flow_atlas/
  ui/                   Chat layout, browser history, CSS and JavaScript
  application/          Request admission, workflow orchestration and telemetry
  assistant/            Routing, answer generation and workflow planning
  retrieval/            Chroma access, shared search mechanics and ranking strategies
  operations/           Admission limits, provider settings, telemetry and index bootstrap
  ingestion/            Offline documentation index builder
  evaluation/           Offline benchmark and review tools
  utils/                Shared logging
scripts/                Release packaging command
evaluation/             Benchmark cases and scorecard data
deploy/                 Index artifact pin and optional nginx configuration
tests/                  Unit and integration tests
docs/                   Design and operations documentation
```

Run command-line tools from the repository root with `python -m flow_atlas.<package>.<module>` so package imports resolve consistently. `chat.py` remains at the root because it is the configured Streamlit Community Cloud entry point.

## Run locally

**Requirements:** Python 3.12+, Git, an OpenAI API key, and enough local disk space for the documentation and index. Ingestion and chat make paid API calls. Keep the generated index and `.env` out of Git.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env`, then fetch the pinned docs and build the index:

```bash
mkdir -p source/n8n-docs
git -C source/n8n-docs init
git -C source/n8n-docs fetch --depth 1 https://github.com/n8n-io/n8n-docs.git 115fb52f4080da31c411ca4e88ac9cb339b81eeb
git -C source/n8n-docs checkout --detach FETCH_HEAD
python -m flow_atlas.ingestion.n8n_ingest --source-repo source/n8n-docs --source-commit 115fb52f4080da31c411ca4e88ac9cb339b81eeb
streamlit run chat.py
```

Open the local URL printed by Streamlit. The ingest command builds a staging collection, validates it, and switches the active manifest only after the new index passes its checks. Rebuilding from the same commit requires a new `--collection` name. The source repository and index stay local and are excluded from Git.

## Evaluation

Run the test suite and the source-checked retrieval benchmark:

```bash
python -m unittest discover -s tests -q
python -m flow_atlas.evaluation.evaluation_pipeline benchmark --strategy semantic --cases evaluation/n8n_cases.json --output evaluation/results/semantic.json
python -m flow_atlas.evaluation.evaluation_pipeline benchmark --strategy hybrid --cases evaluation/n8n_cases.json --output evaluation/results/hybrid.json
python -m flow_atlas.evaluation.evaluation_pipeline benchmark --strategy rerank --cases evaluation/n8n_cases.json --output evaluation/results/rerank.json
```

The [scorecard](evaluation/scorecard.md) records this development comparison at top 3:

| Retrieval strategy | Source page Hit@3 | Exact evidence Hit@3 | p95 retrieval |
| --- | ---: | ---: | ---: |
| Semantic | 10/10 | 8/10 | 1.64 s |
| Hybrid vector + BM25 | 8/10 | 7/10 | 3.94 s |
| CrossEncoder rerank | 8/10 | 7/10 | 10.97 s |

Semantic is the current default because it covered more relevant source pages in this small development set with lower latency. A separate four-case guarded holdout produced **3/3 accepted answers, 1/1 correct abstention, and 0/4 errors**. These are development results, not a general accuracy claim: the cases were assembled with AI-assisted source inspection and still need independent human review. The scorecard includes definitions, the earlier failure cases, and reproduction limits.

## Observability and operations

```bash
python -m flow_atlas.operations.observability --days 7
python -m flow_atlas.evaluation.evaluation_pipeline triage
```

The report includes outcome counts, error and abstention rates, p50/p95 latency, route and stage metrics, provider-reported input/output tokens, estimated cost, and incomplete-cost flags. Raw questions, answers, passages, and secrets are not stored in the operational database. Browser-local saved chats can be deleted in the sidebar; anyone sharing that browser profile can see them. See the [evaluation guide](evaluation/README.md) for review-data retention and the [production runbook](docs/production-runbook.md) for deployment, limits, backups, and monitoring. Community Cloud telemetry is temporary; see its [demo limits](docs/streamlit-community-cloud.md#demo-limits).

## Limits and provenance

- The assistant cannot access a visitor's private n8n instance, execute workflows, or verify live configuration values.
- The indexed source contains external GitBook includes that ingestion removes. The assistant must abstain if an answer depends solely on one of those includes.
- Product-version and Cloud versus self-hosted applicability are not always explicit in the docs. The app asks for context or states assumptions, but this still needs broader evaluation.
- Model-based evidence and answer checks reduce some errors; they do not prove every generated claim correct.
- This project was adapted from the [Udacity CD13318 RAG exercise](https://github.com/udacity/cd13318-exercises-project). The upstream repository carries its [own license](https://github.com/udacity/cd13318-exercises-project/blob/main/LICENSE.md). The n8n source documentation has a [separate license](https://github.com/n8n-io/n8n-docs/blob/115fb52f4080da31c411ca4e88ac9cb339b81eeb/LICENSE.md). The source tree is not committed; the generated index is distributed as a separately attributed release asset for the demo.

## Provider fallback and workflow trace

Set `CHAT_FALLBACK_PROVIDERS` to a JSON array of up to two OpenAI-compatible
chat providers, each with `name`, `base_url`, `model`, and `api_key_env`. Put the
credential in the environment variable named by `api_key_env`. The default is an
empty list. Endpoints must use HTTPS. Backup models must support structured
outputs through the OpenAI SDK as well as chat completions.

Chat calls try backups in order after connection failures, timeouts, HTTP 408,
429, or server errors. Authentication errors, invalid requests, refusals, and
invalid structured responses retain their existing failure behavior. Each backup
attempt has a 30-second transport timeout and no SDK retries. Embeddings continue
using the original provider so vectors remain compatible with the pinned index.
Planned chat calls share the existing 45-second soft workflow budget. Backups
are skipped once it expires and their timeouts use the remaining budget.
An in-flight primary SDK retry or non-chat retrieval call may still overrun this
soft deadline. Other chat paths retain their existing per-call timeouts.
Fallback requests send the same context to the configured backup provider.
Custom provider costs are recorded as unknown, which can affect budget admission.

Each completed answer includes a collapsible **View workflow trace** panel with
model attempts, providers, elapsed time, workflow stages, retrieved passage count,
retry counts, route, and final outcome. The panel includes failed model attempts before
a successful fallback. It is a completed execution record and is saved with the
browser chat history. It contains no prompts, passages, credentials, or model
reasoning. A request that fails entirely uses the existing error message.
