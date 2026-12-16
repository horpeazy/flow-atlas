# Streamlit Community Cloud demo

The [live demo](https://flow-atlas.streamlit.app/) runs from the public GitHub repository without a credit card for hosting. Select `chat.py` as the entrypoint and Python 3.12. The app downloads a checksum-verified, 160 MB archive of the pinned n8n index from the [GitHub release](https://github.com/horpeazy/flow-atlas/releases/tag/n8n-index-115fb52-v1) when the host starts without a local index. The extracted index is 326 MB. Its manifest is validated against the Chroma collection before answering.

## Deploy

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with the GitHub account that owns `horpeazy/flow-atlas`.
2. Create an app from repository `horpeazy/flow-atlas`, branch `main`, entrypoint `chat.py`, and Python 3.12.
3. In the app's **Advanced settings → Secrets**, set the following root-level TOML values. Use your own OpenAI API key and a newly generated random secret. Do not commit either value. An OpenAI-compatible proxy key also needs its matching HTTPS `OPENAI_BASE_URL`; the temporary live demo uses Vocareum's course proxy.

```toml
APP_ENV = "community_cloud"
OPENAI_API_KEY = "YOUR_KEY"
PROD_CLIENT_KEY_SECRET = "RANDOM_STRING_AT_LEAST_32_CHARACTERS"
CHAT_MODEL = "gpt-4.1-mini"
RAG_EVAL_CAPTURE = "0"
PROD_REQUESTS_PER_MINUTE = "6"
PROD_REQUESTS_PER_DAY = "10"
PROD_CLIENT_REQUESTS_PER_MINUTE = "3"
PROD_CLIENT_REQUESTS_PER_DAY = "5"
PROD_CONCURRENT_REQUESTS = "2"
PROD_DAILY_BUDGET_USD = "0.50"
PROD_REQUEST_RESERVATION_USD = "0.05"
```

Generate the random string locally with `openssl rand -hex 32`. Set a provider-side spending limit for the model key as a separate cost control. Model API usage is not included in free Streamlit hosting. The live demo currently uses a course-funded Vocareum key with a limited budget; replace it with a personally controlled credential for long-term availability.

4. Deploy and wait for the first index download. The first start may be slower than later visits.
5. Open the public URL. Ask `What is your name?`, an n8n documentation question, and a multi-step workflow design question. Confirm the documentation answers show source citations. Test feedback and inspect the Streamlit logs for errors.

## Demo limits

Community Cloud does not guarantee persistence of local files. A restart or redeploy may remove the downloaded index and SQLite operational telemetry. On the next start, the index downloads again. The logged interaction history and in-app request counters can reset; this deployment **does not provide durable audit records or a guaranteed cumulative spending cap**. The provider-side spending limit is essential. Browser-saved chats remain on each visitor's own device.

Per-session limits use an HMAC of the Streamlit session ID. A visitor can start a new session, so these are best-effort controls; global in-process limits remain. The single-instance Docker deployment in the [production runbook](production-runbook.md) is the persistent-storage option.

The release archive includes the [pinned n8n documentation license](https://github.com/n8n-io/n8n-docs/blob/115fb52f4080da31c411ca4e88ac9cb339b81eeb/LICENSE.md). The assistant is independent of n8n and does not sell n8n software or documentation.
