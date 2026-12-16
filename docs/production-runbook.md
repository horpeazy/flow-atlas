# Flow Atlas: single-instance deployment

This runbook is for one public host. The app is read-only and does not require visitor accounts. Docker Compose starts Streamlit behind an nginx TLS proxy. The app port is private to the Compose network. Requests are limited by verified client IP, global traffic, concurrent work, and an estimated daily model budget.

## Before launch

1. Use a Linux host with Docker Compose and a domain you control. Point the domain's DNS record at the host. Permit inbound TCP 80 and 443 only. Keep administrative access restricted.
2. Review the [pinned n8n documentation license](https://github.com/n8n-io/n8n-docs/blob/115fb52f4080da31c411ca4e88ac9cb339b81eeb/LICENSE.md) and attribution. Obtain legal review before a commercial or monetized deployment.
3. Obtain a TLS certificate for that domain. Put `fullchain.pem` and `privkey.pem` under `deploy/certs/`; keep the private key readable only by the host administrator. Renew it before expiry and reload nginx with `docker compose exec edge nginx -s reload`.
4. Copy `.env.production.example` to `.env.production`. Replace the domain, OpenAI key, and `PROD_CLIENT_KEY_SECRET` (generate with `openssl rand -hex 32`). Keep the file out of Git and readable only by the host administrator. Set the matching provider-side spend limit and alert as a second cost control. The application budget is an estimate, not a billing guarantee.
5. Build the pinned documentation index as described in the README. Confirm `chroma_db_n8n/active_index.json` and `chroma_db_n8n/chroma.sqlite3` exist. Do not serve a partially built index. Keep the index directory persistent and on local storage.
6. Create `runtime/` on the host. Give the container user (UID 10001) write permission to `runtime/` and read/write permission to `chroma_db_n8n/`. For a dedicated Linux host, `sudo chown -R 10001:10001 runtime chroma_db_n8n` is one way to do this. Do not run that command on a shared development checkout.
7. Review the [open dependency findings](dependency-review.md), especially the unpatched orjson advisories, before public exposure. Re-run the audit against the exact release image and record a security decision.

## Start and verify

```bash
docker compose --env-file .env.production config --quiet
docker compose --env-file .env.production build app
docker compose --env-file .env.production up -d
docker compose --env-file .env.production ps
curl --fail --silent --show-error https://YOUR_DOMAIN/_stcore/health
```

Open the site and check these cases: `What is your name?` returns Flow Atlas; an n8n setup question cites the pinned docs; an unrelated question is declined without claiming external search. Submit a multi-step workflow request and check for a cited plan or a specific evidence gap. Confirm that a very long request and rapid repeat requests are rejected. Run the separate evaluation holdout and human review before claiming answer quality for users. Monitor startup and request errors with `docker compose --env-file .env.production logs --tail=100 app edge`.

The health endpoint proves the server responds; the app also validates the active index manifest and collection when it renders. The smoke and evaluation checks establish the behavior that the health endpoint cannot prove.

## Operate

- Inspect `docker compose --env-file .env.production ps` and the last day of telemetry with `docker compose --env-file .env.production exec -T app python -m flow_atlas.operations.observability --days 1`. Check error and abstention rates, p95 latency, provider failures, incomplete cost records, rate and budget denials, and negative feedback. Investigate sustained changes rather than relying on a single request.
- Run `docker compose --env-file .env.production exec -T app python -m flow_atlas.operations.observability --purge-older-than-days 30` daily from the host scheduler. Quota events are trimmed automatically. Review the host's disk space and certificate expiry daily. Keep the proxy and base images patched; rebuild and rerun tests before updating versions.
- Restrict shell and backup access to operators. The SQLite telemetry contains request metadata and HMAC client identifiers. It intentionally excludes raw chat text, answer text, retrieved passages, and API keys. Raw evaluation capture is disabled in production.
- Chats save automatically in browser local storage after the first message. They are not included in host backups, do not sync between browsers, and can be read by anyone sharing that browser profile. The sidebar provides local deletion; clearing browser data also removes them.
- Use one app instance only. The SQLite budget/admission design and Chroma storage have not been validated for a replicated deployment. If the host or database is unavailable, requests fail closed.

## Back up and restore

Back up `chroma_db_n8n/`, `runtime/`, the deployment config, and TLS material using encrypted host backups. Stop the app for a consistent SQLite and Chroma snapshot:

```bash
docker compose --env-file .env.production stop edge app
tar -czf /secure-backups/flow-atlas-$(date -u +%Y%m%dT%H%M%SZ).tgz chroma_db_n8n runtime .env.production deploy/certs
docker compose --env-file .env.production up -d
```

Protect backup access and retention because the archive contains an API key and TLS private key. Test restoration on a separate host: stop the services, unpack into an empty deployment directory, restore ownership, start with the same configuration, then run the smoke checks. Do not overwrite a live index or database while the app is running.

## Release and rollback

Run `python -m unittest discover -s tests -q` and the evaluation holdout before each release. Record the source commit, index commit, model, container image digest, and smoke result. Before replacing the current app image, tag it with a unique rollback label, for example `docker image tag flow-atlas-app:local flow-atlas-app:rollback-YYYYMMDD`. Build the next image and recreate services. If smoke checks fail, stop services, tag the rollback image as `flow-atlas-app:local`, and run `docker compose --env-file .env.production up -d --no-build --force-recreate`. Restore a matching index backup if the release also changed the index. Investigate any telemetry schema change before restoring an older app against a newer database.

## Limits of this setup

This is a single-instance deployment pattern, not proof of production certification. Launch still requires a real domain and certificate, provider spend controls, license and dependency review, restore rehearsal, and human evaluation of answer quality. The budget uses versioned estimated model prices and may differ from provider billing. Public visitors can still submit adversarial prompts; the assistant must continue to decline unsupported or out-of-scope answers.
