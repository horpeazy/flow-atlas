# Dependency review — 2026-12-16

`pip-audit -r requirements-prod.txt` resolved 101 runtime packages and reported nine advisory records across two packages. The prior runtime also pulled Pillow 12.3.0; moving to Streamlit 1.68.0 and pinning Pillow 13.0.0 removed the Pillow findings. The remaining records have no fixed version listed by the audit feed:

| Package | Advisory IDs | Current use and decision |
| --- | --- | --- |
| ChromaDB 1.5.7 | PYSEC-2026-311, PYSEC-2026-3813, PYSEC-2026-3814, PYSEC-2026-3815 | The app uses an embedded `PersistentClient`; it does not start a Chroma HTTP server or expose Chroma's tenant/collection API. The reported cases concern that server and its authorization. Keep the index directory private and re-audit before launch. |
| orjson 3.13.0, transitively installed | PYSEC-2026-4403 through 4406 | Some reported parser/serializer issues can affect untrusted data. The application does not import orjson directly, but its transitive call paths have **not** been proven unreachable. Treat this as an unresolved launch risk pending a patched package or a scoped review of all reachable call paths. |

The audit is a dependency inventory, not an exploit test. Do not describe this build as security certified. Keep Chroma off the public network, run the app as an unprivileged container user, update dependencies when fixes are available, and make the launch decision only after reviewing the outstanding orjson risk. Source references: [Chroma server advisory](https://osv.dev/vulnerability/PYSEC-2026-3814), [Chroma tenant advisory](https://osv.dev/vulnerability/PYSEC-2026-3813), [orjson advisory](https://osv.dev/vulnerability/PYSEC-2026-4403), and [Pillow 13 release notes](https://pillow.readthedocs.io/en/stable/releasenotes/13.0.0.html).
