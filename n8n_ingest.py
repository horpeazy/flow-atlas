"""Build a versioned n8n documentation index without changing the active index on failure."""

import argparse
import hashlib
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from openai import OpenAI
from flow_atlas.operations import observability

load_dotenv()

EMBEDDING_MODEL = "text-embedding-3-small"
HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3"), ("####", "h4")]


def source_commit(repo: Path) -> str:
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain", "--", "docs"], text=True)
    if dirty.strip():
        raise ValueError("Documentation checkout has local changes; use a clean pinned commit")
    return commit


def source_files(repo: Path) -> list[Path]:
    docs = repo / "docs"
    if not docs.is_dir():
        raise ValueError("Source repository has no docs directory")
    return sorted(path for path in docs.rglob("*.md") if path.name != "SUMMARY.md")


def chunks_for_file(path: Path, repo: Path, commit: str, *, size: int, overlap: int):
    raw = path.read_text(encoding="utf-8")
    if not raw.strip():
        return []
    relative = path.relative_to(repo).as_posix()
    deployment = ("self-hosted" if relative.startswith("docs/deploy/host-n8n/")
                  else "cloud" if relative.startswith("docs/deploy/use-n8n-cloud/")
                  else "unspecified")
    url = f"https://github.com/n8n-io/n8n-docs/blob/{commit}/{relative}"
    # The source is untrusted content. Removing embeds also avoids indexing script bodies.
    cleaned = re.sub(r"\A---\s*\n.*?\n---\s*\n", "", raw, flags=re.S)
    cleaned = re.sub(r"\{%\s*include\s+[^%]*%\}", "", cleaned)
    cleaned = re.sub(r"\{%\s*(?:hint|endhint)\b[^%]*%\}", "", cleaned)
    cleaned = re.sub(r"<a\s+href=\"#[^\"]+\"\s+id=\"[^\"]+\"></a>", "", cleaned)
    cleaned = re.sub(r"<script\b[^>]*>.*?</script>", "", cleaned, flags=re.I | re.S)
    cleaned = re.sub(r"<iframe\b[^>]*>.*?</iframe>", "", cleaned, flags=re.I | re.S)
    title_match = re.search(r"^#\s+(.+)$", cleaned, re.M)
    title = title_match.group(1).strip() if title_match else path.stem.replace("-", " ")
    header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=HEADERS, strip_headers=False)
    section_splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    if len(cleaned.strip()) < 80:
        return []
    rows = []
    for section in header_splitter.split_text(cleaned):
        heading = " / ".join(section.metadata.get(key, "") for key in ("h1", "h2", "h3", "h4") if section.metadata.get(key))
        for text in section_splitter.split_text(section.page_content):
            if len(text.strip()) < 40:
                continue
            digest = hashlib.sha256(text.encode()).hexdigest()
            identifier = hashlib.sha256(f"{relative}:{len(rows)}:{heading}:{digest}".encode()).hexdigest()[:32]
            rows.append((identifier, text, {
                "source_path": relative, "url": url, "title": title,
                "heading": heading, "source_commit": commit, "content_hash": digest,
                "deployment": deployment, "version": "unspecified",
            }))
    return rows


def build(args: argparse.Namespace) -> dict:
    repo = args.source_repo.resolve()
    commit = source_commit(repo)
    if args.source_commit and commit != args.source_commit:
        raise ValueError(f"Checkout is at {commit}, expected {args.source_commit}")
    if not 0 <= args.chunk_overlap < args.chunk_size:
        raise ValueError("chunk overlap must be smaller than chunk size")
    files = source_files(repo)
    if not files:
        raise ValueError("No Markdown documents found")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is required")
    client = chromadb.PersistentClient(path=str(args.chroma_dir))
    staging = args.collection or f"n8n_docs_{commit[:12]}"
    existing = {item.name for item in client.list_collections()}
    if staging in existing:
        raise ValueError(f"Collection already exists: {staging}; use a new staging name")
    telemetry = observability.IndexBuild(commit, staging, EMBEDDING_MODEL).start()
    collection = None
    openai = None
    count = 0
    indexed_files = 0
    try:
        collection = client.create_collection(staging, metadata={"embedding_model": EMBEDDING_MODEL, "source_commit": commit})
        openai = OpenAI(api_key=api_key, base_url=os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1",
                        timeout=30.0, max_retries=1)
        batch = []
        for path in files:
            chunks = chunks_for_file(path, repo, commit, size=args.chunk_size, overlap=args.chunk_overlap)
            indexed_files += bool(chunks)
            batch.extend(chunks)
            while len(batch) >= args.batch_size:
                count += _write_batch(collection, openai, batch[:args.batch_size], telemetry)
                batch = batch[args.batch_size:]
        if batch:
            count += _write_batch(collection, openai, batch, telemetry)
        if count == 0 or collection.count() != count:
            raise ValueError("Staging collection failed count validation")
        manifest = {
            "source_repo": "https://github.com/n8n-io/n8n-docs", "source_commit": commit,
            "license_url": f"https://github.com/n8n-io/n8n-docs/blob/{commit}/LICENSE.md",
            "collection": staging, "chroma_dir": str(args.chroma_dir.resolve()),
            "document_count": indexed_files, "scanned_document_count": len(files), "chunk_count": count,
            "chunk_size": args.chunk_size, "chunk_overlap": args.chunk_overlap,
            "embedding_model": EMBEDDING_MODEL, "built_at": datetime.now(timezone.utc).isoformat(),
        }
        args.chroma_dir.mkdir(parents=True, exist_ok=True)
        temporary = args.chroma_dir / "active_index.json.tmp"
        temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.chroma_dir / "active_index.json")
        telemetry.finish("success", scanned_files=len(files), indexed_files=indexed_files, chunks=count)
        return manifest
    except Exception as exc:
        telemetry.finish("error", error_type=type(exc).__name__, scanned_files=len(files),
                         indexed_files=indexed_files, chunks=count)
        if collection is not None:
            client.delete_collection(staging)
        raise
    finally:
        if openai is not None:
            openai.close()


def _write_batch(collection, openai: OpenAI, rows: list[tuple],
                 telemetry: observability.IndexBuild | None = None) -> int:
    invoke = lambda: openai.embeddings.create(model=EMBEDDING_MODEL, input=[row[1] for row in rows])
    response = telemetry.embedding_batch(len(rows), invoke) if telemetry else invoke()
    vectors = [item.embedding for item in response.data]
    if len(vectors) != len(rows):
        raise ValueError("Embedding response count mismatch")
    collection.upsert(ids=[row[0] for row in rows], documents=[row[1] for row in rows],
                      metadatas=[row[2] for row in rows], embeddings=vectors)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Index a pinned n8n documentation checkout")
    parser.add_argument("--source-repo", type=Path, required=True)
    parser.add_argument("--source-commit")
    parser.add_argument("--chroma-dir", type=Path, default=Path("./chroma_db_n8n"))
    parser.add_argument("--collection")
    parser.add_argument("--chunk-size", type=int, default=1800)
    parser.add_argument("--chunk-overlap", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=100)
    print(json.dumps(build(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
