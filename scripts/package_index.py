"""Package the pinned, locally built n8n index as a reproducible release asset."""

import argparse
from io import BytesIO
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import chromadb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flow_atlas.retrieval import rag_client


def add_bytes(archive: tarfile.TarFile, name: str, content: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(content)
    info.mode = 0o644
    archive.addfile(info, BytesIO(content))


def package_index(source: Path, license_path: Path, output: Path) -> str:
    manifest = rag_client.active_index(str(source))
    collection = chromadb.PersistentClient(path=str(source)).get_collection(manifest["collection"])
    rag_client.validate_active_index(manifest, collection)
    if not license_path.is_file():
        raise ValueError("The pinned n8n documentation license is required")
    manifest["chroma_dir"] = source.name
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:gz") as archive:
        for path in sorted(source.rglob("*")):
            if path.is_symlink():
                raise ValueError(f"Symlink in index: {path}")
            if path.is_file() and path.name != "active_index.json":
                archive.add(path, arcname=f"{source.name}/{path.relative_to(source)}", recursive=False)
        add_bytes(archive, f"{source.name}/active_index.json",
                  (json.dumps(manifest, indent=2) + "\n").encode())
        add_bytes(archive, f"{source.name}/SOURCE_LICENSE.md", license_path.read_bytes())
        add_bytes(archive, f"{source.name}/INDEX_NOTICE.md", (
            "This index was derived from n8n documentation at commit "
            + manifest["source_commit"]
            + ". Flow Atlas split source pages into overlapping passages, removed "
              "external GitBook includes, and generated text embeddings. The index is "
              "an independent, modified artifact; see SOURCE_LICENSE.md.\n"
        ).encode())
    hasher = hashlib.sha256()
    with output.open("rb") as data:
        while chunk := data.read(1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("chroma_db_n8n"))
    parser.add_argument("--license", type=Path, default=Path("third_party/n8n-docs-LICENSE.md"))
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    print(package_index(options.source, options.license, options.output))
