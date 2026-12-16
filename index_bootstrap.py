"""Install a pinned documentation index for ephemeral demo hosts."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tarfile
import tempfile
from urllib.request import urlopen


MAX_ARCHIVE_BYTES = 512 * 1024 * 1024


def index_ready(directory: Path) -> bool:
    return (directory / "active_index.json").is_file() and (directory / "chroma.sqlite3").is_file()


def install_index(directory: Path, artifact_file: Path) -> None:
    """Download, verify, and atomically install the fixed release asset once."""
    if index_ready(directory):
        return
    artifact = json.loads(artifact_file.read_text(encoding="utf-8"))
    url = artifact["url"]
    digest = artifact["sha256"]
    if not url.startswith("https://github.com/horpeazy/flow-atlas/releases/download/"):
        raise ValueError("Index asset URL must be the Flow Atlas GitHub release")
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Index asset SHA-256 is invalid")

    directory.parent.mkdir(parents=True, exist_ok=True)
    lock_path = directory.parent / f".{directory.name}.download.lock"
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if index_ready(directory):
            return
        if directory.exists():
            raise ValueError("Incomplete index directory exists; refusing to overwrite it")
        with tempfile.TemporaryDirectory(prefix="flow-atlas-index-", dir=directory.parent) as temporary:
            temporary_path = Path(temporary)
            archive_path = temporary_path / "index.tar.gz"
            hasher = hashlib.sha256()
            total = 0
            with urlopen(url, timeout=120) as source, archive_path.open("wb") as output:
                while chunk := source.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_ARCHIVE_BYTES:
                        raise ValueError("Index asset exceeds size limit")
                    hasher.update(chunk)
                    output.write(chunk)
            if hasher.hexdigest() != digest:
                raise ValueError("Index asset checksum mismatch")
            extracted = temporary_path / "extracted"
            extracted.mkdir()
            with tarfile.open(archive_path, "r:gz") as archive:
                if any(not (name == directory.name or name.startswith(directory.name + "/"))
                       for name in archive.getnames()):
                    raise ValueError("Index asset has an unexpected path")
                archive.extractall(extracted, filter="data")
            candidate = extracted / directory.name
            if not index_ready(candidate):
                raise ValueError("Index asset is incomplete")
            os.replace(candidate, directory)
