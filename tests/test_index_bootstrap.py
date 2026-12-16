"""Pinned index asset installation must fail closed on bad downloads."""

from io import BytesIO
import hashlib
import json
import tarfile
from unittest.mock import patch

import pytest

from flow_atlas.operations import index_bootstrap


def _archive(files):
    output = BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as archive:
        for name, contents in files.items():
            data = contents.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, BytesIO(data))
    return output.getvalue()


def _artifact(path, data):
    path.write_text(json.dumps({
        "url": "https://github.com/horpeazy/flow-atlas/releases/download/test/index.tar.gz",
        "sha256": hashlib.sha256(data).hexdigest(),
    }))


def test_installs_checked_index_once(tmp_path):
    directory = tmp_path / "chroma_db_n8n"
    data = _archive({
        "chroma_db_n8n/active_index.json": "{}",
        "chroma_db_n8n/chroma.sqlite3": "sqlite",
    })
    artifact = tmp_path / "artifact.json"
    _artifact(artifact, data)
    with patch.object(index_bootstrap, "urlopen", return_value=BytesIO(data)) as download:
        index_bootstrap.install_index(directory, artifact)
        index_bootstrap.install_index(directory, artifact)
    assert index_bootstrap.index_ready(directory)
    assert download.call_count == 1


def test_bad_checksum_never_installs_index(tmp_path):
    directory = tmp_path / "chroma_db_n8n"
    data = _archive({"chroma_db_n8n/active_index.json": "{}"})
    artifact = tmp_path / "artifact.json"
    _artifact(artifact, data)
    artifact.write_text(artifact.read_text().replace(hashlib.sha256(data).hexdigest(), "0" * 64))
    with patch.object(index_bootstrap, "urlopen", return_value=BytesIO(data)):
        with pytest.raises(ValueError, match="checksum"):
            index_bootstrap.install_index(directory, artifact)
    assert not directory.exists()


def test_unexpected_archive_path_is_rejected(tmp_path):
    directory = tmp_path / "chroma_db_n8n"
    data = _archive({"other/active_index.json": "{}"})
    artifact = tmp_path / "artifact.json"
    _artifact(artifact, data)
    with patch.object(index_bootstrap, "urlopen", return_value=BytesIO(data)):
        with pytest.raises(ValueError, match="unexpected path"):
            index_bootstrap.install_index(directory, artifact)
    assert not directory.exists()
