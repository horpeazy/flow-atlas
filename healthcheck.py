"""Container readiness: Streamlit responds and the mounted index is present."""

import os
from pathlib import Path
from urllib.request import urlopen

from flow_atlas.operations.production_guard import load_limits
from flow_atlas.retrieval.rag_client import active_index


def main() -> None:
    load_limits()
    chroma_dir = Path(os.environ.get("CHROMA_DIR", "./chroma_db_n8n"))
    manifest = active_index(str(chroma_dir))
    if not (chroma_dir / "chroma.sqlite3").is_file() or not manifest.get("collection"):
        raise SystemExit(1)
    with urlopen("http://127.0.0.1:8501/_stcore/health", timeout=3) as response:
        if response.status != 200:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
