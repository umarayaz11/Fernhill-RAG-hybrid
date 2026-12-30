"""Build or update the search index: python -m app.ingest"""

from app.chunking import load_chunks
from app.config import get_settings
from app.models import BgeEmbedder
from app.store import open_store


def main() -> None:
    settings = get_settings()
    chunks = load_chunks(settings.docs_dir)
    embedder = BgeEmbedder(settings.models_dir / "embedder", settings.onnx_threads)
    store = open_store(
        settings.database_url.get_secret_value(), settings.index_dir, embedder.dimensions
    )
    counts = store.sync(chunks, embedder)
    print(f"{type(store).__name__}: " + ", ".join(f"{v} {k}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
