import os
from dataclasses import replace

import pytest

from app.chunking import load_chunks
from app.config import ROOT
from app.store import FileStore, PgVectorStore
from tests.fakes import FakeEmbedder

URL = os.environ.get("TEST_DATABASE_URL")
CHUNKS = load_chunks(ROOT / "data" / "docs")


def test_file_store_round_trip(tmp_path):
    embedder = FakeEmbedder()
    FileStore(tmp_path).sync(CHUNKS, embedder)
    store = FileStore(tmp_path)
    assert store.load() == CHUNKS
    found = store.search(embedder.embed_query("crumb tray toaster"), 5)
    assert len(found) == 5
    assert found[0][0].startswith("to-120-toaster")


def test_file_store_explains_a_missing_index(tmp_path):
    with pytest.raises(RuntimeError, match=r"app\.ingest"):
        FileStore(tmp_path).load()


@pytest.fixture
def pg():
    if not URL:
        pytest.skip("TEST_DATABASE_URL is not set")
    import psycopg

    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS chunks")
    store = PgVectorStore(URL)
    yield store
    store.pool.close()


def test_postgres_embeds_only_what_changed(pg):
    embedder = FakeEmbedder()
    assert pg.sync(CHUNKS, embedder) == {"embedded": len(CHUNKS), "unchanged": 0, "deleted": 0}
    assert pg.sync(CHUNKS, embedder)["embedded"] == 0

    edited = [replace(CHUNKS[0], text="New text"), *CHUNKS[2:]]
    assert pg.sync(edited, embedder) == {
        "embedded": 1,
        "unchanged": len(CHUNKS) - 2,
        "deleted": 1,
    }
    assert embedder.embedded == len(CHUNKS) + 1
    assert {c.id: c.text for c in pg.load()} == {c.id: c.text for c in edited}


def test_postgres_replaces_every_vector_when_the_model_changes(pg):
    embedder = FakeEmbedder()
    pg.sync(CHUNKS, embedder)
    embedder.name = "another-model"
    assert pg.sync(CHUNKS, embedder)["embedded"] == len(CHUNKS)


def test_postgres_and_file_store_agree(pg, tmp_path):
    embedder = FakeEmbedder()
    file_store = FileStore(tmp_path)
    file_store.sync(CHUNKS, embedder)
    file_store.load()
    pg.sync(CHUNKS, embedder)
    for query in ("battery pack price", "grinder jammed", "delete my account"):
        vector = embedder.embed_query(query)
        a, b = file_store.search(vector, 5), pg.search(vector, 5)
        assert [s for _, s in a] == pytest.approx([s for _, s in b], abs=1e-4)
