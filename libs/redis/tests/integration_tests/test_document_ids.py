"""Integration tests for caller-supplied document ids."""

from typing import Any, Dict, Generator, List, Tuple, cast
from uuid import uuid4

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from redis import Redis

from langchain_redis import RedisVectorStore

DIMS = 4


@pytest.fixture
def index_name(redis_url: str) -> Generator[str, None, None]:
    name = f"document_ids_{uuid4().hex[:8]}"
    yield name
    client = Redis.from_url(redis_url)
    try:
        client.ft(name).dropindex(delete_documents=True)
    finally:
        client.close()


@pytest.fixture(params=["hash", "json"])
def config(
    request: pytest.FixtureRequest, redis_url: str, index_name: str
) -> Dict[str, Any]:
    return {
        "redis_url": redis_url,
        "index_name": index_name,
        "embedding_dimensions": DIMS,
        "storage_type": request.param,
    }


def _contents_by_id(store: RedisVectorStore, ids: List[str]) -> Dict[str, str]:
    return {doc.id: doc.page_content for doc in store.get_by_ids(ids) if doc.id}


def _mixed_batch(doc_id: str) -> List[Document]:
    """One document with an id, followed by two without."""
    return [
        Document(page_content=doc_id, id=doc_id),
        Document(page_content=f"{doc_id} first without id"),
        Document(page_content=f"{doc_id} second without id"),
    ]


def _assert_stored(
    store: RedisVectorStore, batch: List[Document], ids: List[str]
) -> None:
    assert ids[0] == batch[0].id
    assert len(set(ids)) == len(batch)
    assert _contents_by_id(store, ids) == {
        id_: doc.page_content for id_, doc in zip(ids, batch)
    }


def test_from_documents_uses_document_ids(config: Dict[str, Any]) -> None:
    docs = [
        Document(page_content="foo", id="doc-1"),
        Document(page_content="bar", id="doc-2"),
    ]

    result = RedisVectorStore.from_documents(
        docs, DeterministicFakeEmbedding(size=DIMS), return_keys=True, **config
    )
    store, keys = cast(Tuple[RedisVectorStore, List[str]], result)

    assert keys == ["doc-1", "doc-2"]
    assert _contents_by_id(store, keys) == {"doc-1": "foo", "doc-2": "bar"}


def test_from_texts_uses_ids(config: Dict[str, Any]) -> None:
    store = RedisVectorStore.from_texts(
        ["foo", "bar"],
        DeterministicFakeEmbedding(size=DIMS),
        ids=["doc-1", "doc-2"],
        **config,
    )

    assert _contents_by_id(store, ["doc-1", "doc-2"]) == {
        "doc-1": "foo",
        "doc-2": "bar",
    }


def test_from_texts_prefers_keys_over_ids(config: Dict[str, Any]) -> None:
    store = RedisVectorStore.from_texts(
        ["foo"],
        DeterministicFakeEmbedding(size=DIMS),
        keys=["key-1"],
        ids=["doc-1"],
        **config,
    )

    assert _contents_by_id(store, ["key-1", "doc-1"]) == {"key-1": "foo"}


@pytest.mark.parametrize("argument", ["ids", "keys"])
def test_from_documents_prefers_explicit_ids_over_document_ids(
    config: Dict[str, Any], argument: str
) -> None:
    config[argument] = ["explicit-1"]

    store = RedisVectorStore.from_documents(
        [Document(page_content="foo", id="doc-1")],
        DeterministicFakeEmbedding(size=DIMS),
        **config,
    )

    assert _contents_by_id(store, ["explicit-1", "doc-1"]) == {"explicit-1": "foo"}


def test_from_documents_with_same_ids_updates_documents(
    config: Dict[str, Any],
) -> None:
    RedisVectorStore.from_documents(
        [Document(page_content="v1", id="doc-1")],
        DeterministicFakeEmbedding(size=DIMS),
        **config,
    )

    store = RedisVectorStore.from_documents(
        [Document(page_content="v2", id="doc-1")],
        DeterministicFakeEmbedding(size=DIMS),
        **config,
    )

    assert [doc.page_content for doc in store.similarity_search("v2", k=10)] == ["v2"]


@pytest.mark.parametrize("return_all", [False, True])
@pytest.mark.parametrize("with_scores", [False, True])
def test_search_ids_round_trip(
    config: Dict[str, Any], return_all: bool, with_scores: bool
) -> None:
    """Search IDs can retrieve and delete the same documents, without key prefixes."""
    store = RedisVectorStore(DeterministicFakeEmbedding(size=DIMS), **config)
    ids = store.add_texts(
        ["foo", "bar"],
        ids=["section:one", "section:two"],
        metadatas=[{"source": "first"}, {"source": "second"}],
    )

    if with_scores:
        documents = [
            doc
            for doc, _ in store.similarity_search_with_score(
                "query", k=2, return_all=return_all
            )
        ]
    else:
        documents = store.similarity_search("query", k=2, return_all=return_all)

    assert {
        doc.id: (doc.page_content, doc.metadata["source"]) for doc in documents
    } == {
        "section:one": ("foo", "first"),
        "section:two": ("bar", "second"),
    }
    search_ids = [doc.id for doc in documents if doc.id is not None]
    assert _contents_by_id(store, search_ids) == dict(zip(ids, ["foo", "bar"]))
    assert store.delete(search_ids) is True
    assert store.get_by_ids(ids) == []


def test_add_documents_generates_ids_for_documents_without_one(
    config: Dict[str, Any],
) -> None:
    store = RedisVectorStore(DeterministicFakeEmbedding(size=DIMS), **config)
    first, second = _mixed_batch("doc-1"), _mixed_batch("doc-2")

    first_ids = store.add_documents(first)
    second_ids = store.add_documents(second)

    # The second batch must not overwrite the first one's documents.
    _assert_stored(store, first, first_ids)
    _assert_stored(store, second, second_ids)


def test_from_documents_generates_ids_for_documents_without_one(
    config: Dict[str, Any],
) -> None:
    batch = _mixed_batch("doc-1")

    result = RedisVectorStore.from_documents(
        batch, DeterministicFakeEmbedding(size=DIMS), return_keys=True, **config
    )
    store, keys = cast(Tuple[RedisVectorStore, List[str]], result)

    _assert_stored(store, batch, keys)


async def test_afrom_documents_uses_document_ids(config: Dict[str, Any]) -> None:
    store = await RedisVectorStore.afrom_documents(
        [Document(page_content="foo", id="doc-1")],
        DeterministicFakeEmbedding(size=DIMS),
        **config,
    )

    assert _contents_by_id(store, ["doc-1"]) == {"doc-1": "foo"}


async def test_afrom_texts_uses_ids(config: Dict[str, Any]) -> None:
    store = await RedisVectorStore.afrom_texts(
        ["foo", "bar"],
        DeterministicFakeEmbedding(size=DIMS),
        ids=["doc-1", "doc-2"],
        **config,
    )

    assert _contents_by_id(store, ["doc-1", "doc-2"]) == {
        "doc-1": "foo",
        "doc-2": "bar",
    }


async def test_aadd_documents_generates_ids_for_documents_without_one(
    config: Dict[str, Any],
) -> None:
    store = RedisVectorStore(DeterministicFakeEmbedding(size=DIMS), **config)
    batch = _mixed_batch("doc-1")

    ids = await store.aadd_documents(batch)

    _assert_stored(store, batch, ids)
