"""Integration tests for caller-supplied document ids."""

from typing import Any, Callable, Dict, Generator, List, Tuple, cast
from uuid import uuid4

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from redis import Redis
from redisvl.schema import IndexSchema  # type: ignore[import]

from langchain_redis import RedisVectorStore

DIMS = 4


class ConstantEmbeddings(Embeddings):
    """All texts share one vector; these tests look documents up by id."""

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [[0.1] * DIMS for _ in texts]

    def embed_query(self, text: str) -> List[float]:
        return [0.1] * DIMS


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
        docs, ConstantEmbeddings(), return_keys=True, **config
    )
    store, keys = cast(Tuple[RedisVectorStore, List[str]], result)

    assert keys == ["doc-1", "doc-2"]
    assert _contents_by_id(store, keys) == {"doc-1": "foo", "doc-2": "bar"}


def test_from_texts_uses_ids(config: Dict[str, Any]) -> None:
    store = RedisVectorStore.from_texts(
        ["foo", "bar"], ConstantEmbeddings(), ids=["doc-1", "doc-2"], **config
    )

    assert _contents_by_id(store, ["doc-1", "doc-2"]) == {
        "doc-1": "foo",
        "doc-2": "bar",
    }


def test_from_texts_prefers_keys_over_ids(config: Dict[str, Any]) -> None:
    store = RedisVectorStore.from_texts(
        ["foo"], ConstantEmbeddings(), keys=["key-1"], ids=["doc-1"], **config
    )

    assert _contents_by_id(store, ["key-1", "doc-1"]) == {"key-1": "foo"}


@pytest.mark.parametrize("argument", ["ids", "keys"])
def test_from_documents_prefers_explicit_ids_over_document_ids(
    config: Dict[str, Any], argument: str
) -> None:
    config[argument] = ["explicit-1"]

    store = RedisVectorStore.from_documents(
        [Document(page_content="foo", id="doc-1")], ConstantEmbeddings(), **config
    )

    assert _contents_by_id(store, ["explicit-1", "doc-1"]) == {"explicit-1": "foo"}


def test_from_documents_with_same_ids_updates_documents(
    config: Dict[str, Any],
) -> None:
    RedisVectorStore.from_documents(
        [Document(page_content="v1", id="doc-1")], ConstantEmbeddings(), **config
    )

    store = RedisVectorStore.from_documents(
        [Document(page_content="v2", id="doc-1")], ConstantEmbeddings(), **config
    )

    assert [doc.page_content for doc in store.similarity_search("v2", k=10)] == ["v2"]


def test_add_documents_generates_ids_for_documents_without_one(
    config: Dict[str, Any],
) -> None:
    store = RedisVectorStore(ConstantEmbeddings(), **config)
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
        batch, ConstantEmbeddings(), return_keys=True, **config
    )
    store, keys = cast(Tuple[RedisVectorStore, List[str]], result)

    _assert_stored(store, batch, keys)


async def test_afrom_documents_uses_document_ids(config: Dict[str, Any]) -> None:
    store = await RedisVectorStore.afrom_documents(
        [Document(page_content="foo", id="doc-1")], ConstantEmbeddings(), **config
    )

    assert _contents_by_id(store, ["doc-1"]) == {"doc-1": "foo"}


async def test_afrom_texts_uses_ids(config: Dict[str, Any]) -> None:
    store = await RedisVectorStore.afrom_texts(
        ["foo", "bar"], ConstantEmbeddings(), ids=["doc-1", "doc-2"], **config
    )

    assert _contents_by_id(store, ["doc-1", "doc-2"]) == {
        "doc-1": "foo",
        "doc-2": "bar",
    }


async def test_aadd_documents_generates_ids_for_documents_without_one(
    config: Dict[str, Any],
) -> None:
    store = RedisVectorStore(ConstantEmbeddings(), **config)
    batch = _mixed_batch("doc-1")

    ids = await store.aadd_documents(batch)

    _assert_stored(store, batch, ids)


SEARCHES: Dict[str, Callable[[RedisVectorStore], List[Document]]] = {
    "similarity_search": lambda store: store.similarity_search("apple", k=2),
    "similarity_search_return_all": lambda store: store.similarity_search(
        "apple", k=2, return_all=True
    ),
    "similarity_search_with_score": lambda store: [
        doc for doc, _ in store.similarity_search_with_score("apple", k=2)
    ],
    "similarity_search_by_vector": lambda store: store.similarity_search_by_vector(
        [0.1] * DIMS, k=2
    ),
    "max_marginal_relevance_search": lambda store: store.max_marginal_relevance_search(
        "apple", k=2, fetch_k=2
    ),
    "full_text_search": lambda store: store.full_text_search("apple", k=2),
    "hybrid_search": lambda store: store.hybrid_search("apple", k=2),
}


@pytest.mark.parametrize("search", SEARCHES.values(), ids=SEARCHES.keys())
def test_search_results_carry_the_document_ids(
    config: Dict[str, Any], search: Callable[[RedisVectorStore], List[Document]]
) -> None:
    store = RedisVectorStore(ConstantEmbeddings(), **config)
    store.add_documents(
        [
            Document(page_content="red apple", id="doc-1"),
            Document(page_content="green apple", id="doc-2"),
        ]
    )

    found = search(store)

    assert sorted(doc.id for doc in found if doc.id) == ["doc-1", "doc-2"]
    # The ids are the ones the other methods take
    store.delete([doc.id for doc in found if doc.id])
    assert store.get_by_ids(["doc-1", "doc-2"]) == []


@pytest.mark.parametrize("search", SEARCHES.values(), ids=SEARCHES.keys())
def test_search_results_carry_the_document_ids_with_a_custom_id_field(
    config: Dict[str, Any], search: Callable[[RedisVectorStore], List[Document]]
) -> None:
    # RedisVL returns the Redis key under `id`, whatever `id_field` is configured
    store = RedisVectorStore(ConstantEmbeddings(), id_field="doc_id", **config)
    store.add_documents(
        [
            Document(page_content="red apple", id="doc-1"),
            Document(page_content="green apple", id="doc-2"),
        ]
    )

    found = search(store)

    assert sorted(doc.id for doc in found if doc.id) == ["doc-1", "doc-2"]


@pytest.mark.parametrize("search", SEARCHES.values(), ids=SEARCHES.keys())
def test_search_rejects_an_indexed_key_field(
    config: Dict[str, Any], search: Callable[[RedisVectorStore], List[Document]]
) -> None:
    # An indexed `__key` field would stand in for the Redis key of the results, so
    # deleting a result by its id could remove another document
    store = RedisVectorStore(
        ConstantEmbeddings(),
        metadata_schema=[{"name": "__key", "type": "tag"}],
        **config,
    )
    store.add_documents(
        [
            Document(
                page_content="red apple",
                id="doc-a",
                metadata={"__key": store._index.key("doc-b")},
            ),
            Document(page_content="green apple", id="doc-b"),
        ]
    )

    with pytest.raises(ValueError, match="'__key' is reserved"):
        search(store)
    assert _contents_by_id(store, ["doc-a", "doc-b"]) == {
        "doc-a": "red apple",
        "doc-b": "green apple",
    }


async def test_asimilarity_search_results_carry_the_document_ids(
    config: Dict[str, Any],
) -> None:
    store = RedisVectorStore(ConstantEmbeddings(), **config)
    await store.aadd_documents([Document(page_content="red apple", id="doc-1")])

    found = await store.asimilarity_search("apple", k=1)

    assert [doc.id for doc in found] == ["doc-1"]


HYBRID_METHODS = ["ft_hybrid", "aggregate"]


@pytest.mark.parametrize("method", HYBRID_METHODS)
def test_hybrid_search_ids_with_key_metadata(
    config: Dict[str, Any], method: str
) -> None:
    # A `__key` HASH field would replace the document's key in hybrid results
    store = RedisVectorStore(ConstantEmbeddings(), **config)
    store.add_documents(
        [
            Document(
                page_content="red apple",
                id="doc-a",
                metadata={"__key": store._index.key("doc-b")},
            ),
            Document(page_content="green apple", id="doc-b"),
        ]
    )

    found = store.hybrid_search("apple", k=2, method=method)

    assert sorted((doc.page_content, doc.id) for doc in found) == [
        ("green apple", "doc-b"),
        ("red apple", "doc-a"),
    ]
    store.delete(["doc-a"])
    assert _contents_by_id(store, ["doc-a", "doc-b"]) == {"doc-b": "green apple"}


@pytest.mark.parametrize("as_list", [False, True], ids=["string", "list"])
@pytest.mark.parametrize("method", HYBRID_METHODS)
def test_hybrid_search_rejects_a_key_hidden_by_a_hash_field(
    redis_url: str, index_name: str, method: str, as_list: bool
) -> None:
    # Earlier versions stored `__key` metadata as a HASH field, a list joined
    store = RedisVectorStore(
        ConstantEmbeddings(),
        redis_url=redis_url,
        index_name=index_name,
        embedding_dimensions=DIMS,
        storage_type="hash",
    )
    other_key = store._index.key("doc-b")
    store.add_documents(
        [
            Document(
                page_content="red apple",
                id="doc-a",
                metadata={"__key": [other_key] if as_list else other_key},
            ),
            Document(page_content="green apple", id="doc-b"),
        ]
    )
    store._index.client.hset(store._index.key("doc-a"), "__key", other_key)

    with pytest.raises(ValueError, match="Delete the document and add it again"):
        store.hybrid_search("apple", k=2, method=method)
    assert _contents_by_id(store, ["doc-a", "doc-b"]) == {
        "doc-a": "red apple",
        "doc-b": "green apple",
    }


@pytest.mark.parametrize("protocol", [2, 3])
@pytest.mark.parametrize("method", HYBRID_METHODS)
def test_hybrid_search_rejects_an_attribute_aliased_as_key(
    config: Dict[str, Any], method: str, protocol: int
) -> None:
    # The alias is only in the live index: a schema read back from Redis drops it.
    # FT.INFO lists its attributes as name/value pairs on RESP2, mappings on RESP3.
    client = Redis.from_url(config["redis_url"], protocol=protocol)
    settings = {key: value for key, value in config.items() if key != "redis_url"}
    store = RedisVectorStore(ConstantEmbeddings(), redis_client=client, **settings)
    store.add_documents([Document(page_content="red apple", id="doc-a")])
    identifier = "$.stored_key" if config["storage_type"] == "json" else "stored_key"
    store._index.client.execute_command(
        "FT.ALTER", store._index.name, "SCHEMA", "ADD", identifier, "AS", "__key", "TAG"
    )

    with pytest.raises(ValueError, match="named or aliased '__key'"):
        store.hybrid_search("apple", k=1, method=method)


@pytest.mark.parametrize("method", HYBRID_METHODS)
def test_hybrid_search_ids_on_hash_without_metadata_json(
    redis_url: str, index_name: str, method: str
) -> None:
    # Without _metadata_json, a `__key` HASH field can't be told from the key,
    # and an indexed `id` metadata field must not stand in for it either
    schema = IndexSchema.from_dict(
        {
            "index": {
                "name": index_name,
                "prefix": index_name,
                "storage_type": "hash",
            },
            "fields": [
                {"name": "text", "type": "text"},
                {
                    "name": "embedding",
                    "type": "vector",
                    "attrs": {"dims": DIMS, "algorithm": "flat"},
                },
                {
                    "name": "_index_name",
                    "type": "tag",
                    "attrs": {"case_sensitive": True},
                },
                {"name": "id", "type": "tag"},
            ],
        }
    )
    store = RedisVectorStore(
        ConstantEmbeddings(), index_schema=schema, redis_url=redis_url
    )
    store.add_documents(
        [
            Document(page_content="red apple", id="doc-a"),
            Document(
                page_content="green apple",
                id="doc-b",
                metadata={"id": store._index.key("doc-c")},
            ),
            Document(page_content="yellow banana", id="doc-c"),
        ]
    )
    store._index.client.hset(
        store._index.key("doc-a"), "__key", store._index.key("doc-b")
    )

    found = store.hybrid_search("apple", k=3, method=method)

    assert sorted((doc.page_content, doc.id) for doc in found) == [
        ("green apple", None),
        ("red apple", None),
        ("yellow banana", None),
    ]
