from typing import Generator, List
from uuid import uuid4

import pytest
from langchain_core.embeddings import Embeddings
from redis import Redis
from redis.utils import HIREDIS_AVAILABLE
from redisvl.schema import IndexSchema  # type: ignore[import]

from langchain_redis import RedisConfig, RedisVectorStore
from tests.integration_tests.embed_patch import CONSTANT_EMBEDDING_DIMS

LATIN1_TEXT_THAT_IS_NOT_UTF8 = "café"
LATIN1_TEXT_WHOSE_BYTES_ARE_ALSO_UTF8 = "Ã©"
LATIN1_BYTES_THAT_ARE_NOT_UTF8 = LATIN1_TEXT_THAT_IS_NOT_UTF8.encode("latin-1")

requires_commands_in_the_client_encoding = pytest.mark.skipif(
    HIREDIS_AVAILABLE,
    reason="hiredis packs commands as UTF-8 whatever the client encoding is",
)


@pytest.fixture
def decoding_client(redis_url: str) -> Generator[Redis, None, None]:
    client = Redis.from_url(redis_url, decode_responses=True)
    yield client
    client.close()


@pytest.fixture(params=["hash", "json"])
def store(
    request: pytest.FixtureRequest,
    decoding_client: Redis,
    constant_embeddings: Embeddings,
) -> Generator[RedisVectorStore, None, None]:
    config = RedisConfig(
        index_name=f"decode_responses_{uuid4().hex[:8]}",
        redis_client=decoding_client,
        embedding_dimensions=CONSTANT_EMBEDDING_DIMS,
        storage_type=request.param,
    )
    vector_store = RedisVectorStore(constant_embeddings, config=config)
    vector_store.add_texts(
        ["foo", "bar"],
        metadatas=[{"source": "first"}, {"source": "second"}],
        ids=["a", "b"],
    )
    yield vector_store
    vector_store.index.delete(drop=True)


@pytest.fixture
def store_of_another_index_on_the_same_prefix(
    store: RedisVectorStore,
    decoding_client: Redis,
    constant_embeddings: Embeddings,
) -> Generator[RedisVectorStore, None, None]:
    config = RedisConfig(
        index_name=f"{store.config.index_name}_other",
        key_prefix=store.config.index_name,
        redis_client=decoding_client,
        embedding_dimensions=CONSTANT_EMBEDDING_DIMS,
        storage_type=store.config.storage_type,
    )
    vector_store = RedisVectorStore(constant_embeddings, config=config)
    yield vector_store
    vector_store.index.delete(drop=False)


@pytest.fixture
def bytes_client(redis_url: str) -> Generator[Redis, None, None]:
    client = Redis.from_url(redis_url)
    yield client
    client.close()


@pytest.fixture
def latin1_client(redis_url: str) -> Generator[Redis, None, None]:
    client = Redis.from_url(redis_url, decode_responses=True, encoding="latin-1")
    yield client
    client.close()


@pytest.fixture
def replacing_client(redis_url: str) -> Generator[Redis, None, None]:
    client = Redis.from_url(redis_url, decode_responses=True, encoding_errors="replace")
    yield client
    client.close()


def _empty_hash_store(client: Redis, embeddings: Embeddings) -> RedisVectorStore:
    config = RedisConfig(
        index_name=f"decode_responses_{uuid4().hex[:8]}",
        redis_client=client,
        embedding_dimensions=CONSTANT_EMBEDDING_DIMS,
    )
    return RedisVectorStore(embeddings, config=config)


@pytest.fixture
def latin1_store(
    latin1_client: Redis, constant_embeddings: Embeddings
) -> Generator[RedisVectorStore, None, None]:
    vector_store = _empty_hash_store(latin1_client, constant_embeddings)
    yield vector_store
    vector_store.index.delete(drop=True)


@pytest.fixture
def replacing_store(
    replacing_client: Redis, constant_embeddings: Embeddings
) -> Generator[RedisVectorStore, None, None]:
    vector_store = _empty_hash_store(replacing_client, constant_embeddings)
    yield vector_store
    vector_store.index.delete(drop=True)


@pytest.fixture
def latin1_store_with_legacy_text_marker(
    latin1_client: Redis, constant_embeddings: Embeddings
) -> Generator[RedisVectorStore, None, None]:
    index_name = f"propriété_{uuid4().hex[:8]}"
    schema = IndexSchema.from_dict(
        {
            "index": {"name": index_name, "prefix": index_name, "storage_type": "hash"},
            "fields": [
                {"name": "text", "type": "text"},
                {
                    "name": "embedding",
                    "type": "vector",
                    "attrs": {
                        "dims": CONSTANT_EMBEDDING_DIMS,
                        "distance_metric": "cosine",
                        "algorithm": "flat",
                        "datatype": "float32",
                    },
                },
                {"name": "_metadata_json", "type": "text"},
                {"name": "_index_name", "type": "text"},
            ],
        }
    )
    vector_store = RedisVectorStore(
        constant_embeddings, schema=schema, redis_client=latin1_client
    )
    vector_store.add_texts(["foo"], ids=["a"])
    yield vector_store
    vector_store.index.delete(drop=True)


def _overwrite_content_with_bytes(
    bytes_client: Redis, vector_store: RedisVectorStore, document_id: str, raw: bytes
) -> None:
    bytes_client.hset(
        vector_store.index.key(document_id), vector_store.config.content_field, raw
    )


def _contents_by_id(vector_store: RedisVectorStore, ids: List[str]) -> List[str]:
    return [doc.page_content for doc in vector_store.get_by_ids(ids)]


def _searched_contents(vector_store: RedisVectorStore) -> List[str]:
    return sorted(doc.page_content for doc in vector_store.similarity_search("foo"))


def test_get_by_ids_returns_the_stored_documents(store: RedisVectorStore) -> None:
    documents = store.get_by_ids(["a", "b"])

    assert {doc.id: (doc.page_content, doc.metadata) for doc in documents} == {
        "a": ("foo", {"source": "first"}),
        "b": ("bar", {"source": "second"}),
    }


def test_add_texts_overwrites_an_existing_id(store: RedisVectorStore) -> None:
    store.add_texts(["foo updated"], ids=["a"])

    assert _searched_contents(store) == ["bar", "foo updated"]


def test_add_texts_refuses_an_id_owned_by_another_index(
    store: RedisVectorStore,
    store_of_another_index_on_the_same_prefix: RedisVectorStore,
) -> None:
    with pytest.raises(ValueError, match="index ownership could not be verified"):
        store_of_another_index_on_the_same_prefix.add_texts(["hijacked"], ids=["a"])

    assert _searched_contents(store) == ["bar", "foo"]


def test_delete_removes_the_document(store: RedisVectorStore) -> None:
    assert store.delete(["b"]) is True

    assert _searched_contents(store) == ["foo"]


def test_delete_keeps_a_document_owned_by_another_index(
    store: RedisVectorStore,
    store_of_another_index_on_the_same_prefix: RedisVectorStore,
) -> None:
    assert store_of_another_index_on_the_same_prefix.delete(["a"]) is False

    assert _searched_contents(store) == ["bar", "foo"]


def test_similarity_search_return_all_returns_the_documents(
    store: RedisVectorStore,
) -> None:
    documents = store.similarity_search("foo", return_all=True)

    assert sorted(doc.page_content for doc in documents) == ["bar", "foo"]


def test_similarity_search_with_score_return_all_returns_the_documents(
    store: RedisVectorStore,
) -> None:
    results = store.similarity_search_with_score("foo", return_all=True)

    assert sorted(doc.page_content for doc, _ in results) == ["bar", "foo"]


@pytest.mark.parametrize(
    "text",
    [LATIN1_TEXT_THAT_IS_NOT_UTF8, LATIN1_TEXT_WHOSE_BYTES_ARE_ALSO_UTF8],
    ids=["not-utf8", "also-valid-utf8"],
)
def test_get_by_ids_decodes_text_with_the_client_encoding(
    latin1_store: RedisVectorStore, bytes_client: Redis, text: str
) -> None:
    latin1_store.add_texts(["foo"], ids=["a"])
    _overwrite_content_with_bytes(
        bytes_client, latin1_store, "a", text.encode("latin-1")
    )

    assert _contents_by_id(latin1_store, ["a"]) == [text]


def test_return_all_search_decodes_text_with_the_client_encoding(
    latin1_store: RedisVectorStore, bytes_client: Redis
) -> None:
    latin1_store.add_texts(["foo"], ids=["a"])
    _overwrite_content_with_bytes(
        bytes_client,
        latin1_store,
        "a",
        LATIN1_TEXT_WHOSE_BYTES_ARE_ALSO_UTF8.encode("latin-1"),
    )

    documents = latin1_store.similarity_search("foo", return_all=True)

    assert [doc.page_content for doc in documents] == [
        LATIN1_TEXT_WHOSE_BYTES_ARE_ALSO_UTF8
    ]


def test_get_by_ids_applies_the_client_encoding_errors_policy(
    replacing_store: RedisVectorStore, bytes_client: Redis
) -> None:
    replacing_store.add_texts(["foo"], ids=["a"])
    _overwrite_content_with_bytes(
        bytes_client, replacing_store, "a", LATIN1_BYTES_THAT_ARE_NOT_UTF8
    )

    assert _contents_by_id(replacing_store, ["a"]) == [
        LATIN1_BYTES_THAT_ARE_NOT_UTF8.decode("utf-8", errors="replace")
    ]


def test_get_by_ids_reads_a_record_with_a_binary_field_outside_the_schema(
    decoding_client: Redis, constant_embeddings: Embeddings, bytes_client: Redis
) -> None:
    vector_store = _empty_hash_store(decoding_client, constant_embeddings)
    try:
        vector_store.add_texts(["foo"], ids=["a"])
        bytes_client.hset(
            vector_store.index.key("a"), "thumbnail", LATIN1_BYTES_THAT_ARE_NOT_UTF8
        )

        assert _contents_by_id(vector_store, ["a"]) == ["foo"]
    finally:
        vector_store.index.delete(drop=True)


@requires_commands_in_the_client_encoding
def test_legacy_text_marker_in_the_client_encoding_keeps_get_by_ids(
    latin1_store_with_legacy_text_marker: RedisVectorStore,
) -> None:
    assert _contents_by_id(latin1_store_with_legacy_text_marker, ["a"]) == ["foo"]


@requires_commands_in_the_client_encoding
def test_legacy_text_marker_in_the_client_encoding_keeps_updates(
    latin1_store_with_legacy_text_marker: RedisVectorStore,
) -> None:
    latin1_store_with_legacy_text_marker.add_texts(["foo updated"], ids=["a"])

    assert _contents_by_id(latin1_store_with_legacy_text_marker, ["a"]) == [
        "foo updated"
    ]


@requires_commands_in_the_client_encoding
def test_legacy_text_marker_in_the_client_encoding_keeps_delete(
    latin1_store_with_legacy_text_marker: RedisVectorStore,
) -> None:
    assert latin1_store_with_legacy_text_marker.delete(["a"]) is True

    assert _contents_by_id(latin1_store_with_legacy_text_marker, ["a"]) == []
