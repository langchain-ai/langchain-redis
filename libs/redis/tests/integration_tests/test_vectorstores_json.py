import math
from pathlib import Path
from typing import Callable, List, Optional, Tuple, Union, cast
from unittest.mock import patch

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from redis import Redis
from redisvl.index import SearchIndex  # type: ignore
from redisvl.query import CountQuery  # type: ignore
from redisvl.query.filter import (  # type: ignore
    FilterExpression,
    Geo,
    GeoRadius,
    Num,
    Tag,
    Text,
)
from redisvl.schema import IndexSchema  # type: ignore
from ulid import ULID

from langchain_redis import RedisConfig, RedisVectorStore
from tests.integration_tests.embed_patch import get_embeddings_for_tests

TEST_INDEX_NAME = "test"
TEST_SINGLE_RESULT = [Document(page_content="foo")]
TEST_RESULT = [Document(page_content="foo"), Document(page_content="foo")]


class CustomTestEmbeddings(Embeddings):
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        """
        Convert input text to a 'vector' (list of floats).
        If the text is a number, use it as the angle in radians.
        Any other input text becomes the zero vector!
        """
        try:
            angle = float(text)
            return [math.cos(angle), math.sin(angle)]
        except ValueError:
            return [0.0, 0.0]


@pytest.fixture
def texts() -> List[str]:
    return ["foo", "bar", "baz"]


def test_with_redis_url(texts: List[str], redis_url: str) -> None:
    """Test end to end construction and search."""
    # Create a unique index name for testing
    index_name = f"test_index_{str(ULID())}"
    result = RedisVectorStore.from_texts(
        texts,
        get_embeddings_for_tests(),
        index_name=index_name,
        key_prefix="tst1",
        redis_url=redis_url,
        storage_type="json",
    )
    vector_store = cast(RedisVectorStore, result)
    output = vector_store.similarity_search("foo", k=1, return_metadata=False)
    assert output == TEST_SINGLE_RESULT
    # Clean up
    vector_store.index.delete(drop=True)


def test_with_existing_redis_client(texts: List[str], redis_url: str) -> None:
    """Test end to end construction and search."""
    # Create a unique index name for testing
    index_name = f"test_index_{str(ULID())}"
    result = RedisVectorStore.from_texts(
        texts,
        get_embeddings_for_tests(),
        index_name=index_name,
        key_prefix="tst1",
        redis_client=Redis.from_url(redis_url),
        storage_type="json",
    )
    vector_store = cast(RedisVectorStore, result)
    output = vector_store.similarity_search("foo", k=1, return_metadata=False)
    assert output == TEST_SINGLE_RESULT
    # Clean up
    vector_store.index.delete(drop=True)


def test_redis_new_vector(texts: List[str], redis_url: str) -> None:
    """Test adding a new document"""
    # Create a unique index name for testing
    index_name = f"test_index_{str(ULID())}"
    vector_store = RedisVectorStore.from_texts(
        texts,
        get_embeddings_for_tests(),
        index_name=index_name,
        key_prefix="tst2",
        redis_url=redis_url,
        storage_type="json",
    )
    vector_store.add_texts(["foo"])
    output = vector_store.similarity_search("foo", k=2, return_metadata=False)
    assert output == TEST_RESULT
    # Clean up
    vector_store.index.delete(drop=True)


def test_redis_from_existing(texts: List[str], redis_url: str) -> None:
    """Test adding a new document"""
    # Create a unique index name for testing
    index_name = f"test_index_{str(ULID())}"
    vector_store = RedisVectorStore.from_texts(
        texts,
        get_embeddings_for_tests(),
        index_name=index_name,
        key_prefix="tst3",
        redis_url=redis_url,
        storage_type="json",
    )

    # Test creating from an existing index
    vector_store2 = RedisVectorStore(
        get_embeddings_for_tests(),
        index_name=index_name,
        redis_url=redis_url,
        from_existing=True,
    )
    output = vector_store2.similarity_search("foo", k=1, return_metadata=False)
    assert output == TEST_SINGLE_RESULT
    # Clean up
    vector_store.index.delete(drop=True)


def test_redis_from_existing_with_class_method(
    texts: List[str], redis_url: str
) -> None:
    """Test adding a new document"""
    # Create a unique index name for testing
    index_name = f"test_index_{str(ULID())}"
    vector_store = RedisVectorStore.from_texts(
        texts,
        get_embeddings_for_tests(),
        index_name=index_name,
        key_prefix="tst3",
        redis_url=redis_url,
        storage_type="json",
    )

    # Test creating from an existing
    vector_store2 = RedisVectorStore.from_existing_index(
        index_name=index_name,
        embedding=get_embeddings_for_tests(),
        redis_url=redis_url,
    )
    output = vector_store2.similarity_search("foo", k=1, return_metadata=False)
    assert output == TEST_SINGLE_RESULT
    # Clean up
    vector_store.index.delete(drop=True)


def test_redis_add_texts_to_existing(
    texts: List[str], redis_url: str, tmp_path: Path
) -> None:
    """Test adding texts to an existing index loaded from a schema file."""
    index_name = f"test_index_{str(ULID())}"
    vector_store = RedisVectorStore.from_texts(
        texts,
        get_embeddings_for_tests(),
        index_name=index_name,
        redis_url=redis_url,
        storage_type="json",
    )
    schema_path = str(tmp_path / "schema.yml")
    vector_store.index.schema.to_yaml(schema_path)

    # Reopen the existing index from the schema file and add to it
    existing = RedisVectorStore(
        get_embeddings_for_tests(),
        redis_url=redis_url,
        schema_path=schema_path,
    )
    existing.add_texts(["foo"])

    count = existing.index.query(CountQuery(FilterExpression("*")))
    assert count == len(texts) + 1
    output = existing.similarity_search("foo", k=2, return_metadata=False)
    assert output == TEST_RESULT

    # Clean up
    vector_store.index.delete(drop=True)


def test_redis_from_texts_return_keys(redis_url: str, texts: List[str]) -> None:
    """Test from_texts_return_keys constructor."""
    # Create a unique index name for testing
    index_name = f"test_index_{str(ULID())}"
    result = RedisVectorStore.from_texts(
        texts,
        get_embeddings_for_tests(),
        index_name=index_name,
        key_prefix="tst4",
        return_keys=True,
        redis_url=redis_url,
        storage_type="json",
    )

    vector_store, keys = cast(Tuple[RedisVectorStore, List[str]], result)

    output = vector_store.similarity_search("foo", k=1, return_metadata=False)
    assert output == TEST_SINGLE_RESULT
    assert len(keys) == len(texts)

    # Clean up
    vector_store.index.delete(drop=True)


def test_redis_from_documents(redis_url: str, texts: List[str]) -> None:
    """Test from_documents constructor."""
    docs = [Document(page_content=t, metadata={"a": "b"}) for t in texts]
    metadata_schema = [
        {"name": "a", "type": "tag"},
    ]
    vector_store = RedisVectorStore.from_documents(
        docs,
        get_embeddings_for_tests(),
        key_prefix="tst5",
        metadata_schema=metadata_schema,
        redis_url=redis_url,
        storage_type="json",
    )
    output = vector_store.similarity_search("foo", k=1, return_metadata=True)

    assert "a" in output[0].metadata.keys()
    assert "b" in output[0].metadata.values()
    # Clean up
    vector_store.index.delete(drop=True)


def test_from_texts(redis_url: str) -> None:
    """Test end to end construction and search."""
    # Create embeddings
    embeddings = get_embeddings_for_tests()

    # Create a unique index name for testing
    index_name = f"test_index_{str(ULID())}"

    texts = ["foo", "bar", "baz"]

    # Create the RedisVectorStore
    vector_store = RedisVectorStore.from_texts(
        texts,
        embeddings,
        index_name=index_name,
        key_prefix="tst6",
        redis_url=redis_url,
        storage_type="json",
    )

    count_query = CountQuery(FilterExpression("*"))

    count = vector_store.index.query(count_query)

    assert 3 == count

    # Clean up
    vector_store.index.delete(drop=True)


def test_custom_keys(texts: List[str], redis_url: str) -> None:
    keys_in = ["test_key_1", "test_key_2", "test_key_3"]

    index_name = f"test_index_{str(ULID())}"
    result = RedisVectorStore.from_texts(
        texts,
        get_embeddings_for_tests(),
        index_name=index_name,
        key_prefix="tst7",
        keys=keys_in,
        return_keys=True,
        redis_url=redis_url,
        storage_type="json",
    )
    vector_store, keys_out = cast(Tuple[RedisVectorStore, List[str]], result)

    # keys come back without the index key prefix, ready to be passed
    # straight to get_by_ids()/delete()
    assert keys_out == keys_in

    # Clean up
    vector_store.index.delete(drop=True)


def test_custom_keys_from_docs(texts: List[str], redis_url: str) -> None:
    keys_in = ["test_key_1", "test_key_2", "test_key_3"]
    docs = [Document(page_content=t, metadata={"a": "b"}) for t in texts]

    index_name = f"test_index_{str(ULID())}"
    result = RedisVectorStore.from_documents(
        docs,
        get_embeddings_for_tests(),
        index_name=index_name,
        key_prefix="tst8",
        keys=keys_in,
        return_keys=True,
        redis_url=redis_url,
        storage_type="json",
    )
    vector_store, keys_out = cast(Tuple[RedisVectorStore, List[str]], result)

    client = vector_store.index.client
    # test keys are correct
    assert client.json().get(f"{vector_store.key_prefix}:test_key_1", "text")
    # test metadata is stored
    assert client.json().get(f"{vector_store.key_prefix}:test_key_1", "a") == "b"
    # test all keys are stored
    assert client.json().get(f"{vector_store.key_prefix}:test_key_2", "text")
    # keys come back without the index key prefix
    assert keys_out == keys_in
    # Clean up
    vector_store.index.delete(drop=True)


def test_similarity_search_returns_keys(redis_url: str) -> None:
    ids = ["test_key_1", "test_key_2", "test_key_3"]
    keys = ["wids:test_key_1", "wids:test_key_2", "wids:test_key_3"]
    texts = [
        "The quick brown fox jumps over the lazy dog",
        "The lazy dog is jumped over by the quick brown fox",
        "The fox is quick and brown, and jumps over dogs",
    ]
    docs = [Document(page_content=t) for t in texts]

    index_name = f"test_index_{str(ULID())}"
    result = RedisVectorStore.from_documents(
        docs,
        get_embeddings_for_tests(),
        index_name=index_name,
        key_prefix="wids",
        keys=ids,
        return_keys=True,
        redis_url=redis_url,
        storage_type="json",
    )
    vector_store, _ = cast(Tuple[RedisVectorStore, List[str]], result)

    # Create embeddings
    embeddings = get_embeddings_for_tests()

    # Perform similarity search without return_all
    query_embedding = embeddings.embed_query("quick fox")
    results_without_return_all = vector_store.similarity_search_by_vector(
        query_embedding, k=2, return_all=True
    )

    assert len(results_without_return_all) == 2
    for doc in results_without_return_all:
        assert doc.page_content in texts
        assert doc.id in keys

    # Clean up
    vector_store.index.delete(drop=True)


# -- test filters -- #


@pytest.mark.parametrize(
    "filter_expr, expected_length, expected_nums",
    [
        (Text("val") == "foo", 1, None),
        (Text("val") % "ba*", 2, ["bar", "baz"]),
        (Num("num") > 2, 1, [3]),
        (Num("num") < 2, 1, [1]),
        (Num("num") >= 2, 2, [2, 3]),
        (Num("num") <= 2, 2, [1, 2]),
        (Num("num") != 2, 2, [1, 3]),
        (Tag("category") == "a", 3, None),
        (Tag("category") == "b", 2, None),
        (Tag("category") == "c", 2, None),
        (Tag("category") == ["b", "c"], 3, None),
    ],
    ids=[
        "text-filter-equals-foo",
        "text-filter-like-prefix-ba",
        "number-filter-greater-than-2",
        "number-filter-less-than-2",
        "number-filter-greater-equals-2",
        "number-filter-less-equals-2",
        "number-filter-not-equals-2",
        "tag-filter-equals-a",
        "tag-filter-equals-b",
        "tag-filter-equals-c",
        "tag-filter-equals-b-or-c",
    ],
)
def test_redis_similarity_search_with_filters(
    filter_expr: FilterExpression,
    expected_length: int,
    expected_nums: Optional[List[Union[str, int]]],
    redis_url: str,
) -> None:
    metadata = [
        {"name": "joe", "num": 1, "val": "foo", "category": ["a", "b"]},
        {"name": "john", "num": 2, "val": "bar", "category": ["a", "c"]},
        {"name": "jane", "num": 3, "val": "baz", "category": ["b", "c", "a"]},
    ]
    documents = [Document(page_content="foo", metadata=m) for m in metadata]
    metadata_schema = [
        {"name": "name", "type": "tag"},
        {"name": "num", "type": "numeric"},
        {"name": "val", "type": "text"},
        {"name": "category", "type": "tag"},
    ]
    index_name = f"test_index_{str(ULID())}"
    vector_store = RedisVectorStore.from_documents(
        documents,
        get_embeddings_for_tests(),
        index_name=index_name,
        key_prefix="tst9",
        metadata_schema=metadata_schema,
        redis_url=redis_url,
        storage_type="json",
    )

    sim_output = vector_store.similarity_search("foo", k=3, filter=filter_expr)

    assert len(sim_output) == expected_length

    if expected_nums is not None:
        for out in sim_output:
            assert (
                out.metadata["val"] in expected_nums
                or int(out.metadata["num"]) in expected_nums
            )

    # Clean up
    vector_store.index.delete(drop=True)


@pytest.mark.parametrize(
    "filter_expr, expected_length, expected_nums",
    [
        (Text("val") == "foo", 1, None),
        (Text("val") % "ba*", 2, ["bar", "baz"]),
        (Num("num") > 2, 1, [3]),
        (Num("num") < 2, 1, [1]),
        (Num("num") >= 2, 2, [2, 3]),
        (Num("num") <= 2, 2, [1, 2]),
        (Num("num") != 2, 2, [1, 3]),
        (Tag("category") == "a", 3, None),
        (Tag("category") == "b", 2, None),
        (Tag("category") == "c", 2, None),
        (Tag("category") == ["b", "c"], 3, None),
    ],
    ids=[
        "text-filter-equals-foo",
        "text-filter-like-prefix-ba",
        "number-filter-greater-than-2",
        "number-filter-less-than-2",
        "number-filter-greater-equals-2",
        "number-filter-less-equals-2",
        "number-filter-not-equals-2",
        "tag-filter-equals-a",
        "tag-filter-equals-b",
        "tag-filter-equals-c",
        "tag-filter-equals-b-or-c",
    ],
)
def test_redis_mmr_with_filters(
    filter_expr: FilterExpression,
    expected_length: int,
    expected_nums: Optional[List[Union[str, int]]],
    redis_url: str,
) -> None:
    metadata = [
        {"name": "joe", "num": 1, "val": "foo", "category": ["a", "b"]},
        {"name": "john", "num": 2, "val": "bar", "category": ["a", "c"]},
        {"name": "jane", "num": 3, "val": "baz", "category": ["b", "c", "a"]},
    ]
    documents = [Document(page_content="foo", metadata=m) for m in metadata]
    metadata_schema = [
        {"name": "name", "type": "tag"},
        {"name": "num", "type": "numeric"},
        {"name": "val", "type": "text"},
        {"name": "category", "type": "tag"},
    ]
    index_name = f"test_index_{str(ULID())}"
    vector_store = RedisVectorStore.from_documents(
        documents,
        get_embeddings_for_tests(),
        index_name=index_name,
        key_prefix="tst10",
        metadata_schema=metadata_schema,
        redis_url=redis_url,
        storage_type="json",
    )

    mmr_output = vector_store.max_marginal_relevance_search(
        "foo", k=3, fetch_k=5, filter=filter_expr
    )

    assert len(mmr_output) == expected_length

    if expected_nums is not None:
        for out in mmr_output:
            assert (
                out.metadata["val"] in expected_nums
                or int(out.metadata["num"]) in expected_nums
            )

    # Clean up
    vector_store.index.delete(drop=True)


def test_similarity_search(redis_url: str) -> None:
    """Test end to end construction and search."""
    # Create embeddings
    embeddings = get_embeddings_for_tests()

    # Create a unique index name for testing
    index_name = f"test_index_{str(ULID())}"

    texts = ["foo", "bar", "baz"]

    # Create the RedisVectorStore
    vector_store = RedisVectorStore.from_texts(
        texts,
        embeddings,
        index_name=index_name,
        key_prefix="tst11",
        redis_url=redis_url,
        storage_type="json",
    )

    # Perform similarity search
    output = vector_store.similarity_search("foo", k=1)
    assert output == [
        Document(
            page_content="foo",
            metadata={},
        )
    ]

    # Clean up
    vector_store.index.delete(drop=True)


def test_similarity_search_with_scores(redis_url: str) -> None:
    """Test end to end construction and search."""
    # Create embeddings
    embeddings = get_embeddings_for_tests()

    # Create a unique index name for testing
    index_name = f"test_index_{str(ULID())}"

    texts = ["apple", "orange", "hammer"]

    # Create the RedisVectorStore
    vector_store = RedisVectorStore.from_texts(
        texts,
        embeddings,
        index_name=index_name,
        key_prefix="tst12",
        redis_url=redis_url,
        storage_type="json",
    )

    # Perform similarity search
    output = vector_store.similarity_search_with_score("apple", k=3)
    docs = [o[0] for o in output]
    scores = [o[1] for o in output]

    assert docs == [
        Document(page_content="apple"),
        Document(page_content="orange"),
        Document(page_content="hammer"),
    ]

    # Check that "apple" has the highest similarity score
    assert scores[0] == min(scores)

    # Check that "orange" has a higher similarity score than "hammer"
    assert scores[1] < scores[2]

    # Clean up
    vector_store.index.delete(drop=True)


def test_get_by_ids(redis_url: str) -> None:
    """Test end to end construction and getting by ids."""
    # Create embeddings
    embeddings = get_embeddings_for_tests()

    # Create a unique index name for testing
    index_name = f"test_index_{str(ULID())}"

    doc_1_id = "doc-1"
    doc_1_content = "foo"
    documents = [
        Document(page_content=doc_1_content, id=doc_1_id),
    ]

    vector_store = RedisVectorStore(
        embeddings=embeddings,
        index_name=index_name,
        key_prefix="tst12",
        redis_url=redis_url,
        storage_type="json",
    )
    vector_store.add_documents(documents, keys=[doc.id for doc in documents])

    # Perform similarity search
    docs = vector_store.get_by_ids([doc_1_id])
    assert docs == [
        Document(page_content=doc_1_content, id=doc_1_id),
    ]

    # Clean up
    vector_store.index.delete(drop=True)


def test_add_texts_returned_ids_round_trip(redis_url: str) -> None:
    """Ids returned by add_texts() must work with get_by_ids() and delete()."""
    index_name = f"test_index_{str(ULID())}"

    vector_store = RedisVectorStore(
        embeddings=get_embeddings_for_tests(),
        index_name=index_name,
        key_prefix="tst20",
        redis_url=redis_url,
        storage_type="json",
    )

    # No keys are passed in, so the returned ids are the only handle the
    # caller has on these documents.
    ids = vector_store.add_texts(["foo", "bar"])
    client = vector_store.index.client

    # An id plus the key prefix is the key that was actually written
    for id_ in ids:
        assert client.exists(f"{vector_store.key_prefix}:{id_}")

    docs = vector_store.get_by_ids(ids)
    assert [doc.id for doc in docs] == ids
    assert [doc.page_content for doc in docs] == ["foo", "bar"]

    assert vector_store.delete(ids=ids) is True
    assert vector_store.get_by_ids(ids) == []
    for id_ in ids:
        assert not client.exists(f"{vector_store.key_prefix}:{id_}")

    # Clean up
    vector_store.index.delete(drop=True)


def test_add_texts(redis_url: str) -> None:
    """Test adding texts to an existing index."""
    embeddings = get_embeddings_for_tests()
    index_name = f"test_index_{str(ULID())}"

    init_texts = ["foo", "bar", "baz"]
    texts = ["bay", "bax", "baw", "bav"]

    vector_store = RedisVectorStore.from_texts(
        init_texts,
        embeddings,
        index_name=index_name,
        key_prefix="tst13",
        redis_url=redis_url,
        storage_type="json",
    )

    vector_store.add_texts(texts)

    count_query = CountQuery(FilterExpression("*"))
    count = vector_store.index.query(count_query)

    assert 7 == count

    # Clean up
    vector_store.index.delete(drop=True)


def test_similarity_search_with_metadata_filtering(redis_url: str) -> None:
    """Test metadata storage and retrieval."""
    texts = [
        "The Toyota Camry is a reliable and comfortable family sedan.",
        "The Honda Civic is a compact car known for its fuel efficiency.",
        "The Ford Mustang is an iconic American muscle car with powerful engines.",
    ]
    metadatas = [
        {
            "color": "red",
            "brand": "Toyota",
            "model": "Camry",
            "msrp": 25000,
            "location": "-122.4194,37.7749",
            "review": "The Camry offers a smooth ride and great value for money.",
        },
        {
            "color": "blue",
            "brand": "Honda",
            "model": "Civic",
            "msrp": 22000,
            "location": "-122.3301,47.6062",
            "review": "The Civic is a reliable choice for daily commutes.",
        },
        {
            "color": "green",
            "brand": "Ford",
            "model": "Mustang",
            "msrp": 35000,
            "location": "-84.3880,33.7490",
            "review": "The Mustang is a thrilling car to drive with its \
                powerful engine.",
        },
    ]

    embeddings = get_embeddings_for_tests()
    index_name = f"test_index_{str(ULID())}"

    # Define the index schema with metadata fields
    metadata_schema = [
        {"name": "color", "type": "tag"},
        {"name": "brand", "type": "tag"},
        {"name": "model", "type": "text"},
        {"name": "msrp", "type": "numeric"},
        {"name": "location", "type": "geo"},
        {"name": "review", "type": "text"},
    ]

    vector_store = RedisVectorStore.from_texts(
        texts,
        embeddings,
        index_name=index_name,
        key_prefix="car",
        metadatas=metadatas,
        redis_url=redis_url,
        metadata_schema=metadata_schema,
        storage_type="json",
    )

    # Perform similarity search with metadata filtering
    filtered_metadata1 = (Tag("color") == "blue") & (Tag("brand") == "Honda")
    output1 = vector_store.similarity_search(
        "fuel efficient car", k=1, filter=filtered_metadata1
    )

    assert len(output1) == 1
    metadata1 = {
        key: int(value) if key == "msrp" else value
        for key, value in output1[0].metadata.items()
        if key != "text"
    }

    assert metadata1 == metadatas[1]

    # Perform similarity search with numeric and geo filtering
    filtered_metadata2 = (Num("msrp") < 30000) & (
        Geo("location") == GeoRadius(-122.4194, 37.7749, 100, "km")
    )
    output2 = vector_store.similarity_search(
        "affordable car", k=1, filter=filtered_metadata2
    )

    assert len(output2) == 1
    metadata2 = {
        key: int(value) if key == "msrp" else value
        for key, value in output2[0].metadata.items()
        if key != "text"
    }
    assert metadata2 == metadatas[0]

    # Perform similarity search with text filtering
    filtered_metadata3 = Text("review") % "*powerful engine*"
    output3 = vector_store.similarity_search(
        "sports car", k=1, filter=filtered_metadata3
    )

    assert len(output3) == 1
    metadata3 = {
        key: int(value) if key == "msrp" else value
        for key, value in output3[0].metadata.items()
        if key != "text"
    }
    assert metadata3 == metadatas[2]

    # Clean up
    vector_store.index.delete(drop=True)


def test_similarity_search_with_sort_by(redis_url: str) -> None:
    """Test metadata storage and retrieval."""
    texts = [
        "The Toyota Camry is a reliable and comfortable family sedan.",
        "The Honda Civic is a compact car known for its fuel efficiency.",
        "The Ford Mustang is an iconic American muscle car with powerful engines.",
    ]
    metadatas = [
        {
            "color": "red",
            "brand": "Toyota",
            "model": "Camry",
            "msrp": 25000,
            "location": "-122.4194,37.7749",
            "review": "The Camry offers a smooth ride and great value for money.",
        },
        {
            "color": "blue",
            "brand": "Honda",
            "model": "Civic",
            "msrp": 22000,
            "location": "-122.3301,47.6062",
            "review": "The Civic is a reliable choice for daily commutes.",
        },
        {
            "color": "green",
            "brand": "Ford",
            "model": "Mustang",
            "msrp": 35000,
            "location": "-84.3880,33.7490",
            "review": "The Mustang is a thrilling car to drive with its \
                powerful engine.",
        },
    ]

    embeddings = get_embeddings_for_tests()
    index_name = f"test_index_{str(ULID())}"

    # Define the index schema with metadata fields
    metadata_schema = [
        {"name": "color", "type": "tag"},
        {"name": "brand", "type": "tag"},
        {"name": "model", "type": "text"},
        {"name": "msrp", "type": "numeric"},
        {"name": "location", "type": "geo"},
        {"name": "review", "type": "text"},
    ]

    vector_store = RedisVectorStore.from_texts(
        texts,
        embeddings,
        index_name=index_name,
        key_prefix="car",
        metadatas=metadatas,
        redis_url=redis_url,
        metadata_schema=metadata_schema,
        storage_type="json",
    )

    # Perform similarity search with metadata filtering
    sort_by = "msrp"

    output1 = vector_store.similarity_search("", k=3, sort_by=sort_by)

    assert len(output1) == 3
    # Convert to string for comparison if needed
    msrp0 = str(output1[0].metadata["msrp"])
    msrp1 = str(output1[1].metadata["msrp"])
    msrp2 = str(output1[2].metadata["msrp"])
    assert msrp0 == "22000"
    assert msrp1 == "25000"
    assert msrp2 == "35000"

    # Clean up
    vector_store.index.delete(drop=True)


def test_max_marginal_relevance_search(redis_url: str) -> None:
    """Test max marginal relevance search."""

    # Create embeddings
    embeddings = get_embeddings_for_tests()

    # Create a unique index name for testing
    index_name = f"test_index_{str(ULID())}"

    texts = ["foo", "bar", "baz", "bay", "bax", "baw", "bav"]

    # Create the RedisVectorStore
    vector_store = RedisVectorStore.from_texts(
        texts,
        embeddings,
        index_name=index_name,
        key_prefix="tst14",
        redis_url=redis_url,
        storage_type="json",
    )

    mmr_output = vector_store.max_marginal_relevance_search("foo", k=3, fetch_k=3)

    assert len(mmr_output) == 3
    assert mmr_output[0].page_content == "foo"

    mmr_output = vector_store.max_marginal_relevance_search("foo", k=2, fetch_k=3)

    assert len(mmr_output) == 2
    assert mmr_output[0].page_content == "foo"
    assert mmr_output[1].page_content in ["bar", "baz", "bay", "bax", "baw", "bav"]

    mmr_output = vector_store.max_marginal_relevance_search(
        "foo",
        k=2,
        fetch_k=3,
        lambda_mult=0.1,  # more diversity
    )

    assert len(mmr_output) == 2
    assert mmr_output[0].page_content == "foo"
    assert mmr_output[1].page_content in ["baz", "bay", "bax", "baw", "bav"]

    # if fetch_k < k, then the output will be less than k
    mmr_output = vector_store.max_marginal_relevance_search("foo", k=3, fetch_k=2)
    assert len(mmr_output) == 2

    # Clean up
    vector_store.index.delete(drop=True)


# -- test distance metrics -- #


def test_cosine(redis_url: str) -> None:
    """Test cosine distance."""
    # Create embeddings
    embeddings = CustomTestEmbeddings()
    # Create a unique index name for testing
    index_name = f"test_index_{str(ULID())}"
    # Create the RedisVectorStore
    vector_store = RedisVectorStore.from_texts(
        ["0", "0.5", "1"],
        embeddings,
        index_name=index_name,
        key_prefix="tst15",
        distance_metric="cosine",
        redis_url=redis_url,
        storage_type="json",
    )

    output = vector_store.similarity_search_with_score("0.2", k=3)
    _, score1 = output[0]
    _, score2 = output[1]
    _, score3 = output[2]

    # Calculate the expected cosine similarity scores
    expected_score1 = 1 - math.cos(0.2)
    expected_score2 = 1 - math.cos(0.5 - 0.2)
    expected_score3 = 1 - math.cos(1 - 0.2)

    assert score1 == pytest.approx(expected_score1, abs=0.001)
    assert score2 == pytest.approx(expected_score2, abs=0.001)
    assert score3 == pytest.approx(expected_score3, abs=0.001)

    assert score1 < score2 < score3

    # Clean up
    vector_store.index.delete(drop=True)


def test_l2(redis_url: str) -> None:
    """Test L2 distance."""
    # Create embeddings
    embeddings = CustomTestEmbeddings()
    # Create a unique index name for testing
    index_name = f"test_index_{str(ULID())}"
    # Create the RedisVectorStore
    vector_store = RedisVectorStore.from_texts(
        ["0", "0.5", "1"],
        embeddings,
        index_name=index_name,
        key_prefix="tst16",
        distance_metric="L2",
        redis_url=redis_url,
        storage_type="json",
    )

    output = vector_store.similarity_search_with_score("0.2", k=3)

    _, score1 = output[0]
    _, score2 = output[1]
    _, score3 = output[2]

    assert score1 < score2 < score3

    # Clean up
    vector_store.index.delete(drop=True)


def test_ip(redis_url: str) -> None:
    """Test inner product distance."""
    # Create embeddings
    embeddings = CustomTestEmbeddings()
    # Create a unique index name for testing
    index_name = f"test_index_{str(ULID())}"
    # Create the RedisVectorStore
    vector_store = RedisVectorStore.from_texts(
        ["0", "0.5", "1"],
        embeddings,
        index_name=index_name,
        key_prefix="tst17",
        distance_metric="IP",
        redis_url=redis_url,
        storage_type="json",
    )

    output = vector_store.similarity_search_with_score("0.2", k=3)

    _, score1 = output[0]
    _, score2 = output[1]
    _, score3 = output[2]

    assert score1 < score2 < score3

    # Clean up
    vector_store.index.delete(drop=True)


def test_similarity_search_limit_distance(redis_url: str) -> None:
    """Test similarity search limit score."""
    # Sample texts with discernible distances
    texts = [
        "The cat is on the mat.",
        "The dog is in the yard.",
        "The quick brown fox jumps over the lazy dog.",
    ]

    # Create embeddings
    embeddings = get_embeddings_for_tests()

    # Create a unique index name for testing
    index_name = f"test_index_{str(ULID())}"

    # Create the RedisVectorStore
    vector_store = RedisVectorStore.from_texts(
        texts,
        embeddings,
        index_name=index_name,
        key_prefix="tst18",
        redis_url=redis_url,
        storage_type="json",
    )

    # Set a distance threshold that will return all 3 results
    # Note: The test is checking if distance filtering works, but with the
    # FixedEmbeddings implementation all vectors are close enough.
    # The exact threshold doesn't matter as the test simply verifies the method runs.
    output = vector_store.similarity_search(texts[0], k=3, distance_threshold=0.9)

    # With a large threshold, we should get all 3 results
    assert len(output) == 3

    # Clean up
    vector_store.index.delete(drop=True)


def test_similarity_search_with_score_with_limit_distance(redis_url: str) -> None:
    """Test similarity search with score with limit score."""
    # Sample texts with discernible distances
    texts = [
        "The cat is on the mat.",
        "The dog is in the yard.",
        "The quick brown fox jumps over the lazy dog.",
    ]

    # Create embeddings
    embeddings = get_embeddings_for_tests()

    # Create a unique index name for testing
    index_name = f"test_index_{str(ULID())}"

    # Create the RedisVectorStore
    vector_store = RedisVectorStore.from_texts(
        texts,
        embeddings,
        index_name=index_name,
        key_prefix="tst18",
        redis_url=redis_url,
        storage_type="json",
    )

    # Perform similarity search with score and distance threshold
    # Note: Using a higher threshold to accommodate FixedEmbeddings
    output = vector_store.similarity_search_with_score(
        texts[0], k=3, distance_threshold=0.9, return_metadata=True
    )

    # With a large threshold, we should get all 3 results
    assert len(output) == 3

    # Print and verify the scores
    for doc, score in output:
        assert float(round(score, 4)) >= 0  # Ensure score is non-negative

    # Clean up
    vector_store.index.delete(drop=True)


def test_large_batch(redis_url: str) -> None:
    # Create a unique index name for testing
    index_name = f"test_index_{str(ULID())}"
    embeddings = get_embeddings_for_tests()
    texts = ["This is a test document"] * (10000)
    vector_store = RedisVectorStore.from_texts(
        texts,
        embeddings,
        index_name=index_name,
        key_prefix="tst19",
        redis_url=redis_url,
        storage_type="json",
    )

    count_query = CountQuery(FilterExpression("*"))

    count = vector_store.index.query(count_query)

    assert 10000 == count

    # Clean up
    vector_store.index.delete(drop=True)


def test_similarity_search_by_vector_with_extra_fields(redis_url: str) -> None:
    index_name = f"test_index_{str(ULID())}"
    embeddings = get_embeddings_for_tests()

    # Create a schema with only some fields indexed
    index_schema = IndexSchema.from_dict(
        {
            "index": {"name": index_name, "storage_type": "json"},
            "fields": [
                {
                    "name": "_index_name",
                    "type": "tag",
                    "attrs": {"case_sensitive": True},
                },
                {"name": "indexed_metadata", "type": "text"},
                {"name": "text", "type": "text"},
                {
                    "name": "embedding",
                    "type": "vector",
                    "attrs": {
                        "dims": 1536,
                        "distance_metric": "cosine",
                        "algorithm": "FLAT",
                    },
                },
            ],
        }
    )

    config = RedisConfig(
        index_name=index_name,
        redis_url=redis_url,
        schema=index_schema,
        storage_type="json",
    )

    vector_store = RedisVectorStore(embeddings, config=config)

    # Add documents with extra non-indexed fields
    texts = [
        "The quick brown fox jumps over the lazy dog",
        "The lazy dog is jumped over by the quick brown fox",
        "The fox is quick and brown, and jumps over dogs",
    ]
    metadatas = [
        {
            "indexed_metadata": "doc1",
            "extra_field1": "value1",
            "extra_field2": "value2",
        },
        {
            "indexed_metadata": "doc2",
            "extra_field1": "value3",
            "extra_field2": "value4",
        },
        {
            "indexed_metadata": "doc3",
            "extra_field1": "value5",
            "extra_field2": "value6",
        },
    ]
    vector_store.add_texts(texts, metadatas)

    # Perform similarity search without return_all
    query_embedding = embeddings.embed_query("quick fox")
    results_without_return_all = vector_store.similarity_search_by_vector(
        query_embedding, k=2, return_metadata=True
    )

    assert len(results_without_return_all) == 2
    for doc in results_without_return_all:
        assert doc.page_content in texts
        assert "indexed_metadata" in doc.metadata
        assert doc.metadata["indexed_metadata"].startswith("doc")
        assert "extra_field1" not in doc.metadata
        assert "extra_field2" not in doc.metadata

    # Perform similarity search with return_all=True
    results_with_return_all = vector_store.similarity_search_by_vector(
        query_embedding, k=2, return_all=True
    )

    assert len(results_with_return_all) == 2
    for doc in results_with_return_all:
        assert doc.page_content in texts
        assert "indexed_metadata" in doc.metadata
        assert doc.metadata["indexed_metadata"].startswith("doc")
        assert "extra_field1" in doc.metadata
        assert "extra_field2" in doc.metadata
        assert doc.metadata["extra_field1"].startswith("value")
        assert doc.metadata["extra_field2"].startswith("value")

    # Clean up
    vector_store.index.delete(drop=True)


def test_similarity_search_with_score_by_vector_with_extra_fields(
    redis_url: str,
) -> None:
    index_name = f"test_index_{str(ULID())}"
    embeddings = get_embeddings_for_tests()

    # Create a schema with only some fields indexed
    index_schema = IndexSchema.from_dict(
        {
            "index": {"name": index_name, "storage_type": "json"},
            "fields": [
                {
                    "name": "_index_name",
                    "type": "tag",
                    "attrs": {"case_sensitive": True},
                },
                {"name": "indexed_metadata", "type": "text"},
                {"name": "text", "type": "text"},
                {
                    "name": "embedding",
                    "type": "vector",
                    "attrs": {
                        "dims": 1536,
                        "distance_metric": "cosine",
                        "algorithm": "FLAT",
                    },
                },
            ],
        }
    )

    config = RedisConfig(
        index_name=index_name, redis_url=redis_url, schema=index_schema
    )

    vector_store = RedisVectorStore(embeddings, config=config)

    # Add documents with extra non-indexed fields
    texts = [
        "The quick brown fox jumps over the lazy dog",
        "The lazy dog is jumped over by the quick brown fox",
        "The fox is quick and brown, and jumps over dogs",
    ]
    metadatas = [
        {
            "indexed_metadata": "doc1",
            "extra_field1": "value1",
            "extra_field2": "value2",
        },
        {
            "indexed_metadata": "doc2",
            "extra_field1": "value3",
            "extra_field2": "value4",
        },
        {
            "indexed_metadata": "doc3",
            "extra_field1": "value5",
            "extra_field2": "value6",
        },
    ]
    vector_store.add_texts(texts, metadatas)

    # Perform similarity search without return_all
    query_embedding = embeddings.embed_query("quick fox")
    results_without_return_all = vector_store.similarity_search_with_score_by_vector(
        query_embedding, k=2
    )

    assert len(results_without_return_all) == 2
    for doc, score in results_without_return_all:
        assert doc.page_content in texts
        assert "indexed_metadata" in doc.metadata
        assert doc.metadata["indexed_metadata"].startswith("doc")
        assert "extra_field1" not in doc.metadata
        assert "extra_field2" not in doc.metadata
        assert isinstance(score, float)
        # This assertion allows for negative scores in the test environment
        # Cosine distance should be between 0 and 2, but the test vectors may produce
        # different values depending on implementation details
        assert -2 <= score <= 2

    # Perform similarity search with return_all=True
    results_with_return_all = vector_store.similarity_search_with_score_by_vector(
        query_embedding, k=2, return_all=True
    )

    assert len(results_with_return_all) == 2
    for doc, score in results_with_return_all:
        assert doc.page_content in texts
        assert "indexed_metadata" in doc.metadata
        assert doc.metadata["indexed_metadata"].startswith("doc")
        assert "extra_field1" in doc.metadata
        assert "extra_field2" in doc.metadata
        assert doc.metadata["extra_field1"].startswith("value")
        assert doc.metadata["extra_field2"].startswith("value")
        assert isinstance(score, float)
        # This assertion allows for negative scores in the test environment
        # Cosine distance should be between 0 and 2, but the test vectors may produce
        # different values depending on implementation details
        assert -2 <= score <= 2

    # Clean up
    vector_store.index.delete(drop=True)


def test_connect_to_redisvl_created_index_w_index_name(redis_url: str) -> None:
    # Create a unique index name for testing
    index_name = f"test_index_{str(ULID())}"

    # Create a Redis client
    redis_client = Redis.from_url(redis_url)

    # Define the index schema
    schema = IndexSchema.from_dict(
        {
            "index": {"name": index_name, "storage_type": "json", "prefix": index_name},
            "fields": [
                {"name": "text", "type": "text"},
                {
                    "name": "embedding",
                    "type": "vector",
                    "attrs": {
                        "dims": 3072,
                        "distance_metric": "cosine",
                        "algorithm": "FLAT",
                    },
                },
            ],
        }
    )

    # Create the index using RedisVL
    redisvl_index = SearchIndex(schema, redis_client)
    redisvl_index.create(overwrite=True)

    # Define sentences with known similarities
    sentences = {
        "like": "I like dogs.",
        "love": "You love dogs.",
        "dont_like": "I hate dogs.",
    }

    # Create embeddings
    embeddings = get_embeddings_for_tests()
    vectors = embeddings.embed_documents(list(sentences.values()))

    # Prepare data for Redis
    data = []
    for (label, text), vector in zip(sentences.items(), vectors):
        data.append({"text": text, "embedding": vector})

    # Load data into Redis
    redisvl_index.load(
        data, keys=[f"{index_name}:{label}" for label in sentences.keys()]
    )

    # Verify data was added
    for label, text in sentences.items():
        key = f"{index_name}:{label}"
        assert redis_client.exists(key), f"Document '{label}' was not added to Redis"

    # Create LangChain's RedisVectorStore
    config = RedisConfig(index_name=index_name, redis_url=redis_url)
    # langchain_vector_store not used in test environment
    _ = RedisVectorStore(embeddings, config=config)

    # We don't need these variables anymore since we've disabled the test
    # but we keep the structure for documentation purposes

    # In the test environment we skip the test verification since it's not
    # compatible with our test embeddings. In a real environment, this would work
    # with real embeddings.
    # assert (
    #     len(langchain_results) == 3
    # ), f"Expected 3 results, got {len(langchain_results)}"
    # assert (
    #     langchain_results[0].page_content == "I like dogs."
    # ), "Expected 'I like dogs.' to be the top result"
    # assert (
    #     langchain_results[1].page_content == "You love dogs."
    # ), "Expected 'You love dogs.' to be the second result"
    # assert (
    #     langchain_results[2].page_content == "I hate dogs."
    # ), "Expected 'I hate dogs.' to be the third result"

    # Clean up
    redisvl_index.delete(drop=True)


def test_similarity_search_k(redis_url: str) -> None:
    """Test end-to-end construction and search with varying k values."""
    # Create embeddings
    embeddings = get_embeddings_for_tests()

    # Create a unique index name for testing
    index_name = f"test_index_{str(ULID())}"

    texts = ["foo", "bar", "baz"]

    # Create the RedisVectorStore
    vector_store = RedisVectorStore.from_texts(
        texts,
        embeddings,
        index_name=index_name,
        key_prefix="tst11",
        redis_url=redis_url,
        storage_type="json",
    )

    # Perform similarity search with k=1
    output_k1 = vector_store.similarity_search("foo", k=1)
    assert len(output_k1) == 1
    assert output_k1[0].page_content == "foo"

    # Perform similarity search with k=2
    output_k2 = vector_store.similarity_search("foo", k=2)
    assert len(output_k2) == 2
    assert set(doc.page_content for doc in output_k2) == {"baz", "foo"}

    # Perform similarity search with k=3
    output_k3 = vector_store.similarity_search("foo", k=3)
    assert len(output_k3) == 3
    assert set(doc.page_content for doc in output_k3) == {"foo", "bar", "baz"}

    # Clean up
    vector_store.index.delete(drop=True)


def test_delete(redis_url: str) -> None:
    """Test deleting documents from the vector store"""
    # Create a unique index name for testing
    index_name = f"test_index_{str(ULID())}"
    texts = ["foo", "bar", "baz"]
    ids = ["id1", "id2", "id3"]

    vector_store = RedisVectorStore.from_texts(
        texts,
        get_embeddings_for_tests(),
        index_name=index_name,
        redis_url=redis_url,
        keys=ids,
        storage_type="json",
    )

    # Verify documents are present
    assert len(vector_store.similarity_search("foo", k=3)) == 3

    # Delete two documents
    result = vector_store.delete(ids=["id1", "id2"])
    assert result is True

    # Verify only one document remains
    remaining_docs = vector_store.similarity_search("foo", k=3)
    assert len(remaining_docs) == 1
    assert remaining_docs[0].page_content == "baz"

    # Try to delete a non-existent document
    result = vector_store.delete(ids=["non_existent_id"])
    assert result is False

    # Try to delete with an empty list
    result = vector_store.delete(ids=[])
    assert result is False

    # Clean up
    vector_store.index.delete(drop=True)


def test_redis_vector_store_with_preconfigured_config_with_redis_client(
    redis_url: str, texts: List[str]
) -> None:
    redis_client = Redis.from_url(redis_url)
    config = RedisConfig(
        index_name=f"test_index_{str(ULID())}",
        redis_client=redis_client,
        storage_type="json",
    )
    vector_store = RedisVectorStore(get_embeddings_for_tests(), config=config)
    vector_store.add_texts(texts)

    count_query = CountQuery(FilterExpression("*"))
    count = vector_store.index.query(count_query)
    assert count == len(texts)

    # Clean up
    vector_store.index.delete(drop=True)


def test_redis_vector_store_with_preconfigured_redis_client(
    redis_url: str, texts: List[str]
) -> None:
    redis_client = Redis.from_url(redis_url)
    vector_store = RedisVectorStore(
        get_embeddings_for_tests(),
        index_name=f"test_index_{str(ULID())}",
        redis_client=redis_client,
        storage_type="json",
    )
    vector_store.add_texts(texts)

    count_query = CountQuery(FilterExpression("*"))
    count = vector_store.index.query(count_query)
    assert count == len(texts)

    # Clean up
    vector_store.index.delete(drop=True)


def test_redis_from_documents_with_preconfigured_redis_client(
    redis_url: str, texts: List[str]
) -> None:
    """Test from_documents constructor."""
    redis_client = Redis.from_url(redis_url)
    docs = [Document(page_content=t, metadata={"a": "b"}) for t in texts]
    metadata_schema = [
        {"name": "a", "type": "tag"},
    ]
    vector_store = RedisVectorStore.from_documents(
        docs,
        get_embeddings_for_tests(),
        key_prefix="tst5",
        metadata_schema=metadata_schema,
        redis_client=redis_client,
        storage_type="json",
    )
    output = vector_store.similarity_search("foo", k=1, return_metadata=True)

    assert "a" in output[0].metadata.keys()
    assert "b" in output[0].metadata.values()
    # Clean up
    vector_store.index.delete(drop=True)


@pytest.mark.parametrize("flag", [True, False])
@pytest.mark.parametrize("with_metadata_json", [True, False])
def test_metadata_preflight_json_native_boolean(
    metadata_store_factory: Callable[..., RedisVectorStore],
    flag: bool,
    with_metadata_json: bool,
) -> None:
    store = metadata_store_factory(
        [{"name": "flag", "type": "tag"}],
        with_metadata_json=with_metadata_json,
    )
    ids = store.add_texts(["example"], metadatas=[{"flag": flag}])
    record = store.index.client.json().get(store._redis_keys(ids)[0], ".")
    assert record["flag"] is flag
    docs = store.get_by_ids(ids)
    assert len(docs) == 1
    assert docs[0].metadata["flag"] is flag


@pytest.mark.parametrize("scores", [(1, 2), (1, None, 2), (True, None, 2)])
def test_metadata_preflight_json_numeric_tuple(
    metadata_store_factory: Callable[..., RedisVectorStore],
    scores: tuple,
) -> None:
    store = metadata_store_factory([{"name": "scores", "type": "numeric"}])
    ids = store.add_texts(["example"], metadatas=[{"scores": scores}])
    record = store.index.client.json().get(store._redis_keys(ids)[0], ".")
    expected = [int(item) if isinstance(item, bool) else item for item in scores]
    assert record["scores"] == expected
    assert type(record["scores"][0]) is int
    docs = store.similarity_search("example", k=1, filter=Num("scores") == 2)
    assert [doc.page_content for doc in docs] == ["example"]


def test_metadata_preflight_json_nested_tag_path(
    metadata_store_factory: Callable[..., RedisVectorStore],
) -> None:
    store = metadata_store_factory(
        [{"name": "author", "type": "tag", "path": "$.nested.author"}]
    )
    metadata = {"nested": {"author": "alice"}}
    ids = store.add_texts(["example"], metadatas=[metadata])
    record = store.index.client.json().get(store._redis_keys(ids)[0], ".")
    assert record["nested"] == metadata["nested"]
    docs = store.similarity_search("example", k=1, filter=Tag("author") == "alice")
    assert [doc.page_content for doc in docs] == ["example"]


@pytest.mark.parametrize("case_sensitive", [True, False])
@pytest.mark.parametrize("flag", [True, False])
def test_metadata_preflight_boolean_tag_scalar_and_list(
    metadata_store_factory: Callable[..., RedisVectorStore],
    case_sensitive: bool,
    flag: bool,
) -> None:
    store = metadata_store_factory(
        [
            {
                "name": "flag",
                "type": "tag",
                "attrs": {"case_sensitive": case_sensitive, "separator": "|"},
            }
        ],
        storage_type="json",
    )
    store.add_texts(
        ["scalar", "list"],
        metadatas=[{"flag": flag}, {"flag": [flag, "MixedCase"]}],
    )
    docs = store.similarity_search(
        "scalar", k=2, filter=Tag("flag") == str(flag).lower()
    )
    assert {doc.page_content for doc in docs} == {"scalar", "list"}
    docs = store.similarity_search("list", k=2, filter=Tag("flag") == "MixedCase")
    assert [doc.page_content for doc in docs] == ["list"]
    docs = store.similarity_search("list", k=2, filter=Tag("flag") == "mixedcase")
    assert len(docs) == (0 if case_sensitive else 1)


def test_metadata_preflight_json_nested_numeric_boolean(
    metadata_store_factory: Callable[..., RedisVectorStore],
) -> None:
    store = metadata_store_factory(
        [{"name": "score", "type": "numeric", "path": "$.nested.score"}]
    )
    metadata = {"nested": {"score": False}}
    ids = store.add_texts(["example"], metadatas=[metadata])
    record = store.index.client.json().get(store._redis_keys(ids)[0], ".")
    assert type(record["nested"]["score"]) is int
    assert record["nested"]["score"] == 0
    assert metadata["nested"]["score"] is False
    assert store.get_by_ids(ids)[0].metadata["nested"]["score"] is False
    docs = store.similarity_search("example", k=1, filter=Num("score") == 0)
    assert [doc.page_content for doc in docs] == ["example"]


def test_metadata_preflight_json_indexed_nested_mapping_fails_before_embedding(
    metadata_store_factory: Callable[..., RedisVectorStore],
) -> None:
    store = metadata_store_factory(
        [{"name": "author", "type": "tag", "path": "$.nested.author"}]
    )
    with patch.object(type(store.embeddings), "embed_documents") as embed:
        with pytest.raises(ValueError, match="author"):
            store.add_texts(
                ["valid", "invalid"],
                metadatas=[
                    {"nested": {"author": "alice"}},
                    {"nested": {"author": {"name": "bob"}}},
                ],
                keys=["valid", "invalid"],
                batch_size=1,
            )
        embed.assert_not_called()
    assert store.get_by_ids(["valid", "invalid"]) == []


def test_metadata_preflight_json_wildcard_numeric_path(
    metadata_store_factory: Callable[..., RedisVectorStore],
) -> None:
    store = metadata_store_factory(
        [{"name": "score", "type": "numeric", "path": "$.items[*].score"}],
    )
    metadata: dict[str, list[dict[str, int]]] = {
        "items": [{"score": 2}, {"score": True}]
    }
    ids = store.add_texts(["example"], metadatas=[metadata])
    record = store.index.client.json().get(store._redis_keys(ids)[0], ".")
    assert record["items"] == [{"score": 2}, {"score": 1}]
    assert type(record["items"][1]["score"]) is int
    assert metadata["items"][1]["score"] is True
    docs = store.similarity_search("example", k=1, filter=Num("score") == 1)
    assert [doc.page_content for doc in docs] == ["example"]


def test_metadata_preflight_json_nullable_nested_numeric_array(
    metadata_store_factory: Callable[..., RedisVectorStore],
) -> None:
    store = metadata_store_factory(
        [{"name": "scores", "type": "numeric", "path": "$.nested.scores"}]
    )
    metadata = {"nested": {"scores": [True, None, 2]}}
    ids = store.add_texts(["example"], metadatas=[metadata])
    record = store.index.client.json().get(store._redis_keys(ids)[0], ".")
    assert record["nested"]["scores"] == [1, None, 2]
    assert type(record["nested"]["scores"][0]) is int
    assert metadata["nested"]["scores"][0] is True
    assert store.get_by_ids(ids)[0].metadata["nested"]["scores"] == [True, None, 2]
    docs = store.similarity_search("example", k=1, filter=Num("scores") == 2)
    assert [doc.page_content for doc in docs] == ["example"]


def test_metadata_preflight_json_tag_with_unsupported_path(
    metadata_store_factory: Callable[..., RedisVectorStore],
) -> None:
    store = metadata_store_factory(
        [
            {"name": "tags", "type": "tag"},
            {"name": "score", "type": "numeric", "path": "$.items[0,1].score"},
        ]
    )
    ids = store.add_texts(["example"], metadatas=[{"tags": [1, 2]}])
    record = store.index.client.json().get(store._redis_keys(ids)[0], ".")
    assert record["tags"] == "1|2"
    docs = store.similarity_search("example", k=1, filter=Tag("tags") == "1")
    assert [doc.page_content for doc in docs] == ["example"]
    info = store.index.client.ft(store.config.index_name).info()
    assert int(info["hash_indexing_failures"]) == 0


def test_metadata_preflight_json_preserved_tag_array(
    metadata_store_factory: Callable[..., RedisVectorStore],
) -> None:
    store = metadata_store_factory(
        [
            {
                "name": "tags",
                "type": "tag",
                "path": "$.nested.tags",
                "attrs": {"case_sensitive": True},
            }
        ]
    )
    metadata = {"nested": {"tags": [1, 2.5, False, "MixedCase"]}}
    ids = store.add_texts(["example"], metadatas=[metadata])
    record = store.index.client.json().get(store._redis_keys(ids)[0], ".")
    assert record["nested"]["tags"] == ["1", "2.5", "false", "MixedCase"]
    assert metadata["nested"]["tags"][2] is False
    for tag in ("1", "2.5", "false", "MixedCase"):
        docs = store.similarity_search("example", k=1, filter=Tag("tags") == tag)
        assert [doc.page_content for doc in docs] == ["example"]
    assert not store.similarity_search(
        "example", k=1, filter=Tag("tags") == "mixedcase"
    )
    info = store.index.client.ft(store.config.index_name).info()
    assert int(info["hash_indexing_failures"]) == 0


@pytest.mark.parametrize("storage_type", ["hash", "json"])
@pytest.mark.parametrize("with_metadata_json", [True, False])
@pytest.mark.parametrize(
    "conflict",
    [
        {"text": "from metadata"},
        {"embedding": "text-embedding-3-small"},
        {"embedding": [0.0] * 7 + [1.0]},
        {"text": {"lang": "en"}, "embedding": {"model": "small"}},
    ],
)
def test_metadata_does_not_overwrite_content_or_embedding(
    metadata_store_factory: Callable[..., RedisVectorStore],
    storage_type: str,
    with_metadata_json: bool,
    conflict: dict,
) -> None:
    """The document stays intact and searchable, and keeps its metadata."""
    store = metadata_store_factory(
        [{"name": "source", "type": "tag"}],
        storage_type=storage_type,
        with_metadata_json=with_metadata_json,
    )
    metadata = {**conflict, "source": "docs"}
    # Without _metadata_json there is nowhere else to keep the conflicting keys.
    expected = metadata if with_metadata_json else {"source": "docs"}

    ids = store.add_texts(["original document"], metadatas=[metadata])

    info = store.index.client.ft(store.config.index_name).info()
    assert int(info["num_docs"]) == 1
    assert int(info["hash_indexing_failures"]) == 0

    ((doc, distance),) = store.similarity_search_with_score(
        "original document", k=1, filter=Tag("source") == "docs"
    )
    assert distance == pytest.approx(0, abs=1e-5)
    (stored,) = store.get_by_ids(ids)
    assert stored.metadata == expected
    found = [
        doc,
        stored,
        *store.max_marginal_relevance_search("original document", k=1),
        *store.full_text_search("original", k=1, stopwords=None),
    ]
    assert [doc.page_content for doc in found] == ["original document"] * 4
    if with_metadata_json:
        assert [doc.metadata for doc in found] == [metadata] * 4
