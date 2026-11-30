from typing import Any
from unittest.mock import patch

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from redisvl.query.filter import Num, Tag  # type: ignore[import-untyped]
from ulid import ULID

from langchain_redis import RedisConfig, RedisVectorStore


def make_store(
    redis_url: str,
    metadata_schema: list[dict[str, Any]],
    storage_type: str = "json",
    with_metadata_json: bool = True,
) -> RedisVectorStore:
    index_name = f"metadata_preflight_{ULID()}"
    config = RedisConfig(
        index_name=index_name,
        redis_url=redis_url,
        storage_type=storage_type,
        embedding_dimensions=8,
        metadata_schema=metadata_schema,
    )
    if not with_metadata_json:
        schema = config.to_index_schema()
        del schema.fields["_metadata_json"]
        config = RedisConfig(
            index_name=index_name,
            redis_url=redis_url,
            storage_type=storage_type,
            schema=schema,
            embedding_dimensions=8,
        )
    return RedisVectorStore(DeterministicFakeEmbedding(size=8), config=config)


@pytest.mark.parametrize("flag", [True, False])
@pytest.mark.parametrize("with_metadata_json", [True, False])
def test_json_native_boolean(
    redis_url: str, flag: bool, with_metadata_json: bool
) -> None:
    store = make_store(
        redis_url,
        [{"name": "flag", "type": "tag"}],
        with_metadata_json=with_metadata_json,
    )
    try:
        ids = store.add_texts(["example"], metadatas=[{"flag": flag}])
        record = store.index.client.json().get(store._redis_keys(ids)[0], ".")
        assert record["flag"] is flag
        docs = store.get_by_ids(ids)
        assert len(docs) == 1
        assert docs[0].metadata["flag"] is flag
    finally:
        store.index.delete(drop=True)


def test_json_numeric_tuple(redis_url: str) -> None:
    store = make_store(redis_url, [{"name": "scores", "type": "numeric"}])
    try:
        ids = store.add_texts(["example"], metadatas=[{"scores": (1, 2)}])
        record = store.index.client.json().get(store._redis_keys(ids)[0], ".")
        assert record["scores"] == [1, 2]
        docs = store.similarity_search("example", k=1, filter=Num("scores") == 2)
        assert [doc.page_content for doc in docs] == ["example"]
    finally:
        store.index.delete(drop=True)


def test_json_nested_tag_path(redis_url: str) -> None:
    store = make_store(
        redis_url, [{"name": "author", "type": "tag", "path": "$.nested.author"}]
    )
    metadata = {"nested": {"author": "alice"}}
    try:
        ids = store.add_texts(["example"], metadatas=[metadata])
        record = store.index.client.json().get(store._redis_keys(ids)[0], ".")
        assert record["nested"] == metadata["nested"]
        docs = store.similarity_search("example", k=1, filter=Tag("author") == "alice")
        assert [doc.page_content for doc in docs] == ["example"]
    finally:
        store.index.delete(drop=True)


@pytest.mark.parametrize("storage_type", ["hash", "json"])
@pytest.mark.parametrize("case_sensitive", [True, False])
@pytest.mark.parametrize("flag", [True, False])
def test_boolean_tag_scalar_and_list(
    redis_url: str, storage_type: str, case_sensitive: bool, flag: bool
) -> None:
    store = make_store(
        redis_url,
        [
            {
                "name": "flag",
                "type": "tag",
                "attrs": {"case_sensitive": case_sensitive, "separator": "|"},
            }
        ],
        storage_type=storage_type,
    )
    try:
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
    finally:
        store.index.delete(drop=True)


def test_json_nested_numeric_boolean(redis_url: str) -> None:
    store = make_store(
        redis_url, [{"name": "score", "type": "numeric", "path": "$.nested.score"}]
    )
    metadata = {"nested": {"score": False}}
    try:
        ids = store.add_texts(["example"], metadatas=[metadata])
        record = store.index.client.json().get(store._redis_keys(ids)[0], ".")
        assert type(record["nested"]["score"]) is int
        assert record["nested"]["score"] == 0
        assert metadata["nested"]["score"] is False
        assert store.get_by_ids(ids)[0].metadata["nested"]["score"] is False
        docs = store.similarity_search("example", k=1, filter=Num("score") == 0)
        assert [doc.page_content for doc in docs] == ["example"]
    finally:
        store.index.delete(drop=True)


def test_json_indexed_nested_mapping_fails_before_embedding(redis_url: str) -> None:
    store = make_store(
        redis_url, [{"name": "author", "type": "tag", "path": "$.nested.author"}]
    )
    try:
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
    finally:
        store.index.delete(drop=True)


def test_json_wildcard_numeric_path(redis_url: str) -> None:
    store = make_store(
        redis_url,
        [{"name": "score", "type": "numeric", "path": "$.items[*].score"}],
    )
    metadata: dict[str, list[dict[str, int]]] = {
        "items": [{"score": 2}, {"score": True}]
    }
    try:
        ids = store.add_texts(["example"], metadatas=[metadata])
        record = store.index.client.json().get(store._redis_keys(ids)[0], ".")
        assert record["items"] == [{"score": 2}, {"score": 1}]
        assert type(record["items"][1]["score"]) is int
        assert metadata["items"][1]["score"] is True
        docs = store.similarity_search("example", k=1, filter=Num("score") == 1)
        assert [doc.page_content for doc in docs] == ["example"]
    finally:
        store.index.delete(drop=True)
