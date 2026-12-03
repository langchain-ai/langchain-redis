"""Unit tests for taking index settings from a schema in RedisConfig and the store."""

from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, List
from unittest.mock import patch

import pytest
from langchain_core.embeddings import FakeEmbeddings
from redisvl.schema import IndexSchema  # type: ignore[import]

from langchain_redis import RedisConfig, RedisVectorStore

INDEX_NAME = "schema_options_unit"
KEY_PREFIX = "schema_options_prefix"
KEY_SEPARATOR = "-"
METADATA_SCHEMA: List[Dict[str, Any]] = [{"name": "color", "type": "tag"}]
SCHEMA_OPTIONS_ERROR = "Only one of 'index_schema', 'schema_path', or 'metadata_schema'"


def _schema() -> IndexSchema:
    return IndexSchema.from_dict(
        {
            "index": {
                "name": INDEX_NAME,
                "prefix": KEY_PREFIX,
                "key_separator": KEY_SEPARATOR,
                "storage_type": "json",
            },
            "fields": [{"name": "text", "type": "text"}],
        }
    )


def test_schema_alias_with_metadata_schema_raises() -> None:
    with pytest.raises(ValueError, match=SCHEMA_OPTIONS_ERROR):
        RedisConfig(schema=_schema(), metadata_schema=METADATA_SCHEMA)


def test_from_schema_with_metadata_schema_raises() -> None:
    with pytest.raises(ValueError, match=SCHEMA_OPTIONS_ERROR):
        RedisConfig.from_schema(_schema(), metadata_schema=METADATA_SCHEMA)


def test_from_schema_with_empty_metadata_schema_raises() -> None:
    with pytest.raises(ValueError, match=SCHEMA_OPTIONS_ERROR):
        RedisConfig.from_schema(_schema(), metadata_schema=[])


def test_schema_alias_with_schema_path_raises() -> None:
    with pytest.raises(ValueError, match=SCHEMA_OPTIONS_ERROR):
        RedisConfig(schema=_schema(), schema_path="schema.yaml")


@pytest.mark.parametrize("schema_arg", ["schema", "index_schema"])
def test_conflicting_input_raises_on_every_validation(schema_arg: str) -> None:
    values = {schema_arg: _schema(), "schema_path": "schema.yaml"}

    for _ in range(2):
        with pytest.raises(ValueError, match=SCHEMA_OPTIONS_ERROR):
            RedisConfig.model_validate(values)


def test_read_only_mapping_without_schema_is_accepted() -> None:
    config = RedisConfig.model_validate(MappingProxyType({"index_name": INDEX_NAME}))

    assert config.index_name == INDEX_NAME


@pytest.mark.parametrize(
    "build",
    [
        lambda schema: RedisConfig(schema=schema),
        # The field name is accepted at runtime but not by type checkers.
        lambda schema: RedisConfig(**{"index_schema": schema}),
        lambda schema: RedisConfig.from_schema(schema),
        lambda schema: RedisConfig.from_kwargs(schema=schema),
        lambda schema: RedisConfig.from_kwargs(index_schema=schema),
    ],
    ids=[
        "schema_alias",
        "index_schema",
        "from_schema",
        "from_kwargs_schema",
        "from_kwargs_index_schema",
    ],
)
def test_schema_alone_is_accepted(build: Any) -> None:
    schema = _schema()

    config = build(schema)

    assert config.index_schema is schema
    assert config.index_name == INDEX_NAME
    assert config.key_prefix == KEY_PREFIX
    assert config.key_separator == KEY_SEPARATOR
    assert config.storage_type == "json"
    assert config.to_index_schema() is schema


@pytest.mark.parametrize("schema_arg", ["schema", "index_schema"])
def test_schema_settings_replace_explicit_fields(schema_arg: str) -> None:
    schema = _schema()

    config = RedisConfig(
        **{schema_arg: schema},
        index_name="other_index",
        key_prefix="other_prefix",
        key_separator=":",
        storage_type="hash",
    )

    assert config.index_name == INDEX_NAME
    assert config.key_prefix == KEY_PREFIX
    assert config.key_separator == KEY_SEPARATOR
    assert config.storage_type == "json"


class FakeSearchIndex:
    """Keeps created indexes in memory instead of on a Redis server."""

    created: Dict[str, "FakeSearchIndex"] = {}

    def __init__(self, schema: IndexSchema, **kwargs: Any) -> None:
        self.schema = schema
        self.name = schema.index.name
        self.client = object()

    @classmethod
    def from_yaml(cls, schema_path: str, **kwargs: Any) -> "FakeSearchIndex":
        return cls(IndexSchema.from_yaml(schema_path))

    @classmethod
    def from_existing(cls, name: str, **kwargs: Any) -> "FakeSearchIndex":
        return cls.created[name]

    def create(self, overwrite: bool = False) -> None:
        self.created[self.name] = self


def test_store_from_yaml_reports_the_schema_index_name(tmp_path: Path) -> None:
    schema_path = tmp_path / "schema.yaml"
    _schema().to_yaml(str(schema_path))

    with patch("langchain_redis.vectorstores.SearchIndex", FakeSearchIndex):
        store = RedisVectorStore(
            FakeEmbeddings(size=2),
            schema_path=str(schema_path),
            index_name="other_index",
            redis_url="redis://localhost",
        )

    assert store.index.name == INDEX_NAME
    assert store.config.index_name == INDEX_NAME
    assert store.config.key_prefix == KEY_PREFIX
    assert store.config.storage_type == "json"
