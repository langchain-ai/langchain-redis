import os
from typing import Any, Callable, Generator

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from ulid import ULID

from langchain_redis import RedisConfig, RedisVectorStore

try:
    from testcontainers.core.container import DockerContainer  # type: ignore[import]
    from testcontainers.core.wait_strategies import (  # type: ignore[import]
        LogMessageWaitStrategy,
    )

    TESTCONTAINERS_AVAILABLE = True
except ImportError:
    TESTCONTAINERS_AVAILABLE = False

if TESTCONTAINERS_AVAILABLE:

    @pytest.fixture(scope="session", autouse=True)
    def redis_container() -> Generator[DockerContainer, None, None]:
        # Full image reference, overridable to test other server versions
        # (e.g. REDIS_IMAGE=redis:8.2).
        redis_image = os.environ.get("REDIS_IMAGE", "redis:8.4")

        # Use DockerContainer with explicit wait strategy instead of RedisContainer
        # to avoid deprecated @wait_container_is_ready decorator
        container = (
            DockerContainer(redis_image)
            .with_exposed_ports(6379)
            .with_env("REDIS_ARGS", "--save '' --appendonly no")
            .waiting_for(
                LogMessageWaitStrategy(
                    "Ready to accept connections"
                ).with_startup_timeout(30)
            )
        )
        container.start()

        redis_host = container.get_container_host_ip()
        redis_port = container.get_exposed_port(6379)
        redis_url = f"redis://{redis_host}:{redis_port}"
        os.environ["REDIS_URL"] = redis_url

        yield container

        container.stop()


@pytest.fixture(scope="session")
def redis_url() -> str:
    return os.getenv("REDIS_URL", "redis://localhost:6379")


@pytest.fixture(scope="session")
def redis_server_version(redis_url: str) -> tuple:
    """(major, minor) version of the Redis server under test."""
    import redis

    client = redis.Redis.from_url(redis_url)
    try:
        info: dict = client.info("server")  # type: ignore[assignment]
        version = str(info.get("redis_version", "0.0"))
    finally:
        client.close()
    parts = version.split(".")
    return (int(parts[0]), int(parts[1]))


@pytest.fixture(scope="session", autouse=True)
def setup_openai_api_key() -> None:
    """Set up the OpenAI API key for tests if not already set."""
    # If not already set, fall back to OPENAI_API_KEY_FOR_TESTS when available
    if "OPENAI_API_KEY" not in os.environ:
        # This would ideally come from a secrets store or CI/CD environment
        api_key = os.getenv("OPENAI_API_KEY_FOR_TESTS")

        # If we have a key in the alternate env var, use it
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key


@pytest.fixture
def metadata_store_factory(
    redis_url: str,
) -> Generator[Callable[..., RedisVectorStore], None, None]:
    """Create isolated vector stores for metadata integration tests."""
    stores: list[RedisVectorStore] = []

    def make_store(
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
        store = RedisVectorStore(DeterministicFakeEmbedding(size=8), config=config)
        stores.append(store)
        return store

    try:
        yield make_store
    finally:
        for store in reversed(stores):
            store.index.delete(drop=True)
