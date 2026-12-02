"""LangChain standard vector store tests for HASH and JSON storage."""

from typing import Generator
from uuid import uuid4

import pytest
from langchain_core.vectorstores import VectorStore
from langchain_tests.integration_tests.vectorstores import VectorStoreIntegrationTests

from langchain_redis import RedisVectorStore


class TestRedisVectorStoreStandard(VectorStoreIntegrationTests):
    @pytest.fixture(params=["hash", "json"])
    def vectorstore(  # type: ignore[override]
        self,
        request: pytest.FixtureRequest,
        redis_url: str,
    ) -> Generator[VectorStore, None, None]:
        """Provide an empty, isolated store for each inherited test."""
        store = RedisVectorStore(
            embeddings=self.get_embeddings(),
            redis_url=redis_url,
            index_name=f"standard_{uuid4().hex}",
            storage_type=request.param,
        )
        try:
            yield store
        finally:
            try:
                store.index.delete(drop=True)
            finally:
                store.index.client.close()
