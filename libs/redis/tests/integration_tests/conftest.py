import pytest
from langchain_core.embeddings import Embeddings

from tests.integration_tests.embed_patch import ConstantEmbeddings


@pytest.fixture
def constant_embeddings() -> Embeddings:
    return ConstantEmbeddings()
