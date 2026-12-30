"""Redis vector store."""

from __future__ import annotations

import ast
import json
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
    cast,
)

import numpy as np
from jsonpath_ng import Fields  # type: ignore[import-untyped]
from jsonpath_ng.exceptions import (  # type: ignore[import-untyped]
    JsonPathLexerError,
    JsonPathParserError,
)
from jsonpath_ng.ext import parse as parse_json_path  # type: ignore[import-untyped]
from langchain_core._api import warn_deprecated
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore
from redis.client import NEVER_DECODE
from redis.connection import Encoder
from redisvl.index import SearchIndex  # type: ignore[import]
from redisvl.index.index import BulkResult  # type: ignore[import]
from redisvl.query import (  # type: ignore[import]
    AggregateHybridQuery,
    HybridQuery,
    RangeQuery,
    TextQuery,
    VectorQuery,
)
from redisvl.query.filter import FilterExpression, Tag  # type: ignore[import]
from redisvl.redis.connection import normalize_index_fields  # type: ignore[import]
from redisvl.redis.utils import (  # type: ignore[import]
    array_to_buffer,
    buffer_to_array,
    convert_bytes,
    hashify,
)
from redisvl.schema import FieldTypes, IndexSchema, StorageType  # type: ignore[import]
from redisvl.schema.fields import VECTOR_NORM_MAP  # type: ignore[import]
from redisvl.utils.utils import (  # type: ignore[import]
    create_ulid,
    validate_vector_dims,
)

from langchain_redis.config import RedisConfig
from langchain_redis.version import __lib_name__

Matrix = Union[List[List[float]], List[np.ndarray], np.ndarray]
_INDEX_NAME_FIELD = "_index_name"
# Hybrid search loads each document's Redis key under this name. A HASH field or an
# index attribute with the same name takes its place, so a result would get another id.
_REDIS_KEY_FIELD = "__key"


def _drop_with_vectors(kwargs: Dict[str, Any]) -> None:
    """Remove the deprecated `with_vectors` kwarg, warning if it was passed.

    Each public search method that accepted `with_vectors` calls this on its
    own `kwargs`. The first one called removes it, so a user gets one warning
    per call. The warning points at the caller of that method.
    """
    if "with_vectors" not in kwargs:
        return
    del kwargs["with_vectors"]
    warn_deprecated(
        since="0.3.1",
        removal="1.0.0",
        message=(
            "The `with_vectors` argument was deprecated in langchain-redis 0.3.1 "
            "and will be removed in 1.0.0. It has no effect: "
            "similarity_search_with_score() and "
            "similarity_search_with_score_by_vector() return (Document, score) "
            "pairs. To request a way to retrieve document vectors, open an "
            "issue at https://github.com/langchain-ai/langchain-redis/issues."
        ),
    )


def _find_unescaped(
    rendered: str,
    position: int,
    character: str,
    end: Optional[int] = None,
) -> Optional[int]:
    """Find the next unescaped character within an optional boundary."""
    limit = len(rendered) if end is None else min(end, len(rendered))
    while position < limit:
        if rendered[position] == "\\":
            position += 2
            continue
        if rendered[position] == character:
            return position
        position += 1
    return None


def _reject_escapable_filter(caller: FilterExpression) -> None:
    """Reject a filter whose rendering could escape a locked AND expression.

    This follows the locked-filter validation used internally by RedisVL's MCP
    implementation. Keep this compatibility implementation here until RedisVL
    exposes ``merge_locked_filter`` as a public query-layer utility, then replace
    it with the public RedisVL import.
    """
    rendered = str(caller)
    position = 0
    depth = 0
    unsafe = False

    while position < len(rendered):
        character = rendered[position]

        if character == "\\":
            position += 2
            continue

        if character == '"':
            end = rendered.find('"', position + 1)
            if end == -1:
                unsafe = True
                break
            position = end + 1
            continue

        if character == "[":
            # Parentheses inside numeric ranges can represent exclusive bounds,
            # not expression grouping.
            range_end = _find_unescaped(rendered, position + 1, "]")
            if range_end is None:
                unsafe = True
                break
            if _find_unescaped(rendered, position + 1, "|", range_end) is not None:
                unsafe = True
                break
            position = range_end + 1
            continue

        if character in "({":
            depth += 1
        elif character in ")}":
            depth -= 1
            if depth < 0:
                unsafe = True
                break
        elif character == "]":
            unsafe = True
            break
        elif character == "|" and depth == 0:
            unsafe = True
            break

        position += 1

    if unsafe or depth != 0:
        raise ValueError(
            "Filter could not be safely combined with the index ownership "
            "filter. Build filters with RedisVL filter builders such as Tag, "
            "Text, or Num."
        )


def _merge_locked_filter(
    locked: FilterExpression,
    caller: Optional[Union[str, FilterExpression]],
) -> FilterExpression:
    """Combine a trusted ownership filter with a caller-provided filter.

    This mirrors RedisVL's private MCP ``merge_locked_filter`` behavior. Raw
    strings cannot be safely composed with a library-owned constraint. When
    RedisVL publishes this helper, replace this compatibility function with an
    import from ``redisvl.query.filter``.
    """
    if caller is None:
        return locked

    if not isinstance(caller, FilterExpression):
        raise ValueError(
            "Raw string filters cannot be safely combined with the index "
            "ownership filter. Use a RedisVL FilterExpression."
        )

    _reject_escapable_filter(caller)
    return locked & caller


def _text_or_undecodable_bytes(encoder: Encoder, value: bytes) -> Union[str, bytes]:
    try:
        return encoder.decode(value, force=True)
    except UnicodeDecodeError:
        return value


def cosine_similarity(X: Matrix, Y: Matrix) -> np.ndarray:
    """Row-wise cosine similarity between two equal-width matrices."""
    if len(X) == 0 or len(Y) == 0:
        return np.array([])

    X = np.array(X)
    Y = np.array(Y)
    if X.shape[1] != Y.shape[1]:
        raise ValueError(
            f"Number of columns in X and Y must be the same. X has shape {X.shape} "
            f"and Y has shape {Y.shape}."
        )
    try:
        import simsimd as simd  # type: ignore

        X = np.array(X, dtype=np.float32)
        Y = np.array(Y, dtype=np.float32)
        Z = 1 - simd.cdist(X, Y, metric="cosine")
        if isinstance(Z, float):
            return np.array([Z])
        return np.array(Z)
    except ImportError:
        X_norm = np.linalg.norm(X, axis=1)
        Y_norm = np.linalg.norm(Y, axis=1)
        # Ignore divide by zero errors run time warnings as those are handled below.
        with np.errstate(divide="ignore", invalid="ignore"):
            similarity = np.dot(X, Y.T) / np.outer(X_norm, Y_norm)
        similarity[np.isnan(similarity) | np.isinf(similarity)] = 0.0
        return similarity


def maximal_marginal_relevance(
    query_embedding: np.ndarray,
    embedding_list: List[np.ndarray],
    lambda_mult: float = 0.5,
    k: int = 4,
) -> List[int]:
    """Calculate maximal marginal relevance.

    Maximal marginal relevance optimizes for similarity to the query AND diversity
    among selected documents.

    Args:
        query_embedding: Embedding of the query text.
        embedding_list: List of embeddings to select from.
        lambda_mult: Number between `0` and `1` that determines the degree
            of diversity among the results, where `0` corresponds to
            maximum diversity and `1` to minimum diversity.
        k: Number of results to return.

    Returns:
        List of indices of selected embeddings.

    Example:
        ```python
        from langchain_redis.vectorstores import maximal_marginal_relevance
        from langchain_openai import OpenAIEmbeddings
        import numpy as np

        embeddings = OpenAIEmbeddings()

        query = "What is the capital of France?"
        query_embedding = embeddings.embed_query(query)

        documents = [
            "Paris is the capital of France.",
            "France's capital city is Paris.",
            "Berlin is the capital of Germany.",
        ]
        doc_embeddings = embeddings.embed_documents(documents)

        selected_indices = maximal_marginal_relevance(
            query_embedding=np.array(query_embedding),
            embedding_list=[np.array(emb) for emb in doc_embeddings],
            lambda_mult=0.5,
            k=2
        )

        for idx in selected_indices:
            print(f"Selected document: {documents[idx]}")
        ```
    """
    if min(k, len(embedding_list)) <= 0:
        return []
    if query_embedding.ndim == 1:
        query_embedding = np.expand_dims(query_embedding, axis=0)
    similarity_to_query = cosine_similarity(query_embedding, embedding_list)[0]
    most_similar = int(np.argmax(similarity_to_query))
    idxs = [most_similar]
    selected = np.array([embedding_list[most_similar]])
    while len(idxs) < min(k, len(embedding_list)):
        best_score = -np.inf
        idx_to_add = -1
        similarity_to_selected = cosine_similarity(embedding_list, selected)
        for i, query_score in enumerate(similarity_to_query):
            if i in idxs:
                continue
            redundant_score = max(similarity_to_selected[i])
            equation_score = (
                lambda_mult * query_score - (1 - lambda_mult) * redundant_score
            )
            if equation_score > best_score:
                best_score = equation_score
                idx_to_add = i
        idxs.append(idx_to_add)
        selected = np.append(selected, [embedding_list[idx_to_add]], axis=0)
    return idxs


class RedisVectorStore(VectorStore):
    """Redis vector store integration.

    Setup:
        Install `langchain-redis` and run the Redis Docker container.

        ```bash
        pip install -qU langchain-redis
        docker run -d --name redis -p 6379:6379 redis
        ```

    Key init args — indexing params:
        index_name: str
            Name of the index to create.
        embeddings: Embeddings
            Embedding function to use.
        distance_metric: str
            Distance metric to use for similarity search. Default is `'COSINE'`.
        indexing_algorithm: str
            Indexing algorithm to use: `'FLAT'`, `'HNSW'` or `'SVS-VAMANA'`.
            Default is `'FLAT'`.
        vector_datatype: str
            Data type of the vector. Default is `'FLOAT32'`.
        vector_attrs: Optional[Dict[str, Any]]
            Algorithm-specific tuning attributes for the vector field, e.g.
            `{"ef_runtime": 20}` for HNSW or `{"compression": "LVQ8"}` for
            SVS-VAMANA. See `RedisConfig.vector_attrs`.

    Key init args — client params:
        redis_url: Optional[str]
            URL of the Redis instance to connect to.
        redis_client: Optional[Redis]
            Pre-existing Redis connection.
        ttl: Optional[int]
            Time-to-live for the Redis keys.

    Instantiate:
        ```python
        from langchain_redis import RedisVectorStore
        from langchain_openai import OpenAIEmbeddings

        vector_store = RedisVectorStore(
            embeddings=OpenAIEmbeddings(),
            index_name="langchain-demo",
            redis_url="redis://localhost:6379",
        )
        ```

    You can also connect to an existing Redis instance by passing in a
    pre-existing Redis connection via the `redis_client` argument.

    !!! example "Instantiate from existing connection"

        ```python
        from langchain_redis import RedisVectorStore
        from langchain_openai import OpenAIEmbeddings
        from redis import Redis

        redis_client = Redis.from_url("redis://localhost:6379")

        store = RedisVectorStore(
            embeddings=OpenAIEmbeddings(),
            index_name="langchain-demo",
            redis_client=redis_client
        )
        ```

    !!! example "Add Documents"

        ```python
        from langchain_core.documents import Document

        document_1 = Document(page_content="foo", metadata={"baz": "bar"})
        document_2 = Document(page_content="bar", metadata={"foo": "baz"})
        document_3 = Document(page_content="to be deleted")

        documents = [document_1, document_2, document_3]
        ids = ["1", "2", "3"]
        vector_store.add_documents(documents=documents, ids=ids)
        ```

    !!! example "Delete Documents"

        ```python
        vector_store.delete(ids=["3"])
        ```

    !!! example "Search"

        ```python
        results = vector_store.similarity_search(query="foo", k=1)
        for doc in results:
            print(f"* {doc.page_content} [{doc.metadata}]")
        ```

        ```python
        * foo [{'baz': 'bar'}]
        ```

    !!! example "Search with filter"

        ```python
        from redisvl.query.filter import Tag

        results = vector_store.similarity_search(
            query="foo",
            k=1,
            filter=Tag("baz") == "bar"
        )
        for doc in results:
            print(f"* {doc.page_content} [{doc.metadata}]")
        ```

        ```python
        * foo [{'baz': 'bar'}]
        ```

    !!! example "Search with score"

        ```python
        results = vector_store.similarity_search_with_score(query="foo", k=1)
        for doc, score in results:
            print(f"* [DIST={score:.3f}] {doc.page_content} [{doc.metadata}]")
        ```

        ```python
        * [DIST=0.000] foo [{'baz': 'bar'}]
        ```

    !!! example "Search with relevance score"

        Unlike the distance above, a relevance score is in `[0, 1]` and higher
        for closer matches. `score_threshold` drops everything below it.
        Not available for `IP` indexes.

        ```python
        results = vector_store.similarity_search_with_relevance_scores(
            query="foo", k=1, score_threshold=0.5
        )
        for doc, score in results:
            print(f"* [REL={score:.3f}] {doc.page_content} [{doc.metadata}]")
        ```

        ```python
        * [REL=0.916] foo [{'baz': 'bar'}]
        ```

    !!! example "Use as Retriever"

        ```python
        retriever = vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 1, "fetch_k": 2, "lambda_mult": 0.5},
        )
        retriever.invoke("foo")
        ```

        ```python
        [Document(page_content='foo', metadata={'baz': 'bar'})]
        ```

        ```python
        retriever = vector_store.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={"k": 4, "score_threshold": 0.5},
        )
        ```
    """

    def __init__(
        self,
        embeddings: Embeddings,
        config: Optional[RedisConfig] = None,
        ttl: Optional[int] = None,
        **kwargs: Any,
    ):
        """Initialize the `RedisVectorStore`.

        Args:
            embeddings: The `Embeddings` instance used for this store.
            config: Optional `RedisConfig` object.

                If not provided, a new one will be created from kwargs.
            ttl: Optional time-to-live for Redis keys.
            **kwargs: Additional keyword arguments for `RedisConfig` if
                config is not provided.
        """
        # 1. Load or create the Redis configuration
        self.config = config or RedisConfig(**kwargs)

        # 2. Store embeddings and TTL
        self._embeddings = embeddings
        self.ttl = ttl

        # Lazily-probed FT.HYBRID support (None until first hybrid search)
        self._ft_hybrid_support: Optional[bool] = None
        self._redis_key_attribute_checked = False

        # 3. Determine embedding dimensions if not explicitly set
        if self.config.embedding_dimensions is None:
            sample_text = "The quick brown fox jumps over the lazy dog"
            self.config.embedding_dimensions = len(
                self._embeddings.embed_query(sample_text)
            )

        # 4. Initialize the index based on config settings
        redis_client = self.config.redis()
        key_separator = self.config.key_separator
        if self.config.index_schema:
            # Create index from the provided schema
            self._index = SearchIndex(
                schema=self.config.index_schema,
                redis_client=redis_client,
                lib_name=__lib_name__,
            )
            self._index.create(overwrite=False)
        elif self.config.schema_path:
            # Create index from a YAML schema file
            self._index = SearchIndex.from_yaml(
                self.config.schema_path,
                redis_client=redis_client,
                lib_name=__lib_name__,
            )
            self._index.create(overwrite=False)
        elif self.config.from_existing and self.config.index_name:
            # Create index from an existing index configuration
            self._index = SearchIndex.from_existing(
                name=self.config.index_name,
                redis_client=redis_client,
                lib_name=__lib_name__,
            )
            self._index.create(overwrite=False)
        else:
            # RedisConfig is the source of truth for generated schemas, including
            # internal fields and the historical key-prefix format.
            self._index = SearchIndex(
                schema=self.config.to_index_schema(),
                redis_client=redis_client,
                lib_name=__lib_name__,
            )
            self._index.create(overwrite=False)

        # create(overwrite=False) leaves the configured schema unchanged when
        # the index already exists. Rehydrate it so reads and writes use the
        # schema that Redis actually retained.
        if not self.config.from_existing:
            declared_schema = getattr(self._index, "schema", None)
            if isinstance(declared_schema, IndexSchema):
                key_separator = declared_schema.index.key_separator
            self._index = SearchIndex.from_existing(
                name=self._index.name,
                redis_client=self._index.client,
                lib_name=__lib_name__,
            )
        # Redis does not persist RedisVL's client-side key separator, so
        # FT.INFO cannot reconstruct it when the index is reopened.
        live_schema = getattr(self._index, "schema", None)
        if isinstance(live_schema, IndexSchema):
            live_schema.index.key_separator = key_separator
        self.config.key_separator = key_separator
        self._sync_config_with_live_index()

    def _sync_config_with_live_index(self) -> None:
        """Synchronize schema-owned runtime settings with the live index."""
        schema = getattr(self._index, "schema", None)
        if not isinstance(schema, IndexSchema):
            # Some SearchIndex-compatible test doubles do not expose a complete
            # RedisVL schema. A real SearchIndex always does.
            return

        self.config.index_name = schema.index.name
        self.config.storage_type = schema.index.storage_type.value

        vector_field = schema.fields.get(self.config.embedding_field)
        if vector_field is not None and vector_field.type == FieldTypes.VECTOR:
            self.config.vector_datatype = vector_field.attrs.datatype.value

        def logical_prefix(prefix: str) -> str:
            # Generated legacy schemas include the key separator in the index
            # prefix. Keep RedisConfig's logical prefix separator-free so IDs
            # that already include the legacy leading colon still round-trip.
            legacy_suffix = self.config._legacy_prefix_suffix()
            if legacy_suffix and prefix.endswith(legacy_suffix):
                return prefix.removesuffix(legacy_suffix)
            return prefix

        live_prefix = schema.index.prefix
        if isinstance(live_prefix, list):
            self.config.key_prefix = [logical_prefix(prefix) for prefix in live_prefix]
        else:
            self.config.key_prefix = logical_prefix(live_prefix)

    @property
    def index(self) -> SearchIndex:
        return self._index

    @property
    def embeddings(self) -> Embeddings:
        return self._embeddings

    @property
    def key_prefix(self) -> Optional[Union[str, List[str]]]:
        return self.config.key_prefix

    def _check_embedding_dimensions(
        self, embeddings: Sequence[Sequence[float]]
    ) -> None:
        """Raise if an embedding doesn't have the vector size of the live index.

        Redis accepts a record whose vector has the wrong size but leaves it out
        of the index, and RedisVL doesn't validate on load by default, so such a
        write would otherwise look successful.
        """
        schema = getattr(self._index, "schema", None)
        if not isinstance(schema, IndexSchema):
            return
        vector_field = schema.fields.get(self.config.embedding_field)
        if vector_field is None or vector_field.type != FieldTypes.VECTOR:
            return

        dims = vector_field.attrs.dims
        for position, embedding in enumerate(embeddings):
            try:
                validate_vector_dims(len(embedding), dims)
            except ValueError as e:
                raise ValueError(
                    f"Embedding {position} has {len(embedding)} dimensions, but "
                    f"index '{self._index.name}' stores {dims}-dimensional vectors "
                    f"in '{self.config.embedding_field}'. Redis would keep the "
                    "document without indexing it. Use the embedding model the "
                    "index was created with, or a new index_name."
                ) from e

    @staticmethod
    def _encode_tag_item(value: Any) -> str:
        """Encode boolean TAG values consistently, without changing string case."""
        return str(value).lower() if isinstance(value, bool) else str(value)

    def _json_metadata_paths(self) -> List[tuple[str, Any, Any]]:
        """Resolve schema paths rather than assuming each alias is a JSON key."""
        paths = []
        for name, field in self._index.schema.fields.items():
            if name in (_INDEX_NAME_FIELD, "_metadata_json"):
                continue
            path = getattr(field, "path", None)
            try:
                expression = parse_json_path(path) if path else Fields(name)
            except (JsonPathLexerError, JsonPathParserError):
                # Redis supports JSONPath expressions beyond those understood by
                # jsonpath-ng. Keep native values for such schemas rather than
                # rejecting previously valid writes based on a different parser.
                expression = None
            paths.append((name, field, expression))
        return paths

    def _prepare_json_metadata(
        self,
        metadata: Dict[str, Any],
        serialized: str,
        paths: List[tuple[str, Any, Any]],
    ) -> Dict[str, Any]:
        """Preflight JSON values while preserving native types and index paths."""
        # A JSON round trip both copies nested data and restores the tuple-to-array
        # representation used by RedisJSON. Never mutate the caller's metadata.
        fields: Dict[str, Any] = json.loads(serialized)
        for name in (_INDEX_NAME_FIELD, "_metadata_json"):
            fields.pop(name, None)
        for name in list(fields):
            if fields[name] is None:
                del fields[name]

        matches = []
        nested_keys: Set[str] = set()
        direct_fields: Dict[str, Any] = {}
        # An unsupported path could index a descendant of an otherwise
        # unrecognised list. Preserve those arrays, but still normalise known
        # TAG fields independently.
        unknown_path = False
        for name, field, expression in paths:
            if expression is None:
                unknown_path = True
                continue
            for match in expression.find(fields):
                root = match
                while root.context is not None and root.context.context is not None:
                    root = root.context
                if isinstance(root.path, Fields):
                    if root is match:
                        for key in root.path.fields:
                            direct_fields[key] = field
                    else:
                        nested_keys.update(root.path.fields)
                matches.append((name, field, match))

        for name, field, match in matches:
            value = match.value
            if isinstance(value, dict):
                raise ValueError(
                    f"indexed metadata field {name!r} cannot contain a mapping"
                )
            if field.type == FieldTypes.NUMERIC:
                if isinstance(value, bool):
                    match.full_path.update(fields, int(value))
                elif isinstance(value, list):
                    if not all(
                        item is None or isinstance(item, (int, float)) for item in value
                    ):
                        raise ValueError(
                            f"numeric metadata field {name!r} must contain numbers"
                        )
                    match.full_path.update(
                        fields,
                        [
                            int(item) if isinstance(item, bool) else item
                            for item in value
                        ],
                    )
            elif field.type == FieldTypes.TAG and isinstance(value, list):
                match.full_path.update(
                    fields,
                    [
                        self._encode_tag_item(item)
                        if isinstance(item, (int, float))
                        else item
                        for item in value
                    ],
                )

        # Preserve the legacy joining of top-level Python lists, except where
        # JSON indexing requires the original array (including nested paths).
        # Tuples already represented JSON arrays before metadata preflight.
        for name, value in metadata.items():
            if name not in fields or not isinstance(value, list) or name in nested_keys:
                continue
            field = direct_fields.get(name)
            if unknown_path and (field is None or field.type != FieldTypes.TAG):
                continue
            if field is not None and field.type == FieldTypes.NUMERIC:
                continue
            if field is None and any(isinstance(item, (dict, list)) for item in value):
                continue
            separator = self._tag_separator(field.name if field is not None else name)
            fields[name] = separator.join(self._encode_tag_item(item) for item in value)
        return fields

    def add_texts(
        self,
        texts: Iterable[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        keys: Optional[List[str]] = None,
        batch_size: Optional[int] = None,
        **kwargs: Any,
    ) -> List[str]:
        """Add text documents to the vector store.

        Args:
            texts: Iterable of strings to add to the vector store.
            metadatas: Optional list of metadata dicts associated with the texts.
            keys: Optional list of keys to associate with the documents.
            batch_size: Optional number of records to write in each Redis
                pipeline execution. If omitted, RedisVL's default is used.
            **kwargs: Additional keyword arguments.

                Common kwargs include:

                - `ids`: Optional list of ids to associate with the documents.

        Returns:
            List of ids from adding the texts into the vector store.

        Raises:
            ValueError: If `batch_size` is less than 1.
            ValueError: If `metadatas` is provided and its length does not
                match the number of `texts`.
            ValueError: If `keys` is provided and its length does not
                match the number of `texts`.
            ValueError: If `ids` is provided (via `kwargs`) and its length
                does not match the number of `texts`.
            ValueError: If explicit document IDs target an existing record whose
                ownership does not match this index.
            ValueError: If an embedding doesn't have the number of dimensions
                of the index's vector field, which happens when the embedding
                model differs from the one the index was created with. Nothing
                is written in that case.

        Example:
            ```python
            from langchain_redis import RedisVectorStore
            from langchain_openai import OpenAIEmbeddings

            vector_store = RedisVectorStore(
                embeddings=OpenAIEmbeddings(),
                index_name="langchain-demo",
                redis_url="redis://localhost:6379",
            )

            texts = [
                "The quick brown fox jumps over the lazy dog",
                "Hello world",
                "Machine learning is fascinating"
            ]
            metadatas = [
                {"source": "book", "page": 1},
                {"source": "greeting", "language": "english"},
                {"source": "article", "topic": "AI"}
            ]

            ids = vector_store.add_texts(
                texts=texts,
                metadatas=metadatas,
                batch_size=2,
            )

            print(f"Added documents with ids: {ids}")
            ```

        Note:
            - If `metadatas` is provided, it must have the same length as `texts`.
            - If `keys` is provided, it must have the same length as `texts`.
            - `batch_size` controls Redis pipeline writes performed by RedisVL.
                Texts, embeddings, and records are still prepared in memory before
                the load operation.
        """

        if batch_size is not None and batch_size < 1:
            raise ValueError("'batch_size' must be a positive integer.")

        # Convert texts to a list if it's not already
        texts_list = list(texts)

        # Validate lengths of metadatas and keys if provided
        if metadatas and len(metadatas) != len(texts_list):
            raise ValueError(
                "The length of 'metadatas' must match the number of 'texts'."
            )
        if keys and len(keys) != len(texts_list):
            raise ValueError("The length of 'keys' must match the number of 'texts'.")

        # If keys is None but ids is provided in kwargs, use ids as keys
        if keys is None and kwargs.get("ids"):
            ids = kwargs["ids"]
            if len(ids) != len(texts_list):
                raise ValueError(
                    "The length of 'ids' must match the number of 'texts'."
                )
            keys = ids

        # A text without an id gets a generated one, as it would if no ids were
        # given. Otherwise every such text would be written to the same key.
        if keys:
            keys = [key if key is not None else create_ulid() for key in keys]

        redis_keys = self._redis_keys(keys) if keys else None
        if redis_keys:
            self._validate_write_ownership(redis_keys)

        # Preflight every metadata record before embedding any text or writing any
        # batch. Preserve original types in _metadata_json while preparing only
        # Redis-supported values for separately indexed fields.
        index_name_field = self._index.schema.fields.get(_INDEX_NAME_FIELD)
        has_metadata_json_field = "_metadata_json" in self._index.schema.fields
        prepared_metadata: List[tuple[Optional[str], Dict[str, Any]]] = []
        is_json = self.config.storage_type == StorageType.JSON.value
        json_paths = self._json_metadata_paths() if is_json else []
        for metadata in metadatas or [{}] * len(texts_list):
            try:
                serialized = (
                    json.dumps(metadata) if has_metadata_json_field or is_json else None
                )
            except (TypeError, ValueError) as exc:
                raise ValueError("metadata must be JSON serialisable") from exc
            metadata_json = serialized if has_metadata_json_field else None
            if is_json:
                assert serialized is not None
                fields = self._prepare_json_metadata(metadata, serialized, json_paths)
                prepared_metadata.append((metadata_json, fields))
                continue

            fields = {}
            for field_name, field_value in metadata.items():
                # A `__key` HASH field would replace the document's key in hybrid
                # search results; the value stays in _metadata_json.
                if (
                    field_name
                    in (_INDEX_NAME_FIELD, "_metadata_json", _REDIS_KEY_FIELD)
                    or field_value is None
                ):
                    continue
                field = self._index.schema.fields.get(field_name)
                if isinstance(field_value, bool):
                    fields[field_name] = (
                        int(field_value)
                        if field is not None and field.type == FieldTypes.NUMERIC
                        else str(field_value).lower()
                    )
                elif isinstance(field_value, list):
                    if field is not None and field.type == FieldTypes.NUMERIC:
                        raise ValueError(
                            f"numeric metadata field {field_name!r} "
                            "cannot contain a list"
                        )
                    fields[field_name] = self._tag_separator(field_name).join(
                        self._encode_tag_item(item) for item in field_value
                    )
                elif isinstance(field_value, dict):
                    if field is not None:
                        raise ValueError(
                            f"indexed metadata field {field_name!r} "
                            "cannot contain a mapping"
                        )
                    if has_metadata_json_field:
                        continue  # the original nested value remains in _metadata_json
                    raise ValueError(
                        f"metadata field {field_name!r} "
                        "cannot store a mapping in a Redis HASH"
                    )
                elif isinstance(field_value, (str, int, float)) or (
                    isinstance(field_value, bytes)
                ):
                    fields[field_name] = field_value
                else:
                    raise ValueError(
                        f"metadata field {field_name!r} has an unsupported value type"
                    )
            prepared_metadata.append((metadata_json, fields))

        document_embeddings = self._embeddings.embed_documents(texts_list)
        self._check_embedding_dimensions(document_embeddings)

        # Build records to load to SearchIndex
        records = []
        for text, embedding, (metadata_json, fields) in zip(
            texts_list,
            document_embeddings,
            prepared_metadata,
        ):
            record = {
                self.config.content_field: text,
                self.config.embedding_field: (
                    embedding
                    if self.config.storage_type == StorageType.JSON.value
                    else array_to_buffer(embedding, dtype=self.config.vector_datatype)
                ),
            }

            if metadata_json is not None:
                record["_metadata_json"] = metadata_json
            record.update(fields)

            # Assign the protected marker after user metadata so it cannot be
            # overridden by a conflicting metadata field.
            if index_name_field is not None:
                record[_INDEX_NAME_FIELD] = self._index_name_value(
                    index_name_field.type
                )
            records.append(record)

        # Load records into the index. RedisVL handles pipeline batching.
        if redis_keys:
            result = self._index.load(
                records,
                keys=redis_keys,
                ttl=self.ttl,
                batch_size=batch_size,
            )
        else:
            result = self._index.load(
                records,
                ttl=self.ttl,
                batch_size=batch_size,
            )

        return self._ids_from_redis_keys(result or [])

    @classmethod
    def from_texts(
        cls,
        texts: List[str],
        embedding: Embeddings,
        metadatas: Optional[List[Dict[str, Any]]] = None,
        config: Optional[RedisConfig] = None,
        keys: Optional[List[str]] = None,
        return_keys: bool = False,
        batch_size: Optional[int] = None,
        *,
        ids: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> RedisVectorStore:
        """Create a `RedisVectorStore` from a list of texts.

        Args:
            texts: List of texts to add to the vector store.
            embedding: Embedding function to use for encoding the texts.
            metadatas: Optional list of metadata dicts associated with the texts.
            config: Optional `RedisConfig` object. If not provided, one will be created
                from kwargs.
            keys: Optional list of keys to associate with the documents.
            return_keys: Whether to return the keys of the added documents.
            batch_size: Optional number of records to write in each Redis
                pipeline execution. If omitted, RedisVL's default is used.
            ids: Optional list of ids to associate with the documents.

                Ignored if `keys` is provided.
            **kwargs: Additional keyword arguments to pass to `RedisConfig` if config is
                not provided.

                Common kwargs include:

                - `index_name`: Name of the Redis index to create.
                - `redis_url`: URL of the Redis instance to connect to.
                - `distance_metric`: Distance metric to use for similarity search.
                    - Default is `'COSINE'`.
                - `indexing_algorithm`: Indexing algorithm to use.
                    - Default is `'FLAT'`.

        Returns:
            RedisVectorStore: A new `RedisVectorStore` instance with the texts added.

        Example:
            ```python
            from langchain_redis import RedisVectorStore
            from langchain_openai import OpenAIEmbeddings

            texts = [
                "The quick brown fox jumps over the lazy dog",
                "Hello world",
                "Machine learning is fascinating"
            ]
            metadatas = [
                {"source": "book", "page": 1},
                {"source": "greeting", "language": "english"},
                {"source": "article", "topic": "AI"}
            ]

            embeddings = OpenAIEmbeddings()

            vector_store = RedisVectorStore.from_texts(
                texts=texts,
                embedding=embeddings,
                metadatas=metadatas,
                index_name="langchain-demo",
                redis_url="redis://localhost:6379",
                distance_metric="COSINE"
            )

            # Now you can use the vector_store for similarity search
            results = vector_store.similarity_search("AI and machine learning", k=1)
            print(results[0].page_content)
            ```

        Note:
            - This method creates a new `RedisVectorStore` instance and adds the
                provided texts to it.
            - If `metadatas` is provided, it must have the same length as `texts`.
            - If `keys` is provided, it must have the same length as `texts`.
            - The `return_keys` parameter determines whether the method returns just the
                `RedisVectorStore` instance or a tuple of
                `(RedisVectorStore, List[str])` where the second element is the list of
                keys for the added documents.
        """
        config = config or RedisConfig.from_kwargs(**kwargs)

        if metadatas is None:
            metadatas = [{} for _ in range(len(texts))]

        vector_store = cls(embeddings=embedding, config=config, **kwargs)
        out_keys = vector_store.add_texts(
            texts, metadatas, keys, batch_size=batch_size, ids=ids
        )

        if return_keys:
            return cast(RedisVectorStore, (vector_store, out_keys))
        else:
            return vector_store

    @classmethod
    def from_documents(
        cls,
        documents: List[Document],
        embedding: Embeddings,
        config: Optional[RedisConfig] = None,
        return_keys: bool = False,
        batch_size: Optional[int] = None,
        **kwargs: Any,
    ) -> RedisVectorStore:
        """Create a `RedisVectorStore` from a list of `Document` objects.

        Args:
            documents: List of `Document` objects to add to the vector store.
            embedding: `Embeddings` object to use for encoding the documents.
            config: Optional `RedisConfig` object.

                If not provided, one will be created from kwargs.
            return_keys: Whether to return the keys of the added documents.
            batch_size: Optional number of records to write in each Redis
                pipeline execution. If omitted, RedisVL's default is used.
            **kwargs: Additional keyword arguments to pass to `RedisConfig` if config
                is not provided.

                Common kwargs include:

                - `index_name`: Name of the Redis index to create.
                - `redis_url`: URL of the Redis instance to connect to.
                - `distance_metric`: Distance metric to use for similarity search.
                    - Default is `'COSINE'`.
                - `indexing_algorithm`: Indexing algorithm to use.
                    - Default is `'FLAT'`.

        Returns:
            RedisVectorStore: A new `RedisVectorStore` instance with the documents
                added.

        Example:
            ```python
            from langchain_redis import RedisVectorStore
            from langchain_openai import OpenAIEmbeddings
            from langchain_core.documents import Document

            documents = [
                Document(
                    page_content="The quick brown fox",
                    metadata={"animal": "fox"}
                ),
                Document(
                    page_content="jumps over the lazy dog",
                    metadata={"animal": "dog"}
                )
            ]

            embeddings = OpenAIEmbeddings()

            vector_store = RedisVectorStore.from_documents(
                documents=documents,
                embedding=embeddings,
                index_name="animal-docs",
                redis_url="redis://localhost:6379"
            )

            # Now you can use the vector_store for similarity search
            results = vector_store.similarity_search("quick animal", k=1)
            print(results[0].page_content)
            ```

        Note:
            - This method creates a new `RedisVectorStore` instance and adds the
                provided documents to it.
            - The method extracts the text content, metadata and id from
                each `Document` object. `Document.id` is not used if `ids` or `keys`
                is passed.
            - If a `RedisConfig` object is not provided, one will be created using
                the additional kwargs passed to this method.
            - The embedding function is used to convert the document text into vector
                representations for efficient similarity search.
        """
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]

        if "ids" not in kwargs:
            ids = [doc.id for doc in documents]
            if any(ids):
                kwargs["ids"] = ids

        config = config or RedisConfig.from_kwargs(**kwargs)

        return cls.from_texts(
            texts=texts,
            embedding=embedding,
            metadatas=metadatas,
            config=config,
            return_keys=return_keys,
            batch_size=batch_size,
            **kwargs,
        )

    @classmethod
    def from_existing_index(
        cls,
        index_name: str,
        embedding: Embeddings,
        **kwargs: Any,
    ) -> RedisVectorStore:
        """Create a `RedisVectorStore` from an existing Redis Search Index.

        This method allows you to connect to an already existing index in Redis,
        which can be useful for continuing work with previously created indexes
        or for connecting to indexes created outside of this client.

        Args:
            index_name: Name of the existing index to use.
            embedding: Embedding function to use for encoding queries.
            **kwargs: Additional keyword arguments to pass to `RedisConfig`.

                Common kwargs include:

                - `redis_url`: URL of the Redis instance to connect to.
                - `redis_client`: Pre-existing Redis client to use.
                - `key_separator`: Separator used between the index prefix and
                    document IDs. Required when reopening an index created with
                    a non-default separator.
                - `embedding_field`: Name of the field containing the vector
                    representations.
                - `content_field`: Name of the field containing the document content.

        Returns:
            RedisVectorStore: A new `RedisVectorStore` instance connected to the
                existing index.

        Example:
            ```python
            from langchain_redis import RedisVectorStore
            from langchain_openai import OpenAIEmbeddings
            from redis import Redis

            embeddings = OpenAIEmbeddings()

            # Connect to an existing index
            vector_store = RedisVectorStore.from_existing_index(
                index_name="my-existing-index",
                embedding=embeddings,
                redis_url="redis://localhost:6379",
                embedding_field="embedding",
                content_field="text"
            )

            # Now you can use the vector_store for similarity search
            results = vector_store.similarity_search("AI and machine learning", k=1)
            print(results[0].page_content)
            ```

        Note:
            - This method assumes that the index already exists in Redis.
            - The embedding function provided should be compatible with the embeddings
                stored in the existing index.
            - If you're using custom field names for vectors or content in your
                existing index, make sure to specify them using `embedding_field` and
                `content_field` respectively.
            - This method is useful for scenarios where you want to reuse an
                existing index, such as when the index was created by another process
                or when you want to use the same index across different sessions
                or applications.
        """
        config = RedisConfig.from_kwargs(**kwargs)
        config.index_name = index_name
        config.from_existing = True

        return RedisVectorStore(embedding, config=config, **kwargs)

    def delete(self, ids: Optional[List[str]] = None, **kwargs: Any) -> Optional[bool]:
        """Delete documents by id.

        Args:
            ids: Optional list of ids of the documents to delete.
            **kwargs: Additional keyword arguments. A non-`None` `filter` is
                rejected; use `delete_by_filter()` for filter-based deletion.

        Returns:
            Optional[bool]: `True` if one or more documents were deleted,
                `False` otherwise.

        Raises:
            ValueError: If a non-`None` `filter` argument is provided, or the
                index schema has no recognized ownership marker.

        Example:
            ```python
            vector_store.delete(ids=["doc1", "doc2", "doc3"])
            ```

        Note:
            - If `ids` is omitted or empty, the method returns `False`.
            - The index must define a TAG or legacy TEXT `_index_name` marker.
                Only records whose stored marker matches this index are deleted.
                The ownership check and deletion are currently separate operations.
            - The ids path uses RedisVL's `drop_keys`; keys are constructed by
                prefixing each id with the configured primary key prefix.
            - Use `delete_by_filter()` for explicit filter deletion, exact
                counts, and dry-run support.
        """
        filter = kwargs.get("filter")
        if filter is not None:
            raise ValueError(
                "delete(filter=...) is not supported. Use delete_by_filter() "
                "for filter-based deletion."
            )
        if ids and len(ids) > 0:
            keys = self._redis_keys(ids)
            expected_marker = self._require_index_name_marker("delete()")
            records = self._fetch_records_by_keys(keys)
            keys = [
                key
                for key, record in zip(keys, records)
                if record and self._record_belongs_to_index(record, expected_marker)
            ]
            if not keys:
                return False
            # Always return True if we delete at least one key
            # This matches the behavior expected by the tests
            return self._index.drop_keys(keys) > 0
        else:
            return False

    def delete_by_filter(
        self,
        filter: FilterExpression,
        *,
        dry_run: bool = False,
        batch_size: Optional[int] = None,
    ) -> BulkResult:
        """Delete every document in this index matching a filter expression.

        Args:
            filter: RedisVL `FilterExpression` selecting the documents to
                delete — the same filter builder style accepted by
                `similarity_search`, including wildcard tag patterns like
                `Tag("source") % "docs-v1*"`. Raw filter strings are not
                accepted for mutating operations because they cannot be
                safely combined with the internal index-scoping filter.
            dry_run: If `True`, nothing is deleted and the returned result
                reports how many documents would be processed.
            batch_size: Optional number of documents to resolve and delete
                per round-trip.

        Returns:
            RedisVL's `BulkResult`, including the number of matching and
            processed documents, whether the operation completed, and whether
            it was a dry run.

        Example:
            ```python
            from redisvl.query.filter import Tag

            # Preview a purge, then run it
            preview = vector_store.delete_by_filter(
                Tag("tenant_id") == "acme", dry_run=True
            )
            print(preview.matched)

            result = vector_store.delete_by_filter(Tag("tenant_id") == "acme")
            print(result.processed, result.completed)
            ```

        Note:
            - Generated schemas use an exact `_index_name` TAG marker to keep
                indexes sharing a `key_prefix` from deleting each other's data.
                Existing or custom schemas without that TAG marker are refused;
                recreate the index or run `migrate_index_ownership()` before
                using filter deletion.
                Custom TAG markers containing raw index names must also be
                reindexed with the current hashed marker values; changing only
                the field type is not sufficient. Legacy TEXT markers remain
                readable, but cannot be used for filter deletion.
            - Use RedisVL filter builders such as `Tag`, `Num`, or `Text`
                instead of raw Redis Query Engine filter strings.
            - Filters that render to Redis's global match-all expression are
                refused; use `index.clear()` for an intentional full-index
                operation.
        """
        scoped_filter = self._prepare_bulk_filter(filter, "delete_by_filter")
        bulk_kwargs: Dict[str, Any] = {"dry_run": dry_run}
        if batch_size is not None:
            bulk_kwargs["batch_size"] = batch_size
        return self._index.drop_by_filter(scoped_filter, **bulk_kwargs)

    def _prepare_bulk_filter(
        self,
        filter: Optional[FilterExpression],
        operation: str,
    ) -> FilterExpression:
        """Validate and scope a destructive bulk-operation filter.

        Filter deletion requires a RedisVL `FilterExpression` so the user's
        filter can be combined with the internal `_index_name` guard before
        any mutation is sent to Redis. Filters that render to Redis's global
        match-all expression (`*`) are intentionally rejected as a safety
        guardrail; use `index.clear()` for an intentional full-index operation.
        """
        if filter is None:
            raise ValueError(
                f"{operation} requires a RedisVL FilterExpression. To delete "
                "specific documents use delete(ids=...)."
            )
        if not isinstance(filter, FilterExpression):
            raise ValueError(
                f"{operation} strictly requires a RedisVL FilterExpression. "
                "Use filter builders like Tag, Num, or Text instead of raw strings."
            )

        # Validate before adding the index guard; otherwise `*` becomes a scoped
        # expression and bypasses RedisVL's match-all protection.
        try:
            rendered_filter = str(filter).strip()
        except ValueError as exc:
            raise ValueError(
                f"{operation} requires a specific, initialized filter expression."
            ) from exc

        match_all_candidate = rendered_filter
        while match_all_candidate.startswith("(") and match_all_candidate.endswith(")"):
            match_all_candidate = match_all_candidate[1:-1].strip()
        if match_all_candidate in ("", "*"):
            raise ValueError(
                f"{operation} refuses filters that match all documents. "
                "Use index.clear() for an intentional full-index operation."
            )

        return _merge_locked_filter(self._require_exact_index_name_filter(), filter)

    def _index_name_value(self, field_type: FieldTypes) -> str:
        """Return the stored and queried value for the index marker."""
        if field_type == FieldTypes.TAG:
            return hashify(self._index.name)
        return self._index.name

    def _index_name_marker_from_schema(
        self, schema: Optional[IndexSchema] = None
    ) -> Optional[str]:
        """Derive the ownership marker from an index schema."""
        source_schema = schema if schema is not None else self._index.schema
        field = source_schema.fields.get(_INDEX_NAME_FIELD)
        if field is None or field.type not in (FieldTypes.TAG, FieldTypes.TEXT):
            return None
        return self._index_name_value(field.type)

    def _require_index_name_marker(self, operation: str) -> str:
        """Return the ownership marker or refuse an unverifiable ID operation."""
        try:
            marker = self._index_name_marker_from_schema()
        except Exception as exc:
            raise ValueError(
                f"{operation} could not inspect the index schema; the operation "
                "was refused."
            ) from exc

        if marker is None:
            raise ValueError(
                f"{operation} requires an '_index_name' TAG or legacy TEXT "
                "ownership marker. Recreate this index or run "
                "migrate_index_ownership() before using direct-ID operations."
            )
        return marker

    @staticmethod
    def _record_belongs_to_index(record: Dict[str, Any], expected_marker: str) -> bool:
        """Return whether a fetched record belongs to the current index."""
        return record.get(_INDEX_NAME_FIELD) == expected_marker

    def _redis_keys(self, ids: Sequence[str]) -> List[str]:
        """Construct Redis keys using the live RedisVL index schema."""
        return [self._index.key(document_id) for document_id in ids]

    def _validate_write_ownership(self, redis_keys: Sequence[str]) -> None:
        """Refuse explicit-key writes to records owned by another index.

        Markerless schemas retain their existing write behavior. The ownership
        read and RedisVL write are separate operations; atomic enforcement is
        deferred to a dedicated follow-up.
        """
        try:
            expected_marker = self._index_name_marker_from_schema(
                self._live_index_schema()
            )
        except Exception as exc:
            raise ValueError(
                "add_texts() could not inspect the live index schema; the write "
                "was refused."
            ) from exc
        if expected_marker is None:
            return

        records = self._fetch_records_by_keys(redis_keys)
        if len(records) != len(redis_keys):
            raise ValueError(
                "add_texts() could not verify ownership for every document ID."
            )

        if any(
            record is not None
            and not self._record_belongs_to_index(record, expected_marker)
            for record in records
        ):
            raise ValueError(
                "add_texts() cannot overwrite one or more existing documents "
                "because their index ownership could not be verified."
            )

    def _ids_from_redis_keys(self, redis_keys: Sequence[str]) -> List[str]:
        """Convert RedisVL Redis keys back into vector-store document IDs."""
        key_prefix = self._index.key("")
        return [key.removeprefix(key_prefix) for key in redis_keys]

    def _check_no_redis_key_attribute(self) -> None:
        """Refuse hybrid search on an index with an attribute named `__key`.

        The attribute would be loaded in place of each document's Redis key. An alias
        such as `stored_key AS __key` only shows in the live index, so it is read from
        FT.INFO, once per store.
        """
        if self._redis_key_attribute_checked:
            return
        try:
            # Lists of name/value pairs on RESP2, mappings on RESP3
            attributes = normalize_index_fields(self._index.info())
        except Exception:
            return  # e.g. FT.INFO not allowed for this user: search as before
        for attribute in attributes:
            names = (attribute.get("identifier"), attribute.get("attribute"))
            if _REDIS_KEY_FIELD in names:
                raise ValueError(
                    f"'{_REDIS_KEY_FIELD}' is reserved for search result keys, but the "
                    f"index has an attribute named or aliased '{_REDIS_KEY_FIELD}'; "
                    "rename it."
                )
        self._redis_key_attribute_checked = True

    def _check_redis_key_not_shadowed(self, res: Dict[str, Any]) -> None:
        """Refuse a hybrid result whose HASH record has a `__key` field.

        Earlier versions stored `__key` metadata as a HASH field, which replaces the
        document's Redis key in hybrid search results: the loaded key is then the
        metadata value, encoded as the HASH writer encodes it.
        """
        try:
            metadata = json.loads(res.get("_metadata_json") or "{}")
        except (json.JSONDecodeError, TypeError):
            return
        if not isinstance(metadata, dict):
            return
        value = metadata.get(_REDIS_KEY_FIELD)
        if value is None or isinstance(value, dict):
            return  # not written to the HASH
        if isinstance(value, list):
            stored = self._tag_separator(_REDIS_KEY_FIELD).join(
                self._encode_tag_item(item) for item in value
            )
        else:
            stored = self._encode_tag_item(value)
        if stored == res.get(_REDIS_KEY_FIELD):
            raise ValueError(
                f"A document stored with '{_REDIS_KEY_FIELD}' metadata by an earlier "
                f"version has a '{_REDIS_KEY_FIELD}' HASH field, which replaces its "
                "key in hybrid search results. Delete the document and add it again."
            )

    def _document_id_from_result(self, res: Dict[str, Any]) -> Optional[str]:
        """Return the document ID of a search result, which holds the Redis key."""
        # RedisVL returns the key under `id`, whatever `id_field` is set to;
        # hybrid results have it under `__key`
        if "__key" in self._index.schema.fields:
            raise ValueError(
                "'__key' is reserved for search result keys; rename this schema field."
            )
        redis_key = res.get("__key", res.get("id"))
        if not isinstance(redis_key, str):
            return None
        return self._ids_from_redis_keys([redis_key])[0]

    def _tag_separator(self, field_name: str) -> str:
        """Return a TAG field's live schema separator, or the configured default."""
        field = self._index.schema.fields.get(field_name)
        if field is not None and field.type == FieldTypes.TAG:
            return field.attrs.separator
        return self.config.default_tag_separator

    def _fetch_records_by_keys(
        self, keys: Sequence[str]
    ) -> List[Optional[Dict[str, Any]]]:
        """Fetch raw HASH or JSON records by Redis key, `None` for a missing one.

        Each key is read with a single-key command in a non-transactional
        pipeline, so the reads stay valid across Redis Cluster hash slots.
        """
        if not keys:
            return []

        redis = self._index.client
        # NEVER_DECODE is ignored inside MULTI/EXEC, so this pipeline must stay
        # non-transactional for the HASH read below to return bytes.
        with redis.pipeline(transaction=False) as pipe:
            if self.config.storage_type == StorageType.JSON.value:
                json_pipe = pipe.json()
                for key in keys:
                    json_pipe.get(key, ".")
            else:
                for key in keys:
                    pipe.execute_command("HGETALL", key, **{NEVER_DECODE: True})
            records = pipe.execute()

        if self.config.storage_type == StorageType.JSON.value:
            return cast(List[Optional[Dict[str, Any]]], convert_bytes(records))
        encoder = redis.get_encoder()
        if not encoder.decode_responses:
            return [convert_bytes(record) if record else None for record in records]
        return [
            self._decode_hash_record(record, encoder) if record else None
            for record in records
        ]

    def _decode_hash_record(
        self, record: Dict[bytes, bytes], encoder: Encoder
    ) -> Dict[str, Any]:
        vector_fields = {
            name
            for name, field in self._index.schema.fields.items()
            if field.type == FieldTypes.VECTOR
        }
        decoded: Dict[Any, Any] = {}
        for raw_name, raw_value in record.items():
            name = _text_or_undecodable_bytes(encoder, raw_name)
            decoded[name] = (
                raw_value
                if name in vector_fields
                else _text_or_undecodable_bytes(encoder, raw_value)
            )
        return decoded

    def _build_index_name_filter(
        self,
        schema: IndexSchema,
    ) -> Optional[FilterExpression]:
        """Build an exact index namespace filter from the provided schema."""
        field = schema.fields.get(_INDEX_NAME_FIELD)
        if field is None or field.type != FieldTypes.TAG:
            return None

        return Tag(_INDEX_NAME_FIELD) == self._index_name_value(field.type)

    def _live_index_schema(self) -> IndexSchema:
        """Fetch the schema currently installed in Redis."""
        return SearchIndex.from_existing(
            name=self._index.name,
            redis_client=self._index.client,
            lib_name=__lib_name__,
        ).schema

    def _require_exact_index_name_filter(self) -> FilterExpression:
        """Return an exact TAG scope or refuse filter-based deletion."""
        try:
            field = self._live_index_schema().fields.get(_INDEX_NAME_FIELD)
        except Exception as exc:
            raise ValueError(
                "delete_by_filter() could not inspect the live index schema; "
                "the deletion was refused."
            ) from exc

        if field is None or field.type != FieldTypes.TAG:
            raise ValueError(
                "delete_by_filter() requires an '_index_name' TAG field. "
                "Recreate this index or run migrate_index_ownership() before "
                "using filter deletion."
            )

        if field.attrs.no_index:
            raise ValueError(
                "delete_by_filter() requires the '_index_name' TAG field to be "
                "indexed. Recreate this index or run migrate_index_ownership() "
                "before using filter deletion."
            )

        marker = hashify(self._index.name)
        if field.attrs.separator and field.attrs.separator in marker:
            raise ValueError(
                "delete_by_filter() cannot safely use the '_index_name' TAG "
                "separator because it splits the index ownership marker. "
                "Recreate this index or run migrate_index_ownership() with a "
                "compatible separator."
            )

        return Tag(_INDEX_NAME_FIELD) == marker

    def _with_index_name_filter(
        self, filter: Optional[Union[str, FilterExpression]]
    ) -> FilterExpression:
        """Restrict every search to documents owned by the current index.

        Caller filters use the locked-filter safeguards from RedisVL's MCP
        implementation so raw syntax cannot escape the library-owned
        ``_index_name`` constraint. This compatibility path can use RedisVL's
        public helper directly once one is available.
        """
        try:
            index_filter = self._build_index_name_filter(self._index.schema)
        except Exception as exc:
            raise ValueError(
                "Search could not inspect the index schema; the query was refused."
            ) from exc

        if index_filter is None:
            raise ValueError(
                "Search requires an exact '_index_name' TAG field. Recreate this "
                "index or run migrate_index_ownership() before searching."
            )
        if filter is None:
            return index_filter
        if isinstance(filter, str):
            rendered_filter = filter.strip()
            if not rendered_filter or rendered_filter == "*":
                return index_filter
        return _merge_locked_filter(index_filter, filter)

    def _query_builder(
        self,
        embedding: Union[List[float], bytes],
        filter_expression: FilterExpression,
        k: int = 10,
        distance_threshold: Optional[float] = None,
        sort_by: Optional[str] = None,
        return_fields: Optional[List[str]] = None,
    ) -> Union[VectorQuery, RangeQuery]:
        query_kwargs: Dict[str, Any] = {
            "vector": embedding,
            "vector_field_name": self.config.embedding_field,
            "return_fields": return_fields,
            "num_results": k,
            "filter_expression": filter_expression,
            "sort_by": sort_by,
            "dtype": self.config.vector_datatype.lower(),
        }
        if distance_threshold is None:
            return VectorQuery(**query_kwargs)
        return RangeQuery(
            **query_kwargs,
            distance_threshold=distance_threshold,
        )

    def similarity_search_by_vector(
        self,
        embedding: List[float],
        k: int = 4,
        filter: Optional[FilterExpression] = None,
        sort_by: Optional[str] = None,
        **kwargs: Any,
    ) -> List[Document]:
        """Return docs most similar to embedding vector.

        Args:
            embedding: Embedding to look up documents similar to.
            k: Number of `Document` objects to return.
            filter: Optional RedisVL `FilterExpression` to apply.
            sort_by: Optional `sort_by` expression to apply.
            **kwargs: Other keyword arguments.

                Common kwargs include:

                - `return_metadata`: Whether to return metadata.
                    - Defaults to `True`.
                - `distance_threshold`: Optional distance threshold for filtering
                    results.
                - `return_all`: Whether to return all data in the Hash/JSON including
                    non-indexed fields.
                    - Defaults to `False`.

        Returns:
            List of `Document` objects most similar to the query vector.
        """
        filter_expression = self._with_index_name_filter(filter)
        return_metadata = kwargs.get("return_metadata", True)
        distance_threshold = kwargs.get("distance_threshold", None)
        return_all = kwargs.get("return_all", False)

        return_fields = []

        if not return_all:
            return_fields = self._default_return_fields(return_metadata)

        query = self._query_builder(
            distance_threshold=distance_threshold,
            embedding=embedding,
            k=k,
            sort_by=sort_by,
            filter_expression=filter_expression,
            return_fields=return_fields,
        )

        results = self._index.query(query)

        if not return_all:
            return cast(
                List[Document], self._prepare_docs(return_all, results, return_metadata)
            )

        # Fetch the full HASH or JSON record of each hit
        full_docs = self._fetch_records_by_keys([doc["id"] for doc in results])
        return cast(
            List[Document],
            self._prepare_docs_full(return_all, results, full_docs, return_metadata),
        )

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        filter: Optional[FilterExpression] = None,
        sort_by: Optional[str] = None,
        **kwargs: Any,
    ) -> List[Document]:
        """Return docs most similar to query.

        Args:
            query: Text to look up documents similar to.
            k: Number of `Document` objects to return.
            filter: Optional RedisVL `FilterExpression` to apply. Tag filters
                support wildcard patterns via the modulo operator, e.g.
                `Tag("category") % "elec*"`.
            sort_by: Optional `sort_by` expression to apply.
            **kwargs: Other keyword arguments to pass to the search function.

        Returns:
            List of `Document` objects most similar to the query.
        """
        embedding = self._embeddings.embed_query(query)
        return self.similarity_search_by_vector(embedding, k, filter, sort_by, **kwargs)

    def _default_return_fields(self, return_metadata: bool) -> List[str]:
        """Return fields for search queries: content plus indexed metadata."""
        return_fields = [self.config.content_field]
        if return_metadata:
            return_fields += [
                field.name
                for field in self._index.schema.fields.values()
                if field.name
                not in [self.config.embedding_field, self.config.content_field]
            ]
        return return_fields

    def _supports_ft_hybrid(self) -> Optional[bool]:
        """Whether the server supports `FT.HYBRID` (Redis >= 8.4.0).

        Returns `None` when the server version cannot be determined. The
        result is cached on the instance after the first successful probe.
        """
        if self._ft_hybrid_support is None:
            try:
                info = self._index.client.info("server")
                version = str(info.get("redis_version", ""))
                major, minor = (int(part) for part in version.split(".")[:2])
                self._ft_hybrid_support = (major, minor) >= (8, 4)
            except Exception:
                return None
        return self._ft_hybrid_support

    def _resolve_hybrid_options(
        self,
        method: str,
        combination_method: str,
        alpha: Optional[float],
    ) -> Tuple[str, str, Optional[float]]:
        """Normalize and validate hybrid-search options and select an engine."""
        method = method.lower()
        combination_method = combination_method.upper()

        if method not in ("auto", "ft_hybrid", "aggregate"):
            raise ValueError(
                f"Unknown hybrid search method: {method!r}. "
                "Expected 'auto', 'ft_hybrid' or 'aggregate'."
            )
        if combination_method not in ("LINEAR", "RRF"):
            raise ValueError(
                f"Unknown combination method: {combination_method!r}. "
                "Expected 'LINEAR' or 'RRF'."
            )

        if combination_method == "LINEAR":
            alpha = 0.7 if alpha is None else alpha
            if not 0 < alpha < 1:
                raise ValueError(
                    "alpha must be strictly between 0 and 1 for LINEAR fusion."
                )
        elif alpha is not None:
            raise ValueError("alpha cannot be used with RRF fusion.")

        if method == "aggregate":
            if combination_method == "RRF":
                raise ValueError(
                    "RRF fusion is unavailable with method='aggregate'. "
                    "Use LINEAR or method='ft_hybrid'."
                )
            return method, combination_method, alpha

        supports_ft_hybrid = self._supports_ft_hybrid()
        if method == "ft_hybrid":
            if supports_ft_hybrid is False:
                raise ValueError(
                    "method='ft_hybrid' requires Redis >= 8.4.0 (the FT.HYBRID "
                    "command). Use method='aggregate' on older servers."
                )
            return method, combination_method, alpha

        if supports_ft_hybrid:
            return "ft_hybrid", combination_method, alpha
        if combination_method == "RRF":
            raise ValueError(
                "RRF fusion requires Redis >= 8.4.0 and cannot use the "
                "aggregate fallback."
            )
        return "aggregate", combination_method, alpha

    def hybrid_search_with_score(
        self,
        query: str,
        k: int = 4,
        filter: Optional[FilterExpression] = None,
        *,
        text_field: Optional[str] = None,
        method: str = "auto",
        combination_method: str = "LINEAR",
        alpha: Optional[float] = None,
        text_scorer: str = "BM25STD",
        text_weights: Optional[Dict[str, float]] = None,
        stopwords: Optional[Union[str, Set[str]]] = "english",
        return_metadata: bool = True,
    ) -> List[Tuple[Document, float]]:
        """Return docs scored by combined full-text and vector similarity.

        Args:
            query: Query text. It is used both for full-text scoring and,
                embedded, for vector similarity.
            k: Number of `Document` objects to return.
            filter: Optional RedisVL `FilterExpression` to apply.
            text_field: Text field to search in. Defaults to the configured
                `content_field`.
            method: `'ft_hybrid'` uses the `FT.HYBRID` command (Redis 8.4+),
                `'aggregate'` uses an `FT.AGGREGATE`-based combination that
                works on any Redis with the Query Engine. `'auto'` (default)
                probes the server version and picks accordingly.
            combination_method: `'LINEAR'` (default) or `'RRF'` (reciprocal
                rank fusion). RRF requires native `FT.HYBRID` support.
            alpha: Weight of the vector similarity in linear combination:
                `score = alpha * vector_score + (1 - alpha) * text_score`.
                Defaults to 0.7 for LINEAR and must be strictly between 0 and
                1. Do not provide it with RRF.
            text_scorer: Full-text scoring algorithm (default `'BM25STD'`).
            text_weights: Optional per-word importance weights for the
                full-text part of the query.
            stopwords: Stopwords to strip from the query text client-side.
                Language string, set of words, or `None` to disable.
            return_metadata: Whether to return metadata with the documents.

        Returns:
            List of `(Document, score)` tuples, best first. Higher scores
            are better. Scores are combined hybrid scores — rank-based for
            `'RRF'`, weighted sums for linear combination — and are not
            comparable with the vector distances returned by
            `similarity_search_with_score`. See `hybrid_search` for when the
            documents have no `id`.

        Example:
            ```python
            from redisvl.query.filter import Tag

            results = vector_store.hybrid_search_with_score(
                "durable message queue",
                k=5,
                filter=Tag("category") == "infra",
                alpha=0.5,
            )
            for doc, score in results:
                print(score, doc.page_content)
            ```
        """
        filter = self._with_index_name_filter(filter)
        resolved, combination_method, alpha = self._resolve_hybrid_options(
            method, combination_method, alpha
        )

        embedding = self._embeddings.embed_query(query)
        return_fields = self._default_return_fields(return_metadata)
        # Hybrid results only hold the loaded fields, so load the key for the ID. On
        # HASH, a `__key` field written by an earlier version would be loaded instead,
        # and only _metadata_json tells them apart: without it, the IDs stay None.
        is_hash = self.config.storage_type == StorageType.HASH.value
        has_metadata_json = "_metadata_json" in self._index.schema.fields
        load_key = not is_hash or has_metadata_json
        check_metadata = is_hash and has_metadata_json
        if load_key:
            self._check_no_redis_key_attribute()
            return_fields = [*return_fields, _REDIS_KEY_FIELD]
        if check_metadata and "_metadata_json" not in return_fields:
            return_fields.append("_metadata_json")
        dtype = self.config.vector_datatype.lower()
        text_field = text_field or self.config.content_field

        query_kwargs: Dict[str, Any] = {
            "text": query,
            "text_field_name": text_field,
            "vector": embedding,
            "vector_field_name": self.config.embedding_field,
            "text_scorer": text_scorer,
            "filter_expression": filter,
            "dtype": dtype,
            "num_results": k,
            "return_fields": return_fields,
            "stopwords": stopwords,
            "text_weights": text_weights,
        }

        hybrid_query: Union[HybridQuery, AggregateHybridQuery]
        if resolved == "ft_hybrid":
            native_kwargs: Dict[str, Any] = {
                "combination_method": combination_method,
                "yield_combined_score_as": "hybrid_score",
            }
            if combination_method == "LINEAR":
                assert alpha is not None
                # Our alpha weights the vector score; FT.HYBRID's linear_alpha
                # weights the text score.
                native_kwargs["linear_alpha"] = 1 - alpha
            hybrid_query = HybridQuery(**query_kwargs, **native_kwargs)
        else:
            assert alpha is not None
            hybrid_query = AggregateHybridQuery(**query_kwargs, alpha=alpha)

        results = self._index.query(hybrid_query)

        docs_with_scores = []
        for res in results:
            if check_metadata:
                self._check_redis_key_not_shadowed(res)
            score = float(res.get("hybrid_score", 0.0))
            doc_fields = {
                key: value
                for key, value in res.items()
                if key not in ("hybrid_score", "text_score", "vector_similarity")
            }
            doc = self._build_document_from_result(doc_fields)
            if not load_key:
                # Without the key, the ID would come from a loaded metadata field
                # (an indexed `id`), which may name another document.
                doc.id = None
            if not return_metadata:
                doc.metadata = {}
            docs_with_scores.append((doc, score))
        return docs_with_scores

    def hybrid_search(
        self,
        query: str,
        k: int = 4,
        filter: Optional[FilterExpression] = None,
        **kwargs: Any,
    ) -> List[Document]:
        """Return docs ranked by combined full-text and vector similarity.

        Args:
            query: Query text, used for both full-text and vector scoring.
            k: Number of `Document` objects to return.
            filter: Optional RedisVL `FilterExpression` to apply.
            **kwargs: See `hybrid_search_with_score` for the remaining
                keyword arguments (`method`, `combination_method`, `alpha`,
                `text_field`, `text_scorer`, `text_weights`, `stopwords`,
                `return_metadata`).

        Returns:
            List of `Document` objects, best first. With HASH storage and a schema
            without the `_metadata_json` field, their `id` is `None`: a `__key`
            field in the HASH, written as metadata by an earlier version, would be
            returned in place of the document's key, and can't be told apart from
            it without `_metadata_json`.
        """
        return [
            doc for doc, _ in self.hybrid_search_with_score(query, k, filter, **kwargs)
        ]

    def full_text_search(
        self,
        query: str,
        k: int = 4,
        filter: Optional[FilterExpression] = None,
        *,
        text_fields: Optional[Union[str, Dict[str, float]]] = None,
        text_scorer: str = "BM25STD",
        stopwords: Optional[Union[str, Set[str]]] = "english",
        return_metadata: bool = True,
    ) -> List[Document]:
        """Return docs matching the query by full-text relevance only.

        Args:
            query: Full-text query string.
            k: Number of `Document` objects to return.
            filter: Optional RedisVL `FilterExpression` to apply.
            text_fields: Text field to search in, or a mapping of field
                names to weights (e.g. `{"title": 5.0, "text": 1.0}`).
                Defaults to the configured `content_field`.
            text_scorer: Full-text scoring algorithm (default `'BM25STD'`).
            stopwords: Stopwords to strip from the query text client-side.
                Language string, set of words, or `None` to disable.
            return_metadata: Whether to return metadata with the documents.

        Returns:
            List of `Document` objects, best first.
        """
        text_query = TextQuery(
            text=query,
            text_field_name=text_fields or self.config.content_field,
            text_scorer=text_scorer,
            filter_expression=self._with_index_name_filter(filter),
            return_fields=self._default_return_fields(return_metadata),
            num_results=k,
            return_score=False,
            stopwords=stopwords,
        )

        results = self._index.query(text_query)
        return cast(List[Document], self._prepare_docs(False, results, return_metadata))

    def _build_document_from_result(self, res: Dict[str, Any]) -> Document:
        """Build a `Document` object from a Redis search result."""
        # Get the document content
        content = res[self.config.content_field]

        # Process metadata - first try to use the JSON metadata
        metadata = {}
        if "_metadata_json" in res:
            try:
                # Try to parse the JSON metadata
                metadata = json.loads(res["_metadata_json"])
            except (json.JSONDecodeError, TypeError):
                # Fall back to extracting metadata fields from result directly
                metadata = self._extract_metadata_from_result(res)
        else:
            # Fall back to extracting metadata fields from result directly
            metadata = self._extract_metadata_from_result(res)

        return Document(
            id=self._document_id_from_result(res),
            page_content=content,
            metadata=metadata,
        )

    def _extract_metadata_from_result(self, res: Dict[str, Any]) -> Dict[str, Any]:
        """Get metadata fields from a search result without `_metadata_json`."""
        metadata: Dict[str, Any] = {}
        # Extract all fields except for special ones
        for key, value in res.items():
            if (
                key != self.config.content_field
                and key != self.config.embedding_field
                and not key.startswith("_")
            ):
                # Try to convert string numbers to their native types
                # This helps when comparing metadata in tests
                if isinstance(value, str):
                    try:
                        # Try to convert to int first
                        if value.isdigit():
                            metadata[key] = int(value)
                        # Then try float
                        elif value.replace(".", "", 1).isdigit():
                            metadata[key] = float(value)
                        else:
                            metadata[key] = value
                    except (ValueError, TypeError):
                        metadata[key] = value
                else:
                    metadata[key] = value
        return metadata

    def _prepare_docs(
        self,
        return_all: bool | None,
        results: List[Dict[str, Any]],
        return_metadata: bool,
        with_vectors: bool = False,
        with_scores: bool = False,
    ) -> Sequence[Any]:
        docs = []

        for res in results:
            # Use the _build_document_from_result method to ensure complete metadata
            # is properly reconstructed from the stored JSON
            lc_doc = self._build_document_from_result(res)

            # If return_metadata is False, clear the metadata
            if not return_metadata:
                lc_doc.metadata = {}

            if with_scores:
                vector_distance = float(res.get("vector_distance", 0))
                parsed = (lc_doc, vector_distance)  # type: ignore

            if with_vectors:
                vector = self.convert_vector(res)
                parsed = (lc_doc, vector_distance, vector)  # type: ignore

            if not with_scores and not with_vectors:
                parsed = lc_doc  # type: ignore

            docs.append(parsed)

        return docs

    def convert_vector(self, obj: Dict[str, Any]) -> List[float]:
        vector = obj.get(self.config.embedding_field)
        if isinstance(vector, bytes):
            vector = buffer_to_array(vector, dtype=self.config.vector_datatype)
        if isinstance(vector, str):
            vector = ast.literal_eval(vector)

        return vector  # type: ignore[return-value]

    def _prepare_docs_full(
        self,
        return_all: bool | None,
        results: List[Dict[str, Any]],
        full_docs: Sequence[Optional[Dict[str, Any]]],
        return_metadata: bool,
        with_vectors: bool = False,
        with_scores: bool = False,
    ) -> Sequence[Any]:
        docs = []

        for fdoc, res in zip(full_docs, results):
            if fdoc is None:
                continue

            if not return_all:
                metadata = (
                    {
                        field.name: res[field.name]
                        for field in self._index.schema.fields.values()
                        if field.name
                        not in [
                            self.config.embedding_field,
                            self.config.content_field,
                            "_index_name",
                        ]
                    }
                    if return_metadata
                    else {}
                )
            else:
                metadata = {
                    k: v
                    for k, v in fdoc.items()
                    if (
                        k != self.config.content_field
                        and k != self.config.embedding_field
                    )
                }

            lc_doc = Document(
                id=self._document_id_from_result(res),
                page_content=fdoc[self.config.content_field],
                metadata=metadata,
            )

            if with_scores:
                vector_distance = float(res.get("vector_distance", 0))
                parsed = (lc_doc, vector_distance)  # type: ignore

            if with_vectors:
                vector = self.convert_vector(fdoc)
                parsed = (lc_doc, vector_distance, vector)  # type: ignore

            if not with_scores and not with_vectors:
                parsed = lc_doc  # type: ignore

            docs.append(parsed)

        return docs

    def _similarity_search_with_score_by_vector(
        self,
        embedding: List[float],
        k: int = 4,
        filter: Optional[FilterExpression] = None,
        sort_by: Optional[str] = None,
        *,
        with_vectors: bool = False,
        **kwargs: Any,
    ) -> Sequence[Any]:
        """Run the vector query behind `similarity_search_with_score_by_vector`.

        Returns `(Document, distance)` pairs, or `(Document, distance, vector)`
        triples with `with_vectors=True`. Only
        `max_marginal_relevance_search_by_vector` needs the vectors, so the
        public methods never pass it.
        """
        filter_expression = self._with_index_name_filter(filter)
        return_metadata = kwargs.get("return_metadata", True)
        distance_threshold = kwargs.get("distance_threshold")
        return_all = kwargs.get("return_all", False)

        return_fields = []

        if not return_all:
            return_fields = self._default_return_fields(return_metadata)

            if with_vectors:
                return_fields.append(self.config.embedding_field)

        query = self._query_builder(
            distance_threshold=distance_threshold,
            embedding=embedding,
            k=k,
            sort_by=sort_by,
            filter_expression=filter_expression,
            return_fields=return_fields,
        )

        if not return_all:
            if with_vectors:
                query.return_field(
                    self.config.embedding_field,
                    decode_field=(self.config.storage_type != StorageType.HASH.value),
                )

            results = self._index.query(query)

            docs_with_scores = self._prepare_docs(
                return_all,
                results,
                return_metadata,
                with_vectors=with_vectors,
                with_scores=True,
            )
        else:
            results = self._index.query(query)

            # Fetch the full HASH or JSON record of each hit
            full_docs = self._fetch_records_by_keys([doc["id"] for doc in results])
            docs_with_scores = self._prepare_docs_full(
                return_all,
                results,
                full_docs,
                return_metadata,
                with_vectors=with_vectors,
                with_scores=True,
            )

        return docs_with_scores

    def similarity_search_with_score_by_vector(
        self,
        embedding: List[float],
        k: int = 4,
        filter: Optional[FilterExpression] = None,
        sort_by: Optional[str] = None,
        **kwargs: Any,
    ) -> List[Tuple[Document, float]]:
        """Return docs most similar to embedding vector, along with scores.

        Args:
            embedding: Embedding to look up documents similar to.
            k: Number of `Document` objects to return.
            filter: Optional RedisVL `FilterExpression` to apply.
            sort_by: Optional `sort_by` expression to apply.
            **kwargs: Other keyword arguments.

                Common kwargs include:

                - `return_metadata`: Whether to return metadata.
                    - Defaults to `True`.
                - `distance_threshold`: Optional distance threshold for filtering
                    results.
                - `return_all`: Whether to return all data in the Hash/JSON including
                    non-indexed fields.
                    - Defaults to `False`.
                - `with_vectors`: Deprecated and has no effect. Passing it emits a
                    deprecation warning. It will be removed in 1.0.0.

        Returns:
            List of tuples of `(Document, score)` most similar to the query vector.
        """
        _drop_with_vectors(kwargs)
        return cast(
            List[Tuple[Document, float]],
            self._similarity_search_with_score_by_vector(
                embedding, k, filter, sort_by, **kwargs
            ),
        )

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        filter: Optional[FilterExpression] = None,
        sort_by: Optional[str] = None,
        **kwargs: Any,
    ) -> List[Tuple[Document, float]]:
        r"""Return documents most similar to query string, along with scores.

        Args:
            query: Text to look up documents similar to.
            k: Number of `Document` objects to return.
            filter: Optional RedisVL `FilterExpression` to apply to the query.
            sort_by: Optional `sort_by` expression to apply to the query.
            **kwargs: Other keyword arguments to pass to the search function.

                Common kwargs include:

                - `return_metadata`: Whether to return metadata.
                    - Defaults to `True`.
                - `distance_threshold`: Optional distance threshold for filtering
                    results.
                - `return_all`: Whether to return all data in the Hash/JSON including
                    non-indexed fields.
                    - Defaults to `False`.
                - `with_vectors`: Deprecated and has no effect. Passing it emits a
                    deprecation warning. It will be removed in 1.0.0.

        Returns:
            List of tuples of `(Document, score)` most similar to the query.

        Example:
            ```python
            from langchain_redis import RedisVectorStore
            from langchain_openai import OpenAIEmbeddings

            vector_store = RedisVectorStore(
                embeddings=OpenAIEmbeddings(),
                index_name="langchain-demo",
                redis_url="redis://localhost:6379",
            )

            results = vector_store.similarity_search_with_score(
                "What is machine learning?",
                k=2,
                filter=None
            )

            for doc, score in results:
                print(f"Score: {score}")
                print(f"Content: {doc.page_content}")
                print(f"Metadata: {doc.metadata}\n")
            ```

        Note:
            - The method returns scores along with documents. Lower scores indicate
                higher similarity.
            - The actual search is performed using the vector representation of the
                query, which is why an embedding function must be provided during
                initialization.
            - The `filter` parameter allows for additional filtering of results
                based on metadata.
            - If `return_all` is set to `True`, all fields stored in Redis will be
                returned, which may include non-indexed fields.
        """
        _drop_with_vectors(kwargs)
        embedding = self._embeddings.embed_query(query)
        return self.similarity_search_with_score_by_vector(
            embedding,
            k,
            filter,
            sort_by,
            **kwargs,
        )

    def _select_relevance_score_fn(self) -> Callable[[float], float]:
        """Return RedisVL's normalization for the distance metric of this index.

        This is the function RedisVL applies for `normalize_vector_distance=True`:
        it maps a distance to a score in `[0, 1]` where higher is closer.
        It is applied to the raw distances here instead of passing the flag to
        the query, because on a range query the flag also reads
        `distance_threshold` as a similarity. That would change the meaning of
        a kwarg that is a raw distance everywhere else in this class.

        `IP` has no normalization in RedisVL and its raw distance is lower for
        closer vectors, so it can't be returned as a relevance score.

        The metric comes from the live index, not `self.config`, because the
        config only holds the default when an existing index is reopened.

        Raises:
            ValueError: If the index uses a metric RedisVL can't normalize.
        """
        vector_field = self._index.schema.fields[self.config.embedding_field]
        metric = vector_field.attrs.distance_metric.value
        norm_fn = VECTOR_NORM_MAP[metric]
        if norm_fn is None:
            raise ValueError(
                f"Relevance scores are not supported for the {metric} distance "
                "metric. Use COSINE, which is normalized inner product, or "
                "similarity_search_with_score() for raw distances."
            )
        return norm_fn

    def max_marginal_relevance_search_by_vector(
        self,
        embedding: List[float],
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        **kwargs: Any,
    ) -> List[Document]:
        """Return docs selected using the maximal marginal relevance.

        Maximal marginal relevance optimizes for similarity to query AND diversity
        among selected documents.

        Args:
            embedding: Embedding to look up documents similar to.
            k: Number of `Document` objects to return.
            fetch_k: Number of `Document` objects to fetch to pass to MMR algorithm.
            lambda_mult: Number between `0` and `1` that determines the degree
                of diversity among the results with `0` corresponding
                to maximum diversity and `1` to minimum diversity.
            **kwargs: Other keyword arguments to pass to the search function.

        Returns:
            List of `Document` objects selected by maximal marginal relevance.
        """
        _drop_with_vectors(kwargs)
        # Fetch the top fetch_k candidates along with their stored vectors
        candidates = self._similarity_search_with_score_by_vector(
            embedding, k=fetch_k, with_vectors=True, **kwargs
        )
        documents = [doc for doc, _, _ in candidates]
        vectors = [vector for _, _, vector in candidates]

        # Re-rank the candidates; no candidates selects nothing
        mmr_selected = maximal_marginal_relevance(
            np.array(embedding),
            vectors,
            k=min(k, len(documents)),
            lambda_mult=lambda_mult,
        )
        return [documents[i] for i in mmr_selected]

    def max_marginal_relevance_search(
        self,
        query: str,
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        **kwargs: Any,
    ) -> List[Document]:
        """Return docs selected using the maximal marginal relevance.

        Maximal marginal relevance optimizes for similarity to query AND diversity
        among selected documents.

        Args:
            query: Text to look up documents similar to.
            k: Number of `Document` objects to return.
            fetch_k: Number of `Document` objects to fetch to pass to MMR algorithm.
            lambda_mult: Number between `0` and `1` that determines the degree
                of diversity among the results with `0` corresponding
                to maximum diversity and `1` to minimum diversity.
            **kwargs: Other keyword arguments to pass to the search function.

        Returns:
            List of `Document` objects selected by maximal marginal relevance.
        """
        _drop_with_vectors(kwargs)
        query_embedding = self.embeddings.embed_query(query)
        return self.max_marginal_relevance_search_by_vector(
            query_embedding, k=k, fetch_k=fetch_k, lambda_mult=lambda_mult, **kwargs
        )

    def get_by_ids(self, ids: Sequence[str]) -> List[Document]:
        """Get documents by their IDs.

        The returned documents are expected to have the ID field set to the ID of the
        document in the vector store.

        Fewer documents may be returned than requested if some IDs are not found or
        if there are duplicated IDs. Records owned by another index that shares the
        same key prefix are also omitted. The schema must define a recognized
        TAG or legacy TEXT `_index_name` ownership marker.

        Users should not assume that the order of the returned documents matches
        the order of the input IDs. Instead, users should rely on the ID field of the
        returned documents.

        This method should **NOT** raise exceptions if no documents are found for
        some IDs.

        Args:
            ids: List of ids to retrieve.

        Returns:
            List of `Document` objects.

        Raises:
            ValueError: If the index schema has no recognized ownership marker.

        !!! version-added "Added in `langchain-redis` 0.1.2"
        """
        if not ids:
            return []

        expected_marker = self._require_index_name_marker("get_by_ids()")
        full_ids = self._redis_keys(ids)
        values = self._fetch_records_by_keys(full_ids)
        documents = []
        for id_, value in zip(ids, values):
            if not value:
                continue
            if not self._record_belongs_to_index(value, expected_marker):
                continue
            try:
                metadata = json.loads(value["_metadata_json"])
            except (KeyError, json.JSONDecodeError, TypeError):
                # Missing or unparsable `_metadata_json`: use the record's fields
                metadata = {
                    k: v
                    for k, v in value.items()
                    if k != self.config.content_field
                    and k != self.config.embedding_field
                    and not k.startswith("_")
                }
            documents.append(
                Document(
                    id=id_,
                    page_content=value[self.config.content_field],
                    metadata=metadata,
                )
            )
        return documents
