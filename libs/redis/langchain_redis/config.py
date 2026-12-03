from typing import Any, Dict, List, Optional, Type, Union

from pydantic import BaseModel, ConfigDict, Field, SkipValidation, model_validator
from redis import Redis
from redisvl.schema import IndexSchema  # type: ignore[import]
from redisvl.utils.utils import create_ulid  # type: ignore[import]
from typing_extensions import Annotated, Self

# Vector field attributes derived from dedicated RedisConfig fields; they may
# not be overridden through `vector_attrs`.
_CONFIG_OWNED_VECTOR_ATTRS = frozenset(
    {"dims", "distance_metric", "algorithm", "datatype"}
)


class RedisConfig(BaseModel):
    """Configuration class for Redis vector store settings.

    This class defines the configuration parameters for setting up and interacting with
    a Redis vector store. It uses Pydantic for data validation and settings management.

    Attributes:
        index_name (str): Name of the index in Redis.

            Defaults to a generated ULID.
        from_existing (bool): Whether to use an existing index.

            Defaults to `False`.
        key_prefix (Optional[Union[str, List[str]]]): Prefix for Redis keys.

            A list makes the index span several key namespaces: searches
            cover all of them, while new documents are written under the
            first prefix (`primary_prefix`).

            Defaults to `index_name` if not set.
        key_separator (str): Separator between the key prefix and document ID.

            Defaults to `":"`. When reopening an index created with a custom
            separator, the same value must be supplied because Redis does not
            persist this client-side setting.
        redis_url (str): URL of the Redis instance.

            Defaults to `'redis://localhost:6379'`.
        redis_client (Optional[Redis]): Pre-existing Redis client instance.
        connection_args (Optional[Dict[str, Any]]): Additional Redis connection args.
        distance_metric (str): Distance metric for vector similarity.

            Defaults to `'COSINE'`.
        indexing_algorithm (str): Algorithm used for indexing.

            One of `'FLAT'`, `'HNSW'` or `'SVS-VAMANA'`. Defaults to `'FLAT'`.
        vector_datatype (str): Data type of the vector.

            Defaults to `'FLOAT32'`.
        vector_attrs (Optional[Dict[str, Any]]): Additional algorithm-specific
            attributes for the vector field, merged into the generated schema.

            For example `m`, `ef_construction` and `ef_runtime` for HNSW, or
            `graph_max_degree`, `search_window_size`, `compression` and
            `reduce` for SVS-VAMANA. Values are validated by RedisVL. Cannot
            override `dims`, `distance_metric`, `algorithm` or `datatype`
            (use the matching config fields), and cannot be combined with
            `index_schema` or `schema_path`.
        stopwords (Optional[List[str]]): Index-level stopwords configuration.

            `None` (default) keeps the Redis default stopwords, an empty
            list disables stopwords entirely (`STOPWORDS 0`), and a
            non-empty list replaces the defaults with custom stopwords.
            Useful for non-English content or exact-phrase domains where
            words like "the" are meaningful.
        storage_type (str): Storage type in Redis.

            Defaults to `'hash'`.
        id_field (str): Field name for document ID.

            Defaults to `'id'`.
        content_field (str): Field name for document content.

            Defaults to `'text'`.
        embedding_field (str): Field name for embedding vector.

            Defaults to `'embedding'`.
        default_tag_separator (str): Separator for tag fields.

            Defaults to `'|'`.
        metadata_schema (Optional[List[Dict[str, Any]]]): Schema for metadata fields.
        index_schema (Optional[IndexSchema]): Full index schema definition.

            Also accepted as `schema`. Its index name, key prefix, key separator
            and storage type replace `index_name`, `key_prefix`,
            `key_separator` and `storage_type`.
        schema_path (Optional[str]): Path to a YAML file containing the index schema.
        return_keys (bool): Whether to return keys after adding documents.

            Defaults to `False`.
        custom_keys (Optional[List[str]]): Custom keys for documents.
        embedding_dimensions (Optional[int]): Dimensionality of embedding vectors.
        legacy_key_format (bool): Whether to keep the historical double-colon key
            format (`prefix::doc_id`) for backward compatibility.

            Only applies with the default `":"` separator. Set to `False` for
            `prefix:doc_id`. Defaults to `True`.

    Example:
        ```python
        from langchain_redis import RedisConfig, RedisVectorStore

        config = RedisConfig(
            index_name="my_index",
            redis_url="redis://localhost:6379",
            distance_metric="COSINE",
            embedding_dimensions=1536
        )

        # Use this config to initialize a RedisVectorStore
        vector_store = RedisVectorStore(embeddings=my_embeddings, config=config)
        ```

    Note:
        - Only one of `'index_schema'`, `'schema_path'`, or `'metadata_schema'`
            should be specified.
        - The `'key_prefix'` is automatically set to `'index_name'` if not provided.
        - When `'from_existing'` is `True`, it connects to an existing index instead
            of creating a new one.
        - Custom validation ensures that incompatible options are not
            simultaneously specified.
    """

    index_name: str = Field(default_factory=lambda: create_ulid())
    from_existing: bool = False
    key_prefix: Optional[Union[str, List[str]]] = None
    key_separator: str = ":"
    redis_url: str = "redis://localhost:6379"
    redis_client: Optional[Redis] = Field(default=None)
    connection_args: Optional[Dict[str, Any]] = Field(default={})
    distance_metric: str = "COSINE"
    indexing_algorithm: str = "FLAT"
    vector_datatype: str = "FLOAT32"
    vector_attrs: Optional[Dict[str, Any]] = None
    stopwords: Optional[List[str]] = None
    storage_type: str = "hash"
    id_field: str = "id"
    content_field: str = "text"
    embedding_field: str = "embedding"
    default_tag_separator: str = "|"
    metadata_schema: Optional[List[Dict[str, Any]]] = Field(default_factory=lambda: [])
    index_schema: Annotated[Optional[IndexSchema], SkipValidation()] = Field(
        default=None, alias="schema"
    )
    schema_path: Optional[str] = None
    return_keys: bool = False
    custom_keys: Optional[List[str]] = None
    embedding_dimensions: Optional[int] = None
    legacy_key_format: bool = True  # For backward compatibility with issue #78

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        populate_by_name=True,
    )

    @model_validator(mode="before")
    @classmethod
    def check_schema_options(cls, values: Dict) -> Dict:
        schema = values.get("schema")
        if schema is None:
            schema = values.get("index_schema")
        options = [
            schema,
            values.get("schema_path"),
            values.get("metadata_schema"),
        ]
        if sum(option is not None for option in options) > 1:
            raise ValueError(
                "Only one of 'index_schema', 'schema_path', "
                "or 'metadata_schema' can be specified."
            )
        if schema is not None:
            # The schema defines the index, whether it's passed as `schema` or
            # `index_schema`, so its settings win over the matching fields.
            values.pop("schema", None)
            values["index_schema"] = schema
            values["index_name"] = schema.index.name
            values["key_prefix"] = schema.index.prefix
            values["storage_type"] = schema.index.storage_type.value
            values["key_separator"] = schema.index.key_separator

        return values

    @model_validator(mode="after")
    def set_key_prefix(self) -> Self:
        if self.key_prefix is None or self.key_prefix == []:
            self.key_prefix = self.index_name
        return self

    @property
    def primary_prefix(self) -> Optional[str]:
        """The prefix used when constructing new keys.

        For a multi-prefix index this is the first prefix; searches still
        span all configured prefixes.
        """
        if isinstance(self.key_prefix, list):
            return self.key_prefix[0]
        return self.key_prefix

    @model_validator(mode="after")
    def check_vector_attrs(self) -> Self:
        if not self.vector_attrs:
            return self
        if (
            self.index_schema is not None
            or self.schema_path is not None
            or self.from_existing
        ):
            raise ValueError(
                "'vector_attrs' only applies when creating a generated schema "
                "and cannot be combined with 'index_schema', 'schema_path', "
                "or 'from_existing=True'."
            )
        overlap = set(self.vector_attrs) & _CONFIG_OWNED_VECTOR_ATTRS
        if overlap:
            raise ValueError(
                f"'vector_attrs' cannot override {sorted(overlap)}; use the "
                "matching RedisConfig fields (embedding_dimensions, "
                "distance_metric, indexing_algorithm, vector_datatype) "
                "instead."
            )
        return self

    @classmethod
    def from_kwargs(cls: Type["RedisConfig"], **kwargs: Any) -> "RedisConfig":
        """Create a `RedisConfig` object with default values, overwritten by provided
        kwargs.

        This class method allows for flexible creation of a `RedisConfig` object,
        using default values where not specified and overriding with any provided
        keyword arguments. If a `'schema'` argument is provided, it will be set as
        `'index_schema'` in the config.

        Args:
            **kwargs: Keyword arguments that match `RedisConfig` attributes. These will
                override default values.

                Common kwargs include:

                - `index_name` (str): Name of the index in Redis.
                - `redis_url` (str): URL of the Redis instance.
                - `distance_metric` (str): Distance metric for vector similarity.
                - `indexing_algorithm` (str): Algorithm used for indexing.
                - `vector_datatype` (str): Data type of the vector.
                - `embedding_dimensions` (int): Dimensionality of embedding vectors.

        Returns:
            RedisConfig: A new instance of `RedisConfig` with applied settings.

        Example:
            ```python
            from langchain_redis import RedisConfig

            config = RedisConfig.from_kwargs(
                index_name="my_custom_index",
                redis_url="redis://custom-host:6379",
                distance_metric="COSINE",
                embedding_dimensions=768
            )

            print(config.index_name)  # Output: my_custom_index
            print(config.distance_metric)  # Output: COSINE
            ```
        """
        # Handle special case for 'schema' argument
        if "schema" in kwargs:
            kwargs["index_schema"] = kwargs.pop("schema")

        # Init the class from kwargs letting Pydantic handle the defaults
        return cls(**kwargs)

    @classmethod
    def from_schema(cls, schema: IndexSchema, **kwargs: Any) -> "RedisConfig":
        """Create a `RedisConfig` object from an `IndexSchema`.

        This class method creates a `RedisConfig` instance using the provided
        `IndexSchema`, which defines the structure of the Redis index.

        Args:
            schema (IndexSchema): An `IndexSchema` object defining the structure of
                the Redis index.
            **kwargs: Additional `RedisConfig` settings, such as connection
                options.

                Common kwargs include:

                - `redis_url` (str): URL of the Redis instance.
                - `redis_client` (Redis): Pre-existing Redis client instance.

        Returns:
            RedisConfig: A new instance of `RedisConfig` configured based on the
                provided schema and kwargs.

        Raises:
            ValueError: If `metadata_schema` (even an empty list) or `schema_path`
                is also passed. The schema is the only schema source.

        Example:
            ```python
            from redisvl.schema import IndexSchema
            from langchain_redis import RedisConfig

            schema = IndexSchema.from_dict({
                "index": {"name": "my_index", "storage_type": "hash"},
                "fields": [
                    {"name": "text", "type": "text"},
                    {
                        "name": "embedding",
                        "type": "vector",
                        "attrs": {"dims": 1536, "distance_metric": "cosine"}
                    }
                ]
            })

            config = RedisConfig.from_schema(
                schema,
                redis_url="redis://localhost:6379"
            )

            print(config.index_name)  # Output: my_index
            print(config.storage_type)  # Output: hash
            ```

        Note:
            - The method extracts index name, key prefix, and storage type from the
                schema.
            - The schema, including its vector field definition, is used as-is to
                build the index.
            - `index_name`, `key_prefix`, and `storage_type` always come from the
                schema and cannot be passed as kwargs.
            - This method is useful when you have a pre-defined index structure and want
                to create a matching config.
            - The resulting config can be used to ensure that a `RedisVectorStore`
                matches an existing index structure.
        """
        return cls(
            schema=schema,
            index_name=schema.index.name,
            key_prefix=schema.index.prefix,
            storage_type=schema.index.storage_type.value,
            **kwargs,
        )

    @classmethod
    def from_yaml(cls, schema_path: str, **kwargs: Any) -> "RedisConfig":
        """Create a `RedisConfig` object from a YAML file containing the index schema.

        This class method creates a `RedisConfig` instance using a YAML file that
        defines the structure of the Redis index.

        Args:
            schema_path (str): Path to the YAML file containing the index schema
                definition.
            **kwargs: Additional `RedisConfig` settings, such as connection
                options.

                Common kwargs include:

                - `redis_url` (str): URL of the Redis instance.
                - `redis_client` (Redis): Pre-existing Redis client instance.

        Returns:
            RedisConfig: A new instance of `RedisConfig` configured based on the YAML
                schema and kwargs.

        Example:
            ```python
            from langchain_redis import RedisConfig

            # Assuming 'index_schema.yaml' contains a valid index schema
            config = RedisConfig.from_yaml(
                schema_path="path/to/index_schema.yaml",
                redis_url="redis://localhost:6379"
            )

            # The YAML file is read when the schema is built
            schema = config.to_index_schema()
            print(schema.index.name)  # Output: Name defined in YAML
            print(schema.index.storage_type)  # Output: Storage type defined in YAML
            ```

        Note:
            - The YAML file should contain a valid index schema definition
                compatible with RedisVL.
            - The YAML file is loaded by `to_index_schema()` and used as-is to
                build the index.
            - The config's `index_name`, `key_prefix` and `storage_type` aren't
                read from the file. A `RedisVectorStore` built with this config
                sets them from the index it creates.
            - This method is particularly useful when index structures are defined
                externally in YAML files.
            - Ensure that the YAML file is correctly formatted and accessible at
                the given path.
        """
        return cls(schema_path=schema_path, **kwargs)

    @classmethod
    def with_metadata_schema(
        cls, metadata_schema: List[Dict[str, Any]], **kwargs: Any
    ) -> "RedisConfig":
        """Create a `RedisConfig` object with a specified metadata schema.

        This class method creates a `RedisConfig` instance using a provided
        metadata schema, which defines the structure of additional metadata
        fields in the Redis index.

        Args:
            metadata_schema (List[Dict[str, Any]]): A list of dictionaries defining
                the metadata fields. Each dictionary should contain at least 'name'
                and 'type' keys.
            **kwargs: Additional keyword arguments to configure the `RedisConfig`
                instance.

                Common kwargs include:

                - `index_name` (str): Name of the index in Redis.
                - `redis_url` (str): URL of the Redis instance.
                - `distance_metric` (str): Distance metric for vector similarity.
                - `embedding_dimensions` (int): Dimensionality of embedding vectors.

        Returns:
            RedisConfig: A new instance of `RedisConfig` configured with the specified
                metadata schema.

        Example:
            ```python
            from langchain_redis import RedisConfig

            metadata_schema = [
                {"name": "author", "type": "text"},
                {"name": "publication_date", "type": "numeric"},
                {"name": "tags", "type": "tag", "separator": ","}
            ]

            config = RedisConfig.with_metadata_schema(
                metadata_schema,
                index_name="book_index",
                redis_url="redis://localhost:6379",
                embedding_dimensions=1536
            )

            print(config.metadata_schema)  # Output: The metadata schema list
            print(config.index_name)  # Output: book_index
            ```

        Note:
            - The metadata_schema defines additional fields beyond the default content
                and embedding fields.
            - Common metadata field types include `'text'`, `'numeric'`, and `'tag'`.
            - For `'tag'` fields, you can specify a custom separator using the
                `'separator'` key.
            - This method is useful when you need to index and search on specific
                metadata attributes.
            - The resulting config ensures that the `RedisVectorStore` will create
                an index with the specified metadata fields.
            - Make sure the metadata schema aligns with the actual metadata you
                plan to store with your documents.
            - This method sets only the metadata_schema; other configurations
                should be provided via kwargs.

        Raises:
            ValueError: If the `metadata_schema` is not a list of dictionaries.
        """
        return cls(metadata_schema=metadata_schema, **kwargs)

    @classmethod
    def from_existing_index(cls, index_name: str, redis: Redis) -> "RedisConfig":
        """Create a `RedisConfig` object from an existing Redis index.

        This class method creates a `RedisConfig` instance based on the configuration
        of an existing index in Redis. It's useful for connecting to and working with
        pre-existing Redis vector store indexes.

        Args:
            index_name (str): The name of the existing index in Redis.
            redis (Redis): An active Redis client instance connected to the Redis server
                where the index exists.

        Returns:
            RedisConfig: A new instance of `RedisConfig` configured to match the
                existing index.

        Example:
            ```python
            from redis import Redis
            from langchain_redis import RedisConfig

            # Assuming an existing Redis connection
            redis_client = Redis.from_url("redis://localhost:6379")

            config = RedisConfig.from_existing_index(
                index_name="my_existing_index",
                redis=redis_client
            )

            print(config.index_name)  # Output: my_existing_index
            print(config.from_existing)  # Output: True
            ```

        Note:
            - This method sets the `'from_existing'` attribute to `True`, indicating
                that the configuration is based on an existing index.
            - The method doesn't fetch the full schema or configuration of the
                existing index. It only sets up the basic parameters needed to connect
                to the index.
            - Additional index details (like field configurations) are not retrieved and
                should be known or discovered separately if needed.
            - This method is particularly useful when you need to work with or extend an
                existing Redis vector store index.
            - Ensure that the provided Redis client has the necessary permissions to
                access the specified index.
            - If the index doesn't exist, this method will still create a config, but
                operations using this config may fail until the index is created.
        """
        return cls(index_name=index_name, from_existing=True, redis_client=redis)

    def to_index_schema(self) -> IndexSchema:
        """Convert the `RedisConfig` to an `IndexSchema`.

        This method creates an `IndexSchema` object based on the current configuration.
        It's useful for generating a schema that can be used to create or update
        a Redis index.

        Returns:
            IndexSchema: An `IndexSchema` object representing the current configuration.

        Example:
            ```python
            from langchain_redis import RedisConfig

            config = RedisConfig(
                index_name="my_index",
                embedding_dimensions=1536,
                distance_metric="COSINE",
                metadata_schema=[
                    {"name": "author", "type": "text"},
                    {"name": "year", "type": "numeric"}
                ]
            )

            schema = config.to_index_schema()
            print(schema.index.name)
            # Output: my_index
            print(len(schema.fields))
            # Output: 5 (id, text, embedding, author, year)
            ```

        Note:
            - If an `index_schema` is already set, it will be returned directly.
            - If a `schema_path` is set, the schema will be loaded from the YAML file.
            - Otherwise, a new `IndexSchema` is created based on the current
                configuration.
            - The resulting schema includes content, embedding, ownership and
                metadata fields, as well as fields specified in `metadata_schema`.
            - The embedding field is configured with the specified dimensions,
                distance metric, and other relevant attributes.
            - This method is particularly useful when you need to create a new index or
                validate the structure of an existing one.
            - The generated schema can be used with RedisVL operations that require
                an `IndexSchema`.

        Raises:
            ValueError: If required settings (like `embedding_dimensions`) are
                missing, or the `schema_path` file is not a valid index schema.
            FileNotFoundError: If the `schema_path` file does not exist.
            YAMLError: If the `schema_path` file cannot be parsed.
        """
        if self.index_schema:
            return self.index_schema
        elif self.schema_path:
            return IndexSchema.from_yaml(self.schema_path)
        else:
            index_info: Dict[str, Any] = {
                "name": self.index_name,
                "prefix": self._schema_key_prefix(),
                "key_separator": self.key_separator,
                "storage_type": self.storage_type,
            }
            if self.stopwords is not None:
                index_info["stopwords"] = self.stopwords

            fields = [
                {"name": self.content_field, "type": "text"},
                {
                    "name": self.embedding_field,
                    "type": "vector",
                    "attrs": {
                        "dims": self.embedding_dimensions,
                        "distance_metric": self.distance_metric.lower(),
                        "algorithm": self.indexing_algorithm.lower(),
                        "datatype": self.vector_datatype.lower(),
                        **(self.vector_attrs or {}),
                    },
                },
                {
                    "name": "_index_name",
                    "type": "tag",
                    "attrs": {"case_sensitive": True},
                },
                {"name": "_metadata_json", "type": "text"},
            ]

            if self.metadata_schema:
                for field in self.metadata_schema:
                    field = dict(field)
                    if field["type"] == "tag":
                        field["attrs"] = dict(field.get("attrs", {}))
                        field["attrs"].setdefault(
                            "separator", self.default_tag_separator
                        )
                    fields.append(field)

            return IndexSchema.from_dict({"index": index_info, "fields": fields})

    def _schema_key_prefix(self) -> Union[str, List[str]]:
        """Return the prefix used by generated RedisVL schemas."""
        key_prefix = self.key_prefix or self.index_name
        suffix = self._legacy_prefix_suffix()
        if isinstance(key_prefix, list):
            return [f"{prefix}{suffix}" for prefix in key_prefix]
        return f"{key_prefix}{suffix}"

    def _legacy_prefix_suffix(self) -> str:
        """Return the suffix used by the historical colon key format."""
        return ":" if self.legacy_key_format and self.key_separator == ":" else ""

    def is_sentinel_url(self) -> bool:
        """Check if the `redis_url` is a Sentinel URL.

        Returns:
            bool: `True` if the URL uses the `redis+sentinel://` scheme, `False`
                otherwise.
        """
        return self.redis_url is not None and self.redis_url.startswith(
            "redis+sentinel://"
        )

    def redis(self) -> Redis:
        if self.redis_client is not None:
            return self.redis_client
        elif self.redis_url is not None:
            if self.is_sentinel_url():
                # For Sentinel URLs, use RedisVL's connection factory
                # which properly handles Sentinel connections
                from redisvl.redis.connection import (  # type: ignore[import-untyped]
                    RedisConnectionFactory,
                )

                return RedisConnectionFactory.get_redis_connection(
                    redis_url=self.redis_url, **(self.connection_args or {})
                )
            else:
                # For standard URLs, use Redis.from_url
                return Redis.from_url(self.redis_url, **(self.connection_args or {}))
        else:
            raise ValueError("Either redis_client or redis_url must be provided")
