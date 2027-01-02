# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Commands

The project is structured as a monorepo with the main library at `libs/redis/`. All development commands should be run from `libs/redis/`:

```bash
cd libs/redis
```

## Virtual Environments

uv manages dependencies and the project environment at `libs/redis/.venv`.

From `libs/redis/`, install the dependencies for the task before running Make targets:

```bash
uv sync --locked --all-groups
make test
uv run --no-sync pytest tests/unit_tests/test_specific.py
```

Make targets use `uv run --no-sync` to preserve the selected dependency groups,
minimum-version pins, and installed distribution under test.

### Testing
- `make test` - Run unit tests
- `make integration_tests` - Run integration tests (requires OPENAI_API_KEY)
- `TEST_FILE=tests/unit_tests/test_specific.py make test` - Run specific test file

### Linting and Formatting
- `make lint` - Run linters (ruff + mypy)
- `make format` - Auto-format code
- `make check_imports` - Validate import structure
- `make spell_check` - Check spelling with codespell

### Dependencies
- `uv sync --locked --group test` - Install unit test dependencies
- `uv sync --locked --group test --group test-integration` - Install all test dependencies
- `uv sync --locked --all-groups` - Install all development dependencies

## Architecture

### Core Components

The library provides three main integrations with Redis:

1. **RedisVectorStore** (`vectorstores.py`) - Vector storage and similarity search
2. **RedisCache/RedisSemanticCache/LangCacheSemanticCache** (`cache.py`) - LLM response caching
3. **RedisChatMessageHistory** (`chat_message_history.py`) - Chat message persistence (deprecated since 0.2.6, removal planned for 1.0.0)

### Configuration System

All components use the centralized `RedisConfig` class (`config.py`) which provides:
- Multiple initialization patterns (from_kwargs, from_schema, from_yaml, etc.)
- Pydantic-based validation with smart defaults
- Schema management for Redis index structures
- Connection handling (redis_client or redis_url)

Key design patterns:
- Config validates that only one of `index_schema`, `schema_path`, or `metadata_schema` is specified
- `key_prefix` defaults to `index_name` if not provided
- ULID-based default index names for uniqueness
- `vector_attrs` passes algorithm-specific tuning (HNSW, SVS-VAMANA) into the vector field
- `key_prefix` may be a list: searches span all prefixes, writes use the first (`primary_prefix`)
- `stopwords` sets index-level stopwords (`None` = Redis default, `[]` = disabled)

### Vector Store Implementation

`RedisVectorStore` uses RedisVL (Redis Vector Library) underneath:
- Supports FLAT, HNSW, and SVS-VAMANA indexing algorithms
- Multiple distance metrics (COSINE, L2, IP)
- Metadata filtering via RedisVL FilterExpression
- Hybrid (full-text + vector) search and full-text-only search
- Filter-based deletion via `delete_by_filter` (supports `dry_run`); `delete()` is id-only
- Reads and deletes are scoped to the index via an internal `_index_name` ownership marker
- Custom cosine similarity implementation with optional simsimd acceleration
- Document storage in either hash or JSON format

### Cache Implementation

Three cache types:
- `RedisCache` - Standard key-value caching with TTL
- `RedisSemanticCache` - Uses embeddings for similarity-based cache hits
- `LangCacheSemanticCache` - Deprecated because LangCache has reached end of life; uses server-side embeddings. Keep its implementation, exports, and optional dependency until support fully ends. No removal date or version is scheduled.

All three integrate with LangChain's caching interface and support async operations.

### Chat History Implementation

`RedisChatMessageHistory` is deprecated (since 0.2.6, removal in 1.0.0); LangChain recommends short-term memory instead. Maintain it, but don't extend it.

`RedisChatMessageHistory` provides:
- JSON-based message storage with Redis search indexing
- Message type handling (Human, AI, System, Tool)
- TTL support for automatic expiration
- Full-text search capabilities via Redis FT module

## Testing Patterns

- Unit tests in `tests/unit_tests/` - no external dependencies
- Integration tests in `tests/integration_tests/` - require Redis and OpenAI
- Uses pytest with async support
- `conftest.py` provides shared fixtures
- Integration tests use testcontainers for Redis instances

## Import Structure

The library follows a clean import pattern:
- Main exports in `__init__.py`
- Version info in `version.py` with both `__version__` and `__lib_name__`
- Core functionality split by concern (config, vectorstores, cache, chat_history)

All major classes (RedisVectorStore, RedisConfig, RedisCache, etc.) should be imported from the top-level package.
