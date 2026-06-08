# bhrag server

FastAPI server and CLI for Personal Browser History RAG. The server receives page captures from the browser extension, stores them locally, indexes chunks for hybrid retrieval, and answers questions with citations.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,sqlcipher]"
```

If SQLCipher is not available and you only need a local development run:

```bash
export BHRAG_ALLOW_PLAIN_SQLITE=1
pip install -e ".[dev]"
```

## Run

```bash
bhrag setup
bhrag serve
```

The API listens on `http://127.0.0.1:8765` by default.

## CLI

```bash
bhrag query "What did I read about vector search?"
bhrag timeline
bhrag stats
```

Protected commands prompt for the passphrase unless `--passphrase` is provided.

## Test

```bash
python -m pytest
```

The test suite uses fake embedders, rerankers, and answerers, so it does not download model weights.

## Configuration

Useful environment variables:

```bash
BHRAG_ALLOW_PLAIN_SQLITE=1
BHRAG_DATA_DIR=/path/to/data
BHRAG_CONFIG_DIR=/path/to/config
BHRAG_LOCAL_MODEL=phi3:mini
BHRAG_LOCAL_LLM_BACKEND=auto
BHRAG_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
BHRAG_RERANKER_MODEL=BAAI/bge-reranker-base
```

See the repository root README for extension setup and full project documentation.
