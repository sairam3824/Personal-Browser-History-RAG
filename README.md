# Personal Browser History RAG

Personal Browser History RAG is a local-first browser memory system. It combines a Chrome-compatible extension with a FastAPI server so pages you read can be indexed, searched, summarized, and cited from your own machine.

The project is designed for private research workflows: the extension captures readable page text, the server stores and chunks it locally, retrieval combines lexical and embedding search, and answers are grounded with source links.

## Features

- Chrome/Brave/Arc Manifest V3 extension
- Local FastAPI server on `http://127.0.0.1:8765`
- Full-page text capture after a page has been open for more than 10 seconds
- Configurable pause toggle, incognito exclusion, and blocklist
- Local raw page storage with intended SQLCipher encryption support
- ChromaDB vector index for semantic retrieval
- BM25 plus dense retrieval with reranking
- Query answers with citations back to original pages
- Weekly timeline/topic view of browsing history
- CLI access through the `bhrag` command
- Optional Anthropic answer generation when explicitly enabled

## Project Structure

```text
.
├── extension/              # Chrome-compatible MV3 extension built with React + Vite
│   ├── public/             # manifest, background worker, content script, defaults
│   └── src/                # popup UI and API client
├── server/                 # FastAPI server and CLI package
│   ├── src/bhrag/          # application code
│   ├── tests/              # pytest suite
│   └── pyproject.toml      # Python package metadata
├── torun.txt               # quick run commands
├── LICENSE                 # MIT License
└── README.md               # project documentation
```

## Requirements

- Python 3.11 or newer
- Node.js and npm
- Chrome, Brave, Arc, or another Chromium browser that supports unpacked MV3 extensions
- Optional: `uv` for Python environment management
- Optional: Ollama with `phi3:mini` for local answer synthesis
- Optional: SQLCipher development libraries if installing `pysqlcipher3`

## Quick Start

For the shortest command-only version, see [`torun.txt`](torun.txt).

### 1. Install and run the server

Using `uv`:

```bash
cd server
uv venv
source .venv/bin/activate
uv pip install -e ".[dev,sqlcipher]"
bhrag setup
bhrag serve
```

Using standard `pip`:

```bash
cd server
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,sqlcipher]"
bhrag setup
bhrag serve
```

The API will listen at:

```text
http://127.0.0.1:8765
```

If SQLCipher is not available on your machine and you only want a local development run, you can allow plain SQLite:

```bash
export BHRAG_ALLOW_PLAIN_SQLITE=1
```

Then reinstall without the `sqlcipher` extra if needed:

```bash
pip install -e ".[dev]"
```

### 2. Build the browser extension

Open a second terminal:

```bash
cd extension
npm install
npm run build
```

### 3. Load the extension

1. Open `chrome://extensions` in Chrome, Brave, or Arc.
2. Enable Developer Mode.
3. Click `Load unpacked`.
4. Select the `extension/dist` folder.
5. Open the extension popup.
6. Enter the same passphrase you used with `bhrag setup`.
7. Click `Initialize encrypted store` if this is the first run.

## How It Works

1. The content script waits until a page has been open for more than 10 seconds.
2. It extracts readable text from the page DOM.
3. The background service worker checks pause state, incognito settings, and the blocklist.
4. Allowed pages are sent to `POST /ingest` on the local FastAPI server.
5. The server stores page metadata and text, chunks the content, embeds chunks, and updates the ChromaDB index.
6. Queries use hybrid retrieval, reranking, and answer synthesis.
7. Results include citations to the original pages.

## CLI Usage

Run these commands from the `server` directory with the virtual environment active:

```bash
bhrag setup
bhrag serve
bhrag query "What did I read about SQLCipher?"
bhrag timeline
bhrag stats
```

Each protected command prompts for your passphrase unless you provide `--passphrase`.

## API Endpoints

- `GET /health`
- `POST /setup`
- `POST /ingest`
- `POST /query`
- `GET /timeline`
- `GET /stats`
- `POST /wipe`

Protected endpoints expect the passphrase in this header:

```text
X-BHRAG-Passphrase: your-passphrase
```

## Local Answering

The default local answering path is intended for Ollama with Phi-3:

```bash
ollama pull phi3:mini
ollama serve
```

The server uses `http://127.0.0.1:11434` for Ollama by default.

Useful environment variables:

```bash
export BHRAG_LOCAL_MODEL=phi3:mini
export BHRAG_LOCAL_LLM_BACKEND=auto
export BHRAG_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
export BHRAG_RERANKER_MODEL=BAAI/bge-reranker-base
export BHRAG_DATA_DIR=/path/to/local/data
export BHRAG_CONFIG_DIR=/path/to/local/config
```

## Optional Anthropic Mode

Anthropic answering is disabled by default. To use it:

1. Open the extension popup settings.
2. Choose `Anthropic API` as the answering engine.
3. Enter your Anthropic API key.

Browsing data remains local unless you explicitly choose cloud answering. When enabled, answer synthesis and optional topic labels may be sent to Anthropic.

## Testing

```bash
cd server
source .venv/bin/activate
pytest
```

The tests use deterministic fake embedders and answerers, so they do not require model downloads.

## Security Notes

- The extension posts only to the local server URL configured for this app.
- Incognito indexing can be excluded and is intended to be excluded by default.
- A blocklist helps prevent collection from sensitive sites such as email, banking, payment, and password-manager pages.
- SQLCipher is the intended encrypted-at-rest storage option.
- Plain SQLite mode is available only for local development via `BHRAG_ALLOW_PLAIN_SQLITE=1`.
- The `Delete everything` action and `POST /wipe` endpoint remove local stored data and the vector index.

## Troubleshooting

### The popup says the server is offline

Make sure the server is running:

```bash
cd server
source .venv/bin/activate
bhrag serve
```

Then visit `http://127.0.0.1:8765/health`.

### Extension changes are not showing up

Rebuild and reload the unpacked extension:

```bash
cd extension
npm run build
```

Then open `chrome://extensions` and click reload on the extension card.

### SQLCipher install fails

Install system SQLCipher libraries for your OS, then reinstall the server package. For development only, you can use:

```bash
export BHRAG_ALLOW_PLAIN_SQLITE=1
pip install -e ".[dev]"
```

### Local answers are slow or unavailable

Make sure Ollama is running and the model is downloaded:

```bash
ollama pull phi3:mini
ollama serve
```

## License

This project is licensed under the MIT License. See [`LICENSE`](LICENSE) for details.
