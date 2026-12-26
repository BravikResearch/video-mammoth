# Video Mammoth

A research project for investigating questions about a video using sampled images, supplied subtitles, instruction-guided embeddings, and a vision-language model.

The modular implementation now lives at the repository root. The legacy application has been removed.

## What it does

1. Inspect a video, sample frames, and read its optional SRT subtitles.
2. Organize saved evidence into fixed windows of at most 30 seconds. Clips reference complete overlapping subtitle cues without splitting their text or timestamps.
3. Embed every frame under each configured visual perspective and each unique referenced subtitle cue once.
4. Save `float32` vectors as memory-mapped `.npy` files with rebuildable per-channel FAISS HNSW/quantized sidecar indexes, then search them with one query embedding per search using two-stage retrieval (fast ANN shortlist + exact `float32` reranking).
5. Investigate a question: build an outline, plan searches, inspect original evidence, keep notes, search again, and review a proposed answer against its cited sources.

Preparation, indexing, retrieval, model servers, and the investigation coordinator are implemented. Live end-to-end investigations (preparation → memory-mapped/FAISS indexing → search → evidence inspection → review → completed outcome) have been verified across multiple local VLMs (`LiquidAI/LFM3-VL-2B`, `Qwen/Qwen3.5-2B`), and `llama.cpp` (`llama-server`) is supported interchangeably for quantized GGUF VLMs such as `Qwen3.5-4B`. Indexing performance tuning is deferred.

## Project layout

```text
packages/
  model-clients/       Typed requests and compatible HTTP model clients
  core/                Media, indexing, storage, retrieval, and investigation
model-servers/
  embedding/           Resident local embedding model and HTTP endpoint
  vlm/                 Resident local VLM and HTTP endpoint
config/
  models.toml          Client URLs, model IDs, capabilities, and timeouts
  servers.toml         Local model loading, inference, and processing settings
  embedding_prompts.toml
apps/
  api/                 Reserved for the application API
  cli/                 Reserved for the CLI
  web/                 Reserved for a web UI
tests/                 Reserved for maintained tests
data/                  Local source data; ignored by Git
memory/                Prepared evidence and embeddings; ignored by Git
```

The application API, CLI, web UI, and maintained test suite are not implemented yet. A Python caller currently connects the core functions.

## Setup

Use Python 3.13 or newer and UV. The local inference servers require a CUDA GPU; frame preparation also requires CUDA video decoding and `ffprobe` on the executable path.

Run commands from the repository root:

```bash
uv sync --all-packages --locked
```

Model weights are loaded by the separate server processes. Opening a model client creates HTTP connections; it does not load model weights.

## Start the local model servers

Run each required server in its own terminal at the repository root.

Embedding server (always used for both indexing and investigation):

```bash
uv run --package video-mammoth-embedding-server uvicorn video_mammoth_embedding_server.app:create_app --factory --host 127.0.0.1 --port 8001
```

VLM server on port `8002` — choose **either** `llama-server` (`llama.cpp`) **or** the built-in Hugging Face VLM server (they are interchangeable; run only one on port `8002` and select the matching profile in `config/models.toml`):

- **Option A — `llama-server` (`llama.cpp`, GGUF + `mmproj`, recommended for 4B+ quantized VLMs such as `Qwen3.5-4B-UD-Q4_K_XL`):**

  ```bash
  llama-server \
    -m ~/.local/share/models/Qwen3.5-4B-GGUF/Qwen3.5-4B-UD-Q4_K_XL.gguf \
    --mmproj ~/.local/share/models/Qwen3.5-4B-GGUF/mmproj-F16.gguf \
    --alias Qwen3.5-4B-UD-Q4_K_XL \
    --host 127.0.0.1 --port 8002 \
    -c 16384 -np 1 -ngl 99 -fa on \
    --image-min-tokens 256 --image-max-tokens 1024 \
    --jinja --reasoning on --reasoning-format deepseek --reasoning-budget 640 \
    --temp 0.6 --top-p 0.95 --top-k 20 --presence-penalty 1.5
  ```

- **Option B — Built-in Hugging Face VLM server (`video-mammoth-vlm-server`, configured in `config/servers.toml` for `Qwen/Qwen3.5-2B` or `LiquidAI/LFM3-VL-2B`):**

  ```bash
  uv run --package video-mammoth-vlm-server uvicorn video_mammoth_vlm_server.app:create_app --factory --host 127.0.0.1 --port 8002
  ```

Each server loads its model once at startup and reuses it across requests. `/health` on the Hugging Face servers reports the model and loaded settings; `llama-server` exposes `/health`, `/props`, `/v1/models`, and `/tokenize`.

Only the embedding server is needed for indexing. Investigation uses both servers. Restart a server after changing its settings.

The Hugging Face server configuration defaults to `config/servers.toml`. Set `VIDEO_MAMMOTH_SERVER_CONFIG` to use another file. Local client profiles in `config/models.toml` require no API keys; external profiles can name an environment variable through `api_key_env`.

## Core entry points

| Phase | Calls | Result |
| --- | --- | --- |
| Prepare | `probe_video()` → `prepare_video()` | Saved PNG images and a `PreparedEvidence` manifest containing frames, cues, and clip references. |
| Index | `load_embedding_prompts()` → `embed_prepared()` | A saved embedding collection with channel instructions, model metadata, memory-mapped `.npy` vectors, and FAISS sidecar indexes. |
| Reopen | `load_prepared()` → `open_embeddings()` | Validated source catalogs, memory-mapped vector access, and lazy FAISS index loading. |
| Search | `search_index()` | Ranked candidate clips with matching source IDs, timestamps, and scores. |
| Investigate | `investigate()` | A completed or incomplete outcome, with notebook events, evidence references, answer review, and saved result. |

Use `create_model_clients()` as an async context manager to provide the VLM and embedding clients to those operations. The caller supplies paths, question, budgets, and the appropriate token counter.

Local indexing state starts empty: previous indexes, prepared frames, cached outlines, and run/notebook output have been removed. Prepare and index a video to create a new collection under a caller-chosen directory such as `memory/<video>/prepared`. Source videos and subtitles remain local input files and are ignored by Git.

## Documentation

- [Architecture and system walkthrough](SYSTEM_WALKTHROUGH.md): the standalone reference for agents and contributors, including the package map, complete flow, data types, configuration, persistence, verification status, current limits, and a fictional example.

## Local artifacts and Git

Source media, prepared frames, vector collections, generated runs, model weights, environments, caches, and credentials are excluded by `.gitignore`. Keep the UV lockfile, source code, configuration templates, and documentation in Git. Images and JSON files used as application source are not globally ignored.

Saved preparation manifests record source-file paths and identities. Keep the original files unchanged, and move a prepared directory together with its frames and embedding collection. Notebook recovery does not currently implement full investigation resume.
