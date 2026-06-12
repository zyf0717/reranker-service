# Reranker Service

Standalone FastAPI service for `BAAI/bge-reranker-v2-m3`.

It owns model loading, `(query, document)` scoring, result sorting, HTTP API, deployment examples, smoke tests, and basic benchmarks.

It does not own LLM serving, llama.cpp builds, vector storage, workflow orchestration, or prompt construction.

## Install

```bash
cd ~/repos/reranker-service
uv sync --extra dev
```

Do not install Python packages globally. Keep the environment local to this repo.

## ROCm PyTorch

`torch` is intentionally not pinned in `pyproject.toml`; ROCm wheels are platform-specific. Install the PyTorch wheel that matches the host ROCm version before running on GPU. On ROCm, AMD GPUs are exposed through the `torch.cuda` API, so the service device is still `cuda:0`.

For Ubuntu 24.04 / Python 3.12 / ROCm 7.2.1:

```bash
bash scripts/install_rocm_torch.sh
```

The script runs `uv sync --extra dev --extra rocm` and verifies torch. The `rocm` extra pins AMD ROCm wheels from `repo.radeon.com`.

Verify:

```bash
uv run --extra rocm python scripts/check_torch.py
```

If `torch.cuda.is_available()` is false, the service falls back to CPU when `RERANKER_DEVICE=auto` and disables fp16.

## Run

```bash
uv run --extra rocm uvicorn reranker_service.app:app --host 0.0.0.0 --port 8010
```

Configuration is read from `RERANKER_` environment variables. Start from `.env.example`:

```bash
cp .env.example .env
```

## API

```bash
curl http://localhost:8010/health
curl http://localhost:8010/metadata
```

```bash
curl -X POST http://localhost:8010/rerank \
  -H 'content-type: application/json' \
  -d '{
    "query": "What is Strix Halo?",
    "documents": [
      "Strix Halo is AMD Ryzen AI Max hardware.",
      "Paris is the capital of France."
    ],
    "top_k": 2
  }'
```

Response results are sorted by descending raw score and preserve original document indexes.

## Smoke Test

With the server running:

```bash
uv run python scripts/smoke_test.py --url http://localhost:8010
```

## Control-Plane Usage

```python
import requests

response = requests.post(
    "http://localhost:8010/rerank",
    json={
        "query": query,
        "documents": candidate_passages,
        "top_k": 10,
        "max_length": 1024,
    },
    timeout=60,
)
ranked = response.json()["results"]
selected_passages = [candidate_passages[item["index"]] for item in ranked]
```

## systemd

```bash
sudo cp deploy/systemd/bge-reranker.service.example /etc/systemd/system/bge-reranker.service
sudo systemctl daemon-reload
sudo systemctl enable --now bge-reranker
```

The example uses `%i`. If not installing as an instance unit, replace `%i` with the literal username before installation.

## Docker

Docker examples are under `deploy/docker`. Bare-metal Ubuntu is the recommended first path for Strix Halo/ROCm because driver, group, and device pass-through issues are easier to isolate outside a container.

## Validation

```bash
uv run ruff check .
uv run pytest
```
