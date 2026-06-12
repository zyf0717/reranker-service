# Reranker Service

Standalone FastAPI service for `BAAI/bge-reranker-v2-m3`.

It owns model loading, `(query, document)` scoring, result sorting, HTTP API, deployment examples, smoke tests, and basic benchmarks.

It does not own LLM serving, llama.cpp builds, vector storage, workflow orchestration, or prompt construction.

## Install

```bash
cd ~/repos/reranker-service
bash scripts/setup_env.sh
```

Do not install Python packages globally. Keep the environment local to this repo. The setup script defaults to CPU-only PyTorch.

## PyTorch Backend

Select the backend explicitly:

```bash
bash scripts/setup_env.sh          # CPU, default
bash scripts/setup_env.sh --rocm   # AMD ROCm 7.2.1, Ubuntu 24.04 / Python 3.12
bash scripts/setup_env.sh --cuda   # NVIDIA CUDA 13.0 PyTorch wheels
```

The `cpu`, `rocm`, and `cuda` extras are mutually exclusive. CPU and CUDA use PyTorch indexes; ROCm uses AMD ROCm wheels from `repo.radeon.com`.

Use `scripts/setup_env.sh` or pass one backend extra explicitly. Do not use raw `uv sync --extra dev` for runtime setup; PyPI's Linux torch wheel may include CUDA dependencies.

Verify:

```bash
uv run --extra cpu python scripts/check_torch.py
uv run --extra rocm python scripts/check_torch.py
uv run --extra cuda python scripts/check_torch.py
```

On ROCm, AMD GPUs are exposed through PyTorch's `torch.cuda` API, so the service device is still `cuda:0`. If no GPU is available, set `RERANKER_DEVICE=cpu`; fp16 is disabled automatically on CPU.

## Run

```bash
RERANKER_DEVICE=cpu uv run --extra cpu uvicorn reranker_service.app:app --host 0.0.0.0 --port 8010
RERANKER_DEVICE=auto uv run --extra rocm uvicorn reranker_service.app:app --host 0.0.0.0 --port 8010
RERANKER_DEVICE=auto uv run --extra cuda uvicorn reranker_service.app:app --host 0.0.0.0 --port 8010
```

Configuration is read from `RERANKER_` environment variables. Start from `.env.example`:

```bash
cp .env.example .env
```

`.env.example` defaults to the repo-local model symlink:

```bash
RERANKER_MODEL_NAME=models/BAAI--bge-reranker-v2-m3
```

Create that symlink after downloading the model to `~/models`:

```bash
uv run --extra rocm hf download BAAI/bge-reranker-v2-m3 \
  --local-dir ~/models/BAAI--bge-reranker-v2-m3
ln -sfn ~/models/BAAI--bge-reranker-v2-m3 models/BAAI--bge-reranker-v2-m3
```

For a fresh CPU-only setup without a local model download, set:

```bash
RERANKER_MODEL_NAME=BAAI/bge-reranker-v2-m3
RERANKER_DEVICE=cpu
RERANKER_USE_FP16=false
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
uv run --extra cpu python scripts/smoke_test.py --url http://localhost:8010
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
uv run --extra dev --extra cpu ruff check .
uv run --extra dev --extra cpu pytest
```

Run the real model e2e after downloading the model. It defaults to CPU unless `.env` or `E2E_BACKEND` indicates an installed ROCm/CUDA backend:

```bash
RUN_E2E_TESTS=1 uv run --extra dev --extra cpu pytest tests/test_e2e.py -s
E2E_BACKEND=rocm RUN_E2E_TESTS=1 uv run --extra dev --extra rocm pytest tests/test_e2e.py -s
```
