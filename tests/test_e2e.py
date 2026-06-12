import os
from pathlib import Path
from typing import Literal

import pytest
from fastapi.testclient import TestClient

from reranker_service.app import create_app
from reranker_service.config import Settings

pytestmark = pytest.mark.e2e

Backend = Literal["cpu", "rocm", "cuda"]


def test_real_model_rerank_end_to_end() -> None:
    if os.environ.get("RUN_E2E_TESTS") != "1":
        pytest.skip("set RUN_E2E_TESTS=1 to run real model e2e test")

    backend = _select_backend()
    model_path = _model_path()
    if not model_path.exists():
        pytest.skip(f"local model path does not exist: {model_path}")

    settings = Settings(
        _env_file=None,
        model_name=str(model_path),
        device="cpu" if backend == "cpu" else "auto",
        use_fp16=backend != "cpu",
        default_top_k=2,
        max_length=1024,
        max_documents=10,
        log_level="WARNING",
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        health = client.get("/health")
        ready = client.get("/ready")
        metadata = client.get("/metadata")
        rerank = client.post(
            "/rerank",
            json={
                "query": "Which passage explains Strix Halo hardware?",
                "documents": [
                    "Strix Halo is AMD's Ryzen AI Max APU platform with Radeon graphics.",
                    "Paris is the capital of France and a major European city.",
                    "BGE reranker is a cross-encoder model for reranking retrieved passages.",
                ],
                "top_k": 2,
            },
        )

    assert health.status_code == 200
    assert health.json()["loaded"] is True
    assert ready.status_code == 200
    assert metadata.status_code == 200
    assert metadata.json()["model"] == str(model_path)

    assert rerank.status_code == 200
    data = rerank.json()
    assert data["count"] == 2
    assert data["results"][0]["index"] == 0
    assert isinstance(data["results"][0]["score"], float)
    assert data["results"][0]["text"] == (
        "Strix Halo is AMD's Ryzen AI Max APU platform with Radeon graphics."
    )


def _model_path() -> Path:
    env_model = os.environ.get("RERANKER_MODEL_NAME") or _read_dotenv_value("RERANKER_MODEL_NAME")
    if env_model and env_model != "BAAI/bge-reranker-v2-m3":
        return Path(env_model).resolve()
    return Path("models/BAAI--bge-reranker-v2-m3").resolve()


def _select_backend() -> Backend:
    requested = (os.environ.get("E2E_BACKEND") or "").strip().lower()
    if requested in {"cpu", "rocm", "cuda"}:
        return _validate_backend(requested)
    if requested and requested != "auto":
        raise ValueError("E2E_BACKEND must be one of: auto, cpu, rocm, cuda")

    device_hint = (
        os.environ.get("RERANKER_DEVICE") or _read_dotenv_value("RERANKER_DEVICE") or "cpu"
    ).strip()
    if device_hint.startswith("cuda"):
        return _validate_backend("cuda")
    if device_hint == "auto":
        detected = _detect_installed_gpu_backend()
        if detected is not None:
            return detected
    return "cpu"


def _validate_backend(backend: str) -> Backend:
    if backend == "cpu":
        return "cpu"

    detected = _detect_installed_gpu_backend()
    if detected == backend:
        return backend
    pytest.skip(
        f"E2E_BACKEND={backend} requested but installed torch backend is {detected or 'cpu'}"
    )


def _detect_installed_gpu_backend() -> Backend | None:
    try:
        import torch
    except ImportError:
        return None

    if not torch.cuda.is_available():
        return None
    if getattr(torch.version, "hip", None):
        return "rocm"
    return "cuda"


def _read_dotenv_value(key: str) -> str | None:
    path = Path(".env")
    if not path.exists():
        return None

    prefix = f"{key}="
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or not stripped.startswith(prefix):
            continue
        return stripped[len(prefix) :].strip().strip("'\"")
    return None
