import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from reranker_service.app import create_app
from reranker_service.config import Settings

pytestmark = pytest.mark.e2e


def test_real_model_rerank_end_to_end() -> None:
    if os.environ.get("RUN_E2E_TESTS") != "1":
        pytest.skip("set RUN_E2E_TESTS=1 to run real model e2e test")

    model_path = Path("models/BAAI--bge-reranker-v2-m3").resolve()
    if not model_path.exists():
        pytest.skip(f"local model path does not exist: {model_path}")

    settings = Settings(
        _env_file=None,
        model_name=str(model_path),
        device="auto",
        use_fp16=True,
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
