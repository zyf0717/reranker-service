from fastapi.testclient import TestClient

from reranker_service.app import create_app
from reranker_service.config import Settings
from reranker_service.schemas import RerankResult


class MockModel:
    def __init__(self):
        self.device = None
        self.use_fp16 = False
        self.loaded = False

    def load(self) -> None:
        self.device = "cpu"
        self.loaded = True

    def is_loaded(self) -> bool:
        return self.loaded

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_k: int,
        max_length: int,
        normalize: bool,
        return_documents: bool,
    ) -> list[RerankResult]:
        scores = [float(len(document)) for document in documents]
        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)[:top_k]
        return [
            RerankResult(
                index=index,
                score=score,
                text=documents[index] if return_documents else None,
            )
            for index, score in ranked
        ]


def make_client(max_documents: int = 10) -> TestClient:
    settings = Settings(_env_file=None, device="cpu", max_documents=max_documents, default_top_k=2)
    app = create_app(settings=settings, model=MockModel())
    return TestClient(app)


def test_health() -> None:
    with make_client() as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["loaded"] is True


def test_metadata() -> None:
    with make_client() as client:
        response = client.get("/metadata")

    assert response.status_code == 200
    data = response.json()
    assert data["device"] == "cpu"
    assert data["max_length"] == 1024
    assert data["use_fp16"] is False


def test_rerank() -> None:
    with make_client() as client:
        response = client.post(
            "/rerank",
            json={
                "query": "query",
                "documents": ["short", "much longer"],
                "top_k": 1,
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert data["count"] == 1
    assert data["results"][0]["index"] == 1


def test_invalid_payload_returns_422() -> None:
    with make_client() as client:
        response = client.post("/rerank", json={"query": "", "documents": ["doc"]})

    assert response.status_code == 422


def test_too_many_documents_rejected() -> None:
    with make_client(max_documents=1) as client:
        response = client.post(
            "/rerank",
            json={"query": "query", "documents": ["one", "two"], "top_k": 1},
        )

    assert response.status_code == 413
