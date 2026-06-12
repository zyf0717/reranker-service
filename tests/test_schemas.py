import pytest
from pydantic import ValidationError

from reranker_service.schemas import RerankRequest


def test_valid_request() -> None:
    request = RerankRequest(
        query="What is Strix Halo?",
        documents=["AMD APU platform", "Unrelated text"],
        top_k=1,
    )

    assert request.query == "What is Strix Halo?"
    assert request.documents == ["AMD APU platform", "Unrelated text"]
    assert request.top_k == 1


def test_empty_query_rejected() -> None:
    with pytest.raises(ValidationError):
        RerankRequest(query="  ", documents=["doc"])


def test_empty_documents_rejected() -> None:
    with pytest.raises(ValidationError):
        RerankRequest(query="query", documents=[])


def test_empty_document_rejected() -> None:
    with pytest.raises(ValidationError):
        RerankRequest(query="query", documents=["doc", "  "])


def test_invalid_top_k_rejected() -> None:
    with pytest.raises(ValidationError):
        RerankRequest(query="query", documents=["doc"], top_k=2)


def test_invalid_max_length_rejected() -> None:
    with pytest.raises(ValidationError):
        RerankRequest(query="query", documents=["doc"], max_length=64)
