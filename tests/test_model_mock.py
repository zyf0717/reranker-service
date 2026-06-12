from reranker_service.config import Settings
from reranker_service.model import RerankerModel


class FakeFlagReranker:
    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def compute_score(self, pairs, max_length: int, normalize: bool):
        self.calls.append(
            {
                "pairs": pairs,
                "max_length": max_length,
                "normalize": normalize,
            }
        )
        return self.scores


def test_rerank_sorts_and_preserves_indexes() -> None:
    model = RerankerModel(Settings(_env_file=None, device="cpu"))
    model.model = FakeFlagReranker([0.1, 2.5, -0.2])

    results = model.rerank(
        query="query",
        documents=["first", "second", "third"],
        top_k=2,
        max_length=1024,
        normalize=False,
        return_documents=True,
    )

    assert [result.index for result in results] == [1, 0]
    assert [result.text for result in results] == ["second", "first"]
    assert results[0].score == 2.5


def test_rerank_can_omit_documents() -> None:
    model = RerankerModel(Settings(_env_file=None, device="cpu"))
    model.model = FakeFlagReranker([1.0, 0.5])

    results = model.rerank(
        query="query",
        documents=["first", "second"],
        top_k=1,
        max_length=1024,
        normalize=False,
        return_documents=False,
    )

    assert len(results) == 1
    assert results[0].index == 0
    assert results[0].text is None


def test_single_score_scalar_supported() -> None:
    model = RerankerModel(Settings(_env_file=None, device="cpu"))
    model.model = FakeFlagReranker(3.5)

    results = model.rerank(
        query="query",
        documents=["only"],
        top_k=1,
        max_length=1024,
        normalize=True,
        return_documents=True,
    )

    assert results[0].score == 3.5
    assert model.model.calls[0]["normalize"] is True
