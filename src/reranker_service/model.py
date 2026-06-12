from collections.abc import Sequence
from threading import Lock
from typing import Any

from reranker_service.config import Settings
from reranker_service.errors import ModelLoadError, ModelNotLoadedError, ScoringError
from reranker_service.schemas import RerankResult


class RerankerModel:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.model: Any | None = None
        self.device: str | None = None
        self.use_fp16: bool = False
        self._lock = Lock()

    def load(self) -> None:
        resolved_device = self.settings.resolve_device()
        use_fp16 = self.settings.effective_use_fp16(resolved_device)

        try:
            from FlagEmbedding import FlagReranker

            self.model = FlagReranker(
                self.settings.model_name,
                devices=[resolved_device],
                use_fp16=use_fp16,
            )
        except Exception as exc:  # pragma: no cover - depends on model/runtime environment
            raise ModelLoadError(f"failed to load reranker model: {exc}") from exc

        self.device = resolved_device
        self.use_fp16 = use_fp16

    def is_loaded(self) -> bool:
        return self.model is not None

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_k: int,
        max_length: int,
        normalize: bool,
        return_documents: bool,
    ) -> list[RerankResult]:
        if self.model is None:
            raise ModelNotLoadedError("reranker model is not loaded")

        pairs = [[query, document] for document in documents]
        try:
            with self._lock:
                scores = self.model.compute_score(
                    pairs,
                    max_length=max_length,
                    normalize=normalize,
                )
        except Exception as exc:  # pragma: no cover - model implementation dependent
            raise ScoringError(f"reranker scoring failed: {exc}") from exc

        score_values = _as_score_list(scores)
        if len(score_values) != len(documents):
            raise ScoringError(
                f"model returned {len(score_values)} scores for {len(documents)} documents"
            )

        ranked = sorted(
            enumerate(score_values),
            key=lambda item: item[1],
            reverse=True,
        )[:top_k]
        return [
            RerankResult(
                index=index,
                score=float(score),
                text=documents[index] if return_documents else None,
            )
            for index, score in ranked
        ]


def _as_score_list(scores: Any) -> list[float]:
    if hasattr(scores, "tolist"):
        scores = scores.tolist()
    if isinstance(scores, int | float):
        return [float(scores)]
    if isinstance(scores, Sequence) and not isinstance(scores, str | bytes):
        return [float(score) for score in scores]
    return [float(scores)]
