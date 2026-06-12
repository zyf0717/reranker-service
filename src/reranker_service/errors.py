class RerankerError(Exception):
    """Base service error."""


class ModelLoadError(RerankerError):
    """Raised when the reranker model cannot be loaded."""


class ModelNotLoadedError(RerankerError):
    """Raised when scoring is requested before the model is ready."""


class ScoringError(RerankerError):
    """Raised when model scoring fails."""
