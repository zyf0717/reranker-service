import sys
from types import SimpleNamespace

from reranker_service.config import Settings


def test_default_settings() -> None:
    settings = Settings(_env_file=None)

    assert settings.model_name == "BAAI/bge-reranker-v2-m3"
    assert settings.device == "auto"
    assert settings.max_length == 1024
    assert settings.max_documents == 200


def test_cpu_disables_fp16() -> None:
    settings = Settings(_env_file=None, device="cpu", use_fp16=True)

    assert settings.resolve_device() == "cpu"
    assert settings.effective_use_fp16() is False


def test_env_var_override(monkeypatch) -> None:
    monkeypatch.setenv("RERANKER_DEFAULT_TOP_K", "3")
    monkeypatch.setenv("RERANKER_MAX_DOCUMENTS", "7")

    settings = Settings(_env_file=None)

    assert settings.default_top_k == 3
    assert settings.max_documents == 7


def test_auto_prefers_cuda_when_available(monkeypatch) -> None:
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    settings = Settings(_env_file=None, device="auto")

    assert settings.resolve_device() == "cuda:0"
    assert settings.effective_use_fp16() is True
