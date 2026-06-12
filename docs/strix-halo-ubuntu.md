# Strix Halo Ubuntu

Bare-metal Ubuntu is the recommended first deployment target. Validate ROCm and PyTorch before debugging the service.

## Verify PyTorch/ROCm

Install the ROCm backend:

```bash
bash scripts/setup_env.sh --rocm
```

The script runs `uv sync --extra dev --extra rocm` and verifies torch. The `rocm` extra installs AMD ROCm 7.2.1 wheels for Ubuntu 24.04 / Python 3.12 into the `uv` project environment.

```bash
uv run --extra rocm python scripts/check_torch.py
```

Expected GPU path:

- `torch cuda api available: True`
- `device count` greater than zero
- a visible AMD device name

ROCm PyTorch exposes AMD GPUs through the `torch.cuda` API. Use `RERANKER_DEVICE=cuda:0` for an explicit GPU device, or `RERANKER_DEVICE=auto` to fall back to CPU when unavailable.

## Memory

`BAAI/bge-reranker-v2-m3` is a cross-encoder. Memory use scales with batch size, sequence length, and dtype. Start with `RERANKER_MAX_LENGTH=1024` and reduce request document count before increasing sequence length.

## Troubleshooting

`torch.cuda.is_available() == False`:

- Confirm the installed PyTorch wheel matches the ROCm runtime.
- Run `rocminfo` on the host.
- Reboot after driver/runtime changes.

Missing `/dev/kfd`:

- ROCm GPU compute device is unavailable.
- Fix host ROCm installation before trying Docker.

Permission denied on GPU devices:

- Add the service user to the required GPU/video/render groups.
- Re-login or restart the service after group changes.

Model download blocked:

- Pre-populate the Hugging Face cache on a networked host.
- Configure standard Hugging Face cache/env settings for the service user.

CPU fallback:

- `RERANKER_DEVICE=auto` falls back to CPU.
- fp16 is disabled automatically on CPU.
- CPU is useful for functional tests, not production latency.

For CPU-only deployment:

```bash
bash scripts/setup_env.sh --cpu
RERANKER_DEVICE=cpu uv run --extra cpu uvicorn reranker_service.app:app --host 0.0.0.0 --port 8010
```

## Docker Fallback

Use Docker only after host GPU visibility is proven. The compose file passes `/dev/kfd` and `/dev/dri`, but host driver/runtime compatibility still controls success.
