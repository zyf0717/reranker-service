# Operations

## Start

```bash
RERANKER_DEVICE=cpu uv run --extra cpu uvicorn reranker_service.app:app --host 0.0.0.0 --port 8010
RERANKER_DEVICE=auto uv run --extra rocm uvicorn reranker_service.app:app --host 0.0.0.0 --port 8010
RERANKER_DEVICE=auto uv run --extra cuda uvicorn reranker_service.app:app --host 0.0.0.0 --port 8010
```

## Stop

Terminate the foreground process or use systemd:

```bash
sudo systemctl stop bge-reranker
```

## Logs

Foreground logs go to stdout/stderr. systemd logs:

```bash
journalctl -u bge-reranker -f
```

## Cache

Model files are stored by Hugging Face/transformers cache settings for the service user. Do not commit caches or model weights.

## Update

```bash
git pull
bash scripts/setup_env.sh --cpu
sudo systemctl restart bge-reranker
```

Use `--rocm` or `--cuda` on hosts that should run a GPU backend. For PyTorch backend changes, update the matching optional dependency/source configuration in `pyproject.toml` and rerun `scripts/check_torch.py`.

Always select exactly one backend extra through `scripts/setup_env.sh` or `uv run --extra <backend>`. Raw `uv sync --extra dev` is not a runtime setup command.

## Rollback

```bash
git checkout <known-good-revision>
bash scripts/setup_env.sh --cpu
sudo systemctl restart bge-reranker
```

## Security

- Bind to localhost unless a trusted caller needs remote access.
- Put network auth/TLS at a reverse proxy if exposed beyond the host.
- Treat documents and queries as potentially sensitive logs; avoid payload logging in production.
