# Operations

## Start

```bash
uv run uvicorn reranker_service.app:app --host 0.0.0.0 --port 8010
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
bash scripts/install_rocm_torch.sh
sudo systemctl restart bge-reranker
```

For ROCm PyTorch changes, update the `rocm` optional dependencies in `pyproject.toml` and rerun `scripts/check_torch.py`.

## Rollback

```bash
git checkout <known-good-revision>
uv sync --extra dev
sudo systemctl restart bge-reranker
```

## Security

- Bind to localhost unless a trusted caller needs remote access.
- Put network auth/TLS at a reverse proxy if exposed beyond the host.
- Treat documents and queries as potentially sensitive logs; avoid payload logging in production.
