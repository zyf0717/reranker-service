# Docker

Bare-metal Ubuntu with a ROCm PyTorch wheel is the primary deployment path. Docker is provided for reproducible packaging when `/dev/kfd` and `/dev/dri` can be passed through.

```bash
cd ~/repos/reranker-service
docker compose -f deploy/docker/compose.yaml up --build
```

Verify GPU visibility inside the image before relying on it:

```bash
docker compose -f deploy/docker/compose.yaml run --rm reranker python scripts/check_torch.py
```
