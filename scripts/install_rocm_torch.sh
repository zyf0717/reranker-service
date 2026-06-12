#!/usr/bin/env bash
set -euo pipefail

uv sync --extra dev --extra rocm
uv run --no-sync python scripts/check_torch.py
