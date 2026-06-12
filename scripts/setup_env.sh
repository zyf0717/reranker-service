#!/usr/bin/env bash
set -euo pipefail

backend="cpu"
backend_flags=0

usage() {
  cat <<'EOF'
Usage: scripts/setup_env.sh [--cpu|--rocm|--cuda]

Default: --cpu

Examples:
  scripts/setup_env.sh
  scripts/setup_env.sh --rocm
  scripts/setup_env.sh --cuda
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu)
      backend="cpu"
      backend_flags=$((backend_flags + 1))
      ;;
    --rocm)
      backend="rocm"
      backend_flags=$((backend_flags + 1))
      ;;
    --cuda)
      backend="cuda"
      backend_flags=$((backend_flags + 1))
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

if [[ "$backend_flags" -gt 1 ]]; then
  echo "select only one backend: --cpu, --rocm, or --cuda" >&2
  exit 2
fi

uv sync --extra dev --extra "$backend"
uv run --extra "$backend" python scripts/check_torch.py
