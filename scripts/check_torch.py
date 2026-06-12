#!/usr/bin/env python
from __future__ import annotations


def main() -> int:
    try:
        import torch
    except ImportError:
        print("torch: not installed")
        return 1

    print(f"torch version: {torch.__version__}")
    print(f"hip version: {getattr(torch.version, 'hip', None)}")
    print(f"torch cuda api available: {torch.cuda.is_available()}")
    print(f"device count: {torch.cuda.device_count()}")
    if torch.cuda.is_available():
        current = torch.cuda.current_device()
        print(f"current device: {current}")
        print(f"device name: {torch.cuda.get_device_name(current)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
