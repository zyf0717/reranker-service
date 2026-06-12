#!/usr/bin/env python
from __future__ import annotations

import argparse

import requests


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke test a running reranker-service")
    parser.add_argument("--url", default="http://localhost:8010")
    parser.add_argument("--top-k", type=int, default=2)
    args = parser.parse_args()

    payload = {
        "query": "What is Strix Halo?",
        "documents": [
            "Strix Halo is AMD's Ryzen AI Max APU platform.",
            "BGE reranker is a cross-encoder model for reranking search results.",
            "Paris is the capital of France.",
        ],
        "top_k": args.top_k,
    }

    health = requests.get(f"{args.url.rstrip('/')}/health", timeout=10)
    health.raise_for_status()

    response = requests.post(f"{args.url.rstrip('/')}/rerank", json=payload, timeout=60)
    response.raise_for_status()
    data = response.json()
    top = data["results"][0]

    print("status: ok")
    print(f"top result index: {top['index']}")
    print(f"top score: {top['score']}")
    return 0 if top["index"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
