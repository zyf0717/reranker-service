#!/usr/bin/env python
from __future__ import annotations

import argparse
import statistics
import time

import requests


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((len(ordered) - 1) * pct)))
    return ordered[index]


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark a running reranker-service")
    parser.add_argument("--url", default="http://localhost:8010")
    parser.add_argument("--documents", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-length", type=int, default=1024)
    args = parser.parse_args()

    documents = [
        f"Document {i}: Strix Halo, ROCm, reranking, retrieval, and local inference notes."
        for i in range(args.documents)
    ]
    payload = {
        "query": "How should I run a local reranker on Strix Halo?",
        "documents": documents,
        "top_k": min(args.top_k, args.documents),
        "max_length": args.max_length,
    }

    latencies: list[float] = []
    endpoint = f"{args.url.rstrip('/')}/rerank"
    for _ in range(args.iterations):
        start = time.perf_counter()
        response = requests.post(endpoint, json=payload, timeout=300)
        response.raise_for_status()
        latencies.append(time.perf_counter() - start)

    total_pairs = args.documents * args.iterations
    total_time = sum(latencies)
    print(f"iterations: {args.iterations}")
    print(f"documents/request: {args.documents}")
    print(f"p50 latency: {percentile(latencies, 0.50):.4f}s")
    print(f"p95 latency: {percentile(latencies, 0.95):.4f}s")
    print(f"average latency: {statistics.mean(latencies):.4f}s")
    print(f"documents/sec: {total_pairs / total_time:.2f}")
    print(f"pairs/sec: {total_pairs / total_time:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
