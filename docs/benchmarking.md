# Benchmarking

Benchmark against a running service:

```bash
uv run python scripts/benchmark.py --documents 50 --iterations 20 --top-k 10
```

Recommended cases:

- 10 documents
- 50 documents
- 100 documents
- 200 documents

Record:

- p50 latency
- p95 latency
- average latency
- documents/sec
- memory usage
- CPU vs GPU results

Keep `max_length=1024` as the baseline. Increase only when retrieval quality requires more context per candidate.
