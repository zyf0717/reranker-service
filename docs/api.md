# API

Base URL defaults to `http://localhost:8010`.

## `GET /health`

Process health. Succeeds even when the model is not loaded.

```json
{
  "status": "ok",
  "model": "BAAI/bge-reranker-v2-m3",
  "device": "cuda:0",
  "loaded": true
}
```

## `GET /ready`

Readiness. Returns `503` until the model is loaded.

## `GET /metadata`

```json
{
  "model": "BAAI/bge-reranker-v2-m3",
  "device": "cuda:0",
  "max_length": 1024,
  "max_documents": 200,
  "default_top_k": 10,
  "use_fp16": true,
  "version": "0.1.0"
}
```

## `POST /rerank`

Request:

```json
{
  "query": "What is Strix Halo?",
  "documents": [
    "Strix Halo is AMD's Ryzen AI Max APU platform.",
    "Paris is the capital of France."
  ],
  "top_k": 2,
  "max_length": 1024,
  "normalize": false,
  "return_documents": true
}
```

Fields:

- `query`: non-empty string.
- `documents`: non-empty list of non-empty strings.
- `top_k`: optional integer from `1` to `len(documents)`.
- `max_length`: optional integer from `128` to `8192`; default `1024`.
- `normalize`: optional boolean; default `false`. Raw scores are recommended for ranking.
- `return_documents`: optional boolean; default `true`.

Response:

```json
{
  "model": "BAAI/bge-reranker-v2-m3",
  "query": "What is Strix Halo?",
  "top_k": 2,
  "count": 2,
  "results": [
    {
      "index": 0,
      "score": 8.12,
      "text": "Strix Halo is AMD's Ryzen AI Max APU platform."
    }
  ]
}
```

Errors:

- `422`: schema validation failure.
- `413`: document count exceeds `RERANKER_MAX_DOCUMENTS`.
- `503`: model not ready.
- `500`: model scoring failure.
