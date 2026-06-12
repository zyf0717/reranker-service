FROM rocm/pytorch:latest

WORKDIR /app

COPY pyproject.toml README.md /app/
COPY src /app/src

RUN pip install -U pip wheel setuptools
RUN pip install -e .

EXPOSE 8010

CMD ["uvicorn", "reranker_service.app:app", "--host", "0.0.0.0", "--port", "8010"]
