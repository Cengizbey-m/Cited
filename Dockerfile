FROM python:3.15-slim

RUN pip install --no-cache-dir uv==0.13.17
RUN useradd --create-home app && mkdir /app && chown app /app
USER app
WORKDIR /app

# The locked packages first: they change less often than the code, so most builds reuse this layer.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-cache --no-install-project
COPY src ./src
RUN uv sync --frozen --no-cache --no-editable
ENV PATH=/app/.venv/bin:$PATH

# The embedding model is fetched while building, so a container starts without a download and works offline.
ENV FASTEMBED_CACHE_PATH=/app/models
RUN python -c "from cited.embed import embed_question; embed_question(['warm up'])"
ENV HF_HUB_OFFLINE=1
COPY data/sections.jsonl data/vectors.npz data/questions.jsonl ./data/

EXPOSE 8000
HEALTHCHECK --interval=30s --start-period=20s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["cited", "serve"]
