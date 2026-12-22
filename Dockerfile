FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

# The embedding model is fetched while building, so a container starts without a download and works offline.
RUN useradd --create-home app && chown app /app
USER app
RUN python -c "from cited.embed import embed_question; embed_question(['warm up'])"
COPY --chown=app data/sections.jsonl data/vectors.npz data/questions.jsonl ./data/

EXPOSE 8000
HEALTHCHECK --interval=30s --start-period=20s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["cited", "serve"]
