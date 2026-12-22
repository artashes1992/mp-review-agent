# The demo page and the HTTP API on port 8000. /api/review needs GEMINI_API_KEY;
# the page, the catalog and /api/health work without it.
#
#   docker build -t mp-review-agent .
#   docker run -p 8000:8000 --env-file .env mp-review-agent
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .

RUN useradd --create-home --uid 10001 app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"]
CMD ["uvicorn", "mp_review_agent.api:app", "--host", "0.0.0.0", "--port", "8000"]
