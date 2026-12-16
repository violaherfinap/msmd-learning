FROM python:3.11-slim

ARG GIT_COMMIT=unknown
ARG GIT_COMMIT_DATE=

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MSMD_BUILD_COMMIT=${GIT_COMMIT} \
    MSMD_BUILD_DATE=${GIT_COMMIT_DATE}

WORKDIR /app

# CPU-only torch wheel keeps the image small. Installing requirements-deploy.txt
# afterwards reuses the already-installed CPU torch package.
COPY requirements-deploy.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2,<3" \
    && pip install -r requirements-deploy.txt

RUN useradd --create-home --uid 10001 appuser

# Copy only runtime artifacts: UI/API code, demo assets, best checkpoints, and
# the two comparison CSVs used by /api/metrics.
COPY --chown=appuser:appuser src ./src
COPY --chown=appuser:appuser scripts ./scripts
COPY --chown=appuser:appuser deploy ./deploy
COPY --chown=appuser:appuser training_outputs/checkpoints_full ./training_outputs/checkpoints_full
COPY --chown=appuser:appuser training_outputs/reports/experiments_full/comparison_task1.csv training_outputs/reports/experiments_full/comparison_task2_full.csv ./training_outputs/reports/experiments_full/

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/api/health')"

CMD ["uvicorn", "deploy.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
