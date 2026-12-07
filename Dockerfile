FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# CPU-only torch wheel keeps the image small.
COPY requirements-deploy.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install numpy pandas pyarrow pillow pyyaml fastapi "uvicorn[standard]"

COPY . .

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/api/health')"

CMD ["uvicorn", "deploy.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
