FROM node:22-bookworm-slim AS ui
WORKDIR /src
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY ui ui
COPY index.html tsconfig.json vite.config.js ./
RUN npm run build

FROM python:3.14-slim-trixie
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 SCREENING_DATA=/data OMP_THREAD_LIMIT=1 OTEL_SDK_DISABLED=true
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng && rm -rf /var/lib/apt/lists/*
COPY requirements.lock ./
RUN pip install --no-cache-dir -r requirements.lock
COPY screening screening
COPY samples samples
COPY --from=ui /src/dist dist
RUN useradd --create-home reviewer && mkdir -p /data && chown reviewer /data
USER reviewer
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=15s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready',timeout=12)"
CMD ["python","-m","uvicorn","screening.api:app","--host","0.0.0.0","--port","8000","--no-access-log"]
