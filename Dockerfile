FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    FRAUDSHIELD_ARTIFACTS_DIR=/app/artifacts

WORKDIR /app

RUN addgroup --system appgroup \
    && adduser --system --ingroup appgroup appuser

COPY requirements-inference.txt .

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-inference.txt

COPY --chown=appuser:appgroup src/fraudshield ./src/fraudshield
COPY --chown=appuser:appgroup artifacts/provisional_model.joblib ./artifacts/provisional_model.joblib
COPY --chown=appuser:appgroup artifacts/threshold_metadata.json ./artifacts/threshold_metadata.json

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request, sys; r = urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3); sys.exit(0 if r.status == 200 else 1)"

CMD ["uvicorn", "fraudshield.api:app", "--host", "0.0.0.0", "--port", "8000"]
