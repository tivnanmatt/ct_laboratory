FROM python:3.12-slim
LABEL org.opencontainers.image.title="ct-replay" \
      org.opencontainers.image.description="Static CT scanner simulator: replays precomputed virtual CT studies and sends DICOM" \
      org.opencontainers.image.source="https://github.com/tivnanmatt/ct_laboratory"
RUN pip install --no-cache-dir fastapi==0.115.* "uvicorn[standard]==0.32.*" httpx==0.27.* pyyaml==6.*
WORKDIR /app
COPY app/ /app/
ENV CTR_DATA=/data ORTHANC_URL=http://orthanc:8042
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8080/api/status',timeout=4)"
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080"]
