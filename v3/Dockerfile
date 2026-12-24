FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir numpy onnxruntime flask opencv-python-headless
COPY deploy deploy
COPY weights/model_v3.onnx weights/conformal.json weights/
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u;u.urlopen('http://127.0.0.1:8000/health')"
CMD ["python", "deploy/serve.py", "8000"]
