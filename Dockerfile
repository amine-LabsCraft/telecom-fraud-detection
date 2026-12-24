FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    DATA_DIR=/app/var/data MODELS_DIR=/app/var/models REPORTS_DIR=/app/var/reports
WORKDIR /app

# CPU build of PyTorch: about ten times smaller than the default one.
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4,<3"
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install . \
    && useradd --create-home app \
    && mkdir -p var \
    && chown app var

USER app
EXPOSE 8000
CMD ["telecomguard", "serve", "--host", "0.0.0.0"]
