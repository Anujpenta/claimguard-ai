FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# Install dependencies before copying source, so code changes do not reinstall them.
COPY pyproject.toml ./
RUN python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']))" > /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt \
    && pip install --no-deps https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl

# The attachments volume inherits this directory's ownership when first created.
RUN useradd --create-home --uid 10001 claimguard \
    && install -d -o claimguard -g claimguard -m 700 /data/attachments


# Test tools only: Compose mounts the repository at /app.
FROM base AS test
RUN python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml', 'rb'))['project']['optional-dependencies']['dev']))" > /tmp/dev.txt \
    && pip install -r /tmp/dev.txt
ENV PYTHONPATH=/app/src
USER claimguard
CMD ["pytest", "-v", "-p", "no:cacheprovider"]


FROM base AS runtime
COPY src ./src
RUN pip install --no-deps .
# Policies, synthetic bills and recorded answers, so that the demo can load itself.
COPY fixtures ./fixtures
COPY scripts ./scripts
USER claimguard
EXPOSE 8000
CMD ["uvicorn", "--factory", "claimguard.api.main:create_app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
