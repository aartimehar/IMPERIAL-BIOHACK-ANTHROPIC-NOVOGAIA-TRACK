# PeakLift API (and a copy of the website), for any container host.
# Listens on $PORT (7860 unless the host sets it; Render sets its own).
#
#   docker build -t peaklift .
#   docker run -p 7860:7860 -e PEAKLIFT_ALLOWED_ORIGINS=https://your-site.vercel.app peaklift
#
# Only the files listed below are copied in; .dockerignore also excludes
# data/, cache/ and outputs/, so local data can never end up in an image.

FROM python:3.12-slim

# Tesseract is the OCR program; it can't come from uv.lock.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv==0.13.10

# Hugging Face runs containers as user 1000.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /home/app/peaklift && chown app:app /home/app/peaklift
WORKDIR /home/app/peaklift
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1

COPY --chown=app pyproject.toml uv.lock .python-version README.md LICENCE.md ./
COPY --chown=app src ./src

USER app
RUN uv sync --frozen --no-dev

# PEAKLIFT_ALLOWED_ORIGINS: set it to your Vercel address (Space settings ->
# Variables) so the website may call this API from the browser.
ENV HOST=0.0.0.0 PORT=7860
EXPOSE 7860
CMD ["uv", "run", "--frozen", "--no-sync", "peaklift"]
