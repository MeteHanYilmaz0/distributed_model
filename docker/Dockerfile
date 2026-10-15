# Linux image for running dmodel workers and the coordinator in containers (CPU PyTorch).
FROM python:3.13-slim

ARG TORCH_VERSION=2.14.1
RUN pip install --no-cache-dir "torch==${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/cpu

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e .
COPY examples ./examples

ENV PYTHONUNBUFFERED=1
