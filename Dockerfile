# GPU image for training, reranking and benchmarking.
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/workspace/.cache/huggingface

# Python 3.11 (deadsnakes) and Java 21 (needed by Pyserini / Lucene)
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common git curl ca-certificates openjdk-21-jdk-headless \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-venv python3.11-dev \
    && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64

RUN python3.11 -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

WORKDIR /workspace

# Install dependencies first so this layer is cached between code changes
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip && pip install -e ".[dev,gpu]"

COPY configs ./configs
COPY scripts ./scripts

CMD ["python", "scripts/evaluate.py", "--help"]
