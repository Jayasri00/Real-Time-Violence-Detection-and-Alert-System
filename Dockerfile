# Dockerfile for Hugging Face Spaces (Streamlit on port 7860, CPU-only PyTorch)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    HF_HOME=/tmp/huggingface

# System libraries required by OpenCV on slim Linux images
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install lean CPU-only PyTorch first to cut image size significantly
RUN pip install --upgrade pip && \
    pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy application code & assets (secrets and test uploads excluded via .dockerignore)
COPY . .

# Create writable runtime directories (Hugging Face Spaces runs as non-root UID 1000)
RUN mkdir -p data/models/videomae data/uploads data/snapshots data/history && \
    chmod -R 777 data /tmp

EXPOSE 7860

CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0"]
