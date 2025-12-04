# Use Python 3.10 base image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Configure apt to use Chinese mirrors for faster downloads
RUN sed -i 's/deb.debian.org/mirrors.tuna.tsinghua.edu.cn/g' /etc/apt/sources.list.d/debian.sources && \
    sed -i 's/security.debian.org/mirrors.tuna.tsinghua.edu.cn/g' /etc/apt/sources.list.d/debian.sources

# Install system dependencies
# - libspeexdsp-dev: Required for Speex noise suppression
# - git: For potential git-based dependencies
# - build-essential: For compiling Python packages
# - libsndfile1: Audio file handling
# - vim: Text editor for editing files
# - nano: Alternative text editor
RUN apt-get update && apt-get install -y \
    libspeexdsp-dev \
    git \
    build-essential \
    libsndfile1 \
    vim \
    nano \
    && rm -rf /var/lib/apt/lists/*

# Copy project files
COPY . .

# Configure pip to use Chinese mirrors for faster downloads
RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple && \
    pip config set global.trusted-host pypi.tuna.tsinghua.edu.cn

# Install openwakeword with full dependencies for training
# The [full] extra includes all dependencies needed for training wake word models:
# - torch, torchaudio for deep learning
# - speechbrain for speech processing
# - audiomentations for data augmentation
# - tensorflow-cpu for model conversion
# - and other training utilities
RUN pip install --no-cache-dir -e .[full]

# Fix NumPy version compatibility issue
# Downgrade numpy to 1.x for compatibility with torchmetrics and other dependencies
RUN pip install --no-cache-dir "numpy<2"

# Create directories for models and data
RUN mkdir -p /app/models /app/data

# Set environment variables
ENV PYTHONUNBUFFERED=1

# Default command - can be overridden
CMD ["python", "-c", "import openwakeword; print('openWakeWord installed successfully with full dependencies')"]
