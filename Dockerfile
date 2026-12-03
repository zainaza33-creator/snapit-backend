FROM python:3.10-slim

WORKDIR /app

# Install system dependencies needed for OpenCV and PyTorch
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Install Python requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the app
COPY . .

# Download the small SAM 2 model weights during the build
RUN mkdir -p checkpoints && \
    wget -q -P checkpoints/ https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt

# Run the app
CMD uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}