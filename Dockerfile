# Use lightweight Python image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Copy requirements first (better caching)
COPY requirements.txt .

# Install dependencies
# Install CPU-only PyTorch first
RUN pip install --no-cache-dir torch==2.2.2+cpu torchvision==0.17.2+cpu --index-url https://download.pytorch.org/whl/cpu

# Then install remaining dependencies
RUN pip install --no-cache-dir -r requirements.txt --no-deps

# Copy entire project
COPY . .

# Expose API port
EXPOSE 8000

# Healthcheck (Docker will call /health)
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

# Run API
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]