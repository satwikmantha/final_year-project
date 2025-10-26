# Dockerfile for Spatial-Temporal Attack Forecasting Pipeline
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ ./src/
COPY config/ ./config/
COPY sql/ ./sql/
COPY main_pipeline.py .
COPY demo.py .

# Create artifacts directory
RUN mkdir -p artifacts

# Set environment variables
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# Expose port for Streamlit app (if needed)
EXPOSE 8501

# Default command
CMD ["python", "demo.py"]

