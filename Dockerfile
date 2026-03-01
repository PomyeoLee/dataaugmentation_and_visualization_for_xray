FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libkrb5-dev \
    gcc \
    netcat-openbsd \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install dependencies first (for better caching)
COPY requirements-cloud.txt .
RUN pip install --no-cache-dir -r requirements-cloud.txt

# Verify key packages are installed
RUN pip list | grep streamlit && \
    pip list | grep tensorflow && \
    pip list | grep opencv-python-headless

# Copy the rest of the application
COPY . .

# Make ports available to the world outside this container
# Cloud Run will set PORT env var, default to 8080 if not set
ENV PORT=8080
EXPOSE ${PORT}

# Make the start script executable
RUN chmod +x start.sh

# Set environment variables for Streamlit
ENV STREAMLIT_SERVER_HEADLESS=true
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0
ENV STREAMLIT_SERVER_ENABLE_CORS=false
ENV STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION=false

# Run the application
CMD ["./start.sh"]
