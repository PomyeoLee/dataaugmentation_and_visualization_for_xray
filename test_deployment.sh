#!/bin/bash
# Script to test the deployment locally before pushing to Cloud Run

set -e

echo "🧪 Testing X-ray Interpreter deployment locally..."

# Step 1: Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo "❌ Docker is not installed. Please install Docker first."
    exit 1
fi

echo "✅ Docker is installed."

# Step 2: Build the Docker image locally
echo "🏗️ Building Docker image locally..."
docker build -t xray-interpreter-test .

# Step 3: Run the Docker container locally
echo "🚀 Running Docker container locally..."
echo "This will map port 8080 from the container to port 8080 on your machine."
echo "Press Ctrl+C to stop the container when you're done testing."

# Run the container with the same environment variables as Cloud Run
docker run --rm -p 8080:8080 \
  -e PORT=8080 \
  -e STREAMLIT_SERVER_HEADLESS=true \
  -e STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
  -e STREAMLIT_SERVER_ENABLE_CORS=false \
  -e STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION=false \
  xray-interpreter-test

# Note: The script will not reach this point unless the docker run command exits
echo "✅ Local testing completed."
