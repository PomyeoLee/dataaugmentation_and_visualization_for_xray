#!/bin/bash
set -e

# Log startup information
echo "Starting Streamlit app..."
echo "Current directory: $(pwd)"
echo "Files in current directory: $(ls -la)"

# Start Streamlit
echo "Starting Streamlit on port ${PORT:-8080}..."
streamlit run streamlit_app.py --server.port=${PORT:-8080} --server.address=0.0.0.0
