#!/bin/bash

# Google Cloud Run Deployment Script for X-ray Interpreter
# Usage:
#   ./deploy-to-cloud-run.sh YOUR_PROJECT_ID
#   or: export GCLOUD_PROJECT_ID=your-project-id && ./deploy-to-cloud-run.sh

set -e

# Configuration
PROJECT_ID="${1:-${GCLOUD_PROJECT_ID:-}}"

if [ -z "$PROJECT_ID" ]; then
    echo "❌ Error: Google Cloud Project ID is required."
    echo ""
    echo "Usage:"
    echo "  ./deploy-to-cloud-run.sh YOUR_PROJECT_ID"
    echo "  or: export GCLOUD_PROJECT_ID=your-project-id && ./deploy-to-cloud-run.sh"
    exit 1
fi

SERVICE_NAME="xray-interpreter"
REGION="us-west1"
IMAGE_NAME="gcr.io/$PROJECT_ID/$SERVICE_NAME"

echo "🚀 Starting Cloud Run deployment..."
echo "   Project : $PROJECT_ID"
echo "   Service : $SERVICE_NAME"
echo "   Region  : $REGION"
echo ""

# Step 1: Set the project
echo "📋 Setting Google Cloud project..."
gcloud config set project "$PROJECT_ID"

# Step 2: Enable required APIs
echo "🔧 Enabling required Google Cloud APIs..."
gcloud services enable cloudbuild.googleapis.com
gcloud services enable run.googleapis.com
gcloud services enable containerregistry.googleapis.com

# Step 3: Build and push the Docker image via Cloud Build
echo "🏗️ Building and pushing Docker image..."
gcloud builds submit --tag "$IMAGE_NAME"

# Step 4: Deploy to Cloud Run
echo "🚀 Deploying to Cloud Run..."
gcloud run deploy "$SERVICE_NAME" \
    --image "$IMAGE_NAME" \
    --region "$REGION" \
    --platform managed \
    --allow-unauthenticated \
    --memory 2Gi \
    --cpu 1 \
    --port 8080 \
    --timeout 300s \
    --concurrency 80

echo ""
echo "✅ Deployment complete!"
echo ""
echo "🌐 Service URL:"
gcloud run services describe "$SERVICE_NAME" --region "$REGION" --format='value(status.url)'
echo ""
echo "📝 View logs:"
echo "   gcloud logging read \"resource.type=cloud_run_revision AND resource.labels.service_name=$SERVICE_NAME\" --project $PROJECT_ID --limit 50"
