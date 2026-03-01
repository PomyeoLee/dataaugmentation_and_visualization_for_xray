# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A medical AI web application for chest X-ray interpretation. Detects pneumonia using two pre-trained Keras models, generates Grad-CAM visualizations for explainability, and applies UNet-based lung segmentation. Deployed via Docker on Google Cloud Run.

## Commands

### Local Development

```bash
# Run the Streamlit app (available at http://localhost:8501)
streamlit run streamlit_app.py

# Verify all required packages are installed
python check_dependencies.py

# Install dependencies
pip install -r requirements.txt
```

### Docker / Deployment

```bash
# Test locally with Docker (available at http://localhost:8080)
./test_deployment.sh

# Deploy to Google Cloud Run (pass your GCP project ID as an argument)
./deploy-to-cloud-run.sh YOUR_PROJECT_ID

# View Cloud Run logs after deployment
gcloud logging read "resource.type=cloud_run_revision AND resource.labels.service_name=xray-interpreter" --limit 50
```

## Architecture

### Entry Point

`streamlit_app.py` is the sole application file (~450 lines). All ML inference, visualization, and UI logic live here — there is no separate backend.

### ML Pipeline (in order)

1. **Preprocessing** (`loadDataGeneral`): Loads image, converts to grayscale if needed, resizes to 224×224, applies histogram equalization, normalizes pixel values.
2. **Segmentation** (`preprocess`): Runs `UNet_model.keras` to generate a binary lung mask; removes small regions and overlays the mask to isolate lung tissue.
3. **Classification** (`predict_from_image`): Passes preprocessed image through `chexnet_model.keras` (CheXNet architecture) and returns a 0–1 pneumonia probability.
4. **Explainability** (`display_aug_images`, `make_gradcam_heatmap`, `load_and_display_gradcam`): Computes Grad-CAM heatmap from the last convolutional layer of the inner `functional_2` sub-model and overlays it on the original image.

### Models

Both `.keras` model files must be present in the project root — the app will warn and fail to run without them:
- `chexnet_model.keras` (~30 MB) — binary pneumonia classifier
- `UNet_model.keras` (~22 MB) — lung segmentation

### Caching

`cached_results/` holds pre-computed predictions (`.json`) and visualizations (`.jpg`) for the four built-in test patients. `save_test_patient_data()` writes these; `load_cached_result()` reads them. This avoids re-running inference on every page load for demo patients.

### Prediction Thresholds

- Score > 0.8 → "Confident pneumonia patient"
- Score 0.5–0.8 → "Possible pneumonia patient"
- Score < 0.5 → "Normal patient"

### Deployment Configuration

- Base image: `python:3.9-slim`; port 8080
- `requirements-cloud.txt` (slim) is used inside Docker; `requirements.txt` (full) is for local dev — the Docker build excludes `requirements.txt` via `.dockerignore`
- Cloud Run: 2 GB RAM, 1 CPU, 300 s timeout (needed for model loading)
- `start.sh` is the Docker entrypoint
- `deploy-to-cloud-run.sh` accepts project ID as `$1` or `$GCLOUD_PROJECT_ID` env var
