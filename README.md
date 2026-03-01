# Chest X-rays AI Interpreter

An AI-powered web application for pneumonia detection in chest X-rays. Uses deep learning to classify images, then generates **Grad-CAM** heatmaps and **UNet lung segmentation** visualizations to explain the model's reasoning.

Built with [Streamlit](https://streamlit.io/), deployed on [Google Cloud Run](https://cloud.run).

---

![Demo](assets/demo.png)

---

## Features

- **Pneumonia Detection** — CheXNet-based binary classifier with 0–1 confidence score
- **Grad-CAM Visualization** — Highlights which regions of the X-ray influenced the prediction
- **Lung Segmentation** — UNet model isolates lung tissue before classification to improve accuracy
- **Demo Patients** — 4 pre-loaded test X-rays with cached results for instant demo

---

## How It Works

```
Upload X-ray
    → Resize to 224×224 + Histogram Equalization
    → UNet: Lung Segmentation (256×256 mask)
    → CheXNet: Pneumonia Classification (150×150 input)
    → Grad-CAM: Heatmap from last conv layer
    → Display results
```

**Prediction thresholds:**

| Score | Interpretation |
|-------|---------------|
| > 0.8 | Confident pneumonia patient |
| 0.5 – 0.8 | Possible pneumonia patient |
| < 0.5 | Normal patient |

---

## Prerequisites

- Python 3.9
- Two pre-trained model files in the project root (included in this repo):
  - `chexnet_model.keras` — CheXNet pneumonia classifier (~30 MB)
  - `UNet_model.keras` — Lung segmentation model (~22 MB)

---

## Local Development

```bash
# Create and activate a conda environment
conda create -n xray_app python=3.9
conda activate xray_app

# Install dependencies
pip install -r requirements.txt

# Verify all packages are installed correctly
python check_dependencies.py

# Run the app (available at http://localhost:8501)
streamlit run streamlit_app.py
```

---

## Docker Testing

Test the full container locally before deploying to the cloud:

```bash
./test_deployment.sh
```

App will be available at `http://localhost:8080`.

---

## Deploy to Google Cloud Run

### How the deployment works

The deployment script packages the app as a Docker container and deploys it to **Google Cloud Run** — a fully managed serverless platform. You do not need to provision any servers.

```
Local code
    → gcloud builds submit   (Cloud Build builds Docker image → pushes to Container Registry)
    → gcloud run deploy      (Cloud Run pulls image → provisions HTTPS endpoint → handles scaling)
```

**Key files used during deployment:**

| File | Role |
|------|------|
| `Dockerfile` | Defines the container (Python 3.9-slim base) |
| `requirements-cloud.txt` | Slim dependency list used inside Docker (not `requirements.txt`) |
| `start.sh` | Container entrypoint — launches Streamlit on `$PORT` |
| `.dockerignore` | Excludes local-only files from the Docker build context |
| `.gcloudignore` | Excludes local-only files from the Cloud Build upload |

> `requirements.txt` is excluded from the Docker build via `.dockerignore`. The container uses `requirements-cloud.txt` instead, which uses flexible version ranges for faster installs.

### Deployment steps

```bash
# 1. Authenticate with Google Cloud (first time only)
gcloud auth login

# 2. Run the deployment script with your Google Cloud project ID
./deploy-to-cloud-run.sh YOUR_PROJECT_ID

# Get the live service URL
gcloud run services describe xray-interpreter --region us-west1 --format='value(status.url)'

# View logs if something goes wrong
gcloud logging read "resource.type=cloud_run_revision AND resource.labels.service_name=xray-interpreter" --limit 50
```

### Cloud Run configuration

| Setting | Value |
|---------|-------|
| Region | us-west1 |
| Memory | 2 GB |
| CPU | 1 |
| Startup timeout | 300 s (needed for model loading) |
| Concurrency | 80 requests |
| Access | Public (unauthenticated) |

### Troubleshooting

**Container fails to start within timeout**
- Model files (`chexnet_model.keras`, `UNet_model.keras`) must be present in the project root and not excluded by `.dockerignore` or `.gcloudignore`
- Run `python check_dependencies.py` locally to verify packages
- Increase `--timeout` in `deploy-to-cloud-run.sh` if needed

---

## Project Structure

```
├── streamlit_app.py          # Main application — ML inference + Streamlit UI
├── chexnet_model.keras       # Pre-trained CheXNet classifier
├── UNet_model.keras          # Pre-trained UNet segmentation model
├── patient_1–4.jpeg          # Demo X-ray images
├── cached_results/           # Pre-computed predictions + visualizations for demo patients
│   ├── pred_patient_N.json
│   ├── patient_N_gradcam.jpg
│   └── patient_N_seg.jpg
├── requirements.txt          # Full dependencies for local development
├── requirements-cloud.txt    # Minimal dependencies for Docker / Cloud Run
├── Dockerfile                # Container definition
├── start.sh                  # Docker entrypoint
├── deploy-to-cloud-run.sh    # Google Cloud Run deployment script
├── test_deployment.sh        # Local Docker testing script
└── check_dependencies.py     # Dependency verification utility
```
