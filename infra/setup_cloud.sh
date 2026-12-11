#!/usr/bin/env bash
# Idempotent GCP bootstrap for 100% cloud-only, low-cost Bhakti Agent deployment.
# Run once from Google Cloud Shell (nothing required on your laptop).
set -euo pipefail

PROJECT_ID="${GOOGLE_CLOUD_PROJECT:?Set GOOGLE_CLOUD_PROJECT}"
REGION="${GOOGLE_CLOUD_LOCATION:-us-central1}"
BUCKET="${PROJECT_ID}-bhakti-data"
REPO="bhakti-agent"

echo "==> Enabling required Google Cloud APIs on ${PROJECT_ID}..."
gcloud services enable \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  artifactregistry.googleapis.com \
  secretmanager.googleapis.com \
  cloudscheduler.googleapis.com \
  storage.googleapis.com \
  --project="${PROJECT_ID}"

echo "==> Creating Artifact Registry repository (${REPO})..."
gcloud artifacts repositories describe "${REPO}" \
  --location="${REGION}" --project="${PROJECT_ID}" >/dev/null 2>&1 || \
gcloud artifacts repositories create "${REPO}" \
  --repository-format=docker \
  --location="${REGION}" \
  --project="${PROJECT_ID}"

echo "==> Creating Always-Free US GCS bucket (gs://${BUCKET})..."
gcloud storage buckets describe "gs://${BUCKET}" --project="${PROJECT_ID}" >/dev/null 2>&1 || \
gcloud storage buckets create "gs://${BUCKET}" \
  --location="${REGION}" \
  --uniform-bucket-level-access \
  --project="${PROJECT_ID}"

echo "==> Ensuring Secret Manager entries exist..."
for SECRET in google-api-key bhakti-db-url qdrant-url qdrant-api-key; do
  gcloud secrets describe "${SECRET}" --project="${PROJECT_ID}" >/dev/null 2>&1 || \
  gcloud secrets create "${SECRET}" --replication-policy=automatic --project="${PROJECT_ID}"
done

echo "==> Done!"
echo "Next steps (in Cloud Shell):"
echo "  1. Populate secrets (never commit keys to git):"
echo "       printf '%s' 'YOUR_KEY' | gcloud secrets versions add google-api-key --data-file=-"
echo "       printf '%s' 'YOUR_NEON_OR_CLOUDSQL_URL' | gcloud secrets versions add bhakti-db-url --data-file=-"
echo "       printf '%s' 'https://YOUR-CLUSTER.cloud.qdrant.io' | gcloud secrets versions add qdrant-url --data-file=-"
echo "       printf '%s' 'YOUR_QDRANT_KEY' | gcloud secrets versions add qdrant-api-key --data-file=-"
echo "  2. Build & deploy ADK 2.0 Cloud Run Service + CPU Pipeline Job:"
echo "       gcloud builds submit --config cloudbuild.yaml ."
echo "  3. Build & deploy one-time L4 GPU ByT5-Sanskrit Job (<\$0.25):"
echo "       gcloud builds submit --config cloudbuild.gpu.yaml ."
echo "  4. Run Phase 1a ingestion & enrichment in the cloud (zero laptop usage):"
echo "       gcloud run jobs execute bhakti-pipeline --region=${REGION} --args=download --wait"
echo "       gcloud run jobs execute bhakti-pipeline --region=${REGION} --args=parse --wait"
echo "       gcloud run jobs execute bhakti-gpu-enrich --region=${REGION} --wait"
echo "       gcloud run jobs execute bhakti-pipeline --region=${REGION} --args=load-postgres --wait"
echo "  5. (Optional) Add 3-day Cloud Scheduler keep-alive so Qdrant Cloud Free Tier never suspends:"
echo "       gcloud scheduler jobs create http qdrant-keepalive --location=${REGION} \\"
echo "         --schedule='0 6 */3 * *' --uri=\"\${QDRANT_URL}/healthz\" --http-method=GET"
