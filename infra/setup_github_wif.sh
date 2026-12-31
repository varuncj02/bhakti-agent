#!/usr/bin/env bash
# One-time idempotent setup for keyless GitHub Actions -> GCP OIDC Workload Identity Federation.
# Zero static JSON keys, $0/mo extra cost, scoped strictly to your GitHub repo.
#
# Run once from Google Cloud Shell:
#   bash infra/setup_github_wif.sh
set -euo pipefail

PROJECT_ID="${GOOGLE_CLOUD_PROJECT:-$(gcloud config get-value project 2>/dev/null || true)}"
if [[ -z "${PROJECT_ID}" ]]; then
  echo "ERROR: Set GOOGLE_CLOUD_PROJECT or run 'gcloud config set project <PROJECT_ID>'." >&2
  exit 1
fi

REGION="${GOOGLE_CLOUD_LOCATION:-us-central1}"
GITHUB_REPO="${GITHUB_REPO:-varuncj02/bhakti-agent}"
POOL_ID="github-pool"
PROVIDER_ID="github-provider"
SA_NAME="github-actions-deployer"
SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
PROJECT_NUMBER="$(gcloud projects describe "${PROJECT_ID}" --format='value(projectNumber)')"

echo "==> Configuring keyless OIDC bridge for ${GITHUB_REPO} -> ${PROJECT_ID} (${PROJECT_NUMBER})..."

gcloud services enable \
  iam.googleapis.com \
  iamcredentials.googleapis.com \
  sts.googleapis.com \
  --project="${PROJECT_ID}"

echo "==> Creating Workload Identity Pool (${POOL_ID})..."
gcloud iam workload-identity-pools describe "${POOL_ID}" \
  --location="global" --project="${PROJECT_ID}" >/dev/null 2>&1 || \
gcloud iam workload-identity-pools create "${POOL_ID}" \
  --location="global" \
  --display-name="GitHub Actions Pool" \
  --project="${PROJECT_ID}"

echo "==> Creating GitHub OIDC Provider (${PROVIDER_ID}) locked to ${GITHUB_REPO}..."
gcloud iam workload-identity-pools providers describe "${PROVIDER_ID}" \
  --location="global" --workload-identity-pool="${POOL_ID}" --project="${PROJECT_ID}" >/dev/null 2>&1 || \
gcloud iam workload-identity-pools providers create-oidc "${PROVIDER_ID}" \
  --location="global" \
  --workload-identity-pool="${POOL_ID}" \
  --display-name="GitHub Actions OIDC" \
  --issuer-uri="https://token.actions.githubusercontent.com" \
  --attribute-mapping="google.subject=assertion.sub,attribute.actor=assertion.actor,attribute.repository=assertion.repository,attribute.ref=assertion.ref" \
  --attribute-condition="assertion.repository=='${GITHUB_REPO}'" \
  --project="${PROJECT_ID}"

echo "==> Creating least-privilege service account (${SA_EMAIL})..."
if ! gcloud iam service-accounts describe "${SA_EMAIL}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
  gcloud iam service-accounts create "${SA_NAME}" \
    --display-name="GitHub Actions CI/CD Deployer (Bhakti Agent)" \
    --project="${PROJECT_ID}"
  echo "Waiting 10s for new service account IAM propagation..."
  sleep 10
fi

echo "==> Granting scoped IAM roles to ${SA_EMAIL}..."
for ROLE in \
  roles/cloudbuild.builds.editor \
  roles/run.developer \
  roles/run.invoker \
  roles/logging.viewer \
  roles/storage.admin \
  roles/iam.serviceAccountUser \
  roles/serviceusage.serviceUsageConsumer
do
  gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
    --member="serviceAccount:${SA_EMAIL}" \
    --role="${ROLE}" \
    --condition=None >/dev/null
done

echo "==> Binding Workload Identity User strictly to repo ${GITHUB_REPO}..."
gcloud iam service-accounts add-iam-policy-binding "${SA_EMAIL}" \
  --project="${PROJECT_ID}" \
  --role="roles/iam.workloadIdentityUser" \
  --member="principalSet://iam.googleapis.com/projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL_ID}/attribute.repository/${GITHUB_REPO}" >/dev/null

echo "==> Allowing ${SA_EMAIL} to read google-api-key for optional LLM-as-a-Judge eval runs..."
gcloud secrets add-iam-policy-binding google-api-key \
  --project="${PROJECT_ID}" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/secretmanager.secretAccessor" >/dev/null || true

WIF_PROVIDER="projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL_ID}/providers/${PROVIDER_ID}"

echo ""
echo "================================================================================"
echo "SUCCESS! Keyless OIDC bridge is active on GCP."
echo "================================================================================"
echo "GitHub Repository Variables (non-secret identifiers):"
echo "  GCP_PROJECT_ID          = ${PROJECT_ID}"
echo "  GCP_REGION              = ${REGION}"
echo "  GCP_WIF_PROVIDER        = ${WIF_PROVIDER}"
echo "  GCP_WIF_SERVICE_ACCOUNT = ${SA_EMAIL}"
echo ""
echo "If you have gh CLI authenticated, you can set them directly with:"
echo "  gh variable set GCP_PROJECT_ID --repo ${GITHUB_REPO} --body '${PROJECT_ID}'"
echo "  gh variable set GCP_REGION --repo ${GITHUB_REPO} --body '${REGION}'"
echo "  gh variable set GCP_WIF_PROVIDER --repo ${GITHUB_REPO} --body '${WIF_PROVIDER}'"
echo "  gh variable set GCP_WIF_SERVICE_ACCOUNT --repo ${GITHUB_REPO} --body '${SA_EMAIL}'"
echo "================================================================================"
