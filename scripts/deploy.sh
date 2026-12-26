#!/usr/bin/env bash
# Deploy the public demo to Cloud Run. Safe to run again: it creates only what is missing.
# First: gcloud auth login, a project with billing, gcloud config set project. See docs/deploy.md.
#
#   bash scripts/deploy.sh          build and deploy
#   bash scripts/deploy.sh keys     store the keys in .env as new secret versions first
set -euo pipefail
cd "$(dirname "$0")/.."

# Git Bash on Windows: use the Windows launcher, and leave paths such as /counts alone.
if command -v cygpath >/dev/null; then
  export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'
  PATH="$PATH:$(cygpath "$LOCALAPPDATA")/Google/Cloud SDK/google-cloud-sdk/bin"
  gcloud() { gcloud.cmd "$@"; }
fi

REGION=asia-south1
SERVICE=grounded-voice
PROJECT=$(gcloud config get-value project 2>/dev/null | tr -d "\r")
[ -n "$PROJECT" ] || { echo "No project. Run: gcloud config set project YOUR_PROJECT"; exit 1; }
IMAGE="$REGION-docker.pkg.dev/$PROJECT/$SERVICE/demo:$(git rev-parse --short HEAD)"
RUNNER="$SERVICE-run@$PROJECT.iam.gserviceaccount.com"
BUILDER="$SERVICE-build@$PROJECT.iam.gserviceaccount.com"
BUCKET="$PROJECT-$SERVICE-counts"

have() { "$@" >/dev/null 2>&1; }

gcloud services enable run.googleapis.com cloudbuild.googleapis.com \
  artifactregistry.googleapis.com secretmanager.googleapis.com storage.googleapis.com

# Two accounts with only the access they need, not the project's all-powerful default one.
for account in run build; do
  have gcloud iam service-accounts describe "$SERVICE-$account@$PROJECT.iam.gserviceaccount.com" ||
    gcloud iam service-accounts create "$SERVICE-$account"
done
have gcloud artifacts repositories describe "$SERVICE" --location="$REGION" ||
  gcloud artifacts repositories create "$SERVICE" --location="$REGION" --repository-format=docker
gcloud artifacts repositories add-iam-policy-binding "$SERVICE" --location="$REGION" \
  --member="serviceAccount:$BUILDER" --role=roles/artifactregistry.writer >/dev/null
for role in roles/logging.logWriter roles/storage.objectViewer; do
  gcloud projects add-iam-policy-binding "$PROJECT" --condition=None \
    --member="serviceAccount:$BUILDER" --role="$role" >/dev/null
done

# The day's question counts live in a bucket, because the instance does not outlive a quiet hour.
have gcloud storage buckets describe "gs://$BUCKET" ||
  gcloud storage buckets create "gs://$BUCKET" --location="$REGION" \
    --uniform-bucket-level-access --public-access-prevention
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" \
  --member="serviceAccount:$RUNNER" --role=roles/storage.objectUser >/dev/null

# Keys go from .env to Secret Manager through a pipe, so they are never in a command line.
for name in GEMINI_API_KEY SARVAM_API_KEY; do
  have gcloud secrets describe "$name" ||
    { gcloud secrets create "$name" --replication-policy=automatic; new=1; }
  if [ "${1:-}" = keys ] || [ "${new:-}" = 1 ]; then
    sed -n "s/^$name=//p" .env | tail -n 1 | tr -d "\"'\r\n " |
      gcloud secrets versions add "$name" --data-file=-
  fi
  gcloud secrets add-iam-policy-binding "$name" \
    --member="serviceAccount:$RUNNER" --role=roles/secretmanager.secretAccessor >/dev/null
  new=
done

gcloud builds submit --region="$REGION" --config=cloudbuild.yaml --substitutions=_IMAGE="$IMAGE" \
  --service-account="projects/$PROJECT/serviceAccounts/$BUILDER"

gcloud run deploy "$SERVICE" --image="$IMAGE" --region="$REGION" --service-account="$RUNNER" \
  --allow-unauthenticated --min-instances=0 --max-instances=1 --concurrency=20 \
  --timeout=3600 --cpu=1 --memory=2Gi --cpu-boost --cpu-throttling \
  --execution-environment=gen2 \
  --add-volume="name=counts,type=cloud-storage,bucket=$BUCKET" \
  --add-volume-mount="volume=counts,mount-path=/counts" \
  --set-secrets="GEMINI_API_KEY=GEMINI_API_KEY:latest,SARVAM_API_KEY=SARVAM_API_KEY:latest" \
  --set-env-vars="GEMINI_MODEL=gemini-3.1-flash-lite,QUESTIONS_PER_VISITOR=30,QUESTIONS_PER_DAY=150,QUESTION_COUNTS_PATH=/counts/question-counts.json,IDLE_CLOSE_S=300"

gcloud run services describe "$SERVICE" --region="$REGION" --format="value(status.url)"
