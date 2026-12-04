#!/usr/bin/env bash
# Build the image and push it to Amazon ECR. Creates the repository the first time.
# Run from anywhere with AWS credentials configured:  ./deploy/push-to-ecr.sh
set -euo pipefail

REGION="${AWS_REGION:-us-east-1}"
REPO_NAME="${ECR_REPO:-deal-hunter}"
TAG="${IMAGE_TAG:-latest}"

ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
REGISTRY="${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com"
IMAGE="${REGISTRY}/${REPO_NAME}:${TAG}"

if ! aws ecr describe-repositories --repository-names "$REPO_NAME" --region "$REGION" >/dev/null 2>&1; then
  aws ecr create-repository --repository-name "$REPO_NAME" --region "$REGION" \
    --image-scanning-configuration scanOnPush=true >/dev/null
fi

aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "$REGISTRY"

# linux/amd64 matches x86 instances (t3, m6i). Use linux/arm64 for Graviton (t4g).
docker build --platform "${PLATFORM:-linux/amd64}" -t "$IMAGE" "$(dirname "$0")/.."
docker push "$IMAGE"

echo "Pushed $IMAGE"
