#!/usr/bin/env bash
# Run this ON the EC2 instance. It installs Docker the first time, then pulls the image from ECR
# and (re)starts the app. The folder must contain docker-compose.yml and your .env file.
#
#   IMAGE=123456789012.dkr.ecr.us-east-1.amazonaws.com/deal-hunter:latest ./ec2-deploy.sh
set -euo pipefail

: "${IMAGE:?Set IMAGE to the ECR image, for example 123456789012.dkr.ecr.us-east-1.amazonaws.com/deal-hunter:latest}"
cd "$(dirname "$0")"
[ -f docker-compose.yml ] || { echo "docker-compose.yml not found next to this script" >&2; exit 1; }
[ -f .env ] || { echo ".env not found next to this script" >&2; exit 1; }

REGISTRY="${IMAGE%%/*}"
REGION="$(echo "$REGISTRY" | cut -d. -f4)"

if ! command -v docker >/dev/null 2>&1; then
  sudo dnf install -y docker
  sudo systemctl enable --now docker   # also starts Docker (and the app) again after a reboot
fi

if ! sudo docker compose version >/dev/null 2>&1; then
  sudo mkdir -p /usr/local/lib/docker/cli-plugins
  sudo curl -fsSL "https://github.com/docker/compose/releases/latest/download/docker-compose-linux-$(uname -m)" \
    -o /usr/local/lib/docker/cli-plugins/docker-compose
  sudo chmod +x /usr/local/lib/docker/cli-plugins/docker-compose
fi

chmod 600 .env
aws ecr get-login-password --region "$REGION" | sudo docker login --username AWS --password-stdin "$REGISTRY"

sudo env IMAGE="$IMAGE" docker compose pull
sudo env IMAGE="$IMAGE" docker compose up -d --no-build
sudo docker image prune -f >/dev/null

echo "Deal Hunter is starting. Health check:"
for _ in $(seq 1 20); do
  if curl -fsS http://127.0.0.1:8080/healthz; then echo; exit 0; fi
  sleep 3
done
echo "The app did not become healthy. Check: sudo docker compose logs app" >&2
exit 1
