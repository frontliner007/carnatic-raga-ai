#!/usr/bin/env bash
set -euo pipefail

# One-command deployment for Carnatic Raga AI on Oracle Cloud Always Free (Ubuntu ARM64/AMD64)
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/frontliner007/carnatic-raga-ai/main/deploy_oracle.sh | bash
#   or with a custom domain:
#   bash deploy_oracle.sh raga.yourdomain.com

CUSTOM_DOMAIN="${1:-}"
REPO_URL="https://github.com/frontliner007/carnatic-raga-ai.git"
APP_DIR="$HOME/carnatic-raga-ai"

echo "==> [1/4] Installing Docker & Git if needed..."
if ! command -v docker >/dev/null 2>&1; then
  sudo apt-get update -y
  sudo apt-get install -y ca-certificates curl gnupg git
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER" || true
fi

echo "==> [2/4] Opening ports 80 and 443 in Ubuntu firewall (iptables)..."
if command -v iptables >/dev/null 2>&1; then
  sudo iptables -C INPUT -p tcp --dport 80 -j ACCEPT 2>/dev/null || sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
  sudo iptables -C INPUT -p tcp --dport 443 -j ACCEPT 2>/dev/null || sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
  if command -v netfilter-persistent >/dev/null 2>&1; then
    sudo netfilter-persistent save || true
  fi
fi

echo "==> [3/4] Fetching Carnatic Raga AI repository..."
if [ -d "$APP_DIR/.git" ]; then
  git -C "$APP_DIR" pull --ff-only
else
  git clone "$REPO_URL" "$APP_DIR"
fi
cd "$APP_DIR"

if [ -n "$CUSTOM_DOMAIN" ]; then
  DOMAIN="$CUSTOM_DOMAIN"
else
  PUBLIC_IP="$(curl -fsSL https://api.ipify.org)"
  DOMAIN="${PUBLIC_IP}.sslip.io"
fi

echo "DOMAIN=${DOMAIN}" > .env
echo "==> [4/4] Building and starting Carnatic Raga AI + Caddy HTTPS for https://${DOMAIN} ..."
sudo docker compose up -d --build

echo ""
echo "================================================================"
echo " Carnatic Raga AI is live at: https://${DOMAIN}"
echo " (Ensure ports 80 & 443 are allowed in your OCI VCN Security List)"
echo "================================================================"
