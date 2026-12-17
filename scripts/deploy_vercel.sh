#!/usr/bin/env bash
# Deploy the Next.js frontend to Vercel. Prereqs (once, by you): `pnpm add -g vercel`, `vercel login`.
#   API_URL=https://<user>-pulse-feed-api.hf.space ./scripts/deploy_vercel.sh
set -euo pipefail
: "${API_URL:?set API_URL to the deployed backend URL}"
cd "$(dirname "$0")/../frontend"
pnpm sync-reports  # bundle ../reports into the upload
vercel deploy --prod --yes --build-env NEXT_PUBLIC_API_URL="$API_URL" --env NEXT_PUBLIC_API_URL="$API_URL"
