#!/usr/bin/env bash
# Starts the compose stack from the already built image and checks that it really answers.
set -euo pipefail
export PROOFCELL_API__JWT_SECRET="smoke-test-only-$(head -c 24 /dev/urandom | base64 | tr -d '/+=')"
mkdir -p data models logs && chmod 777 data logs
trap 'docker compose logs --tail 50; docker compose down -v' EXIT
docker compose up -d --no-build --wait --wait-timeout 180
curl -fsS http://127.0.0.1:8000/health
password="$(head -c 18 /dev/urandom | base64)"
docker compose exec -T -e PROOFCELL_NEW_PASSWORD="$password" api proofcell user add smoke@example.com --role auditor
token=$(curl -fsS http://127.0.0.1:8000/api/v1/auth/token --data-urlencode username=smoke@example.com \
  --data-urlencode "password=$password" | python3 -c 'import json,sys; print(json.load(sys.stdin)["access_token"])')
curl -fsS -H "Authorization: Bearer $token" http://127.0.0.1:8000/api/v1/audit
test "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/api/v1/audit)" = 401
curl -fsS http://127.0.0.1:8501/_stcore/health
echo; echo "smoke test passed"
