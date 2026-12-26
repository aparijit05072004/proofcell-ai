#!/usr/bin/env bash
# One container, two processes: the API stays on localhost, only the dashboard is published.
set -euo pipefail

# Without a configured secret every start gets a new one, which signs out earlier sessions.
export PROOFCELL_API__JWT_SECRET="${PROOFCELL_API__JWT_SECRET:-$(python -c 'import secrets; print(secrets.token_urlsafe(48))')}"

if [[ -n "${DEMO_PASSWORD:-}" ]]; then
  for role in auditor reviewer; do
    PROOFCELL_NEW_PASSWORD="$DEMO_PASSWORD" proofcell user add "$role@demo.example" --role "$role"
  done
else
  echo "DEMO_PASSWORD is not set, so no demo accounts were created." >&2
fi

proofcell serve &
api=$!
trap 'kill "$api" 2>/dev/null || true' EXIT
for _ in $(seq 60); do
  curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1 && break
  sleep 1
done
proofcell ui --host 0.0.0.0 --port "${PORT:-7860}" &
wait -n  # if either process ends, the container ends and the platform restarts it
