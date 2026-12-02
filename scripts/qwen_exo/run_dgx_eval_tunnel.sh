#!/usr/bin/env bash
set -euo pipefail
: "${DGX_EVAL_SSH_HOST:?Set the verified js4090 SSH hostname}"
: "${DGX_EVAL_SSH_PORT:?Set the js4090 SSH port}"
: "${DGX_EVAL_SSH_KEY:?Set the dedicated forwarding-only SSH key path}"
: "${DGX_EVAL_KNOWN_HOSTS:?Set the pinned known_hosts path}"
: "${DGX_EVAL_SSH_USER:=root}"
: "${DGX_EVAL_LOCAL_PORT:=30080}"
: "${DGX_EVAL_GATEWAY_PORT:=30081}"
# Run under a service supervisor with restart-on-failure. Losing the tunnel
# must never restart or stop either model server.
exec ssh -NT \
  -o BatchMode=yes -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes \
  -o "UserKnownHostsFile=${DGX_EVAL_KNOWN_HOSTS}" \
  -o ExitOnForwardFailure=yes -o ConnectTimeout=15 \
  -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
  -i "${DGX_EVAL_SSH_KEY}" -p "${DGX_EVAL_SSH_PORT}" \
  -R "127.0.0.1:${DGX_EVAL_GATEWAY_PORT}:127.0.0.1:${DGX_EVAL_LOCAL_PORT}" \
  "${DGX_EVAL_SSH_USER}@${DGX_EVAL_SSH_HOST}"
