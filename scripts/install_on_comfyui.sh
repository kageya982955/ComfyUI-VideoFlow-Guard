#!/usr/bin/env bash
set -euo pipefail

# One-command installer for Linux / Cloud GPU ComfyUI deployments.
# Usage: bash scripts/install_on_comfyui.sh /workspace/ComfyUI

COMFY_DIR="${1:-/workspace/ComfyUI}"
TARGET_DIR="${COMFY_DIR}/custom_nodes/ComfyUI-VideoFlow-Guard"
REPO_URL="https://github.com/kageya982955/ComfyUI-VideoFlow-Guard.git"

if [ ! -d "${COMFY_DIR}/custom_nodes" ]; then
  echo "[ERROR] ComfyUI custom_nodes directory not found at: ${COMFY_DIR}/custom_nodes"
  exit 1
fi

if [ -d "${TARGET_DIR}" ]; then
  echo "[INFO] Updating ComfyUI-VideoFlow-Guard..."
  git -C "${TARGET_DIR}" pull --ff-only
else
  echo "[INFO] Cloning ComfyUI-VideoFlow-Guard..."
  git clone "${REPO_URL}" "${TARGET_DIR}"
fi

echo "[OK] Zero extra pip packages needed! Restart ComfyUI to load VideoFlow Guard nodes."
