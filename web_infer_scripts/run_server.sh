#!/usr/bin/bash
set -euo pipefail

IP_ADDRESS_OF_SERVER="${IP_ADDRESS_OF_SERVER:-0.0.0.0}"
DOMAIN_NAME="${DOMAIN_NAME:-Task_Name}"
PROJECT_ROOT="${PROJECT_ROOT:-/path/to/FAWAM}"
CONFIG_PATH="${CONFIG_PATH:-/path/to/inference_config.yaml}"
WEIGHT_PATH="${WEIGHT_PATH:-/path/to/diffusion_pytorch_model.safetensors}"



python3 "$PROJECT_ROOT/web_infer_scripts/main_server.py"     -c "$CONFIG_PATH"     -w "$WEIGHT_PATH"     --denoise_step 5     --host "${IP_ADDRESS_OF_SERVER}"     --domain_name "${DOMAIN_NAME}"     --action_dim 8     --gripper_dim 0  --threshold 128
