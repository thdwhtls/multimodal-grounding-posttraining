#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env_cn.sh"
LIMIT=${LIMIT:-100}
python -m scripts.prepare_refcoco_subset --config configs/default.yaml --limit "$LIMIT"