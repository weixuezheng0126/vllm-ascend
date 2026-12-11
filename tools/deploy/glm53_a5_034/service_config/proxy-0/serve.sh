#!/bin/bash
# =============================================================================
# Proxy serve：vllm-ascend 自带 load_balance_proxy_server_example.py
# 入口 8152 → prefiller 127.0.0.1:8230 / decoder 127.0.0.1:8440（同机）
# =============================================================================
set -euo pipefail
container=glm53a5opt32-proxy
log_dir=/var/log/herd
mkdir -p "$log_dir"
log_file="$log_dir/${container}.log"
: > "$log_file"
echo "proxy log: $log_file"
exec > >(tee -a "$log_file") 2>&1
export HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export TRANSFORMERS_OFFLINE=1
export TMPDIR=/tmp
export VLLM_RPC_TIMEOUT=3600000
exec python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
--host 0.0.0.0 \
--port 8152 \
--prefiller-hosts 127.0.0.1 \
--prefiller-ports 8230 \
--decoder-hosts 127.0.0.1 \
--decoder-ports 8440
