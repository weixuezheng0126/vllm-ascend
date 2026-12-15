#!/bin/bash
# D: DP8 x TP1 / EP8; LM head TP1, O projection TP 1; physical NPU 8-15.
set -euo pipefail
container=glm53a5opt32-D
log_dir=/var/log/herd
mkdir -p "$log_dir"
log_file="$log_dir/${container}.log"
: > "$log_file"
echo "vllm log: $log_file"
exec > >(tee -a "$log_file") 2>&1
# Repository is mounted at /vllm-workspace/vllm-ascend; apply only MMC dependencies.
export ASCEND_LOCAL_COMM_RES='{"version":"1.3","net_instance_id":"glm53-sn-1p1d-d63","endpoint_list":[{"protocol":"roce","comm_id":"28.42.149.130","placement":"host"}]}'
# 容器只映射 /dev/davinci8-15：运行时把可访问设备按升序重编号为逻辑 0-7（逻辑 i = 物理 8+i，已实测）。
# 两个容器各自只映射自己在用的卡：设备集合与其他运行中容器重叠的容器会被运行时识别为 0 张卡（本机实测）。
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ASCEND_TRANSFER_TIMEOUT=10000
export HCCL_BUFFSIZE=1024
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_EXEC_TIMEOUT=1800
export HCCL_OP_EXPANSION_MODE=AIV
export HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export TMPDIR=/tmp
export TRANSFORMERS_OFFLINE=1
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export VLLM_RPC_TIMEOUT=3600000
# ---- pool-a5 MMC 两级缓存环境变量 ----
export MF_HYBM_RDMA_USE_HCOMM=1
export MF_HCOM_PREPOST_SIZE=64
export MF_HCOM_RQ_SIZE=1024
export MF_HCOM_SQ_SIZE=1024
export MF_HCOM_CQ_DEPTH=2048
export MF_HCOM_MAX_SLICE_SIZE=8388608
export KV_P2P=pool
export MMC_LOCAL_CONFIG_PATH=/opt/herd/bundle/config/mmc-local-63.conf
SITE=$(python3 -c "import site;print(site.getsitepackages()[0])")
export MEMCACHE_ROOT=$SITE
export LD_LIBRARY_PATH=${MEMCACHE_ROOT}/memcache_hybrid.libs:${MEMCACHE_ROOT}/memfabric_hybrid/lib:${MEMCACHE_ROOT}/mooncake:${LD_LIBRARY_PATH:-}
echo "GLM53_MOE_TRANSPORT=${GLM53_MOE_TRANSPORT:-allgather}"
profiler_args=()
if [[ -n ${GLM53_PROFILE_TAG:-} ]]; then
  [[ $GLM53_PROFILE_TAG =~ ^[a-zA-Z0-9_-]+$ ]]
  profiler_args=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/data/glm53-a5/profile/'"$GLM53_PROFILE_TAG"'","torch_profiler_with_stack":false,"ignore_frontend":true}')
fi
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export GLM53_PIN_MOE_ALLGATHER=1
export PYTHONPATH=/opt/herd/bundle/compat:${PYTHONPATH:-}
exec vllm serve /models/glm53 \
"${profiler_args[@]}" \
--additional-config '{"enable_fused_mc2":0,"enable_shared_expert_dp":true,"enable_flashcomm1":true,"recompute_scheduler_enable":true,"enable_cpu_binding":true,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"enable_static_kernel":true,"enable_super_kernel":false},"finegrained_tp_config":{"lmhead_tensor_parallel_size":1,"oproj_tensor_parallel_size":1,"embedding_tensor_parallel_size":1,"mlp_tensor_parallel_size":1}}' \
--async-scheduling \
--attention-config '{"indexer_kv_dtype": "fp8"}' \
--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[6,12,24,32,48,64]}' \
--data-parallel-size 8 \
--enable-auto-tool-choice \
--enable-chunked-prefill \
--enable-expert-parallel \
--enable-prefix-caching \
--gpu-memory-utilization 0.92 \
--host 0.0.0.0 \
--kv-cache-dtype fp8 \
--kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","engine_id":"0","kv_port":"32000","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"32000","kv_connector_extra_config":{"use_ascend_direct":true,"prefill":{"dp_size":1,"pp_size":2,"tp_size":1,"pp_layer_partition":"39,39"},"decode":{"dp_size":8,"pp_size":1,"tp_size":1,"pp_layer_partition":"78"}}},{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}]}}' \
--max-model-len 524288 \
--max-num-batched-tokens 256 \
--max-num-seqs 16 \
--port 8440 \
--quantization ascend \
--reasoning-parser glm47 \
--safetensors-load-strategy prefetch \
--seed 1024 \
--served-model-name glm \
--speculative-config '{"num_speculative_tokens":5,"method":"deepseek_mtp","enforce_eager":true}' \
--tensor-parallel-size 1 \
--tool-call-parser glm47 \
--trust-remote-code
