# GLM-5.3 W4A4 on a single A5 node

This branch integrates the GLM-5.3 patches previously applied over the
`v0.32.0rc1-a5` image. The branch also retains the subsequent upstream fixes.
Install this checkout using the project's normal build procedure. Remove the
legacy startup steps that copy `ep-dsacp-topk`, `MegaMoe`, and `extra-patches`
over `vllm_ascend`; otherwise those old files overwrite the integrated code.

The deployment uses two containers with disjoint sets of eight physical NPUs.
Each container exposes its devices as logical devices 0–7. The Prefill process
uses PP2 × TP1 × PCP4 with a 39/39 layer split. Decode uses DP2 × TP4, EP8,
and PP1. Both use FP8 KV and indexer KV caches. The service context limit is
524,288 tokens.

## Integrated fixes

| Component | Behavior |
| --- | --- |
| Pipeline transport | DSA context parallelism keeps rank-local Top-K indices on the corresponding PP/TP rank. Hidden states and residuals retain their existing transport policy. Both send and receive honor the same override. |
| MoE communication | `additional_config.moe_comm_method` accepts `auto`, `allgather`, or `alltoall`. `auto` retains hardware-based selection. Explicit selection also covers startup profiling and decode batches. Single-rank and non-EP execution remain AllGather; MoE LoRA retains AllToAll. |
| Domain transport | `enable_glm53_ep8_transport` and `enable_glm53_ep16_transport` enable the GLM-specific four-rank domain dispatcher. They are mutually exclusive and default to `false`. |
| DP coordination | Domain transport disables the optimization that skips DP coordination, so ranks agree on padded batch sizes and collective selection. |

Explicit communication selection requires `enable_fused_mc2=0`. An explicit
AllGather configuration with LoRA is rejected during configuration validation.
The domain modes require Ascend 950PR, `GlmMoeDsaForCausalLM`, PP1, linear
expert placement, non-fused MC2, `moe_comm_method=auto`, and no LoRA.
EP8 additionally requires TP4 × DP2, PCP1, and a KV-consumer Decode process.
EP16 permits TP1 × DP16 or TP4 × DP4. The EP ranks must match the contiguous
single-node global group.

EP8 supports up to 96 input rows per TP rank. Larger batches or an unsupported
draft-model quantization select AllGather before domain dispatch. The dispatcher
checks the explicit `W4A4MXFP` quantization type, BF16 activations, aligned hidden width, expert counts,
and Top-K limits before communicating. Other unsupported EP8 inputs fail rather
than silently entering a different collective on one rank.

## Deployment settings

Continue using the existing per-node network configuration and memory-pool
configuration. The merged source does not provide network addresses, service
credentials, or the external pool binaries.

The tested external versions are:

- CANN 9.2.1 and `torch_npu` 2.10.0.post7.
- Mooncake 0.3.13.
- MemFabric `release/1.3`, commit
  `679968907970a78fa43337a6232de0bb62683c48`.
- MemCache `v1.3.1`, commit
  `9922c255e915f0af42545ee8056878abb49ac7c5`.

Prefill must enable `--enable-prompt-tokens-details`, so the PD proxy can return
its cache usage. This changes reporting; it does not create a new cache hit.
Use a fresh Mooncake producer `engine_id` on each Prefill process startup to
avoid reusing the previous process's connection metadata.

The following commands show the parallel and communication settings. First
configure the existing MMC/network environment and set `P_KV_CONFIG` and
`D_KV_CONFIG` to the matching `MultiConnector` JSON values for
`MooncakeConnectorV2` and `AscendStoreConnector`. Their topology is Prefill
DP1/PP2/TP1 and Decode DP2/PP1/TP4; use different KV ports on the same node.

Prefill:

```bash
export MODEL_PATH=/models/glm53
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_PP_LAYER_PARTITION=39,39
export PREFILL_ENGINE_ID=$(cat /proc/sys/kernel/random/uuid)
# Put PREFILL_ENGINE_ID in P_KV_CONFIG's producer engine_id.
vllm serve "$MODEL_PATH" \
  --data-parallel-size 1 --pipeline-parallel-size 2 \
  --tensor-parallel-size 1 --prefill-context-parallel-size 4 \
  --enable-expert-parallel --enable-prefix-caching \
  --enable-prompt-tokens-details --enable-chunked-prefill \
  --kv-cache-dtype fp8 --attention-config '{"indexer_kv_dtype":"fp8"}' \
  --kv-transfer-config "$P_KV_CONFIG" \
  --additional-config '{"enable_fused_mc2":0,"moe_comm_method":"allgather","enable_flashcomm1":true,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true,"recompute_scheduler_enable":true}' \
  --speculative-config '{"num_speculative_tokens":1,"method":"deepseek_mtp","enforce_eager":true}' \
  --quantization ascend --enforce-eager --async-scheduling \
  --max-model-len 524288 --max-num-batched-tokens 8192 --max-num-seqs 32 \
  --gpu-memory-utilization 0.92 --served-model-name glm --port 8230 \
  --reasoning-parser glm47 --tool-call-parser glm47 \
  --enable-auto-tool-choice --trust-remote-code
```

Decode, using the measured AllGather configuration:

```bash
export MODEL_PATH=/models/glm53
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_USE_V2_MODEL_RUNNER=0
vllm serve "$MODEL_PATH" \
  --data-parallel-size 2 --tensor-parallel-size 4 \
  --enable-expert-parallel --enable-prefix-caching --enable-chunked-prefill \
  --kv-cache-dtype fp8 --attention-config '{"indexer_kv_dtype":"fp8"}' \
  --kv-transfer-config "$D_KV_CONFIG" \
  --additional-config '{"enable_fused_mc2":0,"moe_comm_method":"allgather","enable_flashcomm1":true,"multistream_overlap_shared_expert":false,"recompute_scheduler_enable":true}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[6,12,24,48,72,96]}' \
  --speculative-config '{"num_speculative_tokens":5,"method":"deepseek_mtp","enforce_eager":true}' \
  --quantization ascend --async-scheduling \
  --max-model-len 524288 --max-num-batched-tokens 256 --max-num-seqs 16 \
  --gpu-memory-utilization 0.92 --served-model-name glm --port 8440 \
  --reasoning-parser glm47 --tool-call-parser glm47 \
  --enable-auto-tool-choice --trust-remote-code
```

To test EP8 domain transport, change Decode's additional configuration to
`"enable_glm53_ep8_transport":true,"moe_comm_method":"auto"` while keeping
`"enable_fused_mc2":0`. Do not enable EP16 on this eight-device Decode container.
AllGather remains the measured deployment configuration; the historical EP8
experiment was slower at C8 and C16.

## Validation boundaries

The historical image-plus-patch deployment completed 315 requests with
131,072 input tokens, 1,024 output tokens, an approximately 90% common prefix,
and C1/C2/C4/C8/C16/C32, with five times concurrency requests per level.
GPQA Diamond scored 179/198. Those results describe that deployment, not a new
end-to-end measurement of this updated checkout.

Integration tests cover communication selection, automatic defaults, Top-K
transport, invalid packet shapes, and consistent EP8/EP16 group creation.
Run them with the matching vLLM and Ascend dependencies:

```bash
python -m pytest -q \
  tests/ut/test_ascend_forward_context.py \
  tests/ut/test_ascend_config.py \
  tests/ut/worker/v2/test_pp_transport.py \
  tests/ut/ops/test_ep16_domain_transport.py
bash format.sh ci
```

No inference service restart is required to review, test, commit, or push this
source integration. Applying it to a running deployment is a separate step.
