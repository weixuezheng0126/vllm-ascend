# GLM-5.3 A5 startup compatibility for v0.34.0rc1

This directory contains the service files used for the GLM-5.3 A5 comparison
against commit `f76408ca5744871adfe43a15a31a458d973b45fd` and image
`quay.io/ascend/vllm-ascend:v0.34.0rc1-a5`.
The vLLM-Ascend model implementation and image-native extensions are unchanged.

## Required startup adaptations

| Item | Observed failure | Configuration |
| --- | --- | --- |
| Removed MoE option | v0.34 rejects `additional_config.moe_comm_method` | Remove the old `allgather` option. |
| MoE communication policy | Automatic MC2 initialization fails in `aclnnMoeDistributeDispatchV4` with error `507899` on the tested host. | Opt in to `compat/sitecustomize.py` through `GLM53_PIN_MOE_ALLGATHER=1` and the bundle's `PYTHONPATH`. |
| Engine readiness | API workers time out after 600 seconds while static kernel compilation continues. | Set the upstream `VLLM_ENGINE_READY_TIMEOUT_S=3600`. |
| Pool dependencies | The existing pooled deployment uses a separately provisioned MemFabric/MemCache bundle. | Retain the `mf_pool_6799689_9922c255` mount and entry scripts. |

The AllGather override runs before engine configuration and device initialization.
The released configuration has no equivalent supported MoE policy override for this
case. It updates only the current process's immutable hardware profile by creating
a replacement with the AllGather policy. It preserves all other profile fields and
is disabled unless explicitly selected.
This is an operator bootstrap for the tested deployment, not a new wheel-level
configuration API. No source or native extension is copied over vLLM-Ascend.

The pool bundle is an existing external dependency, not a change made to the
vLLM-Ascend implementation. It must be provisioned at the host path in the compose
file. Its binaries are not included in this source directory.

## Deployment scope

The checked-in compose file describes the existing `192.168.0.63` deployment.
It preserves the compose project and the independent Meta/proxy containers.
The P/D containers use the v0.34 image and their existing names.
Review host paths, models, device mappings and the pool dependency before reusing
the files on another host.

Install `service_config/` at
`/data/ascend/deploy/glm53-a5/0.34.0rc1-youhua/config/runtime/20261211-version034-graph64/`,
matching the compose bind mount. Keep previously frozen experiment configurations
as evidence; use a new bundle directory and update its P/D bind mounts for a new
experiment.

With Meta and proxy already healthy, recreate only the P/D services:

```bash
docker compose -f /path/to/bundle/docker-compose.yml config --quiet
docker compose -f /path/to/bundle/docker-compose.yml up -d --no-deps --force-recreate prefiller decoder
```

## Model and workload configuration

- P: PP2/PCP4/TP1, MTP1, eager execution, 8192 batched tokens and 32 sequences.
- D: DP8/TP1/EP8, MTP5, 256 batched tokens and 16 sequences per DP.
- LM head, O projection, embedding and MLP fine-grained parallel sizes remain 1.
- The configured decode graph sizes are `[6,12,24,32,48,64]`.
- Connectors: MooncakeConnectorV2 and AscendStoreConnector, without PreemptOffloadConnector.
- Comparison workload: 131072 input tokens, 1024 output tokens, 90% target common
  prefix, C8/C16/C32/C64 with five requests per concurrency slot.

The service files and bootstrap were validated by 600 successful measured requests.
The 1418 native source files matched the image. The configuration manifest records
the packaged service files and the reference files used for that run. The
bootstrap differs only in formatter whitespace; its syntax tree is unchanged.
The version comparison includes the image, source and recorded startup adaptations;
it does not isolate the effect of one commit.

## Native profiling

Both serve scripts already support `GLM53_PROFILE_TAG`.
Set this variable in both P/D services' compose `environment` entries before
recreating them. It enables the native `--profiler-config` with the torch NPU
profiler, a dedicated output directory, disabled Python stacks and ignored frontend
profiling.

Use the backend API endpoints, P `8230` and D `8440`, for paired
`POST /start_profile` and `POST /stop_profile` calls.
The internal D load-balancing client broadcasts utility calls to all managed
engines; do not invent one HTTP port per DP.
Run the authorized concurrent workload through proxy `8152`, warm it up, and record
the API timings and all P/D rank artifacts.
Profiling outputs require separate raw-data, parsing and timeline validation;
successful API responses alone do not establish usable traces.
