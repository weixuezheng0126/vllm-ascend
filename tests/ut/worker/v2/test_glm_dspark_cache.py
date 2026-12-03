# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.model_executor.layers.attention import MLAAttention
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec, KVCacheTensor, SlidingWindowMLASpec

from vllm_ascend.attention.mla_v1 import AscendMLABackend
from vllm_ascend.core.kv_cache_interface import AscendSlidingWindowMLASpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.dspark_kv import apply_dspark_resident_kv_specs
from vllm_ascend.worker.v2 import attn_utils


@pytest.fixture
def draft_cache(monkeypatch):
    name = "model.layers.78.self_attn.attn"
    layer = MLAAttention.__new__(MLAAttention)
    torch.nn.Module.__init__(layer)
    layer.kv_lora_rank = 512
    layer.qk_rope_head_dim = 64
    layer.is_draft_layer = True
    layer.impl = SimpleNamespace(is_draft_model=True, fa_quant_layer=False)
    layer.get_kv_cache_spec = lambda _: SlidingWindowMLASpec(
        block_size=128,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
        cache_dtype_str="auto",
        sliding_window=2048,
        max_tp_shards=1,
    )
    layers = {name: layer}
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16, hf_config=SimpleNamespace(), hf_text_config=SimpleNamespace()
        ),
        attention_config=SimpleNamespace(indexer_kv_dtype="fp8"),
        cache_config=SimpleNamespace(block_size=128, cache_dtype="fp8"),
        compilation_config=SimpleNamespace(static_forward_context=layers),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        speculative_config=SimpleNamespace(method="dspark"),
        kv_transfer_config=None,
    )
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "enable_sfa_dcp_replicated_indexer", lambda _: False)
    monkeypatch.setattr(attn_utils, "enable_sfa", lambda _: True)
    monkeypatch.setattr(attn_utils, "enable_fa_quant", lambda _: False)
    monkeypatch.setattr(attn_utils, "is_c8_mxfp_kv_quant", lambda _: False)
    monkeypatch.setattr(
        attn_utils,
        "get_ascend_config",
        lambda: SimpleNamespace(
            sparse_kv_offload_config=SimpleNamespace(enabled=True),
        ),
    )
    return name, config


def test_v2_sparse_target_keeps_draft_bf16_window_device_resident(draft_cache):
    name, config = draft_cache
    specs = attn_utils.get_kv_cache_spec(config)
    specs = apply_dspark_resident_kv_specs(
        specs,
        config,
        SimpleNamespace(draft_attn_layer_names={name}),
        sparse_offload_enabled=True,
        is_last_pp_rank=True,
    )
    spec = specs[name]
    assert isinstance(spec, AscendSlidingWindowMLASpec)
    assert spec.dtype == torch.bfloat16
    assert spec.sliding_window == 2048
    assert spec.max_tp_shards == 1
    assert spec.page_size_bytes == 128 * (512 + 64) * 2
    assert not getattr(spec, "store_on_host", False)


def test_v2_sliding_mla_cache_has_latent_and_rope_components(draft_cache):
    name, _ = draft_cache
    spec = AscendSlidingWindowMLASpec(
        block_size=128,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
        sliding_window=2048,
    )
    group = SimpleNamespace(
        kv_cache_group_id=0,
        kv_cache_spec=spec,
        layer_names=[name],
        backend=AscendMLABackend,
    )
    config = KVCacheConfig(
        num_blocks=3,
        kv_cache_groups=[KVCacheGroupSpec([name], spec)],
        kv_cache_tensors=[
            KVCacheTensor(
                size=3 * spec.page_size_bytes,
                layers=[name],
                layer_stride=3 * spec.page_size_bytes,
                block_stride=spec.page_size_bytes,
                offset=0,
            )
        ],
    )
    raw = {name: (torch.zeros(3 * 128 * 512 * 2, dtype=torch.int8), torch.zeros(3 * 128 * 64 * 2, dtype=torch.int8))}
    latent, rope = attn_utils._reshape_kv_cache_v2([group], raw, "fp8", [128], {}, config)[name]
    assert latent.shape == (3, 128, 1, 512)
    assert rope.shape == (3, 128, 1, 64)
    assert latent.dtype == rope.dtype == torch.bfloat16


def test_v2_pp_stage_skips_descriptors_owned_by_another_stage(draft_cache, monkeypatch):
    name, _ = draft_cache
    spec = AscendSlidingWindowMLASpec(
        block_size=128,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
        sliding_window=2048,
    )
    remote_name = "model.layers.79.self_attn.attn"
    size = 3 * spec.page_size_bytes
    cache = KVCacheConfig(
        num_blocks=3,
        kv_cache_groups=[KVCacheGroupSpec([name], spec), KVCacheGroupSpec([], spec)],
        kv_cache_tensors=[
            KVCacheTensor(size=size, layers=[name], layer_stride=size, block_stride=spec.page_size_bytes, offset=0),
            KVCacheTensor(
                size=size, layers=[remote_name], layer_stride=size, block_stride=spec.page_size_bytes, offset=0
            ),
        ],
    )
    monkeypatch.setattr(attn_utils.KVPPConfig, "from_vllm_config", lambda _: SimpleNamespace(size=1))
    raw = attn_utils._allocate_kv_cache(cache, {}, torch.device("cpu"))
    assert set(raw) == {name}
    latent, rope = raw[name]
    assert latent.numel() == 3 * 128 * 512 * 2
    assert rope.numel() == 3 * 128 * 64 * 2


def test_dspark_pp_worker_filters_remote_descriptors_before_connector_init(monkeypatch):
    from vllm_ascend.worker import worker as worker_module

    spec = AscendSlidingWindowMLASpec(
        block_size=128,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
        sliding_window=2048,
    )
    local_name, remote_name = "model.layers.0.self_attn.attn", "model.layers.78.self_attn.attn"
    size = 3 * spec.page_size_bytes
    cache = KVCacheConfig(
        num_blocks=3,
        kv_cache_groups=[KVCacheGroupSpec([local_name], spec), KVCacheGroupSpec([], spec)],
        kv_cache_tensors=[
            KVCacheTensor(size=size, layers=[name], layer_stride=size, block_stride=spec.page_size_bytes, offset=0)
            for name in (local_name, remote_name)
        ],
    )
    observed = []
    monkeypatch.setattr(worker_module, "ensure_kv_transfer_initialized", lambda _, cfg: observed.append(cfg))
    worker = worker_module.NPUWorker.__new__(worker_module.NPUWorker)
    worker.model_runner = MagicMock()
    worker.model_runner.speculator = None
    worker.use_v2_model_runner = True
    worker.vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(method="dspark"),
        parallel_config=SimpleNamespace(pipeline_parallel_size=2),
        model_config=SimpleNamespace(enable_sleep_mode=False),
        kv_transfer_config=None,
    )
    worker.initialize_from_config(cache)
    local_cache = observed[0]
    assert len(local_cache.kv_cache_tensors) == 1
    assert local_cache.kv_cache_tensors[0].layers == [local_name]
    assert len(local_cache.kv_cache_groups) == 2
    assert local_cache.kv_cache_groups[1].layer_names == []
    assert len(cache.kv_cache_tensors) == 2
    assert worker.model_runner.initialize_kv_cache.call_args.args[0] is local_cache
