# SPDX-License-Identifier: Apache-2.0
"""GLM's dense draft keeps its own cache and native PP capture semantics."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.model_executor.layers.attention import MLAAttention
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec, KVCacheTensor

from vllm_ascend.attention.mla_v1 import AscendMLABackend
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSlidingWindowMLASpec
from vllm_ascend.patch.platform import patch_kv_cache_utils as planning
from vllm_ascend.worker.v1 import model_runner


def _runner():
    runner = model_runner.NPUModelRunner.__new__(model_runner.NPUModelRunner)
    runner.device = torch.device("cpu")
    runner.block_size = 128
    runner.dtype = torch.bfloat16
    runner.kv_cache_dtype = torch.float8_e4m3fn
    runner.use_sparse = True
    runner.use_compress = False
    runner.sparse_kv_offload_enabled = True
    runner.sparse_kv_offload_config = MagicMock()
    runner.shared_kv_cache_layers = {}
    runner.runner_only_attn_layers = set()
    runner.use_hybrid_blocks = False
    runner.hybrid_with_attn_and_mamba = False
    runner.dcp_size = 1
    runner.tp_rank = 0
    runner.is_kv_consumer = False
    runner.ascend_config = SimpleNamespace(kvpp_config=SimpleNamespace(size=1))
    runner.model_config = SimpleNamespace(
        use_mla=True,
        dtype=torch.bfloat16,
        hf_text_config=SimpleNamespace(model_type="glm_moe_dsa", kv_lora_rank=512, qk_rope_head_dim=64),
    )
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.vllm_config = SimpleNamespace(
        model_config=runner.model_config,
        cache_config=SimpleNamespace(cache_dtype="fp8", block_size=128),
        kv_transfer_config=None,
        speculative_config=None,
    )
    runner.attn_groups = []
    runner.attn_backend = AscendMLABackend
    return runner


def _attention(*, draft, window=None):
    layer = MLAAttention.__new__(MLAAttention)
    torch.nn.Module.__init__(layer)
    layer.impl = SimpleNamespace(
        is_draft_model=draft,
        fa_quant_layer=False,
        enable_sparse_sfa_c8=False,
        enable_sparse_sfa_turboquant=False,
    )
    layer.num_heads = 16
    layer.head_size = 576
    layer.kv_lora_rank = 512
    layer.qk_rope_head_dim = 64
    layer.attn_backend = AscendMLABackend
    layer.kv_cache_dtype = "auto"
    layer.non_causal_multi_token_decode = False
    layer.sliding_window = window
    layer.topk_buffer_width = None
    layer.indexer = None
    return layer


@pytest.mark.parametrize("target_sparse", [True, False])
def test_five_draft_specs_preserve_bf16_window_and_device_storage(monkeypatch, target_sparse):
    runner = _runner()
    runner.use_sparse = target_sparse
    layers = {f"draft.model.layers.{i}.self_attn.attn": _attention(draft=True, window=2048) for i in range(78, 83)}
    runner.compilation_config.static_forward_context = layers
    monkeypatch.setattr(model_runner, "has_ec_transfer", lambda: False)
    monkeypatch.setattr(model_runner, "get_layers_from_vllm_config", lambda *_args: layers)
    specs = runner.get_kv_cache_spec()
    assert set(specs) == set(layers)
    for spec in specs.values():
        assert isinstance(spec, AscendSlidingWindowMLASpec)
        assert spec.dtype == torch.bfloat16
        assert spec.sliding_window == 2048
        assert spec.head_size == 576
        assert spec.cache_dtype_str == "auto"
        assert not getattr(spec, "store_on_host", False)


def test_glm_mixed_groups_preserve_every_layer_and_avoid_dsv4_planner():
    specs = {
        **{
            f"target.{i}": AscendMLAAttentionSpec(
                block_size=128,
                num_kv_heads=1,
                head_size=576,
                dtype=torch.float8_e4m3fn,
            )
            for i in range(78)
        },
        **{
            f"draft.{i}": AscendSlidingWindowMLASpec(
                block_size=128,
                num_kv_heads=1,
                head_size=576,
                dtype=torch.bfloat16,
                sliding_window=2048,
            )
            for i in range(5)
        },
    }
    assert planning.group_and_unify_kv_cache_specs(specs) is None
    config = SimpleNamespace(
        cache_config=SimpleNamespace(get_resolved_kv_cache_layout=lambda: SimpleNamespace(is_block_outermost=True)),
        speculative_config=None,
    )
    groups = planning._ascend_get_packed_kv_cache_groups(config, specs)
    assert groups is not None
    assert [len(group.layer_names) for group in groups] == [78, 5]
    assert {name for group in groups for name in group.layer_names} == set(specs)
    assert not planning._is_deepseek_v4_groups(groups)


def test_sliding_mla_allocates_separate_latent_and_rope_caches(monkeypatch):
    runner = _runner()
    runner.sparse_kv_offload_enabled = False
    name = "draft.model.layers.78.self_attn.attn"
    layer = _attention(draft=True, window=2048)
    runner.compilation_config.static_forward_context = {name: layer}
    monkeypatch.setattr(model_runner, "has_ec_transfer", lambda: False)
    monkeypatch.setattr(model_runner, "get_layers_from_vllm_config", lambda *_args: {name: layer})
    spec = AscendSlidingWindowMLASpec(
        block_size=128,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
        sliding_window=2048,
        cache_dtype_str="auto",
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
    raw = runner._allocate_kv_cache_tensors(config)
    runner.kv_cache_config = config
    runner.attn_groups = [
        [
            SimpleNamespace(
                backend=AscendMLABackend,
                layer_names=[name],
                kv_cache_group_id=0,
                kv_cache_spec=spec,
            )
        ]
    ]
    latent, rope = runner._reshape_kv_cache_tensors(config, raw, [128])[name]
    assert latent.dtype == rope.dtype == torch.bfloat16
    assert latent.shape == (3, 128, 1, 512)
    assert rope.shape == (3, 128, 1, 64)
    assert latent.untyped_storage().data_ptr() != rope.untyped_storage().data_ptr()


@pytest.mark.parametrize("last_rank", [True, False])
def test_dspark_pp_configures_native_capture_without_replacing_forward(monkeypatch, last_rank):
    runner = _runner()
    runner.use_aux_hidden_state_outputs = last_rank
    runner.speculative_config = SimpleNamespace(
        method="dspark",
        use_dspark=lambda: True,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(eagle_aux_hidden_state_layer_ids=[2, 20, 39, 58, 75])
        ),
    )
    inner = SimpleNamespace(
        supports_aux_hidden_states_over_pp=True,
        forward=object(),
        make_empty_intermediate_tensors=object(),
    )
    runner.model = SimpleNamespace(
        model=inner,
        set_aux_hidden_state_layers=MagicMock(),
        get_eagle3_default_aux_hidden_state_layers=MagicMock(),
    )
    monkeypatch.setattr(model_runner, "get_pp_group", lambda: SimpleNamespace(world_size=2))
    monkeypatch.setattr("vllm.model_executor.models.interfaces.supports_eagle3", lambda _model: True)
    from vllm_ascend.patch.worker.patch_v1 import patch_eagle3_pp_aux

    legacy = MagicMock(side_effect=AssertionError("native Deepseek PP forward must be preserved"))
    monkeypatch.setattr(patch_eagle3_pp_aux, "patch_eagle3_pp_aux_propagation", legacy)
    old_forward = inner.forward
    runner._configure_aux_hidden_state_outputs()
    runner.model.set_aux_hidden_state_layers.assert_called_once_with((2, 20, 39, 58, 75))
    assert inner.forward is old_forward
    assert runner.model.make_empty_intermediate_tensors is inner.make_empty_intermediate_tensors
    assert runner.use_aux_hidden_state_outputs == last_rank
    legacy.assert_not_called()


def test_glm_pp_39_39_carries_all_five_materialized_states_in_order(monkeypatch):
    from vllm_ascend.patch.worker import patch_deepseek_v2
    from vllm_ascend.worker.v2 import pp_transport

    boundaries = (2, 20, 39, 58, 75)
    group = SimpleNamespace(is_first_rank=True, is_last_rank=False)
    monkeypatch.setattr(patch_deepseek_v2, "get_pp_group", lambda: group)
    model = SimpleNamespace(
        config=SimpleNamespace(llama_4_scaling=None),
        layers=[lambda _positions, hidden, _residual, _scaling: (hidden + 1, torch.full_like(hidden, 100))] * 78,
        start_layer=0,
        end_layer=39,
        aux_hidden_state_layers=boundaries,
        _use_upstream_aux_relay=False,
        send_pp_topk_indices=False,
        embed_input_ids=lambda ids: torch.zeros((ids.numel(), 2)),
        norm=lambda hidden, _residual: (hidden * 0 - 999, None),
    )
    positions = torch.arange(3)
    first = patch_deepseek_v2._patched_forward(model, torch.zeros(3, dtype=torch.long), positions, None)
    states = pp_transport.get_pp_transport_tensors(first, pp_transport.PPTransportDataType.AUX_HIDDEN_STATES)
    assert [state[0, 0].item() for state in states] == [102, 120, 139]
    group.is_first_rank, group.is_last_rank = False, True
    model.start_layer, model.end_layer = 39, 78
    normalized, states = patch_deepseek_v2._patched_forward(model, None, positions, first)
    assert [state[0, 0].item() for state in states] == [102, 120, 139, 158, 175]
    torch.testing.assert_close(normalized, torch.full((3, 2), -999.0))
