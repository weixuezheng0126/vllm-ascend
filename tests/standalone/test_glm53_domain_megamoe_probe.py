# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mac/CPU tests. The CANN op is represented by a slot-sensitive oracle."""

import __future__

import ast
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

OPS = Path(__file__).resolve().parents[2] / "vllm_ascend/ops/fused_moe"
TRANSPORT = "vllm_ascend.ops.fused_moe.ep16_domain_transport"


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.setitem(
        sys.modules, TRANSPORT, SimpleNamespace(DOMAIN_SIZE=4, DomainTransport=object, DomainGroups=object)
    )
    spec = importlib.util.spec_from_file_location("domain_probe_under_test", OPS / "ep16_megamoe_probe.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_fill_missing_slots_for_real_and_adversarial_routes(probe):
    torch.manual_seed(53)
    # Each row is a legal, unique top-k drawn from domains with 128 experts.
    ids = torch.stack([torch.randperm(128)[:8] for _ in range(128)]).int()
    # Hit the probe's entire first candidate block before masking.
    ids[0] = torch.arange(8) * 8
    valid = torch.rand_like(ids, dtype=torch.float32) > 0.4
    valid[0, :7] = True
    valid[0, 7] = False
    valid[1] = False
    valid[2] = True
    ids = ids.masked_fill(~valid, 128)

    routed = probe.fill_absent_slots(ids, 128)
    assert routed.dtype == torch.int32
    assert torch.equal(routed[valid], ids[valid])
    assert all(len(set(row)) == 8 and min(row) >= 0 and max(row) < 128 for row in routed.tolist())
    assert (ids[~valid] == 128).all()


@pytest.mark.parametrize("rows", [3, 18])
@pytest.mark.parametrize("all_empty", [False, True])
def test_probe_passes_only_routed_experts_to_four_rank_op(probe, monkeypatch, rows, all_empty):
    events = []
    groups = SimpleNamespace(ep_size=8, domains=2, island=object(), link=object())
    hidden, intermediate, topk = 128, 64, 8
    shape = probe.ProbeShape(hidden, intermediate, topk, 256, 32)
    marker = object()
    x = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    mask = torch.ones(rows, dtype=torch.bool)
    joined = torch.arange(1, 2 * rows + 1, dtype=torch.bfloat16).expand(hidden, -1).T.contiguous()
    ids = torch.full((2 * rows, topk), 128, dtype=torch.int32)
    weights = torch.zeros_like(ids, dtype=torch.float32)
    if not all_empty:
        ids[0, [0, 2, 5]] = torch.tensor([0, 31, 127], dtype=torch.int32)
        ids[-1, [1, 4]] = torch.tensor([8, 16], dtype=torch.int32)
        weights[0, [0, 2, 5]] = torch.tensor([0.125, 0.25, 0.5])
        weights[-1, [1, 4]] = torch.tensor([0.375, 0.25])

    class Transport:
        def __init__(self, g, rank_rows, width, k, n_experts, device):
            assert (g, rank_rows, width, k, n_experts, device) == (groups, rows, hidden, topk, 256, x.device)

        def prepare(self, activations, route_ids, route_weights, active):
            assert activations is x and active is mask
            events.append(("alltoall", groups.link))
            return joined, ids, weights

        def finish(self, partial):
            events.append(("reduce_scatter", groups.link))
            assert partial.dtype is torch.bfloat16
            torch.testing.assert_close(partial, expected)
            return partial[:rows]

    def factory(group, **kwargs):
        events.append(("buffer", group))
        assert kwargs == dict(
            num_experts=128,
            num_max_tokens_per_rank=192,
            num_topk=topk,
            hidden=hidden,
            intermediate_hidden=intermediate,
            max_recv_token_num=4 * 192 * topk,
            dispatch_quant_mode=4,
            dispatch_quant_out_dtype=296,
        )
        return marker

    expert_outputs = (ids.float() + 1).unsqueeze(-1) * joined.float().unsqueeze(1)
    expected = (expert_outputs * weights.unsqueeze(-1)).sum(1).to(torch.bfloat16)

    def mega(x_joined, local_ids, coefficients, w1, w2, buffer, **kwargs):
        events.append(("mega", groups.island))
        assert x_joined is joined and buffer is marker
        assert (w1, w2) == ([1], [2])
        assert kwargs == dict(
            l1_weights_sf=[3],
            l2_weights_sf=[4],
            weight1_type=296,
            weight2_type=296,
            activation_clamp=None,
            x_active_mask=None,
        )
        assert torch.equal(coefficients, weights)  # no in-domain renormalization
        assert all(len(set(row)) == topk and max(row) < 128 for row in local_ids.tolist())
        expert_outputs = (local_ids.float() + 1).unsqueeze(-1) * x_joined.float().unsqueeze(1)
        result = (expert_outputs * coefficients.unsqueeze(-1)).sum(1).to(torch.bfloat16)
        # Synthetic rows must not contribute garbage to the lane return.
        result[(ids == 128).all(1)] = float("nan")
        return result, None

    monkeypatch.setattr(probe, "DomainTransport", Transport)
    backend = probe.DomainMegaMoeProbe(groups, shape, 96, factory, mega, (4, 296, 296))
    layer = probe.ProbeWeights([1], [2], [3], [4], activation_clamp=None)
    result = backend.run(x, ids[:rows], weights[:rows], mask, layer)
    torch.testing.assert_close(result, expected[:rows])
    assert events == [
        ("buffer", groups.island),
        ("alltoall", groups.link),
        ("mega", groups.island),
        ("reduce_scatter", groups.link),
    ]


def test_topology_checks_physical_ub_alignment(probe):
    probe.check_physical_quartets(list(range(8, 16)))
    for invalid in ([8, 9, 10, 11, 12, 14, 13, 15], list(range(9, 17)), [8, 9, 10, 11] * 2):
        with pytest.raises(ValueError, match="physical"):
            probe.check_physical_quartets(invalid)


def test_probe_cpu_gather_allocates_outside_inference_mode(probe, monkeypatch):
    group = object()
    ep = SimpleNamespace(world_size=2, cpu_group=group)

    def gather(states, state, *, group):
        assert group is ep.cpu_group and not torch.is_inference_mode_enabled()
        states[:] = [state, ("peer", 12)]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with torch.inference_mode():
        states = probe.gather_domain_probe_state(ep, ("local", 8))
        assert torch.is_inference_mode_enabled()
    assert states == [("local", 8), ("peer", 12)]


def test_disabled_rank_joins_probe_preflight_before_creating_groups(probe, monkeypatch):
    path = OPS / "ep16_dispatcher.py"
    node = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "prewrite_domain_groups"
    )
    cfg = SimpleNamespace(glm53_domain_megamoe_probe_modules=[])
    ep = SimpleNamespace(cpu_group=object(), world_size=8, ranks=list(range(8)))
    group_creations = []
    monkeypatch.setitem(sys.modules, "vllm_ascend.ascend_config", SimpleNamespace(get_ascend_config=lambda: cfg))
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.fused_moe.ep16_megamoe_probe", probe)
    scope = dict(
        check_domain_layout=lambda: None,
        get_ep_group=lambda: ep,
        get_domain_groups=lambda: group_creations.append("created"),
        dist=torch.distributed,
    )
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    prewrite = scope[node.name]

    def gather_mismatch(states, local, *, group):
        assert group is ep.cpu_group and local == ((), -1)
        states[:] = [local] * 4 + [(("selected",), r + 8) for r in range(4, 8)]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather_mismatch)
    with pytest.raises(RuntimeError, match="ranks disagree"):
        prewrite()
    assert not group_creations

    def gather_disabled(states, local, *, group):
        assert group is ep.cpu_group and local == ((), -1)
        states[:] = [local] * ep.world_size

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather_disabled)
    prewrite()
    assert group_creations == ["created"]


def test_weight_preparation_keeps_the_normal_gmm_layout(probe):
    def packed(*shape):
        return torch.arange(torch.Size(shape).numel(), dtype=torch.int64).to(torch.uint8).reshape(shape)

    w1, w2 = packed(2, 8, 16), packed(2, 32, 2)
    s1, s2 = packed(2, 8, 1, 2), packed(2, 32, 1, 2)
    layer = SimpleNamespace(
        w13_weight=w1.transpose(1, 2),
        w2_weight=w2.transpose(1, 2),
        w13_weight_scale=s1.transpose(1, 2),
        w2_weight_scale=s2.transpose(1, 2),
    )
    input_ptrs = tuple(t.data_ptr() for t in vars(layer).values())
    casting = []

    def cast(label, expert):
        casting.append(label)
        assert expert.is_contiguous()
        return expert

    loaded = probe.build_probe_weights(layer, lambda x: cast("up", x), lambda x: cast("down", x), activation_clamp=7.0)
    assert torch.equal(torch.stack(loaded.w1), w1)
    assert torch.equal(torch.stack(loaded.w2), w2)
    assert torch.equal(torch.stack(loaded.scale1).view(torch.uint8), s1)
    assert torch.equal(torch.stack(loaded.scale2).view(torch.uint8), s2)
    assert loaded.activation_clamp == 7.0
    assert casting == ["up", "up", "down", "down"]
    assert tuple(t.data_ptr() for t in vars(layer).values()) == input_ptrs
    assert loaded.w1[0].data_ptr() != input_ptrs[0]
    assert loaded.w2[0].data_ptr() != input_ptrs[1]
    assert torch.equal(layer.w13_weight, w1.transpose(1, 2))
    assert torch.equal(layer.w2_weight, w2.transpose(1, 2))


def test_probe_config_rejects_incompatible_modes():
    path = OPS.parents[1] / "ascend_config.py"
    cls = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "AscendConfig"
    )
    validator = next(
        (
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "_validate_domain_megamoe_probe"
        ),
        None,
    )
    assert validator is not None
    scope = dict(importlib=importlib, is_950=lambda: True)
    exec(
        compile(
            ast.Module(body=[validator], type_ignores=[]),
            str(path),
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        scope,
    )
    scope["importlib"] = SimpleNamespace(util=SimpleNamespace(find_spec=lambda _: object()))
    validate = scope[validator.name]
    cfg = SimpleNamespace(
        glm53_domain_megamoe_probe_modules=[],
        enable_glm53_ep16_transport=True,
        enable_fused_mc2=0,
        megamoe_shared_expert_fusion=False,
        enable_force_eplb=False,
        mix_placement=False,
        expert_offload_config=SimpleNamespace(enabled=False),
        eplb_config=SimpleNamespace(expert_placement_path=None),
    )
    parallel = SimpleNamespace(
        tensor_parallel_size=4,
        data_parallel_size=2,
        data_parallel_size_local=2,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        nnodes_within_dp=1,
        enable_eplb=False,
    )
    vc = SimpleNamespace(
        parallel_config=parallel, model_config=SimpleNamespace(enable_sleep_mode=False), weight_transfer_config=None
    )
    validate(cfg, None)  # default does not even inspect or import the NPU dependencies
    cfg.glm53_domain_megamoe_probe_modules = ["model.layers.3.mlp.experts.routed_experts"]
    validate(cfg, vc)
    for owner, field, bad in (
        (cfg, "enable_glm53_ep16_transport", False),
        (cfg, "enable_fused_mc2", 2),
        (cfg, "enable_force_eplb", True),
        (cfg, "glm53_domain_megamoe_probe_modules", ["duplicate", "duplicate"]),
        (parallel, "data_parallel_size_local", 1),
        (parallel, "enable_eplb", True),
        (vc.model_config, "enable_sleep_mode", True),
    ):
        original = getattr(owner, field)
        setattr(owner, field, bad)
        with pytest.raises(ValueError, match="MegaMoE probe"):
            validate(cfg, vc)
        setattr(owner, field, original)


def test_main_and_draft_dispatch_use_production_communication_method():
    path = OPS / "moe_comm_method.py"
    tree = ast.parse(path.read_text())
    mc2 = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MC2CommImpl")

    class Base:
        def fused_experts(self, item, quant_method=None):
            return "split"

    ctx = SimpleNamespace(is_draft_model=False)
    scope = dict(
        MoECommMethod=Base, _EXTRA_CTX=ctx, FusedExpertsResult=SimpleNamespace, maybe_record_event=lambda: None
    )
    exec(compile(ast.Module(body=[mc2], type_ignores=[]), str(path), "exec"), scope)
    comm = scope["MC2CommImpl"]()
    layer = SimpleNamespace()
    item = SimpleNamespace(
        layer=layer,
        hidden_states="x",
        topk_ids="ids",
        topk_weights="weights",
        routing=SimpleNamespace(
            mc2_mask="mask", global_redundant_expert_num=0, apply_router_weight_on_input=False, pertoken_scale=None
        ),
    )
    assert comm.fused_experts(item) == "split"
    layer.domain_megamoe_probe = SimpleNamespace(
        run=lambda x, ids, weights, mask, prepared: (x, ids, weights, mask, prepared)
    )
    layer.domain_megamoe_probe_weights = object()
    result = comm.fused_experts(item)
    assert result.routed_out == ("x", "ids", "weights", "mask", layer.domain_megamoe_probe_weights)
    assert result.expert_tokens is None
    ctx.is_draft_model = True
    assert comm.fused_experts(item) == "split"


def test_selected_probe_weights_are_charged_to_kv_cache_budget(monkeypatch):
    path = OPS.parents[1] / "worker/worker.py"
    worker = next(
        node for node in ast.parse(path.read_text()).body if isinstance(node, ast.ClassDef) and node.name == "NPUWorker"
    )
    load_model = next(node for node in worker.body if isinstance(node, ast.FunctionDef) and node.name == "load_model")
    block = next(
        node
        for node in ast.walk(load_model)
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "probe_modules"
    )
    runner = SimpleNamespace(model_memory_usage=1000, get_model=lambda: "target")
    allocated = [1000]
    fake_torch = SimpleNamespace(npu=SimpleNamespace(memory_allocated=lambda _device: allocated[0]))

    def install(model, modules):
        assert model == "target" and modules == ["selected"]
        allocated[0] += 640

    module_name = "vllm_ascend.ops.fused_moe.ep16_megamoe_probe"
    monkeypatch.setitem(sys.modules, module_name, SimpleNamespace(install_domain_megamoe_probe=install))
    scope = dict(
        self=SimpleNamespace(model_runner=runner, device="device"), probe_modules=["selected"], torch=fake_torch
    )
    exec(compile(ast.Module(body=[block], type_ignores=[]), str(path), "exec"), scope)
    assert runner.model_memory_usage == 1640
