# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Isolated EP8 comparison with one GLM-5.3 layer's weights; no vLLM server."""

import argparse
import inspect
import json
import os
from contextlib import ExitStack
from datetime import timedelta
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu as npu
from safetensors import safe_open

from vllm_ascend.ops.fused_moe import ep16_domain_transport as wire
from vllm_ascend.ops.fused_moe.ep16_megamoe_probe import (
    DomainMegaMoeProbe,
    ProbeShape,
    build_probe_weights,
    validate_domain_probe_startup,
)
from vllm_ascend.ops.fused_moe.moe_utils import (
    _get_cann_mega_moe_quant_settings,
    load_cann_mega_moe_ops,
    maybe_normalize_mxfp_scale_layout,
)
from vllm_ascend.quantization.nz import fp4_packed_nz
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

ISLAND, EP, LOCAL, TOPK, HIDDEN, INTERMEDIATE = 4, 8, 32, 8, 6144, 2048
EXPERTS = EP * LOCAL
DOMAIN_EXPERTS = ISLAND * LOCAL


def emit(kind, rank, **fields):
    os.write(1, ("DOMAIN_MEGA " + json.dumps(dict(kind=kind, rank=rank, **fields)) + "\n").encode())


def checkpoint_weights(path, layer, rank, device):
    weights = json.loads((path / "quant_model_weights.safetensors.index.json").read_text())["weight_map"]
    arrays = {name: [] for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")}
    with ExitStack() as stack:
        opened = {}
        for expert in range(rank * LOCAL, (rank + 1) * LOCAL):
            prefix = f"model.layers.{layer}.mlp.experts.{expert}."

            def read(suffix, prefix=prefix):
                key = prefix + suffix
                shard = weights[key]
                if shard not in opened:
                    opened[shard] = stack.enter_context(safe_open(path / shard, framework="pt", device="cpu"))
                tensor = opened[shard].get_tensor(key)
                assert tensor.dtype == torch.uint8, (key, tensor.dtype)
                return tensor

            for suffix in ("weight", "weight_scale"):
                arrays["w13_" + suffix].append(torch.cat([read(f"{name}_proj.{suffix}") for name in ("gate", "up")]))
                arrays["w2_" + suffix].append(read("down_proj." + suffix))
    tensors = {}
    for name, parts in arrays.items():
        packed = torch.stack(parts).to(device)
        if name.endswith("_scale"):
            packed = packed.unflatten(-1, (-1, 2))
        tensors[name] = packed.transpose(1, 2)
    return SimpleNamespace(**tensors)


def reference(transport, bank, x, ids, weights, active):
    fp4, e8m0 = npu.float4_e2m1fn_x2, npu.float8_e8m0fnu
    joined, local_ids, coeff = transport.prepare(x, ids, weights, active)
    args = dict(
        transport.groups.mc2_options(DOMAIN_EXPERTS, ISLAND * transport.joined_rows),
        zero_expert_num=1,
        x_active_mask=None,
    )
    q, s, assist, prefix, ep, tp, expanded = npu.npu_moe_distribute_dispatch_v2(
        **args, x=joined, expert_ids=local_ids, scales=None, quant_mode=4, y_dtype=fp4, expert_token_nums_type=0
    )[:7]
    q1, s1 = npu.npu_grouped_matmul_swiglu_quant_v2(
        x=q,
        weight=[bank.w13_weight],
        weight_scale=[bank.w13_weight_scale],
        x_scale=maybe_normalize_mxfp_scale_layout(s),
        group_list=prefix,
        group_list_type=0,
        dequant_mode=2,
        quant_mode=2,
        dequant_dtype=torch.float32,
        quant_dtype=fp4,
        x_dtype=fp4,
        weight_dtype=fp4,
        weight_scale_dtype=e8m0,
        x_scale_dtype=e8m0,
    )
    y = npu.npu_grouped_matmul(
        x=[q1],
        weight=[bank.w2_weight],
        scale=[bank.w2_weight_scale],
        per_token_scale=[maybe_normalize_mxfp_scale_layout(s1)],
        group_list=prefix,
        group_list_type=0,
        group_type=0,
        split_item=2,
        output_dtype=torch.bfloat16,
        scale_dtype=e8m0,
        per_token_scale_dtype=e8m0,
        x_dtype=fp4,
        weight_dtype=fp4,
    )[0]
    partial = npu.npu_moe_distribute_combine_v2(
        **args,
        expand_x=y,
        expert_ids=local_ids,
        expert_scales=coeff,
        ep_send_counts=ep,
        tp_send_counts=tp,
        assist_info_for_combine=assist,
        expand_scales=expanded,
        comm_quant_mode=0,
    )
    return transport.finish(partial)


def inputs(device, rank, rows, scenario, seed):
    rng = torch.Generator().manual_seed(seed + rank)
    x = (torch.randn(rows, HIDDEN, generator=rng) * 0.125).to(device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(EXPERTS, generator=rng)[:TOPK] for _ in range(rows)]).to(
        device, dtype=torch.int32
    )
    weights = torch.softmax(torch.randn(rows, TOPK, generator=rng), dim=1).to(device)
    active = torch.ones(rows, dtype=torch.bool, device=device)
    if scenario == "padding":
        active = (torch.arange(rows, device=device) + rank) % 3 == 0
    elif scenario == "single_card":
        ids.copy_(torch.arange(TOPK, device=device).expand_as(ids))
    elif scenario == "empty":
        active.zero_()
    return x, ids, weights, active


def comparison(candidate, original):
    a, b = candidate.cpu().float(), original.cpu().float()
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    d = a - b
    return dict(
        finite=finite,
        changed=int((a != b).sum()),
        elements=a.numel(),
        relative_l2=float(d.norm() / b.norm().clamp_min(1e-20)) if finite else None,
        max_abs=float(d.abs().max()) if finite else None,
        candidate_nonzero=int(a.count_nonzero()),
        reference_nonzero=int(b.count_nonzero()),
    )


def replay_graph(run, data, changed_data):
    run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = run()
    for current, replacement in zip(data, changed_data, strict=True):
        current.copy_(replacement)
    graph.replay()
    # Read the graph result before invoking the eager check.
    replay = output.clone()
    eager = run()
    return comparison(replay, eager)


def distribution_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("/glm53"))
    parser.add_argument("--layer", type=int, default=3)
    parser.add_argument("--stage", choices=("import", "eager", "graph"), required=True)
    args = parser.parse_args()
    if args.stage == "import":
        from cann_ops_transformer import ops

        emit(
            "ABI",
            0,
            torch=torch.__version__,
            torch_npu=distribution_version("torch-npu"),
            cann=distribution_version("cann-ops-transformer"),
            mega=str(inspect.signature(ops.mega_moe)),
            buffer=str(inspect.signature(ops.get_symm_buffer_for_mega_moe)),
        )
        return

    from vllm_ascend.platform import NPUPlatform

    rank = int(os.environ["RANK"])
    assert int(os.environ["LOCAL_RANK"]) == rank and int(os.environ["WORLD_SIZE"]) == EP
    device = torch.device(f"npu:{rank}")
    torch.npu.set_device(device)
    dist.init_process_group("hccl", timeout=timedelta(seconds=100))
    try:
        ep = SimpleNamespace(ranks=list(range(EP)), world_size=EP, cpu_group=dist.new_group(backend="gloo"))
        chip = NPUPlatform.visible_device_id_to_physical_device_id(rank)
        validate_domain_probe_startup(ep, (f"layer.{args.layer}",), chip)
        wire.get_ep_group = lambda: ep
        groups = wire.DomainGroups.create()
        island_ranks = dist.get_process_group_ranks(groups.island)
        peer_ranks = dist.get_process_group_ranks(groups.link)
        assert island_ranks == list(range(groups.domain * ISLAND, (groups.domain + 1) * ISLAND))
        assert peer_ranks == [groups.lane, groups.lane + ISLAND]
        emit("GROUPS", rank, physical_chip=chip, island=island_ranks, lane=peer_ranks, hccl_team=groups.team)
        with torch.inference_mode():
            make_buffer, mega_moe = load_cann_mega_moe_ops()
            settings = _get_cann_mega_moe_quant_settings(QuantType.W4A4MXFP)
            bank = checkpoint_weights(args.model, args.layer, rank, device)
            fused = build_probe_weights(
                bank, lambda w: npu.npu_format_cast(w, ACL_FORMAT_FRACTAL_NZ), fp4_packed_nz().cast, None
            )
            # All ranks have completed checkpoint I/O and weight conversion
            # before selecting the native island communicator.
            dist.barrier()

            def verify_mega(*a, **kw):
                assert a[5].group is groups.island
                return mega_moe(*a, **kw)

            shape = ProbeShape(HIDDEN, INTERMEDIATE, TOPK, EXPERTS, LOCAL)
            backend = DomainMegaMoeProbe(groups, shape, 96, make_buffer, verify_mega, settings)
            assert backend.buffer.ep_world_size == ISLAND and backend.buffer.num_experts == DOMAIN_EXPERTS
            emit(
                "BUFFER",
                rank,
                ep=backend.buffer.ep_world_size,
                experts=backend.buffer.num_experts,
                max_rows=backend.buffer.num_max_tokens_per_rank,
                state="ready",
            )
            cases = ("mixed", "padding", "single_card", "empty") if args.stage == "eager" else ("mixed",)
            for rows in (3, 18):
                transport = wire.DomainTransport(groups, rows, HIDDEN, TOPK, EXPERTS, device)
                for scenario in cases:
                    data = inputs(device, rank, rows, scenario, seed=42 + rows)

                    def run(data=data):
                        return backend.run(*data, fused)

                    candidate = run()
                    original = reference(transport, bank, *data)
                    result = comparison(candidate, original)
                    emit("NUMERICS", rank, rows=rows, case=scenario, **result)
                    assert result["finite"], result
                    if scenario == "empty":
                        assert result["candidate_nonzero"] == result["reference_nonzero"] == 0
                    if args.stage == "graph":
                        changed = inputs(device, rank, rows, "padding", seed=251 + rows)
                        replay = replay_graph(run, data, changed)
                        emit("GRAPH", rank, rows=rows, **replay)
                        assert replay["finite"] and replay["changed"] == 0, replay
        emit("DONE", rank, stage=args.stage)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
