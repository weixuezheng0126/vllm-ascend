# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise production BF16 packet bodies and collectives with a CPU MegaMoE oracle."""

import __future__

import ast
import importlib.util
import sys
import tempfile
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

OPS = Path(__file__).resolve().parents[2] / "vllm_ascend/ops/fused_moe"
EP, UB, EXPERTS, TOPK, HIDDEN = 8, 4, 256, 8, 6144
DOMAIN_EXPERTS = EXPERTS // 2
LOCAL_EXPERTS = EXPERTS // EP


class CpuValue(np.ndarray):
    def to(self, dtype, bitcast=False):
        return (self.view(dtype) if bitcast else self.astype(dtype)).view(CpuValue)


class Pointer:
    def __init__(self, array, offset=0):
        self.array = array
        self.offset = offset

    def __add__(self, offset):
        return Pointer(self.array, self.offset + offset)


class CpuLanguage:
    int1 = np.bool_
    int32 = np.int32
    float32 = np.float32

    def program_id(self, axis):
        return np.asarray(self.program[axis]).view(CpuValue)

    @staticmethod
    def arange(start, end):
        return np.arange(start, end).view(CpuValue)

    @staticmethod
    def load(ptr, mask=True, other=0):
        offsets, masks = np.broadcast_arrays(ptr.offset, mask)
        output = np.full(offsets.shape, other, dtype=ptr.array.dtype)
        output[masks] = ptr.array[offsets[masks]]
        return output.view(CpuValue)

    @staticmethod
    def store(ptr, value, mask=True):
        offsets, data, masks = np.broadcast_arrays(ptr.offset, value, mask)
        ptr.array[offsets[masks]] = data[masks]

    where = staticmethod(lambda *args: np.where(*args).view(CpuValue))
    sum = staticmethod(np.sum)


class CpuKernel:
    def __init__(self, fn, language):
        self.fn, self.language = fn, language

    def __getitem__(self, grid):
        def launch(*args):
            args = [Pointer(arg.numpy().reshape(-1)) if isinstance(arg, torch.Tensor) else arg for arg in args]
            for program in np.ndindex(*grid):
                self.language.program = program
                self.fn(*args)

        return launch


def load_probe():
    """Execute the exact Triton bodies with NumPy vector primitives on CPU."""
    path = OPS / "ep16_domain_transport.py"
    names = {"pack_domains", "unpack_domains", "DomainTransport"}
    nodes = [node for node in ast.parse(path.read_text()).body if getattr(node, "name", None) in names]
    for node in nodes:
        node.decorator_list = []
    triton = SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b, next_power_of_2=lambda n: 1 << (n - 1).bit_length())
    scope = dict(torch=torch, dist=dist, triton=triton, tl=CpuLanguage())
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec", flags=__future__.annotations.compiler_flag),
        scope,
    )
    for name in ("pack_domains", "unpack_domains"):
        scope[name] = CpuKernel(scope[name], scope["tl"])
    transport_module = "vllm_ascend.ops.fused_moe.ep16_domain_transport"
    sys.modules[transport_module] = SimpleNamespace(DOMAIN_SIZE=UB, DomainGroups=object, **scope)
    spec = importlib.util.spec_from_file_location("domain_probe_gloo", OPS / "ep16_megamoe_probe.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def row_inputs(rows, rank, case):
    generator = torch.Generator().manual_seed(1000 * rows + 10 * rank + case)
    x = torch.randint(-8, 9, (rows, HIDDEN), generator=generator).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(EXPERTS, generator=generator)[:TOPK] for _ in range(rows)]).int()
    weights = torch.arange(1, TOPK + 1, dtype=torch.float32).expand(rows, -1) / 32
    mask = torch.ones(rows, dtype=torch.bool)
    if case == 1:
        mask = (torch.arange(rows) + rank) % 3 == 0
    elif case == 2:
        ids = torch.arange(TOPK, dtype=torch.int32).expand(rows, -1).clone()  # one expert owner for the entire EP
    elif case == 3:
        mask.zero_()
    return x, ids, weights, mask


def check_startup(module, rank):
    ep = SimpleNamespace(cpu_group=dist.group.WORLD, world_size=EP, ranks=list(range(EP)))
    selected = ("model.layers.3.mlp.experts.routed_experts",)
    with torch.inference_mode():
        module.validate_domain_probe_startup(ep, (), -1)
        module.validate_domain_probe_startup(ep, selected, 8 + rank)
        for modules, device, error, message in (
            (selected if rank >= UB else (), 8 + rank, RuntimeError, "ranks disagree"),
            (selected, 8 + rank + (1 if rank == 0 else 0), ValueError, "physical NPU quartets"),
        ):
            try:
                module.validate_domain_probe_startup(ep, modules, device)
            except error as exc:
                assert message in str(exc)
            else:
                raise AssertionError(f"Rank {rank} accepted an incompatible startup")
    return 4


def worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method="file://" + rendezvous, rank=rank, world_size=EP, timeout=timedelta(seconds=60)
    )
    module = load_probe()
    startup_checked = check_startup(module, rank)
    domain, lane = divmod(rank, UB)
    islands = [dist.new_group(list(range(i, i + UB))) for i in range(0, EP, UB)]
    links = [dist.new_group(list(range(i, EP, UB))) for i in range(UB)]
    groups = SimpleNamespace(ep_size=EP, domains=2, domain=domain, lane=lane, island=islands[domain], link=links[lane])
    shape = module.ProbeShape(HIDDEN, 2048, TOPK, EXPERTS, LOCAL_EXPERTS)

    def factory(group, **kwargs):
        assert group is groups.island
        assert kwargs["max_recv_token_num"] == UB * 192 * TOPK
        return group

    def mega(joined, ids, weights, _w1, _w2, group, **_kwargs):
        # Compare the received fields to an independent reference before any
        # island operation. The integer route IDs use the local namespace.
        ref_x, ref_ids, ref_weights, ref_mask = (
            torch.cat(parts) for parts in zip(row_inputs(rows, lane, case), row_inputs(rows, UB + lane, case))
        )
        valid = (ref_ids // DOMAIN_EXPERTS == domain) & ref_mask[:, None]
        assert torch.equal(joined, torch.where(valid.any(-1, keepdim=True), ref_x, 0))
        assert torch.equal(ids[valid], ref_ids[valid] % DOMAIN_EXPERTS)
        assert torch.equal(weights, torch.where(valid, ref_weights, 0))
        assert all(len(set(row)) == TOPK and min(row) >= 0 and max(row) < DOMAIN_EXPERTS for row in ids.tolist())

        # CPU expert oracle. Use the island communicator to gather all route
        # rows, apply only experts owned by this rank, then scatter the sum.
        n, h = joined.shape
        all_x = joined.new_empty((UB * n, h))
        all_ids = ids.new_empty((UB * n, TOPK))
        all_weights = weights.new_empty((UB * n, TOPK))
        for out, inp in ((all_x, joined), (all_ids, ids), (all_weights, weights)):
            dist.all_gather_into_tensor(out, inp, group=group)
        owned = all_ids // LOCAL_EXPERTS == lane
        coefficients = (all_weights * owned * (all_ids % 5 + 1)).sum(-1, keepdim=True)
        partial = all_x.float() * coefficients
        out = torch.empty((n, h), dtype=torch.float32)
        dist.reduce_scatter_tensor(out, partial, group=group)
        return out.to(torch.bfloat16), None

    backend = module.DomainMegaMoeProbe(groups, shape, 96, factory, mega, (4, 296, 296))
    fake_weights = module.ProbeWeights([], [], [], [], None)
    checked = 0
    for rows in (3, 18, 96):
        for case in range(4):
            x, ids, weights, active = row_inputs(rows, rank, case)
            output = backend.run(x, ids, weights, active, fake_weights)
            parts = []
            for dst in range(groups.domains):
                owns = (ids // DOMAIN_EXPERTS == dst) & active[:, None]
                coeff = (weights * owns * ((ids % DOMAIN_EXPERTS) % 5 + 1)).sum(-1, keepdim=True)
                parts.append((x.float() * coeff).to(torch.bfloat16))
            assert torch.equal(output, parts[0] + parts[1])
            checked += 1
    count = torch.tensor([startup_checked, checked])
    dist.all_reduce(count)
    if rank == 0:
        startup, transport = count.tolist()
        print(
            f"PASS: {startup} rank×startup checks and {transport} rank×transport checks; "
            "EP8, island=4, lane=2, BF16 packet/return, CANN mocked."
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="glm53-domain-megamoe-") as directory:
        mp.spawn(worker, args=(str(Path(directory) / "rendezvous"),), nprocs=EP, join=True)
