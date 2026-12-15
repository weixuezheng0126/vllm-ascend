# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental EP8 backend: lane AllToAllV, island MegaMoE, lane BF16 return."""

from dataclasses import dataclass

import torch
import torch.distributed as dist

from vllm_ascend.ops.fused_moe.ep16_domain_transport import DOMAIN_SIZE, DomainGroups, DomainTransport

_PROBE_EP_SIZE = 2 * DOMAIN_SIZE


@torch.inference_mode(False)
def gather_domain_probe_state(ep, local):
    # Gloo can write collective tensors on a thread outside inference mode.
    states = [None] * ep.world_size
    dist.all_gather_object(states, local, group=ep.cpu_group)
    return states


def check_physical_quartets(devices: list[int]) -> None:
    """Check the actual bound chip IDs in EP rank order."""
    if (
        len(devices) != _PROBE_EP_SIZE
        or len(set(devices)) != len(devices)
        or any(
            devices[start] < 0
            or devices[start] % DOMAIN_SIZE
            or devices[start : start + DOMAIN_SIZE] != list(range(devices[start], devices[start] + DOMAIN_SIZE))
            for start in range(0, len(devices), DOMAIN_SIZE)
        )
    ):
        raise ValueError(f"Domain MegaMoE probe requires two aligned physical NPU quartets, got {devices}")


def validate_domain_probe_startup(ep, modules: tuple[str, ...], device: int) -> None:
    """All grouped-EP ranks participate before any domain group is created."""
    settings = gather_domain_probe_state(ep, (modules, device))
    if any(peer_modules != modules for peer_modules, _ in settings):
        choices = {rank: peer_modules for rank, (peer_modules, _) in zip(ep.ranks, settings)}
        raise RuntimeError(f"EP ranks disagree on domain MegaMoE probe modules: {choices}")
    if modules:
        check_physical_quartets([peer_device for _, peer_device in settings])


def fill_absent_slots(ids: torch.Tensor, domain_experts: int) -> torch.Tensor:
    """Replace the MC2 sentinel with distinct legal IDs for the probe ABI.

    There are at most K real IDs per row, so at least K of the 2K candidates
    are unused. Assign each missing position a different one. Its weight is
    already zero. CANN still dispatches these entries: this is not a slot mask.
    """
    topk = ids.shape[1]
    candidates = torch.arange(2 * topk, dtype=torch.int32, device=ids.device)
    candidates = (candidates * domain_experts) // (2 * topk)
    occupied = (ids.unsqueeze(-1) == candidates).any(dim=1)
    scores = torch.where(occupied, -domain_experts, -candidates).float()
    unused = -scores.topk(topk, dim=-1).values.to(torch.int32)
    return torch.where(ids == domain_experts, unused, ids)


@dataclass(frozen=True)
class ProbeShape:
    hidden: int
    intermediate: int
    topk: int
    experts: int
    local_experts: int


@dataclass(frozen=True)
class ProbeWeights:
    w1: list[torch.Tensor]
    w2: list[torch.Tensor]
    scale1: list[torch.Tensor]
    scale2: list[torch.Tensor]
    activation_clamp: float | None


def build_probe_weights(layer, cast_w1, cast_w2, activation_clamp: float | None) -> ProbeWeights:
    """Create a second layout without changing the normal GMM parameters."""
    w1 = layer.w13_weight.detach().transpose(1, 2)
    w2 = layer.w2_weight.detach().transpose(1, 2)
    scale1 = layer.w13_weight_scale.detach().transpose(1, 2)
    scale2 = layer.w2_weight_scale.detach().transpose(1, 2)
    return ProbeWeights(
        [cast_w1(weight.clone(memory_format=torch.contiguous_format)) for weight in w1],
        [cast_w2(weight.clone(memory_format=torch.contiguous_format)) for weight in w2],
        [scale.contiguous().view(torch.float8_e8m0fnu) for scale in scale1],
        [scale.contiguous().view(torch.float8_e8m0fnu) for scale in scale2],
        activation_clamp,
    )


class DomainMegaMoeProbe:
    def __init__(self, groups: DomainGroups, shape: ProbeShape, max_rows: int, make_buffer, mega_moe, quant_settings):
        if (
            groups.ep_size != _PROBE_EP_SIZE
            or groups.domains != 2
            or groups.island is None
            or groups.link is None
            or shape.experts != _PROBE_EP_SIZE * shape.local_experts
            or shape.hidden <= 0
            or shape.hidden % 128
            or shape.intermediate <= 0
            or not 0 < shape.topk <= min(16, (DOMAIN_SIZE * shape.local_experts) // 2)
            or max_rows <= 0
        ):
            raise ValueError(f"Unsupported domain MegaMoE probe layout: EP{groups.ep_size}, {shape}, {max_rows=}")
        self.groups = groups
        self.shape = shape
        self.max_rows = max_rows
        self.domain_experts = DOMAIN_SIZE * shape.local_experts
        self.mega_moe = mega_moe
        dispatch_mode, dispatch_dtype, self.weight_type = quant_settings
        max_joined = groups.domains * max_rows
        self.buffer = make_buffer(
            groups.island,
            num_experts=self.domain_experts,
            num_max_tokens_per_rank=max_joined,
            num_topk=shape.topk,
            hidden=shape.hidden,
            intermediate_hidden=shape.intermediate,
            max_recv_token_num=DOMAIN_SIZE * max_joined * min(shape.topk, shape.local_experts),
            dispatch_quant_mode=dispatch_mode,
            dispatch_quant_out_dtype=dispatch_dtype,
        )

    def run(self, x, ids, weights, active, prepared: ProbeWeights) -> torch.Tensor:
        rows = x.shape[0]
        if (
            x.dtype != torch.bfloat16
            or x.shape != (rows, self.shape.hidden)
            or not 0 < rows <= self.max_rows
            or ids.shape != (rows, self.shape.topk)
            or weights.shape != ids.shape
            or (active is not None and (active.shape != (rows,) or active.dtype != torch.bool))
        ):
            raise ValueError("Domain MegaMoE probe requires BF16 activations and TP-padded routing shapes.")
        transport = DomainTransport(self.groups, rows, self.shape.hidden, self.shape.topk, self.shape.experts, x.device)
        joined, local_ids, coefficients = transport.prepare(
            x, ids, weights, None if active is None else active.contiguous()
        )
        legal_ids = fill_absent_slots(local_ids, self.domain_experts)
        partial, _ = self.mega_moe(
            joined,
            legal_ids,
            coefficients,
            prepared.w1,
            prepared.w2,
            self.buffer,
            l1_weights_sf=prepared.scale1,
            l2_weights_sf=prepared.scale2,
            weight1_type=self.weight_type,
            weight2_type=self.weight_type,
            activation_clamp=prepared.activation_clamp,
            x_active_mask=None,
        )
        if partial.shape != joined.shape or partial.dtype != torch.bfloat16:
            raise RuntimeError("Domain MegaMoE probe requires one BF16 routed result per joined row.")
        # Entirely empty rows have exactly zero contribution, even if CANN
        # leaves the output of synthetic zero-weight routes undefined.
        present = (local_ids != self.domain_experts).any(dim=-1, keepdim=True)
        return transport.finish(torch.where(present, partial, 0))


@torch.inference_mode()
def install_domain_megamoe_probe(model: torch.nn.Module, module_names: list[str]) -> None:
    """Initialize one island context after normal weight loading, before warm-up."""
    import torch_npu
    from vllm.distributed import get_ep_group
    from vllm.logger import logger

    from vllm_ascend.ops.fused_moe.ep16_dispatcher import MAX_DOMAIN_EP_LOCAL_ROWS, get_domain_groups
    from vllm_ascend.ops.fused_moe.moe_utils import _get_cann_mega_moe_quant_settings, load_cann_mega_moe_ops
    from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
    from vllm_ascend.quantization.nz import fp4_packed_nz
    from vllm_ascend.quantization.quant_type import QuantType
    from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

    ep = get_ep_group()
    groups = get_domain_groups()
    selected = []
    shape = None
    error = None
    try:
        requested = set(module_names)
        modules = {name: layer for name, layer in model.named_modules() if isinstance(layer, AscendRoutedExperts)}
        for name in sorted(requested):
            if name not in modules:
                raise ValueError(f"{name!r} is not a routed expert module; found {list(modules)}")
            layer = modules[name]
            cfg = layer.moe_config
            if (
                layer.quant_type is not QuantType.W4A4MXFP
                or layer.global_redundant_expert_num
                or layer.apply_router_weight_on_input
                or getattr(cfg.activation, "value", cfg.activation) != "silu"
            ):
                raise ValueError(f"{name!r} must use W4A4MXFP, SwiGLU, and nonredundant output-weighted routing")
            current_shape = ProbeShape(
                cfg.hidden_dim,
                cfg.intermediate_size_per_partition,
                cfg.experts_per_token,
                cfg.num_experts,
                cfg.num_local_experts,
            )
            if shape is not None and current_shape != shape:
                raise ValueError("all selected modules must have the same routed expert shape")
            shape = current_shape
            if layer.w13_weight.device.type != "npu" or layer.w2_weight.device.type != "npu":
                raise ValueError(f"{name!r} must keep its routed weights on NPU")
            clamp = cfg.swiglu_limit if (cfg.swiglu_limit or 0) > 0 else None
            weights = build_probe_weights(
                layer,
                lambda weight: torch_npu.npu_format_cast(weight, ACL_FORMAT_FRACTAL_NZ),
                fp4_packed_nz().cast,
                clamp,
            )
            selected.append((name, layer, weights))
        make_buffer, mega_moe = load_cann_mega_moe_ops()
        quant_settings = _get_cann_mega_moe_quant_settings(QuantType.W4A4MXFP)
    except Exception as exc:
        # Every rank joins this CPU exchange even if local prep failed. No
        # island can be left waiting for a peer inside CANN buffer creation.
        error = f"{type(exc).__name__}: {exc}"

    ready = (
        error,
        tuple(name for name, _, _ in selected),
        shape,
        tuple(weights.activation_clamp for _, _, weights in selected),
    )
    states = gather_domain_probe_state(ep, ready)
    failures = {rank: state[0] for rank, state in zip(ep.ranks, states) if state[0] is not None}
    if failures:
        raise RuntimeError(f"Domain MegaMoE probe could not start: {failures}")
    if any(state != ready for state in states) or shape is None:
        raise RuntimeError("EP ranks disagree on domain MegaMoE probe modules or weight shape.")

    probe = DomainMegaMoeProbe(groups, shape, MAX_DOMAIN_EP_LOCAL_ROWS, make_buffer, mega_moe, quant_settings)
    for _, layer, weights in selected:
        layer.domain_megamoe_probe = probe
        layer.domain_megamoe_probe_weights = weights
    logger.warning(
        "Experimental domain MegaMoE probe on island=%d, lane=%d: modules=%s. "
        "Zero-weight placeholder routes are dispatched; W4A4 numerical equivalence has not been established.",
        groups.domain,
        groups.lane,
        module_names,
    )
