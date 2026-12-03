# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in dispatcher for 950PR UB-domain grouped EP (GLM-5.3, EP8/EP16/EP32).

Works for any EP size that is a multiple of the four-rank UB domain: EP8
(two domains), EP16 (four), EP32 (eight), etc.

Dispatch rides the one-shot exchange in ep16_domain_transport.py: each rank
packs fixed-capacity FP4 packets per destination rank and one all-to-all on
the EP-world-wide group lands every packet on its owner; each rank keeps the
received slots (all owned by its own experts) via a device-side sort (no
further traffic). The gathered rows are handed to GMM1 in packed FP4 with
E8M0 scales, mirroring the flat MC2 dispatch contract (quant_mode=4).

Combine: the GMM2 output is multiplied by the routing weights, scattered
back onto canonical source-rank-major rows, and merged with one
reduce-scatter over the same group that returns each rank its own token
rows.

Every shape is static and data-dependent values stay on device, so decode
runs under FULL_DECODE_ONLY cudagraph replay.
"""

from dataclasses import dataclass, field
from weakref import WeakKeyDictionary

import torch
import torch.distributed as dist
import torch_npu
from vllm.distributed import get_ep_group
from vllm.logger import logger

from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import (
    MoEMC2CombineMetadata,
    MoETokenDispatchInput,
    MoETokenDispatchOutput,
)
from vllm_ascend.ops.fused_moe.ep16_domain_transport import (
    DOMAIN_SIZE,
    DomainGroups,
    DomainTransport,
)
from vllm_ascend.ops.fused_moe.moe_utils import maybe_normalize_mxfp_scale_layout
from vllm_ascend.ops.fused_moe.token_dispatcher import (
    EXPERT_TOKEN_NUMS_TYPE_CUMSUM,
    TokenDispatcherWithMC2,
)

# Packet buffers are sized for decode batches; larger local batches fall back
# to the plain MC2 dispatcher (prefill selects a different comm method anyway).
MAX_DOMAIN_EP_LOCAL_ROWS = 96
MAX_DOMAIN_EP_TOPK = 16

_DOMAIN_GROUPS: WeakKeyDictionary = WeakKeyDictionary()


def check_domain_layout() -> None:
    """Fail fast on a non-domain-aligned EP group, creating no communicator.

    The EP group is DP chunks of PCP*TP ranks; every DOMAIN_SIZE-sized slice
    (one UB domain) must itself be physically contiguous. Chunks may be apart
    when DP > 1. Group creation (with its warm-up all-reduce) must NOT happen
    here: workers reach model construction at different times, so a
    constructor-time HCCL comm init races across workers (EI0015 /
    "error 4 internal error"). During dummy_run every worker enters the same
    collective, which aligns the group members before the first create.
    """
    ep_group = get_ep_group()
    ranks = list(ep_group.ranks)
    ep_size = len(ranks)
    contiguous = all(
        ranks[start + offset + 1] - ranks[start + offset] == 1
        for start in range(0, ep_size, DOMAIN_SIZE)
        for offset in range(DOMAIN_SIZE - 1)
    )
    if ep_size % DOMAIN_SIZE or not contiguous:
        raise RuntimeError(
            f"Grouped domain EP requires an EP group of {ep_size} ranks made of {DOMAIN_SIZE}-contiguous "
            f"slices, got ranks {ranks}"
        )


def get_domain_groups() -> DomainGroups:
    check_domain_layout()
    world = dist.group.WORLD
    groups = _DOMAIN_GROUPS.get(world)
    if groups is None:
        groups = DomainGroups.create()
        _DOMAIN_GROUPS[world] = groups
    return groups


@dataclass(frozen=True, slots=True)
class DomainEPCombineMetadata(MoEMC2CombineMetadata):
    transport: DomainTransport = field(kw_only=True)
    perm_row: torch.Tensor = field(kw_only=True)
    perm_slot: torch.Tensor = field(kw_only=True)
    group_list: torch.Tensor = field(kw_only=True)


def prewrite_domain_groups() -> None:
    """Create and warm the EP-world exchange group during worker init.

    Called from the cross-engine warm-up block at the end of
    ``initialize_model_parallel``: every worker is deterministically inside
    that function, so the group warm-up inside ``DomainGroups.create()``
    finds all members present. Doing this later on
    the first transport dispatch cannot work — decode traffic reaches one
    engine at a time, and model-construction time has no reliable
    all-member rendezvous either.
    """
    check_domain_layout()
    get_domain_groups()


class DomainEPTokenDispatcher(TokenDispatcherWithMC2):
    """Local expert routing after the lane exchange, hand-rolled combine."""

    def __init__(self):
        super().__init__()
        check_domain_layout()
        self._domain_groups: DomainGroups | None = None

    @property
    def domain_groups(self) -> DomainGroups:
        # Normally a cache hit: prewrite_domain_groups() already created the
        # groups during worker init. This lazy path only fires when the
        # prewrite was skipped, so first use pays the creation cost.
        if self._domain_groups is None:
            self._domain_groups = get_domain_groups()
        return self._domain_groups

    def token_dispatch(self, token_dispatch_input: MoETokenDispatchInput) -> MoETokenDispatchOutput:
        item = token_dispatch_input
        options = self.get_dispatch_mc2_kwargs(item)
        x = item.hidden_states
        experts = options["moe_expert_num"]
        topk = item.topk_ids.shape[1]
        if (
            experts % self.domain_groups.ep_size != 0
            or item.routing.global_redundant_expert_num
            or options["quant_mode"] != 4
            or self.global_bs != 0
            or x.dtype != torch.bfloat16
            or not 0 < x.shape[0] <= MAX_DOMAIN_EP_LOCAL_ROWS
            or x.shape[1] % 128 != 0
            or not 0 < topk <= MAX_DOMAIN_EP_TOPK
        ):
            if not getattr(self, "_fallback_logged", False):
                self._fallback_logged = True
                logger.info(
                    "DomainEP transport skipped (MC2 fallback): experts=%s ep=%s redundant=%s "
                    "quant_mode=%s global_bs=%s dtype=%s rows=%s width=%s topk=%s",
                    experts, self.domain_groups.ep_size, item.routing.global_redundant_expert_num,
                    options["quant_mode"], self.global_bs, x.dtype, x.shape[0], x.shape[1], topk,
                )
            return super().token_dispatch(item)

        rows, width = x.shape
        if not getattr(self, "_transport_logged", False):
            self._transport_logged = True
            logger.info("DomainEP transport dispatch active: rows=%d width=%d topk=%d", rows, width, topk)
        transport = DomainTransport(self.domain_groups, rows, width, topk, experts, x.device)
        # Quantize once at the source: the exchange carries FP4 packets with
        # E8M0 scales, and GMM1 consumes the received rows exactly like the
        # flat MC2 dispatch contract (quant_mode=4).
        hidden_fp4, quant_scale = torch_npu.npu_dynamic_mx_quant(
            x, dst_type=torch_npu.float4_e2m1fn_x2
        )
        scale_u8 = quant_scale.reshape(rows, -1).contiguous()
        if scale_u8.dtype != torch.uint8:
            scale_u8 = scale_u8.view(torch.uint8)
        q, joined_scale, ids, weights = transport.prepare(
            hidden_fp4, scale_u8, item.topk_ids, item.topk_weights, item.routing.mc2_mask
        )
        perm_row, perm_slot, group_list = transport.route_local(ids, weights)
        hidden = transport.gather_tokens(q, perm_row)
        # The GMM row space is the permuted one: gather the per-token E8M0
        # scales along the same permutation.
        scale_rows = transport.joined_scale.index_select(0, perm_row)
        dynamic_scale = maybe_normalize_mxfp_scale_layout(
            scale_rows.view(torch.uint8).view(quant_scale.dtype)
        )
        return MoETokenDispatchOutput(
            hidden_states=hidden,
            dynamic_scale=dynamic_scale,
            group_list=group_list,
            group_list_type=EXPERT_TOKEN_NUMS_TYPE_CUMSUM,
            combine_metadata=DomainEPCombineMetadata(
                topk_ids=ids,
                topk_weights=weights,
                expert_map=item.routing.expert_map,
                ep_recv_counts=None,
                tp_recv_counts=None,
                assist_info_for_combine=None,
                expand_scales=None,
                quant=item.quant,
                mc2_mask=None,
                transport=transport,
                perm_row=perm_row,
                perm_slot=perm_slot,
                group_list=group_list,
            ),
        )

    def token_combine(self, hidden_states, combine_metadata, bias=None):
        if not isinstance(combine_metadata, DomainEPCombineMetadata):
            return super().token_combine(hidden_states, combine_metadata, bias)
        if bias is not None:
            raise ValueError("Grouped domain EP requires unbiased expert outputs")
        md = combine_metadata
        return md.transport.combine(hidden_states, md.perm_row, md.perm_slot, md.group_list)
