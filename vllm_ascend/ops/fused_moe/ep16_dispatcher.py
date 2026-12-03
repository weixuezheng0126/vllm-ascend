# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3 在 950PR 上的分域 MC2 分发（EP8 / EP16）。

Dispatch rides the two-hop exchange in ep16_domain_transport.py: the lane
exchange carries each token to its destination domain, the island relay
rebroadcasts every lane's block so each rank holds all joined rows, and each
rank keeps only its own expert slots via a device-side sort (no further
traffic). The gathered rows are handed to GMM1 in packed FP4 with E8M0
scales, mirroring the flat MC2 dispatch contract (quant_mode=4).

Combine: the GMM2 output is multiplied by the routing weights, scattered back
onto the canonical token rows, and merged with two reduce-scatters — the
island one returns each rank its own lane block and the lane one across
domains returns its own token rows (the canonical layout is lane-major, so
both chunks are contiguous).

Every shape is static and data-dependent values stay on device, so decode
runs under FULL_DECODE_ONLY cudagraph replay.
"""

from dataclasses import dataclass, field
from weakref import WeakKeyDictionary

import torch
import torch.distributed as dist
import torch_npu
from vllm.distributed import get_ep_group

from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import (
    MoEMC2CombineMetadata,
    MoETokenDispatchInput,
    MoETokenDispatchOutput,
)
from vllm_ascend.ops.fused_moe.ep16_domain_transport import (
    MAX_LOCAL_ROWS,
    SUPPORTED_EP_SIZES,
    DomainGroups,
    DomainTransport,
)
from vllm_ascend.ops.fused_moe.moe_utils import maybe_normalize_mxfp_scale_layout
from vllm_ascend.ops.fused_moe.token_dispatcher import (
    EXPERT_TOKEN_NUMS_TYPE_CUMSUM,
    TokenDispatcherWithMC2,
)
from vllm_ascend.quantization.quant_type import QuantType

MAX_EP16_TOPK = 16

_DOMAIN_GROUPS: WeakKeyDictionary = WeakKeyDictionary()


def get_domain_groups() -> DomainGroups:
    ep_size = dist.get_world_size()
    if ep_size not in SUPPORTED_EP_SIZES or tuple(get_ep_group().ranks) != tuple(range(ep_size)):
        raise RuntimeError("分域 MC2 要求 EP 组与单机全局通信组一致，且 rank 顺序连续")
    world = dist.group.WORLD
    groups = _DOMAIN_GROUPS.get(world)
    if groups is None:
        groups = DomainGroups.create()
        _DOMAIN_GROUPS[world] = groups
    return groups


@dataclass(frozen=True, slots=True)
class EP16CombineMetadata(MoEMC2CombineMetadata):
    transport: DomainTransport = field(kw_only=True)
    perm_row: torch.Tensor = field(kw_only=True)
    perm_slot: torch.Tensor = field(kw_only=True)
    group_list: torch.Tensor = field(kw_only=True)


class EP16TokenDispatcher(TokenDispatcherWithMC2):
    """Local expert routing after the lane exchange, hand-rolled combine."""

    def __init__(self):
        super().__init__()
        self.domain_groups = get_domain_groups()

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
            or item.quant.quant_type != QuantType.W4A4MXFP
            or self.global_bs != 0
            or x.dtype != torch.bfloat16
            or not 0 < x.shape[0] <= MAX_LOCAL_ROWS
            or x.shape[1] % 128 != 0
            or not 0 < topk <= MAX_EP16_TOPK
        ):
            if self.domain_groups.ep_size == 8:
                # EP8 的普通 MC2 依赖本机不具备的跨域链路。非适用批次须在
                # prepare 之前选 AllGather，不能在这一层只替换分发算子。
                raise ValueError(
                    "EP8 分域 MC2 输入不受支持："
                    f"shape={tuple(x.shape)}, dtype={x.dtype}, topk={topk}, "
                    f"quant_type={item.quant.quant_type}, quant_mode={options['quant_mode']}, "
                    f"global_bs={self.global_bs}"
                )
            return super().token_dispatch(item)

        rows, width = x.shape
        transport = DomainTransport(self.domain_groups, rows, width, topk, experts, x.device)
        # Quantize once at the source: the exchange carries FP4 packets with
        # E8M0 scales, and GMM1 consumes the received rows exactly like the
        # flat MC2 dispatch contract (quant_mode=4).
        # EP8 与 AllGather 基线使用同样的舍入；EP16 保留原有默认行为。
        quant_kwargs = {"round_mode": "round"} if self.domain_groups.ep_size == 8 else {}
        hidden_fp4, quant_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch_npu.float4_e2m1fn_x2, **quant_kwargs)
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
        dynamic_scale = maybe_normalize_mxfp_scale_layout(scale_rows.view(torch.uint8).view(quant_scale.dtype))
        return MoETokenDispatchOutput(
            hidden_states=hidden,
            dynamic_scale=dynamic_scale,
            group_list=group_list,
            group_list_type=EXPERT_TOKEN_NUMS_TYPE_CUMSUM,
            combine_metadata=EP16CombineMetadata(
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
        if not isinstance(combine_metadata, EP16CombineMetadata):
            return super().token_combine(hidden_states, combine_metadata, bias)
        if bias is not None:
            raise ValueError("分域 MC2 要求专家矩阵乘输出没有 bias")
        md = combine_metadata
        partial = md.transport.island_combine(hidden_states, md.perm_row, md.perm_slot, md.group_list)
        return md.transport.finish(partial)
