# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend 950PR multi-domain EP dispatch with two-hop MX packet exchange.

On a 950PR host the physical ranks form UB domains of four ranks each; an EP
world of ``ep_size`` contiguous ranks (ep_size a multiple of DOMAIN_SIZE,
e.g. EP8 over two domains, EP16 over four or EP32 over eight) splits into
``DOM`` domains of four ranks. The MoE input is token-split across the EP
group, so a token on
rank (src_domain, src_lane) can route to experts owned by any rank. The
exchange runs in two hops, both as fixed-capacity FP4 packets:

1. Lane exchange (PCIe, same lane across domains): the source quantizes each
   token once (``npu_dynamic_mx_quant``) and sends every destination domain
   the FP4 rows plus E8M0 scales routed to it, so rank (d, l) holds the
   lane-l tokens routed to domain d.
2. Island relay (UB, inside a domain): rank (d, l) rebroadcasts its stage-1
   block in canonical source-major order, so every island rank holds the
   full DOM-by-4 joined block.

Each rank keeps the slots owned by its own experts via a local device-side
sort, runs the grouped matmuls on the received FP4 rows exactly like the
flat MC2 dispatch contract (quant_mode=4), scatters the weighted GMM2 output
onto the canonical rows, and merges with two reduce-scatters: the island one
returns each rank its own lane block, and the lane one across domains
returns each rank its own token rows.

The canonical layout is lane-major, ``row = (lane*DOM + src_domain)*M + r``,
so both reduce-scatter chunks are contiguous and no all-reduce is needed.

Every tensor shape is static and every data-dependent value stays on device,
so decode runs under FULL_DECODE_ONLY cudagraph replay without host
synchronization.
"""

from dataclasses import dataclass

import torch
import torch.distributed as dist
from vllm.distributed import get_ep_group
from vllm.triton_utils import tl, triton

# 950PR physical domain size: four ranks share one UB domain.
DOMAIN_SIZE = 4


@triton.jit
def pack_domains(
    Q,
    Scale,
    IDs,
    Weights,
    Active,
    Send,
    SelfPacket,
    JoinedQ,
    JoinedScale,
    JoinedID,
    JoinedWeight,
    M: tl.constexpr,
    W: tl.constexpr,
    S: tl.constexpr,
    K: tl.constexpr,
    STRIDE: tl.constexpr,
    E: tl.constexpr,
    DOM: tl.constexpr,
    DOMAIN: tl.constexpr,
    LANE: tl.constexpr,
    BW: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    TAIL: tl.constexpr,
):
    row = tl.program_id(0)
    dest = tl.program_id(1)
    col = tl.arange(0, BW)
    sc = tl.arange(0, BS)
    slot = tl.arange(0, BK)
    active = tl.load(Active + row).to(tl.int1)
    ids = tl.load(IDs + row * K + slot, slot < K, other=-1)
    owned = active & (slot < K) & (ids >= dest * E) & (ids < (dest + 1) * E)
    # Absent slots clamp to a valid expert id with zero weight: consumers
    # treat a zero routing weight as an absent slot.
    local_ids = tl.where(owned, ids - dest * E, 0)
    weights = tl.load(Weights + row * K + slot, owned, other=0.0)
    has_route = tl.sum(owned.to(tl.int32), 0) > 0
    q = tl.load(Q + row * W + col, (col < W) & has_route, other=0)
    scale = tl.load(Scale + row * S + sc, (sc < S) & has_route, other=0)
    if dest == DOMAIN:
        # Own rows land directly in the canonical block (the island relay
        # has no self leg) and also travel as a packet for the peers.
        index = (LANE * DOM + DOMAIN) * M + row
        tl.store(JoinedQ + index * W + col, q, col < W)
        tl.store(JoinedScale + index * S + sc, scale, sc < S)
        tl.store(JoinedID + index * K + slot, local_ids, slot < K)
        tl.store(JoinedWeight + index * K + slot, weights.to(tl.float32, bitcast=True), slot < K)
        packet = SelfPacket + row * STRIDE
        tl.store(packet + col, q, col < W)
        tl.store(packet + W + sc, scale, sc < S)
        tl.store(packet + W + S + slot, local_ids, slot < K)
        tl.store(packet + W + S + K + slot, weights.to(tl.int32, bitcast=True), slot < K)
        if STRIDE != W + S + 2 * K:
            pad = tl.arange(0, TAIL)
            tl.store(packet + W + S + 2 * K + pad, 0, pad < STRIDE - W - S - 2 * K)
    else:
        peer = dest - (dest > DOMAIN).to(tl.int32)
        packet = Send + (peer * M + row) * STRIDE
        tl.store(packet + col, q, col < W)
        tl.store(packet + W + sc, scale, sc < S)
        tl.store(packet + W + S + slot, local_ids, slot < K)
        tl.store(packet + W + S + K + slot, weights.to(tl.int32, bitcast=True), slot < K)
        if STRIDE != W + S + 2 * K:
            pad = tl.arange(0, TAIL)
            tl.store(packet + W + S + 2 * K + pad, 0, pad < STRIDE - W - S - 2 * K)


@triton.jit
def unpack_domains(
    Recv,
    JoinedQ,
    JoinedScale,
    JoinedID,
    JoinedWeight,
    M: tl.constexpr,
    W: tl.constexpr,
    S: tl.constexpr,
    K: tl.constexpr,
    STRIDE: tl.constexpr,
    LOCAL: tl.constexpr,
    SEG: tl.constexpr,
    SRC_STRIDE: tl.constexpr,
    BASE: tl.constexpr,
    BW: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
):
    """De-interleave packet rows into the canonical joined block.

    Segment ``peer`` holds ``SEG`` packet rows from rank
    ``peer + (peer >= LOCAL)``; packet row ``i`` of a segment lands at
    ``source * SRC_STRIDE + BASE + i``. The stage-1 call uses SEG=M (peer
    rows are the peer's own tokens, source dimension is the peer domain) and
    the relay call uses SEG=dom*M (segment rows are already source-major, the
    source dimension is the peer lane).
    """
    row = tl.program_id(0)
    peer = tl.program_id(1)
    source = peer + (peer >= LOCAL).to(tl.int32)
    packet = Recv + (peer * SEG + row) * STRIDE
    index = source * SRC_STRIDE + BASE + row
    col = tl.arange(0, BW)
    sc = tl.arange(0, BS)
    slot = tl.arange(0, BK)
    q = tl.load(packet + col, col < W, other=0)
    scale = tl.load(packet + W + sc, sc < S, other=0)
    ids = tl.load(packet + W + S + slot, slot < K, other=0)
    weights = tl.load(packet + W + S + K + slot, slot < K, other=0)
    tl.store(JoinedQ + index * W + col, q, col < W)
    tl.store(JoinedScale + index * S + sc, scale, sc < S)
    tl.store(JoinedID + index * K + slot, ids, slot < K)
    tl.store(JoinedWeight + index * K + slot, weights.to(tl.float32, bitcast=True), slot < K)


@triton.jit
def count_owned_slots(IDS, WEI, COUNTS, LOCAL, K: tl.constexpr, E: tl.constexpr, E_ALL: tl.constexpr, BK: tl.constexpr):
    """Per-expert counts of the joined slots whose owner is this rank."""
    row = tl.program_id(0)
    slot = tl.arange(0, BK)
    inb = slot < K
    ids = tl.load(IDS + row * K + slot, inb, other=-1)
    weights = tl.load(WEI + row * K + slot, inb, other=0.0)
    # Zero routing weight marks an absent slot (see pack_domains).
    owned = inb & (weights != 0.0) & (ids >= 0) & (ids < E_ALL) & ((ids // E) == LOCAL)
    expert = ids % E
    tl.atomic_add(COUNTS + expert, 1, mask=owned)


@triton.jit
def fill_owned_slots(
    IDS, WEI, PREFIX, CURSOR, PROW, PSLOT, LOCAL, K: tl.constexpr, E: tl.constexpr, E_ALL: tl.constexpr, BK: tl.constexpr
):
    """Place owned slots per expert: slot i of expert e lands at prefix[e]+rank."""
    row = tl.program_id(0)
    slot = tl.arange(0, BK)
    inb = slot < K
    ids = tl.load(IDS + row * K + slot, inb, other=-1)
    weights = tl.load(WEI + row * K + slot, inb, other=0.0)
    owned = inb & (weights != 0.0) & (ids >= 0) & (ids < E_ALL) & ((ids // E) == LOCAL)
    expert = ids % E
    offset = tl.atomic_add(CURSOR + expert, 1, mask=owned)
    dest = tl.load(PREFIX + expert, mask=owned, other=0) + offset
    tl.store(PROW + dest, row.to(tl.int64), mask=owned)
    tl.store(PSLOT + dest, slot, mask=owned)


@triton.jit
def scatter_partial(
    Y, PROW, PSLOT, WEI, GROUP_LIST, P, W: tl.constexpr, K: tl.constexpr, VALID_IDX: tl.constexpr, BLK: tl.constexpr
):
    """P[joined_row] += y[i] * routing_weight for every valid GMM output row."""
    i = tl.program_id(0)
    valid = tl.load(GROUP_LIST + VALID_IDX)
    if i < valid:
        row = tl.load(PROW + i)
        slot = tl.load(PSLOT + i)
        weight = tl.load(WEI + row * K + slot)
        col = tl.arange(0, BLK)
        for offset in range(0, W, BLK):
            index = offset + col
            mask = index < W
            value = tl.load(Y + i * W + index, mask, other=0.0)
            tl.atomic_add(P + row * W + index, value.to(tl.float32) * weight, mask=mask)


@dataclass(frozen=True)
class DomainGroups:
    domain: int
    lane: int
    ep_size: int
    dom: int
    team: str
    link: dist.ProcessGroup
    island: dist.ProcessGroup

    @classmethod
    def create(cls):
        # The EP group (DP*PCP*TP ranks) is a contiguous block of physical
        # ranks, so its four-rank chunks coincide with the UB domains even
        # when the global world holds several EP groups (PP stages).
        ep = get_ep_group()
        ep_ranks = list(ep.ranks)
        ep_size = len(ep_ranks)
        if ep_size % DOMAIN_SIZE:
            raise ValueError(
                f"Domain EP requires an EP world that is a multiple of {DOMAIN_SIZE} "
                f"contiguous physical ranks on one host, got {ep_size}"
            )
        dom = ep_size // DOMAIN_SIZE
        domain, lane = divmod(ep_ranks.index(dist.get_rank()), DOMAIN_SIZE)
        if ep_size == DOMAIN_SIZE:
            # Single-domain EP: the EP group itself is the island group.
            island = ep.device_group
        else:
            # Every rank creates all groups in the same order, even when
            # outside the group.
            island = None
            for index in range(dom):
                start = index * DOMAIN_SIZE
                group = dist.new_group(ep_ranks[start : start + DOMAIN_SIZE], backend="hccl")
                if index == domain:
                    island = group
        link = None
        if dom > 1:
            # Same-lane ranks across domains; unused when the whole EP group
            # fits one UB domain.
            link = dist.new_group(ep_ranks[lane::DOMAIN_SIZE], backend="hccl")
        team = island._get_backend(torch.device("npu")).get_hccl_comm_name(lane)
        return cls(domain, lane, ep_size, dom, team, link, island)


class DomainTransport:
    """Two-hop exchange of fixed-capacity FP4 token packets.

    Packets hold ``width`` FP4 elements per token (``width/4`` int32 words)
    plus ``width/128`` E8M0 scale bytes (``width/128/4`` words) and the
    routing slot words; the wire capacity stays fixed so graph replay works
    for arbitrary router output without host synchronization.
    """

    def __init__(self, groups, rows, width, topk, experts, device):
        ep_size, dom = groups.ep_size, groups.dom
        if not (experts % ep_size == 0 and rows > 0 and width % 128 == 0 and 0 < topk <= 16):
            raise ValueError("Expected positive rows, domain-aligned experts, MX-aligned width and top-k <= 16")
        self.groups = groups
        self.rows = rows
        self.width = width
        self.topk = topk
        self.experts = experts // dom
        self.rank_experts = experts // ep_size
        # FP4 packs two elements per byte (width/2 bytes = width/8 int32
        # words per token row); scales cover ``width/32`` E8M0 bytes per
        # token (``maybe_normalize_mxfp_scale_layout`` reshapes the joined
        # scale into the (rows, width/64, 2) GMM1 contract).
        self.q_words = width // 8
        self.scale_words = width // 128
        packet_words = self.q_words + self.scale_words + 2 * topk
        self.stride = triton.cdiv(packet_words, 8) * 8
        self.joined_rows = DOMAIN_SIZE * dom * rows
        self.block_rows = dom * rows
        self.splits = [0 if domain == groups.domain else rows for domain in range(dom)]
        self.relay_splits = [0 if lane == groups.lane else self.block_rows for lane in range(DOMAIN_SIZE)]
        self.send = torch.empty(((dom - 1) * rows, self.stride), device=device, dtype=torch.int32)
        self.recv = torch.empty_like(self.send)
        self.self_packet = torch.empty((rows, self.stride), device=device, dtype=torch.int32)
        self.cpk = torch.empty((self.block_rows, self.stride), device=device, dtype=torch.int32)
        self.relay_send = torch.empty(((DOMAIN_SIZE - 1) * self.block_rows, self.stride), device=device, dtype=torch.int32)
        self.relay_recv = torch.empty_like(self.relay_send)
        self.joined_q = torch.empty((self.joined_rows, width // 2), device=device, dtype=torch.uint8)
        self.joined_scale = torch.empty((self.joined_rows, self.scale_words), device=device, dtype=torch.int32)
        self.ids = torch.empty((self.joined_rows, topk), device=device, dtype=torch.int32)
        self.weights = torch.empty_like(self.ids, dtype=torch.float32)
        self.all_active = torch.ones((rows,), device=device, dtype=torch.bool)
        # Local expert routing: after the relay every island rank holds all
        # joined rows, so the owned subset is a device-side sort with fixed
        # shapes and no further traffic.
        self.perm_rows = self.joined_rows * topk
        self.perm_row = torch.zeros((self.perm_rows,), device=device, dtype=torch.int64)
        self.perm_slot = torch.zeros((self.perm_rows,), device=device, dtype=torch.int32)
        self.counts = torch.zeros((self.rank_experts,), device=device, dtype=torch.int32)
        self.cursor = torch.zeros_like(self.counts)
        # Kernel constexprs derived from the domain layout. Joined ids are
        # domain-local expert ids bounded by the per-domain expert count.
        self.owned_args = (self.topk, self.rank_experts, self.experts, self.topk)

    def prepare(self, hidden_fp4, scale, ids, weights, active=None):
        if active is None:
            active = self.all_active
        q_words = self.q_words
        scale_words = self.scale_words
        topk = self.topk
        common = (self.rows, q_words, scale_words, topk, self.stride)
        blocks = tuple(triton.next_power_of_2(max(1, size)) for size in (q_words, scale_words, topk))
        tail = triton.next_power_of_2(max(1, self.stride - q_words - scale_words - 2 * topk))
        joined = (self.joined_q.view(torch.int32), self.joined_scale, self.ids, self.weights)
        # Stage 1: lane exchange. Packets carry FP4 rows plus E8M0 scales;
        # the peer's own tokens arrive as packets.
        dom = self.groups.dom
        pack_domains[(self.rows, dom)](
            hidden_fp4.contiguous().view(torch.int32),
            scale.contiguous().view(torch.int32),
            ids.int().contiguous(),
            weights.float().contiguous(),
            active,
            self.send,
            self.self_packet,
            *joined,
            *common,
            self.experts,
            dom,
            self.groups.domain,
            self.groups.lane,
            *blocks,
            tail,
        )
        if dom > 1:
            dist.all_to_all_single(self.recv, self.send, self.splits, self.splits, group=self.groups.link)
            unpack_domains[(self.rows, dom - 1)](
                self.recv,
                *joined,
                *common,
                self.groups.domain,
                self.rows,
                self.rows,
                self.groups.lane * self.block_rows,
                *blocks,
            )
        # Stage 2: island relay. Rebuild the stage-1 block in canonical
        # source-major packet order, then rebroadcast it on the island so
        # every island rank holds all four lane blocks.
        d = self.groups.domain
        self.cpk[d * self.rows : (d + 1) * self.rows] = self.self_packet
        for j in range(dom - 1):
            jd = j + 1 if j >= d else j
            self.cpk[jd * self.rows : (jd + 1) * self.rows] = self.recv[j * self.rows : (j + 1) * self.rows]
        self.relay_send.view(DOMAIN_SIZE - 1, self.block_rows, self.stride).copy_(self.cpk.unsqueeze(0))
        dist.all_to_all_single(
            self.relay_recv, self.relay_send, self.relay_splits, self.relay_splits, group=self.groups.island
        )
        unpack_domains[(self.block_rows, DOMAIN_SIZE - 1)](
            self.relay_recv,
            *joined,
            *(self.block_rows, q_words, scale_words, topk, self.stride),
            self.groups.lane,
            self.block_rows,
            self.block_rows,
            0,
            *blocks,
        )
        return self.joined_q, self.joined_scale, self.ids, self.weights

    def route_local(self, ids, weights):
        """Sort the slots owned by this rank per expert, all on device.

        After the relay the four island ranks hold identical canonical row
        blocks, so no island traffic is needed: each rank keeps its own
        expert subset. Returns (perm_row, perm_slot, group_list) with the
        group list as the cumsum layout the grouped matmuls consume.
        """
        self.counts.zero_()
        self.cursor.zero_()
        count_owned_slots[(self.joined_rows,)](
            ids,
            weights,
            self.counts,
            self.groups.lane,
            *self.owned_args,
        )
        cumsum = torch.cumsum(self.counts, dim=0)
        prefix = cumsum - self.counts
        fill_owned_slots[(self.joined_rows,)](
            ids,
            weights,
            prefix,
            self.cursor,
            self.perm_row,
            self.perm_slot,
            self.groups.lane,
            *self.owned_args,
        )
        # Grouped-matmul ops take the group list in int64.
        return self.perm_row, self.perm_slot, cumsum.to(torch.int64)

    def gather_tokens(self, joined_q, perm_row):
        # Stale entries beyond the valid prefix keep last step's in-range row
        # indices: garbage rows are never computed (outside the group list)
        # and never scattered back (guarded by the valid count).
        return joined_q.index_select(0, perm_row)

    def island_combine(self, y, perm_row, perm_slot, group_list):
        """Weight, scatter and reduce-scatter the GMM2 output onto lanes.

        Each rank's partial covers only its owned slots. The canonical
        layout is lane-major, so the island reduce-scatter returns each rank
        exactly its own lane block (the sum over the four island ranks'
        contributions) instead of the full all-reduced block.
        """
        partial = torch.zeros((self.joined_rows, self.width), device=y.device, dtype=torch.float32)
        scatter_partial[(y.shape[0],)](
            y,
            perm_row,
            perm_slot,
            self.weights,
            group_list,
            partial,
            self.width,
            self.topk,
            self.rank_experts - 1,
            1024,
        )
        summed = partial.to(torch.bfloat16)
        lane_block = torch.empty((self.block_rows, self.width), device=y.device, dtype=torch.bfloat16)
        dist.reduce_scatter_tensor(lane_block, summed, group=self.groups.island)
        return lane_block

    def finish(self, lane_block):
        if self.groups.dom == 1:
            # Single-domain EP: the island reduce-scatter already returned
            # this rank's own token rows; nothing crosses domains.
            return lane_block
        # The lane reduce-scatter chunks are the lane blocks of the canonical
        # layout: this rank receives exactly its own token rows.
        output = torch.empty((self.rows, self.width), device=lane_block.device, dtype=torch.bfloat16)
        dist.reduce_scatter_tensor(output, lane_block, group=self.groups.link)
        return output
