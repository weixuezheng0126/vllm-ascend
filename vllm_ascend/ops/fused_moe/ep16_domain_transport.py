# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""昇腾 950PR 上用两级 MX 量化包实现 EP8 和 EP16 分发。

每个 UB 域固定有四个 rank，EP8 和 EP16 分别有两个和四个域。先向
目标域中同一 lane 的 rank 发送固定容量 FP4 包，再在 UB 域内转发。
合并时按相反顺序做两次 reduce-scatter。统一行号是
``(lane * num_domains + src_domain) * rows + row``，两次切分都连续。
路由值留在设备上，图回放时每个缓冲区的形状固定。
"""

from dataclasses import dataclass

import torch
import torch.distributed as dist
from vllm.triton_utils import tl, triton

DOMAIN_SIZE = 4
SUPPORTED_EP_SIZES = (8, 16)
MAX_LOCAL_ROWS = 96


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
    PACK_ALL: tl.constexpr,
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
    if PACK_ALL:
        # EP8 的两个等长分段：交换后直接按源域排列，包括本域。
        packet = Send + (dest * M + row) * STRIDE
    elif dest == DOMAIN:
        # Own rows land directly in the canonical block (the island relay
        # has no self leg) and also travel as a packet for the peers.
        index = (LANE * DOM + DOMAIN) * M + row
        tl.store(JoinedQ + index * W + col, q, col < W)
        tl.store(JoinedScale + index * S + sc, scale, sc < S)
        tl.store(JoinedID + index * K + slot, local_ids, slot < K)
        tl.store(JoinedWeight + index * K + slot, weights.to(tl.float32, bitcast=True), slot < K)
        packet = SelfPacket + row * STRIDE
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
    SKIP_LOCAL: tl.constexpr,
):
    """De-interleave packet rows into the canonical joined block.

    Segment ``peer`` holds ``SEG`` packet rows from rank
    ``peer + (peer >= LOCAL)``; packet row ``i`` of a segment lands at
    ``source * SRC_STRIDE + BASE + i``. The stage-1 call uses SEG=M (peer
    rows are the peer's own tokens, source dimension is the peer domain) and
    the relay call uses SEG=num_domains*M (segment rows are already source-major, the
    source dimension is the peer lane).
    """
    row = tl.program_id(0)
    peer = tl.program_id(1)
    source = peer + (peer >= LOCAL).to(tl.int32) if SKIP_LOCAL else peer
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
def count_owned_slots(IDS, WEI, COUNTS, LOCAL, K: tl.constexpr, E: tl.constexpr, BK: tl.constexpr):
    """Per-expert counts of the joined slots whose owner is this rank."""
    row = tl.program_id(0)
    slot = tl.arange(0, BK)
    inb = slot < K
    ids = tl.load(IDS + row * K + slot, inb, other=-1)
    weights = tl.load(WEI + row * K + slot, inb, other=0.0)
    # Zero routing weight marks an absent slot (see pack_domains).
    owned = inb & (weights != 0.0) & (ids >= 0) & ((ids // E) == LOCAL)
    expert = ids % E
    tl.atomic_add(COUNTS + expert, 1, mask=owned)


@triton.jit
def fill_owned_slots(IDS, WEI, PREFIX, CURSOR, PROW, PSLOT, LOCAL, K: tl.constexpr, E: tl.constexpr, BK: tl.constexpr):
    """Place owned slots per expert: slot i of expert e lands at prefix[e]+rank."""
    row = tl.program_id(0)
    slot = tl.arange(0, BK)
    inb = slot < K
    ids = tl.load(IDS + row * K + slot, inb, other=-1)
    weights = tl.load(WEI + row * K + slot, inb, other=0.0)
    owned = inb & (weights != 0.0) & (ids >= 0) & ((ids // E) == LOCAL)
    expert = ids % E
    offset = tl.atomic_add(CURSOR + expert, 1, mask=owned)
    dest = tl.load(PREFIX + expert, mask=owned, other=0) + offset
    tl.store(PROW + dest, row.to(tl.int64), mask=owned)
    tl.store(PSLOT + dest, slot, mask=owned)


@triton.jit
def scatter_partial(
    Y,
    PROW,
    PSLOT,
    WEI,
    GROUP_LIST,
    P,
    W: tl.constexpr,
    K: tl.constexpr,
    E: tl.constexpr,
    BLK: tl.constexpr,
):
    """P[joined_row] += y[i] * routing_weight for every valid GMM output row."""
    i = tl.program_id(0)
    valid = tl.load(GROUP_LIST + E - 1)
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
    ep_size: int
    domain: int
    lane: int
    link: dist.ProcessGroup
    island: dist.ProcessGroup

    @classmethod
    def create(cls):
        ep_size = dist.get_world_size()
        if ep_size not in SUPPORTED_EP_SIZES:
            raise ValueError("分域 MC2 只支持单机连续布局的 EP8 和 EP16")
        domain, lane = divmod(dist.get_rank(), DOMAIN_SIZE)
        # Every rank creates all groups in the same order, even when outside the group.
        for index in range(ep_size // DOMAIN_SIZE):
            start = index * DOMAIN_SIZE
            group = dist.new_group(list(range(start, start + DOMAIN_SIZE)), backend="hccl")
            if index == domain:
                island = group
        for index in range(DOMAIN_SIZE):
            group = dist.new_group(list(range(index, ep_size, DOMAIN_SIZE)), backend="hccl")
            if index == lane:
                link = group
        return cls(ep_size, domain, lane, link, island)


class DomainTransport:
    """Two-hop exchange of fixed-capacity FP4 token packets.

    Packets hold ``width`` FP4 elements per token (``width/8`` int32 words)
    plus ``width/32`` E8M0 scale bytes (``width/128`` words) and the
    routing slot words; the wire capacity stays fixed so graph replay works
    for arbitrary router output without host synchronization.
    """

    def __init__(self, groups, rows, width, topk, experts, device):
        if not (experts > 0 and experts % groups.ep_size == 0 and rows > 0 and width % 128 == 0 and 0 < topk <= 16):
            raise ValueError("分域 MC2 要求线性专家分布、非空输入、MX 对齐宽度及 top-k <= 16")
        self.groups = groups
        self.rows = rows
        self.width = width
        self.topk = topk
        num_domains = self.num_domains = groups.ep_size // DOMAIN_SIZE
        self.experts = experts // num_domains
        self.rank_experts = experts // groups.ep_size
        # FP4 packs two elements per byte (width/2 bytes = width/8 int32
        # words per token row); scales cover ``width/32`` E8M0 bytes per
        # token (``maybe_normalize_mxfp_scale_layout`` reshapes the joined
        # scale into the (rows, width/64, 2) GMM1 contract).
        self.q_words = width // 8
        self.scale_words = width // 128
        packet_words = self.q_words + self.scale_words + 2 * topk
        self.stride = triton.cdiv(packet_words, 8) * 8
        self.joined_rows = groups.ep_size * rows
        self.block_rows = num_domains * rows
        self.direct_packets = groups.ep_size == 8
        self.splits = [0 if domain == groups.domain else rows for domain in range(num_domains)]
        self.relay_splits = [0 if lane == groups.lane else self.block_rows for lane in range(DOMAIN_SIZE)]
        lane_segments = num_domains if self.direct_packets else num_domains - 1
        self.send = torch.empty((lane_segments * rows, self.stride), device=device, dtype=torch.int32)
        self.recv = torch.empty_like(self.send)
        if self.direct_packets:
            self.self_packet = self.send  # PACK_ALL 时内核不访问这个参数。
            self.relay_recv = torch.empty((self.joined_rows, self.stride), device=device, dtype=torch.int32)
        else:
            self.self_packet = torch.empty((rows, self.stride), device=device, dtype=torch.int32)
            self.cpk = torch.empty((self.block_rows, self.stride), device=device, dtype=torch.int32)
            self.relay_send = torch.empty(
                ((DOMAIN_SIZE - 1) * self.block_rows, self.stride), device=device, dtype=torch.int32
            )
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
        pack_domains[(self.rows, self.num_domains)](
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
            self.num_domains,
            self.groups.domain,
            self.groups.lane,
            *blocks,
            tail,
            self.direct_packets,
        )
        if self.direct_packets:
            # 每个 lane 收齐两个源域，然后在域内直接汇集四个 lane。
            # 收到的全量包已按 lane、源域排列，只需一次解包。
            dist.all_to_all_single(self.recv, self.send, group=self.groups.link)
            dist.all_gather_into_tensor(self.relay_recv, self.recv, group=self.groups.island)
            unpack_domains[(self.block_rows, DOMAIN_SIZE)](
                self.relay_recv,
                *joined,
                *(self.block_rows, q_words, scale_words, topk, self.stride),
                self.groups.lane,
                self.block_rows,
                self.block_rows,
                0,
                *blocks,
                False,
            )
            return self.joined_q, self.joined_scale, self.ids, self.weights
        dist.all_to_all_single(self.recv, self.send, self.splits, self.splits, group=self.groups.link)
        unpack_domains[(self.rows, self.num_domains - 1)](
            self.recv,
            *joined,
            *common,
            self.groups.domain,
            self.rows,
            self.rows,
            self.groups.lane * self.block_rows,
            *blocks,
            True,
        )
        # Stage 2: island relay. Rebuild the stage-1 block in canonical
        # source-major packet order, then rebroadcast it on the island so
        # every island rank holds all four lane blocks.
        d = self.groups.domain
        self.cpk[d * self.rows : (d + 1) * self.rows] = self.self_packet
        for j in range(self.num_domains - 1):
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
            True,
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
        block_topk = triton.next_power_of_2(self.topk)
        count_owned_slots[(self.joined_rows,)](
            ids,
            weights,
            self.counts,
            self.groups.lane,
            self.topk,
            self.rank_experts,
            block_topk,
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
            self.topk,
            self.rank_experts,
            block_topk,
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
            self.rank_experts,
            1024,
        )
        summed = partial.to(torch.bfloat16)
        lane_block = torch.empty((self.block_rows, self.width), device=y.device, dtype=torch.bfloat16)
        dist.reduce_scatter_tensor(lane_block, summed, group=self.groups.island)
        return lane_block

    def finish(self, lane_block):
        # The lane reduce-scatter chunks are the lane blocks of the canonical
        # layout: this rank receives exactly its own token rows.
        output = torch.empty((self.rows, self.width), device=lane_block.device, dtype=torch.bfloat16)
        dist.reduce_scatter_tensor(output, lane_block, group=self.groups.link)
        return output
