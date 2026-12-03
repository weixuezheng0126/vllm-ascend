# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend 950PR grouped-EP dispatch as a one-shot FP4 packet exchange.

The MoE input is token-split across the EP group, so a token on rank ``s``
can route to experts owned by any rank. The exchange rides a single
EP-world-wide communicator — for single-domain EP the framework EP group
itself, otherwise one dedicated HCCL group over all EP ranks — and needs no
other groups:

1. Dispatch: the source quantizes each token once (``npu_dynamic_mx_quant``)
   and packs fixed-capacity FP4 packets per destination rank — every rank
   receives ``rows`` packets from every peer carrying the FP4 rows, E8M0
   scales and routing slots routed to that rank's experts — and one
   ``all_to_all_single`` lands each packet on its owner. Expert ownership
   is static, so no relay hop is needed.
2. Combine: each rank scatters its weighted GMM2 output onto canonical rows
   laid out by source rank, ``row = src_rank * rows + r``, and one
   ``reduce_scatter_tensor`` returns each rank exactly its own token rows
   (the sum of every rank's contribution to them).

Each rank keeps the received slots — all owned by its own experts — via a
local device-side sort and runs the grouped matmuls on the received FP4 rows
exactly like the flat MC2 dispatch contract (quant_mode=4).

Every tensor shape is static and every data-dependent value stays on device,
so decode runs under FULL_DECODE_ONLY cudagraph replay without host
synchronization.
"""

from dataclasses import dataclass

import torch
import time
import torch.distributed as dist
import torch_npu
from datetime import timedelta
from vllm.distributed import get_ep_group
from vllm.logger import logger
from vllm.triton_utils import tl, triton

WARMUP_TIMEOUT = timedelta(seconds=60)

# 950PR physical domain size: four ranks share one UB domain. The EP world
# must be a multiple of this (the deployment invariant); the exchange itself
# treats the EP group as a flat rank list.
DOMAIN_SIZE = 4


@triton.jit
def pack_domains(
    Q,
    Scale,
    IDs,
    Weights,
    Active,
    Send,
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
    EP: tl.constexpr,
    RANK: tl.constexpr,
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
    if dest == RANK:
        # Own slots land directly in the canonical block at this rank's
        # source chunk; every other destination travels as a packet.
        index = RANK * M + row
        tl.store(JoinedQ + index * W + col, q, col < W)
        tl.store(JoinedScale + index * S + sc, scale, sc < S)
        tl.store(JoinedID + index * K + slot, local_ids, slot < K)
        tl.store(JoinedWeight + index * K + slot, weights.to(tl.float32, bitcast=True), slot < K)
    else:
        peer = dest - (dest > RANK).to(tl.int32)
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

    Segment ``peer`` holds ``SEG`` packet rows from the EP rank
    ``peer + (peer >= LOCAL)``; packet row ``i`` of a segment lands at the
    source's canonical chunk, ``source * SRC_STRIDE + BASE + i``.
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
def count_owned_slots(IDS, WEI, COUNTS, K: tl.constexpr, E: tl.constexpr, BK: tl.constexpr):
    """Per-expert counts of the received slots: every joined row arrives
    routed to this rank's experts, so ownership needs no owner test."""
    row = tl.program_id(0)
    slot = tl.arange(0, BK)
    inb = slot < K
    ids = tl.load(IDS + row * K + slot, inb, other=-1)
    weights = tl.load(WEI + row * K + slot, inb, other=0.0)
    # Zero routing weight marks an absent slot (see pack_domains).
    owned = inb & (weights != 0.0) & (ids >= 0) & (ids < E)
    tl.atomic_add(COUNTS + ids, 1, mask=owned)


@triton.jit
def fill_owned_slots(IDS, WEI, PREFIX, CURSOR, PROW, PSLOT, K: tl.constexpr, E: tl.constexpr, BK: tl.constexpr):
    """Place received slots per expert: slot i of expert e lands at prefix[e]+i."""
    row = tl.program_id(0)
    slot = tl.arange(0, BK)
    inb = slot < K
    ids = tl.load(IDS + row * K + slot, inb, other=-1)
    weights = tl.load(WEI + row * K + slot, inb, other=0.0)
    owned = inb & (weights != 0.0) & (ids >= 0) & (ids < E)
    offset = tl.atomic_add(CURSOR + ids, 1, mask=owned)
    dest = tl.load(PREFIX + ids, mask=owned, other=0) + offset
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


def _create_and_warm_group(ranks, warm, label):
    """Create a subgroup and force its HCCL comm init, with lockstep retry.

    HCCL comm init on this stack fails probabilistically (EI0015: the
    bootstrap socket exchange between the group's members races, the more
    groups already initialized the worse it gets, and one failure poisons
    the inits that follow). Probing with a tiny all-reduce right after
    creation surfaces the failure here, where it is safe to retry.

    The probe runs async with a short timeout so a failed init cannot hold a
    healthy member past the vote. The failure flag is agreed with a
    default-group all-reduce — proven reliable on this stack, unlike hccl
    barrier — so all ranks destroy and rebuild the group in lockstep and
    stay eligible for the retry. This is only sound for groups whose init
    fails symmetrically (all members see the same failure): 2-rank groups
    fail asymmetrically and poison the worker, which is why the exchange
    uses one EP-world-wide group instead of per-pair groups.
    """
    for attempt in range(5):
        logger.info("HCCL %s: attempt %d group created", label, attempt + 1)
        group = dist.new_group(ranks, backend="hccl")
        logger.info("HCCL %s: attempt %d probing", label, attempt + 1)
        failed = 0
        if dist.get_rank() in ranks:
            try:
                work = dist.all_reduce(warm, group=group, async_op=True)
                work.wait(timeout=WARMUP_TIMEOUT)
                torch_npu.npu.synchronize()
            except RuntimeError as exc:
                failed = 1
                logger.warning("HCCL warm-up of %s failed on attempt %d: %s", label, attempt + 1, str(exc)[:120])
        logger.info("HCCL %s: attempt %d probe done failed=%d", label, attempt + 1, failed)
        vote = torch.tensor([failed], dtype=torch.int32, device=torch.device("npu"))
        dist.all_reduce(vote)
        logger.info("HCCL %s: attempt %d vote=%d", label, attempt + 1, int(vote.item()))
        if int(vote.item()) == 0:
            if attempt:
                logger.info("HCCL group %s initialized after %d attempts", label, attempt + 1)
            return group
        dist.destroy_process_group(group)
        # The HCCL communicator table frees entries asynchronously at the
        # driver level; rebuilding the same ranks too quickly deadlocks on
        # a stale comm id, so give the cleanup a moment.
        time.sleep(3)
        logger.info("HCCL %s: attempt %d destroyed, rebuilding", label, attempt + 1)
    raise RuntimeError(f"HCCL group {label} failed to initialize after 5 attempts")


@dataclass(frozen=True)
class DomainGroups:
    ep_size: int
    rank: int
    group: dist.ProcessGroup

    @classmethod
    def create(cls):
        # The EP group (DP*PCP*TP ranks) is a contiguous block of physical
        # ranks, so its members coincide with whole UB domains even when the
        # global world holds several EP groups (PP stages).
        ep = get_ep_group()
        ep_ranks = list(ep.ranks)
        ep_size = len(ep_ranks)
        if ep_size % DOMAIN_SIZE:
            raise ValueError(
                f"Domain EP requires an EP world that is a multiple of {DOMAIN_SIZE} "
                f"contiguous physical ranks on one host, got {ep_size}"
            )
        rank = ep_ranks.index(dist.get_rank())
        if ep_size == DOMAIN_SIZE:
            # Single-domain EP: the framework EP group is the exchange group.
            return cls(ep_size, rank, ep.device_group)
        # One dedicated group over all EP ranks carries both the dispatch
        # all-to-all and the combine reduce-scatter. An EP-world-wide comm
        # init fails symmetrically on this stack, so the lockstep retry in
        # _create_and_warm_group can destroy and rebuild it on failure.
        warm = torch.zeros(1, dtype=torch.float32, device=torch.device("npu"))
        group = _create_and_warm_group(ep_ranks, warm, "ep-a2a")
        return cls(ep_size, rank, group)


class DomainTransport:
    """One-shot exchange of fixed-capacity FP4 token packets.

    Packets hold ``width`` FP4 elements per token (``width/4`` int32 words)
    plus ``width/128`` E8M0 scale bytes (``width/128/4`` words) and the
    routing slot words; the wire capacity stays fixed so graph replay works
    for arbitrary router output without host synchronization.
    """

    def __init__(self, groups, rows, width, topk, experts, device):
        ep_size = groups.ep_size
        if not (experts % ep_size == 0 and rows > 0 and width % 128 == 0 and 0 < topk <= 16):
            raise ValueError("Expected positive rows, EP-divisible experts, MX-aligned width and top-k <= 16")
        self.groups = groups
        self.rows = rows
        self.width = width
        self.topk = topk
        self.ep_size = ep_size
        self.rank_experts = experts // ep_size
        # FP4 packs two elements per byte (width/2 bytes = width/8 int32
        # words per token row); scales cover ``width/32`` E8M0 bytes per
        # token (``maybe_normalize_mxfp_scale_layout`` reshapes the joined
        # scale into the (rows, width/64, 2) GMM1 contract).
        self.q_words = width // 8
        self.scale_words = width // 128
        packet_words = self.q_words + self.scale_words + 2 * topk
        self.stride = triton.cdiv(packet_words, 8) * 8
        self.joined_rows = ep_size * rows
        # Zero-size self segments: the flat send/recv buffers hold only the
        # ep_size - 1 peer packet blocks.
        self.splits = [0 if r == groups.rank else rows for r in range(ep_size)]
        self.send = torch.empty(((ep_size - 1) * rows, self.stride), device=device, dtype=torch.int32)
        self.recv = torch.empty_like(self.send)
        self.joined_q = torch.empty((self.joined_rows, width // 2), device=device, dtype=torch.uint8)
        self.joined_scale = torch.empty((self.joined_rows, self.scale_words), device=device, dtype=torch.int32)
        self.ids = torch.empty((self.joined_rows, topk), device=device, dtype=torch.int32)
        self.weights = torch.empty_like(self.ids, dtype=torch.float32)
        self.all_active = torch.ones((rows,), device=device, dtype=torch.bool)
        # Local expert routing: after the exchange every received slot is
        # owned by this rank's experts, so the permuted row space is a
        # device-side sort with fixed shapes and no further traffic.
        self.perm_rows = self.joined_rows * topk
        self.perm_row = torch.zeros((self.perm_rows,), device=device, dtype=torch.int64)
        self.perm_slot = torch.zeros((self.perm_rows,), device=device, dtype=torch.int32)
        self.counts = torch.zeros((self.rank_experts,), device=device, dtype=torch.int32)
        self.cursor = torch.zeros_like(self.counts)
        # Kernel constexprs: joined ids are rank-local expert ids bounded by
        # the per-rank expert count.
        self.owned_args = (self.topk, self.rank_experts, self.topk)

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
        ep_size = self.ep_size
        # Pack per-destination packets: FP4 rows plus E8M0 scales, own slots
        # straight into the canonical block.
        pack_domains[(self.rows, ep_size)](
            hidden_fp4.contiguous().view(torch.int32),
            scale.contiguous().view(torch.int32),
            ids.int().contiguous(),
            weights.float().contiguous(),
            active,
            self.send,
            *joined,
            *common,
            self.rank_experts,
            ep_size,
            self.groups.rank,
            *blocks,
            tail,
        )
        # One all-to-all lands every packet on its owner rank.
        dist.all_to_all_single(self.recv, self.send, self.splits, self.splits, group=self.groups.group)
        unpack_domains[(self.rows, ep_size - 1)](
            self.recv,
            *joined,
            *common,
            self.groups.rank,
            self.rows,
            self.rows,
            0,
            *blocks,
        )
        return self.joined_q, self.joined_scale, self.ids, self.weights

    def route_local(self, ids, weights):
        """Sort the received slots per expert, all on device.

        Every joined row arrives routed to this rank's experts, so this is a
        plain device-side sort with fixed shapes. Returns (perm_row,
        perm_slot, group_list) with the group list as the cumsum layout the
        grouped matmuls consume.
        """
        self.counts.zero_()
        self.cursor.zero_()
        count_owned_slots[(self.joined_rows,)](
            ids,
            weights,
            self.counts,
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
            *self.owned_args,
        )
        # Grouped-matmul ops take the group list in int64.
        return self.perm_row, self.perm_slot, cumsum.to(torch.int64)

    def gather_tokens(self, joined_q, perm_row):
        # Stale entries beyond the valid prefix keep last step's in-range row
        # indices: garbage rows are never computed (outside the group list)
        # and never scattered back (guarded by the valid count).
        return joined_q.index_select(0, perm_row)

    def combine(self, y, perm_row, perm_slot, group_list):
        """Weight, scatter and reduce-scatter the GMM2 output to owners.

        Each rank's partial covers only its owned slots, scattered onto the
        canonical source-rank-major rows. The single reduce-scatter over the
        EP group sums every rank's contribution to a token and returns each
        rank exactly its own source chunk.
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
        output = torch.empty((self.rows, self.width), device=y.device, dtype=torch.bfloat16)
        dist.reduce_scatter_tensor(output, summed, group=self.groups.group)
        return output
