# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ops.fused_moe import ep16_dispatcher
from vllm_ascend.ops.fused_moe import ep16_domain_transport as transport
from vllm_ascend.quantization.quant_type import QuantType


@pytest.mark.parametrize(("ep_size", "rank"), [(size, rank) for size in (8, 16) for rank in range(size)])
def test_every_rank_creates_domain_groups_in_the_same_order(monkeypatch, ep_size, rank):
    expected = [
        tuple(range(start, start + transport.DOMAIN_SIZE)) for start in range(0, ep_size, transport.DOMAIN_SIZE)
    ]
    expected += [tuple(range(lane, ep_size, transport.DOMAIN_SIZE)) for lane in range(transport.DOMAIN_SIZE)]

    created = []
    monkeypatch.setattr(transport.dist, "get_world_size", lambda: ep_size)
    monkeypatch.setattr(transport.dist, "get_rank", lambda: rank)

    def new_group(ranks, backend):
        assert backend == "hccl"
        created.append(tuple(ranks))
        return tuple(ranks)

    monkeypatch.setattr(transport.dist, "new_group", new_group)
    groups = transport.DomainGroups.create()
    domain, lane = divmod(rank, transport.DOMAIN_SIZE)

    assert created == expected
    assert groups.ep_size == ep_size
    assert groups.island == expected[domain]
    assert groups.link == expected[ep_size // transport.DOMAIN_SIZE + lane]


@pytest.mark.parametrize("ep_size", [1, 4, 12, 32])
def test_unsupported_ep_size_rejected_before_group_creation(monkeypatch, ep_size):
    monkeypatch.setattr(transport.dist, "get_world_size", lambda: ep_size)

    def unexpected_group_creation(*args, **kwargs):
        pytest.fail("unsupported topology must not create collective groups")

    monkeypatch.setattr(transport.dist, "new_group", unexpected_group_creation)
    with pytest.raises(ValueError, match="EP8.*EP16"):
        transport.DomainGroups.create()


@pytest.mark.parametrize(
    ("rows", "width", "topk", "experts"),
    [(0, 128, 8, 256), (3, 127, 8, 256), (3, 128, 17, 256), (3, 128, 8, 255)],
)
def test_invalid_packet_shape_rejected_before_buffer_allocation(rows, width, topk, experts):
    with pytest.raises(ValueError):
        transport.DomainTransport(SimpleNamespace(ep_size=8), rows, width, topk, experts, "cpu")


@pytest.mark.parametrize("ep_size", [8, 16])
@pytest.mark.parametrize("quant_type", [QuantType.W4A4MXFP, QuantType.W4A8MXFP, QuantType.W8A8MXFP])
def test_domain_transport_checks_activation_quantization(monkeypatch, ep_size, quant_type):
    dispatcher = object.__new__(ep16_dispatcher.EP16TokenDispatcher)
    dispatcher.domain_groups = SimpleNamespace(ep_size=ep_size)
    dispatcher.global_bs = 0
    monkeypatch.setattr(dispatcher, "get_dispatch_mc2_kwargs", lambda _: {"moe_expert_num": 256, "quant_mode": 4})
    item = SimpleNamespace(
        hidden_states=torch.empty((3, 128), dtype=torch.bfloat16),
        topk_ids=torch.zeros((3, 8), dtype=torch.int32),
        routing=SimpleNamespace(global_redundant_expert_num=0),
        quant=SimpleNamespace(quant_type=quant_type),
    )

    class PacketPathReached(Exception):
        pass

    def check_fp4_packet_construction(*args, **kwargs):
        if quant_type == QuantType.W4A4MXFP:
            raise PacketPathReached
        pytest.fail("FP8 activations must not enter the FP4 packet path")

    monkeypatch.setattr(ep16_dispatcher, "DomainTransport", check_fp4_packet_construction)
    fallback = object()
    monkeypatch.setattr(ep16_dispatcher.TokenDispatcherWithMC2, "token_dispatch", lambda *_: fallback)

    if quant_type == QuantType.W4A4MXFP:
        with pytest.raises(PacketPathReached):
            dispatcher.token_dispatch(item)
    elif ep_size == 8:
        with pytest.raises(ValueError, match="EP8"):
            dispatcher.token_dispatch(item)
    else:
        assert dispatcher.token_dispatch(item) is fallback
