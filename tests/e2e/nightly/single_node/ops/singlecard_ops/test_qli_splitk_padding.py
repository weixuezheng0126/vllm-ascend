# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.utils import AscendDeviceType, enable_custom_op, get_ascend_device_type


@pytest.mark.parametrize("heads", [32, 64])
@torch.inference_mode()
def test_mode4_replay_refreshes_empty_requests_without_disabling_other_requests(heads):
    """Compare the batch against independent requests, including exact-score ties.

    Physical TND rows remain constant while an empty-K graph dummy alternates
    between requests. Poison the output before replay so stale padding cannot
    pass. The all-empty case also checks the physical TND output span.
    """
    if get_ascend_device_type() != AscendDeviceType.A3:
        pytest.skip("requires the A3 candidate QLI operator stack")
    assert enable_custom_op()
    torch.manual_seed(71)
    rows, requests, query_rows, page, heads_dim = 12, 2, 6, 128, 128
    pages_per_request, topk, blocks = 512, 512, 2048
    device = "npu"
    query = torch.empty((rows, heads, heads_dim), dtype=torch.int8, device=device)
    weights = torch.empty((rows, heads), dtype=torch.float16, device=device)
    query_scale = torch.full_like(weights, 0.01)
    key = torch.randint(
        -8, 9, (requests * pages_per_request, page + 32, 1, heads_dim), dtype=torch.int8, device=device
    )[:, :page]
    key_scale = torch.full((requests * pages_per_request, page, 1), 0.01, dtype=torch.float16, device=device)
    table = torch.arange(requests * pages_per_request, dtype=torch.int32, device=device).view(requests, -1)
    offsets = torch.tensor([0, query_rows, rows], dtype=torch.int32, device=device)
    lengths = torch.zeros(requests, dtype=torch.int32, device=device)
    candidates = torch.arange(blocks, dtype=torch.int32, device=device).view(1, 1, -1).repeat(rows, 1, 1)
    metadata = torch.empty(1024, dtype=torch.int32, device=device)

    def make_metadata(cu, used, batch):
        return torch.ops._C_ascend.npu_quant_lightning_indexer_v2_metadata(
            heads,
            1,
            heads_dim,
            topk,
            2,
            cu_seqlens_q=cu,
            seqused_k=used,
            batch_size=batch,
            max_seqlen_q=query_rows,
            max_seqlen_k=65536,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=1,
        )

    def run(q, w, scales, cu, used, bt, md, allowed):
        return torch.ops._C_ascend.npu_quant_lightning_indexer_v3(
            q,
            key,
            w,
            scales,
            key_scale,
            topk,
            2,
            cu_seqlens_q=cu,
            seqused_k=used,
            block_table=bt,
            metadata=md,
            max_seqlen_q=query_rows,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=1,
            candidate_mode=4,
            candidate_topk_blocks=blocks,
            candidate_block_size=8,
            candidate_topk_index=allowed,
        )[0]

    lengths.fill_(65536)
    metadata.copy_(make_metadata(offsets, lengths, requests))
    query.random_(-8, 9)
    weights.uniform_(-1, 1)
    one_offsets = torch.tensor([0, query_rows], dtype=torch.int32, device=device)
    banks = []
    for bank, used in enumerate(([65536, 0], [0, 65536], [65536, 65536], [0, 0], [2048, 65536])):
        lengths.copy_(torch.tensor(used, dtype=torch.int32))
        metadata.copy_(make_metadata(offsets, lengths, requests))
        query.random_(-8, 9)
        weights.uniform_(-1, 1)
        if bank == 1:
            weights.zero_()
        expected = []
        for request in range(requests):
            section = slice(request * query_rows, (request + 1) * query_rows)
            request_lengths = lengths[request : request + 1]
            expected.append(
                run(
                    query[section],
                    weights[section],
                    query_scale[section],
                    one_offsets,
                    request_lengths,
                    table[request : request + 1],
                    make_metadata(one_offsets, request_lengths, 1),
                    candidates[section],
                )
            )
        reference = torch.cat(expected).cpu().sort().values
        banks.append((query.clone(), weights.clone(), lengths.clone(), metadata.clone(), reference))
    # Build all eager references first. The replay section only updates stable
    # inputs and executes the captured graph, as the model runner does.
    for _ in range(2):
        run(query, weights, query_scale, offsets, lengths, table, metadata, candidates)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = run(query, weights, query_scale, offsets, lengths, table, metadata, candidates)
    graph.replay()
    torch.npu.synchronize()
    for bank_query, bank_weights, bank_lengths, bank_metadata, reference in banks:
        query.copy_(bank_query)
        weights.copy_(bank_weights)
        lengths.copy_(bank_lengths)
        metadata.copy_(bank_metadata)
        output.fill_(-1234567)
        graph.replay()
        torch.npu.synchronize()
        # The model sorts selected positions before attention. Compare that
        # observable order while requiring identical token sets at score ties.
        torch.testing.assert_close(output.cpu().sort().values, reference, rtol=0, atol=0)
