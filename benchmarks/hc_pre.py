# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure premix HcPre with rotating weights in an NPU graph.

Run the same command in separate baseline and candidate builds:
    python benchmarks/hc_pre.py --rows 6 12 --weight-banks 80
This is a single-operator benchmark, not an end-to-end TPOT measurement.
"""

import argparse
import json
import statistics

import torch
import torch_npu  # noqa: F401

from vllm_ascend.utils import enable_custom_op

HC_MULT = 4
HIDDEN_SIZE = 5120
HC_MIX = HC_MULT * (HC_MULT + 2)
SINKHORN_ITERS = 20
EPS = 1e-6


def positive_int(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def measure(rows, args):
    torch.manual_seed(1024)
    x = torch.randn((rows, HC_MULT, HIDDEN_SIZE), dtype=torch.bfloat16, device="npu")
    weights = [
        torch.randn((HC_MIX, HC_MULT * HIDDEN_SIZE), device="npu") / (HC_MULT * HIDDEN_SIZE) ** 0.5
        for _ in range(args.weight_banks)
    ]
    scale = torch.ones(3, device="npu")
    base = torch.zeros(HC_MIX, device="npu")
    pre_mix = torch.rand((rows, HC_MULT), device="npu")

    def invoke(weight):
        return torch.ops._C_ascend.npu_hc_pre_v3(
            x,
            weight,
            scale,
            base,
            pre_mix,
            hc_mult=HC_MULT,
            hc_sinkhorn_iters=SINKHORN_ITERS,
            norm_eps=EPS,
            hc_eps=EPS,
        )

    for weight in weights:
        invoke(weight)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        outputs = [invoke(weight) for weight in weights]
    for _ in range(3):
        graph.replay()
    torch.npu.synchronize()
    samples = []
    for _ in range(args.groups):
        start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(args.replays):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / (args.weight_banks * args.replays))
    # Keep graph outputs alive until all asynchronous work has completed.
    del outputs
    return {
        "rows": rows,
        "weight_banks": args.weight_banks,
        "samples_us": samples,
        "median_us": statistics.median(samples),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=positive_int, nargs="+", default=[6, 12])
    parser.add_argument("--weight-banks", type=positive_int, default=80)
    parser.add_argument("--groups", type=positive_int, default=7)
    parser.add_argument("--replays", type=positive_int, default=8)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    enable_custom_op()
    for rows in args.rows:
        print(json.dumps(measure(rows, args)), flush=True)


if __name__ == "__main__":
    main()
