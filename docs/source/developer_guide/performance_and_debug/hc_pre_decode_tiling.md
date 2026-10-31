# HcPre decode premix tiling

HcPre uses 12 AIC and 24 AIV cores for BF16 premix inputs with 6 or 12
flattened rows, hidden size 5120, hc_mult=4, hc_mix=24, and 20 Sinkhorn
iterations. Both external pre_mix and the pre output must be present.
The selection requires the CANN ASCEND910B platform family and 24/48
physical AIC/AIV cores; other configurations retain the existing tiling.
CANN 9.2 groups the measured A3 device under ASCEND910B, including its
910_93 series. Selecting only the separate ASCEND910_93 enum does not
activate this optimization on the measured device.

The change reduces K partitioning and cross-core reduction at small batch
sizes. AIC and AIV counts change together before split, workspace and
blockDim calculations. Device kernels, precision settings, output layouts,
Sinkhorn iterations and the workspace minimum remain unchanged. Different
K partitions can produce small floating-point differences in auxiliary
outputs.

## Operator measurements

Measurements used one A3 device, CANN 9.2.0, PyTorch 2.10.0 and torch_npu
2.10.0.post7. Each graph rotated through 80 weight tensors (about 150 MiB)
to reduce the bias of repeatedly reading one small weight tensor. Each
process reported the median of seven NPU-event timing groups, with eight
graph replays per group. Times exclude graph capture and allocation.

| Flattened rows | Original tiling, two processes (us) | 12 AIC, two processes (us) | Reduction of means |
| --- | --- | --- | --- |
| 6 | 33.97 / 34.49 | 29.85 / 29.17 | 13.8% |
| 12 | 34.48 / 35.74 | 30.82 / 31.01 | 11.9% |

Process order was original A, 12 AIC A, 8 AIC, original B, 12 AIC B.
These are screening measurements, without locked clocks or confidence
intervals. They do not measure multistream contention or end-to-end TPOT.
At 80 calls per model iteration and 3.5148 emitted tokens per iteration,
the saved operator time corresponds to about 0.10 ms/token if fully on the
critical path; that is a planning estimate, not a measured TPOT gain.

The screening compared 268 output tensors against the original kernel:
all passed an all-element absolute-or-relative tolerance of 1e-5, with
maximum absolute difference 4.77e-7. Premix y was bitwise identical.
Rotating-weight checks sampled banks 0, 26, 53 and 79; remaining banks
participated in timing only. Adjacent batch sizes, another hidden width,
no-premix v2 and four-dimensional inputs were also checked.

The existing HF32-truncation CPU reference does not pass all signed-random
screening inputs even for the original kernel; the FP32 mathematical
reference passes those recorded checks. This is a pre-existing reference
limitation, not evidence of a precision-mode change. The nightly regression
uses its existing CPU reference and tolerances with its original positive
input distribution. Model accuracy and speculative acceptance still need
normal integration validation.

## Reproduce

Build the baseline and candidate in separate environments using the usual
custom-operator build procedure. Run the same commands in each environment:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/test_npu_hc_pre.py
python benchmarks/hc_pre.py --rows 6 12 --weight-banks 80
```

The benchmark prints per-group samples and median microseconds as JSON.
Interleave independent baseline and candidate processes to expose process
drift. Do not replace a tiling library in a running inference worker.
