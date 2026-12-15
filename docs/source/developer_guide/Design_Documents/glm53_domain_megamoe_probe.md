# GLM-5.3 domain MegaMoE probe

The probe compares four-rank CANN MegaMoE with the split MC2/GMM backend
inside the existing GLM-5.3 domain transport. It is off by default and is
intended for isolated operator validation.

Use single-host 950PR with TP4, DP2, linear expert placement and both DP
replicas local. Keep `moe_comm_method` at `auto`, `enable_fused_mc2` at 0
and `enable_glm53_ep16_transport` enabled. Set
`glm53_domain_megamoe_probe_modules` to a list of exact main-model
`named_modules()` paths for W4A4 routed expert containers. Start with one
layer: each selected layer keeps both the normal GMM and the MegaMoE weight
layouts. Startup reports the available routed expert paths on a bad name.

Each selected layer sends BF16 packets over the two-rank lane with AllToAllV,
runs the routed MegaMoE operator over the four-rank island, then reduces and
returns BF16 results on the same lane. TP handling, shared experts, draft
experts and AllGather are unchanged. Before creating domain groups, all
grouped EP ranks agree on the selected layers and check physical card
alignment when the list is nonempty. The CPU gathers for startup and
weight readiness run with inference mode disabled.

This probe uses unique zero-weight expert IDs for absent route slots because
the captured CANN interface has no per-slot mask. CANN still processes these
slots. Its internal activation may also be FP8. Validate the target CANN
version, numerical output and graph replay on NPU before interpreting any
performance results. CPU verification substitutes an expert oracle and uses
Gloo for the lane exchanges:

```bash
python -m pytest -q tests/standalone/test_glm53_domain_megamoe_probe.py
python tests/standalone/verify_glm53_domain_megamoe_gloo.py
```
