"""Pin the GLM comparison to its previously measured AllGather MoE policy."""

import os

if os.environ.get("GLM53_PIN_MOE_ALLGATHER") == "1":
    try:
        import dataclasses
        import sys

        from vllm_ascend.device import hardware_profile as profile

        original = profile.get_current_hardware_profile()
        profile._CURRENT_HARDWARE_PROFILE = dataclasses.replace(
            original, moe_comm_policy=profile.MoECommPolicy.ALLGATHER
        )
        assert profile.get_current_hardware_profile().moe_comm_policy is profile.MoECommPolicy.ALLGATHER
        print(
            f"[glm53-compat] pid={os.getpid()} MoE policy={original.moe_comm_policy.name}->ALLGATHER",
            file=sys.stderr,
            flush=True,
        )
    except Exception as error:
        raise SystemExit(f"Failed to apply GLM AllGather compatibility: {error}") from error
