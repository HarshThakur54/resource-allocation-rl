from gymnasium.envs.registration import register

register(
    id="ResourceAllocation-v0",
    entry_point="resource_allocation_rl.env:ResourceAllocationEnv",
)
