# Reinforcement Learning for Dynamic Resource Allocation

Custom Gymnasium environment for learned job-server scheduling using PPO.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python -m resource_allocation_rl.evaluate --episodes 20
python -m resource_allocation_rl.train --timesteps 50000
python -m resource_allocation_rl.evaluate --model models/ppo_resource_allocator.zip --episodes 50
```

Outputs are written to `results/`, model checkpoints to `models/`, and TensorBoard logs to `logs/`.
