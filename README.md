# Reinforcement Learning for Dynamic Resource Allocation

A custom **Gymnasium** reinforcement learning environment and evaluation suite for dynamic job-server scheduling using **Proximal Policy Optimization (PPO)** (`stable-baselines3`).

---

## Overview

In cloud clusters with heterogeneous servers, incoming compute jobs vary in size and arrival rate, and servers can experience traffic bursts or random outages. This project models a **centralized single-agent RL scheduler** that observes cluster state in real time and assigns incoming jobs to one of 4 servers to minimize completion delay, balance queue loads, avoid failed nodes, and maintain healthy utilization.

The PPO agent is benchmarked against two heuristic baselines:
- **Round-Robin** (`RoundRobinPolicy`): Cycles sequentially across servers (`0 -> 1 -> 2 -> 3`).
- **Greedy Least-Load** (`GreedyLeastLoadPolicy`): Assigns each job to the server with the lowest current normalized load.

---

## Environment & Input Configuration

Configured in [`resource_allocation_rl/env.py`](resource_allocation_rl/env.py) (`EnvConfig`):

| Parameter | Value | Description |
| :--- | :--- | :--- |
| `n_servers` | `4` | Number of heterogeneous servers |
| Server speeds | `[0.8, 1.0, 1.2, 1.4]` | Processing rates (`np.linspace(0.8, 1.4, 4)`) |
| `max_load` | `60.0` | Maximum queue capacity per server |
| `episode_steps` | `200` | Scheduling decisions per episode |
| `arrival_rate` | `1.0` | Exponential inter-arrival rate ($\lambda$) |
| Job size distribution | $\text{Gamma}(2.0, 1.5)$ | Clipped to `[0.5, 8.0]` |

### Workload Regimes

Configured in [`resource_allocation_rl/evaluate.py`](resource_allocation_rl/evaluate.py):

| Regime | `burst_probability` | `burst_multiplier` | `failure_probability` |
| :--- | :---: | :---: | :---: |
| **steady** | `0.08` | `3.0` | `0.0` |
| **bursty** | `0.20` | `4.0` | `0.0` |
| **failure** | `0.08` | `3.0` | `0.05` |

### Reward Function

$$\text{Reward} = 0.4 \cdot \text{utilization} - 0.08 \cdot \text{completion\_time} - 1.5 \cdot \text{load\_variance} - 2.0 \cdot \text{invalid} - 1.0 \cdot \text{overload}$$

---

## Project Structure

```text
├── Final_Report.pdf                  # Full project report
├── README.md                         # Project documentation
├── requirements.txt                  # Python dependencies
├── input_dataset.xlsx                # Multi-sheet Excel workbook (parameters & traces)
├── input_dataset.csv                 # Generated 600-step workload arrival trace
├── input_parameters.csv              # System configuration parameters table
├── run_live_pipeline.py              # End-to-end live trace & evaluation runner
├── resource_allocation_rl/
│   ├── __init__.py                   # Registers ResourceAllocation-v0 in Gymnasium
│   ├── env.py                        # Custom Gymnasium environment
│   ├── baselines.py                  # Round-Robin & Greedy Least-Load policies
│   ├── train.py                      # PPO training script
│   ├── evaluate.py                   # Multi-regime policy evaluation
│   ├── plot_results.py               # Performance comparison plots
│   └── generate_input_data.py        # Generates input_dataset.xlsx and CSVs
├── models/
│   └── ppo_resource_allocator.zip    # Trained PPO model checkpoint
├── results/
│   ├── evaluation.csv                # Evaluation metrics across policies & regimes
│   ├── live_run_trace.csv            # Step-by-step trace (1,800 records)
│   ├── metrics.png                   # 4-panel comparison chart
│   └── evidence/                     # Report figures
├── reports/
│   ├── create_final_report.py        # Generates Final_Report.pdf
│   └── phase_i_report.md             # Phase I report
└── tests/
    └── test_env.py                   # Environment unit tests
```

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Usage

### Run Tests
```bash
PYTHONPATH=. pytest tests/
```

### Run Live End-to-End Pipeline
```bash
PYTHONPATH=. python run_live_pipeline.py
```

### Train PPO Agent
```bash
PYTHONPATH=. python -m resource_allocation_rl.train --timesteps 50000
```

### Evaluate Policies
```bash
PYTHONPATH=. python -m resource_allocation_rl.evaluate --model models/ppo_resource_allocator.zip --episodes 50
```

### Plot Results & Generate Input Workbook
```bash
PYTHONPATH=. python -m resource_allocation_rl.plot_results
python resource_allocation_rl/generate_input_data.py
```

---

## Results Summary

![Metrics Comparison](results/metrics.png)

From `results/live_run_trace.csv` (seed `42`, 200 steps per episode):

| Policy | Regime | Total Reward | Avg Completion Delay | Final Load Variance | Utilization |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **PPO Agent** | steady | -58.49 | 3.84 | 1.24 | 0.018 |
| **PPO Agent** | bursty | -106.42 | 7.09 | 1.26 | 0.025 |
| **PPO Agent** | failure | -74.45 | 4.11 | 1.49 | 0.019 |
| **Greedy Least-Load** | steady | -58.46 | 3.83 | 2.68 | 0.020 |
| **Greedy Least-Load** | bursty | -101.33 | 6.76 | 0.60 | 0.013 |
| **Greedy Least-Load** | failure | -77.50 | 3.76 | 2.78 | 0.018 |
| **Round-Robin** | steady | -95.02 | 6.21 | 10.24 | 0.049 |
| **Round-Robin** | bursty | -207.83 | 13.19 | 341.65 | 0.199 |
| **Round-Robin** | failure | -109.53 | 5.72 | 5.36 | 0.038 |
