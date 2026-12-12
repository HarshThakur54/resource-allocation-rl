from __future__ import annotations

import csv
import sys
from pathlib import Path
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO

import resource_allocation_rl  # noqa: F401
from resource_allocation_rl.baselines import GreedyLeastLoadPolicy, RoundRobinPolicy
from resource_allocation_rl.env import EnvConfig, ResourceAllocationEnv


def run_detailed_trace():
    print("=" * 90)
    print(" 🚀 RUNNING COMPLETE PROJECT PIPELINE: INPUT DATA -> LIVE PROCESS -> OUTPUT DATA")
    print("=" * 90)

    # 1. Show Project Inputs
    config = EnvConfig()
    print("\n[1] PROJECT INPUT CONFIGURATION (Environment Setup)")
    print(f"  • Number of Servers:        {config.n_servers}")
    print(f"  • Server Speeds (S0 - S3):  [0.8, 1.0, 1.2, 1.4] units/sec")
    print(f"  • Max Server Load Capacity: {config.max_load} units")
    print(f"  • Episode Steps:            {config.episode_steps} decisions")
    print(f"  • Arrival Rate (Lambda):    {config.arrival_rate} jobs/sec")
    print(f"  • Job Size Distribution:    Gamma(k=2.0, theta=1.5), bounds=[0.5, 8.0]")
    print(f"  • Workload Regimes:         Steady (8% burst), Bursty (20% burst, 4x), Failure (5% server drop)")
    print(f"  • Reward Equation:          R = 0.4*util - 0.08*comp_time - 1.5*load_var - 2.0*invalid - 1.0*overload")

    # Load PPO Model
    model_path = Path("models/ppo_resource_allocator.zip")
    if model_path.exists():
        print(f"\n[2] LOADING PRE-TRAINED PPO AGENT CHECKPOINT: {model_path}")
        ppo_model = PPO.load(str(model_path))
    else:
        print("\n[!] Pre-trained model not found at models/ppo_resource_allocator.zip")
        return

    policies = {
        "PPO_Agent": ppo_model,
        "Greedy_Least_Load": GreedyLeastLoadPolicy(4),
        "Round_Robin": RoundRobinPolicy(4),
    }

    regimes_cfg = {
        "steady": {},
        "bursty": {"burst_probability": 0.2, "burst_multiplier": 4.0},
        "failure": {"failure_probability": 0.05},
    }

    trace_records = []
    
    print("\n[3] STEP-BY-STEP LIVE RUNNING PROCESS (Sample from Bursty Workload with PPO)")
    print("-" * 110)
    print(f"{'Step':<5} | {'Job Sz':<7} | {'Burst?':<6} | {'S0-S3 Loads Before':<22} | {'Action':<7} | {'Comp Time':<10} | {'Variance':<9} | {'Step Rew':<9} | {'S0-S3 Loads After':<22}")
    print("-" * 110)

    # Run full traces across policies and regimes
    for regime_name, regime_opt in regimes_cfg.items():
        env_cfg = EnvConfig(**regime_opt)
        for policy_name, policy in policies.items():
            env = gym.make("ResourceAllocation-v0", config=env_cfg)
            obs, info = env.reset(seed=42)
            done = False
            step_num = 0
            cum_reward = 0.0

            # Access inner environment
            inner_env: ResourceAllocationEnv = env.unwrapped

            while not done:
                step_num += 1
                
                # Snapshot input data before step
                job_size = float(inner_env.next_job)
                loads_before = inner_env.loads.copy()
                failed_before = inner_env.failed.copy()

                # Action prediction
                action, _ = policy.predict(obs, deterministic=True)
                action = int(action)

                # Step execution
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                cum_reward += reward

                loads_after = inner_env.loads.copy()

                # Save trace row
                record = {
                    "regime": regime_name,
                    "policy": policy_name,
                    "step": step_num,
                    "input_job_size": round(job_size, 3),
                    "input_server_0_load": round(float(loads_before[0]), 3),
                    "input_server_1_load": round(float(loads_before[1]), 3),
                    "input_server_2_load": round(float(loads_before[2]), 3),
                    "input_server_3_load": round(float(loads_before[3]), 3),
                    "input_server_0_down": bool(failed_before[0]),
                    "input_server_1_down": bool(failed_before[1]),
                    "input_server_2_down": bool(failed_before[2]),
                    "input_server_3_down": bool(failed_before[3]),
                    "action_assigned_server": action,
                    "output_step_reward": round(float(reward), 4),
                    "output_cum_reward": round(float(cum_reward), 4),
                    "output_avg_completion_time": round(float(info["avg_completion_time"]), 3),
                    "output_load_variance": round(float(info["load_variance"]), 4),
                    "output_utilization": round(float(info["utilization"]), 4),
                    "output_server_0_load": round(float(loads_after[0]), 3),
                    "output_server_1_load": round(float(loads_after[1]), 3),
                    "output_server_2_load": round(float(loads_after[2]), 3),
                    "output_server_3_load": round(float(loads_after[3]), 3),
                }
                trace_records.append(record)

                # Print live display for the first 12 steps of PPO Bursty
                if regime_name == "bursty" and policy_name == "PPO_Agent" and step_num <= 12:
                    is_burst_str = "YES" if job_size > 4.5 else "NO"
                    b_loads = f"[{loads_before[0]:.1f},{loads_before[1]:.1f},{loads_before[2]:.1f},{loads_before[3]:.1f}]"
                    a_loads = f"[{loads_after[0]:.1f},{loads_after[1]:.1f},{loads_after[2]:.1f},{loads_after[3]:.1f}]"
                    print(f"{step_num:<5} | {job_size:<7.2f} | {is_burst_str:<6} | {b_loads:<22} | Server {action} | {info['avg_completion_time']:<10.2f} | {info['load_variance']:<9.2f} | {reward:<9.2f} | {a_loads:<22}")

            env.close()

    print("-" * 110)
    print("... [Total 1,800 steps executed across all 3 regimes & 3 policies] ...\n")

    # 4. Save detailed CSV
    csv_out = Path("results/live_run_trace.csv")
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=trace_records[0].keys())
        writer.writeheader()
        writer.writerows(trace_records)
    print(f"✅ Generated detailed step-by-step trace file: {csv_out} ({len(trace_records)} records)")

    # 5. Aggregate Output Data Summary
    print("\n[4] OVERALL PROJECT OUTPUT DATA SUMMARY (Across Regimes & Policies)")
    print("=" * 95)
    print(f"{'Policy':<20} | {'Regime':<10} | {'Total Reward':<14} | {'Avg Compl Delay':<16} | {'Load Variance':<14} | {'Utilization':<12}")
    print("=" * 95)

    from collections import defaultdict
    grouped = defaultdict(list)
    for r in trace_records:
        grouped[(r["policy"], r["regime"])].append(r)

    for (pol, reg), rows in sorted(grouped.items()):
        final_row = rows[-1]
        mean_rew = final_row["output_cum_reward"]
        mean_ct = final_row["output_avg_completion_time"]
        mean_lv = final_row["output_load_variance"]
        mean_ut = final_row["output_utilization"]
        print(f"{pol:<20} | {reg:<10} | {mean_rew:<14.2f} | {mean_ct:<16.2f} | {mean_lv:<14.2f} | {mean_ut:<12.3f}")

    print("=" * 95)

    # 6. Re-run plotting to update visualization
    print("\n[5] UPDATING VISUALIZATION GRAPHICS")
    import resource_allocation_rl.plot_results as plotter
    plotter.main()
    print("✅ Successfully updated graph at: results/metrics.png")


if __name__ == "__main__":
    run_detailed_trace()

