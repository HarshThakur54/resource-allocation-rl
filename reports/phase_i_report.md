# Phase I Report

## Project Title
Reinforcement Learning for Dynamic Resource Allocation: A Custom Gymnasium Environment for Learned Job-Server Scheduling

## Team Members
Harsh Kumar RA2311027010065  
Sneha Das RA2311027010023  
Department of Computer Science and Engineering, SRM Institute of Science and Technology

## Objective
The objective is to design a custom Gymnasium reinforcement learning environment for dynamic job-server scheduling. Incoming jobs are assigned to heterogeneous servers, and the agent must learn an allocation policy that reduces average completion time, improves load balance, and maintains useful server utilization.

## Completed Work: 30%
Phase I completes the initial simulation and evaluation foundation. The completed work includes the custom Gymnasium environment, observation and action spaces, reward function, server-load dynamics, three workload regimes, and two baseline policies: round-robin and greedy least-load.

## Implementation Screenshots and Interpretation
Add screenshots from these commands:

1. `python -m resource_allocation_rl.evaluate --episodes 5`
   Interpretation: Shows baseline evaluation output for round-robin and greedy least-load policies across workload regimes. This demonstrates that the simulator can produce measurable scheduling results.

2. `python -m resource_allocation_rl.train --timesteps 50000`
   Interpretation: Shows PPO training progress. This demonstrates that the custom environment is compatible with Stable-Baselines3 and can be used for reinforcement learning.

3. `python -m resource_allocation_rl.plot_results`
   Interpretation: Shows comparison plots for completion time, load variance, utilization, and reward. This supports the project objective by allowing performance comparison between learned and heuristic policies.

## Preliminary Results
The completed implementation confirms that jobs are generated dynamically, server loads update after each decision, and baseline schedulers can be evaluated with the same random seeds. Initial expectation is that greedy least-load performs better than round-robin in average completion time because it reacts to current server load. The PPO policy will be evaluated after training to check whether it improves under bursty and failure-prone workload conditions.

## Remaining Work Plan
The remaining work includes full PPO training, hyperparameter tuning, evaluation over more episodes, final graph generation, interpretation of results, and preparation of the final report with conclusions and future scope.
