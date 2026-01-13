# Reinforcement Learning Maze Solver

A Python implementation of two reinforcement learning algorithms (SARSA and REINFORCE) for solving a 4x4 maze navigation task.

## Overview

This project demonstrates the application of temporal-difference (TD) learning and policy gradient methods to a simple maze environment. The agent must learn to navigate from a start position to a goal position while avoiding internal walls.

## Project Structure

```
rl_maze/
├── maze_env.py        # Maze environment implementation
├── run_maze_rl.py     # SARSA and REINFORCE algorithms
├── results/           # Output directory for plots and results
├── requirements.txt   # Python dependencies
└── README.md          # This file
```

## Maze Environment

The environment is a 4x4 grid maze with the following layout:

```
+---+---+---+---+
|S0 |S1 |S2 |S3 |
+   +---+---+   +
|S4 |S5 |S6 |S7 |
+   +---+   +---+
|S8 |S9 |S10|S11|
+   +   +---+---+
|S12|S13|S14| G |
+---+---+---+---+
```

- Start: State 10 (S10)
- Goal: State 15 (S15, marked as G)
- Actions: UP, DOWN, LEFT, RIGHT
- Reward: +1 only when reaching the goal, 0 otherwise
- Red lines in visualizations represent internal walls that block movement

## Algorithms

### SARSA (State-Action-Reward-State-Action)

An on-policy temporal-difference control algorithm that learns Q-values using epsilon-greedy exploration.

**Update Rule:**
```
Q(s,a) <- Q(s,a) + alpha * (r + gamma * Q(s',a') - Q(s,a))
```

**Features:**
- Epsilon-greedy action selection
- Configurable epsilon decay
- Tabular Q-value representation

### REINFORCE (Monte-Carlo Policy Gradient)

A policy gradient method that directly optimizes the policy using Monte-Carlo returns.

**Policy:**
```
pi(a|s) = softmax(theta[s])
```

**Update Rule:**
```
theta <- theta + alpha * grad(log(pi(a|s))) * (G_t - baseline)
```

**Features:**
- Softmax policy parameterization
- Optional running mean baseline for variance reduction
- Full episode updates (Monte-Carlo)

## Installation

1. Clone or download this repository
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Run SARSA only:
```bash
python run_maze_rl.py --algo sarsa
```

### Run REINFORCE only:
```bash
python run_maze_rl.py --algo reinforce
```

### Run both algorithms for comparison:
```bash
python run_maze_rl.py --algo both
```

### Run with multiple seeds and custom episode count:
```bash
python run_maze_rl.py --algo both --seeds 0 1 2 3 4 --episodes 500
```

### Command Line Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--algo` | Algorithm to run: `sarsa`, `reinforce`, or `both` | `both` |
| `--episodes` | Number of training episodes | `500` |
| `--seeds` | Random seeds for reproducibility | `0 1 2 3 4` |
| `--outdir` | Output directory for results | `results` |
| `--verbose` | Print training progress | `False` |

## Output

The script generates several outputs in the `results/` directory:

- **Learning curves**: Steps to goal over episodes (PNG and PDF)
- **Success rate plots**: Success rate percentage over episodes
- **Policy maps**: Visual representation of learned policies with arrows
- **Q-value heatmaps**: For SARSA, showing learned state-action values

## Hyperparameters

### SARSA Default Parameters:
- Learning rate (alpha): 0.1
- Discount factor (gamma): 0.99
- Initial epsilon: 0.1
- Epsilon decay: 1.0 (no decay)
- Minimum epsilon: 0.01

### REINFORCE Default Parameters:
- Learning rate (alpha): 0.01
- Discount factor (gamma): 0.99
- Baseline: Running mean

## Testing the Environment

To test the maze environment independently:

```bash
python maze_env.py
```

This runs a test script that demonstrates the environment mechanics and validates wall configurations.

## References

- Sutton, R. S., and Barto, A. G. (2018). Reinforcement Learning: An Introduction. MIT Press.
- Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. Machine Learning.
