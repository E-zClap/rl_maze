#!/usr/bin/env python3
"""
SARSA and REINFORCE implementations for the Simple Maze Task.

This script implements:
1. SARSA (tabular) with ε-greedy action selection
2. REINFORCE (Monte-Carlo policy gradient) with softmax policy

Usage:
    python run_maze_rl.py --algo sarsa
    python run_maze_rl.py --algo reinforce
    python run_maze_rl.py --algo both
    python run_maze_rl.py --algo both --seeds 0 1 2 3 4 --episodes 500

Author: Advanced AI Course - Lecture 5 Assignment
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from maze_env import MazeEnv, ACTION_SYMBOLS, UP, DOWN, LEFT, RIGHT


# ============================================================================
# SARSA Implementation
# ============================================================================

class SARSAAgent:
    """
    SARSA (State-Action-Reward-State-Action) Agent.
    
    On-policy TD control with ε-greedy exploration.
    Update rule: Q(s,a) += α * (r + γ*Q(s',a') - Q(s,a))
    """
    
    def __init__(
        self,
        n_states: int,
        n_actions: int,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 0.1,
        epsilon_decay: float = 1.0,
        epsilon_min: float = 0.01,
        seed: Optional[int] = None
    ):
        """
        Initialize SARSA agent.
        
        Args:
            n_states: Number of states.
            n_actions: Number of actions.
            alpha: Learning rate.
            gamma: Discount factor.
            epsilon: Initial exploration rate.
            epsilon_decay: Decay factor for epsilon per episode.
            epsilon_min: Minimum epsilon value.
            seed: Random seed for reproducibility.
        """
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Initialize Q-table to zeros
        self.Q = np.zeros((n_states, n_actions))
        
        # Random number generator
        self.rng = np.random.default_rng(seed)
    
    def select_action(self, state: int) -> int:
        """
        Select action using ε-greedy policy.
        
        Args:
            state: Current state.
            
        Returns:
            Selected action.
        """
        if self.rng.random() < self.epsilon:
            return self.rng.integers(self.n_actions)
        else:
            # Greedy: break ties randomly
            q_values = self.Q[state]
            max_q = np.max(q_values)
            best_actions = np.where(q_values == max_q)[0]
            return self.rng.choice(best_actions)
    
    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        next_action: int,
        done: bool
    ):
        """
        Update Q-value using SARSA update rule.
        
        Args:
            state: Current state.
            action: Action taken.
            reward: Reward received.
            next_state: Next state.
            next_action: Next action (for SARSA).
            done: Whether episode is done.
        """
        if done:
            target = reward
        else:
            target = reward + self.gamma * self.Q[next_state, next_action]
        
        td_error = target - self.Q[state, action]
        self.Q[state, action] += self.alpha * td_error
    
    def decay_epsilon(self):
        """Decay epsilon after each episode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def get_policy(self) -> np.ndarray:
        """
        Get greedy policy from Q-values.
        
        Returns:
            Array of best actions for each state.
        """
        return np.argmax(self.Q, axis=1)


def train_sarsa(
    env: MazeEnv,
    agent: SARSAAgent,
    n_episodes: int,
    verbose: bool = False
) -> Tuple[List[int], List[bool]]:
    """
    Train SARSA agent on the maze.
    
    Args:
        env: Maze environment.
        agent: SARSA agent.
        n_episodes: Number of training episodes.
        verbose: Whether to print progress.
        
    Returns:
        Tuple of (steps_per_episode, success_per_episode).
    """
    steps_history = []
    success_history = []
    
    for episode in range(n_episodes):
        state = env.reset()
        action = agent.select_action(state)
        done = False
        
        while not done:
            next_state, reward, done, info = env.step(action)
            
            if done:
                # Terminal update
                agent.update(state, action, reward, next_state, 0, done)
            else:
                next_action = agent.select_action(next_state)
                agent.update(state, action, reward, next_state, next_action, done)
                action = next_action
            
            state = next_state
        
        steps_history.append(env.steps)
        success_history.append(info['success'])
        agent.decay_epsilon()
        
        if verbose and (episode + 1) % 100 == 0:
            recent_success = np.mean(success_history[-100:])
            recent_steps = np.mean(steps_history[-100:])
            print(f"Episode {episode+1}/{n_episodes}: "
                  f"Avg steps (last 100) = {recent_steps:.1f}, "
                  f"Success rate = {recent_success:.2%}")
    
    return steps_history, success_history


# ============================================================================
# REINFORCE Implementation
# ============================================================================

class REINFORCEAgent:
    """
    REINFORCE (Monte-Carlo Policy Gradient) Agent.
    
    Policy: π(a|s) = softmax(θ[s])
    Update: θ += α * ∇log(π(a|s)) * (G_t - b)
    
    where G_t is the discounted return and b is a baseline.
    """
    
    def __init__(
        self,
        n_states: int,
        n_actions: int,
        alpha: float = 0.01,
        gamma: float = 0.99,
        baseline: str = 'running_mean',
        seed: Optional[int] = None
    ):
        """
        Initialize REINFORCE agent.
        
        Args:
            n_states: Number of states.
            n_actions: Number of actions.
            alpha: Learning rate.
            gamma: Discount factor.
            baseline: Baseline type ('none' or 'running_mean').
            seed: Random seed for reproducibility.
        """
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.baseline_type = baseline
        
        # Initialize policy parameters (logits) to zeros
        self.theta = np.zeros((n_states, n_actions))
        
        # Running mean baseline
        self.baseline_value = 0.0
        self.baseline_count = 0
        
        # Random number generator
        self.rng = np.random.default_rng(seed)
    
    def softmax(self, logits: np.ndarray) -> np.ndarray:
        """
        Compute softmax with numerical stability.
        
        Args:
            logits: Input logits.
            
        Returns:
            Probability distribution.
        """
        # Subtract max for numerical stability
        exp_logits = np.exp(logits - np.max(logits))
        return exp_logits / np.sum(exp_logits)
    
    def get_policy_probs(self, state: int) -> np.ndarray:
        """
        Get action probabilities for a state.
        
        Args:
            state: Current state.
            
        Returns:
            Action probability distribution.
        """
        return self.softmax(self.theta[state])
    
    def select_action(self, state: int) -> int:
        """
        Sample action from policy.
        
        Args:
            state: Current state.
            
        Returns:
            Selected action.
        """
        probs = self.get_policy_probs(state)
        return self.rng.choice(self.n_actions, p=probs)
    
    def compute_returns(self, rewards: List[float]) -> List[float]:
        """
        Compute discounted returns G_t for each timestep.
        
        Args:
            rewards: List of rewards [r_1, r_2, ..., r_T].
            
        Returns:
            List of discounted returns [G_0, G_1, ..., G_{T-1}].
        """
        T = len(rewards)
        returns = [0.0] * T
        G = 0.0
        
        for t in reversed(range(T)):
            G = rewards[t] + self.gamma * G
            returns[t] = G
        
        return returns
    
    def update_baseline(self, episode_return: float):
        """
        Update running mean baseline.
        
        Args:
            episode_return: Total return of the episode.
        """
        self.baseline_count += 1
        self.baseline_value += (episode_return - self.baseline_value) / self.baseline_count
    
    def update(
        self,
        states: List[int],
        actions: List[int],
        rewards: List[float]
    ):
        """
        Update policy parameters using REINFORCE.
        
        Args:
            states: List of visited states.
            actions: List of actions taken.
            rewards: List of rewards received.
        """
        # Compute discounted returns
        returns = self.compute_returns(rewards)
        
        # Update baseline
        if self.baseline_type == 'running_mean':
            self.update_baseline(returns[0])
            baseline = self.baseline_value
        else:
            baseline = 0.0
        
        # Update policy parameters
        for t, (s, a, G_t) in enumerate(zip(states, actions, returns)):
            # Advantage
            advantage = G_t - baseline
            
            # Compute gradient of log π(a|s)
            probs = self.get_policy_probs(s)
            
            # Gradient: for softmax, ∂log(π_a)/∂θ_s = e_a - π
            # where e_a is one-hot vector for action a
            grad_log_pi = np.zeros(self.n_actions)
            grad_log_pi[a] = 1.0
            grad_log_pi -= probs
            
            # Update parameters
            self.theta[s] += self.alpha * advantage * grad_log_pi
    
    def get_policy(self) -> np.ndarray:
        """
        Get deterministic policy (argmax action) from current parameters.
        
        Returns:
            Array of best actions for each state.
        """
        policy = np.zeros(self.n_states, dtype=int)
        for s in range(self.n_states):
            probs = self.get_policy_probs(s)
            policy[s] = np.argmax(probs)
        return policy


def train_reinforce(
    env: MazeEnv,
    agent: REINFORCEAgent,
    n_episodes: int,
    verbose: bool = False
) -> Tuple[List[int], List[bool]]:
    """
    Train REINFORCE agent on the maze.
    
    Args:
        env: Maze environment.
        agent: REINFORCE agent.
        n_episodes: Number of training episodes.
        verbose: Whether to print progress.
        
    Returns:
        Tuple of (steps_per_episode, success_per_episode).
    """
    steps_history = []
    success_history = []
    
    for episode in range(n_episodes):
        state = env.reset()
        done = False
        
        states = []
        actions = []
        rewards = []
        
        # Collect episode trajectory
        while not done:
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)
            
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            
            state = next_state
        
        # Update policy
        agent.update(states, actions, rewards)
        
        steps_history.append(env.steps)
        success_history.append(info['success'])
        
        if verbose and (episode + 1) % 100 == 0:
            recent_success = np.mean(success_history[-100:])
            recent_steps = np.mean(steps_history[-100:])
            print(f"Episode {episode+1}/{n_episodes}: "
                  f"Avg steps (last 100) = {recent_steps:.1f}, "
                  f"Success rate = {recent_success:.2%}")
    
    return steps_history, success_history


# ============================================================================
# Visualization Functions
# ============================================================================

def plot_learning_curve(
    steps_data: Dict[str, List[List[int]]],
    title: str,
    filename: str,
    outdir: str,
    window: int = 20
):
    """
    Plot learning curves with mean and std shading.
    
    Args:
        steps_data: Dict mapping algorithm name to list of steps per seed.
        title: Plot title.
        filename: Output filename.
        outdir: Output directory.
        window: Smoothing window size.
    """
    plt.figure(figsize=(10, 6))
    
    colors = {'SARSA': 'blue', 'REINFORCE': 'red'}
    
    for algo_name, all_steps in steps_data.items():
        # Convert to numpy array: shape (n_seeds, n_episodes)
        steps_array = np.array(all_steps)
        n_seeds, n_episodes = steps_array.shape
        
        # Compute mean and std
        mean_steps = np.mean(steps_array, axis=0)
        std_steps = np.std(steps_array, axis=0)
        
        # Smooth with rolling window
        def smooth(arr, w):
            if w <= 1:
                return arr
            kernel = np.ones(w) / w
            return np.convolve(arr, kernel, mode='valid')
        
        mean_smooth = smooth(mean_steps, window)
        std_smooth = smooth(std_steps, window)
        episodes = np.arange(window - 1, n_episodes)
        
        color = colors.get(algo_name, 'green')
        plt.plot(episodes, mean_smooth, label=algo_name, color=color, linewidth=2)
        plt.fill_between(
            episodes,
            mean_smooth - std_smooth,
            mean_smooth + std_smooth,
            color=color,
            alpha=0.2
        )
    
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Steps to Goal', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    filepath = os.path.join(outdir, filename)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    # Also save PDF for LaTeX
    plt.savefig(filepath.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"Saved: {filepath}")


def plot_success_rate(
    success_data: Dict[str, List[List[bool]]],
    title: str,
    filename: str,
    outdir: str,
    window: int = 50
):
    """
    Plot success rate curves with mean and std shading.
    
    Args:
        success_data: Dict mapping algorithm name to list of success per seed.
        title: Plot title.
        filename: Output filename.
        outdir: Output directory.
        window: Smoothing window size for moving average.
    """
    plt.figure(figsize=(10, 6))
    
    colors = {'SARSA': 'blue', 'REINFORCE': 'red'}
    
    for algo_name, all_success in success_data.items():
        # Convert to numpy array: shape (n_seeds, n_episodes)
        success_array = np.array(all_success, dtype=float)
        n_seeds, n_episodes = success_array.shape
        
        # Compute moving average success rate per seed
        def moving_avg(arr, w):
            kernel = np.ones(w) / w
            return np.convolve(arr, kernel, mode='valid')
        
        # Apply moving average to each seed
        smoothed = np.array([moving_avg(success_array[i], window) for i in range(n_seeds)])
        
        mean_success = np.mean(smoothed, axis=0) * 100  # Convert to percentage
        std_success = np.std(smoothed, axis=0) * 100
        episodes = np.arange(window - 1, n_episodes)
        
        color = colors.get(algo_name, 'green')
        plt.plot(episodes, mean_success, label=algo_name, color=color, linewidth=2)
        plt.fill_between(
            episodes,
            np.clip(mean_success - std_success, 0, 100),
            np.clip(mean_success + std_success, 0, 100),
            color=color,
            alpha=0.2
        )
    
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Success Rate (%)', fontsize=12)
    plt.title(title, fontsize=14)
    plt.ylim(90, 101)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    filepath = os.path.join(outdir, filename)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.savefig(filepath.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"Saved: {filepath}")


def plot_policy_map(
    policy: np.ndarray,
    q_values: Optional[np.ndarray],
    title: str,
    filename: str,
    outdir: str,
    show_probs: Optional[np.ndarray] = None
):
    """
    Plot policy as arrow map on 3x3 grid.
    
    Args:
        policy: Array of best actions for each state.
        q_values: Q-values (optional, for SARSA).
        title: Plot title.
        filename: Output filename.
        outdir: Output directory.
        show_probs: Action probabilities to show (optional, for REINFORCE).
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Draw grid (4x4)
    for i in range(5):
        ax.axhline(y=i, color='black', linewidth=2)
        ax.axvline(x=i, color='black', linewidth=2)
    
    # Draw walls (red thick lines) for 4x4 layout
    # S1-S5 (Horiz, y=3, x=1..2)
    ax.plot([1, 2], [3, 3], color='red', linewidth=6)
    # S2-S6 (Horiz, y=3, x=2..3)
    ax.plot([2, 3], [3, 3], color='red', linewidth=6)
    # S4-S5 (Vert, x=1, y=2..3)
    ax.plot([1, 1], [2, 3], color='red', linewidth=6)
    # S6-S7 (Vert, x=3, y=2..3)
    ax.plot([3, 3], [2, 3], color='red', linewidth=6)
    # S5-S9 (Horiz, y=2, x=1..2)
    ax.plot([1, 2], [2, 2], color='red', linewidth=6)
    # S9-S10 (Vert, x=2, y=1..2)
    ax.plot([2, 2], [1, 2], color='red', linewidth=6)
    # S10-S14 (Horiz, y=1, x=2..3)
    ax.plot([2, 3], [1, 1], color='red', linewidth=6)
    # S11-S15 (Horiz, y=1, x=3..4)
    ax.plot([3, 4], [1, 1], color='red', linewidth=6)
    
    # Arrow directions
    arrow_dx = {UP: 0, DOWN: 0, LEFT: -0.3, RIGHT: 0.3}
    arrow_dy = {UP: 0.3, DOWN: -0.3, LEFT: 0, RIGHT: 0}
    
    for state in range(16):
        row = state // 4
        col = state % 4
        # Convert to plot coordinates (y-axis inverted)
        x = col + 0.5
        y = 3.5 - row
        
        # Draw state label
        if state == 10:
            ax.text(x, y + 0.35, 'START', ha='center', va='center', fontsize=14, 
                   color='green', fontweight='bold')
        elif state == 15:
            ax.text(x, y + 0.35, 'GOAL', ha='center', va='center', fontsize=14,
                   color='blue', fontweight='bold')
        
        ax.text(x - 0.35, y + 0.35, f'S{state}', ha='center', va='center', 
               fontsize=12, color='gray')
        
        # Draw arrow for policy (skip terminal state)
        if state != 15:
            action = policy[state]
            dx = arrow_dx[action]
            dy = arrow_dy[action]
            ax.arrow(x - dx/2, y - dy/2, dx, dy, head_width=0.1, head_length=0.05,
                    fc='darkblue', ec='darkblue', linewidth=2)
        
        # Show Q-values or probabilities
        if q_values is not None and state != 15:
            q_str = f"Q: {q_values[state].max():.2f}"
            ax.text(x, y - 0.35, q_str, ha='center', va='center', fontsize=12, color='purple')
        
        if show_probs is not None and state != 15:
            prob_str = f"π: {show_probs[state].max():.2f}"
            ax.text(x, y - 0.35, prob_str, ha='center', va='center', fontsize=12, color='purple')
    
    ax.set_xlim(-0.1, 4.1)
    ax.set_ylim(-0.1, 4.1)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=18, fontweight='bold')
    
    # Legend for arrows
    legend_text = "Actions: ↑=UP  ↓=DOWN  ←=LEFT  →=RIGHT\nRed lines = Walls (blocked moves)"
    ax.text(2.0, -0.5, legend_text, ha='center', va='top', fontsize=12,
           transform=ax.transData, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    filepath = os.path.join(outdir, filename)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.savefig(filepath.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"Saved: {filepath}")


def plot_q_values_table(
    Q: np.ndarray,
    title: str,
    filename: str,
    outdir: str
):
    """
    Plot Q-values as a heatmap table.
    
    Args:
        Q: Q-value table of shape (n_states, n_actions).
        title: Plot title.
        filename: Output filename.
        outdir: Output directory.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    action_names = ['UP', 'DOWN', 'LEFT', 'RIGHT']
    state_names = [f'S{i}' for i in range(16)]
    
    im = ax.imshow(Q, cmap='Blues', aspect='auto')
    
    ax.set_xticks(np.arange(4))
    ax.set_yticks(np.arange(16))
    ax.set_xticklabels(action_names, fontsize=14)
    ax.set_yticklabels(state_names, fontsize=14)
    
    # Add text annotations
    for i in range(16):
        for j in range(4):
            text = ax.text(j, i, f'{Q[i, j]:.3f}',
                          ha='center', va='center', fontsize=14,
                          color='black' if abs(Q[i, j]) < 0.5 else 'white')
    
    ax.set_title(title, fontsize=18, fontweight='bold')
    ax.set_xlabel('Action', fontsize=16)
    ax.set_ylabel('State', fontsize=16)
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Q-value', fontsize=14)
    
    plt.tight_layout()
    filepath = os.path.join(outdir, filename)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.savefig(filepath.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"Saved: {filepath}")


def plot_policy_probs_table(
    agent: REINFORCEAgent,
    title: str,
    filename: str,
    outdir: str
):
    """
    Plot policy probabilities as a heatmap table.
    
    Args:
        agent: REINFORCE agent.
        title: Plot title.
        filename: Output filename.
        outdir: Output directory.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Get probabilities for all states
    probs = np.zeros((16, 4))
    for s in range(16):
        probs[s] = agent.get_policy_probs(s)
    
    action_names = ['UP', 'DOWN', 'LEFT', 'RIGHT']
    state_names = [f'S{i}' for i in range(16)]
    
    im = ax.imshow(probs, cmap='Blues', aspect='auto', vmin=0, vmax=1)
    
    ax.set_xticks(np.arange(4))
    ax.set_yticks(np.arange(16))
    ax.set_xticklabels(action_names, fontsize=14)
    ax.set_yticklabels(state_names, fontsize=14)
    
    # Add text annotations
    for i in range(16):
        for j in range(4):
            text = ax.text(j, i, f'{probs[i, j]:.3f}',
                          ha='center', va='center', fontsize=14,
                          color='black' if probs[i, j] < 0.5 else 'white')
    
    ax.set_title(title, fontsize=18, fontweight='bold')
    ax.set_xlabel('Action', fontsize=16)
    ax.set_ylabel('State', fontsize=16)
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Probability', fontsize=14)
    
    plt.tight_layout()
    filepath = os.path.join(outdir, filename)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.savefig(filepath.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"Saved: {filepath}")


# ============================================================================
# Main Execution
# ============================================================================

def print_summary(
    algo_name: str,
    steps_all: List[List[int]],
    success_all: List[List[bool]],
    hyperparams: Dict,
    n_last: int = 50
):
    """Print summary statistics."""
    print(f"\n{'='*60}")
    print(f"SUMMARY: {algo_name}")
    print(f"{'='*60}")
    
    # Average over seeds
    steps_array = np.array(steps_all)
    success_array = np.array(success_all)
    
    # Final performance (last n_last episodes)
    final_steps = steps_array[:, -n_last:].mean()
    final_steps_std = steps_array[:, -n_last:].mean(axis=1).std()
    final_success = success_array[:, -n_last:].mean()
    
    print(f"Final mean steps to goal (last {n_last} eps): {final_steps:.2f} ± {final_steps_std:.2f}")
    print(f"Final success rate (last {n_last} eps): {final_success:.2%}")
    print(f"Number of seeds: {len(steps_all)}")
    print(f"Episodes per seed: {steps_array.shape[1]}")
    print("\nHyperparameters:")
    for k, v in hyperparams.items():
        print(f"  {k}: {v}")


def main():
    parser = argparse.ArgumentParser(
        description='SARSA and REINFORCE for Simple Maze Task',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Algorithm selection
    parser.add_argument('--algo', type=str, default='both',
                       choices=['sarsa', 'reinforce', 'both'],
                       help='Algorithm to run')
    
    # General hyperparameters
    parser.add_argument('--episodes', type=int, default=1000,
                       help='Number of training episodes')
    parser.add_argument('--max_steps', type=int, default=100,
                       help='Maximum steps per episode')
    parser.add_argument('--gamma', type=float, default=0.99,
                       help='Discount factor')
    parser.add_argument('--alpha', type=float, default=0.1,
                       help='Learning rate for SARSA')
    
    # SARSA-specific
    parser.add_argument('--epsilon', type=float, default=0.1,
                       help='Initial exploration rate for SARSA')
    parser.add_argument('--epsilon_decay', type=float, default=0.995,
                       help='Epsilon decay factor per episode')
    parser.add_argument('--epsilon_min', type=float, default=0.01,
                       help='Minimum epsilon value')
    
    # REINFORCE-specific
    parser.add_argument('--lr', type=float, default=0.05,
                       help='Learning rate for REINFORCE')
    parser.add_argument('--baseline', type=str, default='running_mean',
                       choices=['none', 'running_mean'],
                       help='Baseline type for REINFORCE')
    
    # Seeds and output
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4],
                       help='Random seeds for reproducibility')
    parser.add_argument('--outdir', type=str, default='./results',
                       help='Output directory for figures')
    parser.add_argument('--verbose', action='store_true',
                       help='Print training progress')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.outdir, exist_ok=True)
    
    print("="*60)
    print("SARSA and REINFORCE for Simple Maze Task")
    print("="*60)
    print(f"\nMaze Layout (4x4):")
    print("  S0  S1  S2  S3")
    print("  S4  S5  S6  S7")
    print("  S8  S9  S10 (Start) S11")
    print("  S12 S13 S14 S15 (Goal)")
    print("\nWalls (blocked moves in 4x4):")
    print("  - S1-S5, S2-S6, S5-S9, S10-S14, S11-S15 (Horizontal)")
    print("  - S4-S5, S6-S7, S9-S10 (Vertical)")
    print(f"\nReward: +1 only for Reaching Goal (S15), else 0")
    print(f"\nRunning with seeds: {args.seeds}")
    print(f"Output directory: {args.outdir}")
    
    # Storage for results
    sarsa_steps_all = []
    sarsa_success_all = []
    reinforce_steps_all = []
    reinforce_success_all = []
    
    # Keep track of last trained agents for visualization
    last_sarsa_agent = None
    last_reinforce_agent = None
    
    # =========================================================================
    # Run SARSA
    # =========================================================================
    if args.algo in ['sarsa', 'both']:
        print(f"\n{'='*60}")
        print("Training SARSA...")
        print(f"{'='*60}")
        
        sarsa_params = {
            'alpha': args.alpha,
            'gamma': args.gamma,
            'epsilon': args.epsilon,
            'epsilon_decay': args.epsilon_decay,
            'epsilon_min': args.epsilon_min,
            'episodes': args.episodes,
            'max_steps': args.max_steps
        }
        
        for seed in args.seeds:
            print(f"\n--- Seed {seed} ---")
            env = MazeEnv(max_steps=args.max_steps)
            agent = SARSAAgent(
                n_states=env.n_states,
                n_actions=env.n_actions,
                alpha=args.alpha,
                gamma=args.gamma,
                epsilon=args.epsilon,
                epsilon_decay=args.epsilon_decay,
                epsilon_min=args.epsilon_min,
                seed=seed
            )
            
            steps, success = train_sarsa(env, agent, args.episodes, verbose=args.verbose)
            sarsa_steps_all.append(steps)
            sarsa_success_all.append(success)
            last_sarsa_agent = agent
            
            print(f"  Final 50 eps: mean steps = {np.mean(steps[-50:]):.1f}, "
                  f"success = {np.mean(success[-50:]):.2%}")
        
        # Plot SARSA learning curve
        plot_learning_curve(
            {'SARSA': sarsa_steps_all},
            'SARSA Learning Curve: Steps to Goal vs Episode',
            'steps_to_goal_vs_episode_SARSA.png',
            args.outdir
        )
        
        # Plot SARSA policy
        plot_policy_map(
            last_sarsa_agent.get_policy(),
            last_sarsa_agent.Q,
            'SARSA Final Policy (Greedy)',
            'policy_map_SARSA.png',
            args.outdir
        )
        
        # Plot Q-values table
        plot_q_values_table(
            last_sarsa_agent.Q,
            'SARSA Final Q-Values',
            'q_values_SARSA.png',
            args.outdir
        )
        
        print_summary('SARSA', sarsa_steps_all, sarsa_success_all, sarsa_params)
        
        # Plot SARSA success rate
        plot_success_rate(
            {'SARSA': sarsa_success_all},
            'SARSA Success Rate vs Episode',
            'success_rate_SARSA.png',
            args.outdir
        )
    
    # =========================================================================
    # Run REINFORCE
    # =========================================================================
    if args.algo in ['reinforce', 'both']:
        print(f"\n{'='*60}")
        print("Training REINFORCE...")
        print(f"{'='*60}")
        
        reinforce_params = {
            'lr': args.lr,
            'gamma': args.gamma,
            'baseline': args.baseline,
            'episodes': args.episodes,
            'max_steps': args.max_steps
        }
        
        for seed in args.seeds:
            print(f"\n--- Seed {seed} ---")
            env = MazeEnv(max_steps=args.max_steps)
            agent = REINFORCEAgent(
                n_states=env.n_states,
                n_actions=env.n_actions,
                alpha=args.lr,
                gamma=args.gamma,
                baseline=args.baseline,
                seed=seed
            )
            
            steps, success = train_reinforce(env, agent, args.episodes, verbose=args.verbose)
            reinforce_steps_all.append(steps)
            reinforce_success_all.append(success)
            last_reinforce_agent = agent
            
            print(f"  Final 50 eps: mean steps = {np.mean(steps[-50:]):.1f}, "
                  f"success = {np.mean(success[-50:]):.2%}")
        
        # Plot REINFORCE learning curve
        plot_learning_curve(
            {'REINFORCE': reinforce_steps_all},
            'REINFORCE Learning Curve: Steps to Goal vs Episode',
            'steps_to_goal_vs_episode_REINFORCE.png',
            args.outdir
        )
        
        # Plot REINFORCE policy
        probs = np.zeros((16, 4))
        for s in range(16):
            probs[s] = last_reinforce_agent.get_policy_probs(s)
        
        plot_policy_map(
            last_reinforce_agent.get_policy(),
            None,
            'REINFORCE Final Policy (Argmax)',
            'policy_map_REINFORCE.png',
            args.outdir,
            show_probs=probs
        )
        
        # Plot policy probabilities table
        plot_policy_probs_table(
            last_reinforce_agent,
            'REINFORCE Final Policy Probabilities',
            'policy_probs_REINFORCE.png',
            args.outdir
        )
        
        print_summary('REINFORCE', reinforce_steps_all, reinforce_success_all, reinforce_params)
        
        # Plot REINFORCE success rate
        plot_success_rate(
            {'REINFORCE': reinforce_success_all},
            'REINFORCE Success Rate vs Episode',
            'success_rate_REINFORCE.png',
            args.outdir
        )
    
    # =========================================================================
    # Comparison plot (if both algorithms run)
    # =========================================================================
    if args.algo == 'both':
        print(f"\n{'='*60}")
        print("Generating comparison plot...")
        print(f"{'='*60}")
        
        plot_learning_curve(
            {'SARSA': sarsa_steps_all, 'REINFORCE': reinforce_steps_all},
            'Comparison: SARSA vs REINFORCE',
            'comparison_steps_to_goal.png',
            args.outdir
        )
        
        # Comparison success rate
        plot_success_rate(
            {'SARSA': sarsa_success_all, 'REINFORCE': reinforce_success_all},
            'Comparison: Success Rate',
            'comparison_success_rate.png',
            args.outdir
        )
    
    print(f"\n{'='*60}")
    print("DONE! All results saved to:", args.outdir)
    print(f"{'='*60}")
    
    # List generated files
    print("\nGenerated files:")
    for f in sorted(os.listdir(args.outdir)):
        if f.endswith('.png'):
            print(f"  - {f}")


if __name__ == '__main__':
    main()
