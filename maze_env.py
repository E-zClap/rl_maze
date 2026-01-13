"""
Simple 3x3 Maze Environment for Reinforcement Learning.

Grid Layout:
    S0  S1  S2      (top row)
    S3  S4  S5      (middle row)
    S6  S7  S8      (bottom row)

Start: S0 (top-left)
Goal:  S8 (bottom-right, terminal)

Reward: r=1 only for transition S7->S8, r=0 otherwise.

Walls (blocked moves) - typical layout from Q-learning slides:
    - Between S1 and S4 (cannot move down from S1 or up from S4)
    - Between S3 and S4 (cannot move right from S3 or left from S4)
    - Between S5 and S8 (cannot move down from S5 or up from S8)

This creates a maze where the agent must navigate around internal walls.
"""

import numpy as np
from typing import Tuple, Dict, Optional

# Action definitions
UP = 0
DOWN = 1
LEFT = 2
RIGHT = 3

ACTION_NAMES = {UP: 'UP', DOWN: 'DOWN', LEFT: 'LEFT', RIGHT: 'RIGHT'}
ACTION_SYMBOLS = {UP: '↑', DOWN: '↓', LEFT: '←', RIGHT: '→'}


class MazeEnv:
    """
    Simple 3x3 Maze Environment.
    
    State layout (3x3 grid):
        0  1  2
        3  4  5
        6  7  8
    
    Actions: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT
    """
    
    def __init__(self, max_steps: int = 100):
        """
        Initialize the maze environment.
        
        Args:
            max_steps: Maximum steps per episode before termination.
        """
        # Grid dimensions (4x4)
        self.grid_rows = 4
        self.grid_cols = 4
        self.n_states = 16
        self.n_actions = 4
        self.start_state = 10
        self.goal_state = 15
        self.max_steps = max_steps
        
        # Define blocked edges (walls)
        # More complex layout for 4x4
        self.blocked_moves = {
            # Wall between S1(0,1) and S5(1,1) [Horizontal]
            (1, DOWN), (5, UP),
            # Wall between S2(0,2) and S6(1,2) [Horizontal]
            (2, DOWN), (6, UP),
            # Wall between S4(1,0) and S5(1,1) [Vertical]
            (4, RIGHT), (5, LEFT),
            # Wall between S6(1,2) and S7(1,3) [Vertical]
            (6, RIGHT), (7, LEFT),
            # Wall between S5(1,1) and S9(2,1) [Horizontal]
            (5, DOWN), (9, UP),
            # Wall between S9(2,1) and S10(2,2) [Vertical]
            (9, RIGHT), (10, LEFT),
            # Wall between S10(2,2) and S14(3,2) [Horizontal]
            (10, DOWN), (14, UP),
            # Wall between S11(2,3) and S15(3,3) [Horizontal]
            (11, DOWN), (15, UP),
        }
        
        # Current state
        self.state = self.start_state
        self.steps = 0
        
    def _state_to_coord(self, state: int) -> Tuple[int, int]:
        """Convert state index to (row, col) coordinates."""
        return state // self.grid_cols, state % self.grid_cols
    
    def _coord_to_state(self, row: int, col: int) -> int:
        """Convert (row, col) coordinates to state index."""
        return row * self.grid_cols + col
    
    def reset(self) -> int:
        """
        Reset the environment to the start state.
        
        Returns:
            Initial state (S0).
        """
        self.state = self.start_state
        self.steps = 0
        return self.state
    
    def step(self, action: int) -> Tuple[int, float, bool, Dict]:
        """
        Take an action in the environment.
        
        Args:
            action: Action to take (0=UP, 1=DOWN, 2=LEFT, 3=RIGHT).
            
        Returns:
            Tuple of (next_state, reward, done, info).
        """
        assert 0 <= action < self.n_actions, f"Invalid action: {action}"
        
        self.steps += 1
        old_state = self.state
        
        # Check if move is blocked by internal wall
        if (self.state, action) in self.blocked_moves:
            next_state = self.state  # Stay in place
        else:
            # Compute intended next position
            row, col = self._state_to_coord(self.state)
            
            if action == UP:
                new_row, new_col = row - 1, col
            elif action == DOWN:
                new_row, new_col = row + 1, col
            elif action == LEFT:
                new_row, new_col = row, col - 1
            elif action == RIGHT:
                new_row, new_col = row, col + 1
            else:
                new_row, new_col = row, col
            
            # Check boundaries
            if 0 <= new_row < self.grid_rows and 0 <= new_col < self.grid_cols:
                next_state = self._coord_to_state(new_row, new_col)
            else:
                next_state = self.state  # Stay in place (hit boundary)
        
        self.state = next_state
        
        # Reward: +1 only for reaching S15 (Goal)
        if next_state == self.goal_state and old_state != self.goal_state:
            reward = 1.0
        else:
            reward = 0.0
        
        # Check termination
        done = (self.state == self.goal_state) or (self.steps >= self.max_steps)
        
        info = {
            'success': self.state == self.goal_state,
            'steps': self.steps,
            'timeout': self.steps >= self.max_steps and self.state != self.goal_state
        }
        
        return next_state, reward, done, info
    
    def get_valid_actions(self, state: Optional[int] = None) -> list:
        """
        Get list of actions that actually move the agent (not blocked or boundary).
        
        Args:
            state: State to check (default: current state).
            
        Returns:
            List of valid action indices.
        """
        if state is None:
            state = self.state
            
        valid = []
        row, col = self._state_to_coord(state)
        
        for action in range(self.n_actions):
            if (state, action) in self.blocked_moves:
                continue
            
            if action == UP and row > 0:
                valid.append(action)
            elif action == DOWN and row < self.grid_rows - 1:
                valid.append(action)
            elif action == LEFT and col > 0:
                valid.append(action)
            elif action == RIGHT and col < self.grid_cols - 1:
                valid.append(action)
        
        return valid
    
    def render(self) -> str:
        """
        Render the current state as a string.
        
        Returns:
            String representation of the maze.
        """
        lines = []
        lines.append("+" + "---+" * self.grid_cols)
        
        for row in range(self.grid_rows):
            row_str = "|"
            for col in range(self.grid_cols):
                state = row * self.grid_cols + col
                if state == self.state:
                    cell = " A "  # Agent
                elif state == self.goal_state:
                    cell = " G "  # Goal
                elif state == self.start_state and self.state != self.start_state:
                    cell = " S "  # Start
                else:
                    cell = f"S{state:<2}"  # Align
                
                # Check for right wall
                right_wall = (state, RIGHT) in self.blocked_moves or col == self.grid_cols - 1
                row_str += cell + ("|" if right_wall or col == self.grid_cols - 1 else " ")
            
            lines.append(row_str)
            
            # Bottom walls
            bottom_str = "+"
            for col in range(self.grid_cols):
                state = row * self.grid_cols + col
                bottom_wall = (state, DOWN) in self.blocked_moves or row == self.grid_rows - 1
                bottom_str += "---+" if bottom_wall or row == self.grid_rows - 1 else "   +"
            lines.append(bottom_str)
        
        return "\n".join(lines)


def test_environment():
    """Test the maze environment."""
    print("Testing MazeEnv...")
    env = MazeEnv(max_steps=50)
    
    print("\nInitial state:")
    print(env.render())
    
    # Manual path test: S0 -> S1 -> S2 -> S5 -> S4 -> S7 -> S8
    print("\nTesting manual path from S0 to S8:")
    env.reset()
    
    actions = [RIGHT, RIGHT, DOWN, DOWN, LEFT, DOWN, RIGHT]
    action_names = ['RIGHT', 'RIGHT', 'DOWN', 'DOWN', 'LEFT', 'DOWN', 'RIGHT']
    
    for i, (a, name) in enumerate(zip(actions, action_names)):
        old_state = env.state
        next_state, reward, done, info = env.step(a)
        print(f"Step {i+1}: S{old_state} --{name}--> S{next_state}, reward={reward}, done={done}")
        if done:
            print(f"  Goal reached: {info['success']}")
            break
    
    print("\nFinal state:")
    print(env.render())
    
    # Test blocked moves
    print("\nTesting blocked moves:")
    env.reset()
    env.state = 1  # Set to S1
    _, _, _, _ = env.step(DOWN)  # Try to go down (blocked)
    print(f"From S1, DOWN -> S{env.state} (should stay at S1)")
    
    env.state = 3  # Set to S3
    _, _, _, _ = env.step(RIGHT)  # Try to go right (blocked)
    print(f"From S3, RIGHT -> S{env.state} (should stay at S3)")
    
    env.state = 5  # Set to S5
    _, _, _, _ = env.step(DOWN)  # Try to go down (blocked)
    print(f"From S5, DOWN -> S{env.state} (should stay at S5)")


if __name__ == "__main__":
    test_environment()
