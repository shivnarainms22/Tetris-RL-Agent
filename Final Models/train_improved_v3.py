"""
Improved Tetris RL Training Script V3
Optimized for line-clearing performance + visualizing training progress

Main improvements:
- More aggressive line-clear rewards (encourage clearing)
- Near-line-clear shaping (encourage filling rows)  # (note: not explicitly implemented beyond shaping here)
- Periodically save gameplay videos to show training progress  # (note: video saving not included in this script)
- Plot training curves to visualize learning improvement
"""

import gymnasium as gym
import numpy as np
from tetris_gymnasium.wrappers.grouped import GroupedActionsObservations
from tetris_gymnasium.wrappers.observation import FeatureVectorObservation
from stable_baselines3 import DQN
from gymnasium import Wrapper
import os
from datetime import datetime
import time
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend to avoid GUI issues

# ============================================
# 1) V3 improved reward function (emphasize line clears)
# ============================================

class V3RewardWrapper(Wrapper):
    """
    V3 reward shaping: GA-optimized feature weights + line-clear rewards
    Feature weights come from a paper's genetic algorithm optimization results
    """

    def __init__(self, env):
        super().__init__(env)
        self.prev_aggregate_height = 0
        self.prev_holes = 0
        self.prev_bumpiness = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        board = info.get("board", None)
        if board is not None and self._is_valid_board(board):
            self.prev_aggregate_height = self._get_aggregate_height(board)
            self.prev_holes = self._get_holes(board)
            self.prev_bumpiness = self._get_bumpiness(board)
        else:
            self.prev_aggregate_height = 0
            self.prev_holes = 0
            self.prev_bumpiness = 0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        lines_cleared = info.get("lines_cleared", 0)
        board = info.get("board", None)

        improved_reward = 0.0

        # 1) Line-clear reward (based on reported weight +0.760666, scaled for RL training)
        if lines_cleared > 0:
            improved_reward += lines_cleared * 76  # 0.760666 * 100 ≈ 76 per line
            if lines_cleared == 4:
                improved_reward += 200  # extra bonus for Tetris
            elif lines_cleared >= 2:
                improved_reward += 50   # extra bonus for multi-line clears

        # 2) Shaping reward based on GA weights
        # Use deltas and scale weights so penalties are comparable to line rewards
        if board is not None and self._is_valid_board(board):
            curr_height = self._get_aggregate_height(board)
            curr_holes = self._get_holes(board)
            curr_bumpiness = self._get_bumpiness(board)

            height_delta = curr_height - self.prev_aggregate_height
            holes_delta = curr_holes - self.prev_holes
            bumpiness_delta = curr_bumpiness - self.prev_bumpiness

            # Reported weight * scaling factor to make penalties meaningful
            # Aggregate Height: -0.510066 * 5 ≈ -2.5 per unit height increase
            improved_reward += -0.510066 * height_delta * 5

            # Holes: -0.35663 * 30 ≈ -10.7 per hole increase (most important)
            improved_reward += -0.35663 * holes_delta * 30

            # Bumpiness: -0.184483 * 5 ≈ -0.9 per unit bumpiness increase
            improved_reward += -0.184483 * bumpiness_delta * 5

            self.prev_aggregate_height = curr_height
            self.prev_holes = curr_holes
            self.prev_bumpiness = curr_bumpiness

        # 3) Survival reward
        improved_reward += 0.01

        # 4) Game-over penalty
        if terminated:
            improved_reward -= 100

        return obs, improved_reward, terminated, truncated, info

    def _is_valid_board(self, board):
        """Check if board is a valid 2D array"""
        return board is not None and hasattr(board, "shape") and len(board.shape) == 2

    def _get_board_bounds(self, board):
        """Get the playable region column bounds"""
        cols = board.shape[1]
        if cols > 10:
            start_col = 4
            end_col = cols - 4
        else:
            start_col = 0
            end_col = cols
        return start_col, end_col

    def _get_column_heights(self, board):
        """Get height of each column"""
        start_col, end_col = self._get_board_bounds(board)
        heights = []
        rows = board.shape[0]

        for col in range(start_col, end_col):
            height = 0
            for row in range(rows):
                if board[row, col] > 1:
                    height = rows - row
                    break
            heights.append(height)
        return heights

    def _get_aggregate_height(self, board):
        """Aggregate Height: sum of all column heights"""
        return sum(self._get_column_heights(board))

    def _get_holes(self, board):
        """Holes: empty cells that have at least one block above them"""
        start_col, end_col = self._get_board_bounds(board)
        holes = 0
        rows = board.shape[0]

        for col in range(start_col, end_col):
            found_block = False
            for row in range(rows):
                if board[row, col] > 1:
                    found_block = True
                elif found_block and board[row, col] <= 1:
                    holes += 1
        return holes

    def _get_bumpiness(self, board):
        """Bumpiness: sum of adjacent column height differences"""
        heights = self._get_column_heights(board)
        bumpiness = 0
        for i in range(len(heights) - 1):
            bumpiness += abs(heights[i] - heights[i + 1])
        return bumpiness


# ============================================
# 2) Create environment
# ============================================

def make_env(render_mode=None):
    """Create Tetris env and apply wrappers"""
    env = gym.make("tetris_gymnasium/Tetris", render_mode=render_mode)
    feature_env = FeatureVectorObservation(env)
    env = GroupedActionsObservations(
        env,
        observation_wrappers=[feature_env]
    )
    env = V3RewardWrapper(env)
    return env


# ============================================
# 3) Visualization utilities
# ============================================

class TrainingVisualizer:
    """Training progress visualization utility"""
    def __init__(self, save_dir="training_visualization"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(f"{save_dir}/plots", exist_ok=True)

        # Logged training metrics
        self.phases = []
        self.avg_lines = []
        self.games_with_lines = []
        self.avg_steps = []
        self.avg_rewards = []
        self.max_lines = []  # max lines cleared in eval
        self.min_lines = []  # min lines cleared in eval

    def add_phase_data(self, phase, avg_lines, games_with_lines, avg_steps, avg_reward, max_lines, min_lines):
        """Add metrics for one phase"""
        self.phases.append(phase)
        self.avg_lines.append(avg_lines)
        self.games_with_lines.append(games_with_lines)
        self.avg_steps.append(avg_steps)
        self.avg_rewards.append(avg_reward)
        self.max_lines.append(max_lines)
        self.min_lines.append(min_lines)

    def plot_training_curve(self, phase):
        """Plot training curves (multiple figures)"""
        # Figure 1: main metrics (2x2)
        fig1, axes1 = plt.subplots(2, 2, figsize=(15, 10))
        fig1.suptitle(
            f"Tetris RL Training Progress - Main Metrics (Phase {phase}%)",
            fontsize=16, fontweight="bold"
        )

        # 1) Avg lines (with min/max range)
        axes1[0, 0].plot(self.phases, self.avg_lines, "b-o", linewidth=2.5, markersize=8, label="Average", zorder=3)
        axes1[0, 0].fill_between(self.phases, self.min_lines, self.max_lines, alpha=0.2, color="blue", label="Range")
        axes1[0, 0].set_title("Lines Cleared per Game", fontsize=13, fontweight="bold")
        axes1[0, 0].set_xlabel("Training Phase (%)", fontsize=11)
        axes1[0, 0].set_ylabel("Lines", fontsize=11)
        axes1[0, 0].grid(True, alpha=0.3, linestyle="--")
        axes1[0, 0].set_ylim(bottom=0)
        axes1[0, 0].legend()

        # 2) Success rate (% games with any line clears)
        success_rate = [g / 5 * 100 for g in self.games_with_lines]
        axes1[0, 1].plot(self.phases, success_rate, "g-o", linewidth=2.5, markersize=8)
        axes1[0, 1].fill_between(self.phases, success_rate, 0, alpha=0.3)
        axes1[0, 1].set_title("Success Rate: Games with Line Clears", fontsize=13, fontweight="bold")
        axes1[0, 1].set_xlabel("Training Phase (%)", fontsize=11)
        axes1[0, 1].set_ylabel("Percentage (%)", fontsize=11)
        axes1[0, 1].grid(True, alpha=0.3, linestyle="--")
        axes1[0, 1].set_ylim([0, 100])

        # 3) Avg steps (survival)
        axes1[1, 0].plot(self.phases, self.avg_steps, "r-o", linewidth=2.5, markersize=8)
        axes1[1, 0].set_title("Average Steps per Game (Survival)", fontsize=13, fontweight="bold")
        axes1[1, 0].set_xlabel("Training Phase (%)", fontsize=11)
        axes1[1, 0].set_ylabel("Steps", fontsize=11)
        axes1[1, 0].grid(True, alpha=0.3, linestyle="--")
        axes1[1, 0].set_ylim(bottom=0)

        # 4) Avg reward
        axes1[1, 1].plot(self.phases, self.avg_rewards, "m-o", linewidth=2.5, markersize=8)
        axes1[1, 1].set_title("Average Reward per Game", fontsize=13, fontweight="bold")
        axes1[1, 1].set_xlabel("Training Phase (%)", fontsize=11)
        axes1[1, 1].set_ylabel("Reward", fontsize=11)
        axes1[1, 1].grid(True, alpha=0.3, linestyle="--")

        plt.tight_layout()
        plt.savefig(f"{self.save_dir}/plots/training_curve_phase_{phase}.png", dpi=150, bbox_inches="tight")
        plt.close()

        # Figure 2: lines + success rate (dual axis)
        fig2, ax2 = plt.subplots(1, 1, figsize=(12, 6))
        ax2_twin = ax2.twinx()

        line1 = ax2.plot(self.phases, self.avg_lines, "b-o", linewidth=2.5, markersize=8, label="Avg Lines", zorder=3)
        ax2.fill_between(self.phases, self.min_lines, self.max_lines, alpha=0.2, color="blue")
        ax2.set_xlabel("Training Phase (%)", fontsize=12, fontweight="bold")
        ax2.set_ylabel("Lines Cleared", fontsize=12, fontweight="bold", color="blue")
        ax2.tick_params(axis="y", labelcolor="blue")
        ax2.grid(True, alpha=0.3, linestyle="--")
        ax2.set_ylim(bottom=0)

        line2 = ax2_twin.plot(self.phases, success_rate, "g-s", linewidth=2.5, markersize=8, label="Success Rate (%)")
        ax2_twin.set_ylabel("Success Rate (%)", fontsize=12, fontweight="bold")
        ax2_twin.set_ylim([0, 100])

        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax2.legend(lines, labels, loc="upper left", fontsize=10)

        ax2.set_title("Learning Progress: Lines Cleared & Success Rate", fontsize=14, fontweight="bold", pad=20)
        plt.tight_layout()
        plt.savefig(f"{self.save_dir}/plots/learning_progress_phase_{phase}.png", dpi=150, bbox_inches="tight")
        plt.close()

        # Figure 3: improvement trend vs baseline
        fig3, ax3 = plt.subplots(1, 1, figsize=(12, 6))
        if len(self.avg_lines) > 1:
            baseline = self.avg_lines[0] if self.avg_lines[0] > 0 else 0.1
            improvement = [(x - baseline) / baseline * 100 if baseline > 0 else 0 for x in self.avg_lines]

            ax3.plot(self.phases, improvement, "g-o", linewidth=3, markersize=10)
            ax3.axhline(y=0, linestyle="--", alpha=0.5, linewidth=1)
            ax3.fill_between(self.phases, improvement, 0, where=[i >= 0 for i in improvement], alpha=0.3, label="Improvement")
            ax3.fill_between(self.phases, improvement, 0, where=[i < 0 for i in improvement], alpha=0.3, label="Regression")
            ax3.set_title("Performance Improvement Over Baseline", fontsize=14, fontweight="bold")
            ax3.set_xlabel("Training Phase (%)", fontsize=12, fontweight="bold")
            ax3.set_ylabel("Improvement (%)", fontsize=12, fontweight="bold")
            ax3.grid(True, alpha=0.3, linestyle="--")
            ax3.legend(fontsize=10)

        plt.tight_layout()
        plt.savefig(f"{self.save_dir}/plots/improvement_trend_phase_{phase}.png", dpi=150, bbox_inches="tight")
        plt.close()

        print("  📊 Training plots saved:")
        print(f"     - training_visualization/plots/training_curve_phase_{phase}.png (main metrics)")
        print(f"     - training_visualization/plots/learning_progress_phase_{phase}.png (learning progress)")
        print(f"     - training_visualization/plots/improvement_trend_phase_{phase}.png (improvement trend)")


# ============================================
# 4) Training setup
# ============================================

train_env = make_env()

# ============================================
# 5) Create Agent
# ============================================

os.makedirs("models", exist_ok=True)

import torch
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

agent = DQN(
    "MlpPolicy",
    train_env,
    verbose=0,
    learning_rate=0.001,
    buffer_size=1_000_000,     # 1M buffer (fits in 32GB RAM)
    learning_starts=10_000,
    batch_size=2048,           # 4080 can handle this
    gamma=0.99,
    exploration_fraction=0.4,
    exploration_final_eps=0.05,
    train_freq=2,
    target_update_interval=1000,
    device="cuda",             # force GPU
    tensorboard_log="./tensorboard_logs/",
)

# ============================================
# 6) Training (with visualization + line-clear stats)
# ============================================

total_steps = 1_500_000
num_phases = 10
steps_per_phase = total_steps // num_phases

visualizer = TrainingVisualizer()
start_time = time.time()

print("=" * 70)
print("Tetris RL Training V3 - With Visualization")
print("=" * 70)
print("During training, it will:")
print("  1. Display line-clear statistics every 10% progress")
print("  2. Generate multiple training plots every 20% progress (to visualize learning progress)")
print("=" * 70)
print()

for phase in range(num_phases):
    agent.learn(
        total_timesteps=steps_per_phase,
        reset_num_timesteps=False,
        log_interval=1000
    )

    # Time + speed stats
    elapsed_time = time.time() - start_time
    completed_steps = (phase + 1) * steps_per_phase
    steps_per_second = completed_steps / elapsed_time if elapsed_time > 0 else 0

    remaining_steps = total_steps - completed_steps
    estimated_remaining_time = remaining_steps / steps_per_second if steps_per_second > 0 else 0

    progress = int((phase + 1) * 100 / num_phases)

    elapsed_min = int(elapsed_time // 60)
    elapsed_sec = int(elapsed_time % 60)
    remaining_min = int(estimated_remaining_time // 60)
    remaining_sec = int(estimated_remaining_time % 60)

    # Evaluate agent's line-clearing ability
    test_env = make_env()
    test_games_with_lines = 0
    total_test_lines = 0
    total_test_steps = 0
    total_test_rewards = 0
    test_lines_list = []

    for test_game in range(5):
        test_obs, test_info = test_env.reset(seed=phase * 100 + test_game)
        test_lines = 0
        test_steps = 0
        test_reward = 0.0

        for _ in range(200):
            test_action, _ = agent.predict(test_obs, deterministic=True)
            test_obs, reward, test_terminated, test_truncated, test_info = test_env.step(test_action)
            test_steps += 1
            test_reward += reward
            test_lines += test_info.get("lines_cleared", 0)

            if test_terminated or test_truncated:
                break

        if test_lines > 0:
            test_games_with_lines += 1

        total_test_lines += test_lines
        total_test_steps += test_steps
        total_test_rewards += test_reward
        test_lines_list.append(test_lines)

    test_env.close()

    avg_lines = total_test_lines / 5
    avg_steps = total_test_steps / 5
    avg_reward = total_test_rewards / 5
    max_lines = max(test_lines_list) if test_lines_list else 0
    min_lines = min(test_lines_list) if test_lines_list else 0

    visualizer.add_phase_data(progress, avg_lines, test_games_with_lines, avg_steps, avg_reward, max_lines, min_lines)

    print(
        f"Training progress: {progress}% ({phase + 1}/{num_phases}) | "
        f"Elapsed: {elapsed_min}m{elapsed_sec}s | "
        f"Speed: {steps_per_second:.1f} steps/s | "
        f"Est remaining: {remaining_min}m{remaining_sec}s"
    )
    print(
        f"  Line-clear stats: {test_games_with_lines}/5 games cleared lines | "
        f"Avg lines/game: {avg_lines:.2f} | Avg steps: {avg_steps:.1f} | Avg reward: {avg_reward:.1f}"
    )

    # Generate plots every 20% progress
    if (phase + 1) % 2 == 0:
        print("\n  📊 Generating plots...")
        visualizer.plot_training_curve(progress)
        print()

# ============================================
# 7) Save model
# ============================================

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
model_path = f"models/tetris_dqn_improved_v3_{timestamp}"
agent.save(model_path)
print(f"\nModel saved to: {model_path}.zip")

visualizer.plot_training_curve(100)
print("\nFinal training plots saved.")

# ============================================
# 8) Quick test
# ============================================

test_env = make_env()
results = []

for game in range(5):
    obs, info = test_env.reset(seed=game)
    steps = 0
    total_reward = 0.0
    lines_cleared = 0

    while True:
        action, _ = agent.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = test_env.step(action)
        steps += 1
        total_reward += reward
        lines_cleared += info.get("lines_cleared", 0)

        if terminated or truncated:
            break

    results.append({
        "game": game + 1,
        "steps": steps,
        "lines": lines_cleared,
        "reward": total_reward
    })
    print(f"Game {game + 1}: steps={steps:4d}, lines={lines_cleared:2d}, reward={total_reward:7.1f}")

avg_steps = np.mean([r["steps"] for r in results])
avg_lines = np.mean([r["lines"] for r in results])
print(f"Average: steps={avg_steps:.1f}, lines={avg_lines:.1f}")

test_env.close()
train_env.close()

print("\n" + "=" * 70)
print("Training complete!")
print("=" * 70)
print("Visualization files saved at: training_visualization/plots/")
print("  - training_curve_phase_XX.png: main metrics (4 subplots)")
print("  - learning_progress_phase_XX.png: learning progress comparison")
print("  - improvement_trend_phase_XX.png: improvement trend")
print("=" * 70)
