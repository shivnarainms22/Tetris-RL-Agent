"""
Test and visualize a trained Agent (custom model path version)
"""

import gymnasium as gym
from tetris_gymnasium.wrappers.grouped import GroupedActionsObservations
from tetris_gymnasium.wrappers.observation import FeatureVectorObservation
from stable_baselines3 import DQN
import cv2
import os

# ============================================
# Config - change model path here
# ============================================

MODEL_PATH = "Trained Model/tetris_dqn_improved_v3_20251210_084823.zip"  # change to your model path
SEED = 3725  # game seed


# ============================================
# 1) Create environment (same as training)
# ============================================

def make_env(render_mode=None, use_improved_reward=False):
    """
    Create environment and keep it consistent with training setup
    """
    from gymnasium import Wrapper

    env = gym.make("tetris_gymnasium/Tetris", render_mode=render_mode)
    feature_env = FeatureVectorObservation(env)
    env = GroupedActionsObservations(
        env,
        observation_wrappers=[feature_env]
    )

    if use_improved_reward:
        model_name = os.path.basename(MODEL_PATH)

        if "v3" in model_name:
            class V3RewardWrapper(Wrapper):
                def step(self, action):
                    obs, reward, terminated, truncated, info = self.env.step(action)
                    lines_cleared = info.get("lines_cleared", 0)

                    improved_reward = reward
                    if lines_cleared > 0:
                        improved_reward += lines_cleared * 500
                        if lines_cleared == 4:
                            improved_reward += 1000
                        elif lines_cleared >= 2:
                            improved_reward += 200

                    improved_reward += 0.01
                    if terminated:
                        improved_reward -= 100

                    return obs, improved_reward, terminated, truncated, info

            env = V3RewardWrapper(env)

        else:
            class AdvancedRewardWrapper(Wrapper):
                def step(self, action):
                    obs, reward, terminated, truncated, info = self.env.step(action)
                    lines_cleared = info.get("lines_cleared", 0)

                    improved_reward = reward
                    if lines_cleared > 0:
                        improved_reward += lines_cleared * 200
                        if lines_cleared == 4:
                            improved_reward += 500
                        elif lines_cleared >= 2:
                            improved_reward += 100

                    improved_reward += 0.05
                    if terminated:
                        improved_reward -= 50

                    return obs, improved_reward, terminated, truncated, info

            env = AdvancedRewardWrapper(env)

    return env


# ============================================
# 2) Load model
# ============================================

print(f"Loading model: {os.path.basename(MODEL_PATH)}")
agent = DQN.load(MODEL_PATH)
print("Model loaded successfully!\n")

use_improved_reward = "improved" in os.path.basename(MODEL_PATH)

if use_improved_reward:
    if "v3" in os.path.basename(MODEL_PATH):
        print("Detected improved V3 model — using the corresponding reward function.\n")
    elif "vbad" in os.path.basename(MODEL_PATH):
        print("Detected vbad model (simple reward).\n")
    else:
        print("Detected improved model — using the corresponding reward function.\n")


# ============================================
# 3) Visualization mode: watch the agent play
# ============================================

print("=" * 60)
print("Visualization mode: Watch the agent play")
print("=" * 60)
print(f"Model: {os.path.basename(MODEL_PATH)}")
print(f"Seed: {SEED}")
print("Instructions:")
print("  - Press any key to start")
print("  - Press 'q' during the game to quit")
print("=" * 60)

visual_env = make_env(render_mode="human", use_improved_reward=use_improved_reward)

obs, info = visual_env.reset(seed=SEED)
steps = 0
total_reward = 0
lines_cleared = 0

visual_env.render()
print("\nWaiting for key press to start...")
cv2.waitKey(0)
print("\nGame started!\n")

while True:
    action, _ = agent.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = visual_env.step(action)

    steps += 1
    total_reward += reward

    current_lines = info.get("lines_cleared", 0)
    if current_lines > 0:
        lines_cleared += current_lines
        print(f"✨ Line clear! Cleared {current_lines} line(s) (total: {lines_cleared})")

    print(
        f"Steps: {steps:4d} | Total reward: {total_reward:8.2f} | Lines: {lines_cleared:2d}",
        end="\r"
    )

    visual_env.render()

    key = cv2.waitKey(750)  # 750ms delay
    if key == ord("q"):
        print("\n\nUser quit.")
        break

    if terminated or truncated:
        print("\n\nGame over!")
        break

print("\nFinal stats:")
print(f"  Total steps: {steps}")
print(f"  Total lines: {lines_cleared}")
print(f"  Total reward: {total_reward:.1f}")

print("\nPress any key to close the window...")
cv2.waitKey(0)
visual_env.close()

print("\nTest finished!")
