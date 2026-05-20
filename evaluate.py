"""
evaluate.py — Watch & Test Your Trained Agent
===============================================
This file loads a trained model and lets you SEE it play CartPole.

WHY EVALUATE SEPARATELY FROM TRAINING?
  During training, the agent is always in "learning mode":
    - Epsilon is nonzero (some random actions)
    - Rewards may be shaped
    - No rendering (rendering slows training massively)

  Evaluation uses a CLEAN setup:
    - Epsilon = 0 (always pick best action — pure exploitation)
    - Raw rewards (no shaping — fair benchmark)
    - Rendering ON (so you can watch it!)
    - Multiple episodes averaged (a single episode is noisy)

  This is how professional ML engineers validate their models:
  separate the "learning" from the "evaluation" to get honest metrics.

HOW TO RUN:
  python evaluate.py
  python evaluate.py --model checkpoints/best_model.pth  (custom model)
  python evaluate.py --episodes 20 --no-render            (headless, 20 episodes)

PREREQUISITES:
  pip install gymnasium[classic-control] torch numpy
  (The [classic-control] extra installs the visual renderer for CartPole)
"""

import os
import argparse
import numpy as np
import gymnasium as gym

from agent import DQNAgent


def evaluate(
    model_path: str  = "checkpoints/best_model.pth",
    num_episodes: int = 10,
    render: bool      = True,
):
    """
    Load a trained DQN model and evaluate it.

    Args:
        model_path:   Path to saved .pth checkpoint
        num_episodes: How many episodes to run
        render:       Whether to show the visual window

    Returns:
        List of scores (one per episode)
    """

    # ── Guard: check model file exists ─────────────────────────────────────
    if not os.path.exists(model_path):
        print(f"[Error] Model file not found: {model_path}")
        print("        Run  python train.py  first to train a model.")
        return []

    # ── Environment ─────────────────────────────────────────────────────────
    # render_mode="human" opens a visual window
    # render_mode=None runs headlessly (faster, for benchmarking)
    render_mode = "human" if render else None
    env = gym.make("CartPole-v1", render_mode=render_mode)

    state_size  = env.observation_space.shape[0]
    action_size = env.action_space.n

    # ── Load Agent ──────────────────────────────────────────────────────────
    # We initialize with the same architecture used during training.
    # Then load() restores the saved weights.
    agent = DQNAgent(
        state_size  = state_size,
        action_size = action_size,
        hidden_size = 128,
    )
    agent.load(model_path)

    # ── Evaluation Loop ──────────────────────────────────────────────────────
    scores = []

    print()
    print(f"Evaluating model: {model_path}")
    print(f"Episodes: {num_episodes}  |  Render: {render}")
    print("-" * 40)

    for episode in range(1, num_episodes + 1):
        state, _ = env.reset()
        total_reward = 0.0

        for step in range(500):
            # Act with training=False → epsilon = 0 → always pick best action
            # This is pure GREEDY policy: no exploration at all.
            action = agent.act(state, training=False)

            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward

            if terminated or truncated:
                break

        scores.append(total_reward)
        print(f"  Episode {episode:>3}: score = {total_reward:.0f}")

    env.close()

    # ── Summary ─────────────────────────────────────────────────────────────
    mean_score = np.mean(scores)
    std_score  = np.std(scores)
    min_score  = np.min(scores)
    max_score  = np.max(scores)

    print()
    print("── Evaluation Summary ──────────────────────────────")
    print(f"  Episodes     : {num_episodes}")
    print(f"  Mean score   : {mean_score:.2f}")
    print(f"  Std dev      : {std_score:.2f}   (lower = more consistent)")
    print(f"  Min / Max    : {min_score:.0f} / {max_score:.0f}")
    print()

    # CartPole is "solved" if avg ≥ 475 over 100 episodes
    if mean_score >= 475:
        print("  ✅ Performance: SOLVED threshold met! (≥ 475 avg)")
    elif mean_score >= 400:
        print("  🟡 Performance: Strong but not fully solved yet.")
    else:
        print("  🔴 Performance: Still learning. Train more episodes.")
    print()

    return scores


# ─────────────────────────────────────────────
# CLI ARGUMENT PARSING
# ─────────────────────────────────────────────

def parse_args():
    """
    WHY ARGPARSE?
      Hard-coding settings inside the script is bad practice.
      argparse lets you tweak behavior from the command line without editing code.
      It's the professional way to write runnable Python scripts.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate a trained DQN agent on CartPole-v1"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="checkpoints/best_model.pth",
        help="Path to the trained model checkpoint (.pth file)"
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="Number of evaluation episodes (default: 10)"
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Disable visual rendering (useful for remote/headless servers)"
    )
    return parser.parse_args()


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()
    evaluate(
        model_path   = args.model,
        num_episodes = args.episodes,
        render       = not args.no_render,
    )
