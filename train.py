"""
train.py — The Training Loop
==============================
This file orchestrates HOW and WHEN the agent learns.

WHY A SEPARATE TRAINING FILE?
  The agent (agent.py) defines the model and learning rules.
  The training loop decides:
    - How many episodes to run
    - When to log progress
    - When to save checkpoints
    - When to stop early (if we've already "solved" the problem)
    - Reward shaping (tweaking rewards to guide learning faster)

  This separation is the standard in professional RL codebases
  (OpenAI, DeepMind, Stable-Baselines3 all do this).

WHAT IS CARTPOLE?
  CartPole is a classic RL benchmark. A pole is balanced on a cart.
  - State: [cart_position, cart_velocity, pole_angle, pole_angular_velocity]
  - Actions: push cart LEFT (0) or RIGHT (1)
  - Reward: +1 for every step the pole stays upright
  - Episode ends when: pole angle > 12°, cart out of bounds, or 500 steps reached
  - SOLVED when: average score ≥ 475 over 100 consecutive episodes

HOW TO RUN:
  pip install gymnasium torch numpy
  python train.py
"""

import os
import time
import numpy as np
import gymnasium as gym

from agent import DQNAgent


# ─────────────────────────────────────────────
# REWARD SHAPING
# ─────────────────────────────────────────────

def shape_reward(state, reward: float, done: bool) -> float:
    """
    WHY SHAPE REWARDS?
      The default CartPole reward (+1 per step, 0 at end) gives the agent
      very little signal about HOW WELL it's doing moment to moment.
      Reward shaping gives the agent denser feedback to learn from faster.

    WHAT WE ADD:
      1. Penalty for large pole angle → "stay upright!"
         The pole angle is state[2]. Penalize proportionally to how tilted it is.

      2. Penalty for being far from center → "stay near the middle!"
         The cart position is state[0]. Penalize for drifting to the edges.

      3. Large penalty on failure → "dying is very bad!"
         Reinforces that letting the pole fall is severely negative.

    WHY IS THIS PROFESSIONAL PRACTICE?
      Raw sparse rewards make RL very hard (the agent needs luck to stumble on success).
      Dense shaped rewards guide the agent toward good behavior MUCH faster.
      DeepMind uses this extensively — it's called "potential-based reward shaping."

    IMPORTANT: Don't over-shape. If rewards are too hand-crafted, the agent
    learns to game your reward, not the actual task. Keep it subtle.
    """
    pole_angle    = abs(state[2])       # How tilted is the pole? (radians)
    cart_position = abs(state[0])       # How far from center is the cart?

    # Add small negative rewards for bad states
    angle_penalty    = -0.5 * pole_angle       # Penalize tilting
    position_penalty = -0.1 * cart_position    # Penalize drifting

    # Big penalty when episode fails
    failure_penalty = -10.0 if done else 0.0

    return reward + angle_penalty + position_penalty + failure_penalty


# ─────────────────────────────────────────────
# TRAINING CONFIG
# ─────────────────────────────────────────────

CONFIG = {
    # Environment
    "env_name":         "CartPole-v1",
    "max_episodes":     10000,           # Maximum training episodes
    "max_steps":        500,            # Max steps per episode (CartPole-v1 cap)
    "solve_score":      475.0,          # Score to consider "solved"
    "solve_window":     100,            # Average over this many episodes

    # Agent hyperparameters
    "gamma":            0.99,           # Discount factor
    "lr":               7e-4,           # Learning rate
    "epsilon_start":    1.0,            # Start fully random
    "epsilon_end":      0.01,           # Minimum exploration
    "epsilon_decay":    0.990,          # Multiply epsilon by this each episode
    "tau":              1e-3,           # Soft update rate for target network
    "batch_size":       64,             # Mini-batch size for learning
    "buffer_capacity":  100_000,        # Replay buffer size
    "update_every":     4,              # Learn every N steps
    "hidden_size":      128,            # Neurons per hidden layer

    # Misc
    "use_reward_shaping": True,         # Toggle reward shaping on/off
    "checkpoint_dir":   "checkpoints",  # Where to save model weights
    "log_every":        10,             # Print stats every N episodes
    "save_every":       100,            # Save checkpoint every N episodes
}


# ─────────────────────────────────────────────
# TRAINING FUNCTION
# ─────────────────────────────────────────────

def train():
    print("=" * 60)
    print("  DQN CartPole Trainer — Professional RL Setup")
    print("=" * 60)
    print()

    # ── Setup ──────────────────────────────────────────────────────────────
    os.makedirs(CONFIG["checkpoint_dir"], exist_ok=True)

    env = gym.make(CONFIG["env_name"])

    state_size  = env.observation_space.shape[0]   # 4 (cart pos, vel, pole angle, ang vel)
    action_size = env.action_space.n               # 2 (left, right)

    print(f"Environment : {CONFIG['env_name']}")
    print(f"State size  : {state_size}")
    print(f"Action size : {action_size}")
    print(f"Reward shaping: {'ON' if CONFIG['use_reward_shaping'] else 'OFF'}")
    print()

    agent = DQNAgent(
        state_size       = state_size,
        action_size      = action_size,
        gamma            = CONFIG["gamma"],
        lr               = CONFIG["lr"],
        epsilon_start    = CONFIG["epsilon_start"],
        epsilon_end      = CONFIG["epsilon_end"],
        epsilon_decay    = CONFIG["epsilon_decay"],
        tau              = CONFIG["tau"],
        batch_size       = CONFIG["batch_size"],
        buffer_capacity  = CONFIG["buffer_capacity"],
        update_every     = CONFIG["update_every"],
        hidden_size      = CONFIG["hidden_size"],
    )

    # ── Tracking Metrics ───────────────────────────────────────────────────
    # WHY TRACK METRICS?
    #   You can't improve what you don't measure.
    #   Professional ML engineers always track: score, epsilon, loss, time.
    #   This lets you spot training collapse, slow convergence, or plateaus.

    scores          = []           # Raw score per episode
    scores_window   = []           # Rolling window for "solved" check
    best_avg_score  = -np.inf
    start_time      = time.time()

    print(f"{'Episode':>8} | {'Score':>7} | {'Avg(100)':>9} | {'Epsilon':>8} | {'Buffer':>8}")
    print("-" * 55)

    # ── Main Training Loop ─────────────────────────────────────────────────
    for episode in range(1, CONFIG["max_episodes"] + 1):

        # Reset environment for a new episode
        # WHY reset? Each episode is an independent trial.
        # The agent's goal is to maximize the TOTAL reward per episode.
        state, _ = env.reset()
        episode_score = 0.0

        for step in range(CONFIG["max_steps"]):

            # 1. Agent picks an action (explore or exploit)
            action = agent.act(state, training=True)

            # 2. Environment responds
            #    next_state: new state after action
            #    reward:     +1 for surviving this step
            #    terminated: episode ended naturally (pole fell)
            #    truncated:  episode hit max_steps limit
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # 3. Optional: shape the reward for denser feedback
            if CONFIG["use_reward_shaping"]:
                shaped_reward = shape_reward(next_state, reward, terminated)
            else:
                shaped_reward = reward

            # 4. Store experience and (maybe) learn
            #    The agent internally decides whether to learn based on update_every
            agent.step(state, action, shaped_reward, next_state, done)

            # 5. Advance state
            state = next_state
            episode_score += reward   # Track RAW reward (not shaped) for fair comparison

            if done:
                break

        # ── Post-episode ────────────────────────────────────────────────
        # Decay epsilon: become less random as training progresses
        agent.decay_epsilon()

        scores.append(episode_score)
        scores_window.append(episode_score)
        if len(scores_window) > CONFIG["solve_window"]:
            scores_window.pop(0)

        avg_score = np.mean(scores_window)

        # ── Logging ─────────────────────────────────────────────────────
        if episode % CONFIG["log_every"] == 0:
            elapsed = time.time() - start_time
            print(
                f"{episode:>8} | {episode_score:>7.1f} | {avg_score:>9.2f} | "
                f"{agent.epsilon:>8.4f} | {len(agent.memory):>8,d}  [{elapsed:.0f}s]"
            )

        # ── Save Best Model ──────────────────────────────────────────────
        # WHY SAVE THE BEST?
        #   RL training is noisy. The agent can improve then regress.
        #   Saving the BEST checkpoint ensures you can always recover the peak model.
        if avg_score > best_avg_score and len(scores_window) >= CONFIG["solve_window"]:
            best_avg_score = avg_score
            agent.save(os.path.join(CONFIG["checkpoint_dir"], "best_model.pth"))
            print(f"  ✓ New best avg score: {best_avg_score:.2f} — model saved!")

        # ── Periodic Checkpoint ──────────────────────────────────────────
        if episode % CONFIG["save_every"] == 0:
            ckpt_path = os.path.join(CONFIG["checkpoint_dir"], f"checkpoint_ep{episode}.pth")
            agent.save(ckpt_path)

        # ── Early Stopping: Problem Solved ───────────────────────────────
        # WHY EARLY STOPPING?
        #   Once the agent is reliably scoring ≥475 (CartPole "solved" threshold),
        #   continuing training risks OVER-FITTING the policy (it may start to forget
        #   how to recover from unusual states). Stop when it's solved!
        if avg_score >= CONFIG["solve_score"] and len(scores_window) >= CONFIG["solve_window"]:
            print()
            print("=" * 60)
            print(f"  🎉 SOLVED in {episode} episodes!")
            print(f"     Average score over last 100 episodes: {avg_score:.2f}")
            print("=" * 60)
            agent.save(os.path.join(CONFIG["checkpoint_dir"], "final_model.pth"))
            break

    else:
        # Reached max episodes without solving
        print()
        print(f"Training ended after {CONFIG['max_episodes']} episodes.")
        print(f"Best average score: {best_avg_score:.2f}")
        agent.save(os.path.join(CONFIG["checkpoint_dir"], "final_model.pth"))

    env.close()

    # ── Training Summary ────────────────────────────────────────────────────
    total_time = time.time() - start_time
    print()
    print("── Training Summary ──────────────────────────────────")
    print(f"  Total episodes     : {len(scores)}")
    print(f"  Best avg score     : {best_avg_score:.2f}")
    print(f"  Final epsilon      : {agent.epsilon:.4f}")
    print(f"  Total training time: {total_time:.1f}s")
    print(f"  Models saved in    : {CONFIG['checkpoint_dir']}/")
    print()
    print("  Next step: run  python evaluate.py  to watch it play!")
    print()

    return scores


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    """
    WHY __name__ == "__main__"?
      This guard ensures train() only runs when you execute THIS file directly.
      If another file imports train.py, it won't auto-start training.
      It's standard Python practice — you'll see this in every professional codebase.
    """
    scores = train()
