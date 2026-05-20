"""
agent.py — The Brain of our AI
================================
This file contains everything the agent KNOWS and DECIDES.

WHY A SEPARATE FILE?
  Professional ML engineers split code by responsibility:
  - agent.py  → the AI model (what it knows, how it decides)
  - train.py  → the training loop (how it learns over time)
  - evaluate.py → testing the trained model
  This makes it easy to swap out the agent without touching training logic.

WHAT IS DQN (Deep Q-Network)?
  Q-Learning is a classic RL algorithm. The "Q" stands for "quality" —
  Q(state, action) tells you: "how good is it to take THIS action in THIS state?"
  DQN replaces the old lookup table with a neural network, so it can handle
  states with millions of possible values (like pixel screens or continuous floats).

  DeepMind used DQN to beat Atari games in 2013 — same core idea here.

PROFESSIONAL TECHNIQUES USED:
  1. Experience Replay      → breaks correlation in training data
  2. Target Network         → stabilizes Q-value targets (stops chasing a moving target)
  3. Epsilon-Greedy Policy  → balances exploration vs exploitation
  4. Huber Loss             → robust to outlier Q-value errors (better than MSE)
  5. Gradient Clipping      → prevents exploding gradients in deep nets
"""

import random
import numpy as np
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


# ─────────────────────────────────────────────
# 1. NEURAL NETWORK ARCHITECTURE
# ─────────────────────────────────────────────

class QNetwork(nn.Module):
    """
    The neural network that approximates Q(state, action).

    WHY THIS ARCHITECTURE?
      CartPole has 4 inputs (position, velocity, angle, angular velocity).
      We need to output 2 Q-values (one per action: push left or push right).
      Two hidden layers of 128 neurons is plenty for this problem —
      professional engineers start simple and scale up only if needed.

    WHY RELU ACTIVATIONS?
      ReLU (Rectified Linear Unit) is the default activation for hidden layers.
      It avoids the "vanishing gradient" problem that plagued older networks,
      and it's computationally cheap.
    """

    def __init__(self, state_size: int, action_size: int, hidden_size: int = 128):
        super(QNetwork, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(state_size, hidden_size),    # Input layer → Hidden layer 1
            nn.ReLU(),                              # Non-linearity (learn complex patterns)
            nn.Linear(hidden_size, hidden_size),   # Hidden layer 1 → Hidden layer 2
            nn.ReLU(),
            nn.Linear(hidden_size, action_size),   # Hidden layer 2 → Output (Q-values)
        )

        # Weight initialization: He (Kaiming) init works best with ReLU
        # WHY? It keeps gradients from vanishing or exploding at the start of training
        self._initialize_weights()

    def _initialize_weights(self):
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
                nn.init.constant_(layer.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: given a state, return Q-values for all actions."""
        return self.network(x)


# ─────────────────────────────────────────────
# 2. EXPERIENCE REPLAY BUFFER
# ─────────────────────────────────────────────

class ReplayBuffer:
    """
    A memory bank that stores past (state, action, reward, next_state, done) tuples.

    WHY DO WE NEED THIS?
      Without replay, the agent learns from experiences IN ORDER — step 1, step 2, step 3...
      These consecutive steps are highly correlated (similar states, similar actions).
      Neural networks trained on correlated data develop bad biases and forget old lessons.

      Solution: store all experiences in a buffer, then sample RANDOM mini-batches.
      This breaks correlation and reuses each experience multiple times → more efficient.

    WHY A DEQUE WITH MAXLEN?
      deque (double-ended queue) automatically drops the OLDEST experience when full.
      We don't want to train on experiences from 50,000 steps ago — they're stale.
    """

    def __init__(self, capacity: int = 100_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        """Store one experience tuple."""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        """
        Random sample a batch of experiences.
        Returns numpy arrays ready to be converted to tensors.
        """
        batch = random.sample(self.buffer, batch_size)

        # Unzip the list of tuples into separate arrays
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            np.array(states,      dtype=np.float32),
            np.array(actions,     dtype=np.int64),
            np.array(rewards,     dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones,       dtype=np.float32),   # 1.0 if terminal, 0.0 otherwise
        )

    def __len__(self):
        return len(self.buffer)


# ─────────────────────────────────────────────
# 3. DQN AGENT
# ─────────────────────────────────────────────

class DQNAgent:
    """
    The full DQN agent. Combines the Q-Network, Replay Buffer, and learning logic.

    KEY HYPERPARAMETERS EXPLAINED:
      gamma         → Discount factor. How much to value FUTURE rewards vs immediate ones.
                      0.99 means future rewards are nearly as good as immediate ones.
                      Think of it as: "I value $1 tomorrow almost as much as $1 today."

      lr            → Learning rate. How big a step the optimizer takes each update.
                      Too high = unstable, oscillates. Too low = trains forever.
                      3e-4 (Adam optimizer's "magic number") is the professional default.

      epsilon_*     → Exploration rate (epsilon-greedy policy).
                      Start at 1.0 (fully random), decay toward 0.01 (mostly greedy).
                      WHY? Early on, the agent knows nothing — random is fine.
                      Later, it should exploit what it learned. Decay bridges the two.

      tau           → Soft update rate for Target Network.
                      Instead of copying weights all at once (hard update, unstable),
                      we slowly blend: target = tau * online + (1-tau) * target.
                      This is the PROFESSIONAL approach used in modern RL.

      batch_size    → How many experiences to learn from per update step.
                      64 or 128 is the standard. Larger = more stable gradients,
                      but slower per step.

      update_every  → How often (in steps) to update the online network.
                      Updating every single step is wasteful; every 4 steps is typical.
    """

    def __init__(
        self,
        state_size:       int,
        action_size:      int,
        gamma:            float = 0.99,
        lr:               float = 3e-4,
        epsilon_start:    float = 1.0,
        epsilon_end:      float = 0.01,
        epsilon_decay:    float = 0.995,
        tau:              float = 1e-3,
        batch_size:       int   = 64,
        buffer_capacity:  int   = 100_000,
        update_every:     int   = 4,
        hidden_size:      int   = 128,
    ):
        self.state_size   = state_size
        self.action_size  = action_size
        self.gamma        = gamma
        self.epsilon      = epsilon_start
        self.epsilon_end  = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.tau          = tau
        self.batch_size   = batch_size
        self.update_every = update_every

        # Auto-detect GPU (CUDA) or Apple Silicon (MPS), else CPU
        # WHY? Neural net training is matrix math — GPUs are 10-100x faster.
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        print(f"[Agent] Using device: {self.device}")

        # ── Two networks: Online + Target ──────────────────────────────────
        # WHY TWO NETWORKS?
        #   In standard Q-learning, you use the SAME network to both predict Q-values
        #   AND generate targets. This is like a dog chasing its own tail — the target
        #   keeps moving as the network updates, causing instability and oscillation.
        #
        #   Solution: freeze a COPY (target network) and update it slowly.
        #   Online network  → learns aggressively every few steps
        #   Target network  → updated slowly via soft update (tau blending)
        #   This dramatically stabilizes training.
        self.online_net = QNetwork(state_size, action_size, hidden_size).to(self.device)
        self.target_net = QNetwork(state_size, action_size, hidden_size).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())  # Start identical
        self.target_net.eval()  # Target net is never trained directly — only soft-updated

        # ── Optimizer ──────────────────────────────────────────────────────
        # Adam is the professional default. It adapts learning rates per parameter
        # and handles sparse gradients well. Much better than vanilla SGD for RL.
        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)

        # ── Replay Buffer ──────────────────────────────────────────────────
        self.memory = ReplayBuffer(capacity=buffer_capacity)

        # ── Step counter (used to decide when to update) ───────────────────
        self.t_step = 0

    # ── ACTION SELECTION ────────────────────────────────────────────────────

    def act(self, state: np.ndarray, training: bool = True) -> int:
        """
        Choose an action using epsilon-greedy policy.

        EPSILON-GREEDY EXPLAINED:
          With probability epsilon → pick a RANDOM action (explore!)
          With probability (1 - epsilon) → pick the BEST action per the network (exploit!)

          WHY RANDOM SOMETIMES?
          Imagine you only ever go to restaurants you already love.
          You'd never discover a better one. Exploration = finding new strategies.
          Exploitation = using what you already know works.
          Great RL agents balance both.

        During EVALUATION (training=False), always pick the best action (no exploration).
        """
        if training and random.random() < self.epsilon:
            return random.randrange(self.action_size)   # Random action

        # Convert state to tensor and get Q-values from the network
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        self.online_net.eval()   # Switch to eval mode (disables dropout etc.)
        with torch.no_grad():    # No gradients needed for inference — saves memory
            q_values = self.online_net(state_tensor)
        self.online_net.train()  # Switch back to train mode

        return q_values.argmax(dim=1).item()   # Action with highest Q-value

    # ── STORE EXPERIENCE ────────────────────────────────────────────────────

    def step(self, state, action, reward, next_state, done):
        """
        Store experience and trigger learning every `update_every` steps.

        WHY NOT LEARN EVERY STEP?
          Learning every single step is redundant (the buffer barely changed)
          and wasteful. Every 4 steps is the DQN paper's recommendation.
        """
        self.memory.push(state, action, reward, next_state, done)
        self.t_step = (self.t_step + 1) % self.update_every

        if self.t_step == 0 and len(self.memory) >= self.batch_size:
            self._learn()

    # ── LEARNING STEP ───────────────────────────────────────────────────────

    def _learn(self):
        """
        The core DQN update. This is where the magic happens.

        THE BELLMAN EQUATION (simplified):
          Q(s, a) = reward + gamma * max_a'[ Q(s', a') ]

          Translation: "The quality of taking action 'a' in state 's' equals
          the immediate reward PLUS the discounted best future quality."

          We train the network to make its Q predictions match this target.
          Over time, it converges to the true Q-values.

        WHY HUBER LOSS (Smooth L1) INSTEAD OF MSE?
          MSE (Mean Squared Error) squares the error — large errors explode.
          In RL, early Q-value estimates can be wildly wrong, causing huge errors.
          Huber loss behaves like MSE for small errors, and like MAE (less punishing)
          for large errors. More robust and stable.

        WHY GRADIENT CLIPPING?
          Large gradients can cause massive weight updates, destabilizing training.
          Clipping to max norm of 1.0 is standard practice in deep RL.
        """
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        # Convert numpy arrays → PyTorch tensors on the right device
        states      = torch.FloatTensor(states).to(self.device)
        actions     = torch.LongTensor(actions).to(self.device)
        rewards     = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones       = torch.FloatTensor(dones).to(self.device)

        # ── Current Q-values ──────────────────────────────────────────────
        # online_net predicts Q for all actions; we pick the one actually taken
        current_q = self.online_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # ── Target Q-values (Bellman target) ──────────────────────────────
        # Use TARGET network (not online) to compute next-state Q-values
        # This is the "frozen target" trick that stabilizes training
        with torch.no_grad():
            # max Q-value for next state across all actions
            next_q_max = self.target_net(next_states).max(dim=1)[0]
            # If the episode ended (done=1), there's no future reward
            target_q = rewards + self.gamma * next_q_max * (1 - dones)

        # ── Loss & Backprop ───────────────────────────────────────────────
        loss = F.smooth_l1_loss(current_q, target_q)   # Huber loss

        self.optimizer.zero_grad()   # Clear old gradients
        loss.backward()              # Compute new gradients
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=1.0)  # Clip
        self.optimizer.step()        # Update weights

        # ── Soft Update Target Network ────────────────────────────────────
        # Slowly blend target network toward online network
        # target = tau * online + (1 - tau) * target
        self._soft_update()

        return loss.item()

    def _soft_update(self):
        """
        Soft (Polyak) update: gently pull target weights toward online weights.

        WHY SOFT UPDATE INSTEAD OF HARD COPY?
          Hard copy (every N steps) causes sudden jumps in the target.
          Soft update smoothly blends — like a moving average.
          More stable, the modern standard in deep RL.
        """
        for target_param, online_param in zip(
            self.target_net.parameters(), self.online_net.parameters()
        ):
            target_param.data.copy_(
                self.tau * online_param.data + (1.0 - self.tau) * target_param.data
            )

    # ── EPSILON DECAY ───────────────────────────────────────────────────────

    def decay_epsilon(self):
        """
        Reduce epsilon after each episode.
        epsilon = max(epsilon * decay_rate, epsilon_min)

        WHY EXPONENTIAL DECAY?
          Multiplying by a factor (0.995) creates a smooth exponential curve.
          Early episodes: lots of exploration. Late episodes: mostly exploitation.
          This mirrors how humans learn a game: try randomly first, then refine.
        """
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    # ── SAVE / LOAD ─────────────────────────────────────────────────────────

    def save(self, path: str):
        """Save the trained model weights to disk."""
        torch.save({
            "online_net":  self.online_net.state_dict(),
            "target_net":  self.target_net.state_dict(),
            "optimizer":   self.optimizer.state_dict(),
            "epsilon":     self.epsilon,
        }, path)
        print(f"[Agent] Model saved → {path}")

    def load(self, path: str):
        """Load previously saved weights."""
        checkpoint = torch.load(path, map_location=self.device)
        self.online_net.load_state_dict(checkpoint["online_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.epsilon = checkpoint["epsilon"]
        print(f"[Agent] Model loaded ← {path}")
