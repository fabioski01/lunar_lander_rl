"""Deep Q-learning agents for Lunar Lander.

Three variants share the same network, replay buffer and hyperparameters. They
differ only in how the value of the next state is estimated:

    dqn_no_target  max_a Q_online(s', a)
    dqn            max_a Q_target(s', a)
    double_dqn     Q_target(s', argmax_a Q_online(s', a))
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VARIANTS = ("dqn_no_target", "dqn", "double_dqn")
STATE_SIZE = 8
ACTION_SIZE = 4


class QNN(nn.Module):
    """Q-network: state in, one value per action out."""

    def __init__(self, state_size=STATE_SIZE, action_size=ACTION_SIZE, hidden=128):
        super().__init__()
        self.fc1 = nn.Linear(state_size, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, action_size)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class MemoryBuffer:
    """Fixed-size replay buffer. The oldest transitions are overwritten first."""

    def __init__(self, max_size, rng):
        self.max_size = max_size
        self.rng = rng
        self.index = 0
        self.size = 0
        self.states = np.zeros((max_size, STATE_SIZE), dtype=np.float32)
        self.actions = np.zeros((max_size, 1), dtype=np.int64)
        self.rewards = np.zeros((max_size, 1), dtype=np.float32)
        self.new_states = np.zeros((max_size, STATE_SIZE), dtype=np.float32)
        self.terminals = np.zeros((max_size, 1), dtype=np.float32)

    def save(self, state, action, reward, new_state, terminal):
        i = self.index
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.new_states[i] = new_state
        self.terminals[i] = terminal
        self.index = (i + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def random_sample(self, batch_size, device):
        idx = self.rng.integers(0, self.size, size=batch_size)
        arrays = (self.states, self.actions, self.rewards, self.new_states, self.terminals)
        return tuple(torch.from_numpy(a[idx]).to(device) for a in arrays)


class Agent:
    def __init__(self, variant="double_dqn", seed=0, gamma=0.99, lr=1e-3, batch_size=128,
                 mem_size=200_000, target_update_every=250, device="cpu"):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.variant = variant
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_every = target_update_every  # in learning steps
        self.device = torch.device(device)
        self.memory = MemoryBuffer(mem_size, self.rng)
        self.q_func = QNN().to(self.device)
        self.q_target = QNN().to(self.device)
        self.q_target.load_state_dict(self.q_func.state_dict())
        self.optimizer = torch.optim.Adam(self.q_func.parameters(), lr=lr)
        self.learn_steps = 0

    def choose_action(self, state, epsilon=0.0):
        """Epsilon-greedy action. With epsilon = 0 the policy is deterministic."""
        if epsilon > 0 and self.rng.random() < epsilon:
            return int(self.rng.integers(ACTION_SIZE))
        with torch.no_grad():
            values = self.q_func(torch.as_tensor(state, dtype=torch.float32, device=self.device))
        return int(values.argmax())

    @torch.no_grad()
    def next_state_value(self, new_states):
        if self.variant == "dqn_no_target":
            return self.q_func(new_states).max(1, keepdim=True)[0]
        if self.variant == "dqn":
            return self.q_target(new_states).max(1, keepdim=True)[0]
        # Double DQN: the online network picks the action, the target network scores it
        best_actions = self.q_func(new_states).argmax(1, keepdim=True)
        return self.q_target(new_states).gather(1, best_actions)

    def learn(self):
        if self.memory.size < self.batch_size:
            return
        states, actions, rewards, new_states, terminals = self.memory.random_sample(
            self.batch_size, self.device)
        q_updated = rewards + self.gamma * self.next_state_value(new_states) * (1 - terminals)
        q = self.q_func(states).gather(1, actions)
        loss = F.mse_loss(q, q_updated)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.learn_steps += 1
        if self.learn_steps % self.target_update_every == 0:
            self.q_target.load_state_dict(self.q_func.state_dict())

    def save_model(self, path):
        torch.save({"variant": self.variant, "q_func": self.q_func.state_dict(),
                    "q_target": self.q_target.state_dict()}, path)

    @classmethod
    def load_model(cls, path, device="cpu"):
        data = torch.load(path, map_location=device, weights_only=True)
        agent = cls(variant=data["variant"], mem_size=1, device=device)
        agent.q_func.load_state_dict(data["q_func"])
        agent.q_target.load_state_dict(data["q_target"])
        return agent
