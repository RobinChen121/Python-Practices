"""
@Python version: 3.13
@Author: Zhen Chen
@Email: chen.zhen5526@gmail.com
@Time: 18/12/2026, 10:24
@Desc:

"""

import torch
import torch.nn as nn
from torch.distributions import Bernoulli, Categorical

torch.manual_seed(42)

# Inventory parameters
T = 10
x0 = 0.0

K = 50.0
c = 1.0
h = 1.0
p = 9.0
lamb_da = 20.0

max_order = 100

# Training parameters
batch_size = 512
epochs = 5000

gamma = 1.0
gae_lambda = 0.95
entropy_coef = 0.01
reward_scale = 100.0


# Construct normalized state
def get_state(t, x):
    time = torch.full_like(x, t / T)
    # stack will create a new dimension; use dim=-1 to stack along the last dimension
    # If each tensor has shape (m, n) and there are k tensors to stack,
    # the resulting shape is (k, m, n) for dim=0, (m, k, n) for dim=1,
    # and (m, n, k) for dim=2. More generally,
    # dim=d inserts a new dimension at position d, whose size is k.
    return torch.stack([time, x / lamb_da], dim=-1)


class Actor(nn.Module):

    def __init__(self):
        super().__init__()

        self.shared = nn.Sequential(
            nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU()
        )

        # Output 1: whether to order
        self.order_head = nn.Linear(64, 1)

        # Output 2: quantity distribution
        self.quantity_head = nn.Linear(64, max_order)

    def forward(self, state):

        z = self.shared(state)

        order_logits = self.order_head(z).squeeze(-1)

        quantity_logits = self.quantity_head(z)

        order_dist = Bernoulli(logits=order_logits)

        quantity_dist = Categorical(logits=quantity_logits)

        return order_dist, quantity_dist

    def get_action(self, state):

        order_dist, quantity_dist = self(state)

        # Whether to order: 0 or 1
        y = order_dist.sample()

        # Positive order quantity: 1,...,max_order
        k = quantity_dist.sample()
        q_positive = k + 1

        # Actual order quantity
        q = y * q_positive

        # Joint log probability
        log_prob = order_dist.log_prob(y) + y * quantity_dist.log_prob(k)

        # Joint policy entropy
        entropy = order_dist.entropy() + order_dist.probs * quantity_dist.entropy()

        return y, q, log_prob, entropy


class Critic(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1)
        )

    def forward(self, state):

        return self.network(state).squeeze(-1)


actor = Actor()
critic = Critic()

actor_optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)

critic_optimizer = torch.optim.Adam(critic.parameters(), lr=1e-3)

for epoch in range(epochs):

    # Generate random demand trajectories
    demand = torch.poisson(torch.full((batch_size, T), lamb_da))

    x = torch.full((batch_size,), x0)

    log_probs = []
    entropies = []
    values = []
    rewards = []

    # Forward simulation
    for t in range(T):

        state = get_state(t, x)

        # Actor generates actions
        y, q, log_prob, entropy = actor.get_action(state)

        # Critic evaluates current state
        value = critic(state)

        # Inventory transition
        with torch.no_grad():

            x = x + q - demand[:, t]

            cost = K * y + c * q + h * torch.relu(x) + p * torch.relu(-x)

            # Reward normalization
            reward = -cost / reward_scale

        log_probs.append(log_prob)
        entropies.append(entropy)
        values.append(value)
        rewards.append(reward)

    # Shape: [T, batch_size]
    log_probs = torch.stack(log_probs)
    entropies = torch.stack(entropies)
    values = torch.stack(values)
    rewards = torch.stack(rewards)

    # ==========================================
    # Compute GAE advantages and value targets
    # ==========================================

    with torch.no_grad():

        advantages = torch.zeros_like(rewards)

        # Terminal value is zero
        next_value = torch.zeros(batch_size)
        gae = torch.zeros(batch_size)

        for t in reversed(range(T)):

            delta = rewards[t] + gamma * next_value - values[t]

            gae = delta + gamma * gae_lambda * gae

            advantages[t] = gae

            next_value = values[t]

        # Critic target
        returns = advantages + values

        # Normalize advantages for actor training
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    # ==========================================
    # Update Actor
    # ==========================================

    actor_loss = -(log_probs * advantages).mean() - entropy_coef * entropies.mean()

    actor_optimizer.zero_grad()

    actor_loss.backward()

    nn.utils.clip_grad_norm_(actor.parameters(), max_norm=1.0)

    actor_optimizer.step()

    # ==========================================
    # Update Critic
    # ==========================================

    critic_loss = nn.functional.mse_loss(values, returns)

    critic_optimizer.zero_grad()

    critic_loss.backward()

    nn.utils.clip_grad_norm_(critic.parameters(), max_norm=1.0)

    critic_optimizer.step()

    # Expected total cost
    expected_cost = -rewards.sum(dim=0).mean().item() * reward_scale

    if (epoch + 1) % 500 == 0:

        print(
            f"Epoch {epoch + 1}, "
            f"Expected cost: {expected_cost:.4f}, "
            f"Actor loss: {actor_loss.item():.4f}, "
            f"Critic loss: {critic_loss.item():.4f}"
        )


@torch.no_grad()
def get_deterministic_action(t, x):

    state = get_state(t, x)

    order_dist, quantity_dist = actor(state)

    # Order if probability >= 0.5
    y = (order_dist.probs >= 0.5).float()

    # Select most probable positive order quantity
    q_positive = quantity_dist.probs.argmax(dim=-1) + 1

    q = y * q_positive

    return y, q


@torch.no_grad()
def evaluate(n_samples=100000):

    x = torch.full((n_samples,), x0)

    total_cost = torch.zeros(n_samples)

    demand = torch.poisson(torch.full((n_samples, T), lamb_da))

    for t in range(T):

        y, q = get_deterministic_action(t, x)

        x = x + q - demand[:, t]

        total_cost += K * y + c * q + h * torch.relu(x) + p * torch.relu(-x)

    mean_cost = total_cost.mean().item()

    standard_error = total_cost.std().item() / n_samples**0.5

    print(f"Expected total cost: {mean_cost:.4f}")
    print(f"Standard error: {standard_error:.4f}")


evaluate()

import matplotlib.pyplot as plt

x = torch.arange(-30, 81, dtype=torch.float32)

for t in [0, 4, 9]:

    y, q = get_deterministic_action(t, x)

    plt.plot(x.numpy(), q.numpy(), label=f"Period {t + 1}")

plt.xlabel("Initial inventory")
plt.ylabel("Order quantity")
plt.legend()
plt.grid()
plt.show()
