"""
@Python version: 3.13
@Author: Zhen Chen
@Email: chen.zhen5526@gmail.com
@Time: 10/12/2026, 17:53
@Desc: 这个不是标准的强化学习，而是 Simulation-based Differentiable Policy Optimization（基于仿真的可微分策略优化）

"""

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

T = 10
x0 = 0.0

K = 50
c = 1.0
h = 1.0
p = 9.0

batch_size = 2048
epochs = 3000


class InventoryAgent(nn.Module):

    def __init__(self, T, temperature=1.0):
        super().__init__()

        # nn.Parameter creates a learnable parameter that is automatically registered as a model parameter.
        self.s = nn.Parameter(torch.full((T,), 10.0))
        # Parameterize S as s plus a positive gap so S is always >= s.
        self.order_up_to_gap = nn.Parameter(torch.full((T,), 10.0))
        self.temperature = temperature

    @property
    def S(self):
        return self.s + F.softplus(self.order_up_to_gap)

    def forward(self, t, x):
        # Use a hard (s, S) decision in the forward pass and a smooth
        # surrogate gradient so both thresholds can be trained with autograd.
        soft_order = torch.sigmoid((self.s[t] - x) / self.temperature)
        hard_order = (x < self.s[t]).to(x.dtype)
        order = hard_order + soft_order - soft_order.detach()
        quantity = order * torch.relu(self.S[t] - x)
        return quantity, order


def train(demand_rates_by_stage, n_epochs=epochs, samples_per_epoch=batch_size):
    demand_rates = torch.as_tensor(demand_rates_by_stage, dtype=torch.float32)
    if demand_rates.ndim != 1 or demand_rates.numel() != T:
        raise ValueError(f"Expected one Poisson rate for each of the {T} stages.")
    if torch.any(demand_rates < 0):
        raise ValueError("Poisson demand rates must be non-negative.")

    agent = InventoryAgent(T)
    optimizer = torch.optim.Adam(agent.parameters(), lr=0.05)

    for epoch in range(n_epochs):
        # Each column uses the Poisson rate for its corresponding stage.
        demand = torch.poisson(demand_rates.unsqueeze(0).expand(samples_per_epoch, -1))

        x = torch.full((samples_per_epoch,), x0)
        total_cost = torch.zeros(samples_per_epoch)

        for t in range(T):
            quantity, order = agent(t, x)

            x = x + quantity - demand[:, t]
            cost = K * order + c * quantity + h * torch.relu(x) + p * torch.relu(-x)
            total_cost = total_cost + cost

        loss = total_cost.mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 500 == 0:
            print(f"Epoch {epoch + 1}, Expected cost: {loss.item():.4f}")

    print("Learned reorder-point levels (s):")
    print(agent.s.detach().numpy())
    print("Learned order-up-to levels (S):")
    print(agent.S.detach().numpy())
    return agent


def simulate(agent, demand_rates_by_stage, n_samples=10000):
    demand_rates = torch.as_tensor(demand_rates_by_stage, dtype=torch.float32)
    if demand_rates.ndim != 1 or demand_rates.numel() != T:
        raise ValueError(f"Expected one Poisson rate for each of the {T} stages.")
    if not torch.isfinite(demand_rates).all() or torch.any(demand_rates < 0):
        raise ValueError("Poisson demand rates must be finite and non-negative.")
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")

    with torch.no_grad():
        demand = torch.poisson(demand_rates.unsqueeze(0).expand(n_samples, -1))
        x = torch.full((n_samples,), x0)
        total_cost = torch.zeros(n_samples)
        s = agent.s
        S = agent.S

        for t in range(T):
            order = (x < s[t]).to(x.dtype)
            quantity = order * torch.relu(S[t] - x)
            x = x + quantity - demand[:, t]
            total_cost += K * order + c * quantity + h * torch.relu(x) + p * torch.relu(-x)

        expected_cost = total_cost.mean().item()

    print(f"Simulation expected total cost ({n_samples} samples): {expected_cost:.4f}")
    return expected_cost


if __name__ == "__main__":
    # Set a separate Poisson demand rate for each stage.
    demand_rates = [20.0] * T
    agent = train(demand_rates)
    simulate(agent, demand_rates)
