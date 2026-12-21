"""
@Python version: 3.13
@Author: Zhen Chen
@Email: chen.zhen5526@gmail.com
@Time: 10/12/2026, 17:53
@Desc: 这个不是标准的强化学习，而是 Simulation-based Differentiable Policy Optimization（基于仿真的可微分策略优化）

当随机需求为 non-stationary Poisson分布时 [20.0, 10, 20, 10, 20, 10, 20, 10, 20, 10]，计算结果为 546，动态规划的最优结果为 528
stationary Possion 分布时 [20.0, 20, 20, 20, 20, 20, 20, 20, 20, 20]，计算结果为 643，动态规划的最优结果为 641

当 K 增大时(100)，误差更大了----stationary: DP: 821, ann: 905;
non-stationary: DP: 683, ann: 712
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

x0 = 0.0

K = 100
c = 1.0
h = 1.0
p = 9.0

batch_size = 2048
epochs = 3000
learning_rate = 0.05


class InventoryAgent(nn.Module):

    def __init__(self, T, temperature=1.0):
        super().__init__()

        # nn.Parameter creates a learnable parameter that is automatically registered as a model parameter.
        self.s = nn.Parameter(torch.full((T,), 10.0))
        # Parameterize S as s plus a positive gap so S is always >= s.
        self.order_up_to_gap = nn.Parameter(torch.full((T,), 10.0))
        self.temperature = temperature

    # @property 是 Python 内置的装饰器，可以将一个方法作为属性来访问，例如 model.s
    @property
    def S(self):
        # softplus is an activation function that ensures that the gap is positive
        # 不用 relu 的原因是 relu 在输入为负时梯度为 0，softplus 在输入为负时仍然有非零梯度，有利于训练。
        return self.s + F.softplus(self.order_up_to_gap)

    def forward(self, t, x):
        # 温度参数越小，Sigmoid 函数越接近阶跃函数，临界点除外
        soft_order = torch.sigmoid((self.s[t] - x) / self.temperature)
        # .to(x.dtype) 将布尔类型转换为与 x 相同的数据类型，例如 torch.float3
        hard_order = (x < self.s[t]).to(x.dtype)
        # hard_order 不参与梯度传播，soft_order.detach() 也不参与梯度传播
        # 这样做的目的是在训练时使用 soft_order 的梯度来更新参数
        order = hard_order + (soft_order - soft_order.detach())
        quantity = order * torch.relu(self.S[t] - x)
        return quantity, order


def train(demand_rates_by_stage, n_epochs=epochs, samples_per_epoch=batch_size):
    T = len(demand_rates_by_stage)
    demand_rates = torch.as_tensor(demand_rates_by_stage, dtype=torch.float32)
    if demand_rates.ndim != 1 or demand_rates.numel() != T:
        raise ValueError(f"Expected one Poisson rate for each of the {T} stages.")
    if torch.any(demand_rates < 0):
        raise ValueError("Poisson demand rates must be non-negative.")

    agent = InventoryAgent(T)
    optimizer = torch.optim.Adam(agent.parameters(), lr=learning_rate)

    for epoch in range(n_epochs):
        # expand 是扩充维度的，括号内为每个维度的大小，-1 表示保持原来的大小不变
        # torch.poisson 是生成泊松分布的随机数，参数为泊松分布的均值
        demand = torch.poisson(demand_rates.unsqueeze(0).expand(samples_per_epoch, -1))

        x = torch.full((samples_per_epoch,), x0)
        total_cost = torch.zeros(samples_per_epoch)

        for t in range(T):
            quantity, order = agent(t, x)

            x = x + quantity - demand[:, t]
            cost = K * order + c * quantity + h * torch.relu(x) + p * torch.relu(-x)
            total_cost = total_cost + cost

        loss = total_cost.mean()

        optimizer.zero_grad()  # 清空历史梯度，不然会累加
        loss.backward()  # 计算当前梯度
        optimizer.step()  # 根据梯度更新参数

        if (epoch + 1) % 500 == 0:
            print(f"Epoch {epoch + 1}, Expected cost: {loss.item():.4f}")

    print("Learned reorder-point levels (s):")
    print(agent.s.detach().numpy())
    print("Learned order-up-to levels (S):")
    print(agent.S.detach().numpy())
    return agent


def simulate(agent, demand_rates_by_stage, n_samples=10000):
    T = len(demand_rates_by_stage)
    demand_rates = torch.as_tensor(demand_rates_by_stage, dtype=torch.float32)
    if demand_rates.ndim != 1 or demand_rates.numel() != T:
        raise ValueError(f"Expected one Poisson rate for each of the {T} stages.")
    if not torch.isfinite(demand_rates).all() or torch.any(demand_rates < 0):
        raise ValueError("Poisson demand rates must be finite and non-negative.")
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")

    with torch.no_grad():  # 告诉 PyTorch，“接下来的计算不需要记录梯度（Gradients）”
        demand = torch.poisson(demand_rates.unsqueeze(0).expand(n_samples, -1))
        x = torch.full((n_samples,), x0)
        total_cost = torch.zeros(n_samples)
        s = agent.s
        S = agent.S

        for t in range(T):
            order = (x < s[t]).to(x.dtype)
            quantity = order * torch.relu(S[t] - x)
            x = x + quantity - demand[:, t]
            total_cost += (
                K * order + c * quantity + h * torch.relu(x) + p * torch.relu(-x)
            )

        expected_cost = total_cost.mean().item()

    print(f"Simulation expected total cost ({n_samples} samples): {expected_cost:.4f}")
    return expected_cost


if __name__ == "__main__":
    # Set a separate Poisson demand rate for each stage.
    demand_rates = [20.0, 10, 20, 10, 20, 10, 20, 10, 20, 10]
    agent = train(demand_rates)
    simulate(agent, demand_rates)
