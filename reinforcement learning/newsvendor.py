"""
@Python version: 3.13
@Author: Zhen Chen
@Email: chen.zhen5526@gmail.com
@Time: 10/12/2026, 17:53
@Desc:

"""

import torch
import torch.nn as nn

torch.manual_seed(42)

T = 10
x0 = 0.0

c = 1.0
h = 1.0
p = 9.0
lamb_da = 20.0

batch_size = 2048
epochs = 3000


class InventoryAgent(nn.Module):

    def __init__(self, T):
        super().__init__()

        # 每一期的基库存水平都是可训练参数
        # 创建一个长度为 T 的可训练参数向量
        # nn.Parameter() 将一个普通的 Tensor 转化为神经网络的可训练参数
        self.S = nn.Parameter(torch.full((T,), 20.0))

    def forward(self, t, x):
        # Base-stock policy
        return torch.relu(self.S[t] - x)


agent = InventoryAgent(T)

optimizer = torch.optim.Adam(agent.parameters(), lr=0.05)

for epoch in range(epochs):

    # 生成随机需求路径
    demand = torch.poisson(torch.full((batch_size, T), lamb_da))

    # 每条路径具有相同的初始库存
    x = torch.full((batch_size,), x0)

    total_cost = torch.zeros(batch_size)

    for t in range(T):

        # Agent 作出订货决策
        a = agent(t, x)

        # Environment 更新库存
        x = x + a - demand[:, t]

        # 计算实际成本
        cost = c * a + h * torch.relu(x) + p * torch.relu(-x)

        total_cost = total_cost + cost

    # Monte Carlo 估计期望总成本
    loss = total_cost.mean()

    # 更新基库存参数
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 500 == 0:
        print(f"Epoch {epoch + 1}, " f"Expected cost: {loss.item():.4f}")

print("Optimal base-stock levels:")
print(agent.S.detach().numpy())
