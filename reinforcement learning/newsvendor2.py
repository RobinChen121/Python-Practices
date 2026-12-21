"""
@Python version: 3.13
@Author: Zhen Chen
@Email: chen.zhen5526@gmail.com
@Time: 21/12/2026, 15:55
@Desc:

python inventory_cost_difference.py
python inventory_cost_difference.py --both --seeds 42 43 44
需求独立，允许欠交，零提前期，期末无残值。手动计算梯度和 Adam 更新。
"""

import argparse
import numpy as np

K, c, h, p = 100.0, 1.0, 1.0, 9.0
x0 = 0.0


def poisson_table(rates):
    """上限至少为 80，极小的右尾概率并入最后一个需求值。"""
    rates = np.asarray(rates, dtype=float)
    if (
        rates.ndim != 1
        or not rates.size
        or not np.isfinite(rates).all()
        or np.any(rates < 0)
    ):
        raise ValueError("需求均值应为非负有限数的一维序列")
    upper = max(80, int(np.max(rates + 12 * np.sqrt(rates) + 10)))
    d = np.arange(upper + 1)
    from math import lgamma

    logfac = np.array([lgamma(i + 1) for i in d])
    lograte = np.log(np.where(rates > 0, rates, 1))
    prob = np.exp(lograte[:, None] * d - rates[:, None] - logfac)
    prob[rates == 0, 1:] = 0
    cdf = np.minimum(1.0, prob.cumsum(axis=1))
    cdf[:, -1] = 1.0
    return cdf


def probability(x, s, S, tau):
    # 禁止在 x >= S 时支付固定成本却不补货
    return (x < S) / (1 + np.exp(np.clip((x - s) / tau, -700, 700)))


def gradients(s, S, demand, u, tau):
    """数组维度为 (时期数, 路径数)。两种动作共用未来需求和均匀随机数。"""
    T, n = demand.shape
    X, P, Y = (np.empty((T, n)) for _ in range(3))
    order = np.empty((T, n), dtype=bool)
    x = np.full(n, x0)
    for t in range(T):
        X[t] = x
        P[t] = probability(x, s[t], S[t], tau)
        order[t] = u[t] < P[t]
        x = np.where(order[t], S[t], x) - demand[t]
        Y[t] = x

    # R[t] 为从 S[t] 开始满足当期需求之后的总成本，排除当期订货费。
    # 到下一次订货时，库存重置到 S[j]，可直接复用 R[j]。
    R = np.empty_like(X)

    def rollout(t, start):
        stock = start
        cost = np.zeros(n)
        active = np.ones(n, dtype=bool)
        for j in range(t, T):
            if j > t:
                buy = active & (u[j] < probability(stock, s[j], S[j], tau))
                cost += np.where(buy, K + c * (S[j] - stock) + R[j], 0.0)
                active &= ~buy
                if not active.any():
                    break
            stock = stock - demand[j]
            cost += np.where(active, np.maximum(h * stock, -p * stock), 0.0)
        return cost

    gs, gS = np.zeros(T), np.zeros(T)
    H = np.zeros(n)  # 未来成本对库存的路径导数估计
    for t in reversed(range(T)):
        R[t] = rollout(t, S[t])
        delta = K + c * (S[t] - X[t]) + R[t] - rollout(t, X[t])
        D = P[t] * (1 - P[t]) * delta / tau
        H += h * (Y[t] > 0) - p * (Y[t] < 0)
        B = order[t] * (c + H)
        gs[t], gS[t] = D.mean(), B.mean()
        # 订货后库存重置，且概率对 x 的导数与对 s 的导数相反
        H = H - B - D
    return np.stack((gs, gS))


def train(
    rates,
    seed=42,
    epochs=3000,
    batch_size=2048,
    lr=0.05,
    temperature=1.0,
    initial_s=10.0,
    initial_S=35.0,
):
    if temperature <= 0 or initial_S <= initial_s or min(epochs, batch_size) <= 0:
        raise ValueError("检查温度、初始阈值、训练轮数和批量大小")
    table = poisson_table(rates)
    T = len(table)
    params = np.repeat([[float(initial_s)], [float(initial_S)]], T, axis=1)
    s, S = params
    rng, actions = np.random.RandomState(seed), np.random.RandomState(seed + 1000)

    def uniform(stream):
        # 与 C++ mt19937 按路径、时期的取数顺序一致
        raw = stream.randint(0, 2**32, (batch_size, T), dtype=np.uint32)
        return (raw.T.astype(float) + 0.5) / 2**32

    m, v = np.zeros_like(params), np.zeros_like(params)
    for k in range(1, epochs + 1):
        draws = uniform(rng)
        demand = np.stack([np.searchsorted(row, z) for row, z in zip(table, draws)])
        grad = gradients(s, S, demand, uniform(actions), temperature)
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        params -= lr * (m / (1 - 0.9**k)) / (np.sqrt(v / (1 - 0.999**k)) + 1e-8)
        np.maximum(S, s + 0.01, out=S)
    return s.copy(), S.copy()


def evaluate(rates, s, S, stochastic=False, temperature=1.0):
    """按上一次补货时期分组，卷积传播库存分布，保留非整数库存。"""
    table = poisson_table(rates)
    states = [(x0, np.ones(1))]
    total = 0.0
    for t, row in enumerate(table):
        pmf = np.diff(row, prepend=0.0)
        before = []
        ordered = 0.0
        for level, weights in states:
            x = level - np.arange(len(weights))
            prob = (
                probability(x, s[t], S[t], temperature)
                if stochastic
                else (x < s[t]).astype(float)
            )
            total += weights @ (prob * (K + c * (S[t] - x)))
            ordered += weights @ prob
            before.append((level, weights * (1 - prob)))
        before.append((S[t], np.array([ordered])))
        states = []
        for level, weights in before:
            w = np.convolve(weights, pmf)
            y = level - np.arange(len(w))
            total += w @ np.maximum(h * y, -p * y)
            states.append((level, w))
    return float(total)


def simulate(rates, s, S, n_samples=1000000, seed=2026):
    """利用训练得到的 (s, S) 策略进行大规模 Monte Carlo 仿真。"""

    rng = np.random.default_rng(seed)
    T = len(rates)

    x = np.full(n_samples, x0)
    total_cost = np.zeros(n_samples)

    for t in range(T):
        # 判断是否订货
        order = x < s[t]

        # 计算订货量
        quantity = np.where(order, S[t] - x, 0.0)

        # 生成泊松需求
        demand = rng.poisson(rates[t], size=n_samples)

        # 更新库存
        x = x + quantity - demand

        # 计算当期成本
        cost = K * order + c * quantity + h * np.maximum(x, 0) + p * np.maximum(-x, 0)

        total_cost += cost

    # 样本均值
    mean_cost = total_cost.mean()

    # 样本标准差
    std_cost = total_cost.std(ddof=1)

    # 标准误差
    se = std_cost / np.sqrt(n_samples)

    # 95% 置信区间
    lower = mean_cost - 1.96 * se
    upper = mean_cost + 1.96 * se

    print(f"Simulation samples: {n_samples}")
    print(f"Expected total cost: {mean_cost:.4f}")
    print(f"Standard error: {se:.4f}")
    print(f"95% CI: [{lower:.4f}, {upper:.4f}]")

    return mean_cost


if __name__ == "__main__":
    # argparse 主要方便后续进行大规模批量数值实验，例如通过 Shell 脚本自动运行不同的初始值、学习率和随机种子的组合
    # 创建一个命令行参数解析器
    # 其中，__doc__ 是 Python 内置的特殊变量，表示当前模块开头的文档字符串（docstring, 即 """...""" 中的内容）
    # 当运行： python inventory_cost_difference.py --help
    # 就会显示这段描述以及各个参数的使用说明
    parser = argparse.ArgumentParser(description=__doc__)
    # 添加命令行参数，指定需求分布、随机种子、训练轮数、批量大小、学习率、温度参数和初始阈值。
    # action="store_true" 表示如果输入该参数，则将其设置为 True，否则默认为 False
    parser.add_argument("--both", action="store_true", help="同时运行稳态需求")
    # nargs="+"：允许输入一个或多个值
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--epochs", type=int, default=3000)
    # parser 自动将- 解析为 _，所以命令行参数 --initial-S 对应的变量名为 initial_S
    parser.add_argument("--initial-S", type=float, default=35.0)
    args = parser.parse_args()
    cases = [[20, 10] * 5]
    if args.both:
        cases.append([20] * 10)
    for rates in cases:
        print("Demand rates:", rates, flush=True)
        results = []
        for seed in args.seeds:
            s, S = train(rates, seed=seed, epochs=args.epochs, initial_S=args.initial_S)
            soft = evaluate(rates, s, S, stochastic=True)
            hard = evaluate(rates, s, S)
            print(f"seed={seed}  stochastic={soft:.6f}  deterministic={hard:.6f}")
            print("s =", s.round(4), "\nS =", S.round(4), flush=True)
            results.append(hard)
            # 100万条独立需求路径仿真
            sim_cost = simulate(rates, s, S, n_samples=1000000)
        print(f"Mean deterministic cost = {np.mean(results):.6f}")
