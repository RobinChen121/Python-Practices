#!/usr/bin/env python3
"""Hybrid Actor-Critic + SDDP-guided LP for a finite-horizon inventory problem.

Decision order: observe opening inventory -> choose z -> optimize q -> demand.
Backorders allowed; no lead time; no terminal salvage/penalty beyond period T.
All stages are indexed 1,...,T; terminal value function is indexed T+1.

Install: python -m pip install numpy scipy torch
Optional Gurobi backend: python -m pip install gurobipy (valid licence required).
Examples:
    python rl_sddp_inventory.py
    python rl_sddp_inventory.py --solver gurobi
    python rl_sddp_inventory.py --updates 5 --batch-size 4 --eval-paths 30

IMPORTANT: SDDP is NOT implemented. The default zero cuts are a myopic
baseline, not a trained SDDP value function. Replace get_sddp_cuts() below,
or supply a JSON file via --cuts. See that function for the convention.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.stats import poisson
import torch
from torch import nn
from torch.distributions import Bernoulli


# ==================== 1. Problem parameters ====================

@dataclass(frozen=True)
class Config:
    T: int = 20
    x0: float = 0.0
    K: float = 50.0
    c: float = 2.0
    h: float = 1.0
    b: float = 10.0
    M: float = 40.0
    demand_mean: float = 20.0
    truncation: float = 0.9999
    hidden_size: int = 64
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    updates: int = 350
    batch_size: int = 32
    gae_lambda: float = 0.95
    entropy_coef: float = 0.01
    seed: int = 42

    @property
    def reward_scale(self) -> float:
        # Fixed scale improves numerical conditioning, without changing
        # the optimal policy for the unregularized expected-cost objective.
        return max(1.0, self.K + self.c * self.demand_mean)


def demand_distributions(cfg: Config):
    """Truncate Poisson to 0,...,F^{-1}(truncation), then renormalize.
    Identical independent demand distributions across periods by default.
    Replace with stage-dependent (demand, probability) arrays if needed.
    """
    upper = int(poisson.ppf(cfg.truncation, cfg.demand_mean))
    d = np.arange(upper + 1, dtype=float)
    p = poisson.pmf(d, cfg.demand_mean)
    p /= p.sum()
    return {t: (d.copy(), p.copy()) for t in range(1, cfg.T + 1)}


# ==================== 2. SDDP interface ====================

Cut = tuple[float, float]
Cuts = dict[int, list[Cut]]


def get_sddp_cuts(cfg: Config, distributions) -> Cuts:
    """TODO: Replace this function with your SDDP algorithm.

    Return cuts[t] = [(alpha_1, beta_1), ..., (alpha_m, beta_m)],
    representing the PRE-decision cost-to-go function:
        Vbar_t(x) = max_k(alpha_tk + beta_tk * x).

    Here x is the opening NET inventory (before ordering at stage t).
    Thus Vbar_t includes stage t and all future costs. When choosing
    q at stage t, use cuts[t+1] evaluated at x + q - demand.

    Solve the relaxation with 0 <= z <= 1, equivalently using the
    unit ordering cost c_relaxed = c + K/M (under this model's assumptions).
    Use the same truncation, timing and stage indexing as this file.
    Terminal function: cuts[T+1] = [(0.0, 0.0)].

    The default is a valid but generally loose zero lower bound because
    all costs are nonnegative. It makes the quantity optimizer myopic.
    """
    # Example: cuts[2] = [(alpha_1, beta_1), (alpha_2, beta_2)]
    return {t: [(0.0, 0.0)] for t in range(1, cfg.T + 2)}


def validate_cuts(cuts: Cuts, T: int) -> Cuts:
    """Validate structure only. Cannot verify mathematical validity of cuts."""
    required = set(range(1, T + 2))
    if set(cuts) != required:
        raise ValueError(f"Expected cut keys 1,...,{T+1}; got {sorted(cuts)}")
    result = {}
    for t in sorted(cuts):
        if not cuts[t]:
            raise ValueError(f"Stage {t}: at least one cut required")
        result[t] = []
        for alpha, beta in cuts[t]:
            alpha, beta = float(alpha), float(beta)
            if not (math.isfinite(alpha) and math.isfinite(beta)):
                raise ValueError(f"Nonfinite cut at stage {t}")
            result[t].append((alpha, beta))
    if result[T + 1] != [(0.0, 0.0)]:
        raise ValueError("Terminal cuts must be exactly [(0.0, 0.0)]")
    return result


def load_cuts(path: str) -> Cuts:
    # JSON format: {"1": [[0,0]], "2": [[100,-5],[20,1]], ...}
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {int(t): [tuple(cut) for cut in stage] for t, stage in raw.items()}


# ==================== 3. Continuous optimization ====================

def lower_value(x: np.ndarray, cuts: list[Cut]) -> np.ndarray:
    """Include the known zero lower bound (costs are nonnegative)."""
    return np.maximum(0.0, np.max(
        [alpha + beta * x for alpha, beta in cuts], axis=0
    ))


def approximate_cost(cfg, x, z, q, d, p, cuts) -> float:
    """Current REAL cost + relaxed approximate future cost, prior to demand."""
    next_x = x + q - d
    scenario_cost = (
        cfg.h * np.maximum(next_x, 0)
        + cfg.b * np.maximum(-next_x, 0)
        + lower_value(next_x, cuts)
    )
    return float(cfg.K * z + cfg.c * q + p @ scenario_cost)


def solve_highs(cfg, x, d, p, cuts) -> float:
    """LP with scipy.optimize.linprog / HiGHS. z=1 is already fixed.

    Variables: [q, u_1,...,u_N, v_1,...,v_N, eta_1,...,eta_N]
    u_j-v_j = x + q - d_j
    eta_j >= alpha_k + beta_k*(x+q-d_j), for all j,k.
    """
    N = len(d)
    nvar = 1 + 3 * N
    iu, iv, ie = 1, 1 + N, 1 + 2 * N

    obj = np.r_[cfg.c, cfg.h * p, cfg.b * p, p]
    eq = np.zeros((N, nvar))
    eq[:, 0] = -1.0
    eq[np.arange(N), iu + np.arange(N)] = 1.0
    eq[np.arange(N), iv + np.arange(N)] = -1.0

    A = np.zeros((N * len(cuts), nvar))
    rhs = np.zeros(N * len(cuts))
    for j, demand in enumerate(d):
        for k, (alpha, beta) in enumerate(cuts):
            r = j * len(cuts) + k
            A[r, 0] = beta
            A[r, ie + j] = -1.0
            rhs[r] = -alpha - beta * (x - demand)

    result = linprog(
        obj, A_ub=A, b_ub=rhs,
        A_eq=eq, b_eq=x - d,
        bounds=[(0, cfg.M)] + [(0, None)] * (3 * N),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"HiGHS failed: {result.message}")
    return float(np.clip(result.x[0], 0, cfg.M))


def solve_gurobi(cfg, x, d, p, cuts) -> float:
    """Equivalent LP using Gurobi; import only when requested."""
    import gurobipy as gp
    from gurobipy import GRB

    with gp.Model() as model:
        model.Params.OutputFlag = 0
        model.Params.Threads = 1
        N = len(d)
        q = model.addVar(lb=0, ub=cfg.M, name="q")
        u = model.addVars(N, lb=0, name="u")
        v = model.addVars(N, lb=0, name="v")
        eta = model.addVars(N, lb=0, name="eta")

        for j in range(N):
            next_x = x + q - float(d[j])
            model.addConstr(u[j] - v[j] == next_x)
            for alpha, beta in cuts:
                model.addConstr(eta[j] >= alpha + beta * next_x)

        model.setObjective(
            cfg.c * q + gp.quicksum(
                float(p[j]) * (cfg.h * u[j] + cfg.b * v[j] + eta[j])
                for j in range(N)
            ), GRB.MINIMIZE
        )
        model.optimize()
        if model.Status != GRB.OPTIMAL:
            raise RuntimeError(f"Gurobi status: {model.Status}")
        return float(np.clip(q.X, 0, cfg.M))


class QuantityOptimizer:
    """Fixed cuts during training; cache repeated (stage, inventory) LPs.
    If cuts are updated later, call replace_cuts() to invalidate the cache.
    """

    def __init__(self, cfg, distributions, cuts, solver="highs"):
        self.cfg = cfg
        self.distributions = distributions
        self.solver = solver
        self.replace_cuts(cuts)

    def replace_cuts(self, cuts):
        self.cuts = validate_cuts(cuts, self.cfg.T)
        self._positive_quantity = lru_cache(maxsize=100_000)(
            self._solve_positive
        )

    def _solve_positive(self, t, x):
        d, p = self.distributions[t]
        cuts = self.cuts[t + 1]
        solver = solve_gurobi if self.solver == "gurobi" else solve_highs
        return solver(self.cfg, x, d, p, cuts)

    def quantity(self, t, x, z):
        if z == 0:
            return 0.0
        if z != 1:
            raise ValueError("z must be 0 or 1")
        return self._positive_quantity(int(t), float(x))

    def enumerate_action(self, t, x):
        """Baseline: greedy comparison of 2 actions using the SAME cuts."""
        d, p = self.distributions[t]
        cuts = self.cuts[t + 1]
        q = self.quantity(t, x, 1)
        no_order = approximate_cost(self.cfg, x, 0, 0, d, p, cuts)
        order = approximate_cost(self.cfg, x, 1, q, d, p, cuts)
        return int(order < no_order)


# ==================== 4. Environment and neural networks ====================

def transition(cfg, x, z, q, demand):
    """Realized cost; SDDP approximate future costs are NOT in the reward."""
    next_x = x + q - demand
    cost = (
        cfg.K * z + cfg.c * q
        + cfg.h * max(next_x, 0.0)
        + cfg.b * max(-next_x, 0.0)
    )
    return float(next_x), float(cost)


def get_state(t, x, cfg):
    """Supports scalar x or batch of inventory states; returns (..., 2)."""
    inventory = torch.as_tensor(x, dtype=torch.float32)
    time = torch.full_like(inventory, t / cfg.T)
    return torch.stack(
        [time, inventory / max(1.0, cfg.demand_mean)], dim=-1
    )


class Actor(nn.Module):
    def __init__(self, hidden_size=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, state):
        # Output (batch,) or scalar rather than (batch, 1).
        logits = self.net(state).squeeze(-1)
        return Bernoulli(logits=logits)


class Critic(nn.Module):
    def __init__(self, hidden_size=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, state):
        # Expected future cumulative SCALED reward (negative cost).
        return self.net(state).squeeze(-1)


# ==================== 5. On-policy Actor-Critic training ====================

def collect_rollouts(cfg, actor, optimizer, rng):
    """Simulate B independent trajectories, using the same unmodified policy.

    Returns states [T,B,2], actions [T,B], rewards [T,B], total raw costs [B].
    Demand is sampled only AFTER both z and q have been chosen.
    """
    B = cfg.batch_size
    x = np.full(B, cfg.x0, dtype=float)
    states, actions, rewards = [], [], []
    totals = np.zeros(B)

    for t in range(1, cfg.T + 1):
        state = get_state(t, x, cfg)
        with torch.no_grad():
            z = actor(state).sample()
        z_np = z.numpy().astype(int)

        q = np.array([
            optimizer.quantity(t, x[i], z_np[i])
            for i in range(B)
        ])
        d, p = optimizer.distributions[t]
        demand = rng.choice(d, size=B, p=p)
        next_x = x + q - demand

        cost = (
            cfg.K * z_np + cfg.c * q
            + cfg.h * np.maximum(next_x, 0)
            + cfg.b * np.maximum(-next_x, 0)
        )

        states.append(state)
        actions.append(z)
        rewards.append(torch.tensor(-cost / cfg.reward_scale,
                                    dtype=torch.float32))
        totals += cost
        x = next_x

    return (torch.stack(states), torch.stack(actions),
            torch.stack(rewards), totals)


def train(cfg, optimizer):
    """Finite-horizon Actor-Critic with GAE, gamma=1.

    lambda=0 is a one-step TD advantage; lambda=1 gives Monte Carlo
    returns minus the state-value baseline. No gradient through the LP.
    """
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(cfg.seed)

    actor = Actor(cfg.hidden_size)
    critic = Critic(cfg.hidden_size)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=cfg.actor_lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr)
    history = []

    for update in range(1, cfg.updates + 1):
        states, actions, rewards, totals = collect_rollouts(
            cfg, actor, optimizer, rng
        )
        values = critic(states)  # shape [T,B]

        with torch.no_grad():
            # Terminal value is exactly zero; no discounting for total cost.
            next_values = torch.cat(
                [values[1:], torch.zeros_like(values[:1])], dim=0
            )
            td_errors = rewards + next_values - values
            advantages = torch.zeros_like(rewards)
            running = torch.zeros_like(rewards[0])
            for idx in reversed(range(cfg.T)):
                running = td_errors[idx] + cfg.gae_lambda * running
                advantages[idx] = running
            targets = advantages + values

        dist = actor(states)
        log_prob = dist.log_prob(actions)
        # Normalize only the policy's advantage, not the critic target.
        adv = (advantages - advantages.mean()) / (
            advantages.std(unbiased=False) + 1e-8
        )
        actor_loss = (
            -(log_prob * adv).mean()
            - cfg.entropy_coef * dist.entropy().mean()
        )
        critic_loss = (values - targets).square().mean()

        actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        actor_opt.step()

        critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        critic_opt.step()

        history.append(float(totals.mean()))
        if update == 1 or update % 25 == 0 or update == cfg.updates:
            recent = np.mean(history[-25:])
            print(f"Update {update:4d} | Mean cost (last 25): {recent:9.2f}"
                  f" | Actor loss: {actor_loss.item():8.4f}"
                  f" | Critic loss: {critic_loss.item():8.4f}")

    return actor, critic, history


# ==================== 6. Independent policy evaluation ====================

def evaluate(cfg, actor, optimizer, demand_paths, policy, seed=123):
    """Evaluate on a shared set of independent demand paths.

    policy = 'greedy_rl', 'sample_rl', or 'enumerate'.
    The deterministic RL policy thresholds its Bernoulli probability at 0.5.
    """
    rng = np.random.default_rng(seed)
    B = len(demand_paths)
    x = np.full(B, cfg.x0, dtype=float)
    totals = np.zeros(B)
    number_orders = np.zeros(B)
    actor.eval()

    with torch.no_grad():
        for t in range(1, cfg.T + 1):
            if policy == "enumerate":
                z = np.array([
                    optimizer.enumerate_action(t, inventory)
                    for inventory in x
                ], dtype=int)
            else:
                prob = actor(get_state(t, x, cfg)).probs.numpy()
                if policy == "greedy_rl":
                    z = (prob >= 0.5).astype(int)
                elif policy == "sample_rl":
                    z = rng.binomial(1, prob)
                else:
                    raise ValueError(f"Unknown policy: {policy}")

            q = np.array([
                optimizer.quantity(t, x[i], z[i]) for i in range(B)
            ])

            d = demand_paths[:, t - 1]
            next_x = x + q - d
            totals += (
                cfg.K * z + cfg.c * q
                + cfg.h * np.maximum(next_x, 0)
                + cfg.b * np.maximum(-next_x, 0)
            )
            number_orders += z
            x = next_x

    return totals, number_orders


def report_results(name, costs, orders):
    mean = costs.mean()
    se = costs.std(ddof=1) / np.sqrt(len(costs)) if len(costs) > 1 else 0.0
    print(f"{name:20s} cost = {mean:9.2f} | "
          f"95% approx. CI [{mean-1.96*se:.2f}, {mean+1.96*se:.2f}]"
          f" | mean orders = {orders.mean():.2f}")


# ==================== 7. Entry point ====================

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=["highs", "gurobi"], default="highs")
    parser.add_argument("--cuts", type=str, default=None, help="SDDP cuts JSON")
    parser.add_argument("--updates", type=int, default=Config.updates)
    parser.add_argument("--batch-size", type=int, default=Config.batch_size)
    parser.add_argument("--eval-paths", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--save", type=str, default=None,
                        help="Optional model checkpoint path (.pt)")
    args = parser.parse_args()
    if min(args.updates, args.batch_size, args.eval_paths) < 1:
        parser.error("updates, batch-size and eval-paths must be positive")
    cfg = Config(updates=args.updates, batch_size=args.batch_size, seed=args.seed)

    # 1. Demand distribution and SDDP cuts
    distributions = demand_distributions(cfg)
    cuts = (load_cuts(args.cuts) if args.cuts
            else get_sddp_cuts(cfg, distributions))
    optimizer = QuantityOptimizer(cfg, distributions, cuts, args.solver)
    all_zero = all(
        all(alpha == 0 and beta == 0 for alpha, beta in stage)
        for stage in optimizer.cuts.values()
    )
    print(f"Solver: {args.solver}; T={cfg.T}; seed={cfg.seed}")
    if all_zero:
        print("WARNING: All cuts are zero. Quantity decisions are MYOPIC.")
    else:
        print("Nonzero cuts loaded. Their global validity is not verified.")
    print("Training Actor-Critic on actual costs...")

    # 2. On-policy training
    actor, critic, history = train(cfg, optimizer)

    # 3. Independent evaluation using common random demand paths
    rng = np.random.default_rng(cfg.seed + 100_000)
    paths = np.column_stack([
        rng.choice(distributions[t][0], size=args.eval_paths,
                   p=distributions[t][1])
        for t in range(1, cfg.T + 1)
    ])
    results = {}
    print("\nIndependent evaluation (cost lower is better):")
    for policy in ("greedy_rl", "sample_rl", "enumerate"):
        result = evaluate(cfg, actor, optimizer, paths, policy,
                          seed=cfg.seed + 200_000)
        results[policy] = result
        report_results(policy, *result)

    # This is only a certified lower bound IF cuts[1] are valid global cuts.
    lower = float(lower_value(np.array([cfg.x0]), optimizer.cuts[1])[0])
    print(f"Candidate initial-state lower bound: {lower:.2f}"
          " (requires mathematically valid cuts)")
    print(f"LP cache: {optimizer._positive_quantity.cache_info()}")

    if args.save:
        torch.save({
            "actor": actor.state_dict(),
            "critic": critic.state_dict(),
            "config": cfg.__dict__,
            "cuts": optimizer.cuts,
            "training_cost": history,
        }, args.save)
        print(f"Checkpoint saved: {args.save}")


if __name__ == "__main__":
    main()
