"""
@Python version: 3.13
@Author: Zhen Chen
@Email: chen.zhen5526@gmail.com
@Time: 27/11/2026, 10:28
@Desc: 随机森林的分位数回归实质是对所有决策树的叶节点提取加权分位数
Quantile Random Forest for AirPassengers forecasting.

    Features:
    1. Seasonal residual forecasting
    2. Quantile Random Forest with leaf-based weights
    3. Rolling one-step quantile prediction
    4. Recursive Monte Carlo simulation
    5. 95% prediction intervals
    6. MAE, MAPE, RMSE, MASE, Coverage
    7. Forecast future specified months

"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.datasets import get_rdataset
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    root_mean_squared_error,
)

# --------------------------------
# 1. Configuration
# --------------------------------
seed = 42

seq_length = 12
season_length = 12
train_ratio = 0.8

# Random Forest parameters
n_estimators = 300
max_depth = 5
min_samples_leaf = 8
max_features = 0.7

# Monte Carlo parameters
num_scenarios = 1000
forecast_horizon = 12

quantile_levels = np.array([0.01, 0.025, 0.05, 0.10, 0.25,
                            0.50,
                            0.75, 0.90, 0.95, 0.975, 0.99, ])

# --------------------------------
# 2. Load AirPassengers
# --------------------------------
df = get_rdataset("AirPassengers").data

data = df["value"].to_numpy(dtype=np.float64)

dates = pd.date_range(
    start="1949-01-01",
    periods=len(data),
    freq="MS",
)

train_size = int(len(data) * train_ratio)

train_data = data[:train_size]
test_data = data[train_size:]

test_length = len(test_data)
test_dates = dates[train_size:]

print(f"Training observations: {len(train_data)}")
print(f"Testing observations: {test_length}")


# --------------------------------
# 3. Create training sequences
# --------------------------------
def create_sequences(data, seq_length, season_length):
    X, y = [], []

    for i in range(len(data) - seq_length):
        window = data[i: i + seq_length]

        actual = data[i + seq_length]

        # Same month last year
        seasonal_value = window[-season_length]

        # Seasonal residual
        residual = actual - seasonal_value

        X.append(window)
        y.append(residual)

    return (
        np.asarray(X, dtype=np.float64),
        np.asarray(y, dtype=np.float64),
    )


X_train, y_train = create_sequences(
    train_data,
    seq_length,
    season_length,
)


# --------------------------------
# 4. Weighted quantile function
#  普通分位数认为每个数据样本的重要程度相同，而加权分位数允许不同样本具有不同的权重
# --------------------------------
def weighted_quantile(values, weights, quantiles):
    """
    Calculate weighted empirical quantiles.

    values:
        1D training residuals

    weights:
        Non-negative weights, same length as values

    quantiles:
        Probability levels between 0 and 1
    """

    values = np.asarray(values)
    weights = np.asarray(weights)
    quantiles = np.asarray(quantiles)

    order = np.argsort(values)  # np.argsort() 返回的是从小到大排序后的原始索引，而不是排序后的数值

    sorted_values = values[order]
    sorted_weights = weights[order]

    cumulative_weights = np.cumsum(sorted_weights)
    cumulative_weights /= cumulative_weights[-1]

    # np.searchsorted() 在一个已经排序的数组中查找指定数值的插入位置。
    # side="left" 表示寻找第一个大于或等于目标值的位置
    indices = np.searchsorted(
        cumulative_weights,
        quantiles,
        side="left",
    )

    # np.clip() 将索引限制在合法范围内
    indices = np.clip(
        indices,
        0,
        len(sorted_values) - 1,
    )

    return sorted_values[indices]


# --------------------------------
# 5. Quantile Random Forest
# --------------------------------
class QuantileRandomForest:

    def __init__(
            self,
            n_estimators=300,
            max_depth=5,
            min_samples_leaf=8,
            max_features=0.7,
            random_state=42,
    ):

        self.forest = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            bootstrap=True,
            random_state=random_state,
            n_jobs=-1,
        )

    def fit(self, X, y):

        X = np.asarray(X)
        y = np.asarray(y)

        self.forest.fit(X, y)

        self.y_train = y.copy()
        self.n_train = len(y)

        # Store training sample indices in each
        # terminal leaf of each tree.
        self.tree_leaf_indices = []

        for tree in self.forest.estimators_:
            leaf_ids = tree.apply(X)

            leaf_dict = {
                leaf_id: np.flatnonzero(leaf_ids == leaf_id)
                for leaf_id in np.unique(leaf_ids)
            }

            self.tree_leaf_indices.append(leaf_dict)

        return self

    # --------------------------------
    # Compute QRF observation weights
    # --------------------------------
    def predict_weights(self, X):
        """
        Return conditional distribution weights.

        Shape:
            [n_samples, n_training_samples]
        """

        X = np.asarray(X)

        n_samples = len(X)
        n_trees = len(self.forest.estimators_)

        weights = np.zeros(
            (n_samples, self.n_train),
            dtype=np.float64,
        )

        for tree, leaf_dict in zip(
                self.forest.estimators_,
                self.tree_leaf_indices,
        ):

            # Leaf reached by each new observation
            leaf_ids = tree.apply(X)

            for i, leaf_id in enumerate(leaf_ids):
                indices = leaf_dict[leaf_id]

                # Each tree contributes total weight 1/B.
                # Within its leaf, weights are uniform.
                weights[i, indices] += 1.0 / (n_trees * len(indices))

        return weights

    # --------------------------------
    # Quantile prediction
    # --------------------------------
    def predict_quantiles(self, X, quantiles):

        weights = self.predict_weights(X)

        predictions = np.array(
            [
                weighted_quantile(
                    self.y_train,
                    weight,
                    quantiles,
                )
                for weight in weights
            ]
        )

        return predictions

    # --------------------------------
    # Sample from conditional distribution
    # --------------------------------
    def sample(self, X, rng):
        """
        Generate one conditional residual
        for each input observation.

        Select a tree uniformly, then sample
        a training residual uniformly from
        the corresponding leaf.

        This samples from the QRF weighted
        empirical conditional distribution.
        """

        X = np.asarray(X)

        n_samples = len(X)
        n_trees = len(self.forest.estimators_)

        # Choose one tree for each input sample
        selected_trees = rng.integers(
            0,
            n_trees,
            size=n_samples,
        )

        samples = np.empty(
            n_samples,
            dtype=np.float64,
        )

        # Process samples by selected tree
        for tree_id in np.unique(selected_trees):

            tree_mask = selected_trees == tree_id

            tree = self.forest.estimators_[tree_id]

            leaf_dict = self.tree_leaf_indices[tree_id]

            X_subset = X[tree_mask]

            leaf_ids = tree.apply(X_subset)

            subset_samples = np.empty(
                len(leaf_ids),
                dtype=np.float64,
            )

            # Process samples belonging to each leaf
            for leaf_id in np.unique(leaf_ids):
                mask = leaf_ids == leaf_id

                indices = leaf_dict[leaf_id]

                residuals = self.y_train[indices]

                subset_samples[mask] = rng.choice(
                    residuals,
                    size=mask.sum(),
                    replace=True,
                )

            samples[tree_mask] = subset_samples

        return samples


# --------------------------------
# 6. Train Quantile Random Forest
# --------------------------------
def create_model():
    return QuantileRandomForest(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=seed,
    )


model = create_model()

model.fit(X_train, y_train)

print(f"Number of trees: " f"{len(model.forest.estimators_)}")

# --------------------------------
# 7. Rolling one-step quantile prediction
# --------------------------------
one_step_quantiles = []

for t in range(train_size, len(data)):
    # Actual historical window
    window = data[t - seq_length: t]

    q_residuals = model.predict_quantiles(
        window.reshape(1, -1),
        quantile_levels,
    )[0]

    seasonal_value = window[-season_length]

    q_demand = seasonal_value + q_residuals

    one_step_quantiles.append(q_demand)

one_step_quantiles = np.array(one_step_quantiles)

one_step_lower = one_step_quantiles[:, 0]
one_step_median = one_step_quantiles[:, 1]
one_step_upper = one_step_quantiles[:, 2]

one_step_coverage = (
        np.mean((test_data >= one_step_lower) & (test_data <= one_step_upper)) * 100
)

one_step_mae = mean_absolute_error(
    test_data,
    one_step_median,
)

print("\nRolling One-Step Results:")
print(f"Median MAE: {one_step_mae:.4f}")
print(f"95% Coverage: {one_step_coverage:.2f}%")


# --------------------------------
# 8. Recursive Monte Carlo forecasting
# --------------------------------
def monte_carlo_forecast(
        model,
        initial_window,
        forecast_horizon,
        season_length,
        num_scenarios,
        seed,
):
    rng = np.random.default_rng(seed)

    initial_window = np.asarray(
        initial_window,
        dtype=np.float64,
    )

    # One window for each Monte Carlo path
    windows = np.tile(
        initial_window,
        (num_scenarios, 1),
    )

    scenarios = np.empty(
        (num_scenarios, forecast_horizon),
        dtype=np.float64,
    )

    for t in range(forecast_horizon):
        # Draw from conditional QRF distribution
        sampled_residuals = model.sample(windows, rng)

        # Same month last year
        seasonal_values = windows[:, -season_length]

        # Generate next simulated demand
        sampled_y = seasonal_values + sampled_residuals

        scenarios[:, t] = sampled_y

        # Update all paths
        windows = np.concatenate(
            [
                windows[:, 1:],
                sampled_y[:, None],
            ],
            axis=1,
        )

    return scenarios


# --------------------------------
# 9. Testing Monte Carlo forecast
# --------------------------------
scenarios = monte_carlo_forecast(
    model=model,
    initial_window=train_data[-seq_length:],
    forecast_horizon=test_length,
    season_length=season_length,
    num_scenarios=num_scenarios,
    seed=seed + 1,
)

# --------------------------------
# 10. Forecast distribution summary
# --------------------------------
prediction_mean = scenarios.mean(axis=0)
prediction_median = np.median(scenarios, axis=0)

lower_95 = np.quantile(
    scenarios,
    0.025,
    axis=0,
)

upper_95 = np.quantile(
    scenarios,
    0.975,
    axis=0,
)

# --------------------------------
# 11. Evaluation
# --------------------------------
y_true = test_data
y_pred = prediction_mean

mae = mean_absolute_error(y_true, y_pred)

mape = mean_absolute_percentage_error(y_true, y_pred) * 100

rmse = root_mean_squared_error(y_true, y_pred)

# MASE denominator: training seasonal naive
naive_train_mae = np.mean(
    np.abs(train_data[season_length:] - train_data[:-season_length])
)

mase = mae / naive_train_mae

# Recursive seasonal naive benchmark
naive_pred = np.resize(
    train_data[-season_length:],
    test_length,
)

naive_mae = mean_absolute_error(
    test_data,
    naive_pred,
)

naive_mase = naive_mae / naive_train_mae

# Interval evaluation
inside = (y_true >= lower_95) & (y_true <= upper_95)

coverage_95 = inside.mean() * 100

interval_width = np.mean(upper_95 - lower_95)

forecast_bias = np.mean(y_pred - y_true)

below_lower = np.sum(y_true < lower_95)

above_upper = np.sum(y_true > upper_95)

print("\nRecursive Monte Carlo Testing Metrics:")
print(f"MAE  : {mae:.4f}")
print(f"MAPE : {mape:.4f}%")
print(f"RMSE : {rmse:.4f}")
print(f"MASE : {mase:.4f}")
print(f"Seasonal Naive MASE: {naive_mase:.4f}")
print(f"95% Interval Coverage: {coverage_95:.2f}%")
print(f"Mean Interval Width: {interval_width:.4f}")
print(f"Forecast Bias: {forecast_bias:.4f}")
print(f"Below Lower Bound: {below_lower}")
print(f"Above Upper Bound: {above_upper}")

# --------------------------------
# 12. Testing forecast visualization
# --------------------------------
plt.figure(figsize=(14, 7))

plt.plot(
    dates[:train_size],
    train_data,
    color="black",
    label="Training Data",
)

plt.plot(
    test_dates,
    test_data,
    color="blue",
    linewidth=2,
    label="Actual Test Data",
)

# Show 20 Monte Carlo paths
for i in range(min(20, num_scenarios)):
    plt.plot(
        test_dates,
        scenarios[i],
        color="gold",
        alpha=0.12,
        linewidth=0.8,
        label="Sampled Paths" if i == 0 else None,
    )

plt.plot(
    test_dates,
    prediction_mean,
    color="red",
    linewidth=2,
    label="Monte Carlo Mean",
)

plt.plot(
    test_dates,
    prediction_median,
    color="green",
    linestyle="--",
    linewidth=1.5,
    label="Monte Carlo Median",
)

plt.fill_between(
    test_dates,
    lower_95,
    upper_95,
    color="salmon",
    alpha=0.25,
    label="95% Prediction Interval",
)

plt.axvline(
    dates[train_size],
    color="gray",
    linestyle="--",
)

plt.title("AirPassengers: Quantile Random Forest Forecast")
plt.xlabel("Date")
plt.ylabel("Monthly Passengers (Thousands)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# --------------------------------
# 13. Rolling one-step visualization
# --------------------------------
plt.figure(figsize=(14, 6))

plt.plot(
    test_dates,
    test_data,
    color="blue",
    label="Actual Test Data",
)

plt.plot(
    test_dates,
    one_step_median,
    color="red",
    label="One-Step Median",
)

plt.fill_between(
    test_dates,
    one_step_lower,
    one_step_upper,
    color="salmon",
    alpha=0.25,
    label="Conditional 95% Interval",
)

plt.title("AirPassengers: QRF Rolling One-Step Forecast")
plt.xlabel("Date")
plt.ylabel("Monthly Passengers (Thousands)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# --------------------------------
# 14. Forecast future months
# --------------------------------
# Refit on all observations after testing

X_all, y_all = create_sequences(
    data,
    seq_length,
    season_length,
)

final_model = create_model()
final_model.fit(X_all, y_all)

future_scenarios = monte_carlo_forecast(
    model=final_model,
    initial_window=data[-seq_length:],
    forecast_horizon=forecast_horizon,
    season_length=season_length,
    num_scenarios=num_scenarios,
    seed=seed + 2,
)

future_mean = future_scenarios.mean(axis=0)

future_lower = np.quantile(
    future_scenarios,
    0.025,
    axis=0,
)

future_upper = np.quantile(
    future_scenarios,
    0.975,
    axis=0,
)

future_dates = pd.date_range(
    start=dates[-1] + pd.offsets.MonthBegin(1),
    periods=forecast_horizon,
    freq="MS",
)

future_results = pd.DataFrame(
    {
        "Forecast_Mean": future_mean,
        "Lower_95": future_lower,
        "Upper_95": future_upper,
    },
    index=future_dates,
)

# print("\nFuture Forecast Results:")
# print(future_results.round(2))

# --------------------------------
# 15. Future visualization
# --------------------------------
plt.figure(figsize=(14, 6))

plt.plot(
    dates,
    data,
    color="black",
    label="Historical Data",
)

plt.plot(
    future_dates,
    future_mean,
    color="red",
    linewidth=2,
    label="Future Forecast Mean",
)

plt.fill_between(
    future_dates,
    future_lower,
    future_upper,
    color="salmon",
    alpha=0.25,
    label="95% Prediction Interval",
)

plt.axvline(
    dates[-1],
    color="gray",
    linestyle="--",
)

plt.title(f"QRF Forecast: Next {forecast_horizon} Months")
plt.xlabel("Date")
plt.ylabel("Monthly Passengers (Thousands)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
