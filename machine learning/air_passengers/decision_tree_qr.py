"""
Python version: 3.13
Author: Zhen Chen, chen.zhen5526@gmail.com
Date: 2026/11/26 15:06
Description:
    Description: 决策树的分位数回归实质是对决策树的叶节点提取分位数，
    决策树也可以进行极大似然估计，根据叶节点的值预测残差的分布
    CART leaf-based quantile forecasting for AirPassengers.

    1. Seasonal residual forecasting
    2. Empirical leaf quantiles
    3. Rolling one-step quantile forecasting
    4. Recursive Monte Carlo forecasting
    用实际数据混动预测反而没有后面的蒙特卡洛预测好，可能是因为实际数据中有异常值，导致滚动预测的残差分布不稳定。
    5. 95% prediction intervals
    6. MAE, MAPE, RMSE, MASE, Coverage
    7. Forecast future months

Note:
    The CART tree is fitted with squared error.
    Quantiles are estimated from training residuals
    within each terminal leaf.
    This is not direct pinball-loss tree training.

"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.datasets import get_rdataset
from sklearn.tree import DecisionTreeRegressor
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

max_depth = 3
min_samples_leaf = 10

num_scenarios = 1000
forecast_horizon = 12

quantile_levels = np.array(
    [0.01, 0.025, 0.05, 0.10, 0.25,
     0.50,
     0.75, 0.90, 0.95, 0.975, 0.99, ],
    dtype=np.float64,
)

# --------------------------------
# 2. Load AirPassengers data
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

        # Seasonal reference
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
# 4. CART Quantile Model
# --------------------------------
class CARTQuantileRegressor:
    def __init__(
            self,
            max_depth=3,
            min_samples_leaf=10,
            random_state=42,
    ):
        self.tree = DecisionTreeRegressor(
            criterion="squared_error",
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )

    def fit(self, X, y):
        self.tree.fit(X, y)

        # Determine training samples' leaf nodes
        leaf_ids = self.tree.apply(X)

        # Store actual training residuals in each leaf
        self.leaf_samples = {
            leaf_id: y[leaf_ids == leaf_id].copy() for leaf_id in np.unique(leaf_ids)
        }

        return self

    def predict_quantiles(self, X, quantiles):
        """
        Estimate empirical residual quantiles
        within the corresponding CART leaf.

        Return shape:
            [n_samples, n_quantiles]
        """
        X = np.asarray(X)
        quantiles = np.asarray(quantiles)

        leaf_ids = self.tree.apply(X)  # 确定每个输入样本属于哪个叶子节点

        predictions = np.array(
            [
                np.quantile(
                    self.leaf_samples[leaf_id],  # 一个叶节点有多个样本的训练残差
                    quantiles,
                )
                for leaf_id in leaf_ids
            ]
        )

        return predictions

    def sample(self, X, rng):
        """
        Draw one residual for each input window
        from its empirical leaf distribution.

        Return shape:
            [n_samples]
        """
        leaf_ids = self.tree.apply(X)

        samples = np.empty(len(leaf_ids), dtype=np.float64)

        for leaf_id in np.unique(leaf_ids):
            # Determine which samples belong to this leaf
            mask = leaf_ids == leaf_id

            residuals = self.leaf_samples[leaf_id]

            samples[mask] = rng.choice(
                residuals,
                size=mask.sum(),
                replace=True,  # 允许重复选择
            )

        return samples


model = CARTQuantileRegressor(
    max_depth=max_depth,
    min_samples_leaf=min_samples_leaf,
    random_state=seed,
)

# --------------------------------
# 5. Training
# --------------------------------
model.fit(X_train, y_train)

# Training fitted values
train_pred = model.tree.predict(X_train) + X_train[:, -season_length]

train_actual = train_data[seq_length:]

train_mae = mean_absolute_error(train_actual, train_pred)

print(f"Training MAE: {train_mae:.4f}")
print(f"Number of leaves: {model.tree.get_n_leaves()}")

# --------------------------------
# 6. Rolling one-step quantile forecasting
# 用实际数据滚动预测，
#
# --------------------------------
one_step_quantiles = []

for t in range(train_size, len(data)):
    # Uses actual observations before month t
    window = data[t - seq_length: t]

    q_residuals = model.predict_quantiles(
        window.reshape(1, -1),
        quantile_levels,
    )[0]

    seasonal_value = window[-season_length]

    q_demand = seasonal_value + q_residuals

    one_step_quantiles.append(q_demand)

one_step_quantiles = np.asarray(one_step_quantiles)

one_step_lower = one_step_quantiles[:, 0]
one_step_median = one_step_quantiles[:, 1]
one_step_upper = one_step_quantiles[:, 2]

one_step_coverage = (
        np.mean((test_data >= one_step_lower) & (test_data <= one_step_upper)) * 100
)

one_step_mae = mean_absolute_error(test_data, one_step_median)

print("\nRolling One-Step Forecast:")
print(f"Median MAE: {one_step_mae:.4f}")
print(f"95% Coverage: {one_step_coverage:.2f}%")


# --------------------------------
# 7. Recursive Monte Carlo forecasting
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

    initial_window = np.asarray(initial_window, dtype=np.float64)

    # One window per simulated path
    windows = np.tile(
        initial_window,
        (num_scenarios, 1),
    )

    scenarios = np.empty(
        (num_scenarios, forecast_horizon),
        dtype=np.float64,
    )

    for t in range(forecast_horizon):
        # Draw conditional residuals from CART leaves
        sampled_residuals = model.sample(windows, rng)

        # Same month in previous year
        seasonal_values = windows[:, -season_length]

        # Generate simulated next observations
        sampled_y = seasonal_values + sampled_residuals

        scenarios[:, t] = sampled_y

        # Update all windows simultaneously
        windows = np.concatenate(
            [
                windows[:, 1:],
                sampled_y[:, None],
            ],
            axis=1,
        )

    return scenarios


# Run testing forecast
scenarios = monte_carlo_forecast(
    model=model,
    initial_window=train_data[-seq_length:],
    forecast_horizon=test_length,
    season_length=season_length,
    num_scenarios=num_scenarios,
    seed=seed + 1,
)

# --------------------------------
# 8. Forecast distribution summary
# --------------------------------
prediction_mean = scenarios.mean(axis=0)
prediction_median = np.median(scenarios, axis=0)

lower_95 = np.quantile(scenarios, 0.025, axis=0)

upper_95 = np.quantile(scenarios, 0.975, axis=0)

# --------------------------------
# 9. Evaluation
# --------------------------------
y_true = test_data
y_pred = prediction_mean

mae = mean_absolute_error(y_true, y_pred)

mape = mean_absolute_percentage_error(y_true, y_pred) * 100

rmse = root_mean_squared_error(y_true, y_pred)

# Training seasonal naive scale
naive_train_mae = np.mean(
    np.abs(train_data[season_length:] - train_data[:-season_length])
)

mase = mae / naive_train_mae

# Recursive seasonal naive benchmark
naive_pred = np.resize(
    train_data[-season_length:],
    test_length,
)

naive_mae = mean_absolute_error(test_data, naive_pred)

naive_mase = naive_mae / naive_train_mae

# 95% interval coverage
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
# 10. Testing visualization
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

for i in range(min(20, num_scenarios)):
    plt.plot(
        test_dates,
        scenarios[i],
        color="gold",
        alpha=0.12,
        linewidth=0.7,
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
    color="darkgreen",
    linestyle="--",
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

plt.title("AirPassengers: CART Quantile Monte Carlo Forecast")
plt.xlabel("Date")
plt.ylabel("Monthly Passengers (Thousands)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# --------------------------------
# 11. Rolling one-step visualization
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
    label="One-Step Predicted Median",
)

plt.fill_between(
    test_dates,
    one_step_lower,
    one_step_upper,
    alpha=0.25,
    color="salmon",
    label="Conditional 95% Interval",
)

plt.title("AirPassengers: CART Rolling One-Step Quantiles")
plt.xlabel("Date")
plt.ylabel("Monthly Passengers (Thousands)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# --------------------------------
# 12. Forecast future months
# --------------------------------
# Refit on the full dataset AFTER evaluation
X_all, y_all = create_sequences(
    data,
    seq_length,
    season_length,
)

final_model = CARTQuantileRegressor(
    max_depth=max_depth,
    min_samples_leaf=min_samples_leaf,
    random_state=seed,
)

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
future_lower = np.quantile(future_scenarios, 0.025, axis=0)
future_upper = np.quantile(future_scenarios, 0.975, axis=0)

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
# 13. Future visualization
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

plt.title(f"CART Quantile Forecast: Next {forecast_horizon} Months")
plt.xlabel("Date")
plt.ylabel("Monthly Passengers (Thousands)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
