"""
Python version: 3.13
Author: Zhen Chen, chen.zhen5526@gmail.com
Date: 2026/11/27 15:03
Description: 
    Description:
    XGBoost Quantile Regression for AirPassengers forecasting.

    Supports:
    1. Seasonal residual forecasting
    2. Multi-quantile Pinball Loss
    3. Rolling one-step quantile forecasting
    4. Recursive Monte Carlo simulation
    5. 95% prediction intervals
    6. MAE, MAPE, RMSE, MASE, Coverage
    7. Future multi-month forecasting

Requires XGBoost >= 2.0.0

"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb

from xgboost import XGBRegressor
from statsmodels.datasets import get_rdataset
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

n_estimators = 300
max_depth = 2
learning_rate = 0.03

num_scenarios = 1000
forecast_horizon = 12

quantiles = np.array(
    [
        0.01, 0.025, 0.05, 0.10, 0.25,
        0.50,
        0.75, 0.90, 0.95, 0.975, 0.99,
    ],
    dtype=np.float64,
)

print("XGBoost version:", xgb.__version__)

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
        window = data[i:i + seq_length]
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

print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)


# --------------------------------
# 4. XGBoost Quantile Regression
# --------------------------------
def create_model():
    return XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=quantiles,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=1.0,
        colsample_bytree=1.0,
        reg_lambda=1.0,
        tree_method="hist",
        random_state=seed,
        n_jobs=1,
    )


model = create_model()

# --------------------------------
# 5. Training
# --------------------------------
model.fit(X_train, y_train)


# --------------------------------
# 6. Predict ordered quantiles
# --------------------------------
def predict_quantiles(model, X):
    """
    Predict conditional residual quantiles.

    Shape:
        [n_samples, num_quantiles]

    Sorting corrects quantile crossing for sampling.
    """
    q_pred = np.asarray(
        model.predict(X),
        dtype=np.float64,
    )

    # Ensure 2D output
    q_pred = q_pred.reshape(
        len(X), len(quantiles)
    )

    # Diagnose quantile crossing
    crossing = np.any(
        np.diff(q_pred, axis=1) < 0,
        axis=1,
    )

    if np.any(crossing):
        print(
            f"Warning: quantile crossing in "
            f"{crossing.sum()} of {len(X)} samples."
        )

    # Enforce non-decreasing quantiles
    q_pred = np.sort(q_pred, axis=1)

    return q_pred


# --------------------------------
# 7. Inverse-CDF sampling
# --------------------------------
def sample_from_quantiles(
        q_pred,
        quantile_levels,
        rng,
):
    """
    Approximate inverse-CDF sampling using
    piecewise-linear interpolation.

    q_pred:
        [n_samples, num_quantiles]

    Returns:
        [n_samples]
    """

    n_samples = q_pred.shape[0]

    # Generate independent uniform probabilities
    u = rng.uniform(size=n_samples)

    # Restrict to known quantile range
    u = np.clip(
        u,
        quantile_levels[0],
        quantile_levels[-1],
    )

    # Upper neighboring probability index
    upper_idx = np.searchsorted(
        quantile_levels,
        u,
        side="left",
    )

    upper_idx = np.clip(
        upper_idx,
        1,
        len(quantile_levels) - 1,
    )

    lower_idx = upper_idx - 1

    rows = np.arange(n_samples)

    # Corresponding predicted residual quantiles
    q_lower = q_pred[rows, lower_idx]
    q_upper = q_pred[rows, upper_idx]

    # Corresponding probability levels
    p_lower = quantile_levels[lower_idx]
    p_upper = quantile_levels[upper_idx]

    # Linear interpolation
    weight = (
            (u - p_lower)
            / (p_upper - p_lower)
    )

    sampled_y = (
            q_lower + weight * (q_upper - q_lower)
    )

    return sampled_y


# --------------------------------
# 8. Rolling one-step quantile forecast
# --------------------------------
# Uses actual previous observations at each step
one_step_quantiles = []

for t in range(train_size, len(data)):
    window = data[t - seq_length:t]

    q_residuals = predict_quantiles(
        model,
        window.reshape(1, -1),
    )[0]

    seasonal_value = window[-season_length]

    q_demand = seasonal_value + q_residuals

    one_step_quantiles.append(q_demand)

one_step_quantiles = np.stack(
    one_step_quantiles, axis=0
)

# Extract 2.5%, 50%, 97.5% quantiles
lower_idx = np.where(
    np.isclose(quantiles, 0.025)
)[0][0]

median_idx = np.where(
    np.isclose(quantiles, 0.5)
)[0][0]

upper_idx = np.where(
    np.isclose(quantiles, 0.975)
)[0][0]

one_step_lower = one_step_quantiles[:, lower_idx]
one_step_median = one_step_quantiles[:, median_idx]
one_step_upper = one_step_quantiles[:, upper_idx]

one_step_mae = mean_absolute_error(
    test_data,
    one_step_median,
)

one_step_coverage = np.mean(
    (test_data >= one_step_lower)
    & (test_data <= one_step_upper)
) * 100

print("\nRolling One-Step Results:")
print(f"Median MAE: {one_step_mae:.4f}")
print(f"95% Coverage: {one_step_coverage:.2f}%")


# --------------------------------
# 9. Recursive Monte Carlo forecasting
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

    # One window for each simulated path
    windows = np.tile(
        initial_window,
        (num_scenarios, 1),
    )

    scenarios = np.empty(
        (num_scenarios, forecast_horizon),
        dtype=np.float64,
    )

    for t in range(forecast_horizon):
        # Estimate conditional residual quantiles
        q_pred = predict_quantiles(
            model, windows
        )

        # Draw one residual per scenario
        sampled_residuals = sample_from_quantiles(
            q_pred,
            quantiles,
            rng,
        )

        # Seasonal reference
        seasonal_values = windows[:, -season_length]

        # Generate simulated demand
        sampled_y = (
                seasonal_values + sampled_residuals
        )

        scenarios[:, t] = sampled_y

        # Update simulated windows
        windows = np.concatenate(
            [
                windows[:, 1:],
                sampled_y[:, None],
            ],
            axis=1,
        )

    return scenarios


# --------------------------------
# 10. Test-set Monte Carlo forecast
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
# 11. Forecast distribution summary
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
# 12. Evaluation
# --------------------------------
y_true = test_data
y_pred = prediction_mean

mae = mean_absolute_error(y_true, y_pred)

mape = (
        mean_absolute_percentage_error(y_true, y_pred)
        * 100
)

rmse = root_mean_squared_error(y_true, y_pred)

# Seasonal naive scaling
naive_train_mae = np.mean(
    np.abs(
        train_data[season_length:]
        - train_data[:-season_length]
    )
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

# Interval metrics
inside = (
        (y_true >= lower_95)
        & (y_true <= upper_95)
)

coverage_95 = inside.mean() * 100

interval_width = np.mean(
    upper_95 - lower_95
)

forecast_bias = np.mean(
    y_pred - y_true
)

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
# 13. Test forecast visualization
# --------------------------------
plt.figure(figsize=(14, 7))

plt.plot(
    dates[:train_size],
    train_data,
    color="black",
    linewidth=1.5,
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

plt.title(
    "AirPassengers: XGBoost Quantile Regression Forecast"
)
plt.xlabel("Date")
plt.ylabel("Monthly Passengers (Thousands)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# --------------------------------
# 14. Rolling one-step visualization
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
    linewidth=2,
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

plt.title(
    "AirPassengers: XGBoost Rolling One-Step Quantiles"
)
plt.xlabel("Date")
plt.ylabel("Monthly Passengers (Thousands)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# --------------------------------
# 15. Forecast future months
# --------------------------------
# Refit on full data AFTER test evaluation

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
future_median = np.median(
    future_scenarios, axis=0
)

future_lower = np.quantile(
    future_scenarios, 0.025, axis=0
)

future_upper = np.quantile(
    future_scenarios, 0.975, axis=0
)

future_dates = pd.date_range(
    start=dates[-1] + pd.offsets.MonthBegin(1),
    periods=forecast_horizon,
    freq="MS",
)

future_results = pd.DataFrame(
    {
        "Forecast_Mean": future_mean,
        "Forecast_Median": future_median,
        "Lower_95": future_lower,
        "Upper_95": future_upper,
    },
    index=future_dates,
)

print("\nFuture Forecast Results:")
print(future_results.round(2))

# --------------------------------
# 16. Future visualization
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

plt.title(
    f"XGBoost Quantile Forecast: Next {forecast_horizon} Months"
)
plt.xlabel("Date")
plt.ylabel("Monthly Passengers (Thousands)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
