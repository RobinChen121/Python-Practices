"""
@Python version: 3.13
@Author: Zhen Chen
@Email: chen.zhen5526@gmail.com
@Time: 25/11/2026, 13:19
@Desc:
    Random Forest Regression for AirPassengers forecasting.

    Supports:
    1. Seasonal residual forecasting
    2. Recursive multi-step forecasting
    3. Configurable forecast horizon
    4. MAE, MAPE, RMSE, MASE evaluation
    5. Seasonal naive benchmark
    6. Future forecasting beyond the dataset
    7. Feature importance visualization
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
np.random.seed(seed)

seq_length = 12
season_length = 12
train_ratio = 0.8

# Number of months to forecast beyond the dataset
forecast_horizon = 12

# Random Forest hyperparameters
n_estimators = 300  # 决策树数量
max_depth = 5
min_samples_split = 2
min_samples_leaf = 2
max_features = 1.0  # 1 表示全部候选

# --------------------------------
# 2. Load data
# --------------------------------
df = get_rdataset("AirPassengers").data
data = df["value"].to_numpy(dtype=np.float32)

dates = pd.date_range(
    start="1949-01-01",
    periods=len(data),
    freq="MS",
)

train_size = int(len(data) * train_ratio)

train_data = data[:train_size]
test_data = data[train_size:]

print(f"Training observations: {len(train_data)}")
print(f"Testing observations: {len(test_data)}")


# --------------------------------
# 3. Create training sequences
# --------------------------------
def create_sequences(data, seq_length, season_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        window = data[i : i + seq_length]
        actual = data[i + seq_length]

        # Same month last year
        seasonal_value = window[-season_length]

        # Target: demand change relative to last year
        residual = actual - seasonal_value

        X.append(window)
        y.append(residual)

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.float32),
    )


X_train, y_train = create_sequences(
    train_data,
    seq_length,
    season_length,
)

print(f"X_train shape: {X_train.shape}")
print(f"y_train shape: {y_train.shape}")


# --------------------------------
# 4. Random Forest Model
# --------------------------------
def create_model():

    return RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        bootstrap=True,
        random_state=seed,
        n_jobs=-1,
    )


model = create_model()

# --------------------------------
# 5. Training
# --------------------------------
model.fit(X_train, y_train)

# In-sample predictions
train_pred_residual = model.predict(X_train)
train_pred = train_pred_residual + X_train[:, -season_length]
train_actual = train_data[seq_length:]

train_mae = mean_absolute_error(
    train_actual,
    train_pred,
)

print(f"Training MAE: {train_mae:.4f}")


# --------------------------------
# 6. Recursive Multi-Step Forecasting
# --------------------------------
def recursive_forecast(
    model,
    initial_window,
    forecast_horizon,
    season_length,
):
    """
    Recursive multi-step forecasting.

    Parameters
    ----------
    model:
        Trained RandomForestRegressor

    initial_window:
        Last seq_length observations

    forecast_horizon:
        Number of future steps

    season_length:
        Seasonal period

    Returns
    -------
    predictions:
        Array of future forecasts
    """

    window = np.asarray(
        initial_window,
        dtype=np.float32,
    ).copy()

    predictions = []

    for t in range(forecast_horizon):

        # Convert window to 2D input
        X_input = window.reshape(1, -1)

        # Predict seasonal residual
        predicted_residual = model.predict(X_input)[0]

        # Seasonal naive reference
        seasonal_value = window[-season_length]

        # Final forecast
        predicted_y = seasonal_value + predicted_residual

        predictions.append(predicted_y)

        # Update the window recursively
        window = np.concatenate([window[1:], [predicted_y]])

    return np.asarray(predictions)


# --------------------------------
# 7. Testing forecast
# --------------------------------
test_length = len(test_data)
prediction_mean = recursive_forecast(
    model=model,
    initial_window=train_data[-seq_length:],
    forecast_horizon=test_length,
    season_length=season_length,
)

# --------------------------------
# 8. Evaluation
# --------------------------------
y_true = test_data
y_pred = prediction_mean

mae = mean_absolute_error(
    y_true,
    y_pred,
)

mape = (
    mean_absolute_percentage_error(
        y_true,
        y_pred,
    )
    * 100
)

rmse = root_mean_squared_error(
    y_true,
    y_pred,
)

# Seasonal naive denominator
naive_train_mae = np.mean(
    np.abs(train_data[season_length:] - train_data[:-season_length])
)

mase = mae / naive_train_mae

# --------------------------------
# 9. Seasonal Naive Benchmark
# --------------------------------
naive_pred = np.resize(
    train_data[-season_length:],
    test_length,
)

naive_mae = mean_absolute_error(
    test_data,
    naive_pred,
)

naive_mase = naive_mae / naive_train_mae

# Forecast bias
forecast_bias = np.mean(y_pred - y_true)

print("\nTesting Metrics:")
print(f"MAE  : {mae:.4f}")
print(f"MAPE : {mape:.4f}%")
print(f"RMSE : {rmse:.4f}")
print(f"MASE : {mase:.4f}")
print(f"Seasonal Naive MASE: {naive_mase:.4f}")
print(f"Forecast Bias: {forecast_bias:.4f}")

# --------------------------------
# 10. Testing visualization
# --------------------------------
test_dates = dates[train_size:]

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

plt.plot(
    test_dates,
    prediction_mean,
    color="red",
    linewidth=2,
    label="Random Forest Forecast",
)

plt.plot(
    test_dates,
    naive_pred,
    color="green",
    linestyle="--",
    linewidth=1.5,
    label="Seasonal Naive",
)

plt.axvline(
    dates[train_size],
    color="gray",
    linestyle="--",
)

plt.title(
    "AirPassengers: Random Forest Recursive Forecast",
    fontsize=16,
)

plt.xlabel("Date")
plt.ylabel("Monthly Passengers (Thousands)")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# --------------------------------
# 11. Feature Importance
# --------------------------------
feature_names = [f"Lag_{seq_length-i}" for i in range(seq_length)]

importance = pd.Series(
    model.feature_importances_,
    index=feature_names,
).sort_values()

plt.figure(figsize=(10, 6))

importance.plot.barh(color="steelblue")

plt.title("Random Forest Feature Importance")
plt.xlabel("Feature Importance")
plt.ylabel("Lag Features")

plt.tight_layout()
plt.show()

# --------------------------------
# 12. Forecast future months
# --------------------------------
# Refit the model using ALL available observations.
# This is done only after the test evaluation.

X_all, y_all = create_sequences(
    data,
    seq_length,
    season_length,
)

final_model = create_model()
final_model.fit(X_all, y_all)

# Forecast beyond the final observation
future_predictions = recursive_forecast(
    model=final_model,
    initial_window=data[-seq_length:],
    forecast_horizon=forecast_horizon,
    season_length=season_length,
)

# Generate future monthly dates
future_dates = pd.date_range(
    start=dates[-1] + pd.offsets.MonthBegin(1),
    periods=forecast_horizon,
    freq="MS",
)

# --------------------------------
# 13. Future forecast visualization
# --------------------------------
plt.figure(figsize=(14, 7))

plt.plot(
    dates,
    data,
    color="black",
    linewidth=1.5,
    label="Historical Data",
)

plt.plot(
    future_dates,
    future_predictions,
    color="red",
    marker="o",
    linewidth=2,
    label="Random Forest Future Forecast",
)

plt.axvline(
    dates[-1],
    color="gray",
    linestyle="--",
)

plt.title(
    f"AirPassengers: Next {forecast_horizon} Months Forecast",
    fontsize=16,
)

plt.xlabel("Date")
plt.ylabel("Monthly Passengers (Thousands)")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# --------------------------------
# 14. Forecast results
# --------------------------------
test_results = pd.DataFrame(
    {
        "Actual": test_data,
        "Random_Forest_Forecast": prediction_mean,
        "Seasonal_Naive": naive_pred,
    },
    index=test_dates,
)

future_results = pd.DataFrame(
    {
        "Forecast": future_predictions,
    },
    index=future_dates,
)

# print("\nTesting Forecast Results:")
# print(test_results.round(2))
#
# print("\nFuture Forecast Results:")
# print(future_results.round(2))
