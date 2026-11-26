"""
@Python version: 3.13
@Author: Zhen Chen
@Email: chen.zhen5526@gmail.com
@Time: 23/11/2026, 17:59
@Desc:

XGBoost for AirPassengers forecasting.

    Features:
    1. Lag-based supervised learning
    2. Seasonal residual forecasting
    3. Recursive multi-step prediction
    4. MAE, MAPE, RMSE, MASE evaluation
    5. Seasonal naive comparison
    6. Forecast visualization and feature importance

"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.datasets import get_rdataset
from xgboost import XGBRegressor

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

n_estimators = 300
max_depth = 2
learning_rate = 0.03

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
        window = data[i: i + seq_length]

        actual = data[i + seq_length]

        # Same month last year
        seasonal_value = window[-season_length]

        # Target is the residual relative to seasonal naive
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
# 4. XGBoost Regression Model
# --------------------------------
model = XGBRegressor(
    objective="reg:squarederror",  # 最多的梯度提升轮数
    n_estimators=n_estimators,
    max_depth=max_depth,
    learning_rate=learning_rate,
    subsample=1.0,
    colsample_bytree=1.0,
    reg_lambda=1.0,
    random_state=seed,
    n_jobs=1,
    tree_method="hist",
)

# --------------------------------
# 5. Training
# --------------------------------
model.fit(X_train, y_train)

# In-sample residual prediction
train_pred_residual = model.predict(X_train)

train_pred = train_pred_residual + X_train[:, -season_length]

train_actual = train_data[seq_length:]

train_mae = mean_absolute_error(train_actual, train_pred)

print(f"Training MAE: {train_mae:.4f}")

# --------------------------------
# 6. Recursive Multi-Step Forecasting
# --------------------------------
test_length = len(test_data)

# Last 12 months of training data
window = train_data[-seq_length:].copy()

predictions = []

for t in range(test_length):
    # XGBoost expects 2D inputs:
    # [n_samples, n_features]
    X_input = window.reshape(1, -1)

    # Predict next month's residual
    predicted_residual = model.predict(X_input)[0]

    # Seasonal baseline
    seasonal_value = window[-season_length]

    # Final demand prediction
    predicted_y = seasonal_value + predicted_residual

    predictions.append(predicted_y)

    # Update window using predicted value
    window = np.concatenate([window[1:], [predicted_y]])

prediction_mean = np.asarray(predictions)

# --------------------------------
# 7. Evaluation
# --------------------------------
y_true = test_data
y_pred = prediction_mean

mae = mean_absolute_error(y_true, y_pred)

mape = mean_absolute_percentage_error(y_true, y_pred) * 100

rmse = root_mean_squared_error(y_true, y_pred)

# --------------------------------
# 8. MASE denominator
# --------------------------------
naive_train_mae = np.mean(
    np.abs(train_data[season_length:] - train_data[:-season_length])
)

mase = mae / naive_train_mae

# --------------------------------
# 9. Seasonal Naive Forecast
# --------------------------------
naive_pred = np.resize(
    train_data[-season_length:],
    test_length,
)

naive_mae = mean_absolute_error(test_data, naive_pred)

naive_mase = naive_mae / naive_train_mae

# Forecast bias: predicted - actual
forecast_bias = np.mean(y_pred - y_true)

print("\nTesting Metrics:")
print(f"MAE  : {mae:.4f}")
print(f"MAPE : {mape:.4f}%")
print(f"RMSE : {rmse:.4f}")
print(f"MASE : {mase:.4f}")
print(f"Seasonal Naive MASE: {naive_mase:.4f}")
print(f"Forecast Bias: {forecast_bias:.4f}")

# --------------------------------
# 10. Visualization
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
    label="XGBoost Recursive Forecast",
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
    "AirPassengers: XGBoost Forecast",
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
feature_names = [f"Lag_{seq_length - i}" for i in range(seq_length)]

importance = pd.Series(
    model.feature_importances_,
    index=feature_names,
).sort_values()

plt.figure(figsize=(10, 6))

importance.plot.barh()

plt.title("XGBoost Feature Importance")
plt.xlabel("Feature Importance (Gain)")
plt.ylabel("Lag Features")

plt.tight_layout()
plt.show()

# --------------------------------
# 12. Forecast Results
# --------------------------------
# results = pd.DataFrame(
#     {
#         "Actual": test_data,
#         "XGBoost_Forecast": prediction_mean,
#         "Seasonal_Naive": naive_pred,
#     },
#     index=test_dates,
# )

# print(results.round(2))
