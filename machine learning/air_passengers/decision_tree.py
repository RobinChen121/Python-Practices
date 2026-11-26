"""
@Python version: 3.13
@Author: Zhen Chen
@Email: chen.zhen5526@gmail.com
@Time: 24/11/2026, 17:13
@Desc:
    CART Decision Tree Regression for AirPassengers forecasting.

    Uses:
    1. Lag-based supervised learning
    2. Seasonal residual forecasting
    3. Recursive multi-step forecasting
    4. MAE, MAPE, RMSE, MASE evaluation
    5. Decision tree visualization

决策树最大的优点是简单、可解释、能够学习非线性关系且不需要标准化；
最大的缺点是容易过拟合、预测不连续、不擅长趋势外推，以及对训练数据扰动敏感。

"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.datasets import get_rdataset
from sklearn.tree import DecisionTreeRegressor, plot_tree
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

max_depth = 4
min_samples_leaf = 3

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

        # Predict residual relative to seasonal naive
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
# 4. CART Regression Tree
# --------------------------------
model = DecisionTreeRegressor(
    criterion="squared_error",
    max_depth=max_depth,
    min_samples_leaf=min_samples_leaf,
    random_state=seed,
)

# --------------------------------
# 5. Training
# --------------------------------
model.fit(X_train, y_train)

# In-sample residual prediction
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
test_length = len(test_data)

# Last 12 months of training data
window = train_data[-seq_length:].copy()

predictions = []

for t in range(test_length):

    # DecisionTreeRegressor requires 2D input
    X_input = window.reshape(1, -1)

    # Predict residual
    predicted_residual = model.predict(X_input)[0]

    # Seasonal baseline
    seasonal_value = window[-season_length]

    # Final demand forecast
    predicted_y = seasonal_value + predicted_residual

    predictions.append(predicted_y)

    # Update input window recursively
    window = np.concatenate([window[1:], [predicted_y]])

prediction_mean = np.asarray(predictions)

# --------------------------------
# 7. Evaluation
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
# 10. Forecast visualization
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
    label="Decision Tree Recursive Forecast",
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
    "AirPassengers: CART Decision Tree Forecast",
    fontsize=16,
)

plt.xlabel("Date")
plt.ylabel("Monthly Passengers (Thousands)")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# --------------------------------
# 11. Feature importance
# --------------------------------
feature_names = [f"Lag_{seq_length-i}" for i in range(seq_length)]

importance = pd.Series(
    model.feature_importances_,
    index=feature_names,
).sort_values()

plt.figure(figsize=(10, 6))

importance.plot.barh()

plt.title("Decision Tree Feature Importance")
plt.xlabel("Feature Importance")
plt.ylabel("Lag Features")

plt.tight_layout()
plt.show()

# --------------------------------
# 12. Visualize CART regression tree
# --------------------------------
plt.figure(figsize=(22, 10))

plot_tree(
    model,
    feature_names=feature_names,
    filled=True,
    rounded=True,
    fontsize=9,
    precision=2,
)

plt.title("CART Regression Tree for AirPassengers")
plt.tight_layout()
plt.show()

# --------------------------------
# 13. Forecast results
# --------------------------------
# results = pd.DataFrame(
#     {
#         "Actual": test_data,
#         "Decision_Tree_Forecast": prediction_mean,
#         "Seasonal_Naive": naive_pred,
#     },
#     index=test_dates,
# )
#
# print(results.round(2))
