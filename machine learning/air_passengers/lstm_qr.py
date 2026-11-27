"""
@Python version: 3.13
@Author: Zhen Chen
@Email: chen.zhen5526@gmail.com
@Time: 21/11/2026, 12:33
@Desc: lstm quantile regression for AirPassengers forecasting.

"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from statsmodels.datasets import get_rdataset
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    root_mean_squared_error,
)

# --------------------------------
# 1. Configuration
# --------------------------------
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
generator = torch.Generator()
generator.manual_seed(seed)

epochs = 300
seq_length = 12
train_ratio = 0.8
season_length = 12

hidden_size = 32
num_layers = 1
batch_size = 24
learning_rate = 0.01

num_scenarios = 1000
device = torch.device("cpu")

# Quantile levels, including 2.5%, 50%, and 97.5%
quantiles = np.array(
    [
        0.01,
        0.025,
        0.05,
        0.10,
        0.25,
        0.50,
        0.75,
        0.90,
        0.95,
        0.975,
        0.99,
    ],
    dtype=np.float32,
)

num_quantiles = len(quantiles)
quantile_levels = torch.tensor(quantiles, dtype=torch.float32, device=device)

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

# Fit scaler on training data only
scaler = StandardScaler()
train_scaled = scaler.fit_transform(train_data.reshape(-1, 1)).flatten()


# --------------------------------
# 3. Create training sequences
# --------------------------------
def create_sequences(data, seq_length):
    X, y = [], []

    for i in range(len(data) - seq_length):
        X.append(data[i: i + seq_length])
        y.append(data[i + seq_length])

    X = torch.tensor(np.array(X), dtype=torch.float32).unsqueeze(-1)
    y = torch.tensor(np.array(y), dtype=torch.float32).unsqueeze(-1)

    return X, y


X_train, y_train = create_sequences(train_scaled, seq_length)

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=batch_size,
    shuffle=True,
    generator=generator,
)


# --------------------------------
# 4. Quantile LSTM
# --------------------------------
class QuantileLSTM(nn.Module):
    def __init__(self, hidden_size, num_layers, num_quantiles):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )

        # Predict the smallest quantile
        # 分开预测方便大小排列
        self.base_layer = nn.Linear(hidden_size, 1)
        # Predict positive increments between quantiles
        self.increment_layer = nn.Linear(hidden_size, num_quantiles - 1)

    def forward(self, x):
        out, _ = self.lstm(x)

        h = out[:, -1, :]

        # Seasonal reference value
        seasonal_value = x[:, -season_length, 0:1]

        # Lowest quantile
        q_base = self.base_layer(h) + seasonal_value
        # Positive increments avoid quantile crossing
        increments = F.softplus(self.increment_layer(h))

        # Cumulative sum constructs ordered quantiles
        q_remaining = q_base + torch.cumsum(increments, dim=1)
        q_pred = torch.cat([q_base, q_remaining], dim=1)

        return q_pred


model = QuantileLSTM(hidden_size, num_layers, num_quantiles).to(device)


# --------------------------------
# 5. Pinball Loss
# 这个误差要自定义了
# --------------------------------
def pinball_loss(y, q_pred, quantile_levels):
    # y:      [batch_size, 1]
    # q_pred: [batch_size, num_quantiles]

    errors = y - q_pred

    loss = torch.maximum(
        quantile_levels * errors,
        (quantile_levels - 1) * errors,
    )

    return loss.mean()


optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# --------------------------------
# 6. Training
# --------------------------------
loss_history = []

for epoch in range(epochs):
    model.train()

    total_loss = 0.0

    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        q_pred = model(X_batch)

        loss = pinball_loss(y_batch, q_pred, quantile_levels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(X_batch)

    epoch_loss = total_loss / len(X_train)
    loss_history.append(epoch_loss)

    if (epoch + 1) % 50 == 0:
        print(f"Epoch {epoch + 1:3d} | " f"Pinball Loss: {epoch_loss:.4f}")


# --------------------------------
# 7. Sample from estimated quantiles
# --------------------------------
# 根据 LSTM 预测的多个分位数，构造近似的逆累积分布函数（Inverse CDF），
# 再利用均匀随机数生成需求样本
def sample_from_quantiles(q_pred, quantile_levels, generator):
    """
    Approximate inverse-CDF sampling.

    Uses linear interpolation between adjacent quantiles.
    Uniform values outside the fitted quantile range
    are clipped to the nearest endpoint.

    q_pred: [num_scenarios, num_quantiles]

    Return: [num_scenarios, 1]
    """

    batch_size = q_pred.shape[0]

    # Sample uniform probability levels
    # 为 batch 中的每个样本生成一个服从均匀分布 U(0,1) 的随机数，
    # 用于后续根据 LSTM 预测的分位数进行随机抽样
    u = torch.rand(
        (batch_size, 1),
        generator=generator,
        device=q_pred.device,
    )

    # Clamp because tails outside [0.01, 0.99]
    # are not identified by the quantile model
    u = u.clamp(
        min=quantile_levels[0].item(),
        max=quantile_levels[-1].item(),
    )

    # Locate adjacent probability levels
    # 对于每一个随机生成的概率值 u，在已知的分位数水平 quantile_levels 中找到它应该插入的位置，
    # 从而确定用于线性插值的两个相邻分位数
    upper_idx = torch.searchsorted(
        quantile_levels,
        u.squeeze(-1),
    )

    upper_idx = upper_idx.clamp(
        min=1,
        max=len(quantile_levels) - 1,
    )

    lower_idx = upper_idx - 1

    lower_idx = lower_idx.unsqueeze(1)
    upper_idx = upper_idx.unsqueeze(1)

    # Adjacent predicted quantile values
    # gather 函数用于从 q_pred 中根据 lower_idx 指定的索引，提取对应的分位数值
    q_lower = q_pred.gather(1, lower_idx)
    q_upper = q_pred.gather(1, upper_idx)

    # Adjacent probability levels
    p_lower = quantile_levels[lower_idx]
    p_upper = quantile_levels[upper_idx]

    # Linear interpolation
    weight = (u - p_lower) / (p_upper - p_lower)
    # 线性插值
    sampled_y = q_lower + weight * (q_upper - q_lower)

    return sampled_y


# --------------------------------
# 8. Monte Carlo forecasting
# --------------------------------
model.eval()

test_length = len(test_data)

initial_window = torch.tensor(
    train_scaled[-seq_length:],
    dtype=torch.float32,
    device=device,
).reshape(1, seq_length, 1)

windows = initial_window.repeat(num_scenarios, 1, 1)

# Separate random generator for forecasting
forecast_generator = torch.Generator()
forecast_generator.manual_seed(seed + 1)

scenarios_scaled = []
with torch.inference_mode():
    for t in range(test_length):
        # Conditional quantile predictions
        q_pred = model(windows)

        # Draw one sample per scenario
        sampled_y = sample_from_quantiles(
            q_pred,
            quantile_levels,
            forecast_generator,
        )

        scenarios_scaled.append(sampled_y.squeeze(-1).cpu().numpy())

        # Update each scenario's window
        windows = torch.cat(
            [
                windows[:, 1:, :],
                sampled_y.unsqueeze(1),
            ],
            dim=1,
        )
# stack 将列表中的每个元素沿着指定的轴（这里是 axis=1）堆叠成一个新的多维数组
scenarios_scaled = np.stack(scenarios_scaled, axis=1)

# Inverse scaling
scenarios = scaler.inverse_transform(scenarios_scaled.reshape(-1, 1)).reshape(
    num_scenarios, test_length
)

# --------------------------------
# 9. Forecast distribution summary
# --------------------------------
# axis=0 表示沿着第一个维度（即样本维度）计算均值和分位数，每一列计算一个均值
# 每个 scenario 对应一行
prediction_mean = scenarios.mean(axis=0)
prediction_median = np.median(scenarios, axis=0)

lower_95 = np.quantile(scenarios, 0.025, axis=0)
upper_95 = np.quantile(scenarios, 0.975, axis=0)

# --------------------------------
# 10. Evaluation
# --------------------------------
y_true = test_data

# Use simulation mean for comparison with Gaussian LSTM
y_pred = prediction_mean

mae = mean_absolute_error(y_true, y_pred)

mape = mean_absolute_percentage_error(y_true, y_pred) * 100

rmse = root_mean_squared_error(y_true, y_pred)

# Seasonal naive denominator, training data only
naive_train_mae = np.mean(
    np.abs(train_data[season_length:] - train_data[:-season_length])
)

mase = mae / naive_train_mae

# Seasonal naive forecast from training endpoint
naive_pred = np.resize(
    train_data[-season_length:],
    test_length,
)

mae_baseline = mean_absolute_error(test_data, naive_pred)

naive_mase = mae_baseline / naive_train_mae

# Prediction interval coverage
coverage_95 = np.mean((y_true >= lower_95) & (y_true <= upper_95)) * 100

print(f"测试集 MAE: {mae:.4f}")
print(f"测试集 MAPE: {mape:.2f}%")
print(f"测试集 RMSE: {rmse:.4f}")
print(f"测试集 MASE: {mase:.4f}")
print(f"Seasonal Naive MASE: {naive_mase:.4f}")
print(f"95% Interval Coverage: {coverage_95:.2f}%")
interval_width = np.mean(upper_95 - lower_95)
print(f"Average 95% Interval Width: {interval_width:.4f}")

# --------------------------------
# 11. Visualisation
# --------------------------------
test_dates = dates[train_size:]

plt.figure(figsize=(13, 6))

plt.plot(
    dates[:train_size],
    train_data,
    label="Training Data",
    color="black",
)

plt.plot(
    test_dates,
    test_data,
    label="Actual Test Data",
    color="blue",
)

# Show 20 sampled future paths
for i in range(min(20, num_scenarios)):
    plt.plot(
        test_dates,
        scenarios[i],
        color="yellow",
        alpha=0.15,
        linewidth=0.8,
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
    color="red",
    alpha=0.2,
    label="95% Prediction Interval",
)

plt.axvline(
    dates[train_size],
    color="gray",
    linestyle="--",
)

plt.title("AirPassengers: LSTM Quantile Regression Forecast")
plt.xlabel("Date")
plt.ylabel("Monthly Passengers (Thousands)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# # --------------------------------
# # 12. Training loss
# # --------------------------------
# plt.figure(figsize=(9, 4))
# plt.plot(loss_history)
# plt.xlabel("Epoch")
# plt.ylabel("Pinball Loss")
# plt.title("Training Loss")
# plt.grid(alpha=0.3)
# plt.tight_layout()
# plt.show()
#
# # --------------------------------
# # 13. Forecast results
# # --------------------------------
# results = pd.DataFrame(
#     {
#         "Actual": test_data,
#         "Forecast_Mean": prediction_mean,
#         "Forecast_Median": prediction_median,
#         "Lower_95": lower_95,
#         "Upper_95": upper_95,
#     },
#     index=test_dates,
# )
#
# print(results.round(2))
#
# # --------------------------------
# # 11. Visualisation
# # --------------------------------
# test_dates = dates[train_size:]
#
# plt.figure(figsize=(14, 7))
#
# # 1. Training data
# plt.plot(
#     dates[:train_size],
#     train_data,
#     color="black",
#     linewidth=1.8,
#     label="Training Data",
# )
#
# # 2. Actual test data
# plt.plot(
#     test_dates,
#     test_data,
#     color="blue",
#     linewidth=2,
#     label="Actual Test Data",
# )
#
# # 3. Monte Carlo sampled future paths
# for i in range(min(20, num_scenarios)):
#     plt.plot(
#         test_dates,
#         scenarios[i],
#         color="gold",
#         alpha=0.15,
#         linewidth=0.8,
#         label="20 Sampled Quantile Paths" if i == 0 else None,
#     )
#
# # 4. Forecast median
# plt.plot(
#     test_dates,
#     prediction_median,
#     color="red",
#     linewidth=2.5,
#     label="Forecast Median (Monte Carlo)",
# )
#
# # 5. Forecast mean (optional)
# plt.plot(
#     test_dates,
#     prediction_mean,
#     color="darkgreen",
#     linestyle="--",
#     linewidth=1.5,
#     label="Forecast Mean (Monte Carlo)",
# )
#
# # 6. 95% prediction interval
# plt.fill_between(
#     test_dates,
#     lower_95,
#     upper_95,
#     color="salmon",
#     alpha=0.25,
#     label="95% Prediction Interval",
# )
#
# # 7. Train-test separation
# plt.axvline(
#     x=dates[train_size],
#     color="gray",
#     linestyle="--",
#     linewidth=1.5,
# )
#
# # 8. Labels and formatting
# plt.title(
#     "AirPassengers: LSTM Quantile Regression Forecast",
#     fontsize=16,
# )
#
# plt.xlabel("Date", fontsize=13)
# plt.ylabel("Monthly Passengers (Thousands)", fontsize=13)
#
# plt.legend(loc="upper left", fontsize=10)
# plt.grid(True, alpha=0.25)
#
# plt.xticks(fontsize=11)
# plt.yticks(fontsize=11)
#
# plt.tight_layout()
# plt.show()
