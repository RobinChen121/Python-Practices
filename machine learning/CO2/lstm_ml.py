"""
@Python version: 3.13
@Author: Zhen Chen
@Email: chen.zhen5526@gmail.com
@Time: 22/11/2026, 09:58
@Desc: Gaussian LSTM with Maximum Likelihood Estimation
    for Weekly CO2 forecasting.

"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from statsmodels.datasets import co2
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
seq_length = 52
season_length = 52
train_ratio = 0.9

hidden_size = 32
num_layers = 1
batch_size = 32
learning_rate = 0.001

# CO2 test horizon is much longer than AirPassengers.
# Increase to 1000 for more stable interval estimation.
num_scenarios = 200

device = torch.device("cpu")

# --------------------------------
# 2. Load Weekly CO2 data
# --------------------------------
df = co2.load_pandas().data

# Resample to weekly frequency (Saturday)
df = df["co2"].resample("W-SAT").mean().ffill().dropna()

data = df.to_numpy(dtype=np.float32)
dates = df.index

train_size = int(len(data) * train_ratio)

train_data = data[:train_size]
test_data = data[train_size:]

print(f"Total observations: {len(data)}")
print(f"Training observations: {len(train_data)}")
print(f"Testing observations: {len(test_data)}")

# Fit scaler using training data only
scaler = StandardScaler()
train_scaled = scaler.fit_transform(train_data.reshape(-1, 1)).flatten()

annual_growth = np.mean(train_scaled[52:] - train_scaled[:-52])
print("Estimated annual growth:", annual_growth)


# --------------------------------
# 3. Create training sequences
# --------------------------------
def create_sequences(data, seq_length):
    X, y = [], []

    for i in range(len(data) - seq_length):
        X.append(data[i : i + seq_length])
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
# 4. Gaussian LSTM
# --------------------------------
class GaussianLSTM(nn.Module):
    def __init__(self, hidden_size, num_layers):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )

        # Register annual growth as a non-trainable buffer
        self.register_buffer(
            "annual_growth", torch.tensor(annual_growth, dtype=torch.float32)
        )

        self.mean_layer = nn.Linear(hidden_size, 1)
        self.std_layer = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)

        h = out[:, -1, :]

        # Seasonal reference: same week last year
        seasonal_value = x[:, -season_length, 0:1]

        # Conditional Gaussian mean
        mu = self.mean_layer(h) + self.annual_growth + seasonal_value

        # Conditional Gaussian standard deviation
        sigma = F.softplus(self.std_layer(h)) + 1e-6

        return mu, sigma


model = GaussianLSTM(hidden_size, num_layers).to(device)


# --------------------------------
# 5. Gaussian Negative Log-Likelihood
# --------------------------------
def gaussian_nll(y, mu, sigma):
    distribution = torch.distributions.Normal(
        loc=mu,
        scale=sigma,
    )

    return -distribution.log_prob(y).mean()


optimizer = torch.optim.Adam(
    model.parameters(),
    lr=learning_rate,
)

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

        mu, sigma = model(X_batch)

        loss = gaussian_nll(y_batch, mu, sigma)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(X_batch)

    epoch_loss = total_loss / len(X_train)
    loss_history.append(epoch_loss)

    if (epoch + 1) % 50 == 0:
        print(f"Epoch {epoch+1:3d} | " f"Negative Log-Likelihood: {epoch_loss:.4f}")

# --------------------------------
# 7. Monte Carlo forecasting
# --------------------------------
model.eval()

test_length = len(test_data)

# Last 52 weeks of training data
initial_window = torch.tensor(
    train_scaled[-seq_length:],
    dtype=torch.float32,
    device=device,
).reshape(1, seq_length, 1)

# Replicate window for every Monte Carlo path
windows = initial_window.repeat(num_scenarios, 1, 1)

# Independent random generator for simulation
forecast_generator = torch.Generator()
forecast_generator.manual_seed(seed + 1)

scenarios_scaled = []

with torch.inference_mode():

    for t in range(test_length):

        # Predict conditional Gaussian parameters
        mu, sigma = model(windows)

        # Sample future CO2 values
        sampled_y = torch.normal(
            mu,
            sigma,
            generator=forecast_generator,
        )

        scenarios_scaled.append(sampled_y.squeeze(-1).cpu().numpy())

        # Update each simulated path
        windows = torch.cat(
            [
                windows[:, 1:, :],
                sampled_y.unsqueeze(1),
            ],
            dim=1,
        )

scenarios_scaled = np.stack(
    scenarios_scaled,
    axis=1,
)

# Inverse scaling
scenarios = scaler.inverse_transform(scenarios_scaled.reshape(-1, 1)).reshape(
    num_scenarios, test_length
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

# Point forecast metrics
mae = mean_absolute_error(y_true, y_pred)

mape = mean_absolute_percentage_error(y_true, y_pred) * 100

rmse = root_mean_squared_error(y_true, y_pred)

# Seasonal naive denominator
naive_train_mae = np.mean(
    np.abs(train_data[season_length:] - train_data[:-season_length])
)

mase = mae / naive_train_mae

# Recursive seasonal naive forecast
naive_pred = np.resize(
    train_data[-season_length:],
    test_length,
)

mae_baseline = mean_absolute_error(y_true, naive_pred)

naive_mase = mae_baseline / naive_train_mae

# 95% prediction interval coverage
inside = (y_true >= lower_95) & (y_true <= upper_95)

coverage_95 = np.mean(inside) * 100

# Interval diagnostics
below_lower = np.sum(y_true < lower_95)
above_upper = np.sum(y_true > upper_95)

interval_width = np.mean(upper_95 - lower_95)

forecast_bias = np.mean(y_pred - y_true)

print("\nTesting Metrics:")
print(f"MAE  : {mae:.4f}")
print(f"MAPE : {mape:.4f}%")
print(f"RMSE : {rmse:.4f}")
print(f"MASE : {mase:.4f}")

print(f"Seasonal Naive MASE: {naive_mase:.4f}")
print(f"95% Interval Coverage: {coverage_95:.2f}%")
print(f"Mean Interval Width: {interval_width:.4f}")
print(f"Forecast Bias: {forecast_bias:.4f}")
print(f"Below lower bound: {below_lower}")
print(f"Above upper bound: {above_upper}")

# --------------------------------
# 10. Visualisation
# --------------------------------
test_dates = dates[train_size:]

plt.figure(figsize=(14, 7))

# Training data
plt.plot(
    dates[:train_size],
    train_data,
    color="black",
    linewidth=1.3,
    label="Training Data",
)

# Actual test data
plt.plot(
    test_dates,
    test_data,
    color="blue",
    linewidth=1.5,
    label="Actual Test Data",
)

# Monte Carlo paths
for i in range(min(20, num_scenarios)):
    plt.plot(
        test_dates,
        scenarios[i],
        color="gold",
        alpha=0.15,
        linewidth=0.7,
        label="Sampled Paths" if i == 0 else None,
    )

# Prediction mean
plt.plot(
    test_dates,
    prediction_mean,
    color="red",
    linewidth=2,
    label="Monte Carlo Mean",
)

# 95% prediction interval
plt.fill_between(
    test_dates,
    lower_95,
    upper_95,
    color="salmon",
    alpha=0.25,
    label="95% Prediction Interval",
)

# Seasonal naive benchmark
plt.plot(
    test_dates,
    naive_pred,
    color="green",
    linestyle=":",
    alpha=0.7,
    label="Seasonal Naive",
)

# Train-test boundary
plt.axvline(
    dates[train_size],
    color="gray",
    linestyle="--",
)

plt.title(
    "Weekly CO2: Gaussian LSTM Forecast",
    fontsize=16,
)

plt.xlabel("Date")
plt.ylabel("CO2 Concentration (ppm)")
plt.legend(loc="upper left")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# # --------------------------------
# # 11. Training loss
# # --------------------------------
# plt.figure(figsize=(10, 4))
#
# plt.plot(loss_history)
#
# plt.xlabel("Epoch")
# plt.ylabel("Gaussian Negative Log-Likelihood")
# plt.title("LSTM Training Loss")
#
# plt.grid(alpha=0.3)
# plt.tight_layout()
# plt.show()
#
# # --------------------------------
# # 12. Forecast results
# # --------------------------------
# results = pd.DataFrame(
#     {
#         "Actual": test_data,
#         "Forecast_Mean": prediction_mean,
#         "Forecast_Median": prediction_median,
#         "Lower_95": lower_95,
#         "Upper_95": upper_95,
#         "Seasonal_Naive": naive_pred,
#     },
#     index=test_dates,
# )
#
# print(results.round(3))
