"""
Python version: 3.13
Author: Zhen Chen, chen.zhen5526@gmail.com
Date: 2026/11/23 15:26
Description: 
    Quantile Regression with LSTM for Weekly CO2 forecasting.
    Uses Pinball Loss to learn conditional quantiles.
    Monte Carlo simulation generates future paths
    through inverse-CDF interpolation.

    An optional annual growth baseline is included.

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

epochs = 300
seq_length = 52
season_length = 52
train_ratio = 0.8

hidden_size = 32
num_layers = 1
batch_size = 32
learning_rate = 0.001

num_scenarios = 1000

# Whether to include average annual growth
use_annual_growth = True

device = torch.device("cpu")

# Quantile levels in ascending order
quantiles = np.array(
    [
        0.01, 0.025, 0.05, 0.10, 0.25,
        0.50,
        0.75, 0.90, 0.95, 0.975, 0.99,
    ],
    dtype=np.float32,
)

num_quantiles = len(quantiles)

quantile_levels = torch.tensor(
    quantiles,
    dtype=torch.float32,
    device=device,
)

# --------------------------------
# 2. Load Weekly CO2 data
# --------------------------------
df = co2.load_pandas().data

df = (
    df["co2"]
    .resample("W-SAT")
    .mean()
    .ffill()
    .dropna()
)

data = df.to_numpy(dtype=np.float32)
dates = df.index

train_size = int(len(data) * train_ratio)

train_data = data[:train_size]
test_data = data[train_size:]

print(f"Total observations: {len(data)}")
print(f"Training observations: {len(train_data)}")
print(f"Testing observations: {len(test_data)}")

# Fit scaler on training data only
scaler = StandardScaler()

train_scaled = scaler.fit_transform(
    train_data.reshape(-1, 1)
).flatten()

# Calculate average annual growth (scaled units)
annual_growth = np.mean(
    train_scaled[season_length:]
    - train_scaled[:-season_length]
)

if not use_annual_growth:
    annual_growth = 0.0

print(f"Annual growth (scaled): {annual_growth:.4f}")


# --------------------------------
# 3. Create training sequences
# --------------------------------
def create_sequences(data, seq_length):
    X, y = [], []

    for i in range(len(data) - seq_length):
        X.append(data[i: i + seq_length])
        y.append(data[i + seq_length])

    X = torch.tensor(
        np.array(X), dtype=torch.float32
    ).unsqueeze(-1)

    y = torch.tensor(
        np.array(y), dtype=torch.float32
    ).unsqueeze(-1)

    return X, y


X_train, y_train = create_sequences(
    train_scaled, seq_length
)

generator = torch.Generator()
generator.manual_seed(seed)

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
    def __init__(
            self,
            hidden_size,
            num_layers,
            num_quantiles,
            annual_growth,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )

        # Predict the lowest quantile
        self.base_layer = nn.Linear(hidden_size, 1)

        # Predict positive increments
        self.increment_layer = nn.Linear(
            hidden_size,
            num_quantiles - 1,
        )

        # Fixed non-trainable annual growth
        self.register_buffer(
            "annual_growth",
            torch.tensor(
                annual_growth,
                dtype=torch.float32,
            ),
        )

    def forward(self, x):
        out, _ = self.lstm(x)

        h = out[:, -1, :]

        # Same week last year
        seasonal_value = x[:, -season_length, 0:1]

        # Lowest quantile with annual growth baseline
        q_base = (
                self.base_layer(h)
                + seasonal_value
            # + self.annual_growth
        )

        # Strictly positive quantile increments
        increments = F.softplus(
            self.increment_layer(h)
        )

        # Construct ordered quantiles
        q_remaining = q_base + torch.cumsum(
            increments,
            dim=1,
        )

        q_pred = torch.cat(
            [q_base, q_remaining],
            dim=1,
        )

        return q_pred


model = QuantileLSTM(
    hidden_size,
    num_layers,
    num_quantiles,
    annual_growth,
).to(device)


# --------------------------------
# 5. Pinball Loss
# --------------------------------
def pinball_loss(y, q_pred, quantile_levels):
    # y: [batch_size, 1]
    # q_pred: [batch_size, num_quantiles]

    errors = y - q_pred

    loss = torch.maximum(
        quantile_levels * errors,
        (quantile_levels - 1) * errors,
    )

    return loss.mean()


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

        q_pred = model(X_batch)

        loss = pinball_loss(
            y_batch,
            q_pred,
            quantile_levels,
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(X_batch)

    epoch_loss = total_loss / len(X_train)
    loss_history.append(epoch_loss)

    if (epoch + 1) % 50 == 0:
        print(
            f"Epoch {epoch + 1:3d} | "
            f"Pinball Loss: {epoch_loss:.4f}"
        )


# --------------------------------
# 7. Inverse-CDF sampling
# --------------------------------
def sample_from_quantiles(
        q_pred,
        quantile_levels,
        generator,
):
    """
    Generate samples using linear interpolation
    between predicted conditional quantiles.

    q_pred:
        [num_scenarios, num_quantiles]

    Return:
        [num_scenarios, 1]
    """

    batch_size = q_pred.shape[0]

    # Generate uniform random probabilities
    u = torch.rand(
        (batch_size, 1),
        generator=generator,
        device=q_pred.device,
    )

    # Clip probabilities to the estimated range
    u = u.clamp(
        min=quantile_levels[0].item(),
        max=quantile_levels[-1].item(),
    )

    # Find neighboring quantile indices
    upper_idx = torch.searchsorted(
        quantile_levels.contiguous(),
        u.squeeze(-1).contiguous(),
    )

    upper_idx = upper_idx.clamp(
        min=1,
        max=len(quantile_levels) - 1,
    )

    lower_idx = upper_idx - 1

    lower_idx = lower_idx.unsqueeze(1)
    upper_idx = upper_idx.unsqueeze(1)

    # Extract predicted quantile values
    q_lower = q_pred.gather(1, lower_idx)
    q_upper = q_pred.gather(1, upper_idx)

    # Extract corresponding probability levels
    p_lower = quantile_levels[lower_idx]
    p_upper = quantile_levels[upper_idx]

    # Linear interpolation weights
    weight = (
            (u - p_lower)
            / (p_upper - p_lower)
    )

    # Simulated next observation
    sampled_y = q_lower + weight * (
            q_upper - q_lower
    )

    return sampled_y


# --------------------------------
# 8. Monte Carlo forecasting
# --------------------------------
model.eval()

test_length = len(test_data)

# Last 52 weeks of training data
initial_window = torch.tensor(
    train_scaled[-seq_length:],
    dtype=torch.float32,
    device=device,
).reshape(1, seq_length, 1)

# Replicate initial window
windows = initial_window.repeat(
    num_scenarios, 1, 1
)

# Separate generator for forecasting
forecast_generator = torch.Generator()
forecast_generator.manual_seed(seed + 1)

scenarios_scaled = []

with torch.inference_mode():
    for t in range(test_length):
        # Estimate conditional quantiles
        q_pred = model(windows)

        # Sample next observation
        sampled_y = sample_from_quantiles(
            q_pred,
            quantile_levels,
            forecast_generator,
        )

        scenarios_scaled.append(
            sampled_y.squeeze(-1).cpu().numpy()
        )

        # Update each scenario's window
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
scenarios = scaler.inverse_transform(
    scenarios_scaled.reshape(-1, 1)
).reshape(num_scenarios, test_length)

# --------------------------------
# 9. Forecast distribution summary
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
# 10. Evaluation
# --------------------------------
y_true = test_data
y_pred = prediction_mean

mae = mean_absolute_error(
    y_true, y_pred
)

mape = (
        mean_absolute_percentage_error(
            y_true, y_pred
        ) * 100
)

rmse = root_mean_squared_error(
    y_true, y_pred
)

# Seasonal naive denominator
naive_train_mae = np.mean(
    np.abs(
        train_data[season_length:]
        - train_data[:-season_length]
    )
)

mase = mae / naive_train_mae

# Seasonal naive forecast
naive_pred = np.resize(
    train_data[-season_length:],
    test_length,
)

mae_baseline = mean_absolute_error(
    test_data, naive_pred
)

naive_mase = mae_baseline / naive_train_mae

# 95% prediction interval coverage
inside = (
        (y_true >= lower_95)
        & (y_true <= upper_95)
)

coverage_95 = np.mean(inside) * 100

# Interval diagnostics
below_lower = np.sum(
    y_true < lower_95
)

above_upper = np.sum(
    y_true > upper_95
)

interval_width = np.mean(
    upper_95 - lower_95
)

forecast_bias = np.mean(
    y_pred - y_true
)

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
# 11. Visualisation
# --------------------------------
test_dates = dates[train_size:]

plt.figure(figsize=(14, 7))

# Training data
plt.plot(
    dates[:train_size],
    train_data,
    color="black",
    linewidth=1.2,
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

# Monte Carlo simulated paths
for i in range(min(20, num_scenarios)):
    plt.plot(
        test_dates,
        scenarios[i],
        color="gold",
        alpha=0.15,
        linewidth=0.7,
        label="Sampled Paths" if i == 0 else None,
    )

# Forecast mean
plt.plot(
    test_dates,
    prediction_mean,
    color="red",
    linewidth=2,
    label="Monte Carlo Mean",
)

# Forecast median
plt.plot(
    test_dates,
    prediction_median,
    color="green",
    linestyle="--",
    linewidth=1.5,
    label="Monte Carlo Median",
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

# Train-test boundary
plt.axvline(
    dates[train_size],
    color="gray",
    linestyle="--",
)

plt.title(
    "Weekly CO2: LSTM Quantile Regression Forecast",
    fontsize=16,
)

plt.xlabel("Date")
plt.ylabel("CO2 Concentration (ppm)")
plt.legend(loc="upper left")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# --------------------------------
# 12. Training loss
# --------------------------------
plt.figure(figsize=(10, 4))

plt.plot(loss_history)

plt.xlabel("Epoch")
plt.ylabel("Pinball Loss")
plt.title("Quantile LSTM Training Loss")

plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# --------------------------------
# 13. Forecast results
# --------------------------------
results = pd.DataFrame(
    {
        "Actual": test_data,
        "Forecast_Mean": prediction_mean,
        "Forecast_Median": prediction_median,
        "Lower_95": lower_95,
        "Upper_95": upper_95,
        "Seasonal_Naive": naive_pred,
    },
    index=test_dates,
)

# print(results.round(3))
