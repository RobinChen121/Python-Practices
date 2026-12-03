"""Train DeepAR and generate autoregressive probabilistic forecasts."""

import argparse  # 用于命令行选项、参数和子命令的解析器
import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from data_cleaning import create_sequence, get_raw_data
from deep_ar_class import DeepARLSTM


def train_model(model, loader, max_epochs=1000, patience=10, learning_rate=0.001):
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_loss = float("inf")
    best_state = None
    counter = 0
    model.train()
    for epoch in range(max_epochs):
        total_loss, total_values = 0.0, 0
        for x, y, v, emb in loader:
            optimizer.zero_grad()
            dist, _ = model(x, v, emb)
            # 极大似然：对所有样本和时间步的负对数似然取平均。
            loss = -dist.log_prob(y).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch + 1}")
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * y.numel()
            total_values += y.numel()
        epoch_loss = total_loss / total_values
        # early stopping：连续 patience 个 epoch 没有刷新最低训练损失则停止。
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_state = copy.deepcopy(model.state_dict())
            counter = 0
        else:
            counter += 1
        if (epoch + 1) % 100 == 0 or counter >= patience or epoch + 1 == max_epochs:
            print(f"Epoch {epoch + 1}/{max_epochs}, train loss: {epoch_loss:.6f}")
        if counter >= patience:
            break
    if best_state is None:
        raise ValueError(
            "max_epochs must be positive and the training loader must not be empty"
        )
    model.load_state_dict(best_state)
    return best_loss


@torch.no_grad()
def predict(model, loader, encoder_length, decoder_length, num_scenarios):
    """Return samples with shape [items, scenarios, forecast horizon]."""
    if num_scenarios < 1 or encoder_length < 2 or decoder_length < 1:
        raise ValueError("invalid number of scenarios or sequence length")
    model.eval()
    predictions = []
    for x, _, v, emb in loader:
        if x.size(1) != encoder_length + decoder_length - 1:
            raise ValueError(
                "test input length does not match encoder and decoder lengths"
            )
        # 先用历史输入初始化状态，再为每个样本场景复制一份状态。
        _, (h, c) = model(x[:, : encoder_length - 1], v, emb)
        h = h.repeat_interleave(num_scenarios, dim=1)
        c = c.repeat_interleave(num_scenarios, dim=1)
        scale = v.repeat_interleave(num_scenarios, dim=0)
        item = emb.repeat_interleave(num_scenarios, dim=0)
        future = x[:, encoder_length - 1 :].repeat_interleave(num_scenarios, dim=0)
        previous = future[:, :1, :1]
        samples = []
        for step in range(decoder_length):
            step_input = torch.cat((previous, future[:, step : step + 1, 1:]), dim=-1)
            dist, (h, c) = model(step_input, scale, item, h, c)
            sample = dist.sample()
            samples.append(sample[:, 0, 0])
            # 将当前场景的采样值缩放后作为下一时间步的输入。
            previous = sample / scale
        predictions.append(
            torch.stack(samples, dim=-1).reshape(
                x.size(0), num_scenarios, decoder_length
            )
        )
    if not predictions:
        raise ValueError("test loader must not be empty")
    return torch.cat(predictions, dim=0)


def save_forecasts(raw_data, samples, train_length, output_dir, plot_item=0):
    """Save forecasts for all items and a forecast plot for one item."""
    if not 0 <= plot_item < raw_data.shape[1]:
        raise ValueError("plot_item must be a valid zero-based item index")
    samples = samples.detach().cpu().numpy()
    mean = samples.mean(axis=1)
    lower, median, upper = np.quantile(samples, [0.1, 0.5, 0.9], axis=1)
    horizon = samples.shape[2]
    dates = raw_data.index[train_length : train_length + horizon]
    actual = raw_data.iloc[train_length : train_length + horizon].to_numpy().T
    frame = pd.DataFrame(
        {
            "item": np.repeat(raw_data.columns.to_numpy(), horizon),
            "month": np.tile(dates.astype(str), len(raw_data.columns)),
            "actual": actual.ravel(),
            "mean": mean.ravel(),
            "median": median.ravel(),
            "p10": lower.ravel(),
            "p90": upper.ravel(),
        }
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "forecast.csv", index=False)
    history_start = max(0, train_length - 24)
    history_dates = raw_data.index[history_start:train_length]
    if isinstance(history_dates, pd.PeriodIndex):
        history_dates = history_dates.to_timestamp()
        dates = dates.to_timestamp()
    forecast_dates = dates
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(
        history_dates,
        raw_data.iloc[history_start:train_length, plot_item],
        label="History",
    )
    ax.plot(forecast_dates, actual[plot_item], marker="o", label="Actual")
    ax.plot(forecast_dates, mean[plot_item], marker="o", label="Forecast mean")
    ax.fill_between(
        forecast_dates,
        lower[plot_item],
        upper[plot_item],
        alpha=0.2,
        label="80% prediction interval",
    )
    ax.set(
        title=f"DeepAR forecast: {raw_data.columns[plot_item]}",
        xlabel="Month",
        ylabel="Demand",
    )
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_dir / "forecast.png", dpi=150)
    plt.close(fig)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--scenarios", type=int, default=100)
    parser.add_argument(
        "--plot-item", type=int, default=0, help="zero-based product index"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parent / "output"
    )
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.scenarios) < 1:
        parser.error("--epochs, --patience and --scenarios must be positive")

    torch.manual_seed(args.seed)
    encoder_length, decoder_length, train_length = 8, 8, 43
    raw_data = get_raw_data()
    if not 0 <= args.plot_item < raw_data.shape[1]:
        parser.error("--plot-item must be a valid zero-based product index")
    x_train, x_test, y_train, y_test, v_train, v_test, emb_train, emb_test = (
        create_sequence(raw_data, train_length, encoder_length, decoder_length)
    )
    train_dataset = TensorDataset(x_train, y_train, v_train, emb_train)
    test_dataset = TensorDataset(x_test, y_test, v_test, emb_test)
    # 训练集按缩放值加权、有放回地抽样；测试集不加权抽样。
    sampler = WeightedRandomSampler(
        v_train[:, 0, 0], len(train_dataset), replacement=True
    )
    train_loader = DataLoader(train_dataset, batch_size=64, sampler=sampler)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    model = DeepARLSTM(x_train.shape[-1] + 1, 1, 40, 3, raw_data.shape[1], 1)
    with torch.no_grad():
        for name, param in model.lstm.named_parameters():
            if "bias_ih" in name:
                # LSTM 的四个门依次为输入、遗忘、候选、输出；将遗忘门偏置初始化为 1。
                param[param.size(0) // 4 : param.size(0) // 2].fill_(1.0)
    train_model(model, train_loader, args.epochs, args.patience)
    samples = predict(
        model, test_loader, encoder_length, decoder_length, args.scenarios
    )
    frame = save_forecasts(
        raw_data, samples, train_length, args.output_dir, args.plot_item
    )
    mae = np.mean(np.abs(frame["actual"] - frame["mean"]))
    print(f"Forecast MAE: {mae:.4f}; saved results to {args.output_dir}")


if __name__ == "__main__":
    main()
