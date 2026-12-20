"""Prepare lagged inputs and targets for DeepAR."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch


def get_raw_data():
    import pyreadr

    path = Path(__file__).resolve().parent.parent / "data" / "carparts.rda"
    result = pyreadr.read_r(str(path))
    df = next(iter(result.values()))
    # 筛选至少有 10 个月正需求，且前 15 个月和后 15 个月都有正需求的产品。
    df = df.loc[:, (df > 0).sum() >= 10]
    df = df.loc[:, (df.iloc[:15] > 0).any() & (df.iloc[-15:] > 0).any()]
    df.index = pd.period_range("1998-01", periods=len(df), freq="M")
    return df


def create_sequence(raw_data, train_length, encoder_length, decoder_length):
    """Return training windows and one held-out forecast window per item.

    Each input row contains the previous demand, followed by covariates for
    the target month. Test decoder lags after the first step are placeholders;
    prediction must replace them with generated samples.
    """
    month_num, item_num = raw_data.shape
    if encoder_length < 2 or decoder_length < 1:
        raise ValueError("encoder_length must be >= 2 and decoder_length must be >= 1")
    if train_length < encoder_length + decoder_length:
        raise ValueError("training data must fit an encoder and decoder window")
    if train_length + decoder_length > month_num or item_num == 0:
        raise ValueError("not enough observations for the requested forecast horizon")
    if not isinstance(raw_data.index, (pd.PeriodIndex, pd.DatetimeIndex)):
        raise ValueError("raw_data must have a monthly PeriodIndex or DatetimeIndex")

    values = raw_data.to_numpy(dtype=np.float32)
    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or not np.equal(values, np.floor(values)).all()
    ):
        raise ValueError(
            "negative-binomial demand must contain finite nonnegative integers"
        )

    months = torch.tensor(raw_data.index.month.to_numpy(), dtype=torch.float32)
    # ages 从 0 开始，除以 month_num - 1 后缩放到 [0, 1] 区间。
    ages = torch.arange(month_num, dtype=torch.float32) / max(month_num - 1, 1)
    # 用正弦和余弦表示月份的周期性。
    covariates = torch.stack(
        (
            ages,
            torch.sin(2 * torch.pi * months / 12),
            torch.cos(2 * torch.pi * months / 12),
        ),
        dim=1,
    )
    x_train, y_train, v_train, emb_train = [], [], [], []
    x_test, y_test, v_test, emb_test = [], [], [], []
    for item in range(item_num):
        series = torch.from_numpy(values[:, item].copy())
        for start in range(train_length - encoder_length - decoder_length + 1):
            end = start + encoder_length + decoder_length
            # 缩放值只由编码窗口的历史需求计算，避免使用未来信息。
            scale = 1 + series[start : start + encoder_length].mean()
            # 输入使用上一期缩放后的需求；y 保留原始整数，参与负二项分布的似然计算。
            x_train.append(
                torch.cat(
                    (
                        (series[start : end - 1] / scale).unsqueeze(-1),
                        covariates[start + 1 : end],
                    ),
                    dim=1,
                )
            )
            y_train.append(series[start + 1 : end].unsqueeze(-1))
            v_train.append(scale.reshape(1, 1))
            emb_train.append(item)

        start = train_length - encoder_length
        end = train_length + decoder_length
        scale = 1 + series[start:train_length].mean()
        # 预测窗口中未知需求先占位，后续由各条预测轨迹的采样值替换。
        lags = torch.zeros(encoder_length + decoder_length - 1)
        lags[:encoder_length] = series[start:train_length] / scale
        x_test.append(
            torch.cat((lags.unsqueeze(-1), covariates[start + 1 : end]), dim=1)
        )
        y_test.append(series[train_length:end].unsqueeze(-1))
        v_test.append(scale.reshape(1, 1))
        emb_test.append(item)

    return (
        # If each tensor has shape (m, n) and there are k tensors to stack,
        # the resulting shape is (k, m, n) for dim=0, (m, k, n) for dim=1,
        # and (m, n, k) for dim=2. More generally,
        # dim=d inserts a new dimension at position d, whose size is k.
        torch.stack(x_train),
        torch.stack(x_test),
        torch.stack(y_train),
        torch.stack(y_test),
        torch.stack(v_train),
        torch.stack(v_test),
        # embedding 的索引使用 torch.long，具体 embedding 在模型的 forward 中计算。
        torch.tensor(emb_train, dtype=torch.long),
        torch.tensor(emb_test, dtype=torch.long),
    )
