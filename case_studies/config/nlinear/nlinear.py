# 中文说明
# NLinear：用于时间序列回归的归一化线性基线模型。
#
# 模型出自 Zeng et al. (2023) 在 AAAI 2023 发表的论文 *Transformer 对时间序列预测有效吗？（Are Transformers Effective for Time Series
# Forecasting?）*。“N”按字面意思指归一化：先减去最后一个观测值，
# 再对每个通道沿时间轴应用线性映射，然后**把最后一个观测值
# 加回来**。如果省略加回这一步，模型就不是 NLinear，
# 而只是一个采用 dropout 正则化的线性回归模型。
#
# 本文件基于论文作者在以下地址提供的参考实现：
# https://github.com/cure-lab/LTSF-Linear（Apache 2.0），仅作了少量调整：
#
# - 论文中的 `forward` 在预测时返回 `(batch, pred_len, channels)`。
#   对于横截面标量回归，我们设置 `pred_len=1`，并添加一个
#   `Linear(channels -> 1)` 投影头，将各通道的输出合成为一个标量。
# - 保留了作者的 `individual` 标志，用于选择各通道独立使用权重还是共享权重，
#   默认值为 False（共享权重，即论文重点介绍的模型变体）。
# - 在回归头之前执行反归一化（`x + seq_last`），
#   使回归头在与真实目标值相同的尺度上进行运算。
#
# 为工厂函数保留的接口：
#   NLinear(lookback: int, n_features: int, dropout: float = 0.1)
#   forward(x: (batch, seq_len, n_features)) -> (batch,)
"""NLinear: Normalization-Linear baseline for time-series regression.

From Zeng et al. (2023), *Are Transformers Effective for Time Series
Forecasting?*, AAAI 2023. The "N" is literal: subtract the last observation,
apply a linear map over the time axis per channel, then **add the last
observation back**. Without the add-back, the model is not NLinear — just
a dropout-regularized linear regressor.

This file is the authors' reference implementation from
https://github.com/cure-lab/LTSF-Linear (Apache 2.0), adapted minimally:

- The paper's `forward` returns `(batch, pred_len, channels)` for forecasting.
  For cross-sectional scalar regression we set `pred_len=1` and add a single
  `Linear(channels -> 1)` projection head to collapse channels into a scalar.
- The authors' `individual` flag (per-channel weights vs shared) is preserved
  and defaults to False (shared weights — the paper's headline variant).
- Denormalization (`x + seq_last`) is applied BEFORE the regression head so
  the head operates on the same scale as the ground-truth target.

Interface preserved for the factory:
  NLinear(lookback: int, n_features: int, dropout: float = 0.1)
  forward(x: (batch, seq_len, n_features)) -> (batch,)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class NLinear(nn.Module):
    # 中文说明
    # 归一化线性基线模型（Zeng et al. 2023）。
    #
    # 逐通道处理：减去最后一个值，应用 Linear(seq_len -> 1)（各通道独立使用
    # 或共享权重），再加回最后一个值，最后通过 Linear(n_features
    # -> 1) 将各通道的输出投影为一个标量。
    """Normalization-Linear baseline (Zeng et al. 2023).

    Channel-wise: subtract last value, Linear(seq_len -> 1) per channel (or
    shared), add last value back, then project to scalar via Linear(n_features
    -> 1).
    """

    def __init__(
        self,
        lookback: int,
        n_features: int,
        dropout: float = 0.1,
        pred_len: int = 1,
        individual: bool = False,
    ):
        super().__init__()
        self.seq_len = lookback
        self.pred_len = pred_len
        self.channels = n_features
        self.individual = individual

        if individual:
            self.Linear = nn.ModuleList()
            for _ in range(n_features):
                self.Linear.append(nn.Linear(lookback, pred_len))
        else:
            self.Linear = nn.Linear(lookback, pred_len)

        self.dropout = nn.Dropout(dropout)
        # 标量回归头：(pred_len * n_features) -> 1。
        # 当 pred_len=1 时，这一步简化为对各通道的输出进行线性聚合。
        self.head = nn.Linear(pred_len * n_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, channels) —— 与论文的维度顺序一致。
        seq_last = x[:, -1:, :].detach()
        x = x - seq_last

        if self.individual:
            output = torch.zeros(
                x.size(0), self.pred_len, x.size(2), dtype=x.dtype, device=x.device
            )
            for i in range(self.channels):
                output[:, :, i] = self.Linear[i](x[:, :, i])
            x = output
        else:
            # 调整维度顺序，使 Linear 对每个通道沿时间轴进行映射
            x = self.Linear(x.permute(0, 2, 1)).permute(0, 2, 1)

        # 执行反归一化 —— 这一步对应 NLinear 中的“N”。
        x = x + seq_last  # (batch, pred_len, channels)

        # 标量回归头。
        x = self.dropout(x.reshape(x.size(0), -1))
        return self.head(x).squeeze(-1)
