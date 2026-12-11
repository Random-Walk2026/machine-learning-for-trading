# 中文说明
# PatchTST：用于时间序列的分块方法与通道独立的 Transformer。
#
# 源自 Nie, Nguyen, Sinthong, Kalagnanam (2023) 的论文 *一条时间序列抵得上 64 个词：使用 Transformer 进行长期预测（A Time Series is Worth 64
# Words: Long-term Forecasting with Transformers）*，发表于 ICLR 2023。
#
# 论文中的 PatchTST 有两项结构特征，使其区别于
# “用 Transformer 将输入切分为词元”的朴素基线模型：
#
# 1. **各通道独立分块。** 每个特征通道都被视为一条单变量序列，
#    各通道使用同一组 Transformer 权重进行处理。
#    编码器内部不混合不同通道的信息。为完全保留这一设计，
#    本文件直接调用论文作者代码库中的
#    ``PatchTST_backbone``。
# 2. **RevIN（可逆实例归一化）。** 在输入主干网络前，按样本、按通道计算统计量，
#    用这些统计量进行归一化，并在主干网络输出后用它们还原尺度，
#    从而增强模型对分布偏移的鲁棒性。项目引入的主干网络在
#    ``revin=True`` 时启用这一机制。
#
# 此外，论文使用**重叠分块**（stride < patch_len），
# 并使用**展平 + 线性层**作为预测头，而非采用全局平均池化。
#
# 主干网络之上的适配层：
# - 主干网络返回 ``(batch, n_vars, target_window)``。对于横截面
#   标量回归，我们设置 ``target_window=1``，然后通过
#   ``Linear(n_vars -> 1)`` 将各通道的输出投影为单个标量。
#
# 参考实现来自 https://github.com/yuqinie98/PatchTST
# （MIT 许可证），已纳入 ``_reference/``，并调整了导入路径。RevIN
# 引自 https://github.com/ts-kim/RevIN（MIT 许可证）。
#
# 为工厂保留的接口：
#   PatchTST(n_features: int, lookback: int, patch_size: int = 16, ...)
#   forward(x: (batch, seq_len, n_features)) -> (batch,)
"""PatchTST: patching + channel-independent Transformer for time series.

From Nie, Nguyen, Sinthong, Kalagnanam (2023), *A Time Series is Worth 64
Words: Long-term Forecasting with Transformers*, ICLR 2023.

Two structural properties distinguish the paper's PatchTST from naive
"tokenize-the-input-with-a-Transformer" baselines:

1. **Channel-independent patching.** Each feature channel is treated as its
   own univariate sequence and passed through the same shared Transformer
   weights. There is no cross-channel mixing inside the encoder. This file
   delegates to ``PatchTST_backbone`` from the authors' repo to preserve
   this exactly.
2. **RevIN (Reversible Instance Normalization).** Per-sample per-channel
   statistics are removed before the backbone and re-added after, making
   the model robust to distribution shift. The vendored backbone wires
   this up when ``revin=True``.

Additionally, the paper uses **overlapping patches** (stride < patch_len)
and a **flatten + linear** prediction head rather than global mean pooling.

Adapter layer on top of the backbone:
- The backbone returns ``(batch, n_vars, target_window)``. For cross-sectional
  scalar regression we set ``target_window=1`` and then project the per-channel
  outputs to a single scalar via ``Linear(n_vars -> 1)``.

Reference implementation vendored from https://github.com/yuqinie98/PatchTST
(MIT License) into ``_reference/`` with import paths adjusted. RevIN is
vendored from https://github.com/ts-kim/RevIN (MIT License).

Interface preserved for the factory:
  PatchTST(n_features: int, lookback: int, patch_size: int = 16, ...)
  forward(x: (batch, seq_len, n_features)) -> (batch,)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from case_studies.config.patchtst._reference import PatchTST_backbone


class PatchTST(nn.Module):
    # 中文说明
    # PatchTST 通道独立回归模型。
    #
    # 封装论文作者的 ``PatchTST_backbone``，并接上标量回归头。
    # 默认启用 RevIN，使用重叠分块，步长为 stride=patch_size/2。
    """PatchTST channel-independent regressor.

    Wraps the paper authors' ``PatchTST_backbone`` with a scalar regression
    head. RevIN on by default; overlapping patches with stride=patch_size/2.
    """

    def __init__(
        self,
        n_features: int,
        lookback: int,
        patch_size: int = 16,
        stride: int | None = None,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int | None = None,
        dropout: float = 0.1,
        attn_dropout: float = 0.0,
        revin: bool = True,
        affine: bool = True,
        subtract_last: bool = False,
        padding_patch: str = "end",
    ):
        super().__init__()

        if stride is None:
            stride = max(1, patch_size // 2)
        if d_ff is None:
            d_ff = d_model * 4

        self.backbone = PatchTST_backbone(
            c_in=n_features,
            context_window=lookback,
            target_window=1,
            patch_len=patch_size,
            stride=stride,
            n_layers=n_layers,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            attn_dropout=attn_dropout,
            dropout=dropout,
            revin=revin,
            affine=affine,
            subtract_last=subtract_last,
            padding_patch=padding_patch,
            head_type="flatten",
            individual=False,
        )
        self.head = nn.Linear(n_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, n_features) → 主干网络所需的形状为 (batch, n_vars, seq_len)
        z = x.permute(0, 2, 1)
        # 主干网络输出形状：(batch, n_vars, target_window=1)
        z = self.backbone(z)
        # 移除 target_window 维度，并将各通道的输出投影为标量
        z = z.squeeze(-1)  # (batch, n_vars)
        return self.head(z).squeeze(-1)
