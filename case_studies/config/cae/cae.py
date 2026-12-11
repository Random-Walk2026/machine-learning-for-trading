# 中文说明
# 用于资产定价的条件自编码器（GKX 2021）。
#
# 架构：
# - BetaNetwork：股票特征 -> 个股因子载荷
# - FactorNetwork：管理型投资组合收益率 -> 因子收益率
# - ConditionalAutoencoder：预测收益率 = dot(betas, factors)
#
# 参考文献：Gu, Kelly, Xiu (2021)《自编码器资产定价模型》（Autoencoder Asset Pricing Models）
"""Conditional Autoencoder for Asset Pricing (GKX 2021).

Architecture:
- BetaNetwork: characteristics -> per-stock factor loadings
- FactorNetwork: managed portfolio returns -> factor returns
- ConditionalAutoencoder: predicted return = dot(betas, factors)

Reference: Gu, Kelly, Xiu (2021) "Autoencoder Asset Pricing Models"
"""

from __future__ import annotations

import torch
import torch.nn as nn


class BetaNetwork(nn.Module):
    # 中文说明
    # 将每只股票的特征映射为该股票的因子载荷。
    """Maps stock characteristics to per-stock factor loadings."""

    def __init__(self, n_characteristics: int, n_factors: int, hidden_units: tuple = (32,)):
        super().__init__()

        layers: list[nn.Module] = []
        in_features = n_characteristics

        for units in hidden_units:
            layers.append(nn.Linear(in_features, units))
            layers.append(nn.ReLU())
            in_features = units

        layers.append(nn.Linear(in_features, n_factors))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class FactorNetwork(nn.Module):
    # 中文说明
    # 将管理型投资组合收益率映射为因子收益率（线性映射，无激活函数）。
    """Maps managed portfolio returns to factor returns (linear, no activation)."""

    def __init__(self, n_instruments: int, n_factors: int):
        super().__init__()
        self.linear = nn.Linear(n_instruments, n_factors, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class ConditionalAutoencoder(nn.Module):
    # 中文说明
    # 用于资产定价的条件自编码器（GKX 架构）。
    #
    # 架构：
    # - Beta 网络：股票特征 -> ReLU -> 因子载荷（使用 L1 正则化）
    # - 因子网络：管理型投资组合 -> 因子收益率（线性映射）
    # - 输出：因子载荷与因子收益率的点积
    #
    # 参数：
    #     n_characteristics: 股票特征数量（L）
    #     n_instruments: 管理型投资组合工具数量（通常为 L+1）
    #     n_factors: 潜在因子数量（K）
    #     hidden_units: 由 BetaNetwork 各隐藏层的单元数组成的元组
    """Conditional Autoencoder for Asset Pricing (GKX Architecture).

    Architecture:
    - Beta Network: characteristics -> ReLU -> factor loadings (with L1 regularization)
    - Factor Network: managed portfolios -> factor returns (linear)
    - Output: dot product of betas and factors

    Args:
        n_characteristics: Number of stock characteristics (L)
        n_instruments: Number of managed portfolio instruments (L+1 typically)
        n_factors: Number of latent factors (K)
        hidden_units: Tuple of hidden layer sizes for BetaNetwork
    """

    def __init__(
        self,
        n_characteristics: int,
        n_instruments: int,
        n_factors: int = 6,
        hidden_units: tuple = (32,),
    ):
        super().__init__()

        self.n_factors = n_factors
        self.n_characteristics = n_characteristics
        self.n_instruments = n_instruments

        self.beta_net = BetaNetwork(n_characteristics, n_factors, hidden_units)
        self.factor_net = FactorNetwork(n_instruments, n_factors)

    def forward(self, characteristics: torch.Tensor, portfolios: torch.Tensor) -> torch.Tensor:
        # 中文说明
        # 前向传播。
        #
        # 参数：
        #     characteristics: (batch_size, n_characteristics) 个股特征
        #     portfolios: (batch_size, n_instruments) 管理型投资组合特征
        #
        # 返回值：
        #     predicted_returns: (batch_size,)
        """Forward pass.

        Args:
            characteristics: (batch_size, n_characteristics) per-stock
            portfolios: (batch_size, n_instruments) managed portfolio features

        Returns:
            predicted_returns: (batch_size,)
        """
        betas = self.beta_net(characteristics)  # (batch, n_factors)
        factors = self.factor_net(portfolios)  # (batch, n_factors)
        pred = (betas * factors).sum(dim=1)
        return pred

    def get_betas(self, characteristics: torch.Tensor) -> torch.Tensor:
        # 中文说明
        # 提取因子载荷。
        """Extract factor loadings."""
        return self.beta_net(characteristics)

    def get_factors(self, portfolios: torch.Tensor) -> torch.Tensor:
        # 中文说明
        # 提取因子收益率。
        """Extract factor returns."""
        return self.factor_net(portfolios)


def l1_regularization(model: ConditionalAutoencoder, lambda_l1: float) -> torch.Tensor:
    # 中文说明
    # 仅对 BetaNetwork 中隐藏 Dense 层的权重应用 L1 正则化。
    #
    # 这与 GKX (2021) 的做法一致，该文仅将 ``kernel_regularizer='L1'``
    # 用于*隐藏* Dense 层。我们排除偏置项（使偏置项稀疏没有实际意义），
    # 也排除最终的输出层 ``Linear(in, n_factors)``（外部正则化项
    # 不应将因子载荷压向零，其大小由自编码器
    # 自行学习）。
    """L1 regularization on BetaNetwork hidden Dense weights only.

    Matches the GKX (2021) reference, which applies ``kernel_regularizer='L1'``
    only to the *hidden* Dense layers. We exclude biases (sparsity is not
    meaningful) and the final output ``Linear(in, n_factors)`` layer (factor
    loadings should not be pushed to zero by an external regularizer — the
    autoencoder itself learns their magnitudes).
    """
    layers = [m for m in model.beta_net.network if isinstance(m, nn.Linear)]
    if len(layers) <= 1:
        # 没有隐藏层（CA0 — 直接线性投影），因此无需应用 L1 正则化。
        return torch.zeros((), device=next(model.parameters()).device)
    hidden_layers = layers[:-1]  # 排除用作最终输出层的 Linear 层
    l1 = sum(layer.weight.abs().sum() for layer in hidden_layers)
    return lambda_l1 * l1
