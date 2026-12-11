# 中文说明
# 用于端到端资产配置的 DeePM 式深度组合管理。
#
# 本包实现了以下研究的关键组成部分：
# - Zhang、Zohren 和 Roberts（2020）：可微夏普比率优化
# - Wood、Roberts 和 Zohren（2026）：对市场状态变化稳健的 DeePM 组合管理
#
# 主要模块：
# - configs：特征、模型和训练的 dataclass 配置
# - features：从价格构造特征面板，包括波动率归一化收益、MACD 和 z 分数
# - graph：构建宏观图先验，用邻接矩阵对注意力加掩码
# - dataset：训练与推断用的滑动窗口 PyTorch 数据集
# - losses：可微夏普比率与 SoftMin 稳健目标
# - model：完整的 DeePM 策略网络，包括 FiLM、V-VSN、LSTM 和横截面注意力
# - train：支持提前停止的训练循环
# - inference：用于回测的滚动窗口推断
"""DeePM-style deep portfolio management for end-to-end allocation.

This package implements the key components from:
- Zhang, Zohren & Roberts (2020): Differentiable Sharpe ratio optimization
- Wood, Roberts & Zohren (2026): DeePM regime-robust portfolio management

Components:
- configs: Dataclass configurations for features, model, and training
- features: Price → feature panel engineering (vol-normalized returns, MACD, z-scores)
- graph: Macro graph prior construction (adjacency-masked attention)
- dataset: Windowed PyTorch datasets for training and inference
- losses: Differentiable Sharpe ratio and SoftMin robust objective
- model: Full DeePM policy network (FiLM, V-VSN, LSTM, cross-sectional attention)
- train: Training loop with early stopping
- inference: Rolling-window inference for backtesting
"""

from __future__ import annotations

from . import configs, dataset, features, graph, inference, losses, model, train, utils

__all__ = [
    "configs",
    "dataset",
    "features",
    "graph",
    "inference",
    "losses",
    "model",
    "train",
    "utils",
]
