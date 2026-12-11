# 中文说明
# 所有框架适配器共用的标准回测结果格式。
"""Standardized backtest result format shared by all framework adapters."""

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class BacktestResult:
    # 中文说明
    # 任一回测框架的标准化结果。
    """Standardized result from any backtesting framework."""

    framework: str
    equity_curve: pd.Series  # DatetimeIndex → 投资组合净值
    trades: pd.DataFrame  # (timestamp, asset, side, quantity, price, commission)，依次表示时间戳、资产、买卖方向、数量、价格、佣金。
    positions: pd.DataFrame  # （时间戳、资产、数量、价值），也可能为空
    metrics: dict = field(default_factory=dict)

    @property
    def final_value(self) -> float:
        return float(self.equity_curve.iloc[-1])

    @property
    def total_return(self) -> float:
        return float(self.equity_curve.iloc[-1] / self.equity_curve.iloc[0] - 1)

    @property
    def n_trades(self) -> int:
        return len(self.trades)
