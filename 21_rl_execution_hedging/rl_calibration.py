# rl_calibration.py - 用真实数据为强化学习环境校准市场参数
# 中文说明
# 强化学习环境的市场校准模块
#
# 本模块用真实市场数据拟合金融模型，得到校准后的
# 模拟参数。强化学习环境应使用这些参数，
# 避免使用随意设定的数值。
#
# 支持的模型：
# - GARCH(1,1)：刻画波动率聚集现象（在股票和加密货币市场中最常用）
# - 市场状态切换：用马尔可夫模型识别买卖价差和市场深度所处的状态
#
# 数据来源：本书案例研究中使用的真实加密货币小时数据。
#
# 用法：
#     from rl_calibration import CryptoMarketCalibrator
#
#     calibrator = CryptoMarketCalibrator()
#     params = calibrator.get_execution_env_params()
#
#     # 在环境中使用：
#     env = ExecutionEnv(**params)
"""
Market Calibration Module for RL Environments

This module fits financial models to REAL market data to produce calibrated
parameters for simulation. RL environments should use these parameters
instead of arbitrary magic numbers.

Models supported:
- GARCH(1,1): Volatility clustering (most common for equities/crypto)
- Regime switching: Markov regime detection for spreads/depth

Data source: Uses actual crypto hourly data from the book's case studies.

Usage:
    from rl_calibration import CryptoMarketCalibrator

    calibrator = CryptoMarketCalibrator()
    params = calibrator.get_execution_env_params()

    # Use in environment:
    env = ExecutionEnv(**params)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import polars as pl

# ML4T 配置
from data import load_crypto_perps


@dataclass
class GARCHParams:
    # 中文说明
    # 用数据拟合得到的 GARCH(1,1) 参数。
    """GARCH(1,1) parameters fitted to data."""

    omega: float  # 常数项
    alpha: float  # ARCH 项（对冲击的反应）
    beta: float  # GARCH 项（持续性）
    mu: float  # 平均收益率
    unconditional_vol: float  # 长期波动率

    @property
    def persistence(self) -> float:
        # 中文说明
        # Alpha + beta（满足平稳性要求时应 < 1）。
        """Alpha + beta (should be < 1 for stationarity)."""
        return self.alpha + self.beta


@dataclass
class RegimeParams:
    # 中文说明
    # 用数据拟合得到的市场状态切换参数。
    """Regime switching parameters fitted to data."""

    n_regimes: int
    transition_matrix: np.ndarray  # P(regime_t+1 | regime_t)
    regime_means: dict[str, np.ndarray]  # 各市场状态下的均值
    regime_stds: dict[str, np.ndarray]  # 各市场状态下的标准差


@dataclass
class ExecutionEnvParams:
    # 中文说明
    # ExecutionEnv 的校准参数。
    """Calibrated parameters for ExecutionEnv."""

    # GARCH 波动率模型
    garch: GARCHParams

    # 随市场状态变化的市场微观结构
    regimes: RegimeParams

    # 买卖价差参数（以价差占价格的比例表示）
    spread_normal: float
    spread_stressed: float

    # 市场深度参数（以基础资产为单位）
    depth_normal: float
    depth_stressed: float

    # 市场冲击参数
    permanent_impact: float
    temporary_impact: float


class CryptoMarketCalibrator:
    # 中文说明
    # 用真实加密货币数据校准市场模拟参数。
    #
    # 该类加载真实的加密货币小时数据并拟合模型，
    # 为强化学习训练提供符合市场实际的模拟参数。
    #
    # 参数
    # ----------
    # symbol : str, default="BTCUSDT"
    #     用于校准的加密货币交易对代码
    #
    # 示例
    # -------
    # >>> calibrator = CryptoMarketCalibrator("BTCUSDT")
    # >>> params = calibrator.get_execution_env_params()
    # >>> print(f"GARCH alpha: {params.garch.alpha:.4f}")
    # >>> print(f"GARCH beta: {params.garch.beta:.4f}")
    # >>> print(f"无条件波动率: {params.garch.unconditional_vol:.4f}")
    """Calibrate market simulation parameters from real crypto data.

    This class loads actual crypto hourly data and fits models to produce
    realistic simulation parameters for RL training.

    Parameters
    ----------
    symbol : str, default="BTCUSDT"
        Crypto symbol to calibrate from

    Example
    -------
    >>> calibrator = CryptoMarketCalibrator("BTCUSDT")
    >>> params = calibrator.get_execution_env_params()
    >>> print(f"GARCH alpha: {params.garch.alpha:.4f}")
    >>> print(f"GARCH beta: {params.garch.beta:.4f}")
    >>> print(f"Unconditional vol: {params.garch.unconditional_vol:.4f}")
    """

    def __init__(
        self,
        symbol: str = "BTCUSDT",
    ):
        self.symbol = symbol
        self._df: pl.DataFrame | None = None
        self._returns: np.ndarray | None = None

    def load_data(self) -> pl.DataFrame:
        # 中文说明
        # 通过标准加载器加载加密货币 OHLCV 数据。
        #
        # 返回值
        # -------
        # pl.DataFrame
        #     该交易对的小时 OHLCV 数据
        """Load crypto OHLCV data via canonical loader.

        Returns
        -------
        pl.DataFrame
            Hourly OHLCV data for the symbol
        """
        if self._df is not None:
            return self._df

        df = load_crypto_perps(frequency="1h", symbols=[self.symbol])

        if len(df) == 0:
            all_symbols = (
                load_crypto_perps(frequency="1h").select("symbol").unique().to_series().to_list()
            )
            raise ValueError(f"Symbol {self.symbol} not found. Available: {all_symbols[:10]}")

        # 按时间排序
        df = df.sort("timestamp")
        self._df = df

        return df

    def compute_returns(self) -> np.ndarray:
        # 中文说明
        # 根据收盘价计算对数收益率。
        #
        # 返回值
        # -------
        # np.ndarray
        #     对数收益率（小时数据按每年 ~8760 小时年化）
        """Compute log returns from close prices.

        Returns
        -------
        np.ndarray
            Log returns (annualized for hourly data: ~8760 hours/year)
        """
        if self._returns is not None:
            return self._returns

        df = self.load_data()
        close = df["close"].to_numpy()

        # 对数收益率
        returns = np.diff(np.log(close))
        self._returns = returns

        return returns

    def fit_garch(self) -> GARCHParams:
        # 中文说明
        # 用收益率数据拟合 GARCH(1,1) 模型。
        #
        # 使用 arch 库估计参数。
        #
        # 返回值
        # -------
        # GARCHParams
        #     拟合得到的 GARCH 参数
        """Fit GARCH(1,1) model to returns.

        Uses the arch library for estimation.

        Returns
        -------
        GARCHParams
            Fitted GARCH parameters
        """
        try:
            from arch import arch_model
        except ImportError:
            # 改用矩估计法
            return self._fit_garch_moments()

        returns = self.compute_returns()

        # 将收益率换算为百分数，以提高数值稳定性
        returns_pct = returns * 100

        # 拟合 GARCH(1,1) 模型
        model = arch_model(
            returns_pct,
            vol="GARCH",
            p=1,
            q=1,
            mean="Constant",
            rescale=True,
        )

        try:
            result = model.fit(disp="off", show_warning=False)

            # 提取参数，并将无条件方差设为样本方差，
            # 使下游模拟器获得的 GARCH 系数满足平稳性条件，
            # 且彼此一致。
            alpha = result.params["alpha[1]"]
            beta = result.params["beta[1]"]
            mu = result.params["mu"] / 100
            uncond_vol = np.std(returns)

            persistence = alpha + beta
            if not np.isfinite(persistence) or persistence >= 0.98:
                target_persistence = 0.98
                if persistence > 0:
                    scale_factor = target_persistence / persistence
                    alpha *= scale_factor
                    beta *= scale_factor
                else:
                    alpha = 0.05
                    beta = 0.93

            omega = max(uncond_vol**2 * (1 - alpha - beta), 1e-12)

        except Exception:
            # 优化失败时改用备用估计方法
            return self._fit_garch_moments()

        return GARCHParams(
            omega=omega,
            alpha=alpha,
            beta=beta,
            mu=mu,
            unconditional_vol=uncond_vol,
        )

    def _fit_garch_moments(self) -> GARCHParams:
        # 中文说明
        # 用矩估计法估计 GARCH 参数（备用方法）。
        #
        # 利用收益率平方的自相关性估计参数。
        #
        # 返回值
        # -------
        # GARCHParams
        #     估计得到的参数
        """Moment-based GARCH estimation (fallback).

        Uses autocorrelation of squared returns to estimate parameters.

        Returns
        -------
        GARCHParams
            Estimated parameters
        """
        returns = self.compute_returns()

        # 基本统计量
        mu = np.mean(returns)
        var = np.var(returns)
        vol = np.sqrt(var)

        # 用于 GARCH 估计的收益率平方
        eps2 = (returns - mu) ** 2

        # 收益率平方的自相关性
        # rho_1 = Corr(eps2_t, eps2_{t-1}) ≈ alpha(1 + alpha*beta) / (1 - beta^2 - 2*alpha*beta)
        rho_1 = np.corrcoef(eps2[1:], eps2[:-1])[0, 1]

        # 加密货币的典型 GARCH 参数（用 rho 调整大小）
        # 这些是正式估计方法失效时使用的粗略估计值
        alpha = min(0.1, max(0.02, rho_1 * 0.3))
        beta = 0.85
        omega = var * (1 - alpha - beta)

        return GARCHParams(
            omega=omega,
            alpha=alpha,
            beta=beta,
            mu=mu,
            unconditional_vol=vol,
        )

    def fit_regimes(
        self,
        n_regimes: int = 2,
        method: Literal["volatility", "hmm"] = "volatility",
    ) -> RegimeParams:
        # 中文说明
        # 从数据中识别市场状态。
        #
        # 参数
        # ----------
        # n_regimes : int, default=2
        #     市场状态数（通常为 2：正常状态和压力状态）
        # method : str, default="volatility"
        #     识别方法：
        #     - "volatility"：用简单阈值划分滚动波动率
        #     - "hmm"：隐马尔可夫模型（需要 hmmlearn）
        #
        # 返回值
        # -------
        # RegimeParams
        #     市场状态参数，包括状态转移概率
        """Detect market regimes from data.

        Parameters
        ----------
        n_regimes : int, default=2
            Number of regimes (typically 2: normal/stressed)
        method : str, default="volatility"
            Detection method:
            - "volatility": Simple threshold on rolling volatility
            - "hmm": Hidden Markov Model (requires hmmlearn)

        Returns
        -------
        RegimeParams
            Regime parameters including transition probabilities
        """
        df = self.load_data()
        returns = self.compute_returns()

        # 滚动波动率（小时数据使用 24 小时窗口）
        window = 24
        rolling_vol = np.array(
            [np.std(returns[max(0, i - window) : i + 1]) for i in range(len(returns))]
        )

        if method == "volatility":
            # 用简单阈值识别市场状态
            vol_threshold = np.percentile(rolling_vol, 75)
            regime = (rolling_vol > vol_threshold).astype(int)

            # 估计状态转移概率
            transitions = np.zeros((n_regimes, n_regimes))
            for t in range(1, len(regime)):
                transitions[regime[t - 1], regime[t]] += 1

            # 逐行归一化
            row_sums = transitions.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1  # 避免除以零
            transition_matrix = transitions / row_sums

            # 各市场状态下的统计量
            regime_means = {
                "volatility": np.array(
                    [
                        np.mean(rolling_vol[regime == r]) if np.sum(regime == r) > 0 else 0
                        for r in range(n_regimes)
                    ]
                ),
                "returns": np.array(
                    [
                        np.mean(returns[regime == r]) if np.sum(regime == r) > 0 else 0
                        for r in range(n_regimes)
                    ]
                ),
            }
            regime_stds = {
                "volatility": np.array(
                    [
                        np.std(rolling_vol[regime == r]) if np.sum(regime == r) > 0 else 0
                        for r in range(n_regimes)
                    ]
                ),
                "returns": np.array(
                    [
                        np.std(returns[regime == r]) if np.sum(regime == r) > 0 else 0
                        for r in range(n_regimes)
                    ]
                ),
            }

        else:
            # 使用隐马尔可夫模型（需要 hmmlearn）
            try:
                from hmmlearn.hmm import GaussianHMM

                X = rolling_vol.reshape(-1, 1)
                model = GaussianHMM(n_components=n_regimes, n_iter=100)
                model.fit(X)
                regime = model.predict(X)
                transition_matrix = model.transmat_

                regime_means = {
                    "volatility": model.means_.flatten(),
                    "returns": np.array([np.mean(returns[regime == r]) for r in range(n_regimes)]),
                }
                regime_stds = {
                    "volatility": np.sqrt(model.covars_.flatten()),
                    "returns": np.array([np.std(returns[regime == r]) for r in range(n_regimes)]),
                }
            except ImportError:
                # 改用基于波动率的方法
                return self.fit_regimes(n_regimes, method="volatility")

        return RegimeParams(
            n_regimes=n_regimes,
            transition_matrix=transition_matrix,
            regime_means=regime_means,
            regime_stds=regime_stds,
        )

    def estimate_spread_depth(self) -> tuple[float, float, float, float]:
        # 中文说明
        # 估计买卖价差和市场深度参数。
        #
        # 对于加密货币，用最高价与最低价之差作为买卖价差的代理指标，
        # 用成交量作为市场深度的代理指标。
        #
        # 返回值
        # -------
        # tuple
        #     (spread_normal, spread_stressed, depth_normal, depth_stressed)
        """Estimate spread and depth parameters.

        For crypto, we estimate from high-low range as proxy for spread,
        and volume as proxy for depth.

        Returns
        -------
        tuple
            (spread_normal, spread_stressed, depth_normal, depth_stressed)
        """
        df = self.load_data()
        returns = self.compute_returns()

        # 用最高价与最低价之差作为买卖价差的代理指标（跳过首个观测值，以便与收益率对齐）
        # Spread ≈ (High - Low) / Close
        spread_proxy = ((df["high"] - df["low"]) / df["close"]).to_numpy()[1:]

        # 用成交量作为市场深度的代理指标（跳过首个观测值，以便与收益率对齐）
        volume = df["volume"].to_numpy()[1:]

        # 划分市场状态（简单规则：低波动率 = 正常状态，高波动率 = 压力状态）
        window = 24
        rolling_vol = np.array(
            [np.std(returns[max(0, i - window) : i + 1]) for i in range(len(returns))]
        )
        vol_threshold = np.percentile(rolling_vol, 75)
        is_stressed = rolling_vol > vol_threshold

        # 所有数组现在长度相同（len(returns)）
        # 对异常值做截尾处理，保留观测值以维持对齐
        spread_cap = np.percentile(spread_proxy, 99)
        spread_proxy = np.clip(spread_proxy, 0, spread_cap)

        # 各市场状态下的统计量
        spread_normal = float(np.median(spread_proxy[~is_stressed]))
        spread_stressed = float(np.median(spread_proxy[is_stressed]))

        # 市场深度（按典型成交量归一化）
        depth_normal = float(np.median(volume[~is_stressed]))
        depth_stressed = float(np.median(volume[is_stressed]))

        return spread_normal, spread_stressed, depth_normal, depth_stressed

    def estimate_impact(self) -> tuple[float, float]:
        # 中文说明
        # 估计市场冲击参数。
        #
        # 用 Amihud 非流动性比率作为市场冲击的代理指标。
        #
        # 返回值
        # -------
        # tuple
        #     (permanent_impact, temporary_impact)
        """Estimate market impact parameters.

        Uses Amihud illiquidity ratio as a proxy for impact.

        Returns
        -------
        tuple
            (permanent_impact, temporary_impact)
        """
        df = self.load_data()
        returns = self.compute_returns()
        volume = df["volume"].to_numpy()[1:]  # 与收益率对齐

        # Amihud 非流动性指标：|return| / dollar_volume
        close = df["close"].to_numpy()[1:]
        dollar_volume = volume * close

        # 避免除以零
        dollar_volume = np.maximum(dollar_volume, 1)

        illiq = np.abs(returns) / dollar_volume
        median_illiq = np.median(illiq)

        # 通过缩放得到符合市场实际的冲击系数
        # 这些系数描述价格变动与交易规模的关系
        # 永久冲击：每交易一个单位引起的价格变动比例
        # 临时冲击：为立即成交而付出的额外成本
        permanent_impact = float(median_illiq * 1e6)  # 通过缩放换算为合适的单位
        temporary_impact = float(permanent_impact * 0.1)  # 临时冲击 < 永久冲击

        # 将取值限制在合理范围内
        permanent_impact = min(0.5, max(0.01, permanent_impact))
        temporary_impact = min(0.1, max(0.001, temporary_impact))

        return permanent_impact, temporary_impact

    def get_execution_env_params(self) -> ExecutionEnvParams:
        # 中文说明
        # 获取 ExecutionEnv 的所有校准参数。
        #
        # 这是主要入口。调用此方法即可获取
        # 用真实市场数据校准的参数。
        #
        # 返回值
        # -------
        # ExecutionEnvParams
        #     全套校准参数
        #
        # 示例
        # -------
        # >>> calibrator = CryptoMarketCalibrator("BTCUSDT")
        # >>> params = calibrator.get_execution_env_params()
        # >>> env = ExecutionEnv(
        # ...     permanent_impact=params.permanent_impact,
        # ...     temporary_impact=params.temporary_impact,
        # ... )
        """Get all calibrated parameters for ExecutionEnv.

        This is the main entry point. Call this to get parameters
        calibrated from real market data.

        Returns
        -------
        ExecutionEnvParams
            Complete set of calibrated parameters

        Example
        -------
        >>> calibrator = CryptoMarketCalibrator("BTCUSDT")
        >>> params = calibrator.get_execution_env_params()
        >>> env = ExecutionEnv(
        ...     permanent_impact=params.permanent_impact,
        ...     temporary_impact=params.temporary_impact,
        ... )
        """
        garch = self.fit_garch()
        regimes = self.fit_regimes()
        spread_n, spread_s, depth_n, depth_s = self.estimate_spread_depth()
        perm_impact, temp_impact = self.estimate_impact()

        return ExecutionEnvParams(
            garch=garch,
            regimes=regimes,
            spread_normal=spread_n,
            spread_stressed=spread_s,
            depth_normal=depth_n,
            depth_stressed=depth_s,
            permanent_impact=perm_impact,
            temporary_impact=temp_impact,
        )

    def summary(self) -> str:
        # 中文说明
        # 打印校准摘要。
        """Print calibration summary."""
        params = self.get_execution_env_params()

        lines = [
            f"=== Calibration Summary: {self.symbol} ===",
            "",
            "GARCH(1,1) Parameters:",
            f"  omega:              {params.garch.omega:.6f}",
            f"  alpha:              {params.garch.alpha:.4f}",
            f"  beta:               {params.garch.beta:.4f}",
            f"  persistence:        {params.garch.persistence:.4f}",
            f"  unconditional vol:  {params.garch.unconditional_vol:.4f} ({params.garch.unconditional_vol * np.sqrt(8760) * 100:.1f}% annual)",
            "",
            "Regime Parameters:",
            f"  P(stay in normal):  {params.regimes.transition_matrix[0, 0]:.3f}",
            f"  P(stay in stressed):{params.regimes.transition_matrix[1, 1]:.3f}",
            f"  vol (normal):       {params.regimes.regime_means['volatility'][0]:.4f}",
            f"  vol (stressed):     {params.regimes.regime_means['volatility'][1]:.4f}",
            "",
            "Spread/Depth:",
            f"  spread (normal):    {params.spread_normal:.4f} ({params.spread_normal * 100:.2f}%)",
            f"  spread (stressed):  {params.spread_stressed:.4f} ({params.spread_stressed * 100:.2f}%)",
            f"  depth (normal):     {params.depth_normal:,.0f}",
            f"  depth (stressed):   {params.depth_stressed:,.0f}",
            "",
            "Impact:",
            f"  permanent:          {params.permanent_impact:.4f}",
            f"  temporary:          {params.temporary_impact:.4f}",
        ]

        return "\n".join(lines)


# 用于快速校准的便捷函数
def get_calibrated_params(symbol: str = "BTCUSDT") -> ExecutionEnvParams:
    # 中文说明
    # 快速获取校准参数的函数。
    #
    # 参数
    # ----------
    # symbol : str
    #     用于校准的加密货币交易对代码
    #
    # 返回值
    # -------
    # ExecutionEnvParams
    #     强化学习环境的校准参数
    """Quick function to get calibrated parameters.

    Parameters
    ----------
    symbol : str
        Crypto symbol to calibrate from

    Returns
    -------
    ExecutionEnvParams
        Calibrated parameters for RL environments
    """
    calibrator = CryptoMarketCalibrator(symbol)
    return calibrator.get_execution_env_params()


if __name__ == "__main__":
    # 演示校准过程
    # 显示文字：正在用 BTCUSDT 数据校准...
    print("Calibrating from BTCUSDT...")
    calibrator = CryptoMarketCalibrator("BTCUSDT")
    print(calibrator.summary())
