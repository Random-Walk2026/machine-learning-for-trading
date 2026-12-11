# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="portfolio-allocator-comparison"></a>
#
# # 投资组合配置方法比较
#
# **Docker 镜像**：`ml4t`
#
# 本篇总结性实验使用相同的数据和回测规程，在一致的条件下比较配置方法，以单独衡量配置选择的影响。在同一组信号上，实验以等权和波动率倒数加权为基准，与均值–方差优化（MVO）和层次风险平价（HRP）进行比较。
#
# **学习目标**：
# - 在受控条件下比较四种配置方法（EW、IV、MVO、HRP）
# - 结合按市场状态分组的诊断结果，解读前推回测结果
# - 从夏普比率、回撤、换手率和稳定性四个方面评估各方法
# - 理解何时配置方法的选择影响显著，何时信号起主导作用
#
# **书中对应内容**：第 17 章第 17.4 节“定义基准配置方法”和第 17.7 节“比较配置方法的表现”
#
# **先修内容**：`02_mean_variance_optimization`、`06_hierarchical_risk_parity`
# %% [markdown]
# <a id="1-setup-and-imports"></a>
#
# ## 1. 准备环境与导入依赖

# %%
# 中文说明
# 在 ETF 数据上比较均值–方差优化、层次风险平价、波动率倒数与等权。
"""Compare MVO, HRP, inverse volatility, and equal weight on ETF data."""

# %%
from collections.abc import Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from IPython.display import HTML, Markdown, display
from ml4t.backtest import (
    BacktestConfig,
    CommissionType,
    DataFeed,
    Engine,
    ExecutionMode,
    Strategy,
)
from ml4t.backtest.config import SlippageType
from ml4t.backtest.execution.rebalancer import RebalanceConfig, TargetWeightExecutor
from ml4t.diagnostic.evaluation import PortfolioAnalysis
from ml4t.diagnostic.visualization import create_portfolio_dashboard
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from case_studies.utils.backtest_loaders import compute_allocator_metrics
from data import load_etfs
from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_diverging, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
# 生产配置的默认值；在持续集成测试中由 Papermill 覆盖
MAX_SYMBOLS = 0  # 0 = all
START_DATE = "2016-01-01"
END_DATE = "2024-01-01"
SELECTION_END = "2021-12-31"
HOLDOUT_START = "2022-01-01"
LABEL_HORIZON = 5
ALLOCATION_WINDOW = 252
TURNOVER_INCLUDE_INITIAL = True
MOMENTUM_WINDOWS = [21, 63, 126]
MOVING_AVERAGE_WINDOWS = [21, 63]
VOLATILITY_WINDOW = 21
SIGNAL_LOOKBACK = 252
REBALANCE_FREQ = 21
MAX_SIDE_POSITIONS = 10
COMMISSION_RATE = 0.001
SLIPPAGE_RATE = 0.0005
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="2-data-acquisition"></a>
#
# ## 2. 获取数据
#
# 选用分散的 ETF 资产池，涵盖股票、固定收益、另类资产及行业基金。

# %%
# 由分散投资的 ETF 组成的完整资产池
US_EQUITIES = ["SPY", "QQQ", "IWM", "VTV", "VUG", "MDY", "IWF", "IWD"]
INTERNATIONAL = ["EFA", "EEM", "VEA", "VWO", "IEFA", "IEMG"]
FIXED_INCOME = ["AGG", "TLT", "LQD", "HYG", "TIP", "SHY", "BND", "IEF", "EMB", "MBB"]
ALTERNATIVES = ["GLD", "SLV", "VNQ", "DBC", "IAU"]
SECTORS = ["XLF", "XLE", "XLK", "XLV", "XLI", "XLU", "XLP", "XLY", "XLB", "XLRE"]
_FULL_UNIVERSE = [*US_EQUITIES, *INTERNATIONAL, *FIXED_INCOME, *ALTERNATIVES, *SECTORS]

# %%
# 配置
UNIVERSE = _FULL_UNIVERSE[:MAX_SYMBOLS] if MAX_SYMBOLS else _FULL_UNIVERSE
BACKTEST_START = "2018-01-01"

# 显示文字：正在载入 `{len(UNIVERSE)}` 只 ETF 的数据……
print(f"Loading data for {len(UNIVERSE)} ETFs...")


# %% [markdown]
# <a id="what-the-signal-settings-decide"></a>
#
# ### 信号参数决定什么
#
# 三个特征窗口按交易日数计，约为一个月、一季度和半年。结合三种期限，模型才能区分刚开始与已持续了一段时间的行情，单个窗口做不到。波动率窗口与最短的特征窗口一致，使风险估计与反应最快的信号覆盖同样时长。
#
# `SIGNAL_LOOKBACK` 决定每次调仓时用于拟合的历史长度：一个交易年足以覆盖完整季节周期，同时不会继续记着四年前的市场状态。`REBALANCE_FREQ` 设为 21 个交易日，即每月再平衡，使换手率保持在本章稍后交易成本比较可处理的范围内。
#
# `MAX_SIDE_POSITIONS` 为多空两侧分别设定持仓数上限，并非实际持仓数。下面的代码还要求每一侧不超过已载入资产池的四分之一。若多头与空头合计已超过资产的一半，选择的意义就很有限。

# %% [markdown]
# <a id="load-etf-price-panel"></a>
#
# ### 载入 ETF 价格面板
#
# 这个辅助函数保证各种配置使用同一数据来源与面板形状。


# %%
def fetch_etf_data(symbols: list[str], start: str, end: str) -> tuple[pd.DataFrame, pl.DataFrame]:
    # 中文说明
    # 从 ETF 数据集读取建模面板和标准 OHLCV 价格柱。
    """Load a modeling panel and canonical OHLCV bars from the ETF dataset."""
    etf_data = load_etfs()
    etf_filtered = etf_data.filter(
        (pl.col("symbol").is_in(symbols))
        & (pl.col("timestamp") >= pl.lit(start).str.to_date())
        & (pl.col("timestamp") <= pl.lit(end).str.to_date())
    )

    bars = (
        etf_filtered.select(["timestamp", "symbol", "open", "high", "low", "close", "volume"])
        .drop_nulls()
        .sort(["timestamp", "symbol"])
    )
    close_prices = (
        etf_filtered.select(["timestamp", "symbol", "close"])
        .pivot(on="symbol", index="timestamp", values="close")
        .sort("timestamp")
        .to_pandas()
        .set_index("timestamp")
        .ffill()
        .dropna()
    )
    return close_prices, bars


close_prices, etf_bars = fetch_etf_data(UNIVERSE, START_DATE, END_DATE)
returns = close_prices.pct_change().dropna()
# 显示文字：已载入 `{close_prices.shape[1]}` 只 ETF 的 `{len(returns):,}` 天数据
print(f"Loaded {len(returns):,} days for {close_prices.shape[1]} ETFs")

loaded_symbols = close_prices.columns.tolist()
missing_symbols = sorted(set(UNIVERSE) - set(loaded_symbols))
coverage = (
    etf_bars.group_by("symbol")
    .agg(
        pl.len().alias("observations"),
        pl.col("timestamp").min().alias("first_timestamp"),
        pl.col("timestamp").max().alias("last_timestamp"),
    )
    .sort("symbol")
)
# 显示文字：请求的标的数：`{len(UNIVERSE)}`；完整面板的标的数：`{len(loaded_symbols)}`
print(f"Requested symbols: {len(UNIVERSE)}; complete-panel symbols: {len(loaded_symbols)}")
# 显示文字：未进入完整面板的标的：`{missing_symbols or 'none'}`
print(f"Missing from the complete panel: {missing_symbols or 'none'}")
coverage

# %% [markdown]
# **资产池局限**：本例把当前固定的教学用 ETF 名单回溯应用于历史时期，没有使用记录各历史时点资产池包含哪些 ETF 的名单。数据覆盖表列出了缺失的标的和基金成立日期，但比较结果仍受幸存者偏差和数据可得性偏差影响。


# %%
FEATURE_CONFIG = {
    "momentum": MOMENTUM_WINDOWS,
    "moving_average": MOVING_AVERAGE_WINDOWS,
    "volatility": VOLATILITY_WINDOW,
}
FEATURE_SUFFIXES = [
    *(f"_mom_{window}d" for window in FEATURE_CONFIG["momentum"]),
    *(f"_ma_dist_{window}d" for window in FEATURE_CONFIG["moving_average"]),
    f"_vol_{FEATURE_CONFIG['volatility']}d",
]
# 显示文字：特征窗口：`{FEATURE_CONFIG}`
print(f"Feature windows: {FEATURE_CONFIG}")

# %% [markdown]
# <a id="3-generate-a-common-etf-signal"></a>
#
# ## 3. 生成各配置共用的 ETF 信号
#
# 用岭回归预测前瞻收益，选择排名最高和最低的 ETF。


# %%
def compute_features(prices_df: pd.DataFrame) -> pd.DataFrame:
    # 中文说明
    # 计算预测特征。
    """Compute predictive features."""
    feature_columns = {}
    momentum_windows = FEATURE_CONFIG["momentum"]
    moving_average_windows = FEATURE_CONFIG["moving_average"]
    volatility_window = FEATURE_CONFIG["volatility"]

    for symbol in prices_df.columns:
        close = prices_df[symbol]

        # 动量
        for window in momentum_windows:
            feature_columns[f"{symbol}_mom_{window}d"] = close.pct_change(window)

        # 均值回复
        for window in moving_average_windows:
            feature_columns[f"{symbol}_ma_dist_{window}d"] = (
                close / close.rolling(window).mean() - 1
            )

        # 波动率
        feature_columns[f"{symbol}_vol_{volatility_window}d"] = (
            close.pct_change().rolling(volatility_window).std()
        )

    return pd.DataFrame(feature_columns, index=prices_df.index).dropna()


# %% [markdown]
# <a id="ridge-signal-generation"></a>
#
# ### 用岭回归生成信号
#
# 每个调仓日使用滚动的横截面样本重新估计信号。目标是从 `t` 收盘到 `t+5` 收盘的累计收益。只有当一行的标签结束日已经观测到时，才将其纳入拟合，因此每次调仓都剔除了向前五个观测的标签重叠。

# %% [markdown]
# <a id="feature-row-helper"></a>
#
# #### 提取特征行


# %%
def get_feature_row(features_df, symbol, date):
    # 中文说明
    # 获取指定日期、指定标的的特征向量。
    """Fetch one symbol's feature vector for a given date."""
    feature_cols = [f"{symbol}{suffix}" for suffix in FEATURE_SUFFIXES]
    if not all(col in features_df.columns for col in feature_cols):
        return None
    row = features_df.loc[date, feature_cols].values
    return row if len(row) == len(FEATURE_SUFFIXES) else None


# %% [markdown]
# <a id="rolling-sample-builder"></a>
#
# #### 构建滚动样本


# %%
def build_training_samples(
    features_df,
    forward_returns,
    symbols,
    dates,
    train_start,
    train_end,
    horizon,
    label_cutoff,
):
    # 中文说明
    # 为一次调仓构建滚动横截面样本。
    """Build cross-sectional rolling samples for one rebalance step."""
    x_train, y_train = [], []
    for t in range(train_start, train_end):
        target_date = dates[t + horizon] if t + horizon < len(dates) else None
        if target_date is None or target_date > label_cutoff:
            continue
        for symbol in symbols:
            features = get_feature_row(features_df, symbol, dates[t])
            if features is None:
                continue
            target = (
                forward_returns.loc[dates[t], symbol]
                if symbol in forward_returns.columns
                else np.nan
            )
            if not np.isnan(features).any() and not np.isnan(target):
                x_train.append(features)
                y_train.append(target)
    return np.array(x_train), np.array(y_train)


# %% [markdown]
# <a id="cross-section-predictor"></a>
#
# #### 横截面预测


# %%
def predict_cross_section(features_df, symbols, signal_date, scaler, model):
    # 中文说明
    # 为一个信号日期的各标的生成预测。
    """Generate per-symbol predictions for one signal date."""
    predictions = {}
    for symbol in symbols:
        features = get_feature_row(features_df, symbol, signal_date)
        if features is None or np.isnan(features).any():
            continue
        features_scaled = scaler.transform(features.reshape(1, -1))
        predictions[symbol] = model.predict(features_scaled)[0]
    return predictions


# %% [markdown]
# <a id="ridge-fit-helper"></a>
#
# #### 岭回归拟合辅助函数


# %%
def fit_ridge_model(x_train, y_train):
    # 中文说明
    # 拟合一个横截面岭回归，返回标准化器及模型。
    """Fit one cross-sectional Ridge model and return scaler + model."""
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    model = Ridge(alpha=1.0, random_state=SEED)
    model.fit(x_train_scaled, y_train)
    return scaler, model


# %% [markdown]
# <a id="signal-row-assembler"></a>
#
# #### 组装信号记录


# %%
def append_signal_rows(
    all_signals, symbols, signal_date, predictions, long_stocks, short_stocks, top_n, bottom_n
):
    # 中文说明
    # 追加一个调仓日期的各行信号。
    """Append one rebalance date's signal rows."""
    for symbol in symbols:
        weight = 0.0
        if symbol in long_stocks:
            weight = 1.0 / top_n
        elif symbol in short_stocks:
            weight = -1.0 / bottom_n
        all_signals.append(
            {
                "timestamp": signal_date,
                "symbol": symbol,
                "prediction": predictions.get(symbol, np.nan),
                "ml_signal": weight,
            }
        )


# %% [markdown]
# <a id="rebalance-step-helper"></a>
#
# #### 单次调仓处理
#
# 在一个调仓日训练模型、预测、选择多空标的并记录信号。


# %%
def _process_rebalance_step(
    features_df,
    forward_returns,
    symbols,
    dates,
    i,
    lookback,
    horizon,
    top_n,
    bottom_n,
    all_signals,
):
    # 中文说明
    # 对一个调仓日进行训练、预测并保存信号。
    """Train, predict, and record signals for one rebalance date."""
    train_start = max(0, i - lookback)
    x_train, y_train = build_training_samples(
        features_df=features_df,
        forward_returns=forward_returns,
        symbols=symbols,
        dates=dates,
        train_start=train_start,
        train_end=i,
        horizon=horizon,
        label_cutoff=dates[i],
    )
    if len(x_train) < 100:
        return
    scaler, model = fit_ridge_model(x_train, y_train)
    predictions = predict_cross_section(features_df, symbols, dates[i], scaler, model)
    effective_n = min(top_n, bottom_n, max(1, len(predictions) // 2))
    if effective_n == 0:
        return
    pred_series = pd.Series(predictions).sort_values(ascending=False)
    append_signal_rows(
        all_signals,
        symbols,
        dates[i],
        predictions,
        pred_series.head(effective_n).index.tolist(),
        pred_series.tail(effective_n).index.tolist(),
        effective_n,
        effective_n,
    )


# %% [markdown]
# <a id="walk-forward-signal-loop"></a>
#
# #### 向前滚动信号循环


# %%
def generate_ml_signals(
    prices: pd.DataFrame,
    lookback: int = 252,
    horizon: int = LABEL_HORIZON,
    top_n: int = 10,
    bottom_n: int = 10,
    rebalance_freq: int = 21,
) -> pd.DataFrame:
    # 中文说明
    # 用向前滚动岭回归生成多空信号权重。
    """Generate long/short signal weights using walk-forward Ridge regression."""
    forward_returns = prices.pct_change(horizon).shift(-horizon)
    symbols = prices.columns.tolist()
    features_df = compute_features(prices)
    all_signals = []
    dates = features_df.index.tolist()

    for i in range(lookback, len(dates) - horizon, rebalance_freq):
        if dates[i] < pd.Timestamp(BACKTEST_START):
            continue
        _process_rebalance_step(
            features_df,
            forward_returns,
            symbols,
            dates,
            i,
            lookback,
            horizon,
            top_n,
            bottom_n,
            all_signals,
        )
    return pd.DataFrame(all_signals)


# %%
# 显示文字：正在生成机器学习信号（可能需要一分钟）……
print("Generating ML signals (this may take a minute)...")
max_side = max(1, close_prices.shape[1] // 4)
TOP_N = BOTTOM_N = min(MAX_SIDE_POSITIONS, max_side)
# 显示文字：使用 `{SIGNAL_LOOKBACK}` 个交易日历史拟合，每隔 `{REBALANCE_FREQ}` 个交易日调仓；面板有 `{close_prices.shape[1]}` 只基金，每侧持有 `{TOP_N}` 只（在 `{MAX_SIDE_POSITIONS}` 个头寸上限与资产池四分之一之间取更严格的限制）。
print(
    f"Fitting on {SIGNAL_LOOKBACK} sessions of history, rebalancing every {REBALANCE_FREQ}; "
    f"each side holds {TOP_N} of the {close_prices.shape[1]} funds in the panel "
    f"(the {MAX_SIDE_POSITIONS}-position ceiling, or a quarter of the universe, whichever binds)."
)

ml_signals = generate_ml_signals(
    close_prices,
    lookback=SIGNAL_LOOKBACK,
    top_n=TOP_N,
    bottom_n=BOTTOM_N,
    rebalance_freq=REBALANCE_FREQ,
)
# 显示文字：已生成 `{len(ml_signals):,}` 条信号记录
print(f"Generated {len(ml_signals):,} signal records")

if len(ml_signals) == 0:
    raise ValueError(
        "No ML signals generated from the available ETF panel.\n"
        f"Observations: {len(close_prices)}, assets: {close_prices.shape[1]}, "
        f"feature windows: {FEATURE_CONFIG}, lookback: {SIGNAL_LOOKBACK}.\n"
        "This notebook requires enough history to estimate features and fit the walk-forward "
        "cross-sectional ridge model."
    )

# 显示文字：信号日期：`{ml_signals['timestamp'].nunique()}`
print(f"Signal dates: {ml_signals['timestamp'].nunique()}")

# %% [markdown]
# <a id="4-portfolio-allocation-methods"></a>
#
# ## 4. 组合配置方法


# %% [markdown]
# <a id="equal-weight"></a>
#
# ### 等权


# %%
def equal_weight_allocation(selected: list[str], n_assets: int) -> dict[str, float]:
    # 中文说明
    # 在入选资产之间等权分配。
    """Equal weight among selected assets."""
    weight = 1.0 / len(selected) if selected else 0.0
    return dict.fromkeys(selected, weight)


# %% [markdown]
# <a id="inverse-volatility"></a>
#
# ### 波动率倒数


# %%
def inverse_vol_allocation(
    returns: pd.DataFrame,
    selected: list[str],
    window: int = 63,
) -> dict[str, float]:
    # 中文说明
    # 按波动率倒数加权。
    """Inverse volatility weighting."""
    vols = returns[selected].iloc[-window:].std()
    inv_vols = 1 / vols
    inv_vols = inv_vols.replace([np.inf, -np.inf], 0).fillna(0)
    total = inv_vols.sum()
    if total > 0:
        weights = inv_vols / total
    else:
        weights = pd.Series(1 / len(selected), index=selected)
    return weights.to_dict()


# %% [markdown]
# <a id="minimum-variance-ledoit-wolf"></a>
#
# ### 最小方差（Ledoit–Wolf）


# %%
def mvo_lw_allocation(
    returns: pd.DataFrame,
    selected: list[str],
    window: int = 252,
) -> dict[str, float]:
    # 中文说明
    # 使用 Ledoit–Wolf 收缩协方差的最小方差配置。
    """Minimum variance with Ledoit-Wolf shrinkage."""
    subset_returns = returns[selected].iloc[-window:].dropna(axis=1, how="any")

    if len(subset_returns.columns) < 2:
        return equal_weight_allocation(selected, len(selected))

    # 拟合 Ledoit–Wolf 估计量
    lw = LedoitWolf().fit(subset_returns)
    cov_shrunk = lw.covariance_

    n_assets = len(subset_returns.columns)
    initial_weights = np.full(n_assets, 1.0 / n_assets)
    result = minimize(
        fun=lambda weights: float(weights @ cov_shrunk @ weights),
        x0=initial_weights,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_assets,
        constraints=[{"type": "eq", "fun": lambda weights: float(weights.sum() - 1.0)}],
        options={"ftol": 1e-12, "maxiter": 1_000},
    )
    if not result.success:
        raise RuntimeError(f"Long-only minimum-variance solve failed: {result.message}")

    weights = np.asarray(result.x, dtype=float)
    if (
        not np.isfinite(weights).all()
        or abs(weights.sum() - 1.0) > 1e-8
        or weights.min() < -1e-8
        or weights.max() > 1.0 + 1e-8
    ):
        raise RuntimeError("Long-only minimum-variance solve returned infeasible weights")
    weights = np.clip(weights, 0.0, 1.0)
    weights /= weights.sum()
    return dict(zip(subset_returns.columns, weights, strict=False))


# %% [markdown]
# <a id="hierarchical-risk-parity-hrp"></a>
#
# ### 层次风险平价（HRP）
#
# HRP 先对相关矩阵做层次聚类，将相似资产分组，再通过递归二分分配资本。实现时分为计算簇方差的辅助函数，以及主配置函数。


# %%
def _cluster_variance(cov: np.ndarray, indices: list[int]) -> float:
    # 中文说明
    # 计算一簇资产按方差倒数加权后的组合方差。
    """Inverse-variance-weighted portfolio variance for a cluster of assets."""
    if len(indices) == 1:
        return cov[indices[0], indices[0]]
    c = cov[np.ix_(indices, indices)]
    ivp = 1 / np.diag(c)
    ivp /= ivp.sum()
    return np.dot(ivp, np.dot(c, ivp))


# %% [markdown]
# <a id="recursive-bisection-helper"></a>
#
# #### 递归二分辅助函数


# %%
def _recursive_bisect(cov: np.ndarray, sorted_idx: list[int]) -> np.ndarray:
    # 中文说明
    # 对聚类后排列的协方差矩阵递归二分，分配权重。
    """Allocate weights via recursive bisection on clustered covariance matrix."""
    n = len(sorted_idx)
    weights = np.ones(n)
    clusters = [sorted_idx]
    while clusters:
        new_clusters = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            mid = len(cluster) // 2
            left, right = cluster[:mid], cluster[mid:]
            left_var = _cluster_variance(cov, left)
            right_var = _cluster_variance(cov, right)
            alpha = 1 - left_var / (left_var + right_var) if (left_var + right_var) > 0 else 0.5
            for i in left:
                weights[sorted_idx.index(i)] *= alpha
            for i in right:
                weights[sorted_idx.index(i)] *= 1 - alpha
            if len(left) > 1:
                new_clusters.append(left)
            if len(right) > 1:
                new_clusters.append(right)
        clusters = new_clusters
    final_weights = np.zeros(n)
    for i, orig_idx in enumerate(sorted_idx):
        final_weights[orig_idx] = weights[i]
    return final_weights / final_weights.sum()


# %% [markdown]
# <a id="hrp-allocation-function"></a>
#
# #### HRP 配置函数


# %%
def hrp_allocation(
    returns: pd.DataFrame,
    selected: list[str],
    window: int = 252,
) -> dict[str, float]:
    # 中文说明
    # 层次风险平价配置。
    """Hierarchical Risk Parity allocation."""
    subset_returns = returns[selected].iloc[-window:].dropna(axis=1, how="any")
    if len(subset_returns.columns) < 2:
        return equal_weight_allocation(selected, len(selected))

    # 相关距离与聚类
    corr = subset_returns.corr().values
    dist = np.sqrt(np.clip(0.5 * (1 - corr), 0.0, 1.0))
    link = linkage(squareform(dist, checks=False), method="ward")
    sorted_idx = list(leaves_list(link))

    # 递归二分
    cov = subset_returns.cov().values
    final_weights = _recursive_bisect(cov, sorted_idx)
    return dict(zip(subset_returns.columns, final_weights, strict=False))


# %% [markdown]
# <a id="5-backtest-engine"></a>
#
# ## 5. 回测引擎


# %% [markdown]
# <a id="backtest-result-container"></a>
#
# ### 存储回测结果
#
# 每次回测返回一个普通字典，包含收益、日期、累计收益、换手率、持仓，以及一个 `metrics` 子字典。年化按每年 252 个交易日计算。


# %% [markdown]
# <a id="walk-forward-backtest-helpers"></a>
#
# ### 向前滚动回测辅助函数
#
# 各方法收到完全相同的信号日历和收益面板，使表现差别来自配置，而非数据泄漏或成交时序。


# %%
def _compute_signal_weights(
    signals_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    signal_date,
    allocation_fn: Callable,
    window: int,
) -> dict[str, float]:
    # 中文说明
    # 为一个信号日期计算合并的多空权重。
    """Compute combined long/short weights for one signal date."""
    date_signals = signals_df[signals_df["timestamp"] == signal_date]
    long_stocks = date_signals[date_signals["ml_signal"] > 0]["symbol"].tolist()
    short_stocks = date_signals[date_signals["ml_signal"] < 0]["symbol"].tolist()
    available_returns = returns_df.loc[:signal_date]

    long_weights = allocation_fn(available_returns, long_stocks, window) if long_stocks else {}
    if short_stocks:
        short_weights = allocation_fn(available_returns, short_stocks, window)
        short_weights = {k: -v for k, v in short_weights.items()}
    else:
        short_weights = {}
    return {**long_weights, **short_weights}


# %% [markdown]
# <a id="result-packaging-helper"></a>
#
# #### 包装结果的辅助函数
#
# 将逐期持仓转换为受控对照所用的汇总指标。换手率基于前后两期持仓标的的并集，补全无持仓的零权重，使完全退出的头寸也计入变动。


# %%
def compute_rebalance_turnover(
    weights: dict[str, float], previous_weights: dict[str, float]
) -> float:
    # 中文说明
    # 在当前与前一期持仓的并集上计算单边换手。
    """Compute half-turnover across the union of current and prior holdings."""
    symbols = set(weights) | set(previous_weights)
    return float(
        0.5
        * sum(
            abs(weights.get(symbol, 0.0) - previous_weights.get(symbol, 0.0)) for symbol in symbols
        )
    )


def average_rebalance_turnover(
    turnover_list: list[float], include_initial: bool = TURNOVER_INCLUDE_INITIAL
) -> float:
    # 中文说明
    # 计算各调仓日单边换手的均值，可选择排除初次建仓。
    """Average per-rebalance half-turnover, optionally excluding the initial allocation."""
    values = np.asarray(turnover_list, dtype=float)
    if not include_initial:
        values = values[1:]
    return float(values.mean()) if values.size else 0.0


def _build_backtest_result(
    dates_list: list[pd.Timestamp],
    portfolio_returns: list[float],
    turnover_list: list[float],
    positions_list: list[dict[str, float]],
) -> dict:
    # 中文说明
    # 将收益、仓位与各项指标包装成字典。
    """Package returns, positions, and metrics into a dict."""
    returns_arr = np.asarray(portfolio_returns, dtype=float)
    metrics = compute_allocator_metrics(
        pl.Series("returns", returns_arr),
        ann_factor=np.sqrt(252),
    )
    metrics["avg_turnover"] = average_rebalance_turnover(turnover_list)
    annual_vol = float(np.std(returns_arr, ddof=1) * np.sqrt(252)) if len(returns_arr) > 1 else 0.0
    return {
        # 用 datetime64 而非 pandas Timestamp 列表，因为为各图生成 PNG 的静态图片写入器无法序列化 Timestamp。
        "dates": np.asarray(dates_list, dtype="datetime64[ns]"),
        "returns": returns_arr,
        "cumulative_return": np.cumprod(1 + returns_arr),
        "turnover": np.asarray(turnover_list, dtype=float),
        "positions": positions_list,
        "metrics": metrics,
        "annual_vol": annual_vol,
    }


# %% [markdown]
# <a id="backtest-loop"></a>
#
# #### 回测循环


# %%
def run_backtest(
    returns_df: pd.DataFrame,
    signals_df: pd.DataFrame,
    allocation_fn: Callable,
    allocation_name: str,
    window: int = ALLOCATION_WINDOW,
) -> dict:
    # 中文说明
    # 为一种配置方法运行向前滚动回测。
    """Run walk-forward backtest for one allocation method."""
    signal_dates = sorted(signals_df["timestamp"].unique())
    portfolio_returns, turnover_list, positions_list, dates_list = [], [], [], []
    prev_weights: dict[str, float] = {}

    terminal_date = returns_df.index.max()
    for i, signal_date in enumerate(signal_dates):
        weights = _compute_signal_weights(
            signals_df, returns_df, signal_date, allocation_fn, window
        )
        next_signal_date = signal_dates[i + 1] if i + 1 < len(signal_dates) else terminal_date
        date_mask = (returns_df.index > signal_date) & (returns_df.index <= next_signal_date)
        period_dates = returns_df.index[date_mask]
        for date in period_dates:
            daily_return = sum(
                weights.get(s, 0) * returns_df.loc[date, s]
                for s in returns_df.columns
                if s in weights and not np.isnan(returns_df.loc[date, s])
            )
            portfolio_returns.append(daily_return)
            dates_list.append(date)
            positions_list.append(weights.copy())

        turnover_list.append(compute_rebalance_turnover(weights, prev_weights))
        prev_weights = weights

    return _build_backtest_result(
        dates_list,
        portfolio_returns,
        turnover_list,
        positions_list,
    )


# %% [markdown]
# <a id="6-run-the-allocator-comparison"></a>
#
# ## 6. 运行配置方法对照
#
# 选模期在 2022 年以前结束，只选择一次配置方法。之后的留出期不参与选择；留出表中四行均为描述性诊断，其排序不会反馈到另一次选模决策。


# %%
def slice_signals(
    signals_df: pd.DataFrame,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    # 中文说明
    # 选出落在时间区间内（含两端）的信号行。
    """Select signal rows inside an inclusive chronological interval."""
    timestamps = pd.to_datetime(signals_df["timestamp"])
    mask = pd.Series(True, index=signals_df.index)
    if start is not None:
        mask &= timestamps >= pd.Timestamp(start)
    if end is not None:
        mask &= timestamps <= pd.Timestamp(end)
    return signals_df.loc[mask].copy()


# %%
# 定义配置方法
allocation_methods = {
    "Equal Weight": lambda ret, sel, win: equal_weight_allocation(sel, len(sel)),
    "Inverse Volatility": inverse_vol_allocation,
    "MVO (Ledoit-Wolf)": mvo_lw_allocation,
    "HRP": hrp_allocation,
}

# 在评估任一区间之前先固定时间边界。
selection_signals = slice_signals(ml_signals, end=SELECTION_END)
holdout_signals = slice_signals(ml_signals, start=HOLDOUT_START)
if selection_signals.empty or holdout_signals.empty:
    raise ValueError("Selection and holdout regions must both contain signal dates")

# 显示文字：正在运行留出期之前的选择比较……
print("Running the pre-holdout selection comparison...")
selection_results = {}
for name, fn in allocation_methods.items():
    print(f"  {name}...")
    selection_results[name] = run_backtest(returns, selection_signals, fn, name)

# 显示文字：正在运行留出期诊断……
print("Running the holdout diagnostics...")
results = {}
for name, fn in allocation_methods.items():
    print(f"  {name}...")
    results[name] = run_backtest(returns, holdout_signals, fn, name)

# 显示文字：两个区间都已完成。
print("Both regions complete.")

portfolio_analyses = {
    name: PortfolioAnalysis(returns=result["returns"], dates=result["dates"], periods_per_year=252)
    for name, result in results.items()
}

# %% [markdown]
# <a id="7-performance-comparison"></a>
#
# ## 7. 绩效比较


# %%
def annualized_sharpe_se(sharpe: float, n_observations: int, periods_per_year: int = 252) -> float:
    # 中文说明
    # 在独立同分布（IID）近似下计算年化夏普比率的标准误。
    """Approximate IID standard error of an annualized Sharpe ratio."""
    if n_observations <= 0:
        return np.nan
    return float(np.sqrt((periods_per_year + 0.5 * sharpe**2) / n_observations))


def build_comparison_table(period_results: dict[str, dict]) -> pd.DataFrame:
    # 中文说明
    # 汇总一个已冻结评估区间的表现，不根据该区间结果选择方法。
    """Summarize one frozen evaluation region without selecting on it."""
    rows = []
    for name, result in period_results.items():
        metrics = result["metrics"]
        sharpe = float(metrics.get("sharpe", 0.0))
        rows.append(
            {
                "Method": name,
                "Total Return": metrics.get("total_return", 0.0),
                "Annual Return": metrics.get("annual_return", 0.0),
                "Annual Vol": result["annual_vol"],
                "Sharpe Ratio": sharpe,
                "Sharpe SE (IID)": annualized_sharpe_se(sharpe, len(result["returns"])),
                "Max Drawdown": metrics.get("max_drawdown", 0.0),
                "Calmar Ratio": metrics.get("calmar", 0.0),
                "Avg Turnover": metrics.get("avg_turnover", 0.0),
            }
        )
    return pd.DataFrame(rows).sort_values("Sharpe Ratio", ascending=False)


selection_comparison_df = build_comparison_table(selection_results)
selected_method = str(selection_comparison_df.iloc[0]["Method"])
comparison_df = build_comparison_table(results)
comparison_df.insert(1, "Selected pre-holdout", comparison_df["Method"] == selected_method)

comparison_df

# %% [markdown]
# **读表方法**：标记表示根据 2022 年前的数据选定的配置方法。留出期
# 的排序用于诊断泛化能力，不用来挑替代者。平均换手率（Avg Turnover）是基于前后两期 ETF 并集、在各调仓日计算的平均单边换手 $\tfrac{1}{2}\sum_i|w_{i,t}-w_{i,t-1}|$。它包括从现金初次建仓；若仅计持仓切换，应排除第一个观测。这四行都尚未扣除显式佣金和滑点。
#
# 应仔细读换手率一列，因为它同时衡量两件事，表中并未分开。每次调仓会换成岭回归信号最新排名靠前的标的，各配置方法随后又对持仓分配权重。两者都会贡献换手。
#
# 不能将等权一行直接当作标的选择引起的换手、将其余差额归因于配置，因为更换标的所需交易量取决于原有权重。卖出占五分之一的标的，再买入占五分之一的另一个，单边换手是五分之一；如果各为百分之一，换手则只有百分之一。因此，集中型配置器更换标的的成本本来就与等权不同，并非共同成本再加一个差额。等权提供的是无须决定仓位大小时的调仓成本基准。若要为其他各行分解这两种贡献，需分别计算进出标的带来的换手，以及继续持有的标的因权重变化造成的换手。

# %%
# 保留相同数值，调整格式以便阅读
comparison_df.style.format(
    {
        "Total Return": "{:.1%}",
        "Annual Return": "{:.1%}",
        "Annual Vol": "{:.1%}",
        "Sharpe Ratio": "{:.3f}",
        "Sharpe SE (IID)": "{:.3f}",
        "Max Drawdown": "{:.1%}",
        "Calmar Ratio": "{:.3f}",
        "Avg Turnover": "{:.1%}",
    }
).hide(axis="index")

# %% [markdown]
# **交易含义**：评估夏普比率的提升时，需要权衡为此增加的换手。表中列出了换手率，尚未计入相应的交易成本。第 18 章将估算这部分成本。

# %% [markdown]
# <a id="practitioner-interpretation"></a>
#
# ### 实务解读

# %%
CI_STANDARD_ERRORS = 1.96  # 常用置信水平下的双侧标准正态乘数

selected_holdout_row = comparison_df.loc[comparison_df["Method"] == selected_method].iloc[0]
selected_ci_half_width = CI_STANDARD_ERRORS * float(selected_holdout_row["Sharpe SE (IID)"])
# 显示文字：留出期前选中的是 **`{selected_method}`**。其留出期夏普为 **`{selected_holdout_row['Sharpe Ratio']:.3f}`**。按 `{CI_STANDARD_ERRORS:.2f}` 个标准误，IID 近似区间向两侧各延伸 **`{selected_ci_half_width:.3f}`**。这个区间仅用来判断量级，不含多重比较修正，所以还须结合回撤和换手解读。
display(
    Markdown(
        f"The pre-holdout choice is **{selected_method}**. Its holdout Sharpe is "
        f"**{selected_holdout_row['Sharpe Ratio']:.3f}**, and at "
        f"{CI_STANDARD_ERRORS:.2f} standard errors the approximate IID interval reaches "
        f"**{selected_ci_half_width:.3f}** either side of it. The interval is a scale check, not "
        "a multiple-comparison adjustment, so drawdown and turnover remain essential diagnostics."
    )
)

# %% [markdown]
# <a id="8-equity-curves"></a>
#
# ## 8. 净值曲线

# %%
fig = go.Figure()

palette = ml4t_palette(4, categorical=True)
colors = dict(zip(allocation_methods, palette, strict=True))
for name, result in results.items():
    fig.add_trace(
        go.Scatter(
            x=result["dates"],
            y=result["cumulative_return"],
            mode="lines",
            name=name,
            line=dict(color=colors[name], width=2 if name == selected_method else 1.5),
        )
    )

fig.add_hline(y=1.0, line_dash="dot", line_color=COLORS["neutral"])

# 显示文字：四种配置方法在同一信号上的留出期表现
# 显示文字：日期
# 显示文字：累计收益
fig.update_layout(
    title="Four allocators on one signal, over the holdout",
    xaxis_title="Date",
    yaxis_title="Cumulative Return",
    height=550,
    legend=dict(orientation="h", x=0, y=1.08),
)
# 显示文字：留出期的四条累计收益路径，每种配置方法一条；留出期前选中的方法用粗线显示。
show_plotly_with_alt(
    fig,
    "Four cumulative return paths over the holdout, one per allocation method, with the allocator chosen before the holdout drawn thicker.",
)

# %% [markdown]
# **观察结果**：若要说明某一配置方法在相同信号的噪声之外确实增加价值，
# 应关注曲线能否持续拉开，而非短暂的尖峰。

# %% [markdown]
# <a id="9-drawdown-analysis"></a>
#
# ## 9. 回撤分析


# %%
fig = go.Figure()

for name, result in results.items():
    dd = portfolio_analyses[name].compute_drawdown_analysis()
    fig.add_trace(
        go.Scatter(
            x=result["dates"],
            y=dd.underwater_curve.to_numpy(),
            mode="lines",
            name=name,
            line=dict(color=colors[name], width=2 if name == selected_method else 1.5),
        )
    )

# 显示文字：四种配置方法在留出期的回撤曲线
# 显示文字：日期
# 显示文字：回撤
fig.update_layout(
    title="Underwater curves of the four allocators over the holdout",
    xaxis_title="Date",
    yaxis_title="Drawdown",
    height=400,
    yaxis_tickformat=".0%",
)
# 显示文字：留出期内四种方法各一条水下曲线，都位于零处或零以下，最深谷底都出现在窗口的前半段。
show_plotly_with_alt(
    fig,
    "Four underwater curves over the holdout, one per allocation method, each at or below zero "
    "and each with its deepest trough in the first half of the window.",
)

# %% [markdown]
# **交易含义**：如果能投入多少资金主要受投资者风险承受能力约束，那么
# 较小、较浅的回撤可能比夏普比率的细小差异更重要。

# %% [markdown]
# <a id="10-rolling-sharpe-ratio"></a>
#
# ## 10. 滚动夏普比率


# %%
fig = go.Figure()

for name, result in results.items():
    rolling = portfolio_analyses[name].compute_rolling_metrics(
        windows=[252],
        metrics=["sharpe"],
    )
    rs_raw = np.asarray(rolling.sharpe[252].to_list(), dtype=float)
    rs = np.concatenate(([np.nan], rs_raw[:-1])) if rs_raw.size else rs_raw
    fig.add_trace(
        go.Scatter(
            x=result["dates"],
            y=rs,
            mode="lines",
            name=name,
            line=dict(color=colors[name], width=2 if name == selected_method else 1.5),
        )
    )

fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])
fig.add_hline(
    y=1,
    line_dash="dot",
    line_color=COLORS["positive"],
    annotation_text="SR=1",
    annotation_position="bottom right",
)

# 显示文字：四种配置方法的一年滚动夏普比率
# 显示文字：日期
# 显示文字：夏普比率
fig.update_layout(
    title="Rolling one-year Sharpe ratio of the four allocators",
    xaxis_title="Date",
    yaxis_title="Sharpe Ratio",
    height=400,
)
# 显示文字：四条 252 日滚动夏普曲线随日期反复交叉，并以零和一处的水平线为参照。
show_plotly_with_alt(
    fig,
    "Four rolling 252-day Sharpe ratios against date, crossing each other repeatedly, with reference lines at zero and one.",
)

# %% [markdown]
# **观察结果**：滚动夏普诊断的是表现的持续性。单凭这个指标，不能定义市场状态
# 分类器，也不能在看过留出集后据此切换配置方法。

# %% [markdown]
# <a id="predeclared-volatility-regime-diagnostic"></a>
#
# ### 预先定义的波动状态诊断
#
# 状态阈值为 SPY 过去 63 日波动率的中位数，仅用截至选模期结束的数据估计。将冻结阈值应用到留出期日期，就能描述低波动与高波动观测上的表现，避免在留出集上拟合切换规则。


# %%
spy_trailing_vol = returns["SPY"].rolling(63).std() * np.sqrt(252)
regime_threshold = float(spy_trailing_vol.loc[:SELECTION_END].dropna().median())
regime_rows = []
for name, result in results.items():
    result_returns = pd.Series(result["returns"], index=pd.to_datetime(result["dates"]))
    aligned_vol = spy_trailing_vol.reindex(result_returns.index)
    for regime, mask in {
        "Lower volatility": aligned_vol <= regime_threshold,
        "Higher volatility": aligned_vol > regime_threshold,
    }.items():
        sliced = result_returns.loc[mask.fillna(False)]
        sliced_sharpe = (
            float(sliced.mean() / sliced.std(ddof=1) * np.sqrt(252))
            if len(sliced) > 1 and sliced.std(ddof=1) > 0
            else np.nan
        )
        regime_rows.append(
            {
                "Method": name,
                "Regime": regime,
                "Observations": len(sliced),
                "Annualized Sharpe": sliced_sharpe,
            }
        )

regime_comparison = pl.DataFrame(regime_rows).sort(["Regime", "Annualized Sharpe"], descending=True)
# 显示文字：冻结的年化波动率阈值为 **`{regime_threshold:.1%}`**。这些分组只用于描述，不据此重选配置方法。
display(
    Markdown(
        f"The frozen annualized-volatility threshold is **{regime_threshold:.1%}**. "
        "These slices are descriptive; no allocator is reselected from them."
    )
)
regime_comparison

# %% [markdown]
# 若有 $T$ 个日度观测、每年 $P=252$ 期，则在独立同分布近似下，年化夏普比率的标准误为：
#
# $$SE(\hat{SR}_{ann}) \approx \sqrt{\frac{P + \frac{\hat{SR}_{ann}^2}{2}}{T}}.$$
#
# 遇到序列依赖或在多种配置方法中挑优时，需要比这项 IID 量级核对更有力的推断。

# %% [markdown]
# <a id="11-relative-performance"></a>
#
# ## 11. 相对表现

# %%
# 计算相对于等权基准的表现
baseline_cum = results["Equal Weight"]["cumulative_return"]

fig = go.Figure()

for name, result in results.items():
    if name == "Equal Weight":
        continue

    # 对齐序列长度
    min_len = min(len(result["cumulative_return"]), len(baseline_cum))
    relative = result["cumulative_return"][:min_len] / baseline_cum[:min_len]

    fig.add_trace(
        go.Scatter(
            x=result["dates"][:min_len],
            y=relative,
            mode="lines",
            name=f"{name} / EW",
            line=dict(color=colors[name], width=2),
        )
    )

fig.add_hline(
    y=1.0,
    line_dash="dash",
    line_color=COLORS["neutral"],
    annotation_text="Equal-weight parity",
    annotation_position="bottom right",
)

# 显示文字：各优化配置的累计净值除以等权配置的累计净值
# 显示文字：日期
# 显示文字：相对收益
fig.update_layout(
    title="Each optimized allocator's cumulative return divided by equal weight's",
    xaxis_title="Date",
    yaxis_title="Relative Return",
    height=400,
)
# 显示文字：三条曲线以日期为横轴，分别表示各优化配置的累计净值与等权配置累计净值之比。虚线表示比值为 1。留出期的大部分时间里，三条曲线都高于这条虚线，其中最小方差配置的比值最高。
show_plotly_with_alt(
    fig,
    "Three ratio curves against date, each optimized allocation's cumulative return divided by "
    "equal weight's, with a dashed line at parity. Each of the three runs above parity for most "
    "of the holdout, the minimum-variance ratio highest.",
)

# %% [markdown]
# **读图方法**：高于平价线表示截至该日，该配置的复利表现领先
# 等权；低于平价线则是等权领先。不能只看最右端的终值：反复穿越平价线，说明领先关系在另一个样本中很容易反转；一直居于同一侧，则说明这个优势在各个阶段都得以保持。

# %% [markdown]
# <a id="12-reading-the-comparison-table"></a>
#
# ## 12. 解读比较表
#
# 全篇只在留出期之前作一次选择。随后的留出表回答这一已固定的选择能否泛化。也报告留出期内描述性排名的第一位供诊断，但绝不将它回填给绩效报告或执行引擎。

# %%
descriptive_leader = comparison_df.iloc[0]
selected_row = comparison_df.loc[comparison_df["Method"] == selected_method].iloc[0]
equal_row = comparison_df.loc[comparison_df["Method"] == "Equal Weight"].iloc[0]
selected_gap_vs_ew = float(selected_row["Sharpe Ratio"] - equal_row["Sharpe Ratio"])

# 显示文字：留出期之前选定的方法：`{selected_method}`
print(f"Selected before the holdout: {selected_method}")
# 显示文字：其留出期夏普比率：`{selected_row['Sharpe Ratio']:.3f}`
print(f"  its holdout Sharpe:            {selected_row['Sharpe Ratio']:.3f}")
# 显示文字：IID 标准误：`{selected_row['Sharpe SE (IID)']:.3f}`
print(f"  IID standard error:            {selected_row['Sharpe SE (IID)']:.3f}")
# 显示文字：与等权配置的差距：`{selected_gap_vs_ew:+.3f}`
print(f"  gap against equal weight:      {selected_gap_vs_ew:+.3f}")
# 显示文字：留出期最高夏普比率：`{descriptive_leader['Method']}`
print(f"Highest holdout Sharpe:        {descriptive_leader['Method']}")

# %% [markdown] tags=["results"]
# <a id="what-this-comparison-produced"></a>
#
# ### 本次比较的结果
#
# 四种配置方法、一个信号、一个留出期。四行仅在相同日期如何为相同的入选 ETF 分配资金上有区别，因此行与行之间的差距源自配置决策。
#
# 读夏普列时对照旁边三项信息。IID 标准误表示在当前样本量下，夏普估计有多不精确；多数行间差距都在这个量级以内。换手率表示为持有各自的权重需要交易多少，表中尚未扣费。`Selected pre-holdout` 标记说明在这些留出结果尚不存在时选了哪一种配置。这是全篇唯一的选择，也只有这一行的留出数值没有被用来选取该行。
#
# 分状态结果同样为描述性质。按进入留出期之前就冻结的波动率阈值切开数据，每个配置方法的两个夏普比率描述其条件表现，不会根据它们重新选择配置。

# %%
# 最终留出期描述表，排序仅为方便阅读，不用于选择
final_summary = (
    comparison_df[
        ["Method", "Selected pre-holdout", "Sharpe Ratio", "Annual Return", "Max Drawdown"]
    ]
    .reset_index(drop=True)
    .rename_axis("Rank")
)
final_summary.index = final_summary.index + 1
final_summary.style.format(
    {"Sharpe Ratio": "{:.3f}", "Annual Return": "{:.1%}", "Max Drawdown": "{:.1%}"}
)

# %% [markdown]
# <a id="13-holdout-tear-sheet-for-the-preselected-allocator---ml4t-diagnostic"></a>
#
# ## 13. 为预选配置方法生成留出期绩效报告：`ml4t-diagnostic`
#
# `ml4t-diagnostic` 将上面的指标和图形封装成可复用的绩效报告。报告只针对使用截至 2021 年的数据选出的配置，并以 SPY 为基准，使 alpha、beta 和信息比率等结果具有可解释的参照。
#
# 同一 `PortfolioTearSheet` 对象支持两种交付方式：
#
# - **内联显示**：先显示指标区块，再将各 Plotly 图作为单元格输出。`tear_sheet.show()` 可以一次完成，它会循环调用 `fig.show()`，但所发布的 PNG 全都没有替代文本，屏幕阅读器无法解释。逐幅显示则可分别附上图形说明。
# - **HTML**：`tear_sheet.save_html(path)` 写出一个独立文件，方便分享或归档；内容相同，只是打包形式适于分发。

# %%
selected_result = results[selected_method]

# 将 SPY 基准与已选配置方法的留出期日期索引对齐
spy_aligned = (
    pd.Series(returns["SPY"].values, index=returns.index)
    .reindex(pd.to_datetime(selected_result["dates"]))
    .dropna()
)
common_dates = pd.Index(selected_result["dates"]).intersection(spy_aligned.index)
selected_returns_aligned = pd.Series(
    selected_result["returns"], index=selected_result["dates"]
).loc[common_dates]
spy_aligned = spy_aligned.loc[common_dates]

selected_analysis = PortfolioAnalysis(
    returns=selected_returns_aligned.to_numpy(),
    benchmark=spy_aligned.to_numpy(),
    dates=common_dates,
    risk_free=0.0,
    periods_per_year=252,
)


def style_diagnostic_figures(figures: dict[str, go.Figure]) -> None:
    # 中文说明
    # 原地为仪表板图形应用 ML4T 样式，并调整图例可读性。
    """Apply ML4T styling and readable legends to dashboard figures in place."""
    diverging = ml4t_diverging()
    legend_figures = {
        "Cumulative Returns",
        "Rolling Sharpe Ratio",
        "Rolling Volatility",
        "Annual Returns",
    }
    for figure_name, diagnostic_figure in figures.items():
        show_legend = figure_name in legend_figures
        bottom_margin = 90 if figure_name == "Rolling Volatility" else 65
        diagnostic_figure.update_layout(
            template="ml4t",
            paper_bgcolor=COLORS["bg_light"],
            plot_bgcolor=COLORS["bg_light"],
            font=dict(color=COLORS["neutral"]),
            margin=dict(l=70, r=180 if show_legend else 90, t=80, b=bottom_margin),
            showlegend=show_legend,
            legend=dict(x=1.01, xanchor="left", y=1.0, yanchor="top"),
        )
        if figure_name == "Rolling Volatility":
            # 显示文字：日期
            diagnostic_figure.update_xaxes(title_text="Date", automargin=True)
        for trace in diagnostic_figure.data:
            if show_legend:
                trace.update(showlegend=True)
            if trace.type == "heatmap":
                trace.update(
                    colorscale=[
                        [0.0, diverging[0]],
                        [0.5, diverging[1]],
                        [1.0, diverging[2]],
                    ],
                    zmid=0,
                )


selected_tear_sheet = create_portfolio_dashboard(selected_analysis)
style_diagnostic_figures(selected_tear_sheet.figures)

# 显示文字：已为预选配置生成留出期绩效报告：`{selected_method}`
print(f"Holdout tear sheet generated for preselected allocator: {selected_method}")

# %%
DASHBOARD_ALT = {
    "Cumulative Returns": (
        "Cumulative return of the preselected allocator and of the SPY benchmark against date "
        "over the holdout."
    ),
    "Drawdown": (
        "The preselected allocator's underwater curve against date, filled to zero, showing the "
        "percentage below its own running peak, with the deepest point marked."
    ),
    "Rolling Sharpe Ratio": (
        "Two lines of rolling Sharpe ratio against date, over sixty-three and two hundred and "
        "fifty-two sessions, the shorter window swinging more widely than the longer one."
    ),
    "Rolling Volatility": (
        "Three lines of annualized rolling volatility against date, over twenty-one, "
        "sixty-three and two hundred and fifty-two sessions."
    ),
    "Rolling Beta": (
        "Rolling beta of the preselected allocator against SPY, plotted against date and shaded "
        "down to zero, with a dashed reference line at the market's own beta."
    ),
    "Annual Returns": (
        "Bars of the allocator's annual return by calendar year, with the benchmark's annual "
        "return marked as points and a line at zero."
    ),
    "Monthly Returns Heatmap": (
        "Heatmap of monthly return, years down the vertical axis and calendar months across "
        "with a compounded annual column at the right, each cell labelled with its return and "
        "coloured from red for losses to green for gains."
    ),
    "Returns Distribution": (
        "Histogram of the allocator's daily returns with a fitted normal density drawn over it "
        "and vertical reference lines in the left tail."
    ),
    "Top Drawdowns": (
        "Horizontal bars of drawdown depth for the five deepest episodes, one bar per episode, "
        "ordered deepest at the top and annotated with the depth reached."
    ),
}

display(HTML(f"<pre>{selected_tear_sheet.metrics.summary()}</pre>"))
for figure_name, diagnostic_figure in selected_tear_sheet.figures.items():
    show_plotly_with_alt(diagnostic_figure, DASHBOARD_ALT[figure_name])

# %%
# HTML 交付：将相同内容打包为独立文件。
output_dir = get_output_dir(17, "allocator_comparison")
output_dir.mkdir(parents=True, exist_ok=True)
selected_html_path = (
    output_dir
    / f"allocator_comparison_{selected_method.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('-', '_')}_tear_sheet.html"
)
selected_tear_sheet.save_html(selected_html_path, include_plotlyjs="cdn")
# 显示文字：留出期绩效报告已保存至 ML4T 输出目录：`{selected_html_path.name}`
print(f"Holdout tear sheet saved under the ML4T output directory: {selected_html_path.name}")
# 显示文字：已嵌入的图形：`{list(selected_tear_sheet.figures.keys())}`
print(f"  Figures embedded: {list(selected_tear_sheet.figures.keys())}")

# %% [markdown]
# <a id="14-execution-aware-holdout-replay-with-ml4t-backtest"></a>
#
# ## 14. 通过 ml4t-backtest 在留出期重放实际执行
#
# 按权重计算的毛收益比较单独衡量配置效应。本次重放则将留出期前选出的配置方法送入真实标准 OHLCV 数据，采用 NEXT_BAR 成交机制并计入佣金及滑点，不会根据留出期描述性排名更改方法。
#
# 这次重放用于诊断执行效果，不能据此声称四种配置的毛收益排名在扣费后仍成立。

# %% [markdown]
# <a id="strategy-wrapper-for-ml4t-backtest"></a>
#
# ### 为 ml4t-backtest 包装策略
#
# 该类将预先选定的配置方法适配到引擎 API。


# %%
def compute_target_weights(
    date_signals: pd.DataFrame,
    available_returns: pd.DataFrame,
    allocation_fn: Callable,
    allocation_name: str,
    allocation_window: int,
) -> dict[str, float]:
    # 中文说明
    # 为一个调仓日构建多空目标权重。
    """Build long/short target weights for one rebalance date."""
    target_weights: dict[str, float] = {}
    long_stocks = date_signals[date_signals["ml_signal"] > 0]["symbol"].tolist()
    short_stocks = date_signals[date_signals["ml_signal"] < 0]["symbol"].tolist()

    if long_stocks:
        if allocation_name == "Equal Weight":
            long_weights = equal_weight_allocation(long_stocks, len(long_stocks))
        else:
            long_weights = allocation_fn(available_returns, long_stocks, allocation_window)
        target_weights.update(long_weights)

    if short_stocks:
        if allocation_name == "Equal Weight":
            short_weights = equal_weight_allocation(short_stocks, len(short_stocks))
        else:
            short_weights = allocation_fn(available_returns, short_stocks, allocation_window)
        target_weights.update({k: -v for k, v in short_weights.items()})
    return target_weights


# %% [markdown]
# <a id="engine-strategy-class"></a>
#
# #### 引擎的策略类


# %%
class AllocatorComparisonStrategy(Strategy):
    # 中文说明
    # 通过 ml4t-backtest 的成交机制执行本次比较中的组合配置。
    """Apply comparison allocations through ml4t-backtest execution."""

    def __init__(
        self,
        assets,
        signals_df,
        allocation_fn,
        allocation_name,
        returns_df,
        allocation_window,
    ):
        self.signals_df = signals_df
        self.allocation_fn = allocation_fn
        self.allocation_name = allocation_name
        self.returns_df = returns_df
        self.allocation_window = allocation_window
        self.signal_dates = set(signals_df["timestamp"].unique())
        self.executor = TargetWeightExecutor(
            config=RebalanceConfig(
                min_trade_value=100.0,
                min_weight_change=0.01,
                allow_fractional=False,
                allow_short=True,
            )
        )

    def on_data(self, timestamp, data, context, broker):
        current_date = timestamp.date() if hasattr(timestamp, "timestamp") else timestamp
        if current_date not in self.signal_dates:
            return
        date_signals = self.signals_df[self.signals_df["timestamp"] == current_date]
        if date_signals.empty:
            return
        target_weights = compute_target_weights(
            date_signals,
            self.returns_df.loc[:current_date],
            self.allocation_fn,
            self.allocation_name,
            self.allocation_window,
        )
        if not target_weights:
            return
        orders = self.executor.execute(target_weights, data, broker)
        if orders:
            # 显示文字：[`{current_date}`] `{self.allocation_name}`：`{len(orders)}` 笔订单
            print(f"[{current_date}] {self.allocation_name}: {len(orders)} orders")


# %%
# 为 ml4t-backtest 准备标准 OHLCV 数据
first_engine_signal = pd.Timestamp(holdout_signals["timestamp"].min()).date()
prices_long = (
    etf_bars.filter(
        (pl.col("symbol").is_in(loaded_symbols))
        & (pl.col("timestamp") >= pl.lit(first_engine_signal))
    )
    .with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
    .sort(["timestamp", "symbol"])
)
vector_terminal_date = pd.Timestamp(returns.index.max()).date()
engine_terminal_date = pd.Timestamp(prices_long["timestamp"].max()).date()
if engine_terminal_date != vector_terminal_date:
    raise ValueError(
        f"Matched-horizon check failed: vector={vector_terminal_date}, engine={engine_terminal_date}"
    )
if sorted(prices_long["symbol"].unique().to_list()) != sorted(loaded_symbols):
    raise ValueError("Matched-universe check failed between vector and engine paths")
# 显示文字：对齐的期限与资产池：final_signal=`{pd.Timestamp(holdout_signals['timestamp'].max()).date()}`，终点=`{vector_terminal_date}`，资产=`{len(loaded_symbols)}`
print(
    "Matched horizon and universe: "
    f"final_signal={pd.Timestamp(holdout_signals['timestamp'].max()).date()}, "
    f"terminal={vector_terminal_date}, assets={len(loaded_symbols)}"
)

bar_integrity = prices_long.select(
    (pl.col("open") == pl.col("close")).all().alias("all_open_equals_close"),
    (pl.col("high") == pl.col("close")).all().alias("all_high_equals_close"),
    (pl.col("low") == pl.col("close")).all().alias("all_low_equals_close"),
    pl.col("volume").n_unique().alias("unique_volume_values"),
).row(0, named=True)
if (
    bar_integrity["all_open_equals_close"]
    or bar_integrity["all_high_equals_close"]
    or bar_integrity["all_low_equals_close"]
    or bar_integrity["unique_volume_values"] <= 1
):
    raise ValueError(f"Engine feed failed canonical OHLCV integrity checks: {bar_integrity}")
# 显示文字：标准 OHLCV 数据完整性：`{bar_integrity}`
print(f"Canonical OHLCV integrity: {bar_integrity}")

# %%
# 创建 DataFeed
feed = DataFeed(prices_df=prices_long)

# 对留出期前已冻结的配置方法运行考虑实际执行的回测
selected_fn = allocation_methods[selected_method]

# 显示文字：正在通过 ml4t-backtest 运行预选的 `{selected_method}`……
print(f"\nRunning preselected {selected_method} through ml4t-backtest...")

# %%
# 将信号日期转换为所需格式
signals_with_dates = holdout_signals.copy()
signals_with_dates["timestamp"] = signals_with_dates["timestamp"].apply(
    lambda x: pd.Timestamp(x).date()
)

strategy = AllocatorComparisonStrategy(
    assets=loaded_symbols,
    signals_df=signals_with_dates,
    allocation_fn=selected_fn,
    allocation_name=selected_method,
    returns_df=returns,
    allocation_window=ALLOCATION_WINDOW,
)

engine = Engine(
    feed=feed,
    strategy=strategy,
    config=BacktestConfig(
        initial_cash=100_000,
        execution_mode=ExecutionMode.NEXT_BAR,
        commission_type=CommissionType.PERCENTAGE,
        commission_rate=COMMISSION_RATE,
        slippage_type=SlippageType.PERCENTAGE,
        slippage_rate=SLIPPAGE_RATE,
        allow_short_selling=True,
    ),
)

ml4t_results = engine.run()

# %%
# 显示文字：`{selected_method}` 在留出期考虑执行机制的重放结果：
print(f"Execution-aware holdout replay of {selected_method}:")
# 显示文字：最终价值：$`{ml4t_results['final_value']:,.2f}`
print(f"Final Value:     ${ml4t_results['final_value']:,.2f}")
# 显示文字：总收益率：`{ml4t_results['total_return_pct']:.2f}`%
print(f"Total Return:    {ml4t_results['total_return_pct']:.2f}%")
# 显示文字：夏普比率：`{ml4t_results['sharpe']:.3f}`
print(f"Sharpe Ratio:    {ml4t_results['sharpe']:.3f}")
# 显示文字：最大回撤：`{ml4t_results['max_drawdown_pct']:.2f}`%
print(f"Max Drawdown:    {ml4t_results['max_drawdown_pct']:.2f}%")
# 显示文字：成交笔数：`{len(ml4t_results['fills'])}`
print(f"Order Fills:     {len(ml4t_results['fills'])}")
print(f"Round-Trips:     {ml4t_results['num_trades']}")
# 显示文字：佣金总额：$`{ml4t_results['total_commission']:,.2f}`
print(f"Total Commission: ${ml4t_results['total_commission']:,.2f}")
# 显示文字：滑点总额：$`{ml4t_results['total_slippage']:,.2f}`
print(f"Total Slippage:   ${ml4t_results['total_slippage']:,.2f}")

# 与基于权重的模拟比较
weight_result = results[selected_method]
# 显示文字：与权重模拟的对照结果：
print("\nComparison with Weight-Based Simulation:")
weight_total_return = float(weight_result["metrics"].get("total_return", 0.0))
# 显示文字：权重模拟收益率：`{weight_total_return * 100:.2f}`%
print(f"  Weight-Based Return: {weight_total_return * 100:.2f}%")
# 显示文字：ml4t-backtest 收益率：`{ml4t_results['total_return_pct']:.2f}`%
print(f"  ml4t-backtest Return: {ml4t_results['total_return_pct']:.2f}%")
print(f"  Difference: {ml4t_results['total_return_pct'] - weight_total_return * 100:.2f}%")
# 显示文字：执行重放呈现所配置成本和成交时序的合并效应；
print(
    "\nThe execution replay reports the combined effect of its configured costs and fill schedule;"
)
# 显示文字：本篇没有将收益差额分解到各项机制。
print("this notebook does not attribute the return difference to individual mechanisms.")

# %% [markdown]
# **观察结果**：执行重放只用于诊断预选配置。由于
# 引擎同时应用所设的成本和成交时序，本篇既不声称独立识别佣金、滑点或成交时点各自的贡献，也没有对全部方法在扣除执行成本后重新排名。

# %% [markdown]
# <a id="when-to-use-each-approach"></a>
#
# ### 两种方法分别适用于什么场景
#
# | 方法 | 用途 |
# |----------|----------|
# | **基于权重的模拟** | 选择方法、快速比较、单独衡量配置方法的影响 |
# | **ml4t-backtest** | 执行成本建模、成交诊断、策略验证 |
#
# 基于权重的模拟适合本例的受控比较，原因如下：
# - 所有方法采用相同的执行假设
# - 比较的目的是单独衡量配置方法的影响
# - 比较多种方法时运行更快
#
# 验证策略时，若需考虑交易执行，应使用 ml4t-backtest，原因如下：
# - 可基于实际 OHLCV 行情柱对交易执行建模
# - 可计入佣金和滑点的影响
# - 可跟踪仓位并管理风险
# - 为接入实盘系统提供了路径

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **同一信号用四种方式分配，会产生四种结果。** 标的选择决定持有什么，配置决定各持多少；配置绝非细枝末节，这四行之间的全部差别都来自它。
# 2. **估计协方差的方法需要承受相应估计误差。** 最小方差与 HRP 均读取二阶矩，等权和波动率倒数则很少或完全不依赖协方差结构。这项估计值不值得其误差，取决于资产池的宽度与具体样本；本次排序是本次实验的事实，并非这些方法的普遍名次。
# 3. **只选一次，且须在评估窗口开启前选。** 留出前的数据决定选什么，留出期只检验这个选择后来的表现。如果先读留出表再挑第一行，留出集就成了第二个选模窗口，再也没有独立数据可检验这一选择。
# 4. **表中标准误描述单个估计的精度。** 它给出在此观测数下，各配置自身的夏普比率估得有多准，却不能说明两种方法是否有差异。差值的不确定性取决于 $\text{Var}(S_1) + \text{Var}(S_2) - 2\,\text{Cov}(S_1, S_2)$。四种方法按同一信号、在同一日期持有相同资产，协方差项不为零，不能直接从两个夏普水平各自的区间看出差异的不确定性。应使用配对区块自助法：按日期块重抽，在相同的重抽日期上重算两个夏普，再观察其差值分布。要抽连续区块而非单天，因为日收益存在序列相关，表中的 IID 公式未将其纳入。
# 5. **毛收益表隐藏了换手所需的成本。** 若某策略提升夏普却要付出两倍交易量，必须先为这些交易定价，才能证明改善真实存在。第 18 章将完成这一步。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 只有一个资产池、一个信号、一个选模区间和一个留出期。换一个分割日，信号就要重新拟合，所选的配置方法也可能改变。
# - 四方法对照表未扣佣金与滑点。只有预选配置进入执行引擎重放，且同时应用成本及下一价格柱成交规则，因此不能分解两者影响。
# - 资产池使用目前存在的固定基金名单，并回溯应用到整个样本。
#
# **下一篇**：[`11_dl_portfolio_allocation`](11_dl_portfolio_allocation.ipynb) 不再依赖既定配置规则，
# 而用网络直接从收益序列中学习权重。
