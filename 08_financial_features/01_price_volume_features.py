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
# <a id="price-and-volume-feature-families"></a>
#
# # 价格与成交量特征族
#
# **第 8 章：特征工程**
# **对应小节**：8.2 - 价格衍生特征
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本笔记本演示如何从单一资产的历史价格和成交量中构建**核心特征族**。这些特征是大多数量化策略的基础，适用于所有可交易标的。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 理解基于价格和成交量数据的核心特征族
# 2. 实现特征时显式保证时序正确（排序、窗口对齐）
# 3. 根据横截面或时间序列用途选择合适的归一化方法
# 4. 比较波动率估计量（收盘到收盘、Parkinson、Garman-Klass、Yang-Zhang）
# 5. 构建波动率状态特征（波动率比值、百分位排名、十分位分组）
# 6. 避免特征构建中常见的数据泄漏
#
# <a id="feature-families-covered"></a>
#
# ## 本笔记本涵盖的特征族
#
# | 特征族 | 代表性特征 | 主要用途 |
# |--------|------------------------|--------------|
# | **收益率与期限** | 简单收益率、对数收益率、跳过最近 1 日的收益率、累计收益率 | 基础信号 |
# | **趋势与反转** | 均线距离、回归斜率、价格偏离均线的距离 | 动量/均值回归 |
# | **波动率** | CC、Parkinson、GK、YZ、波动率的波动率 | 风险缩放 |
# | **波动率状态** | 波动率比值、百分位排名、十分位分组 | 按市场状态调整信号 |
# | **成交量与流动性** | 美元成交额、相对成交量、VWAP | 交易容量信号 |
# | **风险** | VaR、CVaR、尾部比率 | 确定头寸规模 |
# | **横截面** | 排名、z 分数 | 在投资标的池内归一化 |
#
# <a id="data-policy"></a>
#
# ## 数据使用原则
#
# 所有示例均使用**真实 ETF 数据**（不使用合成数据）。

# %%
# 中文说明
# 价格与成交量特征族：从单一资产的历史价格和成交量中构建的核心特征族。
"""Price and Volume Feature Families: the core feature families derived from a single asset's price and volume history."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from utils.paths import get_chapter_dir
from utils.style import (  # 导入 utils.style 会将 ml4t 设为 Plotly 的默认模板
    COLORS,
    show_plotly_with_alt,
    show_with_alt,
)

# %% tags=["parameters"]
SEED = 42
START_DATE = "2015-01-01"
# 成交量图中标出的阈值也用于检测成交量尖峰，以 z 分数为单位。
VOLUME_SPIKE_CUT = 2.0

# %% [markdown]
# <a id="feature-discovery-with-ml4t-engineer"></a>
#
# ## 使用 ml4t-engineer 查找特征
#
# 在手动构建特征之前，先看看 `ml4t-engineer` 库提供了什么。注册表提供 120 个经过验证的预置特征，第 8-12 章的案例研究笔记本都会用到这些特征。
#
# 有关整个库生态（数据加载器、特征计算、评估工具）的完整介绍，请参见第 7 章的 `10_ml4t_library_ecosystem`。

# %%
from ml4t.engineer import compute_features
from ml4t.engineer.core.registry import get_registry

registry = get_registry()
all_features = registry.list_all()

# 按类别列出特征
categories = {}
for name in all_features:
    metadata = registry.get(name)
    categories.setdefault(metadata.category, []).append(name)

# 显示文字：可用特征总数：`{len(all_features)}`
print(f"Total features available: {len(all_features)}\n")
print("Features by category:")
for cat, feats in sorted(categories.items()):
    examples = ", ".join(feats[:4])
    suffix = ", ..." if len(feats) > 4 else ""
    print(f"  {cat:20s}: {len(feats):3d}  ({examples}{suffix})")

# %% [markdown]
# <a id="feature-metadata"></a>
#
# ### 特征元数据
#
# 注册表中的每个条目都带有自说明的元数据，包括公式、参数、输入类型和描述。因此，无须阅读源代码就能查找特征并了解其用途。

# %%
rsi_meta = registry.get("rsi")
print(f"Feature:     {rsi_meta.name}")
print(f"Category:    {rsi_meta.category}")
print(f"Formula:     {rsi_meta.formula}")
print(f"Parameters:  {rsi_meta.parameters}")
# 显示文字：输入类型：  `{rsi_meta.input_type}`
print(f"Input type:  {rsi_meta.input_type}")

# %% [markdown]
# <a id="quick-computation"></a>
#
# ### 快速计算
#
# `compute_features()` 接受由特征名称（使用默认参数）或字典（自定义参数）组成的列表。各案例研究笔记本都会用到它。为便于教学，以下各节展示手动实现。

# %%
from data import load_etfs

spy_quick = load_etfs().filter(pl.col("symbol") == "SPY").sort("timestamp").tail(500)

result = compute_features(spy_quick, ["rsi", "atr", "sma"])
new_cols = [c for c in result.columns if c not in spy_quick.columns]
# 显示文字：已计算 `{len(new_cols)}` 个特征列：`{new_cols}`
print(f"Computed {len(new_cols)} feature columns: {new_cols}")
result.select(["timestamp", "close"] + new_cols).tail(5)

# %% [markdown]
# 后续笔记本先手动构建这些特征，说明其经济含义和实现细节，再使用注册表构建生产流水线。

# %% [markdown]
# <a id="data-loading-and-sorting"></a>
#
# ## 数据加载与排序
#
# **关键要求**：所有滚动或窗口运算都要求数据按时间先后排列。我们在加载数据时统一排序一次，不依赖各项运算隐式排序。

# %%
# 加载数据，先按标的代码、再按时间戳排序（对 .over() 运算至关重要）
etfs = load_etfs().sort(["symbol", "timestamp"])

# 按日期范围筛选
etfs = etfs.filter(pl.col("timestamp") >= datetime.strptime(START_DATE, "%Y-%m-%d"))

# 单资产演示使用 SPY
spy = etfs.filter(pl.col("symbol") == "SPY").sort("timestamp")

# 横截面演示选取部分流动性好的 ETF
cs_symbols = ["SPY", "QQQ", "IWM", "TLT", "GLD", "XLF", "XLE", "XLK"]
cs_etfs = etfs.filter(pl.col("symbol").is_in(cs_symbols)).sort(["symbol", "timestamp"])

# 显示文字：SPY：`{len(spy):,}` 行
print(f"SPY: {len(spy):,} rows")
# 显示文字：横截面标的池：`{len(cs_etfs):,}` 行，`{cs_etfs['symbol'].n_unique()}` 个标的
print(f"Cross-sectional universe: {len(cs_etfs):,} rows, {cs_etfs['symbol'].n_unique()} symbols")
# 显示文字：日期范围：`{spy['timestamp'].min()}` 至 `{spy['timestamp'].max()}`
print(f"Date range: {spy['timestamp'].min()} to {spy['timestamp'].max()}")

# %% [markdown]
# <a id="returns-and-horizons"></a>
#
# ## 收益率与期限
#
# 收益率是所有动量特征的基础。主要形式如下：
#
# | 形式 | 公式 | 用途 |
# |---------|---------|----------|
# | 简单收益率 | $(P_t - P_{t-h}) / P_{t-h}$ | 标准动量 |
# | 对数收益率 | $\ln(P_t / P_{t-h})$ | 可跨期相加 |
# | 跳过最近 1 日的动量 | $r_{t-1:t-h}$ | 规避市场微观结构噪声 |
# | 累计收益率 | $\sum_{i=0}^{h} r_{t-i}$ | 多期信号 |

# %% [markdown]
# <a id="manual-implementation-teaching"></a>
#
# ### 手动实现（教学用）
#
# 了解收益率的具体计算方法。


# %%
def compute_returns_manual(df: pl.DataFrame, horizons: list[int]) -> pl.DataFrame:
    # 中文说明
    # 仅使用 Polars 计算多个期限的收益率。
    #
    # 注意：此实现用于教学。生产环境请使用 ml4t-engineer。
    """
    Compute returns for multiple horizons using pure Polars.

    Note: This is for teaching. Use ml4t-engineer in production.
    """
    return_exprs = []

    for h in horizons:
        # 简单收益率
        return_exprs.append(pl.col("close").pct_change(h).alias(f"ret_{h}d"))
        # 对数收益率
        return_exprs.append(
            (pl.col("close").log() - pl.col("close").log().shift(h)).alias(f"logret_{h}d")
        )

    return df.with_columns(return_exprs)


# 只调用一次 with_columns 以提高效率
returns_df = compute_returns_manual(spy, horizons=[1, 5, 21])

# 显示文字：已计算的收益率特征：
print("Return features computed:")
returns_df.select(["timestamp", "close", "ret_1d", "ret_5d", "ret_21d"]).tail(10)

# %% [markdown]
# <a id="skip-1-momentum"></a>
#
# ### 跳过最近 1 日的动量
#
# 跳过最近一个交易日，以规避市场微观结构引起的反转（买卖价跳动）。
#
# $$\text{Skip-1 Momentum}_{21d} = \frac{P_{t-1}}{P_{t-21}} - 1$$

# %%
# 跳过最近 1 日的动量：先用 shift(1) 移位，再计算该期限的收益率
skip1_df = spy.with_columns(
    [
        # 标准 21 日动量
        pl.col("close").pct_change(21).alias("mom_21d"),
        # 跳过最近 1 日：以前一交易日的收盘价为分子
        ((pl.col("close").shift(1) / pl.col("close").shift(21)) - 1).alias("mom_21d_skip1"),
    ]
)

# 查看相关性：两个序列应高度相关，但不完全相同
correlation = skip1_df.drop_nulls().select(
    [pl.corr("mom_21d", "mom_21d_skip1").alias("correlation")]
)
# 显示文字：标准动量与跳过最近 1 日的动量之间的相关系数：`{correlation[0, 0]:.4f}`
print(f"Correlation between standard and skip-1 momentum: {correlation[0, 0]:.4f}")

# %% [markdown]
# **解读**：上面输出的相关系数很接近 1，说明两个序列在这段期限内包含的信息十分相似。跳过最近 1 日可以剔除最后一个交易日的微观结构噪声（买卖价跳动）。因此，对于每日调仓且最近收盘价噪声最大的策略，应优先采用这种动量。

# %% [markdown]
# <a id="session-based-returns"></a>
#
# ### 按交易时段划分的收益率
#
# 将收益率分解为隔夜（跳空）和日内两部分：
#
# - **隔夜收益率**：$\frac{Open_t}{Close_{t-1}} - 1$
# - **日内收益率**：$\frac{Close_t}{Open_t} - 1$

# %%
session_df = spy.with_columns(
    [
        # 隔夜（跳空）
        ((pl.col("open") / pl.col("close").shift(1)) - 1).alias("overnight_ret"),
        # 日内
        ((pl.col("close") / pl.col("open")) - 1).alias("intraday_ret"),
        # 总收益率，供对照
        pl.col("close").pct_change().alias("total_ret"),
    ]
)

# 验证分解关系：(1 + overnight) * (1 + intraday) ≈ (1 + total)
session_df = session_df.with_columns(
    ((1 + pl.col("overnight_ret")) * (1 + pl.col("intraday_ret")) - 1).alias("reconstructed")
)

# 显示文字：按交易时段分解的收益率：
print("Session return decomposition:")
session_df.select(
    ["timestamp", "overnight_ret", "intraday_ret", "total_ret", "reconstructed"]
).tail(10)

# %% [markdown]
# <a id="trend-and-reversal-features"></a>
#
# ## 趋势与反转特征
#
# 这些特征描述当前价格相对于历史走势的位置。
#
# | 特征 | 信号类型 | 解读 |
# |---------|-------------|----------------|
# | 均线距离 | 趋势 | >0 看涨，<0 看跌 |
# | 回归斜率 | 趋势强度 | 越陡 = 趋势越强 |
# | 短期反转 | 均值回归 | 超卖/超买 |

# %% [markdown]
# <a id="ma-distance-volatility-scaled"></a>
#
# ### 均线距离（按波动幅度缩放）
#
# 原始均线距离随价格水平而变化。按波动幅度缩放后，得到的标准化信号可在不同资产和不同时期之间比较。
#
# $$\text{MA Distance} = \frac{P_t - SMA_{21}}{ATR_{21}}$$

# %%
from ml4t.engineer.features.volatility import atr

# 按 ATR 缩放的均线距离
ma_df = spy.with_columns(
    [
        pl.col("close").rolling_mean(21).alias("sma_21"),
        atr("high", "low", "close", period=21).alias("atr_21"),
    ]
).with_columns(
    [
        # 原始距离（无法跨资产比较）
        (pl.col("close") - pl.col("sma_21")).alias("ma_dist_raw"),
        # 按波动幅度缩放（标准化）
        ((pl.col("close") - pl.col("sma_21")) / pl.col("atr_21")).alias("ma_dist_scaled"),
    ]
)

# %%
# 绘制均线距离
fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["SPY Close with SMA(21)", "Raw MA Distance", "Vol-Scaled MA Distance"],
    vertical_spacing=0.08,
)

n = 252  # 最近一年
fig.add_trace(
    go.Scatter(x=ma_df["timestamp"].to_list()[-n:], y=ma_df["close"].to_list()[-n:], name="Close"),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=ma_df["timestamp"].to_list()[-n:],
        y=ma_df["sma_21"].to_list()[-n:],
        name="SMA(21)",
        line=dict(dash="dash"),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=ma_df["timestamp"].to_list()[-n:],
        y=ma_df["ma_dist_raw"].to_list()[-n:],
        name="Raw",
        fill="tozeroy",
    ),
    row=2,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=ma_df["timestamp"].to_list()[-n:],
        y=ma_df["ma_dist_scaled"].to_list()[-n:],
        name="Vol-Scaled",
        fill="tozeroy",
    ),
    row=3,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=2, col=1)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=3, col=1)

# 显示文字：价格 ($)
fig.update_yaxes(title_text="Price ($)", row=1, col=1)
fig.update_yaxes(title_text="Distance ($)", row=2, col=1)
# 显示文字：距离（以 ATR 为单位）
fig.update_yaxes(title_text="Distance (ATR units)", row=3, col=1)
# 显示文字：日期
fig.update_xaxes(title_text="Date", row=3, col=1)
# 显示文字：SPY 收盘价、原始均线距离及以 ATR 为单位的均线距离
fig.update_layout(height=600, title="SPY close, raw MA distance, and MA distance in ATR units")
# 显示文字：三幅子图上下排列，共用覆盖 2025 年的日期轴。上图将 SPY 收盘价与虚线表示的简单移动平均线对照：价格在三四月间下探，随后一路攀升至年底。中图以零值虚线为基准，用填色表示两者以美元计的原始距离；四月价格触底时负向偏离最深，五月正向偏离最大。下图用蓝绿色填色表示同一距离除以 ATR 后的结果。它与中图的正负号相同，在相同日期穿过零线，但计量单位由美元变为 ATR，各峰值的相对高度也随之改变：最深的谷底与中图一样出现在四月低点，最高点则从五月变为九月。
show_plotly_with_alt(
    fig,
    (
        "Three stacked panels sharing a date axis across 2025. The top panel plots the SPY "
        "close against a dashed simple moving average: a dip in March and April, then a "
        "climb to the end of the year. The middle panel fills the raw distance between the "
        "two in dollars around a dashed zero line, at its deepest below zero at the April "
        "low and at its highest in May. The bottom panel fills the same distance divided "
        "by ATR, in a teal that keeps the middle panel's sign and crosses zero on the same "
        "days but is scaled in ATR units rather than dollars, and whose peaks are at "
        "different relative heights: its deepest trough is the April low as in the middle "
        "panel, while its highest point is in September rather than May."
    ),
)

# %%
# 检验以 ATR 为除数对曲线的实际影响，不预设结果。
_win = ma_df.tail(n)
_atr, _raw, _scaled = _win["atr_21"], _win["ma_dist_raw"], _win["ma_dist_scaled"]
# 显示文字：窗口内 ATR(21) 的范围：`{_atr.min():.2f}` 至 `{_atr.max():.2f}`，最大值为最小值的 `{_atr.max() / _atr.min():.1f}` 倍
print(
    f"ATR(21) over the window: {_atr.min():.2f} to {_atr.max():.2f}, a {_atr.max() / _atr.min():.1f}x spread"
)
# 显示文字：两幅子图数值同号的天数占比：`{(_raw.sign() == _scaled.sign()).mean():.3f}`
print(f"days the two panels agree on sign: {(_raw.sign() == _scaled.sign()).mean():.3f}")
# 显示文字：以美元计的正向距离最大时的日期：   `{_win['timestamp'][_raw.arg_max()]}`
print(f"largest positive distance in dollars:   {_win['timestamp'][_raw.arg_max()]}")
# 显示文字：以 ATR 为单位的正向距离最大时的日期： `{_win['timestamp'][_scaled.arg_max()]}`
print(f"largest positive distance in ATR units: {_win['timestamp'][_scaled.arg_max()]}")

# %% [markdown]
# 在窗口内的每一天，下图与中图的数值都同号，穿过零线的日期也相同，但下图并非同一条曲线的重绘。窗口内 ATR 本身也在变化，最大值与最小值之比如上所示。因此每天的除数不同，曲线各点的相对高度也随之变化：以美元计和以 ATR 为单位的最大正向距离出现在不同月份，因为市场平静期以美元计较小的变动，相对于当时的典型波幅来衡量，反而更大。
#
# 这正是缩放的目的。以美元计的距离无法跨资产或跨市场状态比较：标的价格越高，距离就越大，波动越剧烈，距离还会更大。以 ATR 为单位的距离则将价格变动幅度与平时的波幅相比较，对任何标的都有相同的含义。


# %% [markdown]
# <a id="rolling-regression-slope"></a>
#
# ### 滚动回归斜率
#
# 与仅根据两个端点计算的收益率相比，滚动窗口内的普通最小二乘（OLS）斜率能更稳健地衡量趋势强度。它利用了所有中间价格，对起点或终点的异常值不那么敏感。
#
# 对于满足 $x = [0, 1, \ldots, n-1]$ 的等间隔数据：
#
# $$\hat\beta = \frac{\text{Cov}(x, P)}{\text{Var}(x)}$$
#
# 我们用平均价格归一化，得到可跨资产比较的百分比斜率。


# %%
def rolling_regression_slope(
    df: pl.DataFrame,
    price_col: str = "close",
    period: int = 21,
) -> pl.DataFrame:
    # 中文说明
    # 用平均价格归一化的滚动 OLS 斜率。
    """Rolling OLS slope, normalized by mean price."""
    return df.with_columns(
        pl.col(price_col)
        .rolling_map(
            lambda s: np.polyfit(np.arange(len(s)), s.to_numpy(), 1)[0] / s.mean() * len(s),
            window_size=period,
            min_samples=period,
        )
        .alias(f"slope_{period}d")
    )


slope_df = rolling_regression_slope(spy, period=21)
# 显示文字：滚动回归斜率（归一化后的 21 日变动幅度，单位为 %）：
print("Rolling regression slope (normalized %-change over 21d):")
slope_df.select(["timestamp", "close", "slope_21d"]).tail(10)

# %% [markdown]
# <a id="short-term-reversal"></a>
#
# ### 短期反转
#
# 从几天的时间跨度来看，最近下跌的资产往往会上涨，反之亦然。这一现象与动量互为补充。
#
# $$\text{Reversal} = -r_{1d}$$

# %%
reversal_df = spy.with_columns(
    [
        pl.col("close").pct_change(1).alias("ret_1d"),
        (-pl.col("close").pct_change(1)).alias("reversal_1d"),
        # 将反转信号转换为 z 分数，以便比较
        (
            (-pl.col("close").pct_change(1) - (-pl.col("close").pct_change(1)).rolling_mean(63))
            / (-pl.col("close").pct_change(1)).rolling_std(63)
        ).alias("reversal_zscore"),
    ]
)

# 显示文字：短期反转特征：
print("Short-term reversal features:")
reversal_df.select(["timestamp", "close", "ret_1d", "reversal_1d"]).tail(10)

# %% [markdown]
# <a id="directional-persistence-distance-to-ma-in-atr-units"></a>
#
# ### 方向持续性：以 ATR 为单位的均线距离
#
# 这里扩展了上文**均线距离（按波动幅度缩放）**中的特征，参数和解读均有所不同。上文使用快速均线，配以相同长度的 ATR 窗口，衡量*当前*偏离程度。这里以反应较慢的均线为基准，配以较短的 ATR 窗口，刻画*方向持续性*，即价格沿趋势偏离该基准有多远。
#
# $$\text{dist-to-ma-atr} = \frac{P_t - MA_{50}}{ATR_{14}}$$
#
# 这里使用以价格为单位的 ATR 进行归一化，并未用它估计波动率。下文的**波动率特征**将说明这一区别。

# %%
dist_ma_df = spy.with_columns(
    [
        pl.col("close").rolling_mean(50).alias("ma_50"),
        atr("high", "low", "close", period=14).alias("atr_14"),
    ]
).with_columns(
    ((pl.col("close") - pl.col("ma_50")) / pl.col("atr_14").clip(1e-10, None)).alias(
        "dist_to_ma_atr"
    ),
)

# 显示文字：以 ATR 为单位的均线距离：
print("Distance to MA in ATR units:")
dist_ma_df.select(["timestamp", "close", "ma_50", "atr_14", "dist_to_ma_atr"]).tail(10)

# %% [markdown]
# 数值超出 $\pm 3$ 表明价格沿单一方向的偏离已达极端水平。这一特征既适合作为信号（在极端水平逆势交易），也适合作为状态变量（根据趋势背景调整反应更快的信号）。

# %% [markdown]
# <a id="volatility-features"></a>
#
# ## 波动率特征
#
# 波动率在以下应用中至关重要：
# - **风险缩放**：根据波动率调整信号
# - **确定头寸规模**：凯利准则、风险平价
# - **市场状态识别**：区分高波动与低波动环境
#
# <a id="estimator-efficiency-comparison"></a>
#
# ### 估计量效率比较
#
# | 估计量 | 效率 | 最适用场景 |
# |-----------|------------|----------|
# | 收盘到收盘 | 1× | 基准 |
# | Parkinson（H-L） | ~5× | 仅使用最高价和最低价 |
# | Garman-Klass | ~7× | 完整 OHLC 数据 |
# | Yang-Zhang | ~8–14× | 综合表现最佳 |

# %% [markdown]
# <a id="realized-volatility-close-to-close"></a>
#
# ### 已实现波动率（收盘到收盘）
#
# $$\sigma_{CC} = \sqrt{252} \times \text{std}(r_t)$$

# %%
from ml4t.engineer.features.volatility import realized_volatility, yang_zhang_volatility

vol_df = spy.with_columns(
    pl.col("close").pct_change().alias("ret"),
).with_columns(
    [
        # 收盘到收盘（年化）；realized_volatility 的输入应为收益率，而非价格
        realized_volatility("ret", period=21, annualize=True).alias("vol_cc_21"),
        # Yang-Zhang（效率最高）
        yang_zhang_volatility("open", "high", "low", "close", period=21, annualize=True).alias(
            "vol_yz_21"
        ),
    ]
)

# 显示文字：波动率比较：
print("Volatility comparison:")
vol_df.select(["timestamp", "close", "vol_cc_21", "vol_yz_21"]).tail(10)

# %% [markdown]
# <a id="range-based-estimators"></a>
#
# ### 基于价格区间的估计量
#
# 基于价格区间的估计量利用 OHLC 数据，效率远高于收盘到收盘估计量。主要公式如下：
#
# **Parkinson (1980)** 仅使用最高价和最低价所界定的区间：
#
# $$\hat{\sigma}^2_P = \frac{1}{4 \ln 2} (\ln H_t - \ln L_t)^2$$
#
# **Garman-Klass (1980)** 还纳入了开盘价和收盘价信息：
#
# $$\hat{\sigma}^2_{GK} = \tfrac{1}{2} (\ln H_t - \ln L_t)^2 - (2\ln 2 - 1)(\ln C_t - \ln O_t)^2$$
#
# **注意**：ATR（平均真实波幅）衡量的是以美元计的价格*波幅*，而非以收益率衡量的*波动率*。ATR 可用于设置止损位和归一化，但它并不是波动率估计量。

# %% [markdown]
# 下面比较四种估计量及其各自的优势。效率列给出文献发表的渐近方差比，以收盘到收盘估计量为基准。各篇论文均假设价格服从无漂移的几何布朗运动且不存在隔夜跳空，据此推导出这些比值。本笔记本并未实测这些比值；它们说明了为什么值得使用区间估计量，而下文的图则展示了将这一假设用于真实数据的代价。叠加图的图例读取同一组数值，因此表格与图例必然一致。

# %%
# 列名、标签、文献给出的相对收盘到收盘估计量的效率、所需价格
ESTIMATORS = [
    ("vol_cc", "Close-to-Close", 1.0, "close"),
    ("vol_parkinson", "Parkinson", 5.2, "high, low"),
    ("vol_gk", "Garman-Klass", 7.4, "open, high, low, close"),
    ("vol_yz", "Yang-Zhang", 8.4, "open, high, low, close"),
]

# 显示文字：`{'Estimator':<16}``{'Efficiency vs CC':>18}`   所需价格
print(f"{'Estimator':<16}{'Efficiency vs CC':>18}   Prices required")
for _col, _label, _eff, _inputs in ESTIMATORS:
    print(f"{_label:<16}{_eff:>17.1f}x   {_inputs}")


# %%
# 教学用手动实现
def parkinson_vol(period: int = 21) -> pl.Expr:
    # 中文说明
    # 基于价格区间的 Parkinson 波动率（年化）。
    """Parkinson range-based volatility (annualized)."""
    log_hl_sq = ((pl.col("high").log() - pl.col("low").log()) ** 2) / (4 * np.log(2))
    return (log_hl_sq.rolling_mean(period) * 252).sqrt()


# %%
def garman_klass_vol(period: int = 21) -> pl.Expr:
    # 中文说明
    # 基于 OHLC 的 Garman-Klass 波动率（年化）。
    """Garman-Klass OHLC volatility (annualized)."""
    log_hl_sq = 0.5 * (pl.col("high").log() - pl.col("low").log()) ** 2
    log_co_sq = (2 * np.log(2) - 1) * (pl.col("close").log() - pl.col("open").log()) ** 2
    return ((log_hl_sq - log_co_sq).rolling_mean(period) * 252).sqrt()


# %%
# 比较全部四种估计量
vol_compare_df = spy.with_columns(
    pl.col("close").pct_change().alias("ret"),
).with_columns(
    [
        # 收盘到收盘；realized_volatility 的输入应为收益率，而非价格
        realized_volatility("ret", period=21, annualize=True).alias("vol_cc"),
        # Parkinson（手动实现，直接使用 OHLC 数据）
        parkinson_vol(period=21).alias("vol_parkinson"),
        # Garman-Klass（手动实现，直接使用 OHLC 数据）
        garman_klass_vol(period=21).alias("vol_gk"),
        # Yang-Zhang（库实现，直接使用 OHLC 数据，效率最高）
        yang_zhang_volatility("open", "high", "low", "close", period=21, annualize=True).alias(
            "vol_yz"
        ),
    ]
)

# %% [markdown]
# 下方四幅子图使用相同的纵轴范围。Plotly 的 `shared_yaxes` 只联动同一行的子图，无法跨行联动。如果不显式指定范围，上下两行会各自缩放，取值范围最小的估计量就会画得与范围最大的估计量一样高，而这幅图的目的正是比较这种差别。

# %%
n = 504  # 绘制最近约 2 年的数据
fig = make_subplots(
    rows=2,
    cols=2,
    shared_xaxes=True,
    shared_yaxes=True,
    subplot_titles=["Close-to-Close", "Parkinson (H-L)", "Garman-Klass (OHLC)", "Yang-Zhang"],
    vertical_spacing=0.10,
    horizontal_spacing=0.06,
)

for idx, (col, name) in enumerate(
    [("vol_cc", "CC"), ("vol_parkinson", "Park"), ("vol_gk", "GK"), ("vol_yz", "YZ")]
):
    row, c = idx // 2 + 1, idx % 2 + 1
    fig.add_trace(
        go.Scatter(
            x=vol_compare_df["timestamp"].to_list()[-n:],
            y=vol_compare_df[col].to_list()[-n:],
            name=name,
        ),
        row=row,
        col=c,
    )

# 显示文字：年化波动率
fig.update_yaxes(title_text="Annualized volatility", col=1)
# 显示文字：日期
fig.update_xaxes(title_text="Date", row=2)
_vol_max = max(
    float(max(v for v in vol_compare_df[col].to_list()[-n:] if v is not None))
    for col in ("vol_cc", "vol_parkinson", "vol_gk", "vol_yz")
)
fig.update_yaxes(range=[0, _vol_max * 1.05])
# 显示文字：同一刻度下的四种 SPY 波动率估计量
fig.update_layout(
    height=500,
    title="Four volatility estimators on SPY, on one scale",
)
# 显示文字：四幅子图展示同一两年期间 SPY 的年化波动率，每幅对应一种估计量，纵轴均从零开始，范围相同。每幅图都显示了相同的两次波动：2024 年年中小幅上升，2025 年春季出现高耸的尖峰，其余时段较为平静。2024 年年中的小幅上升在 Yang-Zhang 曲线上最明显，在 Parkinson 曲线上最不明显。收盘到收盘曲线的峰值最高，噪声也明显最多。Parkinson 和 Garman-Klass 曲线的峰值较低，走势较平滑。Yang-Zhang 的峰值介于这两种估计量与收盘到收盘估计量之间，日与日之间的抖动远小于后者。
show_plotly_with_alt(
    fig,
    (
        "Four small-multiple panels of annualized SPY volatility over the same two years, "
        "one per estimator, drawn on a single shared vertical range from zero. Each panel "
        "shows the same two events, a bump in mid-2024 and a tall spike in the spring of "
        "2025, against a quiet level for the rest of the span; the mid-2024 bump is "
        "clearest in Yang-Zhang and faintest in Parkinson. The close-to-close panel "
        "reaches the highest peak of the four and is visibly the noisiest line. Parkinson "
        "and Garman-Klass peak lower and run smoother. Yang-Zhang peaks between them and "
        "the close-to-close panel, with far less day-to-day jitter than close-to-close."
    ),
)

# %% [markdown]
# **解读**：使用相同刻度可以清楚地看到各估计值的高低次序，也能看出这一次序会变化。收盘到收盘曲线的峰值最高，也是四条曲线中最曲折的一条，但多数时候它并不在最上方。下方按日比较各估计值并统计居首天数，在这个窗口的大多数交易日里，Yang-Zhang 的估计值最高。Parkinson 和 Garman-Klass 从未居首，通常位于最下方。
#
# 曲线为何更平滑，与估计值为何更低，是两个需要区分的问题。区间估计量更平滑，是因为一天的最高价和最低价比这一天的两个端点价格包含更多关于当天价格变动的信息。这正是效率列所表达的含义。它们的估计值较低则另有原因，下文将结合下一幅图说明。
#
# 这组子图仅涵盖最近两年。下方的叠加图展示了全部历史数据，其中一次规模大得多的波动事件使各估计值之间的差距远超这两年窗口内所见。

# %%
# 逐日找出估计值最高和最低的估计量。
_cols = [c for c, _l, _e, _i in ESTIMATORS]
_w = vol_compare_df.drop_nulls(subset=_cols).tail(n)
_m = _w.select(_cols).to_numpy()
_top, _bot = _m.argmax(axis=1), _m.argmin(axis=1)
# 显示文字：在上图所示的 `{len(_w)}` 天内：
print(f"over the {len(_w)} days plotted above:")
for _j, (_col, _label, _eff, _inputs) in enumerate(ESTIMATORS):
    # 显示文字：`{_label:<16}` 估计值最高的天数占 `{(_top == _j).mean():>6.1%}`，最低的天数占 `{(_bot == _j).mean():>6.1%}`，峰值为 `{_m[:, _j].max():.3f}`
    print(
        f"  {_label:<16} highest on {(_top == _j).mean():>6.1%} of days, "
        f"lowest on {(_bot == _j).mean():>6.1%}, peak {_m[:, _j].max():.3f}"
    )

# %% [markdown]
# <a id="four-ohlc-estimators-overlaid"></a>
#
# ### 四种 OHLC 估计量的叠加图
#
# 将四种估计量叠加在同一幅图上，可以直接比较其数值水平和变化时点。各条曲线同时使用不同的颜色和线型，在灰度图中也能区分。

# %%
import matplotlib.pyplot as plt

# 准备数据：使用全部历史数据，使窗口涵盖一次波动率尖峰
vol_plot = vol_compare_df.drop_nulls(subset=["vol_cc", "vol_parkinson", "vol_gk", "vol_yz"])

fig_mpl, ax = plt.subplots(figsize=(12, 5))

# 在次纵轴上绘制 SPY 收盘价（用于对照波动率尖峰出现时的价格走势）
ax2 = ax.twinx()
dates = vol_plot["timestamp"].to_list()
ax2.fill_between(dates, vol_plot["close"].to_list(), alpha=0.08, color=COLORS["neutral"])
# 显示文字：SPY 收盘价 ($)
ax2.set_ylabel("SPY Close ($)", color=COLORS["neutral"])
ax2.tick_params(axis="y", labelcolor=COLORS["neutral"])

# 在主纵轴上绘制波动率估计值（转为百分比以便阅读）。
# 同时使用不同的颜色和线型，使四条曲线在灰度打印时也能区分。
_STYLES = {
    "vol_cc": ("-", COLORS["blue"]),
    "vol_parkinson": ("--", COLORS["amber"]),
    "vol_gk": (":", COLORS["copper"]),
    "vol_yz": ("-.", COLORS["slate"]),
}

for col, label, eff, _inputs in ESTIMATORS:
    ls, color = _STYLES[col]
    vals = [v * 100 for v in vol_plot[col].to_list()]
    ax.plot(dates, vals, ls=ls, color=color, label=f"{label} (eff. {eff:.1f}\u00d7)", linewidth=1.2)

# 显示文字：年化波动率 (%)
ax.set_ylabel("Annualized Volatility (%)")
# 显示文字：滚动波动率估计：四种 OHLC 估计量在 SPY 上的表现
ax.set_title("Rolling Volatility Estimates: Four OHLC Estimators on SPY")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_zorder(ax2.get_zorder() + 1)
ax.patch.set_visible(False)

# 显示文字：图中以四种线型叠加展示了十年间 SPY 的年化滚动波动率，图例列出每种估计量的名称及其相对于收盘到收盘估计量的效率。四条曲线随相同事件起落，在平静期彼此接近，在峰值处分开。收盘到收盘曲线（实线）与 Yang-Zhang 曲线（点划线）在顶部并行，交替居首，Parkinson 曲线（虚线）与 Garman-Klass 曲线（点线）的峰值高度仅约为前两者的三分之二。四条曲线中，收盘到收盘曲线的锯齿状波动最明显。2020 年春季的一次尖峰直抵纵轴顶端，远高于这十年间的其余峰值。2015、2018、2022 和 2025 年也出现了较小但明显的峰值，区间估计量与上方曲线的差距在这些峰值处最大。曲线后方的浅灰色阴影表示 SPY 收盘价，读数对应右侧次纵轴。收盘价在这十年间总体稳步上升。
show_with_alt(
    fig_mpl,
    (
        "A decade of annualized rolling volatility for SPY with four estimators overlaid "
        "in different line styles, the legend naming each with its efficiency relative to "
        "close-to-close. The four lines rise and fall on the same events and stay close "
        "together at quiet levels, but they separate at the peaks: the solid "
        "close-to-close line and the dash-dot Yang-Zhang line run together at the top, "
        "swapping which is higher, while the dashed Parkinson and dotted Garman-Klass "
        "lines reach only about two thirds as high. Close-to-close is the most jagged of "
        "the four. One spike in the spring of 2020 towers over the rest of the decade, "
        "reaching the top of the axis; smaller peaks stand out in 2015, 2018, 2022 and "
        "2025, and it is at these peaks that the range estimators fall furthest behind. "
        "Behind the lines the SPY close is shaded in pale grey against a second axis on "
        "the right, climbing steadily across the span."
    ),
)

# 保存源数据，以便图书绘图脚本按印刷分辨率重新绘图，
# 无须重新运行本笔记本。
_FIG_8_3_ARTIFACT = (
    get_chapter_dir(8)
    / "output"
    / "book_figure_artifacts"
    / "figure_8_3_ohlc_volatility_estimators.parquet"
)
_FIG_8_3_ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
vol_plot.select(
    ["timestamp", "close", "vol_cc", "vol_parkinson", "vol_gk", "vol_yz"]
).write_parquet(_FIG_8_3_ARTIFACT)

# %% [markdown]
# 为什么区间估计量的读数较低？Parkinson 和 Garman-Klass 使用的是单个交易时段内的最高价、最低价及开盘价、收盘价信息，所用价格都在交易时段内，因此输入中不包含前一日收盘到当日开盘的跳空。它们估计的是日内收益率的波动率，而收盘到收盘估计量衡量的是完整日收益率的波动率。下方的参照行直接计算日内收益率的波动率，并除以与各估计量相同的分母，因此比较的基准是实测值，而非假设值。

# %%
_ref = vol_compare_df.with_columns(
    ((pl.col("close").log() - pl.col("open").log()).rolling_std(21) * np.sqrt(252)).alias(
        "within_session"
    )
).drop_nulls([c for c, _l, _e, _i in ESTIMATORS] + ["within_session"])

# 显示文字：在 `{len(_ref)}` 天内，各估计值与收盘到收盘估计值之比的中位数：
print(f"median ratio to the close-to-close estimator, over {len(_ref)} days:")
for _col, _label, _eff, _inputs in ESTIMATORS:
    print(f"  {_label:<32} {(_ref[_col] / _ref['vol_cc']).median():.3f}")
print(
    f"  {'within-session return volatility':<32} "
    f"{(_ref['within_session'] / _ref['vol_cc']).median():.3f}"
)

print()
_peak = vol_plot.filter(pl.col("vol_cc") == pl.col("vol_cc").max())
# 显示文字：收盘到收盘估计值达到峰值时（`{_peak['timestamp'][0]}`）的四种估计值：
print(f"the four estimators at the close-to-close peak, {_peak['timestamp'][0]}:")
for _col, _label, _eff, _inputs in ESTIMATORS:
    print(f"  {_label:<16} {_peak[_col][0] * 100:>5.1f}%")

# %% [markdown]
# Parkinson 和 Garman-Klass 的估计值与日内参照值吻合，它们低于收盘到收盘估计值并非噪声所致。水平差异完全源于估计对象不同：它们回答了另一个问题，而且回答得准确。Yang-Zhang 则与收盘到收盘估计值接近，因为它除了区间项，还显式包含隔夜项。因此，到达峰值时它仍紧随收盘到收盘曲线，而另外两条曲线已明显落后。
#
# 所以，曲线之间的差距并非效率问题。这里值得区分的是，效率说明估计量达到给定精度需要多少数据，却无法说明它精确估计的是什么。如果估计对象选错了，再高的效率也改变不了这一点。
#
# 应选择哪种估计量，取决于所建模的收益率。如果关注交易时段本身，例如日内波幅或日内执行风险，可选用 Parkinson 或 Garman-Klass。如果持仓过夜，并依据收盘到收盘的日收益率来缩放信号或确定头寸规模，用这两种估计值作分母就会产生上表所示的偏差。此时，若求简便，可选用收盘到收盘估计量；若希望以更小的噪声估计同一个量，可选用 Yang-Zhang。

# %% [markdown]
# <a id="volatility-of-volatility-vol-of-vol"></a>
#
# ### 波动率的波动率（Vol-of-Vol）
#
# 波动率的二阶矩，可用于识别不稳定的市场状态。

# %%
from ml4t.engineer.features.volatility import volatility_of_volatility

vov_df = spy.with_columns(
    [
        yang_zhang_volatility("open", "high", "low", "close", period=21, annualize=True).alias(
            "vol"
        ),
        volatility_of_volatility("close", vol_period=21, vov_period=21).alias("vol_of_vol"),
    ]
)

# 显示文字：波动率的波动率（最后 10 行）：
print("Vol-of-vol (last 10 rows):")
vov_df.select(["timestamp", "vol", "vol_of_vol"]).tail(10)

# %% [markdown]
# <a id="volatility-state-features"></a>
#
# ### 波动率状态特征
#
# 波动率状态特征将连续取值的波动率转换为条件变量：
#
# - **波动率比值**（短期/长期）：识别波动的扩张或收缩
# - **波动率百分位排名**：当前波动率在其 252 日历史数据中的位置
# - **波动率十分位分组**：按十分位划组，用于分组评估

# %%
SHORT_VOL_WINDOW = 10
LONG_VOL_WINDOW = 63
PERCENTILE_LOOKBACK = 252

vol_state_df = (
    spy.with_columns(
        pl.col("close").log().diff().alias("log_return"),
    )
    .with_columns(
        [
            (pl.col("log_return").rolling_std(SHORT_VOL_WINDOW) * np.sqrt(252)).alias("vol_short"),
            (pl.col("log_return").rolling_std(LONG_VOL_WINDOW) * np.sqrt(252)).alias("vol_long"),
        ]
    )
    .with_columns(
        # 波动率比值：短期波动率除以长期波动率；大于 1 表示波动扩张，小于 1 表示波动收缩
        (pl.col("vol_short") / pl.col("vol_long").clip(1e-10, None)).alias("vol_ratio"),
    )
)

# 波动率百分位排名：在 252 日窗口内滚动排名
vol_state_df = vol_state_df.with_columns(
    pl.col("vol_short")
    .rolling_map(
        lambda s: 100 * (s.rank().last() - 1) / max(len(s) - 1, 1),
        window_size=PERCENTILE_LOOKBACK,
        min_samples=PERCENTILE_LOOKBACK // 2,
    )
    .alias("vol_percentile")
)

# 波动率十分位分组：组号限制在 0-9 范围内
vol_state_df = vol_state_df.with_columns(
    (pl.col("vol_percentile").fill_nan(None).fill_null(-10.0) / 10)
    .floor()
    .clip(0, 9)
    .cast(pl.Int32)
    .alias("vol_decile")
)

# 显示文字：波动率状态特征：
print("Volatility state features:")
vol_state_df.select(["timestamp", "vol_ratio", "vol_percentile", "vol_decile"]).tail(10)

# %% [markdown]
# <a id="price-derived-regime-indicators"></a>
#
# ### 价格衍生的市场状态指标
#
# `ml4t-engineer` 提供滚动统计检验，无须依赖参数模型即可识别市场状态变化（HMM 和 GARCH 见第 9 章）：
#
# | 指标 | 检验/信号 | 解读 |
# |-----------|-------------|----------------|
# | **方差比** | Lo-MacKinlay 随机游走检验 | >1 表示趋势延续，<1 表示均值回归 |
# | **分形效率** | Mandelbrot 效率 | 1=趋势，0=噪声 |
# | **趋势强度** | 类似 ADX 的方向性信号 | 高值=强趋势 |

# %%
from ml4t.engineer.features.regime import fractal_efficiency, trend_intensity_index, variance_ratio

vr_exprs = variance_ratio("close", periods=[5], window=21)
regime_ind_df = spy.with_columns(
    [
        vr_exprs["vr_5"].alias("variance_ratio_21d"),
        fractal_efficiency("close", period=21).alias("fractal_eff_21d"),
        trend_intensity_index("close", period=21).alias("trend_intensity_21d"),
    ]
)

# 显示文字：市场状态指标：
print("Regime indicators:")
regime_ind_df.select(
    ["timestamp", "variance_ratio_21d", "fractal_eff_21d", "trend_intensity_21d"]
).tail(10)

# %% [markdown]
# **方差比**：大于 1 表示正自相关（趋势延续），小于 1 表示均值回归。这一滚动特征采用 Lo-MacKinlay (1988) 检验构建。
#
# **分形效率**：衡量价格路径的效率。取值为 1 表示价格沿直线移动（趋势），为 0 表示随机游走。
#
# **注意**：这些都是纯粹从价格推导出的*滚动窗口*市场状态指标。参数化市场状态模型（HMM、马尔可夫状态切换 GARCH）将在第 9 章介绍。

# %% [markdown]
# <a id="volume-and-liquidity-features"></a>
#
# ## 成交量与流动性特征
#
# 成交量特征可用作以下方面的代理指标：
# - **市场关注度**：高成交量 = 有新信息出现的事件
# - **流动性**：市场可承载的交易规模
# - **市场信心**：成交量印证价格走势

# %% [markdown]
# <a id="dollar-volume"></a>
#
# ### 美元成交额
#
# 不同资产的原始成交量无法直接比较。换算为美元成交额即可统一尺度。
#
# $$\text{Dollar Volume} = \text{Volume} \times \text{Close}$$

# %%
volume_df = spy.with_columns(
    [
        (pl.col("volume") * pl.col("close")).alias("dollar_volume"),
        # 进行对数变换以改善分布形态
        (pl.col("volume") * pl.col("close")).log().alias("log_dollar_volume"),
    ]
)

# 显示文字：美元成交额：
print("Dollar volume:")
volume_df.select(["timestamp", "close", "volume", "dollar_volume"]).tail(10)

# %% [markdown]
# <a id="relative-volume"></a>
#
# ### 相对成交量
#
# 成交量与其近期均值之比。>1 表示交易活跃度高于平均水平。
#
# $$\text{Relative Volume} = \frac{V_t}{\text{SMA}_{21}(V)}$$

# %%
rel_vol_df = spy.with_columns(
    [
        (pl.col("volume") / pl.col("volume").rolling_mean(21)).alias("rel_volume"),
        # 成交量冲击：对数成交量的 z 分数
        (
            (pl.col("volume").log() - pl.col("volume").log().rolling_mean(21))
            / pl.col("volume").log().rolling_std(21)
        ).alias("volume_zscore"),
    ]
)

# %%
# 绘制相对成交量特征图
fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["SPY Close", "Relative Volume", "Volume Z-Score"],
    vertical_spacing=0.08,
)

fig.add_trace(
    go.Scatter(
        x=rel_vol_df["timestamp"].to_list()[-n:], y=rel_vol_df["close"].to_list()[-n:], name="Close"
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=rel_vol_df["timestamp"].to_list()[-n:],
        y=rel_vol_df["rel_volume"].to_list()[-n:],
        name="Rel Vol",
        fill="tozeroy",
    ),
    row=2,
    col=1,
)
fig.add_hline(y=1, line_dash="dash", line_color=COLORS["neutral"], row=2, col=1)
fig.add_trace(
    go.Scatter(
        x=rel_vol_df["timestamp"].to_list()[-n:],
        y=rel_vol_df["volume_zscore"].to_list()[-n:],
        name="Vol Z-Score",
    ),
    row=3,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=3, col=1)
fig.add_hline(y=VOLUME_SPIKE_CUT, line_dash="dash", line_color=COLORS["negative"], row=3, col=1)
fig.add_hline(y=-VOLUME_SPIKE_CUT, line_dash="dash", line_color=COLORS["negative"], row=3, col=1)

# 显示文字：价格（$）
fig.update_yaxes(title_text="Price ($)", row=1, col=1)
# 显示文字：相对成交量（×均值）
fig.update_yaxes(title_text="Rel. volume (×avg)", row=2, col=1)
# 显示文字：成交量 z 分数
fig.update_yaxes(title_text="Volume z-score", row=3, col=1)
# 显示文字：日期
fig.update_xaxes(title_text="Date", row=3, col=1)
# 显示文字：SPY 收盘价、相对成交量与成交量 z 分数
fig.update_layout(height=600, title="SPY close, relative volume, and the volume z-score")
# 显示文字：三幅图上下排列，共用覆盖 2024 年和 2025 年的日期轴。上图显示 SPY 收盘价，期间总体上涨，2025 年春季曾大幅下跌。中图以填充区域表示相对成交量，即成交量相当于自身均值的多少倍。相对成交量围绕一倍均值处的虚线波动，峰值约达三倍。下图绘出成交量 z 分数，两条红色虚线分别位于正二和负二处。两年间，这一序列向上越过上方虚线大约有十来次，却很少触及下方虚线，因此交易活跃的日子格外明显，而交易清淡的日子并不突出。
show_plotly_with_alt(
    fig,
    (
        "Three stacked panels sharing a date axis across 2024 and 2025. The top panel is "
        "the SPY close, rising over the span with a sharp dip in the spring of 2025. The "
        "middle panel fills relative volume as a multiple of its own average, oscillating "
        "around a dashed line at one with spikes reaching about three. The bottom panel "
        "plots the volume z-score with dashed red lines at plus and minus two: the series "
        "crosses the upper line perhaps a dozen times across the two years and touches the "
        "lower line rarely, so high-activity days stand out while quiet days do not."
    ),
)

# %% [markdown]
# 下面两幅图采用不同的变换，因此即使阈值取相同数值，选出的交易日也不完全相同。
# 应实际测量差异，不能假定差异不存在。

# %%
_v = rel_vol_df.tail(n).drop_nulls(["rel_volume", "volume_zscore"])
_z_hit = _v["volume_zscore"] > VOLUME_SPIKE_CUT
_r_hit = _v["rel_volume"] > VOLUME_SPIKE_CUT
# 显示文字：z 分数超过阈值：        `{_z_hit.sum()}` 天
print(f"z-score above the cut:        {_z_hit.sum()} days")
# 显示文字：相对成交量超过阈值： `{_r_hit.sum()}` 天
print(f"relative volume above the cut: {_r_hit.sum()} days")
# 显示文字：两项指标均超过阈值：               `{(_z_hit & _r_hit).sum()}` 天
print(f"flagged by both:               {(_z_hit & _r_hit).sum()} days")
_near = _v.filter((pl.col("volume_zscore") - VOLUME_SPIKE_CUT).abs() < 0.1)
if len(_near):
    # 显示文字：z 分数处于阈值附近的交易日的相对成交量：`{_near['rel_volume'].min():.2f}` 至 `{_near['rel_volume'].max():.2f}`
    print(
        f"relative volume on days whose z-score sits at the cut: "
        f"{_near['rel_volume'].min():.2f} to {_near['rel_volume'].max():.2f}"
    )
else:
    # 如果阈值足够高，就没有交易日的 z 分数接近它。对空列求最小值和最大值都会返回
    # None，并不会报错，因此原本会在用格式字符串输出时才出错。
    # 显示文字：此窗口内没有一天的 z 分数与 `{VOLUME_SPIKE_CUT}` 相差不到 0.1
    print(f"no day in this window has a z-score within 0.1 of {VOLUME_SPIKE_CUT}")

# %% [markdown]
# 下面两幅图并非用两种单位表示同一个量。相对成交量用原始成交量
# 除以自身的滚动均值，而 z 分数对成交量的**对数**做标准化。取对数压缩了
# 成交量分布一贯较长的右尾。上面输出的天数显示了这种变换差异的影响：
# 对两项指标使用相同的数值阈值，选出的交易日有重合，但不完全相同；
# 阈值附近的 z 分数对应的相对成交量也是一个范围，而非单一数值。
#
# 制定规则时，更适合以 z 分数为依据。以对数成交量的标准差为单位设定阈值，
# 即使某个品种的成交量更分散，阈值的含义也相同；
# 比率阈值则没有这种性质。

# %% [markdown]
# <a id="vwap-distance"></a>
#
# ### VWAP 偏离度
#
# 衡量价格偏离成交量加权平均价的幅度。
# 可用于日内策略和交易执行。
#
# $$\text{VWAP Distance} = \frac{P_t - VWAP_t}{VWAP_t}$$

# %%
# 用典型价格近似每日 VWAP
vwap_df = (
    spy.with_columns(
        [
            # 对日频数据，用典型价格近似 VWAP
            ((pl.col("high") + pl.col("low") + pl.col("close")) / 3).alias("typical_price"),
        ]
    )
    .with_columns(
        [
            # 滚动 VWAP（按成交量加权的滚动均值）
            (
                (pl.col("typical_price") * pl.col("volume")).rolling_sum(5)
                / pl.col("volume").rolling_sum(5)
            ).alias("vwap_5d"),
        ]
    )
    .with_columns(
        [
            ((pl.col("close") / pl.col("vwap_5d")) - 1).alias("vwap_distance"),
        ]
    )
)

# 显示文字：VWAP 偏离度：
print("VWAP distance:")
vwap_df.select(["timestamp", "close", "vwap_5d", "vwap_distance"]).tail(10)

# %% [markdown]
# **解读**：VWAP 偏离度为正，表示收盘价高于
# 成交量加权平均价，说明在回看期内买压超过卖压。
# 偏离度为负则表示相反的情况。对日内策略而言，VWAP 是
# 判断均值回归的重要参照；在日频数据中，偏离度可用来衡量成交量加权趋势。

# %% [markdown]
# <a id="cross-sectional-normalization"></a>
#
# ## 横截面归一化
#
# 在多资产策略中，不同资产的原始特征不能直接比较。归一化可将其转化为
# 整个资产池内可比的标准化信号。
#
# **警告**：横截面运算若未妥善处理数据的可用时间，就可能引入信息泄漏。
# 务必使用当时已可获得的数据。

# %% [markdown]
# <a id="cross-sectional-ranks"></a>
#
# ### 横截面排名
#
# 基于排名的特征对异常值不敏感。
#
# $$\text{Rank}_{t,i} = \frac{\text{rank}(f_{t,i})}{\text{N}_t}$$

# %%
# 为横截面数据添加动量特征
cs_mom = cs_etfs.with_columns(
    [
        pl.col("close").pct_change(21).over("symbol").alias("mom_21d"),
    ]
)

# 逐日计算横截面排名
cs_ranked = cs_mom.with_columns(
    [
        # Rank: 0 = lowest momentum, 1 = highest
        (
            pl.col("mom_21d").rank().over("timestamp") / pl.col("symbol").count().over("timestamp")
        ).alias("mom_rank"),
    ]
)

# 显示单日结果
sample_date = cs_ranked["timestamp"].max()
# 显示文字：`{sample_date}` 的横截面排名：
print(f"Cross-sectional ranks for {sample_date}:")
(
    cs_ranked.filter(pl.col("timestamp") == sample_date)
    .select(["symbol", "mom_21d", "mom_rank"])
    .sort("mom_rank", descending=True)
)

# %% [markdown]
# <a id="vol-scaled-cross-sectional-momentum"></a>
#
# ### 按波动率缩放的横截面动量
#
# 正文特征规格表中的计算方法是先将累计收益率除以已实现波动率，
# 再计算横截面百分位排名。按波动率缩放会降低高波动所驱动的动量得分：
# 即使两项资产的涨幅相同，如果其中一项的收益率离散程度是另一项的数倍，
# 两者的动量信号也不具备同样的吸引力。
#
# 这里的 $\sigma_{21d}$ 是用 21 天窗口估计的年化波动率，
# 即下方 `vol_21d` 列保存的值。整个代码库中的 `vol_<h>d` 列都采用这一定义：
# 取 $h$ 天内日收益率的标准差，再乘以 $\sqrt{252}$。
# 公式必须明确写出年化因子，否则表达式就与
# `vol_scaled_mom` 列不一致：
#
# $$\text{Vol-Scaled Mom} = \frac{r_{21d}}{\sigma_{21d}\sqrt{252}}$$
#
# 分子是 21 天累计收益率，分母是年化波动率，因此
# 这一比值不是标准化收益率，也不能跨期限比较。
# 特征流水线计算同一个量，并将其命名为 `sharpe_<h>d`
# （`case_studies/us_equities_panel/03_financial_features.py`），本单元格也沿用
# 这一约定。分母乘以任何正常数，都不会改变下方的
# 横截面百分位排名，因此无论是否这样缩放，`vol_scaled_rank` 都相同，
# 但 `vol_scaled_mom` 本身的数值会受缩放影响。

# %%
# 按波动率缩放的动量：收益率 / 已实现波动率
cs_vol_scaled = cs_etfs.with_columns(
    [
        pl.col("close").pct_change(21).over("symbol").alias("mom_21d"),
        (
            pl.col("close").pct_change().over("symbol").rolling_std(21).over("symbol")
            * np.sqrt(252)
        ).alias("vol_21d"),
    ]
).with_columns(
    (pl.col("mom_21d") / pl.col("vol_21d").clip(1e-10, None)).alias("vol_scaled_mom"),
)

# 横截面百分位排名
cs_vol_ranked = cs_vol_scaled.with_columns(
    (
        pl.col("vol_scaled_mom").rank().over("timestamp")
        / pl.col("symbol").count().over("timestamp")
    ).alias("vol_scaled_rank"),
)

# 比较原始动量排名与按波动率缩放后的排名
# 显示文字：按波动率缩放的横截面动量（`{sample_date}`）：
print(f"Vol-scaled cross-sectional momentum ({sample_date}):")
(
    cs_vol_ranked.filter(pl.col("timestamp") == sample_date)
    .select(["symbol", "mom_21d", "vol_21d", "vol_scaled_mom", "vol_scaled_rank"])
    .sort("vol_scaled_rank", descending=True)
)

# %% [markdown]
# **解读**：按波动率缩放会改变排名。动量高但波动率也高的资产
# 排名下降，走势平稳且趋势持续的资产排名上升。这与在横截面上
# 使用夏普比率的思路相同。

# %% [markdown]
# <a id="cross-sectional-z-scores"></a>
#
# ### 横截面 z 分数
#
# z 分数标准化假设数据（大致）服从正态分布。
#
# $$z_{t,i} = \frac{f_{t,i} - \mu_t}{\sigma_t}$$
#
# **稳健性**：用中位数和中位数绝对偏差（MAD）分别替代均值和标准差，可减小异常值的影响。

# %%
# 逐日计算横截面 z 分数
cs_zscored = cs_mom.with_columns(
    [
        # 常规 z 分数
        (
            (pl.col("mom_21d") - pl.col("mom_21d").mean().over("timestamp"))
            / pl.col("mom_21d").std().over("timestamp")
        ).alias("mom_zscore"),
        # 稳健 z 分数（使用中位数和 MAD）
        # 对于正态分布的数据，MAD × 1.4826 ≈ σ（1.4826 = 1/Φ⁻¹(3/4)）
        (
            (pl.col("mom_21d") - pl.col("mom_21d").median().over("timestamp"))
            / (
                (pl.col("mom_21d") - pl.col("mom_21d").median().over("timestamp"))
                .abs()
                .median()
                .over("timestamp")
                * 1.4826
            )
        ).alias("mom_zscore_robust"),
    ]
)

# 显示单日结果
# 显示文字：`{sample_date}` 的横截面 z 分数：
print(f"Cross-sectional z-scores for {sample_date}:")
(
    cs_zscored.filter(pl.col("timestamp") == sample_date)
    .select(["symbol", "mom_21d", "mom_zscore", "mom_zscore_robust"])
    .sort("mom_zscore", descending=True)
)

# %% [markdown]
# <a id="leakage-warning-point-in-time-discipline"></a>
#
# ### 信息泄漏警告：只用当时可获得的数据
#
# **常见的信息泄漏模式**：
#
# 1. **使用未来数据**：计算 z 分数时纳入了未来值
# 2. **幸存者偏差**：仅纳入当前成分资产
# 3. **排名中的前视偏差**：在数据尚不可获得时就用其排名
#
# **安全做法**：进行横截面运算时，始终使用 `.over("timestamp")`，
# 这样可以保证每个日期的统计量都只使用
# 同期数据：
#
# ```python
# # WRONG: full-sample z-score includes future data
# pl.col("mom").zscore()
#
# # CORRECT: point-in-time cross-sectional z-score
# (pl.col("mom") - pl.col("mom").mean().over("timestamp"))
# / pl.col("mom").std().over("timestamp")
# ```
#
# <!-- ml4t-zh-fence:20fd9a1fbf7f60a0 -->
# **代码注释（中文对照）**
#
# - 第 1 行：错误做法：用全样本计算 z 分数，会引入未来数据。
# - 第 4 行：正确做法：仅用当时可获得的数据计算横截面 z 分数。
# <!-- /ml4t-zh-fence -->

# %% [markdown]
# <a id="risk-features"></a>
#
# ## 风险特征
#
# 风险特征刻画了单靠波动率无法描述的收益率分布*形态*。
# VaR、CVaR 和尾部比率等尾部风险指标对以下用途至关重要：
# - **仓位确定**：尾部风险升高时降低风险敞口
# - **按条件使用特征**：在收益率分布呈厚尾或薄尾的市场状态下，动量的表现不同
# - **风险调整信号**：夏普比率用波动率折减收益，CVaR 则对尾部事件施加惩罚

# %%
from ml4t.engineer.features.risk import (
    conditional_value_at_risk,
    downside_deviation,
    tail_ratio,
    value_at_risk,
)

risk_df = spy.with_columns(
    [
        pl.col("close").pct_change().alias("ret"),
    ]
).with_columns(
    [
        value_at_risk("ret", confidence_level=0.95, window=63).alias("var_5pct_63d"),
        conditional_value_at_risk("ret", confidence_level=0.95, window=63).alias("cvar_5pct_63d"),
        downside_deviation("ret", window=63).alias("downside_dev_63d"),
        tail_ratio("ret", confidence_level=0.95, window=63).alias("tail_ratio_63d"),
    ]
)

# 显示文字：风险特征（最后 10 行）：
print("Risk features (last 10 rows):")
risk_df.select(
    ["timestamp", "var_5pct_63d", "cvar_5pct_63d", "downside_dev_63d", "tail_ratio_63d"]
).tail(10)

# %% [markdown]
# | 风险特征 | 含义 | 交易用途 |
# |-------------|----------------|-------------|
# | **VaR** | 给定置信水平下的损失阈值，表现最差的尾部交易日的损失会超过该阈值 | 确定仓位的阈值 |
# | **CVaR** | 损失超过 VaR 时的条件期望损失 | 尾部风险惩罚 |
# | **下行偏差** | 仅考虑负收益率的波动程度 | 索提诺比率的分母 |
# | **尾部比率** | 右尾幅度 / 左尾幅度 | 衡量收益率分布的不对称性 |

# %% [markdown]
# <a id="ml-specific-transforms"></a>
#
# ## 机器学习专用变换
#
# 以下变换用于为树模型和线性模型准备特征：
# - **分数阶差分**：在保留记忆性的同时使特征平稳
# - **波动率调整收益率**：用近期波动率对收益率进行标准化

# %%
from ml4t.engineer.features.fdiff import ffdiff

# 分数阶差分在实现平稳性的同时保留序列的记忆性
# d=0.5 is a common starting point; use find_optimal_d() for data-driven choice
ffd_df = spy.with_columns(
    [
        ffdiff("close", d=0.5).alias("close_ffd_05"),
        ffdiff("close", d=1.0).alias("close_ffd_10"),  # 等价于一阶差分
    ]
)

# 显示文字：分数阶差分（d=0.5 与 d=1.0 对比）：
print("Fractional differencing (d=0.5 vs d=1.0):")
ffd_df.select(["timestamp", "close", "close_ffd_05", "close_ffd_10"]).tail(10)

# %% [markdown]
# | 变换 | 差分阶数 | 平稳性 | 记忆性 | 用途 |
# |-----------|--------------------|--------------|--------|----------|
# | 原始序列 | 不做差分 | 非平稳 | 完整保留 | 不用于机器学习 |
# | 分数阶差分 | 介于不做差分与一阶差分之间 | 近似平稳 | 保留 | 树模型、回归模型 |
# | 一阶差分 | 完整一阶 | 平稳 | 丢失 | 基准比较 |
#
# 对于金融时间序列，取该范围中部附近的分数阶数是一个合适的默认选择，
# 上面计算的两个阶数给出了它的上下界。这种变换既能达到大多数机器学习
# 模型所需的平稳性，又能保留经过完整一阶差分后会失去的
# 长程依赖性。

# %% [markdown]
# **注意**：在有限截断下，取完整的一阶差分阶数只能*近似*一阶差分，
# 两者并不完全相等。截断后的权重序列舍弃了一些数值很小的
# 高滞后阶系数，而真正的一阶差分隐含这些系数。
# 在实际应用中，这种差异可以忽略，但在比较
# FFD 输出与 `pct_change()` 时应留意这一点。

# %% [markdown]
# **ml4t-engineer 生产环境 API**：关于如何在生产环境中通过配置驱动的批处理
# 以及库中 RSI、MACD 和布林带的实现来计算特征，
# 请参见 `10_ml4t_library_ecosystem`（第 7 章）。

# %% [markdown]
# <a id="summary"></a>
#
# ## 小结
#
# <a id="feature-family-decision-guide"></a>
#
# ### 特征族选择指南
#
# | 特征族 | 适用场景 | 关键考虑 |
# |--------|-------------|-------------------|
# | **收益率** | 基础信号、动量 | 短期动量跳过最近 1 天 |
# | **趋势** | 趋势跟踪 | 按波动率缩放以便比较 |
# | **波动率** | 风险缩放、仓位确定 | Yang-Zhang 估计效率最高 |
# | **波动率状态** | 以市场状态为条件 | 划分精细程度：百分位 > 十分位 |
# | **市场状态指标** | 趋势检测 | 使用滚动窗口，无需拟合模型 |
# | **成交量** | 流动性、交易信心 | 使用相对成交量，而非原始成交量 |
# | **风险** | 仓位确定、尾部风险 | VaR、CVaR、下行偏差 |
# | **横截面特征** | 多资产策略 | 只用当时可获得的数据 |
# | **机器学习变换** | 实现平稳性 | 分数阶差分 |
#
# <a id="implementation-rules"></a>
#
# ### 实现规则
#
# 1. **加载时一次排序**：`df.sort(["symbol", "timestamp"])`
# 2. **只调用一次 with_columns**：在一次调用中完成所有变换，以便并行计算
# 3. **按波动率缩放以便比较**：原始特征会随价格水平而变化
# 4. **生产环境中使用库**：采用 ml4t-engineer 中经过验证的实现
# 5. **横截面计算只用当时的数据**：使用 `.over("timestamp")`
#
# <a id="next-notebooks"></a>
#
# ### 后续笔记本
#
# - `02_microstructure_features`：基于成交记录的特征（§8.2）
# - `03_structural_cross_instrument_features`：持有收益、跨资产特征、期权特征（§8.3）
# - `04_fundamentals_macro_calendar`：基本面、宏观经济与日历特征（§8.4）
