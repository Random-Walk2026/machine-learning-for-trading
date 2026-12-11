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
# <a id="maximum-favorableadverse-excursion-mfemae-analysis"></a>
#
# # 最大有利变动与最大不利变动（MFE/MAE）分析
#
# **Docker 镜像**：`ml4t`
#
# **第 7 章：定义学习任务**
# **对应小节**：7.2 标签工程
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本篇为选择三重障碍参数提供**实证依据**。通过分析价格实际走出的幅度确定合理阈值，可避免随意指定障碍宽度。
#
# <a id="key-questions-answered"></a>
#
# ## 本篇回答的问题
#
# 1. 价格在反转前通常会向有利方向移动多远？
# 2. 价格在反弹前通常会向不利方向移动多远？
# 3. 这些幅度的分布如何因资产类别和波动率状态而异？
# 4. 哪种障碍宽度既能捕捉有意义的价格变动，又不会过于频繁地止损？
#
# <a id="mfemae-definitions"></a>
#
# ## MFE/MAE 的定义
#
# John Sweeney 在 *Campaign Trading*（1996）中引入最大有利变动（MFE）和最大不利变动（MAE）来分析持仓管理。在 $t$ 时刻建立**多头**仓位，持有期为 $H$ 时：
#
# $$\text{MFE}(t) = \max_{u \in [t+1, t+H]} \left( \frac{\text{high}(u)}{\text{entry}(t)} - 1 \right)$$
#
# $$\text{MAE}(t) = \max_{u \in [t+1, t+H]} \left( 1 - \frac{\text{low}(u)}{\text{entry}(t)} \right)$$
#
# **注意**：按定义，MFE 和 MAE 都取非负数。对于**空头**，方向相反：用最低价计算 MFE（下跌有利），用最高价计算 MAE（上涨不利）。
#
# 窗口始于 $t+1$。入场在第 $t$ 根行情柱的收盘时成交，因此第 $t$ 根行情柱自身的最高价和最低价已经发生。若把它们计入，就会纳入持仓从未经历的价格变动，把本应为 $H$ 根行情柱的持有期延长到 $H+1$ 根。这样会同时夸大有利和不利变动，且幅度不对称；哪一侧被夸大得更多，取决于收盘价在第 $t$ 根行情柱高低区间内的位置。
#
# <a id="data-coverage"></a>
#
# ## 数据覆盖
#
# - **ETF 证券池**（日频）：用 SPY 代表股票敞口。
# - **加密资产溢价**（小时频）：用 BTC 作高波动率对照。
# - **CME 期货**（日频）：用 ES 展示机构交易场景。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - `03_label_methods` 定义了三重障碍标签，本篇为其参数选择提供实证依据。
# - 熟悉 OHLCV 行情柱与 ATR（对真实波幅进行 Wilder 平滑）。
# - 会使用 Polars 的 `max_horizontal`、`min_horizontal` 及向前位移的列。

# %%
# 中文说明
# 最大有利与不利变动：通过 ATR 标准化的交易路径分析校准障碍。
"""Maximum Favorable and Adverse Excursion - ATR-normalized trade path analysis for barrier calibration."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Literal

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from ml4t.diagnostic.evaluation.excursion import analyze_excursions
from ml4t.engineer.config.labeling import LabelingConfig
from ml4t.engineer.features.volatility import atr as library_atr
from ml4t.engineer.labeling import triple_barrier_labels
from plotly.subplots import make_subplots

from data import load_cme_futures, load_crypto_perps, load_etfs
from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import (  # 启用 ml4t 的 Plotly 模板及项目配色
    COLORS,
    show_plotly_with_alt,
)

# %% tags=["parameters"]
SEED = 42
ETF_START_DATE = "2015-01-01"
CRYPTO_START_DATE = "2021-01-01"
FUTURES_START_DATE = "2015-01-01"
ETF_HORIZON = 21  # 交易日
CRYPTO_HORIZON = 8  # 小时，覆盖一个资金费结算周期
FUTURES_HORIZON = 21  # 交易日
HIST_CLIP_Q = 0.995  # 确定共用直方图显示范围的高端分位数
SAVE_OUTPUT = True

# %%
# 导出 JSON 的输出目录
CHAPTER_DIR = get_chapter_dir(7)
set_global_seeds(SEED)
OUTPUT_DIR = CHAPTER_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


# %% [markdown]
# <a id="vectorized-mfemae-computation"></a>
#
# ## 向量化计算 MFE/MAE
#
# 使用 Polars 的 `max_horizontal` 和 `min_horizontal` 计算未来窗口内的极值，避免 Python 循环。该方法生成 $H$ 个移位列，从 $-1$ 移到 $-H$，从而排除入场行情柱。计算量和内存用量都是 $O(n \times H)$。虽然进行了向量化，但内存仍随期限增长。期限很长时，等价的倒序滚动写法是 `high.shift(-1).reverse().rolling_max(H).reverse()`。请留意 `shift(-1)`：少了这次位移，窗口就会从第 $t$ 根行情柱开始，又将入场前的极值包含进来。


# %%
def compute_mfe_mae(
    prices: pl.DataFrame,
    timestamp_col: str,
    close_col: str,
    horizon_bars: int,
    high_col: str = "high",
    low_col: str = "low",
    side: Literal[1, -1] = 1,
    unit: Literal["pct", "decimal"] = "pct",
) -> pl.DataFrame:
    # 中文说明
    # 计算最大有利变动（MFE）与最大不利变动（MAE）。
    #
    # side=1 时为多头，在 close(t) 入场，定义为：
    # - MFE(t) = max_{u in [t+1, t+h]} (high(u)/entry(t) - 1)
    # - MAE(t) = max_{u in [t+1, t+h]} (1 - low(u)/entry(t))
    #
    # 窗口从 t+1 开始，不能从 t 开始。在第 t 根行情柱收盘时成交，其自身的最高价和最低价早已发生。将其纳入计算，会把仓位从未经历的波动也计进去，夸大两个方向的变动；此外，调用方要求 h 根行情柱，窗口实际却延长为 h+1 根。
    #
    # 空头（side=-1）交换有利与不利两个方向。
    #
    # 按照变动幅度取非负数的惯例，在 0 处截断结果。
    #
    # 参数
    # ----------
    # prices : pl.DataFrame
    #     包含 timestamp、high、low、close 列的 OHLCV 数据。
    # timestamp_col : str
    #     时间戳列名。
    # close_col : str
    #     收盘价列名，收盘价用作入场价。
    # horizon_bars : int
    #     前瞻窗口内的行情柱数。
    # high_col : str
    #     最高价列名，默认为 "high"。
    # low_col : str
    #     最低价列名，默认为 "low"。
    # side : {1, -1}
    #     交易方向：1 为多头，-1 为空头。
    # unit : {"pct", "decimal"}
    #     输出格式："pct" 表示百分比，"decimal" 表示原始小数。
    #
    # 返回
    # -------
    # pl.DataFrame
    #     包含 timestamp、mfe_pct（或 mfe）、mae_pct（或 mae）、final_return_pct（或 final_return）列。
    """
    Compute maximum favorable excursion (MFE) and maximum adverse excursion (MAE).

    Definitions are for a long position when side=1, entering at close(t):
    - MFE(t) = max_{u in [t+1, t+h]} (high(u)/entry(t) - 1)
    - MAE(t) = max_{u in [t+1, t+h]} (1 - low(u)/entry(t))

    The window opens at ``t+1``, not ``t``. Bar ``t``'s own high and low are
    already in the past when the entry fills at bar ``t``'s close, so including
    them measures movement the position never had the chance to experience and
    inflates both excursions. It also makes the window ``h+1`` bars long while the
    caller asked for ``h``.

    For short positions (side=-1), favorable and adverse are swapped.

    Results are clipped at 0 to reflect the standard non-negative excursion notion.

    Parameters
    ----------
    prices : pl.DataFrame
        OHLCV data with timestamp, high, low, close columns
    timestamp_col : str
        Name of timestamp column
    close_col : str
        Name of close price column (used as entry price)
    horizon_bars : int
        Number of bars in the forward window
    high_col : str
        Name of high price column (default: "high")
    low_col : str
        Name of low price column (default: "low")
    side : {1, -1}
        Trade direction: 1 for long, -1 for short
    unit : {"pct", "decimal"}
        Output format: "pct" for percentage, "decimal" for raw

    Returns
    -------
    pl.DataFrame
        Columns: timestamp, mfe_pct (or mfe), mae_pct (or mae), final_return_pct (or final_return)
    """
    if horizon_bars <= 0:
        raise ValueError("horizon_bars must be positive")
    if side not in (1, -1):
        raise ValueError("side must be 1 (long) or -1 (short)")

    df = prices.sort(timestamp_col)

    # 若最高价或最低价不可用，则使用收盘价
    effective_high_col = high_col if high_col in df.columns else close_col
    effective_low_col = low_col if low_col in df.columns else close_col

    # 用逐行横向操作计算未来窗口的最高价最大值与最低价最小值。该实现向量化，在期限适中时效率较高。
    #
    # k 从 1 而不是 0 开始，因为入场价是第 t 根行情柱的收盘价，而 t 的最高和最低价均发生在入场之前。详见文档字符串。
    forward_high = pl.max_horizontal(
        [pl.col(effective_high_col).shift(-k) for k in range(1, horizon_bars + 1)]
    )
    forward_low = pl.min_horizontal(
        [pl.col(effective_low_col).shift(-k) for k in range(1, horizon_bars + 1)]
    )

    entry = pl.col(close_col)
    exit_ = pl.col(close_col).shift(-horizon_bars)

    # 多头公式
    long_mfe = (forward_high / entry - 1.0).clip(lower_bound=0.0)
    long_mae = (1.0 - forward_low / entry).clip(lower_bound=0.0)
    long_final = exit_ / entry - 1.0

    # 空头公式（有利与不利方向对调）
    short_mfe = (1.0 - forward_low / entry).clip(lower_bound=0.0)
    short_mae = (forward_high / entry - 1.0).clip(lower_bound=0.0)
    short_final = 1.0 - exit_ / entry

    # 按交易方向选择
    mfe = pl.when(pl.lit(side) == 1).then(long_mfe).otherwise(short_mfe)
    mae = pl.when(pl.lit(side) == 1).then(long_mae).otherwise(short_mae)
    final_ret = pl.when(pl.lit(side) == 1).then(long_final).otherwise(short_final)

    scale = 100.0 if unit == "pct" else 1.0

    # 根据单位确定输出列名
    mfe_name = "mfe_pct" if unit == "pct" else "mfe"
    mae_name = "mae_pct" if unit == "pct" else "mae"
    final_name = "final_return_pct" if unit == "pct" else "final_return"

    out = df.select(
        [
            pl.col(timestamp_col).alias("timestamp"),
            (mfe * scale).alias(mfe_name),
            (mae * scale).alias(mae_name),
            (final_ret * scale).alias(final_name),
        ]
    ).drop_nulls()

    return out


# %% [markdown]
# <a id="atr-computation"></a>
#
# ## 计算 ATR
#
# **真实波幅**考虑跳空，并按 Wilder 的方法平滑：
#
# $$TR_t = \max\left( H_t - L_t, |H_t - C_{t-1}|, |L_t - C_{t-1}| \right)$$
#
# $$ATR_t = \frac{n-1}{n} ATR_{t-1} + \frac{1}{n} TR_t$$
#
# Wilder 平滑等价于平滑系数为 $\alpha = 1/n$ 的指数移动平均（EMA）。


# %%
def compute_atr(
    prices: pl.DataFrame,
    timestamp_col: str,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    period: int = 14,
    unit: Literal["price", "pct"] = "pct",
) -> pl.DataFrame:
    # 中文说明
    # 对真实波幅使用 Wilder 式平滑计算 ATR。
    #
    # 参数
    # ----------
    # prices : pl.DataFrame
    #     OHLCV 数据。
    # timestamp_col : str
    #     时间戳列名。
    # high_col, low_col, close_col : str
    #     OHLC 各价格列名。
    # period : int
    #     平滑周期，默认采用 Wilder 最初设定的 14。
    # unit : {"price", "pct"}
    #     输出格式："price" 表示绝对价格单位的 ATR，"pct" 表示 ATR/close * 100。
    #
    # 返回
    # -------
    # pl.DataFrame
    #     包含 timestamp、atr，以及可选的 atr_pct 列。
    """
    Compute ATR using true range with Wilder-style smoothing.

    Parameters
    ----------
    prices : pl.DataFrame
        OHLCV data
    timestamp_col : str
        Name of timestamp column
    high_col, low_col, close_col : str
        Column names for OHLC data
    period : int
        Smoothing period (default: 14, Wilder's original)
    unit : {"price", "pct"}
        Output format: "price" for absolute ATR, "pct" for ATR/close * 100

    Returns
    -------
    pl.DataFrame
        Columns: timestamp, atr, and optionally atr_pct
    """
    if period <= 0:
        raise ValueError("period must be positive")

    df = prices.sort(timestamp_col)

    # 真实波幅：取 H-L、|H-prev_close| 与 |L-prev_close| 三者的最大值
    prev_close = pl.col(close_col).shift(1)
    tr = pl.max_horizontal(
        [
            (pl.col(high_col) - pl.col(low_col)).abs(),
            (pl.col(high_col) - prev_close).abs(),
            (pl.col(low_col) - prev_close).abs(),
        ]
    ).alias("true_range")

    # Wilder 平滑：alpha = 1/period 的 EMA
    atr = tr.ewm_mean(alpha=1.0 / period, adjust=False).alias("atr")

    out = df.with_columns([tr, atr]).select(
        [pl.col(timestamp_col).alias("timestamp"), pl.col("atr"), pl.col(close_col)]
    )

    if unit == "pct":
        out = out.with_columns([(pl.col("atr") / pl.col(close_col) * 100.0).alias("atr_pct")])

    return out.drop_nulls().select(["timestamp", "atr"] + (["atr_pct"] if unit == "pct" else []))


# %%
def compute_percentiles(series: pl.Series, percentiles: list[float]) -> dict[float, float]:
    # 中文说明
    # 计算一个序列的百分位数。
    """Compute percentiles for a series."""
    return {p: float(series.quantile(p / 100)) for p in percentiles}


# %% [markdown]
# <a id="library-atr-ml4t-engineer"></a>
#
# ### 库中的 ATR：ml4t-engineer
#
# 上面的手写 `compute_atr()` 用于讲解 Wilder 平滑。`ml4t-engineer` 实现了同一算法，又处理了边界情况并支持面板数据，可作为 TA-Lib 的 `ATR()` 函数的现代 Python 替代方案。

# %% [markdown]
# <a id="etf-analysis-daily"></a>
#
# ## ETF 分析（日频）
#
# 从 SPY 开始，将其作为低波动日频资产的代表。

# %%
try:
    etfs = load_etfs()

    # 聚焦 SPY
    spy = etfs.filter(pl.col("symbol") == "SPY").sort("timestamp")

    # 按日期范围筛选
    spy = spy.filter(
        pl.col("timestamp")
        >= pl.lit(datetime.strptime(ETF_START_DATE, "%Y-%m-%d")).cast(spy["timestamp"].dtype)
    )

    # 显示文字：SPY 日频数据：`{len(spy):,}` 根行情柱
    print(f"SPY daily data: {len(spy):,} bars")
    # 显示文字：日期范围：`{spy['timestamp'].min()}` 至 `{spy['timestamp'].max()}`
    print(f"Date range: {spy['timestamp'].min()} to {spy['timestamp'].max()}")

except Exception as e:
    # 显示文字：未找到 ETF 数据，跳过：`{e}`
    print(f"ETF data not found - skipping: {e}")
    spy = None

# %% [markdown]
# <a id="mfemae-computation-over-the-etf-horizon"></a>
#
# ### 在 ETF 持有期内计算 MFE/MAE

# %%
spy_mfe_mae = None
spy_atr = None

if spy is not None:
    spy_mfe_mae = compute_mfe_mae(spy, "timestamp", "close", ETF_HORIZON, unit="pct", side=1)

    # 显示文字：SPY 的 MFE/MAE 统计量（期限 `{ETF_HORIZON}` 天，n=`{len(spy_mfe_mae):,}`）：
    print(f"SPY MFE/MAE Statistics ({ETF_HORIZON}d horizon, n={len(spy_mfe_mae):,}):")
    # 显示文字：MFE 均值：`{spy_mfe_mae['mfe_pct'].mean():.2f}`%，中位数：`{spy_mfe_mae['mfe_pct'].median():.2f}`%
    print(
        f"  MFE mean: {spy_mfe_mae['mfe_pct'].mean():.2f}%  median: {spy_mfe_mae['mfe_pct'].median():.2f}%"
    )
    # 显示文字：MAE 均值：`{spy_mfe_mae['mae_pct'].mean():.2f}`%，中位数：`{spy_mfe_mae['mae_pct'].median():.2f}`%
    print(
        f"  MAE mean: {spy_mfe_mae['mae_pct'].mean():.2f}%  median: {spy_mfe_mae['mae_pct'].median():.2f}%"
    )

    # 用于选择障碍的百分位数
    mfe_pctls = compute_percentiles(spy_mfe_mae["mfe_pct"], [25, 50, 75, 90, 95])
    mae_pctls = compute_percentiles(spy_mfe_mae["mae_pct"], [25, 50, 75, 90, 95])

    # 显示文字：MFE 百分位数：`{mfe_pctls}`
    print(f"\nMFE Percentiles: {mfe_pctls}")
    # 显示文字：MAE 百分位数：`{mae_pctls}`
    print(f"MAE Percentiles: {mae_pctls}")

# %% [markdown]
# <a id="atr-comparison-manual-vs-library"></a>
#
# ### ATR 比较：手写实现与库实现
#
# 下面打印常见的“TP=2xATR、SL=1xATR”经验规则，**仅供比较**，无意将其作为建议。应将其与后面根据实测变动推导的建议表对照：此面板所支持的止损距离超过三倍 ATR，而非一倍。

# %%
if spy is not None:
    spy_atr = compute_atr(spy, "timestamp", period=14, unit="pct")
    avg_atr = float(spy_atr["atr_pct"].mean())
    # 显示文字：SPY 的 14 天 ATR：`{avg_atr:.2f}`%（平均）
    print(f"SPY 14-day ATR: {avg_atr:.2f}% (average)")
    # 显示文字：传统经验规则，仅供比较：TP=2xATR（`{avg_atr * 2:.2f}`%），SL=1xATR（`{avg_atr:.2f}`%）
    print(
        f"Conventional rule of thumb, for comparison only: "
        f"TP=2xATR ({avg_atr * 2:.2f}%), SL=1xATR ({avg_atr:.2f}%)"
    )

    # 与库实现的 ATR 比较
    lib_atr_values = library_atr(
        spy["high"].to_numpy(),
        spy["low"].to_numpy(),
        spy["close"].to_numpy(),
        period=14,
    )
    lib_atr_avg = float(np.nanmean(lib_atr_values / spy["close"].to_numpy() * 100))
    # 显示文字：库实现的 ATR（ml4t-engineer）：`{lib_atr_avg:.2f}`%
    print(f"  Library ATR (ml4t-engineer): {lib_atr_avg:.2f}%")
    # 显示文字：差值：`{abs(avg_atr - lib_atr_avg):.4f}` 个百分点
    print(f"  Difference: {abs(avg_atr - lib_atr_avg):.4f}pp")

# %% [markdown]
# <a id="etf-mfemae-distribution"></a>
#
# ### ETF 的 MFE/MAE 分布

# %% [markdown]
# 两幅子图共用横纵坐标范围，因为要做的是两图之间的比较。若坐标轴独立，Plotly 默认会让每张直方图各自充满其范围，把原本较窄的分布画得和较宽分布一样宽。共用上限取延伸较远的那组序列的 `HIST_CLIP_Q` 分位数，使分布主体清晰可辨，也避免少数危机期观测决定全图尺度。

# %%
if spy_mfe_mae is not None:
    SPY_HIST_MAX = max(
        float(spy_mfe_mae["mfe_pct"].quantile(HIST_CLIP_Q)),
        float(spy_mfe_mae["mae_pct"].quantile(HIST_CLIP_Q)),
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Favorable (MFE)", "Adverse (MAE)"],
        shared_yaxes=True,
    )

    # MFE 直方图
    fig.add_trace(
        go.Histogram(
            x=spy_mfe_mae["mfe_pct"].to_numpy(),
            xbins=dict(start=0, end=SPY_HIST_MAX, size=SPY_HIST_MAX / 50),
            name="MFE",
            marker_color=COLORS["positive"],
        ),
        row=1,
        col=1,
    )

    # MAE 直方图
    fig.add_trace(
        go.Histogram(
            x=spy_mfe_mae["mae_pct"].to_numpy(),
            xbins=dict(start=0, end=SPY_HIST_MAX, size=SPY_HIST_MAX / 50),
            name="MAE",
            marker_color=COLORS["negative"],
        ),
        row=1,
        col=2,
    )

    # 标出中位数，让本节比较的差异能从图上直接读出。
    for col, median in ((1, mfe_pctls[50]), (2, mae_pctls[50])):
        fig.add_vline(
            x=median,
            line_dash="dash",
            line_color=COLORS["neutral"],
            row=1,
            col=col,
            annotation_text="median",
            annotation_font_size=10,
        )

    # 显示文字：SPY 在 `{ETF_HORIZON}` 天内的有利与不利变动
    fig.update_layout(
        title=f"SPY {ETF_HORIZON}-day favorable and adverse excursions",
        showlegend=False,
        height=400,
    )
    fig.update_xaxes(title_text="Excursion (%)", range=[0, SPY_HIST_MAX], row=1, col=1)
    fig.update_xaxes(title_text="Excursion (%)", range=[0, SPY_HIST_MAX], row=1, col=2)
    fig.update_yaxes(title_text="Count", row=1, col=1)

    # 显示文字：两张直方图并列，共用从零到约 25% 的变动幅度横轴和同一频数纵轴，各以虚线标出中位数。左图绿色的有利变动呈宽而右偏的峰，众数约 2.5%，中位数略高于 3%。右图红色的不利变动在零处更尖，首根柱的高度超过左图最高柱的两倍，中位数约 2%。两者的尾部都延伸至约 15%，不利变动的尾部更厚。
    show_plotly_with_alt(
        fig,
        alt=(
            "Two histograms side by side on a shared excursion axis running from zero to "
            "about twenty-five percent and a shared count axis, with a dashed median line "
            "in each. The left panel, favorable excursions in green, is a broad right-"
            "skewed hump whose mode sits near two and a half percent and whose median line "
            "falls just past three percent. The right panel, adverse excursions in red, is "
            "far more sharply peaked at zero - its first bar is more than twice the tallest "
            "bar on the left - and its median line sits near two percent. Both tail out to "
            "roughly fifteen percent, and the adverse tail is the heavier of the two."
        ),
    )

# %% [markdown]
# 两种分布形状的差异，中位数只能说明一半。SPY 典型的有利变动更大，上方打印的 MFE 中位数高于 MAE 中位数。但不利变动既更集中在零附近，*又*有更厚的尾部，因此在分位数更高时，次序会翻转：第 90 百分位（p90）的不利变动大于同分位的有利变动。从 MFE 推算止盈、从 MAE 推算止损，两者的比例会随分位数改变。所以下面的建议表在多个分位数上分别报告两者，不只给一个固定盈亏比。

# %% [markdown]
# <a id="crypto-analysis-hourly"></a>
#
# ## 加密资产分析（小时频）
#
# 加密资产的波动率更高，需要更宽的障碍。

# %%
try:
    crypto = load_crypto_perps()

    # 以 BTC 为分析对象
    btc = crypto.filter(pl.col("symbol") == "BTCUSDT").sort("timestamp")

    # 筛选近期数据（将字面值转换为与列一致的数据类型）
    btc = btc.filter(
        pl.col("timestamp")
        >= pl.lit(datetime.strptime(CRYPTO_START_DATE, "%Y-%m-%d").replace(tzinfo=UTC)).cast(
            btc["timestamp"].dtype
        )
    )

    # 显示文字：BTC 小时数据：`{len(btc):,}` 根行情柱
    print(f"BTC hourly data: {len(btc):,} bars")
    # 显示文字：日期范围：`{btc['timestamp'].min()}` 至 `{btc['timestamp'].max()}`
    print(f"Date range: {btc['timestamp'].min()} to {btc['timestamp'].max()}")

    btc_mfe_mae = compute_mfe_mae(btc, "timestamp", "close", CRYPTO_HORIZON, unit="pct", side=1)

    # 汇总统计量
    # 显示文字：BTC 的 MFE/MAE 统计量（期限 `{CRYPTO_HORIZON}` 小时，n=`{len(btc_mfe_mae):,}`）：
    print(f"\nBTC MFE/MAE Statistics ({CRYPTO_HORIZON}h horizon, n={len(btc_mfe_mae):,}):")
    # 显示文字：MFE 均值：`{btc_mfe_mae['mfe_pct'].mean():.2f}`%
    print(f"  MFE mean: {btc_mfe_mae['mfe_pct'].mean():.2f}%")
    # 显示文字：MFE 中位数：`{btc_mfe_mae['mfe_pct'].median():.2f}`%
    print(f"  MFE median: {btc_mfe_mae['mfe_pct'].median():.2f}%")
    # 显示文字：MAE 均值：`{btc_mfe_mae['mae_pct'].mean():.2f}`%
    print(f"  MAE mean: {btc_mfe_mae['mae_pct'].mean():.2f}%")
    # 显示文字：MAE 中位数：`{btc_mfe_mae['mae_pct'].median():.2f}`%
    print(f"  MAE median: {btc_mfe_mae['mae_pct'].median():.2f}%")

    # 用于选择障碍的百分位数
    btc_mfe_pctls = compute_percentiles(btc_mfe_mae["mfe_pct"], [25, 50, 75, 90, 95])
    btc_mae_pctls = compute_percentiles(btc_mfe_mae["mae_pct"], [25, 50, 75, 90, 95])

    # 显示文字：MFE 百分位数：`{btc_mfe_pctls}`
    print(f"\nMFE Percentiles: {btc_mfe_pctls}")
    # 显示文字：MAE 百分位数：`{btc_mae_pctls}`
    print(f"MAE Percentiles: {btc_mae_pctls}")

except Exception as e:
    # 显示文字：未找到加密资产数据，跳过：`{e}`
    print(f"Crypto data not found - skipping: {e}")
    btc_mfe_mae = None

# %% [markdown]
# <a id="crypto-mfemae-distribution"></a>
#
# ### 加密资产的 MFE/MAE 分布

# %%
if btc_mfe_mae is not None:
    # 与上面 SPY 子图理由相同，使用统一坐标范围。
    BTC_HIST_MAX = max(
        float(btc_mfe_mae["mfe_pct"].quantile(HIST_CLIP_Q)),
        float(btc_mfe_mae["mae_pct"].quantile(HIST_CLIP_Q)),
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Favorable (MFE)", "Adverse (MAE)"],
        shared_yaxes=True,
    )

    # MFE 直方图
    fig.add_trace(
        go.Histogram(
            x=btc_mfe_mae["mfe_pct"].to_numpy(),
            xbins=dict(start=0, end=BTC_HIST_MAX, size=BTC_HIST_MAX / 50),
            name="MFE",
            marker_color=COLORS["positive"],
        ),
        row=1,
        col=1,
    )

    # MAE 直方图
    fig.add_trace(
        go.Histogram(
            x=btc_mfe_mae["mae_pct"].to_numpy(),
            xbins=dict(start=0, end=BTC_HIST_MAX, size=BTC_HIST_MAX / 50),
            name="MAE",
            marker_color=COLORS["negative"],
        ),
        row=1,
        col=2,
    )

# %% [markdown]
# 每幅子图的参考线取自该图本身的第 75 百分位。过去这条线固定在 2%，理由是“加密资产通常这么设”；而这篇笔记本的论点正是应由实测确定障碍宽度，不能直接假定某个整数为典型值。后续校准所依据的都是实测 p75。分别画出两幅图各自的数值，才看得出两者究竟是否对称。

# %%
if btc_mfe_mae is not None:
    for col, pctl in ((1, btc_mfe_pctls[75]), (2, btc_mae_pctls[75])):
        fig.add_vline(
            x=pctl,
            line_dash="dash",
            line_color=COLORS["copper"],
            row=1,
            col=col,
            annotation_text="75th pctl",
            annotation_font_size=10,
        )

    # 显示文字：BTC 在 `{CRYPTO_HORIZON}` 小时内的有利与不利变动
    fig.update_layout(
        title=f"BTC {CRYPTO_HORIZON}-hour favorable and adverse excursions",
        showlegend=False,
        height=400,
    )
    fig.update_xaxes(title_text="Excursion (%)", range=[0, BTC_HIST_MAX], row=1, col=1)
    fig.update_xaxes(title_text="Excursion (%)", range=[0, BTC_HIST_MAX], row=1, col=2)
    fig.update_yaxes(title_text="Count", row=1, col=1)

    # 显示文字：两张直方图并列，共用从零到约 9% 的变动幅度横轴和频数纵轴，各以虚线标出第 75 百分位。左侧绿色为有利变动，右侧红色为不利变动。两者都从约六千个观测的第一格最高点快速下降，到 7% 左右已接近零。两条虚线位置几乎相同，都略低于 2%，两种形状肉眼难以区分。
    show_plotly_with_alt(
        fig,
        alt=(
            "Two histograms side by side on a shared excursion axis from zero to about "
            "nine percent and a shared count axis, with a dashed 75th-percentile line in "
            "each. The left panel holds favorable excursions in green and the right panel "
            "adverse excursions in red. Both decay steeply from a maximum in the first bin "
            "of roughly six thousand observations and both thin to nothing by seven "
            "percent. The two dashed lines stand at almost the same place, a little under "
            "two percent, and the two shapes are hard to tell apart by eye."
        ),
    )

# %% [markdown]
# 两张 BTC 子图几乎可以互换：上面打印的有利与不利变动中位数一致到小数点后第二位，第 75 百分位亦如此。对该永续合约，八小时时间窗口内向上和向下走出的幅度差不多，这符合对称障碍对的假设，而上面日频股票的情况则不符合。请注意，这个结论针对所用期限，不能推广成加密资产的一般性质。SPY 和 ES 的不对称是在二十一个交易日内形成的；漂移相对于随机波动，需要时间才能累积到可观察的程度。

# %% [markdown]
# <a id="futures-analysis-daily"></a>
#
# ## 期货分析（日频）
#
# 期货需考虑机构资金流与换月。
#
# `load_cme_futures` 针对每个交易时段的*每个期限档位*分别返回一行，档位 0、1 和 2 合起来每个时段有三行。`compute_mfe_mae` 通过 `shift(-k)` 在给定行序上移动未来窗口。若直接传入未过滤的面板，窗口将在三份不同合约之间移动，而非沿同一份合约向未来移动，所有变动幅度统计都会被夸大。这些统计要导出到 `mfe_mae_summary.json`，供正文引用障碍宽度，因此下方代码先过滤再排序。

# %%
try:
    es = load_cme_futures(products=["ES"])

    # 统一时间戳列名（日频数据使用 session_date）
    if "session_date" in es.columns:
        es = es.rename({"session_date": "timestamp"})
    elif "ts_event" in es.columns:
        es = es.rename({"ts_event": "timestamp"})
    elif "date" in es.columns:
        es = es.rename({"date": "timestamp"})
    # 只保留近月合约，并在排序之前处理，见本单元上面的说明。
    if "tenor" in es.columns:
        n_before = len(es)
        es = es.filter(pl.col("tenor") == 0)
        # 显示文字：仅保留近月合约：`{n_before:,}` 行中保留 `{len(es):,}` 行（剔除期限档位 1 和 2）
        print(f"Front contract only: {len(es):,} of {n_before:,} rows (tenors 1 and 2 dropped)")

    es = es.sort("timestamp")

    # 按日期范围过滤（将字面值转换为与列类型一致）
    es = es.filter(
        pl.col("timestamp")
        >= pl.lit(datetime.strptime(FUTURES_START_DATE, "%Y-%m-%d").replace(tzinfo=UTC)).cast(
            es["timestamp"].dtype
        )
    )

    # 显示文字：ES 期货数据：`{len(es):,}` 根行情柱
    print(f"ES futures data: {len(es):,} bars")
    # 显示文字：日期范围：`{es['timestamp'].min()}` 至 `{es['timestamp'].max()}`
    print(f"Date range: {es['timestamp'].min()} to {es['timestamp'].max()}")

    # 使用经过换月调整的序列（adj_*）计算幅度，以免换月跳空被算作有利或不利变动。
    es_mfe_mae = compute_mfe_mae(
        es,
        "timestamp",
        "adj_close",
        FUTURES_HORIZON,
        high_col="adj_high",
        low_col="adj_low",
        unit="pct",
        side=1,
    )

    # 汇总统计量
    # 显示文字：ES 的 MFE/MAE 统计量（期限 `{FUTURES_HORIZON}` 天，n=`{len(es_mfe_mae):,}`）：
    print(f"\nES MFE/MAE Statistics ({FUTURES_HORIZON}d horizon, n={len(es_mfe_mae):,}):")
    # 显示文字：MFE 均值：`{es_mfe_mae['mfe_pct'].mean():.2f}`%
    print(f"  MFE mean: {es_mfe_mae['mfe_pct'].mean():.2f}%")
    # 显示文字：MFE 中位数：`{es_mfe_mae['mfe_pct'].median():.2f}`%
    print(f"  MFE median: {es_mfe_mae['mfe_pct'].median():.2f}%")
    # 显示文字：MAE 均值：`{es_mfe_mae['mae_pct'].mean():.2f}`%
    print(f"  MAE mean: {es_mfe_mae['mae_pct'].mean():.2f}%")
    # 显示文字：MAE 中位数：`{es_mfe_mae['mae_pct'].median():.2f}`%
    print(f"  MAE median: {es_mfe_mae['mae_pct'].median():.2f}%")

    es_mfe_pctls = compute_percentiles(es_mfe_mae["mfe_pct"], [25, 50, 75, 90, 95])
    es_mae_pctls = compute_percentiles(es_mfe_mae["mae_pct"], [25, 50, 75, 90, 95])
    # 显示文字：MFE 百分位数：`{es_mfe_pctls}`
    print(f"\nMFE Percentiles: {es_mfe_pctls}")
    # 显示文字：MAE 百分位数：`{es_mae_pctls}`
    print(f"MAE Percentiles: {es_mae_pctls}")

    es_atr = compute_atr(
        es, "timestamp", high_col="adj_high", low_col="adj_low", close_col="adj_close", unit="pct"
    )
    es_avg_atr = float(es_atr["atr_pct"].mean())
    # 显示文字：ES 的 14 天 ATR：`{es_avg_atr:.2f}`%（平均）
    print(f"\nES 14-day ATR: {es_avg_atr:.2f}% (average)")

except Exception as e:
    # 显示文字：未找到期货数据，跳过：`{e}`
    print(f"Futures data not found - skipping: {e}")
    es_mfe_mae = None
    es_atr = None
    es_avg_atr = None

# %% [markdown]
# <a id="mfemae-scatter-plot"></a>
#
# ## MFE/MAE 散点图
#
# 散点图展示联合分布，有助于寻找候选的上下障碍组合，在图上对应由两道界限划出的矩形。

# %%
if spy_mfe_mae is not None:
    # 为提高绘制性能进行抽样：超过 10k 个点（1 万点以上）不仅渲染慢，点也会彼此遮盖。
    sample_size = min(2000, len(spy_mfe_mae))
    sample = spy_mfe_mae.sample(sample_size, seed=SEED)

    # 固定坐标轴范围以便复现
    x_max = float(spy_mfe_mae["mae_pct"].quantile(0.99))
    y_max = float(spy_mfe_mae["mfe_pct"].quantile(0.99))

    fig = go.Figure()

    # 散点图使用较大的标记和较低的不透明度，以提高印刷时的清晰度
    fig.add_trace(
        go.Scatter(
            x=sample["mae_pct"].to_numpy(),
            y=sample["mfe_pct"].to_numpy(),
            mode="markers",
            marker=dict(size=5, opacity=0.3, color=COLORS["neutral"]),
            name="Observations",
        )
    )

# %%
if spy_mfe_mae is not None:
    # 不同分位数使用不同线型。用 yshift 错开三条垂直 MAE 参考线的标签，避免在顶部坐标轴处重叠。
    pctl_styles = [
        (50, COLORS["blue"], "solid", "p50", 0),
        (75, COLORS["copper"], "dash", "p75", -16),
        (90, COLORS["neutral"], "dot", "p90", -32),
    ]

    for pctl, color, dash, label, yshift in pctl_styles:
        mae_val = float(spy_mfe_mae["mae_pct"].quantile(pctl / 100))
        mfe_val = float(spy_mfe_mae["mfe_pct"].quantile(pctl / 100))

        # MFE 阈值（止盈）的水平线
        fig.add_hline(
            y=mfe_val,
            line_dash=dash,
            line_color=color,
            line_width=1.5,
            annotation_text=f"MFE {label}: {mfe_val:.1f}%",
            annotation_font_size=10,
        )

        # MAE 阈值（止损）的垂直线
        fig.add_vline(
            x=mae_val,
            line_dash=dash,
            line_color=color,
            line_width=1.5,
            annotation_text=f"MAE {label}: {mae_val:.1f}%",
            annotation_font_size=10,
            annotation_yshift=yshift,
        )

    # 显示文字：SPY 的 `{ETF_HORIZON}` 天变动幅度，两轴标出各自的分位数界限
    # 显示文字：最大不利变动（%）
    # 显示文字：最大有利变动（%）
    fig.update_layout(
        title=f"SPY {ETF_HORIZON}-day excursions, with percentile cuts on each axis",
        xaxis_title="Maximum Adverse Excursion (%)",
        yaxis_title="Maximum Favorable Excursion (%)",
        xaxis_range=[0, x_max],
        yaxis_range=[0, y_max],
        height=500,
        width=600,
        font=dict(size=12),
    )
    # 显示文字：散点图展示了抽取的 2,000 个 SPY 入场点。横轴为最大不利变动，范围从 0 到约 16%；纵轴为最大有利变动，范围从 0 到约 12%。图中有六条带标签的参考线：三条水平线标出有利变动分布的第 50、75 和 90 百分位，三条垂直线标出不利变动分布的相应百分位。散点密集在左下角，靠近两条中位数参考线，越向外越稀疏，看不出明显的对角线结构。仅凭有利变动幅度大，无法预测不利变动幅度小。不利变动的百分位线间距远大于有利变动的百分位线间距，说明随着百分位升高，不利变动幅度向尾部延伸得更快。
    show_plotly_with_alt(
        fig,
        alt=(
            "A scatter of 2,000 sampled SPY entries with the maximum adverse excursion on "
            "the horizontal axis, zero to about sixteen percent, and the maximum favorable "
            "excursion on the vertical, zero to about twelve percent. Six labelled "
            "reference lines cross the plot: three horizontal at the 50th, 75th and 90th "
            "percentiles of the favorable distribution and three vertical at the same "
            "percentiles of the adverse one. Points crowd into the lower-left corner "
            "against both median lines and thin out steadily outward, with no visible "
            "diagonal structure - a large favorable excursion does not predict a small "
            "adverse one. The adverse percentile lines are spaced much further apart than "
            "the favorable ones, so the adverse axis stretches faster into its tail."
        ),
    )

# %% [markdown]
# 散点云没有对角线走势，这正是图的重点。各入场点并未自然分成只涨不回撤的“好交易”和只跌不上涨的“坏交易”。在一个方向走得远的行情，多数也会在另一个方向走一段。联合分布中找不到一个障碍矩形，能保住有利波幅且排除不利波幅。选择障碍是在决定先截断哪个方向，不是把样本划成只涨和只跌两类。
#
# 另一层信息来自参考线的间距。有利变动的分位线靠得很近，不利变动的间距更宽。因此从中位移到第 90 百分位，止损所增加的余地远大于止盈按相同分位跨度移动所增加的余地。这种分布形状正是下方建议表的依据。

# %% [markdown]
# <a id="regime-conditional-analysis"></a>
#
# ## 按市场状态进行条件分析
#
# 障碍的效果随市场状态变化。高波动时期需要更宽的障碍，以避免过早触发止损。

# %%
if spy_mfe_mae is not None and spy_atr is not None:
    # 将 MFE/MAE 与 ATR 连接，用于按市场状态分组
    spy_regime = spy_mfe_mae.join(
        spy_atr.select(["timestamp", "atr_pct"]),
        on="timestamp",
        how="left",
    ).drop_nulls()

    # 按 ATR 的百分位数划分波动率状态
    low_vol_thresh = spy_regime["atr_pct"].quantile(0.33)
    high_vol_thresh = spy_regime["atr_pct"].quantile(0.67)

    spy_regime = spy_regime.with_columns(
        [
            pl.when(pl.col("atr_pct") <= low_vol_thresh)
            .then(pl.lit("Low Vol"))
            .when(pl.col("atr_pct") >= high_vol_thresh)
            .then(pl.lit("High Vol"))
            .otherwise(pl.lit("Normal"))
            .alias("regime")
        ]
    )

    # 显示文字：=== 按市场状态进行条件分析（SPY）===
    print("\n=== Regime-Conditional Analysis (SPY) ===")
    for regime in ["Low Vol", "Normal", "High Vol"]:
        regime_data = spy_regime.filter(pl.col("regime") == regime)
        if len(regime_data) > 50:
            print(f"\n{regime} (n={len(regime_data):,}):")
            # 显示文字：MFE 中位数：`{regime_data['mfe_pct'].median():.2f}`%
            print(f"  MFE median: {regime_data['mfe_pct'].median():.2f}%")
            # 显示文字：MAE 中位数：`{regime_data['mae_pct'].median():.2f}`%
            print(f"  MAE median: {regime_data['mae_pct'].median():.2f}%")
            # 显示文字：ATR 均值：`{regime_data['atr_pct'].mean():.2f}`%
            print(f"  ATR avg: {regime_data['atr_pct'].mean():.2f}%")

# %% [markdown]
# <a id="barrier-validation-via-hit-type-analysis"></a>
#
# ## 用障碍触发类型进行验证
#
# 仅有 MFE/MAE 不能说明先触及哪一道障碍。这里实际运行三重障碍法，查看各触发类型的分布来验证设置。

# %% [markdown]
# 以下障碍宽度来自实测的变动分位数，不取预设的整数。这正符合本篇的目的：*通过实际价格变动分析确定障碍宽度*。用 MFE 分布确定止盈、用 MAE 分布确定止损，两者取相同的分位数，因此各标签名称直接反映数值所依据的统计量。

# %%
if spy is not None:
    configs = [
        (f"{label} (p{p})", mfe_pctls[p] / 100, mae_pctls[p] / 100)
        for label, p in (("Tight", 50), ("Medium", 75), ("Wide", 90))
    ]

    # 显示文字：根据 SPY 自身变动幅度分布推导的障碍宽度：
    print("Barrier widths derived from SPY's own excursion distribution:")
    for name, tp, sl in configs:
        print(f"  {name}: TP={tp:.2%} (MFE), SL={sl:.2%} (MAE)")

    # 显示文字：=== 障碍触发验证（SPY，`{ETF_HORIZON}` 天）===
    print(f"\n=== Barrier Hit Validation (SPY {ETF_HORIZON}d) ===")

    # triple_barrier_labels 需要 Datetime 类型的时间戳（转换为 NumPy 时使用）
    spy_dt = spy.with_columns(pl.col("timestamp").cast(pl.Datetime("ms")))

    for name, tp, sl in configs:
        config = LabelingConfig.triple_barrier(
            upper_barrier=tp,
            lower_barrier=sl,
            max_holding_period=ETF_HORIZON,
            side=1,
        )

        labels = triple_barrier_labels(spy_dt, config=config, price_col="close")

        # 障碍触发类型分布
        hit_dist = labels.group_by("barrier_hit").len().sort("barrier_hit")

        # 标签确定所需时间的统计量
        if "resolution_time" in labels.columns:
            avg_res_time = labels["resolution_time"].mean()
        else:
            avg_res_time = None

        print(f"\n{name} (TP={tp:.1%}, SL={sl:.1%}):")
        for row in hit_dist.iter_rows(named=True):
            pct = row["len"] / len(labels) * 100
            print(f"  {row['barrier_hit']}: {row['len']:,} ({pct:.1f}%)")

        if avg_res_time:
            # 显示文字：平均确定时间：`{avg_res_time:.1f}` 根行情柱
            print(f"  Avg resolution: {avg_res_time:.1f} bars")

# %% [markdown]
# <a id="recommendations-summary"></a>
#
# ## 设置建议汇总
#
# 每种工具都依据自身的变动分布，在同一分位数上由 MFE 读取止盈、由 MAE 读取止损。下表根据实测分位数自动生成，没有手工填入。这正是整个练习的目的：障碍宽度是在判断价格能走多远，而本篇已经实测了价格走出的幅度。
#
# 对于两种日频工具，表中还给出按波动率缩放止损时所用的 ATR 倍数。它是逐笔入场计算的比值 `MAE(t) / ATR(t)` 的第 75 百分位，**不能**用变动幅度的 p75 除以平均 ATR 代替。两者是不同的数值，只有前者回答了按 ATR 缩放止损的问题。设在 `k x ATR(t)` 的止损距离每天都重新调整，因此应当取第 75 百分位的是*比值*。两个汇总量相除，只能得到典型值之比，会忽略 ATR 与它所缩放的变动幅度一起变化这一事实。ATR 倍数是实测分布的*结果*，不是输入参数，所以不同品种会得出不同的倍数，而不是预先选定的某个整数。


# %%
def atr_scaled_stop_multiple(
    mfe_mae: pl.DataFrame, atr: pl.DataFrame, quantile: float = 0.75
) -> float | None:
    # 中文说明
    # MAE(t) / ATR(t) 的 p75，即波动率缩放止损所需的倍数。
    """p75 of MAE(t) / ATR(t), the multiple a volatility-scaled stop needs."""
    joined = mfe_mae.join(atr.select(["timestamp", "atr_pct"]), on="timestamp", how="inner")
    ratio = (
        joined.filter(pl.col("atr_pct") > 0)
        .select((pl.col("mae_pct") / pl.col("atr_pct")).alias("r"))
        .drop_nulls()["r"]
    )
    return float(ratio.quantile(quantile)) if len(ratio) else None


barrier_rows = []

if spy_mfe_mae is not None:
    barrier_rows.append(
        (
            "ETF (SPY)",
            f"{ETF_HORIZON}d",
            mfe_pctls,
            mae_pctls,
            atr_scaled_stop_multiple(spy_mfe_mae, spy_atr),
        )
    )
if btc_mfe_mae is not None:
    btc_mfe_pctls = compute_percentiles(btc_mfe_mae["mfe_pct"], [50, 75])
    btc_mae_pctls = compute_percentiles(btc_mfe_mae["mae_pct"], [50, 75])
    barrier_rows.append(("Crypto (BTC)", f"{CRYPTO_HORIZON}h", btc_mfe_pctls, btc_mae_pctls, None))
if es_mfe_mae is not None:
    barrier_rows.append(
        (
            "Futures (ES)",
            f"{FUTURES_HORIZON}d",
            es_mfe_pctls,
            es_mae_pctls,
            atr_scaled_stop_multiple(es_mfe_mae, es_atr),
        )
    )

# 显示文字：依据各交易品种自身变动分布推导的障碍宽度
print("Barrier widths derived from each instrument's own excursion distribution\n")
header = f"{'Instrument':<14}{'Horizon':<9}{'TP p50':>8}{'SL p50':>8}{'TP p75':>8}{'SL p75':>8}"
print(header + f"{'stop, p75 of MAE/ATR':>23}")
print("-" * (len(header) + 23))
for name, horizon, mfe_p, mae_p, stop_mult in barrier_rows:
    line = (
        f"{name:<14}{horizon:<9}"
        f"{mfe_p[50]:>7.2f}%{mae_p[50]:>7.2f}%{mfe_p[75]:>7.2f}%{mae_p[75]:>7.2f}%"
    )
    line += f"{stop_mult:>22.2f}x" if stop_mult is not None else f"{'n/a':>23}"
    print(line)

if spy_mfe_mae is not None and es_mfe_mae is not None:
    if ETF_HORIZON == FUTURES_HORIZON:
        # 显示文字：ES 与 SPY 不利变动比较，持有期同为 `{FUTURES_HORIZON}` 天：
        print(f"\nES vs SPY adverse excursions, same {FUTURES_HORIZON}-day horizon:")
    else:
        # 显示文字：ES 与 SPY 的不利变动不可直接比较：SPY 的期限是 `{ETF_HORIZON}` 天，ES 的期限是 `{FUTURES_HORIZON}` 天：
        print(
            f"\nES vs SPY adverse excursions - NOT comparable, SPY is over "
            f"{ETF_HORIZON} days and ES over {FUTURES_HORIZON}:"
        )
    for label, q in (("median", 50), ("p75", 75)):
        # 显示文字：MAE `{label:<7}`：SPY（`{ETF_HORIZON}` 天）`{mae_pctls[q]:.2f}`%，ES（`{FUTURES_HORIZON}` 天）`{es_mae_pctls[q]:.2f}`%
        print(
            f"  MAE {label:<7} SPY ({ETF_HORIZON}d) {mae_pctls[q]:.2f}%"
            f"   ES ({FUTURES_HORIZON}d) {es_mae_pctls[q]:.2f}%"
        )

# %% [markdown]
# **如何读表。** BTC 单个资金费周期的变动幅度，比日频工具在一个交易月内的变动小一个数量级，原因是期限而非资产类别。对 BTC，资金费结算周期确定了持仓期，因而固定百分比障碍在此可行。对 SPY 和 ES，p75 不利变动对应的止损*宽于*一倍 ATR；若顺手设置 `1xATR` 的止损，就可能被普通波动扫出场。
#
# 上面也打印了 ES 与 SPY 的比较。两者持有期相同时比较才成立；期限不一致时输出会明确提示。使用随本篇提供的期限，ES 在两个分位数上的不利变动均宽于 SPY，因此实测并不支持“股指期货应比对应 ETF 采用*更紧*止损”的直觉。这里与**用障碍触发类型进行验证**一节讨论过的止盈/止损排序是同一个陷阱：凭感觉认定的不对称听起来合理，实测方向却恰好相反。

# %% [markdown]
# **主要发现**
#
# 1. 障碍宽度是特定交易品种在特定持有期的属性，并非一种资产类别固定不变的属性。打印出来的表就是校准结果，每次重新计算数据也会重新校准。
# 2. 按波动率状态分组的影响大于品种选择：条件分析表显示，高波动三分位组的变动幅度约是低波动组的两倍，差距大于 SPY 与 ES 之间的任何差别。
# 3. 随 ATR 缩放的障碍可适应状态转变。只有持有期较短且由外部因素固定时，固定百分比障碍才有充分依据。

# %% [markdown]
# <a id="export-statistics-for-documentation"></a>
#
# ## 为文档导出统计量
#
# 保存汇总统计量，供章节正文引用。

# %%
# 汇集各项汇总统计量
summary = {
    "generated_at": datetime.now(UTC).isoformat(),
    "horizons": {
        "etf_spy": ETF_HORIZON,
        "crypto_btc": CRYPTO_HORIZON,
        "futures_es": FUTURES_HORIZON,
    },
    "datasets": {},
}

if spy_mfe_mae is not None:
    summary["datasets"][f"etf_spy_{ETF_HORIZON}d"] = {
        "n_observations": len(spy_mfe_mae),
        "mfe_median": float(spy_mfe_mae["mfe_pct"].median()),
        "mfe_75th": float(spy_mfe_mae["mfe_pct"].quantile(0.75)),
        "mfe_90th": float(spy_mfe_mae["mfe_pct"].quantile(0.90)),
        "mae_median": float(spy_mfe_mae["mae_pct"].median()),
        "mae_75th": float(spy_mfe_mae["mae_pct"].quantile(0.75)),
        "mae_90th": float(spy_mfe_mae["mae_pct"].quantile(0.90)),
    }
    if spy_atr is not None:
        summary["datasets"][f"etf_spy_{ETF_HORIZON}d"]["atr_pct_avg"] = float(
            spy_atr["atr_pct"].mean()
        )

# %%
# BTC 与 ES 的汇总统计量
if btc_mfe_mae is not None:
    summary["datasets"][f"crypto_btc_{CRYPTO_HORIZON}h"] = {
        "n_observations": len(btc_mfe_mae),
        "mfe_median": float(btc_mfe_mae["mfe_pct"].median()),
        "mfe_75th": float(btc_mfe_mae["mfe_pct"].quantile(0.75)),
        "mfe_90th": float(btc_mfe_mae["mfe_pct"].quantile(0.90)),
        "mae_median": float(btc_mfe_mae["mae_pct"].median()),
        "mae_75th": float(btc_mfe_mae["mae_pct"].quantile(0.75)),
        "mae_90th": float(btc_mfe_mae["mae_pct"].quantile(0.90)),
    }

if es_mfe_mae is not None:
    summary["datasets"][f"futures_es_{FUTURES_HORIZON}d"] = {
        "n_observations": len(es_mfe_mae),
        "mfe_median": float(es_mfe_mae["mfe_pct"].median()),
        "mfe_75th": float(es_mfe_mae["mfe_pct"].quantile(0.75)),
        "mfe_90th": float(es_mfe_mae["mfe_pct"].quantile(0.90)),
        "mae_median": float(es_mfe_mae["mae_pct"].median()),
        "mae_75th": float(es_mfe_mae["mae_pct"].quantile(0.75)),
        "mae_90th": float(es_mfe_mae["mae_pct"].quantile(0.90)),
    }

# %%
# 打印汇总
# 显示文字：=== 供章节引用的汇总统计量 ===
print("\n=== Summary Statistics for Chapter Reference ===")
for dataset, stats in summary.get("datasets", {}).items():
    print(f"\n{dataset}:")
    for k, v in stats.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.2f}")
        else:
            print(f"  {k}: {v}")

# 保存为 JSON，供章节引用
if SAVE_OUTPUT:
    output_path = OUTPUT_DIR / "mfe_mae_summary.json"
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)
    # 显示文字：已将汇总保存至：`{output_path}`
    print(f"\nSaved summary to: {output_path}")

# %% [markdown]
# <a id="multi-horizon-excursion-analysis"></a>
#
# ## 多持有期变动幅度分析
#
# 上面的手写实现每次分析一个期限。`ml4t-diagnostic` 提供 `analyze_excursions()`，一次调用即可分析多个期限，适合比较不同持有期的障碍宽度。

# %%
if spy is not None:
    spy_close = spy["close"]
    # 始终包含已声明的 ETF 期限，确保下方比较能读到相应的一行。
    horizons = sorted({5, 10, ETF_HORIZON, 2 * ETF_HORIZON})
    result = analyze_excursions(
        spy_close,
        horizons=horizons,
        percentiles=[25, 50, 75, 90],
    )

    # 显示文字：多期限变动幅度分析（SPY），观测数：`{result.n_samples:,}`
    print(f"Multi-Horizon Excursion Analysis (SPY) - observations: {result.n_samples:,}")

    multi_horizon_rows = [
        {
            "horizon_days": h,
            "mfe_p50_pct": round(result.get_percentile(h, 50, "mfe") * 100, 2),
            "mfe_p75_pct": round(result.get_percentile(h, 75, "mfe") * 100, 2),
            "mae_p50_pct": round(result.get_percentile(h, 50, "mae") * 100, 2),
            "mae_p75_pct": round(result.get_percentile(h, 75, "mae") * 100, 2),
        }
        for h in horizons
    ]
    multi_horizon_df = pl.DataFrame(multi_horizon_rows)
    display(multi_horizon_df)

# %% [markdown]
# 上表出现了两种符号约定。**ETF 分析**中的手写 MFE/MAE 计算把两个方向的幅度都截为非负，不利变动也用正百分比表示。库函数 `analyze_excursions` 将不利变动报告为*有符号*的偏离；价格低于入场价时为负，所以 `mae_p50_pct` 会显示负值。两种约定都成立，校准障碍只需取幅度。两种结果相近但不完全一致：库使用收盘价，手写版本则使用日内最高和最低价，因此手写版本计算的幅度较宽。下方给出了具体差异。

# %%
# 比较手写单期限计算与库实现的多期限计算
if spy_mfe_mae is not None:
    # 显示文字：--- 手写版本与库实现比较（期限 `{ETF_HORIZON}` 天）---
    print(f"--- Manual vs Library ({ETF_HORIZON}d horizon) ---")
    manual_mfe_50 = spy_mfe_mae["mfe_pct"].quantile(0.5)
    library_mfe_50 = result.get_percentile(ETF_HORIZON, 50, "mfe") * 100
    manual_mae_50 = spy_mfe_mae["mae_pct"].quantile(0.5)
    library_mae_50_abs = abs(result.get_percentile(ETF_HORIZON, 50, "mae") * 100)
    # 显示文字：手写 MFE 的 p50（使用最高价）：`{manual_mfe_50:.2f}`%
    print(f"Manual  MFE p50 (uses high):  {manual_mfe_50:.2f}%")
    # 显示文字：库实现 MFE 的 p50（使用收盘价）：`{library_mfe_50:.2f}`%
    print(f"Library MFE p50 (uses close): {library_mfe_50:.2f}%")
    # 显示文字：手写 |MAE| 的 p50（使用最低价）：`{manual_mae_50:.2f}`%
    print(f"Manual  |MAE| p50 (uses low):   {manual_mae_50:.2f}%")
    # 显示文字：库实现 |MAE| 的 p50（使用收盘价）：`{library_mae_50_abs:.2f}`%
    print(f"Library |MAE| p50 (uses close): {library_mae_50_abs:.2f}%")
    # 显示文字：手写版本通过最高和最低价捕捉日内极值，库只使用收盘价。最高和最低价能捕捉到更宽的变动幅度，更适合用于选择障碍宽度。
    print(
        "\nManual uses high/low prices for intraday extremes; the library uses "
        "close prices only. High/low captures wider excursions and is the "
        "more appropriate reference for barrier-width selection."
    )

# %% [markdown]
# <a id="summary"></a>
#
# ## 小结
#
# 本篇为三重障碍参数提供了实证依据：
#
# 1. **MFE/MAE 向量化**：利用 Polars 横向操作高效计算。
# 2. **ATR**：用 Wilder 平滑处理真实波幅。
# 3. **非负幅度**：按定义在 0 处截断 MFE/MAE。
# 4. **按状态校准**：高波动期需要更宽的障碍。
# 5. **按触发类型验证**：通过触发分布验证障碍宽度。
#
# <a id="key-results"></a>
#
# ### 主要结果
#
# - **障碍宽度靠测量确定**：触发类型验证使用 MFE 和 MAE 的分位数来设定宽度，建议表按品种列出实测值。重跑会重新校准，而不是验证正文里写死的数字。
# - **不对称的方向与通常的直觉相反**：在第 90 百分位，SPY 的止损应比止盈更宽，而 ES 的不利变动比 SPY 更宽，两点都与传统说法相反。
# - **波动率缩放**：对于日频策略是必要的；对于加密资产资金费周期等持有期很短且由外部固定的情形，相对不那么关键。
#
# <a id="production-usage"></a>
#
# ### 生产中的用法
#
# 导出的 `mfe_mae_summary.json` 可供章节正文引用。要做自己的校准，用具体的交易品种和持有期限重新运行本篇即可。
