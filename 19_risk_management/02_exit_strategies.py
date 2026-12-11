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
# <a id="exit-strategies-for-risk-management"></a>
#
# # 风险管理中的离场策略
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# 使用真实 ETF 数据比较能够保护利润、限制亏损的离场策略：
# 固定止损、跟踪止损、按 ATR 调整的波动率离场规则、机器学习离场信号，
# 以及这些方法的组合。我们衡量止损离场频率和胜率，并考察
# 控制亏损与避免不必要的频繁交易之间的权衡。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# 完成本笔记本后，你将能够：
# - 实现固定止损和跟踪止损规则
# - 设计按 ATR 调整离场距离的波动率离场规则
# - 根据策略实际交易的最大不利变动（MAE）和最大有利变动（MFE）分布校准止损位
# - 在同一组交易上比较基于规则、由机器学习驱动以及混合使用两者的离场策略
#
# <a id="book-reference"></a>
#
# ## 书中对应章节
# - 第 19.4 节 - 回撤、路径风险与恢复时间
# - 第 19.7 节 - 避免信息泄漏的自适应风险控制
#
# <a id="prerequisites"></a>
#
# ## 预备知识
# - 熟悉 OHLCV K 线、ATR 和基本分类指标
# - 能从胜率和价格反复波动引发止损的风险两方面理解止损设置的取舍
#
# **配套笔记本**：关于分别预测入场和离场的机器学习双模型架构，参见
# [`08_ml_exit_signals`](08_ml_exit_signals.ipynb)。

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
# 中文说明
# 比较固定、跟踪和按波动率调整的离场规则。
"""Compare fixed, trailing, and volatility-adjusted exit rules."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display
from ml4t.backtest import risk
from ml4t.backtest.analytics import MAEMFEAnalyzer
from ml4t.backtest.types import Trade
from ml4t.diagnostic.config import (
    BarrierAnalysisSettings,
    BarrierColumnSettings,
    BarrierConfig,
)
from ml4t.diagnostic.evaluation import BarrierAnalysis
from plotly.subplots import make_subplots
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from data import load_etfs
from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
SEED = 42
LABEL_HORIZON = 5
SYMBOL = "SPY"
START_DATE = "2018-01-01"
END_DATE = "2024-01-01"
N_TRADES = 100
ADVERSE_MOVE_THRESHOLD = -0.02
TEST_FRACTION = 0.30

# %% [markdown]
# 各项设置的作用如下：
#
# - `SYMBOL`、`START_DATE` 和 `END_DATE` 共同确定所有离场规则模拟所用的价格序列。
#   这段时间涵盖 2020 年的回撤，正好可以检验止损规则是否值得采用。
# - `LABEL_HORIZON` 指定机器学习部分向后看多少个交易日，以判断一根 K 线之后
#   是否出现不利变动。它也决定要剔除多少行：在测试期起点之前删除相应行数，
#   因为每个训练标签都要用到这么多个交易日之后的数据，否则就会与最早的
#   测试特征发生时间重叠。
# - `ADVERSE_MOVE_THRESHOLD` 指定这段时间内多大的变动算作不利变动，由此定义分类器的
#   正类。放宽阈值会使类别更加均衡，但识别出这类变动的信号
#   价值也会降低。
# - `TEST_FRACTION` 指定按时间顺序留作测试的样本比例。
# - `N_TRADES` 指定抽取多少个入场日期。它决定各项平均收益率估计的精度：
#   表中的标准误与交易笔数的平方根成反比。按这里的交易笔数，
#   相对于策略之间的差异，标准误较大。
# - `SEED` 固定入场日期和模型拟合的随机性，使重复运行能复现相同的交易。

# %% [markdown]
# <a id="1-data-preparation"></a>
#
# ## 1. 数据准备

# %%
# 显示文字：正在从标准数据源加载 `{SYMBOL}` 数据...
print(f"Loading {SYMBOL} data from canonical source...")
etf_data = load_etfs()

# 筛选指定日期范围内的 SPY 数据
df = etf_data.filter(
    (pl.col("symbol") == SYMBOL)
    & (pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    & (pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
).sort("timestamp")

# 显示文字：已加载 `{len(df):,}` 根日 K 线
print(f"Loaded {len(df):,} daily bars")

# %%
OUTPUT_DIR = get_output_dir(19, "exit_strategies")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="price-and-volatility-features"></a>
#
# ### 价格与波动率特征
#
# 离场规则需要从价格序列中提取三类信息：价格通常一天能波动多远，
# 用于按波动幅度调整止损距离；价格所处的趋势，用于构建机器学习特征；
# 以及其他计算所依据的原始收益率。
#
# **平均真实波幅**是止损规则采用的波动性指标。计算真实波幅时，除了考虑
# 当日最高价与最低价之差，还要考虑当日最高价、最低价各自与前一日收盘价的距离，
# 并取这三个距离中的最大值。这样，两个交易日之间的跳空
# 也会计入价格变动，不会被遗漏。

# %%
df = df.with_columns(
    [
        (pl.col("close").pct_change()).alias("returns"),
        (pl.col("close").pct_change(5)).alias("returns_5d"),
        pl.max_horizontal(
            pl.col("high") - pl.col("low"),
            (pl.col("high") - pl.col("close").shift(1)).abs(),
            (pl.col("low") - pl.col("close").shift(1)).abs(),
        )
        .rolling_mean(14)
        .alias("atr_14"),
        pl.col("close").pct_change().rolling_std(20).alias("volatility_20"),
        pl.col("close").rolling_mean(20).alias("sma_20"),
        pl.col("close").rolling_mean(50).alias("sma_50"),
    ]
)

# %% [markdown]
# <a id="relative-strength-index"></a>
#
# ### 相对强弱指数
#
# 最后一个特征是相对强弱指数。它将近期的平均涨幅与平均跌幅相比，
# 再把两者的比值映射到零至一百的区间。
# 在机器学习部分，这个指标用来衡量近期行情偏向单一方向的程度。

# %%
df = df.with_columns(
    [
        pl.when(pl.col("returns") > 0).then(pl.col("returns")).otherwise(0).alias("gain"),
        pl.when(pl.col("returns") < 0).then(-pl.col("returns")).otherwise(0).alias("loss"),
    ]
)

df = df.with_columns(
    [
        pl.col("gain").rolling_mean(14).alias("avg_gain"),
        pl.col("loss").rolling_mean(14).alias("avg_loss"),
    ]
)

df = df.with_columns(
    [
        (100 - 100 / (1 + pl.col("avg_gain") / pl.col("avg_loss"))).alias("rsi_14"),
    ]
)

df = df.drop_nulls()
# 显示文字：计算指标后：`{len(df):,}` 根 K 线
print(f"After indicators: {len(df):,} bars")

# %% [markdown]
# 各项手工模拟共用一个辅助函数，
# 以统一的方式记录每笔交易的离场信息。


# %%
def build_exit_result(
    entry_idx: int,
    exit_idx: int,
    entry_price: float,
    exit_price: float,
    exit_type: str,
    extra: dict | None = None,
) -> dict:
    # 中文说明
    # 为各模拟环节创建标准格式的离场记录。
    """Create a standard exit record for the simulation sections."""
    result = {
        "entry_idx": entry_idx,
        "exit_idx": exit_idx,
        "entry_price": entry_price,
        "exit_price": exit_price,
        "return": (exit_price / entry_price) - 1,
        "exit_type": exit_type,
        "holding_days": exit_idx - entry_idx,
    }
    if extra:
        result.update(extra)
    return result


# %% [markdown]
# 所有固定障碍位模拟共用一个 OHLC 成交判定函数，
# 明确规定如何处理跳空，以及同一根 K 线触及两个障碍位时的成交顺序。


# %%
def long_barrier_fill(
    open_price: float,
    high_price: float,
    low_price: float,
    stop_price: float,
    take_profit_price: float,
) -> tuple[float, str] | None:
    # 中文说明
    # 考虑跳空，返回多头头寸在一根 OHLC K 线上触及障碍位时的成交结果。
    """Return a gap-aware long-position barrier fill for one OHLC bar."""
    if open_price <= stop_price:
        return open_price, "stop_loss"
    if open_price >= take_profit_price:
        return open_price, "take_profit"

    stop_hit = low_price <= stop_price
    take_profit_hit = high_price >= take_profit_price
    if stop_hit:
        # 日 K 线无法反映最高价和最低价哪个先出现。
        # 当两个障碍位都被触及时，按保守约定优先执行止损。
        return stop_price, "stop_loss"
    if take_profit_hit:
        return take_profit_price, "take_profit"
    return None


# %% [markdown]
# <a id="reading-a-set-of-trade-outcomes"></a>
#
# ### 如何解读一组交易结果
#
# 下面比较的平均收益率都来自有限笔交易。单笔收益率相当分散，
# 即便纯属偶然，两种策略之间也可能出现看似很大的差距。辅助函数
# 在每个均值旁列出其标准误，即样本标准差除以交易笔数的平方根。
# 因此，比较表中两行时，可以结合各自的估计精度判断差异。
# 如果差距还不到大约两个标准误，就不足以据此得出结论。


# %%
def summarize_trades(results: list[dict]) -> dict:
    # 中文说明
    # 返回每笔交易的平均收益率及其标准误、胜率和交易笔数。
    """Mean trade return with its standard error, the win rate, and the trade count."""
    returns = np.array([r["return"] for r in results], dtype=float)
    n = len(returns)
    return {
        "n_trades": n,
        "mean_return_pct": returns.mean() * 100,
        "stderr_pct": returns.std(ddof=1) / np.sqrt(n) * 100 if n > 1 else float("nan"),
        "win_rate_pct": float((returns > 0).mean() * 100),
    }


# %% [markdown]
# <a id="2-fixed-take-profit--stop-loss"></a>
#
# ## 2. 固定止盈 / 止损
#
# 最简单的离场策略是按固定百分比设置止盈位和止损位，价格触及任一价位即离场。


# %% [markdown]
# 固定止损配置提供两个策略参数：可接受的亏损幅度和止盈目标。


# %%
@dataclass
class FixedExitConfig:
    # 中文说明
    # 固定止盈 / 止损配置。
    """Configuration for fixed take profit / stop loss."""

    take_profit_pct: float = 0.05  # 5% 止盈
    stop_loss_pct: float = 0.02  # 2% 止损


# %% [markdown]
# 模拟器假定在收盘入场时就挂好止损单和止盈单。若隔夜跳空越过相应价位，
# 则按次日开盘价成交；若盘中触及，则按障碍位成交。若同一根日 K 线触及两个价位，
# 由于实际先后顺序未知，按保守约定优先执行止损。


# %%
def simulate_fixed_exits(
    prices: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    entry_indices: np.ndarray,
    config: FixedExitConfig,
    max_holding_days: int = 20,
) -> list[dict]:
    # 中文说明
    # 模拟按固定止盈位和止损位离场。
    """Simulate fixed take-profit and stop-loss exits."""
    results = []

    for entry_idx in entry_indices:
        window_end = min(entry_idx + max_holding_days, len(prices) - 1)
        entry_price = prices[entry_idx]
        tp_price = entry_price * (1 + config.take_profit_pct)
        sl_price = entry_price * (1 - config.stop_loss_pct)
        exit_idx = window_end
        exit_price = prices[window_end]
        exit_type = "timeout"

        for i in range(entry_idx + 1, window_end + 1):
            fill = long_barrier_fill(opens[i], highs[i], lows[i], sl_price, tp_price)
            if fill is not None:
                exit_idx = i
                exit_price, exit_type = fill
                break

        results.append(build_exit_result(entry_idx, exit_idx, entry_price, exit_price, exit_type))

    return results


# %% [markdown]
# <a id="entry-dates-chosen-at-random-on-purpose"></a>
#
# ### 为什么特意随机选择入场日期
#
# 下面的入场日期从样本中等概率抽取，不由信号产生。这正是比较离场规则时
# 需要控制的条件：离场规则只负责管理已经建立的头寸。如果入场时机本身具有优势，
# 某条离场规则可能只是碰巧在合适的时间平仓，表现就显得很好。
# 随机入场对涨跌都没有择时优势，因此规则之间的差异可归因于规则本身。
#
# 随机入场并不能让比较变得精确。每条规则都在同一组数量有限的交易上评估，
# 因此表中列出了每个均值的标准误。

# %%
entry_indices = np.sort(np.random.choice(range(50, len(df) - 50), size=N_TRADES, replace=False))

prices = df["close"].to_numpy()
opens = df["open"].to_numpy()
highs = df["high"].to_numpy()
lows = df["low"].to_numpy()
# 统一时间精度：两个单位不同的 datetime64 值即使比较相等，哈希值也可能不同，
# 而机器学习部分要用这些时间戳作为字典的键。
bar_timestamps = df["timestamp"].to_numpy().astype("datetime64[ns]")

configs = [
    FixedExitConfig(take_profit_pct=0.05, stop_loss_pct=0.01),  # 窄幅止损
    FixedExitConfig(take_profit_pct=0.05, stop_loss_pct=0.02),  # 中等幅度止损
    FixedExitConfig(take_profit_pct=0.05, stop_loss_pct=0.03),  # 宽幅止损
]

results_by_config = {}
for config in configs:
    results = simulate_fixed_exits(prices, opens, highs, lows, entry_indices, config)
    results_by_config[f"SL={config.stop_loss_pct:.0%}"] = results

# %% [markdown]
# 汇总表分别列出止损、止盈和到期离场的次数，从中可以清楚看出收紧止损的影响。
# 给定价格路径后，各类离场的次数几乎是确定的：止损收得越紧，
# 触及止损位的次数就越多，三列之间的交易笔数分布也随之发生明显而稳定的变化。
# 平均收益率的差异则没有这么容易判读，
# 因此旁边也列出了标准误。

# %%
fixed_summary_rows = []
for name, results in results_by_config.items():
    exit_types = [r["exit_type"] for r in results]
    fixed_summary_rows.append(
        {
            "config": name,
            **summarize_trades(results),
            "take_profits": exit_types.count("take_profit"),
            "stop_losses": exit_types.count("stop_loss"),
            "timeouts": exit_types.count("timeout"),
        }
    )
fixed_summary_df = pl.DataFrame(fixed_summary_rows).with_columns(pl.exclude("config").round(2))
fixed_summary_df

# %%
# 按止损配置保存交易收益率分布，供生成出版用图 19.4 的脚本使用。
fixed_returns_rows = []
for name, results in results_by_config.items():
    for r in results:
        fixed_returns_rows.append({"config": name, "return_pct": r["return"] * 100})
pl.DataFrame(fixed_returns_rows).write_parquet(OUTPUT_DIR / "fixed_stop_loss_returns.parquet")

# %% [markdown]
# 三个子图的分箱区间统一根据汇总后的收益率确定。采用相同的分箱边界
# 和坐标轴范围，便于比较分布形态和尾部概率的差异。

# %%
pooled_fixed_returns = np.concatenate(
    [
        np.asarray([result["return"] * 100 for result in results], dtype=float)
        for results in results_by_config.values()
    ]
)
pooled_range = float(np.ptp(pooled_fixed_returns))
histogram_padding = 0.02 * pooled_range
histogram_start = float(pooled_fixed_returns.min() - histogram_padding)
histogram_end = float(pooled_fixed_returns.max() + histogram_padding)
histogram_size = (histogram_end - histogram_start) / 30

fig = make_subplots(
    rows=1,
    cols=3,
    subplot_titles=list(results_by_config.keys()),
    shared_xaxes=True,
    shared_yaxes=True,
)

# %% [markdown]
# 对齐之后，子图之间呈现的就是分布本身的差异，
# 排除了 Plotly 为各子图单独自动分箱所造成的影响。

# %%
stop_colors = [COLORS["blue"], COLORS["amber"], COLORS["copper"]]
for i, ((name, results), color) in enumerate(
    zip(results_by_config.items(), stop_colors, strict=True), 1
):
    returns = [r["return"] * 100 for r in results]
    fig.add_trace(
        go.Histogram(
            x=returns,
            xbins={"start": histogram_start, "end": histogram_end, "size": histogram_size},
            name=name,
            marker_color=color,
        ),
        row=1,
        col=i,
    )
    # 显示文字：交易收益率 (%)
    fig.update_xaxes(
        title_text="Trade return (%)", range=[histogram_start, histogram_end], row=1, col=i
    )
    # 显示文字：交易笔数
    fig.update_yaxes(title_text="Trades" if i == 1 else None, row=1, col=i)

fig.update_layout(
    title={
        "text": "Stop width reshapes realized trade outcomes"
        "<br><sup>All panels use 30 bins derived from the pooled returns</sup>"
    },
    height=400,
    showlegend=False,
)
# 显示文字：三幅交易收益率直方图共用坐标轴，每幅对应一种止损幅度。止损最窄时，大量小额亏损集中在止损位，形成尖峰。放宽止损后，这部分交易分散到更宽的区间，分布的左尾也更长。
show_plotly_with_alt(
    fig,
    "Three histograms of trade returns, one per stop-loss width, on shared axes. The tightest stop produces a tall spike of small losses at its stop level; wider stops spread that mass into a broader distribution with a longer left tail.",
)

# %% [markdown]
# <a id="3-trailing-stop-loss"></a>
#
# ## 3. 跟踪止损
#
# 跟踪止损位随价格上涨而上移，在行情对头寸有利时锁定利润。


# %% [markdown]
# 跟踪止损分别设置初始保护价位，以及止损位与持仓期间最高价之间的跟踪距离。


# %%
@dataclass
class TrailingStopConfig:
    # 中文说明
    # 跟踪止损配置。
    """Configuration for trailing stop loss."""

    initial_stop_pct: float = 0.02  # 初始止损距离
    trail_pct: float = 0.015  # 跟踪距离


def trailing_stop_fill(open_price: float, low_price: float, stop_price: float) -> float | None:
    # 中文说明
    # 若触及已挂出的跟踪止损单，返回考虑跳空后的成交价。
    """Return a gap-aware trailing-stop fill, if the resting stop is touched."""
    if open_price <= stop_price:
        return open_price
    if low_price <= stop_price:
        return stop_price
    return None


# %% [markdown]
# 跟踪止损模拟器先检查当日已挂出的止损单是否触发，再用当日新高
# 收紧下一交易日的止损位。这样就不必假定日 K 线中
# 最高价和最低价出现的先后顺序。


# %%
def simulate_trailing_stops(
    prices: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    entry_indices: np.ndarray,
    config: TrailingStopConfig,
    max_holding_days: int = 50,
) -> list:
    # 中文说明
    # 模拟随持仓期间最高价逐步上移、不会下调的跟踪止损。
    """Simulate a trailing stop that ratchets upward with the high-water mark."""
    results = []

    for entry_idx in entry_indices:
        window_end = min(entry_idx + max_holding_days, len(prices) - 1)
        entry_price = prices[entry_idx]
        highest_since_entry = entry_price
        stop_price = entry_price * (1 - config.initial_stop_pct)
        exit_idx = window_end
        exit_price = prices[window_end]
        exit_type = "timeout"

        for i in range(entry_idx + 1, window_end + 1):
            fill = trailing_stop_fill(opens[i], lows[i], stop_price)
            if fill is not None:
                exit_idx = i
                exit_price = fill
                exit_type = "trailing_stop"
                break

            if highs[i] > highest_since_entry:
                highest_since_entry = highs[i]
                stop_price = max(stop_price, highest_since_entry * (1 - config.trail_pct))

        extra = {"highest_seen": highest_since_entry, "final_stop": stop_price}
        results.append(
            build_exit_result(entry_idx, exit_idx, entry_price, exit_price, exit_type, extra)
        )

    return results


# %%
trailing_configs = [
    TrailingStopConfig(initial_stop_pct=0.02, trail_pct=0.01),  # 窄幅跟踪
    TrailingStopConfig(initial_stop_pct=0.02, trail_pct=0.02),  # 中等幅度跟踪
    TrailingStopConfig(initial_stop_pct=0.02, trail_pct=0.03),  # 宽幅跟踪
]

trailing_results = {}
for config in trailing_configs:
    results = simulate_trailing_stops(prices, opens, highs, lows, entry_indices, config)
    trailing_results[f"Trail={config.trail_pct:.0%}"] = results

# 与固定止损比较
fixed_results = simulate_fixed_exits(
    prices,
    opens,
    highs,
    lows,
    entry_indices,
    FixedExitConfig(take_profit_pct=0.10, stop_loss_pct=0.02),
)

# %% [markdown]
# 行情向有利方向发展后，跟踪止损位会逐步上移。比较结果展示了跟踪距离的取舍：
# 距离较窄能更快提供保护，距离较宽则给价格留下更多回升空间。

# %%
trailing_rows = []
for name, results in list(trailing_results.items()) + [("Fixed SL/TP (baseline)", fixed_results)]:
    trailing_rows.append(
        {
            "config": name,
            **summarize_trades(results),
            "avg_hold_days": float(np.mean([r["holding_days"] for r in results])),
        }
    )
trailing_summary_df = pl.DataFrame(trailing_rows).with_columns(pl.exclude("config").round(2))
trailing_summary_df

# %% [markdown]
# <a id="4-volatility-adjusted-stops-atr-based"></a>
#
# ## 4. 按波动率调整止损（基于 ATR）
#
# 基于 ATR 的止损会随市场波动而调整：市场波动剧烈时放宽止损，
# 市场平静时收紧止损。


# %% [markdown]
# ATR 配置以波幅为单位，分别设定价格向下和向上可以移动多远。


# %%
@dataclass
class ATRStopConfig:
    # 中文说明
    # 基于 ATR 的止损配置。
    """Configuration for ATR-based stops."""

    atr_multiplier: float = 2.0  # Stop = entry - N * ATR
    take_profit_multiplier: float = 3.0  # TP = entry + N * ATR


# %% [markdown]
# ATR 离场沿用固定止损的障碍位判定逻辑，但根据当前波动幅度调整两个障碍位的距离。


# %%
def simulate_atr_exits(
    prices: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    atr: np.ndarray,
    entry_indices: np.ndarray,
    config: ATRStopConfig,
    max_holding_days: int = 30,
) -> list:
    # 中文说明
    # 模拟基于 ATR 的离场，按波动幅度设置障碍位。
    """Simulate ATR-based exits with volatility-scaled barriers."""
    results = []

    for entry_idx in entry_indices:
        window_end = min(entry_idx + max_holding_days, len(prices) - 1)
        entry_price = prices[entry_idx]
        current_atr = atr[entry_idx]
        stop_price = entry_price - config.atr_multiplier * current_atr
        tp_price = entry_price + config.take_profit_multiplier * current_atr
        exit_idx = window_end
        exit_price = prices[window_end]
        exit_type = "timeout"

        for i in range(entry_idx + 1, window_end + 1):
            fill = long_barrier_fill(opens[i], highs[i], lows[i], stop_price, tp_price)
            if fill is not None:
                exit_idx = i
                exit_price, exit_type = fill
                break

        extra = {
            "atr_at_entry": current_atr,
            "stop_distance_pct": (entry_price - stop_price) / entry_price,
        }
        results.append(
            build_exit_result(entry_idx, exit_idx, entry_price, exit_price, exit_type, extra)
        )

    return results


# %%
# 模拟基于 ATR 的离场
atr = df["atr_14"].to_numpy()

atr_configs = [
    ATRStopConfig(atr_multiplier=1.5, take_profit_multiplier=2.0),  # 窄幅
    ATRStopConfig(atr_multiplier=2.0, take_profit_multiplier=3.0),  # 中等幅度
    ATRStopConfig(atr_multiplier=3.0, take_profit_multiplier=4.0),  # 宽幅
]

atr_results = {}
for config in atr_configs:
    results = simulate_atr_exits(prices, opens, highs, lows, atr, entry_indices, config)
    atr_results[f"ATR×{config.atr_multiplier}"] = results

# %% [markdown]
# 按 ATR 设置的止损在已实现波动率较高时自动放宽，
# 在市场平静时自动收紧。止损距离的标准差反映了
# 同一配置下规则的调整幅度。

# %%
atr_rows = []
for name, results in atr_results.items():
    stop_distances = [r["stop_distance_pct"] * 100 for r in results]
    atr_rows.append(
        {
            "config": name,
            **summarize_trades(results),
            "avg_stop_distance_pct": float(np.mean(stop_distances)),
            "stop_distance_std_pct": float(np.std(stop_distances)),
        }
    )
atr_summary_df = pl.DataFrame(atr_rows).with_columns(pl.exclude("config").round(2))
atr_summary_df

# %%
# 绘制止损距离随波动率变化的图形
fig = go.Figure()

for (name, results), color in zip(atr_results.items(), stop_colors, strict=True):
    stop_distances = [r["stop_distance_pct"] * 100 for r in results]
    fig.add_trace(go.Box(y=stop_distances, name=name, marker_color=color, line_color=color))

# 显示文字：按 ATR 调整后，止损距离随市场状态变化
# 显示文字：ATR 倍数
# 显示文字：止损距离 (%)
fig.update_layout(
    title="ATR scaling makes stop distance state-dependent",
    xaxis_title="ATR multiplier",
    yaxis_title="Stop Distance (%)",
    height=400,
)
# 显示文字：箱线图展示以百分比表示的止损距离，每个箱体对应一个 ATR 倍数。随着倍数逐级增大，整个分布移向更大的止损距离，四分位距也随之增大。
show_plotly_with_alt(
    fig,
    "Box plots of stop distance in percent, one box per ATR multiplier. Each successive multiplier shifts the whole distribution wider, and the spread between the quartiles widens with it.",
)

# %% [markdown]
# <a id="5-ml-based-exit-signals"></a>
#
# ## 5. 基于机器学习的离场信号
#
# 前面的规则都对已经发生的价格变动作出反应：先有亏损，才会触发止损。
# 原则上，模型可以识别过去曾在不利走势前出现的条件，从而提前发出离场信号。
# 这里要检验的就是这一点。
#
# 分类器对每根 K 线回答一个问题：此后这段时间的收盘价收益率是否低于
# `ADVERSE_MOVE_THRESHOLD`，考察期为接下来的 `LABEL_HORIZON` 个交易日？输入是前面构建的技术
# 特征，输出是发生不利变动的概率，离场规则则对这个概率设定阈值。
#
# 有三项设置比选择模型更重要，下文将逐一明确处理：
# 按时间顺序划分数据，剔除与测试窗口重叠的训练行，
# 并将每个预测概率延后到最早可据此交易的交易日使用。

# %%
df_ml = df.with_columns(
    [
        # 目标：未来 5 个交易日的价格跌幅 >2%
        (pl.col("close").shift(-LABEL_HORIZON) / pl.col("close") - 1 < ADVERSE_MOVE_THRESHOLD)
        .cast(pl.Int32)
        .alias("target"),
        # 特征
        pl.col("returns").alias("ret_1d"),
        pl.col("returns_5d").alias("ret_5d"),
        (pl.col("close").pct_change(10)).alias("ret_10d"),
        (pl.col("close").pct_change(20)).alias("ret_20d"),
        pl.col("volatility_20").alias("vol_20d"),
        pl.col("rsi_14").alias("rsi"),
        ((pl.col("close") - pl.col("sma_20")) / pl.col("sma_20")).alias("dist_sma20"),
        ((pl.col("close") - pl.col("sma_50")) / pl.col("sma_50")).alias("dist_sma50"),
        (pl.col("volume") / pl.col("volume").rolling_mean(20)).alias("vol_ratio"),
    ]
).drop_nulls()

# %% [markdown]
# 九个特征包括四个期限的收益率、已实现波动率、相对强弱指数、
# 价格相对两条移动平均线的距离，以及成交量与其近期均值的比值。
# `08_ml_exit_signals` 构建了分别预测入场和离场的双模型架构，
# 这里的模型只预测离场。

# %%
FEATURES = [
    "ret_1d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "vol_20d",
    "rsi",
    "dist_sma20",
    "dist_sma50",
    "vol_ratio",
]

# 显示文字：机器学习数据集：`{len(df_ml):,}` 个样本
print(f"ML dataset: {len(df_ml):,} samples")
# 显示文字：正类占比：`{df_ml['target'].mean() * 100:.1f}`%（不利变动）
print(f"Target rate: {df_ml['target'].mean() * 100:.1f}% (adverse moves)")

# %% [markdown]
# <a id="split-chronologically-and-purge-the-overlap"></a>
#
# ### 按时间顺序划分数据，剔除重叠样本
#
# 数据一律按日期划分，不能随机划分，因为如果模型已经见过未来的数据，就不能再用这些数据
# 评估它。仅按日期划分还不够：最后一根训练 K 线的标签取决于几个交易日之后的收盘价，
# 而那时已经进入测试期。这部分训练行因此会携带
# 来自测试窗口的信息。剔除分界点之前的 `LABEL_HORIZON` 行，
# 才能确保每个训练样本的结果都严格早于第一个测试样本的特征。

# %%
df_pd = df_ml.to_pandas()
test_start = int(len(df_pd) * (1 - TEST_FRACTION))
train_end = test_start - LABEL_HORIZON

X_train = df_pd[FEATURES].iloc[:train_end]
y_train = df_pd["target"].iloc[:train_end]
X_test = df_pd[FEATURES].iloc[test_start:]
y_test = df_pd["target"].iloc[test_start:]
test_timestamps = df_pd["timestamp"].iloc[test_start:].to_numpy().astype("datetime64[ns]")

# 显示文字：训练集：`{len(X_train):,}` 个样本，已剔除：`{LABEL_HORIZON}` 行，测试集：`{len(X_test):,}` 个样本
print(f"Train: {len(X_train):,} samples, Purged: {LABEL_HORIZON}, Test: {len(X_test):,} samples")

# %%
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = GradientBoostingClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    random_state=SEED,
)
model.fit(X_train_scaled, y_train)

# 预测
y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
y_pred = (y_pred_proba > 0.5).astype(int)
test_auc = roc_auc_score(y_test, y_pred_proba)

# 评估
# 显示文字：模型表现（测试集）：
print("\nModel Performance (Test Set):")
print(f"AUC-ROC: {test_auc:.3f}")
# 显示文字：分类报告：
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Hold", "Exit Signal"]))

# %% [markdown]
# 在按时间顺序逐步扩大的各个训练折上，重新计算不纯度平均下降量。
# 整个过程不使用测试期数据。各折之间的离散程度反映了
# 每个特征的重要性在不同训练时期有多稳定。

# %%
importance_rows = []
importance_splitter = TimeSeriesSplit(n_splits=5, gap=LABEL_HORIZON)
for fold, (fold_fit_idx, _) in enumerate(importance_splitter.split(X_train), start=1):
    fold_scaler = StandardScaler()
    X_fold_scaled = fold_scaler.fit_transform(X_train.iloc[fold_fit_idx])
    fold_model = GradientBoostingClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        random_state=SEED,
    )
    fold_model.fit(X_fold_scaled, y_train.iloc[fold_fit_idx])
    importance_rows.extend(
        {
            "fold": fold,
            "feature": feature,
            "importance": float(importance),
        }
        for feature, importance in zip(FEATURES, fold_model.feature_importances_, strict=True)
    )

importance_summary = (
    pl.DataFrame(importance_rows)
    .group_by("feature")
    .agg(
        pl.col("importance").mean().alias("mean_importance"),
        pl.col("importance").std().alias("std_importance"),
    )
    .sort("mean_importance")
)

# %%
fig = go.Figure(
    go.Bar(
        x=importance_summary["mean_importance"].to_list(),
        y=importance_summary["feature"].to_list(),
        orientation="h",
        error_x={
            "type": "data",
            "array": importance_summary["std_importance"].to_list(),
            "visible": True,
        },
        marker_color=COLORS["blue"],
    )
)
# 显示文字：不纯度平均下降量
fig.update_layout(
    title={
        "text": "Exit-signal importance varies across training vintages"
        "<br><sup>Mean decrease in impurity across five expanding chronological folds; "
        "error bars show +/-1 SD</sup>"
    },
    xaxis_title="Mean decrease in impurity",
    yaxis_title="Feature",
    height=400,
)
# 显示文字：水平条表示各特征的不纯度平均下降量，误差线反映五个按时间顺序划分的训练折之间的差异。各条长度相近，误差线的跨度相对于条长之差较大。
show_plotly_with_alt(
    fig,
    "Horizontal bars of mean decrease in impurity per feature with error bars across five chronological folds. The bars are of similar length and the error bars are wide relative to the differences between them.",
)


# %% [markdown]
# 离场概率以时间戳为键，不按行号匹配。
# 映射时，根据收盘数据计算的每个概率都延后到下一交易日开盘时使用。
# 没有样本外可执行信号的 K 线不会触发机器学习离场。


# %%
def ml_exit_triggered(
    proba_by_ts: dict,
    idx: int,
    exit_threshold: float,
    bar_timestamps: np.ndarray,
) -> bool:
    # 中文说明
    # 如果当前 K 线对应的前一交易日收盘离场信号超过阈值，则返回 True。
    """Return True when the bar has a prior-close exit signal above the threshold."""
    proba = proba_by_ts.get(bar_timestamps[idx])
    return proba is not None and proba > exit_threshold


# %% [markdown]
# 机器学习离场模拟器将较高的不利变动概率视为提前离场信号。


# %%
def simulate_ml_exits(
    prices: np.ndarray,
    opens: np.ndarray,
    proba_by_ts: dict,
    entry_indices: np.ndarray,
    bar_timestamps: np.ndarray,
    exit_threshold: float = 0.5,
    max_holding_days: int = 30,
) -> list:
    # 中文说明
    # 根据机器学习预测模拟离场。
    #
    # 如果前一交易日收盘时预测的不利变动概率超过阈值，
    # 则在下一交易日开盘时离场。仅模拟
    # 在测试期内入场的交易。
    """
    Simulate exits based on ML predictions.

    Exit at the next session's open when the prior close's adverse-move
    probability exceeds the threshold. Only entries in the test period are
    simulated.
    """
    results = []

    for entry_idx in entry_indices:
        window_end = min(entry_idx + max_holding_days, len(prices) - 1)
        entry_price = prices[entry_idx]
        exit_idx = window_end
        exit_type = "timeout"

        for i in range(entry_idx + 1, window_end + 1):
            if ml_exit_triggered(proba_by_ts, i, exit_threshold, bar_timestamps):
                exit_idx = i
                exit_price = opens[i]
                exit_type = "ml_signal"
                break
        else:
            exit_price = prices[exit_idx]

        results.append(build_exit_result(entry_idx, exit_idx, entry_price, exit_price, exit_type))

    return results


# %% [markdown]
# <a id="delay-each-signal-to-the-session-it-could-first-be-traded-on"></a>
#
# ### 将每个信号延后到最早可据此交易的交易日
#
# 根据当日收盘价计算的概率最早只能在次日开盘时用于交易，所以在模拟读取之前，
# 先把每个概率移到下一个交易日。映射以时间戳为键，
# 因为 `df_ml` 已删除计算特征所需的预热行和无法生成前瞻标签的行，
# 行索引已与 `df` 不同。如果按行号匹配，就会把每个信号
# 分配给错误的日期，而且不会报错。

# %%
bar_index_by_timestamp = {timestamp: i for i, timestamp in enumerate(bar_timestamps)}
proba_by_ts = {}
for signal_timestamp, probability in zip(test_timestamps, y_pred_proba, strict=True):
    signal_idx = bar_index_by_timestamp[signal_timestamp]
    if signal_idx + 1 < len(bar_timestamps):
        proba_by_ts[bar_timestamps[signal_idx + 1]] = probability

test_cutoff_ts = min(proba_by_ts)
test_entries = entry_indices[bar_timestamps[entry_indices] >= test_cutoff_ts]

ml_results = {}
for threshold in [0.3, 0.5, 0.7]:
    results = simulate_ml_exits(
        prices, opens, proba_by_ts, test_entries, bar_timestamps, exit_threshold=threshold
    )
    if results:
        ml_results[f"ML (p>{threshold})"] = results

# 基准：无机器学习离场信号（仅到期离场）
baseline_results = simulate_ml_exits(
    prices,
    opens,
    {},  # 映射为空意味着任何 K 线都不会触发机器学习离场
    test_entries,
    bar_timestamps,
    exit_threshold=2.0,  # 始终不会触发
)

if baseline_results:
    ml_results["No Exit Signal"] = baseline_results

# %% [markdown]
# 比较不同概率阈值时可以看到，阈值较低，机器学习规则就更频繁地触发；
# 阈值较高，交易则更多地留到持仓期满才离场。通过调整阈值，
# 可以在信号覆盖率与信号质量之间作出权衡。

# %%
ml_rows = []
for name, results in ml_results.items():
    exit_types = [r["exit_type"] for r in results]
    ml_rows.append(
        {
            "config": name,
            **summarize_trades(results),
            "ml_exits": exit_types.count("ml_signal"),
            "timeouts": exit_types.count("timeout"),
        }
    )
ml_summary_df = pl.DataFrame(ml_rows).with_columns(pl.exclude("config").round(2))
ml_summary_df

# %% tags=["results"]
# 显示文字：按时间顺序划分的测试集上，AUC 为 `{test_auc:.3f}`。阈值越低，触发离场信号的 K 线越多；阈值越高，留到持仓期满才离场的交易越多。这些阈值结果仅用于描述策略在一个测试区间内对阈值的敏感程度，不构成第二轮模型选择。
display(
    Markdown(
        f"The chronological test AUC is {test_auc:.3f}. Lower thresholds fire on more bars, "
        "while higher thresholds defer more trades to the time exit. These threshold results "
        "are a descriptive sensitivity analysis on one test interval, not a second round of "
        "model selection."
    )
)

# %% [markdown]
# <a id="6-combining-exit-strategies"></a>
#
# ## 6. 组合离场策略
#
# 实际应用中可以组合多种离场信号：
# - 用止损防范下行风险
# - 用止盈兑现上涨带来的利润
# - 用跟踪止损锁定收益
# - 用机器学习信号识别市场状态

# %% [markdown]
# 混合策略展示了固定离场、跟踪止损和机器学习离场规则的不同组合如何决定最终的离场路径。


# %%
@dataclass
class HybridExitConfig:
    # 中文说明
    # 混合离场策略配置。
    """Combined exit strategy configuration."""

    # 固定止盈止损
    initial_stop_pct: float = 0.02
    take_profit_pct: float = 0.06

    # 跟踪止损
    enable_trailing: bool = True
    trail_pct: float = 0.015

    # 机器学习
    enable_ml: bool = True
    ml_threshold: float = 0.5


# %% [markdown]
# 模拟器按优先顺序检查各个障碍位，以便确定每次离场的具体触发条件。


# %%
def hybrid_bar_fill(
    open_price: float,
    high_price: float,
    low_price: float,
    stop_price: float,
    take_profit_price: float,
    ml_exit: bool,
    stop_type: str,
) -> tuple[float, str] | None:
    # 中文说明
    # 按规定的优先级，返回混合策略中首个可执行的离场结果。
    """Return the first executable hybrid exit under the documented priority."""
    if open_price <= stop_price:
        return open_price, stop_type
    if open_price >= take_profit_price:
        return open_price, "take_profit"
    if ml_exit:
        return open_price, "ml_signal"
    if low_price <= stop_price:
        return stop_price, stop_type
    if high_price >= take_profit_price:
        return take_profit_price, "take_profit"
    return None


# %% [markdown]
# 单笔交易的辅助函数负责确定事件顺序。将这部分逻辑独立出来，
# 组合层面的模拟器就只需对每个入场时间戳应用同一函数，流程清晰可见。


# %%
def simulate_one_hybrid_exit(
    prices: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    proba_by_ts: dict | None,
    entry_idx: int,
    config: HybridExitConfig,
    bar_timestamps: np.ndarray,
    max_holding_days: int,
) -> dict:
    # 中文说明
    # 按混合策略约定的事件顺序模拟一笔交易。
    """Simulate one trade under the hybrid event-ordering contract."""
    window_end = min(entry_idx + max_holding_days, len(prices) - 1)
    entry_price = prices[entry_idx]
    highest_since_entry = entry_price
    initial_stop_price = entry_price * (1 - config.initial_stop_pct)
    stop_price = initial_stop_price
    tp_price = entry_price * (1 + config.take_profit_pct)
    exit_idx, exit_price, exit_type = window_end, prices[window_end], "timeout"

    for i in range(entry_idx + 1, window_end + 1):
        ml_exit = (
            config.enable_ml
            and proba_by_ts is not None
            and ml_exit_triggered(proba_by_ts, i, config.ml_threshold, bar_timestamps)
        )
        is_trailing = config.enable_trailing and stop_price > initial_stop_price
        stop_type = "trailing_stop" if is_trailing else "stop_loss"
        fill = hybrid_bar_fill(
            opens[i], highs[i], lows[i], stop_price, tp_price, ml_exit, stop_type
        )
        if fill is not None:
            exit_idx, (exit_price, exit_type) = i, fill
            break
        if config.enable_trailing and highs[i] > highest_since_entry:
            highest_since_entry = highs[i]
            stop_price = max(stop_price, highest_since_entry * (1 - config.trail_pct))

    return build_exit_result(entry_idx, exit_idx, entry_price, exit_price, exit_type)


# %% [markdown]
# 外层模拟器对每次入场应用同一套单笔交易规则，
# 不引入其他时序或成交方式。


# %%
def simulate_hybrid_exits(
    prices: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    proba_by_ts: dict | None,
    entry_indices: np.ndarray,
    config: HybridExitConfig,
    bar_timestamps: np.ndarray,
    max_holding_days: int = 30,
) -> list:
    # 中文说明
    # 模拟组合多个信号的混合离场策略。
    """Simulate hybrid exit strategy combining multiple signals."""
    results = []
    for entry_idx in entry_indices:
        result = simulate_one_hybrid_exit(
            prices,
            opens,
            highs,
            lows,
            proba_by_ts,
            entry_idx,
            config,
            bar_timestamps,
            max_holding_days,
        )
        results.append(result)

    return results


# %%
# 比较混合策略
hybrid_configs = {
    "Fixed Only": HybridExitConfig(enable_trailing=False, enable_ml=False),
    "Fixed + Trailing": HybridExitConfig(enable_trailing=True, enable_ml=False),
    "Fixed + ML": HybridExitConfig(enable_trailing=False, enable_ml=True),
    "Full Hybrid": HybridExitConfig(enable_trailing=True, enable_ml=True),
}

hybrid_results = {}
for name, config in hybrid_configs.items():
    results = simulate_hybrid_exits(
        prices,
        opens,
        highs,
        lows,
        proba_by_ts,
        test_entries,
        config=config,
        bar_timestamps=bar_timestamps,
    )
    if results:
        hybrid_results[name] = results

# %%
comparison_data = []
for name, results in hybrid_results.items():
    returns = [r["return"] for r in results]
    exit_types = [r["exit_type"] for r in results]

    stats_row = summarize_trades(results)
    comparison_data.append(
        {
            "Strategy": name,
            "Mean Return": f"{stats_row['mean_return_pct']:+.2f}% ± {stats_row['stderr_pct']:.2f}",
            "Trade Return / SD": f"{np.mean(returns) / np.std(returns):.2f}",
            "Win Rate": f"{stats_row['win_rate_pct']:.1f}%",
            "Stop Losses": exit_types.count("stop_loss"),
            "Trailing Stops": exit_types.count("trailing_stop"),
            "Take Profits": exit_types.count("take_profit"),
            "ML Exits": exit_types.count("ml_signal"),
        }
    )

comparison_df = pl.DataFrame(comparison_data)
comparison_df

# %%
exit_type_colors = {
    "stop_loss": COLORS["negative"],
    "trailing_stop": COLORS["amber"],
    "take_profit": COLORS["positive"],
    "ml_signal": COLORS["blue"],
    "timeout": COLORS["neutral"],
}
exit_labels = {
    "stop_loss": "Stop Loss",
    "trailing_stop": "Trailing Stop",
    "take_profit": "Take Profit",
    "ml_signal": "ML Signal",
    "timeout": "Timeout",
}
exit_order = ["stop_loss", "trailing_stop", "take_profit", "ml_signal", "timeout"]
fig = go.Figure()
for exit_type in exit_order:
    shares = []
    for results in hybrid_results.values():
        exit_types = [result["exit_type"] for result in results]
        shares.append(exit_types.count(exit_type) / len(exit_types))
    fig.add_trace(
        go.Bar(
            x=list(hybrid_results),
            y=shares,
            name=exit_labels[exit_type],
            marker_color=exit_type_colors[exit_type],
        ),
    )

# 显示文字：叠加规则会改变各类离场的占比
# 显示文字：离场策略
# 显示文字：交易占比
fig.update_layout(
    title="Exit composition shifts as overlays are added",
    xaxis_title="Exit policy",
    yaxis_title="Share of trades",
    yaxis_tickformat=".0%",
    barmode="stack",
    height=400,
)
# 显示文字：堆叠柱状图展示各策略中不同离场类型的占比。叠加跟踪止损规则后，大部分原本以固定止损或止盈离场的交易改为跟踪止损离场；叠加机器学习规则后，原本到期离场的交易会转为信号触发离场。
show_plotly_with_alt(
    fig,
    "Stacked bars of exit-type composition for each policy. Adding the trailing overlay converts most stop-loss and take-profit exits into trailing-stop exits; adding the ML overlay converts timeouts into signal exits.",
)

# %% [markdown]
# <a id="7-ml4t-backtest-risk-rules"></a>
#
# ## 7. ml4t-backtest 风险规则
#
# 上面的手工模拟展示了离场规则的内部机制。在生产环境中，
# 可使用 **ml4t.backtest.risk**，这个库提供可组合的头寸级离场规则。
#
# **核心概念：**
# - **PositionRule**：作用于单个头寸的规则基类
# - **RuleChain**：组合多条规则（按顺序评估）
# - **AllOf/AnyOf**：按逻辑与/或组合规则
#
# **可用规则：**
# | 规则 | 说明 |
# |------|-------------|
# | `StopLoss` | 头寸亏损达到 N% 时离场 |
# | `TakeProfit` | 头寸盈利达到 N% 时离场 |
# | `TrailingStop` | 按固定百分比跟踪价格 |
# | `TighteningTrailingStop` | 随着利润增加，收紧跟踪距离 |
# | `VolatilityStop` | 基于 ATR 的止损 |
# | `VolatilityTrailingStop` | 基于 ATR 的跟踪止损 |
# | `TimeExit` | 经过 N 根 K 线后离场 |
# | `SignalExit` | 收到外部信号时离场 |

# %%
# 示例 1：StopLoss / TakeProfit 的基本组合
#
# RuleChain 按顺序评估规则，采用最先触发的规则

basic_exit = risk.RuleChain(
    rules=[
        risk.StopLoss(pct=0.02),  # 2% 止损
        risk.TakeProfit(pct=0.05),  # 5% 止盈
        risk.TimeExit(max_bars=20),  # 若两者均未触发，则在 20 根 K 线后离场
    ]
)

# 显示文字：基本离场规则链 RuleChain：
print("Basic Exit RuleChain:")
print(f"  Rules: {[type(r).__name__ for r in basic_exit.rules]}")

# %%
# 示例 2：跟踪止损与止盈组合
#
# 行情向有利于头寸的方向发展时，跟踪止损会锁定利润

trailing_exit = risk.RuleChain(
    rules=[
        risk.StopLoss(pct=0.03),  # 初始止损幅度为 3%（兜底保护）
        risk.TrailingStop(pct=0.015),  # 在低于峰值 1.5% 处跟踪止损
        risk.TakeProfit(pct=0.10),  # 盈利达到 10% 时止盈
        risk.TimeExit(max_bars=50),  # 持仓最多持续 50 根 K 线
    ]
)

# 显示文字：跟踪止损退出规则链：
print("\nTrailing Exit RuleChain:")
print(f"  Rules: {[type(r).__name__ for r in trailing_exit.rules]}")

# %%
# 示例 3：AllOf / AnyOf 规则组合
#
# AnyOf：任一条件成立即退出（逻辑或）
# AllOf：所有条件均成立才退出（逻辑与）

# AnyOf 示例：触及止损位或止盈目标即退出
any_of_exit = risk.AnyOf(
    rules=[
        risk.StopLoss(pct=0.02),
        risk.TakeProfit(pct=0.05),
    ]
)

# AllOf 示例：只有超过持仓时限且触发跟踪止损时才退出
# （适用于“经过 10 根 K 线后开始跟踪止损”的情形）
all_of_exit = risk.AllOf(
    rules=[
        risk.TimeExit(max_bars=10),  # 必须已过 10 根 K 线
        risk.TrailingStop(pct=0.02),  # 且已触发跟踪止损
    ]
)

# 显示文字：规则组合方式：
print("\nComposition Patterns:")
# 显示文字：AnyOf（逻辑或）：`{[type(r).__name__ for r in any_of_exit.rules]}`
print(f"  AnyOf (OR): {[type(r).__name__ for r in any_of_exit.rules]}")
# 显示文字：AllOf（逻辑与）：`{[type(r).__name__ for r in all_of_exit.rules]}`
print(f"  AllOf (AND): {[type(r).__name__ for r in all_of_exit.rules]}")

# %%
# 示例 4：按波动率调整的退出规则
#
# VolatilityStop 根据 ATR 自动调整止损位

vol_exit = risk.RuleChain(
    rules=[
        risk.VolatilityStop(multiplier=2.0),  # Stop = entry - 2*ATR
        risk.TakeProfit(pct=0.08),  # 8% 止盈
        risk.TimeExit(max_bars=30),
    ]
)

# 显示文字：按波动率调整的退出策略：
print("\nVolatility-Adjusted Exit:")
print(f"  Rules: {[type(r).__name__ for r in vol_exit.rules]}")

# %%
# 示例 5：TighteningTrailingStop - 随盈利增加而收紧跟踪止损
#
# 这条规则使用分档设置，以 (return_threshold, trail_pct) 元组列表表示。
# 盈利水平越高，跟踪止损的百分比距离越小，从而锁定更多收益。

tightening_exit = risk.RuleChain(
    rules=[
        risk.StopLoss(pct=0.03),  # 初始止损幅度为 3%
        risk.TighteningTrailingStop(
            schedule=[
                (0.00, 0.03),  # 盈利为 0% 时：跟踪止损幅度为 3%
                (0.05, 0.02),  # 盈利为 5%+ 时：跟踪止损幅度为 2%
                (0.10, 0.01),  # 盈利为 10%+ 时：跟踪止损幅度为 1%
            ]
        ),
        risk.TakeProfit(pct=0.15),  # 15% 止盈
    ]
)

# 显示文字：逐步收紧的跟踪止损：
print("\nTightening Trailing Stop:")
print(f"  Rules: {[type(r).__name__ for r in tightening_exit.rules]}")

# %% [markdown]
# <a id="evaluating-rules-with-positionstate"></a>
#
# ### 使用 PositionState 评估规则
#
# 上面的示例展示了如何*创建*规则。现在用具体的头寸状态来*评估*这些规则。
# 所有规则都接收一个 `PositionState`，并返回一个
# 包含 `action`、`stop_price` 和 `reason` 字段的 `PositionAction`。
# 上下文数据（ATR、信号）通过 `PositionState.context` 传入。


# %% [markdown]
# 这个辅助函数构造一个最简的 `PositionState`，便于逐条测试规则，无需运行整个引擎。


# %%
def create_position_state(
    entry_price: float = 100.0,
    current_price: float = 102.0,
    quantity: int = 100,
    high_water_mark: float | None = None,
    bars_held: int = 10,
    context: dict | None = None,
) -> risk.PositionState:
    # 中文说明
    # 创建一个用于评估规则的 PositionState。
    """Create a PositionState for rule evaluation."""
    hwm = high_water_mark or max(entry_price, current_price)
    lwm = min(entry_price, current_price)
    return risk.PositionState(
        asset="TEST",
        side="long",
        entry_price=entry_price,
        current_price=current_price,
        quantity=quantity,
        initial_quantity=quantity,
        unrealized_pnl=(current_price - entry_price) * quantity,
        unrealized_return=(current_price - entry_price) / entry_price,
        bars_held=bars_held,
        high_water_mark=hwm,
        low_water_mark=lwm,
        bar_open=current_price - 0.5,
        bar_high=current_price + 1.0,
        bar_low=current_price - 1.0,
        context=context or {},
    )


# %% [markdown]
# 用一个简短的判断函数，让规则评估示例更易读。


# %%
def should_exit(result) -> bool:
    # 中文说明
    # 检查结果是否指示退出操作。
    """Check if result indicates an exit action."""
    return result.action != risk.ActionType.HOLD


# %% [markdown]
# `VolatilityStop` 随 ATR 上升而放宽固定止损距离。因此，同样的当前价格
# 在平稳的市场状态下可能触发退出，在波动剧烈的市场状态下
# 却可能仍处于风险预算之内。

# %% [markdown]
# 这里将规则设为使用当前 ATR，以便按下列各情景所列的 ATR
# 分别进行评估。实盘中，每个头寸则会持有一个记录入场时 ATR 的规则实例，
# 使止损距离在整个持仓期间保持固定，
# 不随市场波动而变化。

# %%
stop_2x = risk.VolatilityStop(multiplier=2.0, atr_key="atr", use_entry_atr=False)

scenarios = [
    ("Low volatility (ATR=1.0)", 1.0, 98.0),
    ("Normal volatility (ATR=2.0)", 2.0, 98.0),
    ("High volatility (ATR=4.0)", 4.0, 98.0),
]
volatility_stop_rows = []
for name, atr_val, current_price in scenarios:
    state = create_position_state(
        entry_price=100.0, current_price=current_price, context={"atr": atr_val}
    )
    result = stop_2x.evaluate(state)
    stop_level = 100.0 - (atr_val * 2.0)
    volatility_stop_rows.append(
        {
            "Scenario": name,
            "ATR": atr_val,
            "Stop Level ($)": stop_level,
            "Current ($)": current_price,
            "Decision": "Exit" if should_exit(result) else "Hold",
        }
    )
pl.DataFrame(volatility_stop_rows)

# %% [markdown]
# `VolatilityTrailingStop` 跟随入场以来的最高价，并保留按 ATR 确定的缓冲距离。
# 沿价格路径可以看到止损位如何逐步上移，以及最终何时退出。

# %%
trail_rule = risk.VolatilityTrailingStop(multiplier=2.0, atr_key="atr")
entry_price = 100.0
sim_prices = [100, 102, 104, 106, 105, 103, 101, 99]
atr_val = 2.0
hwm = entry_price
trailing_stop_rows = []
for i, price in enumerate(sim_prices):
    hwm = max(hwm, price)
    trail_stop = hwm - (atr_val * 2)
    state = create_position_state(
        entry_price=entry_price,
        current_price=price,
        high_water_mark=hwm,
        context={"atr": atr_val},
    )
    result = trail_rule.evaluate(state)
    trailing_stop_rows.append(
        {
            "Bar": i,
            "Price ($)": price,
            "High-Water Mark ($)": hwm,
            "Trail Stop ($)": trail_stop,
            "Decision": "Exit" if should_exit(result) else "Hold",
        }
    )
pl.DataFrame(trailing_stop_rows)

# %% [markdown]
# `SignalExit` 将带正负号的模型信号映射为离散的退出决策。
# 信号值低于负阈值时，便触发多头头寸退出。

# %%
signal_rule = risk.SignalExit(signal_name="exit_signal", threshold=0.3)
signal_exit_rows = []
for signal_value in [0.5, 0.0, -0.2, -0.4, -0.8]:
    state = create_position_state(context={"exit_signal": signal_value})
    result = signal_rule.evaluate(state)
    signal_exit_rows.append(
        {
            "Signal": signal_value,
            "Decision": "Exit" if should_exit(result) else "Hold",
            "Reason": result.reason if should_exit(result) else None,
        }
    )
pl.DataFrame(signal_exit_rows)

# %% [markdown]
# <a id="maemfe-calibrated-exit-rules"></a>
#
# ### 用 MAE/MFE 校准退出规则
#
# 以 ATR x2.0 配置的交易为代表，利用持仓期间 SPY 的实际价格路径，
# 根据数据设定止损位和止盈目标。ml4t-backtest 中的 `MAEMFEAnalyzer`
# 根据由此生成的 `Trade` 对象计算阈值。

# %%
trades_list = []
trades_data = []
for result in atr_results["ATR×2.0"]:
    entry_idx = result["entry_idx"]
    exit_idx = result["exit_idx"]
    entry_price = result["entry_price"]
    exit_price = result["exit_price"]
    # 触及障碍价位而退出时，该根 K 线的最高价或最低价可能尚未出现。
    # 因此，完整 OHLC 数据只取到前一根 K 线，再加入观测到的成交价。
    full_bar_end = exit_idx + 1 if result["exit_type"] == "timeout" else exit_idx
    path_lows = lows[entry_idx + 1 : full_bar_end]
    path_highs = highs[entry_idx + 1 : full_bar_end]
    adverse_prices = np.append(path_lows, exit_price)
    favorable_prices = np.append(path_highs, exit_price)
    mae = min(float(adverse_prices.min() / entry_price - 1), 0.0)
    mfe = max(float(favorable_prices.max() / entry_price - 1), 0.0)
    trade = Trade(
        symbol=SYMBOL,
        entry_time=pd.Timestamp(bar_timestamps[entry_idx]).to_pydatetime(),
        exit_time=pd.Timestamp(bar_timestamps[exit_idx]).to_pydatetime(),
        entry_price=entry_price,
        exit_price=exit_price,
        quantity=1,
        pnl=exit_price - entry_price,
        pnl_percent=result["return"],
        bars_held=result["holding_days"],
        mfe=mfe,
        mae=mae,
    )
    trades_list.append(trade)
    trades_data.append({"pnl_pct": result["return"], "mae": abs(mae), "mfe": mfe})

mae_df = pl.DataFrame(trades_data)
# 显示文字：交易笔数：`{len(mae_df)}`，胜率：`{(mae_df['pnl_pct'] > 0).mean():.1%}`
print(f"Trades: {len(mae_df)}, Win rate: {(mae_df['pnl_pct'] > 0).mean():.1%}")

# %%
# 计算最优退出价位
analyzer = MAEMFEAnalyzer(trades_list)
levels = analyzer.optimal_exit_levels(stop_percentile=90, target_percentile=75)
stop_val = levels["stop_loss"]
target_val = levels["take_profit"]

# 显示文字：优势比率：`{analyzer.edge_ratio:.2f}`
print(f"Edge Ratio: {analyzer.edge_ratio:.2f}")
# 显示文字：|MAE| 的第 90 百分位数（止损）：`{abs(stop_val):.2%}`
print(f"90th percentile |MAE| (stop): {abs(stop_val):.2%}")
# 显示文字：MFE 的第 75 百分位数（止盈目标）：`{target_val:.2%}`
print(f"75th percentile MFE (target): {target_val:.2%}")

# 用校准后的规则构建退出策略
calibrated_exit = risk.RuleChain(
    rules=[
        risk.StopLoss(pct=abs(stop_val)),
        risk.TakeProfit(pct=target_val),
        risk.TimeExit(max_bars=30),
    ]
)
# 显示文字：校准后的规则：SL=`{abs(stop_val):.2%}`，TP=`{target_val:.2%}`，最多持有 30 根 K 线
print(f"\nCalibrated rules: SL={abs(stop_val):.2%}, TP={target_val:.2%}, max 30 bars")

# %% [markdown]
# 这些阈值只是样本内校准得到的候选值，不能据此断言样本外表现。
# 实际使用时，策略会先在训练区间内确定并固定这些阈值，
# 再用后续交易评估由此得到的退出策略。

# %% [markdown]
# <a id="integrating-with-ml4t-backtest-engine"></a>
#
# ### 与 ml4t-backtest 引擎集成
#
# 通过 `position_rules` 将退出规则传给引擎，也可以在 Strategy.on_data() 中使用这些规则：
#
# ```python
# from ml4t.backtest import Engine, Strategy
# from ml4t.backtest.risk import RuleChain, StopLoss, TakeProfit, TimeExit
#
# class MyStrategy(Strategy):
#     def __init__(self):
#         self.exit_rules = RuleChain([
#             StopLoss(pct=STOP_LOSS_PCT),
#             TakeProfit(pct=TAKE_PROFIT_PCT),
#             TimeExit(max_bars=MAX_HOLDING_BARS),
#         ])
#
#     def on_data(self, timestamp, data, context, broker):
#         # Check existing positions for exit signals
#         for position in broker.positions.values():
#             state = PositionState(
#                 entry_price=position.avg_price,
#                 current_price=data[position.asset].close,
#                 entry_time=position.entry_time,
#                 current_time=timestamp,
#                 high_since_entry=position.high_water_mark,
#                 bars_held=position.bars_held,
#             )
#             action = self.exit_rules.evaluate(state)
#             if action.should_exit:
#                 broker.close_position(position.asset)
#
#         # Entry logic here...
# ```
#
# <!-- ml4t-zh-fence:659f0906ba3a92ea -->
# **代码注释（中文对照）**
#
# - 第 13 行：检查已有头寸是否触发退出信号。
# - 第 27 行：在此编写开仓逻辑……
# <!-- /ml4t-zh-fence -->

# %% [markdown]
# <a id="rule-selection-guide"></a>
#
# ### 规则选择指南
#
# | 情景 | 推荐规则 |
# |----------|-------------------|
# | **趋势跟随** | TrailingStop + TimeExit |
# | **均值回归** | StopLoss + TakeProfit（止损与止盈幅度对称） |
# | **高波动** | VolatilityStop + TighteningTrailingStop |
# | **时间敏感** | StopLoss + TimeExit（将 max_bars 设得较小） |
# | **保守型** | AllOf(TimeExit, TrailingStop) - 经过 N 根 K 线后才开始跟踪止损 |
# | **积极锁定利润** | TighteningTrailingStop（锁定收益） |

# %% [markdown]
# <a id="when-to-use-each-approach"></a>
#
# ### 各种方法的适用场景
#
# | 方法 | 适用场景 |
# |----------|----------|
# | **手动模拟（第 2-6 节）** | 理解运行机制，实现自定义逻辑 |
# | **ml4t.backtest.risk（第 7 节）** | 生产环境回测，组合规则 |
#
# 上述手动模拟适用于：
# - 理解退出规则的内部运行机制
# - 实现内置规则未涵盖的自定义逻辑
# - 使用 numpy 数组快速构建原型
#
# 生产环境回测优先使用 ml4t.backtest.risk，原因如下：
# - 案例研究的处理流程实际运行了库中的规则实现
# - 可以将规则组合成规则链
# - 可与 ml4t-backtest 引擎集成
# - 同一规则在不同策略中的行为一致

# %% [markdown]
# <a id="8-signal-quality-with-barrieranalysis"></a>
#
# ## 8. 用 BarrierAnalysis 评估信号质量
#
# ml4t-diagnostic 库提供 `BarrierAnalysis`，用三重障碍的触发结果
# （触及止盈位、触及止损位、超时）代替简单收益率来评估信号质量。
#
# **为什么要做障碍分析？**
# - 单看原始收益率，无法区分盈亏是*如何*产生的
# - 障碍结果可以揭示信号能否预测交易会触及止盈位还是止损位
# - 有助于判断强信号是否确实带来更好的障碍结果

# %%
# 将 ATR 退出模拟的结果转换为障碍标签。
barrier_data = []
for i, (entry_idx, result) in enumerate(zip(entry_indices, atr_results["ATR×2.0"], strict=False)):
    label_map = {"take_profit": 1, "stop_loss": -1, "timeout": 0}
    barrier_data.append(
        {
            "timestamp": df["timestamp"][int(entry_idx)],
            "symbol": SYMBOL,
            "label": label_map[result["exit_type"]],
            "label_return": result["return"],
            "label_bars": result["holding_days"],
        }
    )

barrier_labels_df = pl.DataFrame(barrier_data)

# %%
# 用简单动量作为示例信号，演示障碍分析流程。
signal_data = []
for entry_idx in entry_indices:
    if entry_idx >= 5:
        momentum = (prices[entry_idx] / prices[entry_idx - 5]) - 1
    else:
        momentum = 0.0
    signal_data.append(
        {
            "timestamp": df["timestamp"][int(entry_idx)],
            "symbol": SYMBOL,
            "signal": momentum,
        }
    )

signal_df = pl.DataFrame(signal_data)

# %%
# 显示文字：障碍标签：`{len(barrier_labels_df)}` 笔交易
print(f"Barrier labels: {len(barrier_labels_df)} trades")
# 显示文字：信号数据：`{len(signal_df)}` 个观测值
print(f"Signal data: {len(signal_df)} observations")

# %%
# 运行 BarrierAnalysis
config = BarrierConfig(
    analysis=BarrierAnalysisSettings(n_quantiles=5),
    columns=BarrierColumnSettings(
        date_col="timestamp",
        asset_col="symbol",
        signal_col="signal",
        label_col="label",
        label_return_col="label_return",
    ),
)

analysis = BarrierAnalysis(
    signal_data=signal_df,
    barrier_labels=barrier_labels_df,
    config=config,
)

# 按信号五分位组计算触及率
hit_rates = analysis.compute_hit_rates()
# 显示文字：各信号五分位组的触及率分析
print("\nHit Rate Analysis by Signal Quintile")
print("=" * 60)
print(hit_rates.summary())

# 按五分位组计算盈利因子
profit_factor = analysis.compute_profit_factor()
# 显示文字：各信号五分位组的盈利因子
print("\nProfit Factor by Signal Quintile")
print("=" * 60)
print(profit_factor.summary())

# %%
# 手动绘制障碍结果图（适用于任何样本量）
barrier_df = barrier_labels_df.to_pandas()
signal_pd = signal_df.to_pandas()
merged = barrier_df.merge(signal_pd, on=["timestamp", "symbol"])

# 划分五分位组
merged["signal_quintile"] = pd.qcut(
    merged["signal"], q=5, labels=["Q1 (Weak)", "Q2", "Q3", "Q4", "Q5 (Strong)"]
)

# 各五分位组的触及率 - 直接计算统计量
# 显示文字：各信号五分位组的障碍结果
print("\nBarrier Outcome by Signal Quintile")
print("=" * 60)
for quintile in merged["signal_quintile"].unique():
    subset = merged[merged["signal_quintile"] == quintile]
    n = len(subset)
    if n > 0:
        tp_rate = (subset["label"] == 1).mean() * 100
        sl_rate = (subset["label"] == -1).mean() * 100
        timeout_rate = (subset["label"] == 0).mean() * 100
        print(f"\n{quintile} (n={n}):")
        # 显示文字：止盈触及率：   `{tp_rate:.1f}`%
        print(f"  TP Hit:   {tp_rate:.1f}%")
        # 显示文字：止损触及率：   `{sl_rate:.1f}`%
        print(f"  SL Hit:   {sl_rate:.1f}%")
        print(f"  Timeout:  {timeout_rate:.1f}%")

# %%
# 绘制障碍结果图
outcome_summary = (
    merged.groupby(["signal_quintile", "label"], observed=True).size().unstack(fill_value=0)
)
outcome_summary.columns = ["SL Hit", "Timeout", "TP Hit"]
outcome_pct = outcome_summary.div(outcome_summary.sum(axis=1), axis=0) * 100

fig = go.Figure()

for col, color in zip(
    ["TP Hit", "Timeout", "SL Hit"],
    [COLORS["positive"], COLORS["neutral"], COLORS["negative"]],
    strict=True,
):
    fig.add_trace(
        go.Bar(
            x=outcome_pct.index.astype(str),
            y=outcome_pct[col],
            name=col,
            marker_color=color,
        )
    )

# 显示文字：障碍结果显示信号强度如何改变退出路径
# 显示文字：信号五分位组
fig.update_layout(
    title="Barrier outcomes reveal how signal strength changes exit paths",
    xaxis_title="Signal Quintile",
    yaxis_title="Percentage",
    barmode="stack",
    height=400,
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
)
# 显示文字：堆叠柱状图展示各信号五分位组中三类障碍结果的占比：触及止损位、超时和触及止盈位。从信号最弱的一组到第四组，止盈占比逐组上升，在信号最强的一组则有所回落。
show_plotly_with_alt(
    fig,
    "Stacked bars of barrier outcome share for each signal quintile, split into stop-loss hit, timeout and take-profit hit. The take-profit share grows from the weakest quintile through the fourth and falls back in the strongest.",
)

# %% [markdown]
# **解读 BarrierAnalysis 结果**：
#
# | 观察到的模式 | 含义 | 应对措施 |
# |---------|----------------|--------|
# | Q5 的止盈触及率较高 | 强信号有效 | 出现强信号时加大仓位 |
# | Q1 的止损触及率较高 | 弱信号失效 | 避免按弱信号交易或减小仓位 |
# | 各五分位组之间没有差异 | 信号无法预测结果 | 改进信号或特征 |
# | 超时率高 | 退出条件过紧或信号起效太慢 | 调整障碍参数 |

# %% [markdown]
# <a id="9-key-takeaways"></a>
#
# ## 9. 要点总结
#
# 1. **区分退出规则的稳定表现与仅由样本估计的结果。** 给定价格路径，每条规则的触发频率以及触发的是哪道
#    障碍几乎都已确定。随着止损距离变化，两者都呈现清晰、可重复的规律。每条规则的平均收益率取自有限笔交易，
#    这里的标准误与规则之间的收益率差异相当。解读表格时，可将各类退出的占比视为证据，
#    将收益率列视为估计值。
#
# 2. **用不具备择时优势的入场点测试退出规则。** 退出规则在建仓后才开始发挥作用。
#    如果用信号选择入场点，信号的入场时机就可能让退出规则显得出色或糟糕，
#    而原因与退出规则本身无关。
#
# 3. **根据标的的实际波动幅度设定止损距离。** 在平静月份和剧烈波动的月份，同一固定百分比止损规则的实际效果不同，
#    因为同样的止损距离相当于不同倍数的日内波幅。按 ATR 设定止损时，
#    以标的自身波幅为单位衡量的止损距离保持不变，因此跨资产、跨时期使用时，
#    无需重新调参。
#
# 4. **明确规定并说明同一根 K 线内的成交顺序。** 如果一根日 K 线同时触及止损位和止盈目标，
#    单凭这根 K 线无法判断先后。假定止盈先成交，会人为制造盈利交易。这里的所有模拟都假定止损先成交，
#    这一保守约定使结果在避免高估盈利这一点上更可信。
#
# 5. **模型驱动的退出比规则驱动的退出需要更严格的时序约束。** 标签使用未来数据，因此必须在训练集和测试集的分界处清除重叠样本。
#    预测概率必须延后到最早能据此交易的交易日才可使用。即使两张数据表的行索引不同，
#    也必须将信号对应到正确的 K 线。上述任何一步若按行位置而非时间戳处理，
#    都会在错误的日期评估退出，且不会报错。
#
# 6. **组合规则受其中最严格的规则约束。** 混合策略中，任何一条规则率先触发都会导致退出，
#    因此叠加规则只可能缩短持仓时间。这一点在各类退出的占比中一目了然，
#    对收益率的影响却难以从噪声中分辨。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 本例只使用一个标的、一个六年窗口和一组随机抽取的入场点。这里的每个平均收益率都是估计值，旁边列有标准误。
#   相对于这些标准误，各策略之间的收益率差异都不大。这个样本足以说明各类退出的占比，
#   却不足以按收益率给策略排名。
# - 固定止损、跟踪止损和 ATR 各节使用所有抽取的入场点，机器学习和混合策略各节只使用按时间划分后落在测试期内的入场点。
#   因此，表中结果只能在同一节内比较，不能跨节比较。
# - 模拟假定挂单按障碍价位成交，若出现跳空则按开盘价成交。模拟未考虑滑点、部分成交或买卖价差。
#   `18_transaction_costs` 表明，对于交易如此频繁的规则，这些因素都有实质影响。
# - 分类器的样本外 AUC 仅略高于随机水平，因此机器学习退出部分展示的是时序约束，
#   尚未展示值得用于交易的信号。
# - 波动率止损使用当前 ATR，而非入场时的 ATR，因此在模拟情景中，持仓期间的止损距离会随市场而变。
#
# **下一节**：[`03_position_sizing_mae_mfe`](03_position_sizing_mae_mfe.ipynb) 根据价格回升前实际向不利方向移动的幅度校准止损距离，
# 而非从一组取整的网格值中选择。
