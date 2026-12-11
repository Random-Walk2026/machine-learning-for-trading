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
# <a id="point-in-time-pit-data-validation"></a>
#
# # 时点一致性（PIT）数据验证
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# 在真实 ETF 和宏观经济数据上，演示避免回测前视偏差所需的操作检查。本篇贯穿三条主线：对齐特征时间与决策时间；用基于相关性的启发式检验发现明显的特征泄漏；通过 FRED 数据提供器，以双时态视角查看宏观数据在不同历史日期可见的版本。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - 区分*事件时间*（事情发生的时间）与*获知时间*（我们得知此事的时间），理解宏观数据发布的双时间轴。
# - 说明居中移动平均为何泄漏未来信息，以及为何将价格水平与收益率相关联的检验会漏检。
# - 构建修正后的、对尺度不敏感的检验（特征自身的收益率与未来价格收益率相关），使 `close.pct_change(-1)` 这类特征能被检出。
# - 通过实际测量确定宏观面板时间戳的含义，以及当其代表统计所属期时，从该日期向前填充会造成多大的错误。
# - 使用 `vintage_date` 查询 FRED，查看 GDP 初值与后来修订值的区别。
#
# <a id="book-reference"></a>
#
# ## 对应书中章节
# 第 2 章 §2.3（数据质量框架中的时点一致性和双时态数据）。下图即 §2.3 的配图。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
# - `ML4T_DATA_PATH` 下已有 ETF Parquet 文件。
# - `ML4T_DATA_PATH` 下已有宏观 Parquet 数据（FRED 快照），或可通过 `data.load_macro` 加载。
# - 在线查询历史版本需要环境变量 `FRED_API_KEY`。该查询放在最后一节，之前的所有内容均可在没有密钥时运行（免费密钥见 https://fred.stlouisfed.org/docs/api/api_key.html）。

# %%
# 中文说明
# 时点一致性数据验证。
"""Point-in-Time Data Validation."""

import os
from datetime import datetime

import plotly.graph_objects as go
import polars as pl
from ml4t.data.providers import FREDProvider

from data import load_etfs, load_macro
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 声明参数
#
# `LEAK_THRESHOLD` 是倒数第二节的验证器判定特征泄漏所用的相关性门槛。将其集中声明而非藏在类定义中，是为了让读者看到的值与检查实际使用的值一致。第 4 节会打印这个门槛需要区分的实测相关系数。
#
# `MONTHLY_RELEASE_LAG_DAYS` 与 `QUARTERLY_RELEASE_LAG_DAYS` 表示统计所属期结束后多久会公布初值。这里用整数近似实际发布日期：美国非农就业和失业数据在参考月份结束后的第一个星期五公布，CPI 在次月中旬公布，GDP 初值约在季度结束后四周公布。生产系统应读取真实发布日历；此处两个近似值用来显示修正的量级。

# %% tags=["parameters"]
DEMO_SYMBOL = "SPY"
MA_WINDOW = 5  # 演示泄漏所用的窗口
MA_WINDOW_LONG = 20  # 绘图窗口
PLOT_TAIL_DAYS = 120
LEAK_THRESHOLD = 0.30  # 验证器标记特征时所用的 |corr| 上限，超过此值即标记
MAX_GAP_DAYS = 5
EXECUTION_LAG_ROWS = 1  # 收盘信号与执行成交之间相隔的交易日数

MONTHLY_RELEASE_LAG_DAYS = 7
QUARTERLY_RELEASE_LAG_DAYS = 30
MACRO_DEMO_SERIES = "unrate"

# %% [markdown]
# <a id="1-load-real-market-data"></a>
#
# ## 1. 加载真实市场数据
#
# 以下示例均以一只 ETF 的日 K 线为基础。

# %%
spy = load_etfs().filter(pl.col("symbol") == DEMO_SYMBOL).sort("timestamp")
# 显示文字：`{DEMO_SYMBOL}`：`{len(spy):,}` 行；`{spy['timestamp'].min()}` 至 `{spy['timestamp'].max()}`
print(f"{DEMO_SYMBOL}: {len(spy):,} rows; {spy['timestamp'].min()} to {spy['timestamp'].max()}")
spy.head()

# %% [markdown]
# <a id="2-lookahead-bias-a-visual-demonstration"></a>
#
# ## 2. 用图看前视偏差
#
# 在 $T$ 时刻，宽度为 $w$ 的尾随移动平均使用 $[T - w + 1,\ T]$ 区间，这是实盘系统当时能够计算的。*居中*移动平均则将同一个窗口向未来移动，使 $T$ 位于窗口中央附近；部分输入因而来自 $T$ 以后。
#
# 究竟有几个未来输入，取决于库如何定义居中，以及窗口宽度是奇数还是偶数。所以下一单元不靠猜测：让居中平均处理一个等差递增序列，每个输出值就能揭示实际使用的窗口。


# %%
def centered_window_offsets(width: int) -> tuple[int, int]:
    # 中文说明
    # 返回宽度为 `width` 的居中窗口相对于 T 的第一个和最后一个位置偏移。
    #
    # 对等差递增序列求平均，结果就是所用窗口的中点；因此一个输出值即可准确反推出该窗口。
    """Return the first and last offsets, relative to T, of a centered window of `width`.

    Averaging a ramp gives back the midpoint of whatever window was used, so one output value
    identifies the window exactly.
    """
    ramp = pl.DataFrame({"x": [float(i) for i in range(4 * width)]}).with_columns(
        pl.col("x").rolling_mean(window_size=width, center=True).alias("centered")
    )
    row = next(i for i, v in enumerate(ramp["centered"]) if v is not None)
    # 等差递增序列的均值位于窗口中点，据此可找回窗口的第一个输入位置。
    first_input = ramp["centered"][row] - (width - 1) / 2
    return int(first_input - row), int(first_input + width - 1 - row)


for _w in (MA_WINDOW, MA_WINDOW_LONG):
    _lo, _hi = centered_window_offsets(_w)
    # 显示文字：宽度为 `{_w:>2}` 的居中窗口：[T`{_lo:+d}`, T`{_hi:+d}`]，`{_w}` 个输入中有 `{_hi}` 个来自未来
    print(
        f"Centered window of width {_w:>2}: [T{_lo:+d}, T{_hi:+d}], "
        f"{_hi} of {_w} inputs are in the future"
    )

# %%
spy_ma = (
    spy.with_columns(
        pl.col("close").rolling_mean(window_size=MA_WINDOW_LONG).alias("ma_trailing"),
        pl.col("close").rolling_mean(window_size=MA_WINDOW_LONG, center=True).alias("ma_centered"),
    )
    .drop_nulls()
    .tail(PLOT_TAIL_DAYS)
)

_tracking = spy_ma.select(
    (pl.col("close") - pl.col("ma_trailing")).abs().mean().alias("trailing"),
    (pl.col("close") - pl.col("ma_centered")).abs().mean().alias("centered"),
)
# 显示文字：绘图区间内与收盘价的平均绝对距离：尾随平均 `{_tracking['trailing'][0]:.2f}`，居中平均 `{_tracking['centered'][0]:.2f}`
print(
    f"Mean absolute distance from the close over the plotted window: "
    f"trailing {_tracking['trailing'][0]:.2f}, centered {_tracking['centered'][0]:.2f}"
)

# %%
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=spy_ma["timestamp"].to_list(),
        y=spy_ma["close"].to_list(),
        name="SPY close",
        line=dict(color=COLORS["blue"], width=1),
    )
)
fig.add_trace(
    go.Scatter(
        x=spy_ma["timestamp"].to_list(),
        y=spy_ma["ma_trailing"].to_list(),
        name=f"{MA_WINDOW_LONG}d trailing MA",
        line=dict(color=COLORS["slate"], width=2),
    )
)
fig.add_trace(
    go.Scatter(
        x=spy_ma["timestamp"].to_list(),
        y=spy_ma["ma_centered"].to_list(),
        name=f"{MA_WINDOW_LONG}d centered MA",
        line=dict(color=COLORS["copper"], width=2, dash="dash"),
    )
)
# 显示文字：`{DEMO_SYMBOL}` 收盘价、尾随移动平均和居中移动平均
# 显示文字：日期
# 显示文字：`{DEMO_SYMBOL}` 价格
fig.update_layout(
    title=f"{DEMO_SYMBOL} close with trailing and centered moving averages",
    xaxis_title="Date",
    yaxis_title=f"{DEMO_SYMBOL} price",
    height=420,
)
# 显示文字：价格折线在约六个月内总体上升，图上叠加了两条移动平均。尾随平均用实线表示，位于价格下方，总在价格发生转折后才跟着转向。居中平均用虚线表示，整个窗口都高于尾随平均，相对它向左移；它贴着价格波动的中部走，而没有落在后面。
show_plotly_with_alt(
    fig,
    "A price line rising across about six months, with two moving averages drawn over it. "
    "The solid trailing average runs below the price and turns after each move in it. The "
    "dashed centered average runs above the trailing one for the whole window, shifted "
    "left relative to it, and tracks the middle of the price's oscillation rather than "
    "lagging behind it.",
)

# %% [markdown]
# 上面打印的实测距离显示，居中平均更靠近收盘价，转折也几乎与价格同步，而不是事后才跟上。两者原因相同：约半数输入是当时尚未出现的价格。实盘系统无法生成这条线，用它回测就会报告策略实际上不可能具备的预测能力。
#
# 实测的两个窗口还说明，窗口变宽并不会降低未来输入占比：该占比随宽度逼近一半，只随奇偶性轻微摆动；真正增长的是向未来泄漏的距离，大约等于窗口宽度的一半。较长的居中平均并没有减轻违规，只是看得更远。
#
# 还有一个实际工作中会更早出现的迹象：最靠近当前的几行没有居中平均值，因为还得等未来输入。因此，上面的 `drop_nulls` 会悄悄删掉末尾几行，使曲线在原数据结束之前就停下。今天算不出的特征无法用于今天的实盘交易，而且在做任何相关性检验之前，这段缺失的尾部就看得见。

# %% [markdown]
# <a id="3-why-the-naive-correlation-heuristic-fails"></a>
#
# ## 3. 为什么朴素的相关性检验会失败？
#
# 一个看似自然的泄漏检验，是计算特征的*水平值*与下一期*收益率*的相关系数。这个方法无效，原因并不复杂：多年累积的趋势主导价格水平，而次日收益率近似是围绕这股漂移、均值接近零的高频噪声。计算的是缓慢趋势与快速波动之间的相关，无论特征是否包含明日价格，结果都接近零。下一单元给三个特征评分，其中一个就是明日收盘价本身。


# %%
def naive_leakage_corr(df: pl.DataFrame, feature: str, price: str = "close") -> float:
    # 中文说明
    # 计算水平类特征与下一期价格收益率的相关系数。
    #
    # 复现教科书中常用来警示前视偏差的启发式方法：它*看起来*能检出泄漏，却因两端尺度不兼容而很少真正生效。
    """Correlation between a level feature and the next-period price return.

    Reproduces the textbook-warning heuristic that *seems* like it should
    catch lookahead but rarely does because it compares incompatible scales.
    """
    enriched = df.with_columns(
        (pl.col(price).shift(-1) / pl.col(price) - 1).alias("next_ret")
    ).drop_nulls([feature, "next_ret"])
    return float(enriched.select(pl.corr(feature, "next_ret")).item())


# %%
naive_features = spy.with_columns(
    pl.col("close").rolling_mean(window_size=MA_WINDOW).alias("ma_trailing"),
    pl.col("close").rolling_mean(window_size=MA_WINDOW, center=True).alias("ma_centered"),
    pl.col("close").shift(-1).alias("tomorrow_close"),
).drop_nulls()

LEAKAGE_FEATURES = ["ma_trailing", "ma_centered", "tomorrow_close"]

naive_results = pl.DataFrame(
    [
        {"feature": f, "naive_corr_with_next_return": naive_leakage_corr(naive_features, f)}
        for f in LEAKAGE_FEATURES
    ]
)
naive_results

# %% [markdown]
# 三个得分都接近零，包括那个*就是*明天价格的特征。检验无法区分干净特征和泄漏特征，因此一个特征矩阵通过它，并不能说明自己没有问题。
#
# 要让检验成立，比较两端必须是同一类量。将特征转换为自身的逐期收益率就能做到，下一节据此实现新的检验。

# %% [markdown]
# <a id="4-a-correct-scale-invariant-leakage-test"></a>
#
# ## 4. 一种正确的尺度不变泄漏检验
#
# 先将任意特征转换为它自身的逐期收益率，再计算该序列与下一期价格收益率的相关系数。若特征使用了 $\mathrm{close}_{T+k}$，现在就会暴露：当 $k \ge 1$ 时，这个特征在 $T$ 的收益率*就是*向前 $k$ 期的价格收益率，因此相应相关系数趋近一。


# %%
def leakage_corr_scale_invariant(df: pl.DataFrame, feature: str, price: str = "close") -> float:
    # 中文说明
    # 计算特征自身的收益率与下一期价格收益率的相关系数。
    #
    # 最适合 `feature` 为价格一类的水平序列。对本就以收益率形式表示的特征，在零附近使用 pct_change 很不稳定，调用方应直接传入原特征。
    """Correlation between a feature's own return and the next price return.

    Most useful when `feature` is a price-like (level) series — for return-
    shaped features the pct_change is unstable near zero, so the caller
    should pass them through directly instead.
    """
    enriched = (
        df.with_columns(
            pl.col(feature).pct_change().alias("feat_ret"),
            (pl.col(price).shift(-1) / pl.col(price) - 1).alias("next_ret"),
        )
        .drop_nulls(["feat_ret", "next_ret"])
        .filter(pl.col("feat_ret").is_finite() & pl.col("next_ret").is_finite())
    )
    if enriched.is_empty():
        return float("nan")
    return float(enriched.select(pl.corr("feat_ret", "next_ret")).item())


# %%
fixed_results = pl.DataFrame(
    [
        {
            "feature": f,
            "scale_invariant_corr": leakage_corr_scale_invariant(naive_features, f),
        }
        for f in LEAKAGE_FEATURES
    ]
)
fixed_results

# %% [markdown]
# 现在，同样三个特征已能分辨：尾随平均的相关性仍低，居中平均因部分窗口处于未来而上升，`tomorrow_close` 本来就是次日价格，相关性几乎达到一。
#
# 干净特征和泄漏特征之间留出明显的数值间隙，后面的验证器将阈值设在其中。正因有这段空隙，才有合理的阈值可设。若两类观测挤在一起，只能为复现预先知道的答案而选一个切点，那就不能称为检测器。

# %% [markdown]
# <a id="5-signal-to-trade-lag-trading-days-not-calendar-days"></a>
#
# ## 5. 从信号到交易的延迟：按交易日，而非按日历日
#
# 利用 $T$ 的收盘价算出的信号，最早要等到 $T+1$ 的开盘才能执行。移动应按*行*，不能直接在日历日期上加天数：星期五收盘后的下一个可交易时点通常是星期一开盘，单纯的日期加减并不知道哪些星期一是假日。按行移动时间戳列，自然继承数据中的交易日历。


# %%
def validate_signal_trade_lag(signals: pl.DataFrame, execution_lag: int = 1) -> pl.DataFrame:
    # 中文说明
    # 为每个信号标注向前 `execution_lag` 行的最早可交易日期。
    """Tag each signal with the earliest tradable date `execution_lag` rows ahead."""
    return signals.sort("timestamp").with_columns(
        pl.col("timestamp").alias("signal_date"),
        pl.col("timestamp").shift(-execution_lag).alias("earliest_execution"),
    )


# %%
spy_with_signal = spy.with_columns(
    (pl.col("close") / pl.col("close").shift(MA_WINDOW) - 1).alias("momentum_signal")
)
_lagged = validate_signal_trade_lag(spy_with_signal, execution_lag=EXECUTION_LAG_ROWS)
_calendar_gap = _lagged.select(
    (pl.col("earliest_execution") - pl.col("signal_date")).dt.total_days().alias("days")
).drop_nulls()
# 显示文字：当执行延迟为 `{EXECUTION_LAG_ROWS}` 个交易日时，信号到最早可成交日期间相隔 `{_calendar_gap['days'].min()}` 至 `{_calendar_gap['days'].max()}` 个日历日
print(
    f"Calendar days between a signal and its earliest execution: "
    f"{_calendar_gap['days'].min()} to {_calendar_gap['days'].max()}, "
    f"for a lag of {EXECUTION_LAG_ROWS} trading day(s)"
)
print(_calendar_gap.group_by("days").len().sort("days"))
_lagged.select(
    ["timestamp", "close", "momentum_signal", "signal_date", "earliest_execution"]
).drop_nulls().head(8)

# %% [markdown]
# <a id="6-what-the-macro-panels-timestamps-mean"></a>
#
# ## 6. 宏观面板的时间戳究竟代表什么？
#
# 不同宏观序列按不同频率发布，面板却把它们并列放在同一个日频网格上，因此在该列两次发布之间必须沿用上一次的值。常见建议是只向前填充、绝不向后填充。这个建议正确，却不充分：只有在时间戳代表数值*发布日期*时才安全。如果时间戳代表该数值*描述的统计所属期*，从该日期向前填充会让回测提前数周读到当时只有统计机构内部才可能知道的数字。
#
# 文件到底采用哪种约定，要问文件本身。下面用测量来回答。

# %%
macro = load_macro()
macro = macro.rename({col: col.lower() for col in macro.columns})

date_col = "timestamp" if "timestamp" in macro.columns else "date"
_series_cols = [c for c in macro.columns if c != date_col]

freshness = (
    pl.DataFrame(
        {
            "series": _series_cols,
            "nulls": [macro[c].null_count() for c in _series_cols],
            "value_changes": [
                macro.select((pl.col(c) != pl.col(c).shift(1)).sum()).item() for c in _series_cols
            ],
        }
    )
    .with_columns(
        (pl.col("value_changes") / (macro.height / 365.25)).round(1).alias("changes_per_year")
    )
    .sort("changes_per_year")
)
# 显示文字：宏观面板：`{macro.height:,}` 行，`{macro[date_col].min()}` 至 `{macro[date_col].max()}`
print(f"Macro panel: {macro.height:,} rows, {macro[date_col].min()} to {macro[date_col].max()}")
# 显示文字：不同日期数：`{macro[date_col].n_unique():,}`（每个日历日一行，包括周末）
print(f"Distinct dates: {macro[date_col].n_unique():,} (a row per calendar day, weekends included)")
freshness

# %% [markdown]
# 已经可以看出两点。第一，每列都完整，没有可供向前填充的空值，因为面板交付前已经填好。第二，不用任何人声明数据频率，只数各列发生变化的次数，就能将它们从每年仅变几次排到每个工作日都变。
#
# 而时间戳约定的答案取决于变化究竟*发生在什么时候*。

# %%
_change_day = (
    pl.concat(
        [
            macro.select(
                pl.lit(c).alias("series"),
                pl.col(date_col).dt.day().alias("day_of_month"),
            ).filter(
                macro.select((pl.col(c) != pl.col(c).shift(1)).alias("x"))["x"]
                & macro.select(pl.col(c).shift(1).is_not_null().alias("y"))["y"]
            )
            for c in _series_cols
        ]
    )
    .group_by("series", "day_of_month")
    .len()
)
_first_of_month = (
    _change_day.group_by("series")
    .agg(
        pl.col("len").sum().alias("changes"),
        pl.col("len").filter(pl.col("day_of_month") == 1).sum().alias("on_the_first"),
    )
    .with_columns((pl.col("on_the_first") / pl.col("changes")).alias("share_on_the_first"))
    .sort("share_on_the_first", descending=True)
)
# 显示文字：各序列的数值变化中，落在每月第一天的比例：
print("Share of each series' value changes that land on the first of a month:")
_first_of_month

# %% [markdown]
# 低频序列每次都在月初第一天变值。这不是发布日历：没有统计机构固定每月第一天发布，也没有机构能在季度第一天公布该季度的产出。这些日期标记的是统计所属期。FRED 用所描述月份的第一天标记月度观测，用所属季度的第一天标记季度观测，面板从那一天起向前沿用每个值。
#
# 结果是，某月份的失业率从该月第一天就能在面板中读到；被衡量的月份都还没结束，更谈不上完成调查并公布了。这样的向前填充不满足时点一致性；再自行调用一次向前填充也毫无作用，因为已经没有空值可填。

# %%
_period_days = {"monthly": 31, "quarterly": 92}


def stamp_to_availability(frame: pl.DataFrame, column: str, cadence: str) -> pl.DataFrame:
    # 中文说明
    # 将按所属期标记的序列移至最早可能看到初值的日期。
    #
    # 原始标记是所属期的第一天，大约经过一个周期才到期末，再加上已声明的发布滞后，才到初值发布时点。
    """Move a period-stamped series to the date its first estimate could have been read.

    The stamp is the first day of the period, so the period ends roughly a period length later
    and the first estimate follows the declared release lag after that.
    """
    lag_days = _period_days[cadence] + (
        MONTHLY_RELEASE_LAG_DAYS if cadence == "monthly" else QUARTERLY_RELEASE_LAG_DAYS
    )
    return frame.select(
        (pl.col(date_col) + pl.duration(days=lag_days)).alias("available_from"),
        pl.col(column).alias(f"{column}_pit"),
    )


_demo = macro.select(date_col, MACRO_DEMO_SERIES)
_pit = stamp_to_availability(_demo, MACRO_DEMO_SERIES, "monthly")
_joined = (
    _demo.join(_pit, left_on=date_col, right_on="available_from", how="left")
    .with_columns(pl.col(f"{MACRO_DEMO_SERIES}_pit").forward_fill())
    .drop_nulls()
)
_differs = _joined.filter(pl.col(MACRO_DEMO_SERIES) != pl.col(f"{MACRO_DEMO_SERIES}_pit"))

# 显示文字：面板中的 `{MACRO_DEMO_SERIES}` 与加入发布滞后的版本不一致的行数：`{_differs.height:,}` / `{_joined.height:,}`（`{100 * _differs.height / _joined.height:.0f}`%）
print(
    f"Rows where the panel's {MACRO_DEMO_SERIES} and the release-lagged version disagree: "
    f"{_differs.height:,} of {_joined.height:,} "
    f"({100 * _differs.height / _joined.height:.0f}%)"
)
# 显示文字：最大差距：`{(_differs[MACRO_DEMO_SERIES] - _differs[f'{MACRO_DEMO_SERIES}_pit']).abs().max():.1f}` 个百分点
print(
    "Largest disagreement: "
    f"{(_differs[MACRO_DEMO_SERIES] - _differs[f'{MACRO_DEMO_SERIES}_pit']).abs().max():.1f} "
    "percentage points"
)
_joined.filter(pl.col(date_col).dt.year() == 2020).head(12)

# %% [markdown]
# 两列数据每四天就有三天数值不同，最大差距甚至超过失业率在通常十年间的整个波动范围。2020 年，失业率在两个月内变动了十多个百分点，而面板中的这一列在数据公布前数周就显示了这次变动。
#
# 这里用一个取整的滞后天数近似实际发布日历，因此修正后的列还达不到生产要求。这项比较说明了偏差的方向和量级：在大多数日子里，未修正列都提前给出了数据，而且恰恰在数据最值得关注时，两列的数值差距很大。直接用这个面板构造宏观特征，会让回测在衰退公布前就知道衰退已经发生。
#
# 本篇要说明的通则是：**时间戳隐含了对某项信息何时可知的判断，而文件很少交代它采用的是哪种时间约定。** 应通过实测确定这一约定，并在数据加载器处记录结论。
#
# <a id="7-pit-validator-walkthrough"></a>
#
# ## 7. 时点一致性验证器演示
#
# 将尺度不变的泄漏检验、日期单调性检查和时间缺口审计封装在一起，一次调用即可检查整个特征矩阵。泄漏阈值采用已声明的 `LEAK_THRESHOLD`。第 4 节的表给出了选取该阈值的依据：无泄漏特征与泄漏特征的得分相距很远，间隔跨越了量程的大部分。因此，阈值可以落在两组之间宽阔的空档里，无须挤在两个紧邻的测量值之间。


# %%
class PITValidator:
    # 中文说明
    # 对日频价格与特征面板进行时点一致性验证。
    """Point-in-time validation for daily price-and-feature panels."""

    def __init__(self, df: pl.DataFrame, date_col: str = "timestamp"):
        self.df = df
        self.date_col = date_col
        self.violations: list[dict] = []

    def check_future_leakage(self, feature_col: str, price_col: str = "close") -> dict:
        corr = leakage_corr_scale_invariant(self.df, feature_col, price_col)
        severity = "HIGH" if abs(corr) > LEAK_THRESHOLD else "LOW"
        result = {
            "feature": feature_col,
            "scale_invariant_corr": round(corr, 4),
            "severity": severity,
            "violation": severity == "HIGH",
        }
        if result["violation"]:
            self.violations.append(result)
        return result

    def check_date_gaps(self, max_gap_days: int = MAX_GAP_DAYS) -> dict:
        gaps = (
            self.df.sort(self.date_col)
            .with_columns(pl.col(self.date_col).diff().dt.total_days().alias("gap_days"))
            .filter(pl.col("gap_days") > max_gap_days)
        )
        return {
            "rows": len(self.df),
            "gaps_above_threshold": len(gaps),
            "max_gap_days": int(gaps["gap_days"].max()) if len(gaps) > 0 else 0,
        }

    def check_monotonic_dates(self) -> dict:
        diffs = self.df[self.date_col].diff().drop_nulls().dt.total_days()
        is_sorted = bool((diffs >= 0).all())
        return {"is_monotonic": is_sorted, "violation": not is_sorted}


# %%
spy_features = spy.with_columns(
    pl.col("close").rolling_mean(window_size=MA_WINDOW).alias("ma_short_trailing"),
    pl.col("close").rolling_mean(window_size=MA_WINDOW_LONG).alias("ma_long_trailing"),
    pl.col("close").rolling_mean(window_size=MA_WINDOW, center=True).alias("ma_short_centered"),
    pl.col("close").shift(-1).alias("tomorrow_close"),
).drop_nulls()

validator = PITValidator(spy_features)
validation_table = pl.DataFrame(
    [
        validator.check_future_leakage(f)
        for f in [
            "ma_short_trailing",
            "ma_long_trailing",
            "ma_short_centered",
            "tomorrow_close",
        ]
    ]
)
validation_table

# %%
gap_check = validator.check_date_gaps()
mono_check = validator.check_monotonic_dates()
# 显示文字：超过 `{MAX_GAP_DAYS}` 个日历日的日期缺口：`{gap_check['gaps_above_threshold']}` 个（最大 `{gap_check['max_gap_days']}` 天）；是否单调：`{mono_check['is_monotonic']}`
print(
    f"Date gaps over {MAX_GAP_DAYS} calendar days: "
    f"{gap_check['gaps_above_threshold']} (max {gap_check['max_gap_days']} days); "
    f"monotonic={mono_check['is_monotonic']}"
)
# 显示文字：标记为泄漏的特征：`{len(validator.violations)}` / `{validation_table.height}`
print(f"Features flagged as leaking: {len(validator.violations)} of {validation_table.height}")

# %% [markdown]
# 人为使用未来数据构造的两个特征被标出，两个尾随平均则未被标记，符合本节要验证的区分。但应明确这能证明和不能证明什么。测试所用特征的状态预先已知，受检验的是验证器，而非这些特征。若应用于未经审计的矩阵，它能抓住与下一期价格收益相关的泄漏，却抓不到不相关的泄漏。例如，特征使用的是某个*其他变量*的未来值，而非被拿来评分的价格的未来值，就可能原样通过。
#
# <a id="8-bitemporal-gdp-via-fred-vintage_date"></a>
#
# ## 8. 经由 FRED `vintage_date` 查看 GDP 的双时态数据
#
# 宏观数据会修订。FRED API 的 `realtime_start` / `realtime_end` 参数返回的是**在指定历史日期当时所知**的值。`FREDProvider.fetch_ohlcv` 通过 `vintage_date` 暴露这一能力。
#
# 下方单元需要 `FRED_API_KEY`（可免费注册）。如果缺少密钥，获取操作会明确报错，不会以合成示例代替。

# %%
FRED_API_KEY = os.getenv("FRED_API_KEY")
if not FRED_API_KEY:
    raise RuntimeError(
        "FRED_API_KEY not set. Get a free key at "
        "https://fred.stlouisfed.org/docs/api/api_key.html and export it."
    )

provider = FREDProvider()

gdp_early = provider.fetch_ohlcv(
    "GDP",
    "2023-01-01",
    "2023-09-30",
    frequency="quarterly",
    vintage_date="2023-11-01",
)
gdp_late = provider.fetch_ohlcv(
    "GDP",
    "2023-01-01",
    "2023-09-30",
    frequency="quarterly",
    vintage_date="2024-06-01",
)
provider.close()

revisions = (
    gdp_early.select(["timestamp", pl.col("close").alias("vintage_2023_11_01")])
    .join(
        gdp_late.select(["timestamp", pl.col("close").alias("vintage_2024_06_01")]),
        on="timestamp",
    )
    .with_columns(
        (
            (pl.col("vintage_2024_06_01") - pl.col("vintage_2023_11_01"))
            / pl.col("vintage_2023_11_01")
            * 100
        )
        .round(3)
        .alias("revision_pct")
    )
)
revisions

# %% [markdown]
# 较早几个季度在两个历史版本中相同，是因为在第一个查询日期，它们已经修订到当前值。最近一个季度则不同：2023 年末查到的是初步估计，到 2024 年中，这个数字已经变化。
#
# 按百分比看，单次修订幅度较小，这既是常态，也是这个问题容易被忽略的原因。问题不在某一次修订有多大，而在于回测每接触一条被修订的序列，读取当前值就是读取决策当时尚不存在的数值。修订的方向也不是纯噪声：估计会向实际发生的结果修正。

# %% [markdown]
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **居中窗口近一半的输入来自未来，加宽窗口没有帮助。** 不同库和窗口奇偶性采用的约定不同，因此上文实际测量偏移而不靠假设。窗口变宽时，未来输入占比趋近一半，泄漏最远距离则随之增至约半个窗口。更长的居中平均只会向前看得更远，并未减轻违规。图中展示后果，打印的距离给出量化结果。
#
# 2. **将水平值与收益率相关联无法检测泄漏。** 即使直接把明日收盘价当特征，这个检验也会给它与干净的尾随均线同样接近零的分数。矩阵通过这种检查并不能证明自身安全。
#
# 3. **把两端都放到收益率尺度后，同一思路才能奏效。** 干净与泄漏特征相距量程的大部分，才有可放置阈值的空间。如果必须在两个相邻测量值间硬挑切点，就等于事先知道答案，再倒过来选阈值。
#
# 4. **交易日延迟必须按行施加，不能按日期加减。** 视星期位置及节假日日历而定，一个交易日可能对应一至五个日历日，上文打印了实际统计。按行移动时间戳列，直接继承数据中的交易日历。
#
# 5. **宏观面板使用统计所属期标记而非发布日期，这可以实测。** 每个低频序列都在月初第一天变化，而实际发布日历不会如此。面板在交付时已从这些标记日期向前填满，再填一次没有效果；直接读取会早于实际发布数周。与施加发布滞后的版本相比，每四天约有三天不一致，2020 年春季失业率的最大差异超过十个百分点，而当时能否知道这个数本身就足以改变整笔交易。
#
# 6. **宏观数值会修订，今天的数值不一定是当时可用的数值。** 历史版本查询返回某一日期当时可知的数。修订让估计向后来实际发生的结果靠拢，恰好也是会美化回测的方向。
#
# 7. **检测只是最后一道防线，不能代替从源头正确构建特征。** 这里的检查都用预先知道状态的特征执行，所以检验的是检查本身。面对未经审计的矩阵，它们能识别与目标收益相关的泄漏，也会漏掉不相关的泄漏。
#
# **下一篇**：`15_survivorship_bias_detection` 在这里的时间正确性基础上加入投资范围成员资格的维度。
