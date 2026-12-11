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
# **Docker 镜像**：`ml4t`

# %% [markdown]
# <a id="label-engineering-methods"></a>
#
# # 标签工程方法
#
# **第 7 章：定义学习任务**
# **对应小节**：7.2 标签工程
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本篇用真实 ETF 数据演示机器学习交易策略的**各类主要标签方法**，并作为各建模章节选择和配置标签的统一参考。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 理解固定期限与路径依赖标签的区别。
# 2. 比较时间序列与**横截面**百分位方法。
# 3. 使用固定阈值和基于 ATR 的阈值实现三重障碍法。
# 4. 通过价格路径图理解障碍如何触发。
# 5. 理解锚点对齐（收盘到收盘与次日开盘起算）。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - `01_data_quality_diagnostics` 确立了这里使用的 ETF 覆盖假设。
# - 熟悉避免信息泄漏的数据切分（第 6 章，*数据泄漏与估计偏差*）和前瞻收益率的含义。
# - 能用 Polars 处理 DataFrame，并了解基本统计学（t 统计量、百分位数）。
#
# <a id="data-contract"></a>
#
# ## 数据约定
#
# - **输入**：加载器提供的真实 ETF OHLCV 数据，单资产示例使用 SPY，横截面示例使用整个证券池。
# - **输出**：供教学使用的示例标签。各案例在自己的 `02_labels` 笔记本中生成生产标签，通过 `utils.artifact_specs.resolve_label_horizon` 从该案例的 `config/setup.yaml` 读取预测期限。

# %%
# 中文说明
# 标签方法：用于监督学习的固定期限、横截面和事件驱动标签。
"""Label Methods - fixed-horizon, cross-sectional, and event-driven labeling for supervised learning."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from ml4t.engineer.config.labeling import LabelingConfig
from ml4t.engineer.labeling import (
    atr_triple_barrier_labels,
    calculate_label_uniqueness,
    compute_bet_size,
    fixed_time_horizon_labels,
    meta_labels,
    rolling_percentile_binary_labels,
    sequential_bootstrap,
    trend_scanning_labels,
    triple_barrier_labels,
)
from plotly.subplots import make_subplots
from scipy import stats as sp_stats

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import (  # 导入时也会注册 ML4T 的 Plotly 模板
    COLORS,
    show_plotly_with_alt,
)

# %% tags=["parameters"]
SEED = 42
START_DATE = "2015-01-01"
END_DATE = "2024-12-31"

# %%
set_global_seeds(SEED)


# %% [markdown]
# <a id="helper-functions"></a>
#
# ## 辅助函数
#
# 以稳健的方式识别标签列，避免将易变的列名写死在代码里。


# %%
def first_col_matching_any(df: pl.DataFrame, needles: Sequence[str]) -> str:
    # 中文说明
    # 返回列名中含有 needles 任一子串的第一列。若找不到匹配项则抛出 ValueError。
    """
    Return the first column whose name contains any of the substrings in needles.
    Raises ValueError if no match is found.
    """
    lowered = [(c, c.lower()) for c in df.columns]
    for c, c_low in lowered:
        for n in needles:
            if n.lower() in c_low:
                return c
    raise ValueError(f"No column found matching: {needles}")


# %% [markdown]
# <a id="load-sample-data"></a>
#
# ## 加载示例数据
#
# 演示采用 ETF 证券池。SPY 用作单资产示例，完整证券池用于横截面分析。

# %%
# 加载 ETF 证券池
etf = load_etfs()

# 按日期范围筛选
date_filter = (pl.col("timestamp") >= datetime.strptime(START_DATE, "%Y-%m-%d")) & (
    pl.col("timestamp") <= datetime.strptime(END_DATE, "%Y-%m-%d")
)

etf_filtered = (
    etf.filter(date_filter)
    .sort(["symbol", "timestamp"])
    .with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
)

# 单资产示例使用 SPY
spy = etf_filtered.filter(pl.col("symbol") == "SPY").sort("timestamp")

# 显示文字：ETF 证券池：`{etf_filtered['symbol'].n_unique()}` 个证券代码
print(f"ETF universe: {etf_filtered['symbol'].n_unique()} symbols")
# 显示文字：SPY 数据：`{len(spy):,}` 天，从 `{spy['timestamp'].min()}` 至 `{spy['timestamp'].max()}`
print(f"SPY data: {len(spy):,} days from {spy['timestamp'].min()} to {spy['timestamp'].max()}")
spy.head()

# %% [markdown]
# <a id="fixed-time-horizon-labels"></a>
#
# ## 固定期限标签
#
# 最简单的方法是计算固定窗口内的前瞻收益率，也是因子型机器学习策略最常用的方法。
#
# <a id="methods"></a>
#
# ### 方法
#
# | 方法 | 定义 | 用途 |
# |--------|-------------|----------|
# | `"returns"` | 原始百分比收益率 | 回归目标 |
# | `"binary"` | 收益率 > 0 时为 +1，否则为 -1 | 分类 |
# | `"log_returns"` | 对数收益率 | 构造统计性质更好的回归目标 |

# %%
# 在日频数据里，常用 21 个交易日代表“一个月”
HORIZON = 21

labels_returns = fixed_time_horizon_labels(
    spy,
    horizon=HORIZON,
    method="returns",
    price_col="close",
)

# 稳健识别生成的标签列
fh_label_col = first_col_matching_any(labels_returns, ["label_return", "label"])
# 显示文字：固定期限标签（期限 = `{HORIZON}`）：
print(f"Fixed Horizon Labels (horizon={HORIZON}):")
# 显示文字：新增列：`{fh_label_col}`
print(f"  Column added: {fh_label_col}")
labels_returns.select(["timestamp", "close", fh_label_col]).head(10)

# %% [markdown]
# <a id="return-vs-binary-comparison"></a>
#
# ### 连续收益与二元标签比较
#
# 两种方法使用同一个前瞻窗口，但生成不同类型的目标：连续收益率用于回归，二元涨跌方向用于分类。

# %%
labels_binary = fixed_time_horizon_labels(
    spy,
    horizon=HORIZON,
    method="binary",
    price_col="close",
)

binary_label_col = first_col_matching_any(labels_binary, ["direction", "label"])

# 显示文字：收益率分布：
print("Return distribution:")
display(labels_returns[fh_label_col].describe())
# 显示文字：二元标签分布：
print("Binary label distribution:")
display(labels_binary.group_by(binary_label_col).len().sort(binary_label_col))

# %% [markdown]
# <a id="anchor-alignment"></a>
#
# ## 锚点对齐
#
# **核心概念**：锚点决定从什么时候开始计量收益。即使持有期限一样，改变锚点也会得到不同的标签。
#
# - **收盘到收盘**：收盘时决策，从当日收盘价计到 H 天后的收盘价。
# - **次日开盘到开盘**：收盘时决策，在下一交易日开盘成交，从该开盘价开始计量收益。
#
# 锚点错配是隐蔽前视偏差最常见的来源之一。

# %%
# 计算两种锚点对齐方式
spy_anchors = spy.with_columns(
    [
        # 收盘到收盘：标准做法
        (pl.col("close").shift(-HORIZON) / pl.col("close") - 1).alias("ret_close_to_close"),
        # 次日开盘到开盘：在 close(t) 决策，于 open(t+1) 执行，在 open(t+horizon+1) 退出。持有 `horizon` 个交易日，意味着退出点距决策点 horizon+1 根行情柱。
        (pl.col("open").shift(-(HORIZON + 1)) / pl.col("open").shift(-1) - 1).alias(
            "ret_next_open_to_open"
        ),
    ]
).drop_nulls()

# 计算差值
spy_anchors = spy_anchors.with_columns(
    [(pl.col("ret_close_to_close") - pl.col("ret_next_open_to_open")).alias("anchor_diff")]
)

# 显示文字：收盘到收盘的平均收益率：`{spy_anchors['ret_close_to_close'].mean():.4f}`
print(f"Mean close-to-close return:    {spy_anchors['ret_close_to_close'].mean():.4f}")
# 显示文字：次日开盘到开盘的平均收益率：`{spy_anchors['ret_next_open_to_open'].mean():.4f}`
print(f"Mean next-open-to-open return: {spy_anchors['ret_next_open_to_open'].mean():.4f}")
# 显示文字：差值的均值：`{spy_anchors['anchor_diff'].mean():.4f}`
print(f"Mean difference:               {spy_anchors['anchor_diff'].mean():.4f}")
# 显示文字：差值的标准差：`{spy_anchors['anchor_diff'].std():.4f}`
print(f"Std difference:                {spy_anchors['anchor_diff'].std():.4f}")

# %%
fig = make_subplots(
    rows=2,
    cols=1,
    subplot_titles=[
        "Anchor Difference Over Time",
        "Distribution of Anchor Differences",
    ],
    row_heights=[0.6, 0.4],
    vertical_spacing=0.22,
)

# 每日原始差值（浅色），叠加 63 天滚动均值
fig.add_trace(
    go.Scatter(
        x=spy_anchors["timestamp"].to_list(),
        y=spy_anchors["anchor_diff"].to_numpy(),
        mode="lines",
        name="Daily",
        line=dict(width=0.3, color="rgba(100,100,100,0.3)"),
    ),
    row=1,
    col=1,
)

# 用滚动均值呈现结构性模式
rolling_mean = spy_anchors["anchor_diff"].rolling_mean(63)
fig.add_trace(
    go.Scatter(
        x=spy_anchors["timestamp"].to_list(),
        y=rolling_mean.to_numpy(),
        mode="lines",
        name="63-day MA",
        line=dict(width=1.5, color=COLORS["amber"]),
    ),
    row=1,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], line_width=0.8, row=1, col=1)

# 差值直方图
fig.add_trace(
    go.Histogram(
        x=spy_anchors["anchor_diff"].to_numpy(),
        nbinsx=50,
        name="Distribution",
        showlegend=False,
        marker_color=COLORS["blue"],
    ),
    row=2,
    col=1,
)

# 显示文字：日期
fig.update_xaxes(title_text="Date", row=1, col=1)
# 显示文字：收益率之差
fig.update_yaxes(title_text="Return difference", row=1, col=1)
fig.update_xaxes(title_text="Return difference", row=2, col=1)
fig.update_yaxes(title_text="Count", row=2, col=1)
# 显示文字：收盘到收盘收益率减去次日开盘到开盘收益率（`{HORIZON}` 天）
fig.update_layout(
    height=550,
    title_text=f"Close-to-close minus next-open-to-open return ({HORIZON}-day)",
    font=dict(size=12),
    showlegend=True,
    legend=dict(x=0.02, y=0.98),
)
# 显示文字：上下两幅图显示 2015 至 2024 年 SPY 的 21 天收盘到收盘收益率与次日开盘到开盘收益率之差。上图的灰色细线是每日差值，通常在正负 2% 左右波动，2020 年 3 月市场崩跌时扩大至约正负 10%。琥珀色的 63 天移动均线始终靠近零线，向上或向下最大的偏离也不到 1%。下图是同一组差值的直方图：以零为中心、窄而高、近似对称。多数观测位于正负 2% 以内，稀薄的尾部可达 8%。
show_plotly_with_alt(
    fig,
    alt=(
        "Two stacked panels of the difference between the close-to-close and "
        "next-open-to-open 21-day SPY return, 2015 to 2024. The top panel plots the "
        "daily difference as a thin grey line that oscillates within roughly plus or "
        "minus two percent, widening to plus or minus ten percent around the March 2020 "
        "crash, with an amber 63-day moving average that stays close to the zero line, "
        "its largest excursion in either direction too shallow to reach one percent. The "
        "bottom panel is a histogram of the same differences: a tall "
        "narrow peak centred on zero, roughly symmetric, with most observations inside "
        "plus or minus two percent and thin tails reaching eight percent."
    ),
)

# %%
# 通过时间戳示例展示锚点移动
spy_anchors.select(
    ["timestamp", "close", "open", "ret_close_to_close", "ret_next_open_to_open", "anchor_diff"]
).head(10)

# %% [markdown]
# 两种锚点的平均结果一致，但在每笔交易上都有差别。上面打印的平均差与零几乎无法区分，差值的标准差却和典型单日价格变动是同一量级。因此锚点选择在汇总统计里几乎隐形，对每个标签却至关重要。按收盘到收盘标签训练模型，就等于用策略无法实际成交的价格评分。
#
# 若信号在收盘时生成、下一交易日开盘执行，标签也应以次日开盘为锚点。

# %% [markdown]
# <a id="time-series-percentile-labels"></a>
#
# ## 时间序列百分位标签
#
# 将**单个交易品种**的收益与其近期历史比较并生成标签，从而适应波动率状态的变化。

# %%
# 二元百分位标签：收益率是否位居前 25%？
labels_ts_pct = rolling_percentile_binary_labels(
    spy,
    horizon=HORIZON,
    percentile=75,  # 最高的 25%
    direction="long",
    lookback_window=252,  # 1 年滚动窗口
    price_col="close",
)

# 稳健地查找标签列
ts_pct_label_col = first_col_matching_any(labels_ts_pct, ["label"])
# 显示文字：时间序列百分位标签（p75）：
print("Time-Series Percentile Labels (p75):")
# 显示文字：新增列：`{ts_pct_label_col}`
print(f"  Column added: {ts_pct_label_col}")

# 展示分布
# 显示文字：标签分布：
print("Label Distribution:")
display(labels_ts_pct.group_by(ts_pct_label_col).len().sort(ts_pct_label_col))

# %%
threshold_col = [c for c in labels_ts_pct.columns if "threshold" in c.lower()]
if threshold_col:
    fig = px.line(
        labels_ts_pct.to_pandas(),
        x="timestamp",
        y=threshold_col[0],
        title=f"Rolling 75th percentile of trailing {HORIZON}-day SPY returns",
    )
    # 显示文字：日期
    # 显示文字：收益率阈值
    fig.update_layout(height=350, xaxis_title="Date", yaxis_title="Return threshold")
    # 显示文字：一条藏青色曲线显示 2015 至 2024 年 SPY 的 21 天收益率阈值，即用 252 天回溯窗口计算的滚动第 75 百分位数。曲线从接近 4% 起步，到 2016 年间跌破 2%，在 2018 和 2019 年逐步回升，于 2021 年初达到约 5.5% 的峰值。到 2022 年中又跌至 3% 以下，2023 年再度升到约 5%，到 2024 年底回落至 4%。
    show_plotly_with_alt(
        fig,
        alt=(
            "A single navy line of the rolling 75th-percentile threshold for SPY 21-day "
            "returns from 2015 to 2024, computed over a 252-day lookback. The line starts "
            "near four percent, falls to below two percent through 2016, drifts up through "
            "2018 and 2019, and peaks near five and a half percent in early 2021. It falls "
            "back to below three percent in mid-2022 before rising again to around five "
            "percent in 2023 and easing to four percent by the end of 2024."
        ),
    )

# %% [markdown]
# 下面用标签器真正产生的阈值计算相关性，不再推导另一个近似阈值来替代它。与之比较的两个指标都严格从各日期向后回看，所以比较过程不会用到该阈值试图预判的未来数据。

# %% tags=["results"]
if threshold_col:
    _diag = (
        labels_ts_pct.select("timestamp", "close", threshold_col[0])
        .with_columns(
            daily=(pl.col("close") / pl.col("close").shift(1) - 1),
            completed=(pl.col("close") / pl.col("close").shift(HORIZON) - 1),
        )
        .with_columns(
            trailing_vol=pl.col("daily").rolling_std(252) * np.sqrt(252),
            trailing_drift=pl.col("completed").rolling_mean(252),
        )
        .drop_nulls()
    )
    # 显示文字：滚动阈值（`{threshold_col[0]}`）与下列各项的相关性：
    print(f"Rolling threshold ({threshold_col[0]}), correlation against:")
    # 显示文字：过去 1 年已实现波动率：`{_diag.select(pl.corr(threshold_col[0], 'trailing_vol')).item():.2f}`
    print(
        "  trailing 1-year realized volatility:          "
        f"{_diag.select(pl.corr(threshold_col[0], 'trailing_vol')).item():.2f}"
    )
    # 显示文字：过去 1 年内已经走完持有期的 `{HORIZON}` 天收益率均值：`{_diag.select(pl.corr(threshold_col[0], 'trailing_drift')).item():.2f}`
    print(
        f"  trailing 1-year mean completed {HORIZON}-day return: "
        f"{_diag.select(pl.corr(threshold_col[0], 'trailing_drift')).item():.2f}"
    )

# %% [markdown]
# 阈值不是固定收益率，而由过去一年上四分位的水平决定。它主要跟随历史波动率变化，这也是该方法通常强调的性质。但上面的相关性明显低于一，因为阈值还会随历史漂移率改变。即使离散程度不变，持续上涨的一年也会抬高进入“前四分之一”的门槛。两种因素都能提高阈值，单凭线图无法区分。

# %% [markdown]
# <a id="cross-sectional-percentile-labels"></a>
#
# ## 横截面百分位标签
#
# **百分位标签最自然的用法**是在每个决策时点将证券池中的资产排序，为最高和最低分位的资产赋予相应标签。
#
# 这是股票轮动与 ETF 轮动策略的标准做法。

# %%
# 计算整个 ETF 证券池的前瞻收益率和横截面排名
etf_with_fwd = etf_filtered.with_columns(
    [(pl.col("close").shift(-HORIZON) / pl.col("close") - 1).over("symbol").alias("fwd_return")]
).drop_nulls(subset=["fwd_return"])

etf_cs = etf_with_fwd.with_columns(
    [
        pl.col("fwd_return").rank(method="average").over("timestamp").alias("rank"),
        pl.col("fwd_return").count().over("timestamp").alias("n_symbols"),
    ]
).with_columns(
    [
        # 百分位排名使用 0–100 刻度（另行处理某日期只有一个证券的情形）
        pl.when(pl.col("n_symbols") > 1)
        .then((pl.col("rank") - 1) / (pl.col("n_symbols") - 1) * 100)
        .otherwise(None)
        .alias("pct_rank")
    ]
)

# 显示文字：横截面排名：`{len(etf_cs):,}` 个资产—日期观测
print(f"Cross-sectional ranking: {len(etf_cs):,} asset-date observations")

# %% [markdown]
# 横截面百分位标签在每个决策时点 $t$ 对资产进行排序。原文将其称为按时点构造：$t$ 时刻的排名只使用在 $t$ 实现的收益，因此标签构造不会因跨日期取样而引入未来信息。
#
# 注意本例上一单元排序的是前瞻收益率：标签对应决策日，但真实排名须到持有期结束后才可得，不能在决策时将它作为输入特征。

# %%
# 赋标签：最高五分位为 +1，最低五分位为 -1，其余为 0
QUINTILE_THRESHOLD = 20  # 最高和最低五分位组
etf_cs = etf_cs.with_columns(
    [
        pl.when(pl.col("pct_rank") >= (100 - QUINTILE_THRESHOLD))
        .then(pl.lit(1))
        .when(pl.col("pct_rank") <= QUINTILE_THRESHOLD)
        .then(pl.lit(-1))
        .otherwise(pl.lit(0))
        .alias("cs_label")
    ]
)

# 显示文字：横截面标签（期限 `{HORIZON}` 天，按第 `{QUINTILE_THRESHOLD}` 百分位设定边界）：
print(f"Cross-Sectional Labels ({HORIZON}d horizon, {QUINTILE_THRESHOLD}th percentile cutoffs):")
# 显示文字：观测总数：`{len(etf_cs):,}`
print(f"  Total observations: {len(etf_cs):,}")
display(etf_cs.group_by("cs_label").len().sort("cs_label"))

# %% [markdown]
# 各类别的数量会随每日证券池大小改变，但由于按名次切分，占比基本不变。画图前先将计数转换为比例，看到的才是标签构造方式，而不只是证券覆盖量。

# %%
label_by_date = (
    etf_cs.group_by(["timestamp", "cs_label"])
    .len()
    .pivot(on="cs_label", index="timestamp", values="len")
    .sort("timestamp")
)

# 将计数转换为比例
count_cols = [c for c in label_by_date.columns if c != "timestamp"]
if count_cols:
    label_by_date = label_by_date.with_columns([pl.col(c).fill_null(0) for c in count_cols])
    label_by_date = label_by_date.with_columns(
        pl.sum_horizontal([pl.col(c) for c in count_cols]).alias("_total")
    )
    label_by_date = label_by_date.with_columns(
        [
            pl.when(pl.col("_total") > 0)
            .then(pl.col(c) / pl.col("_total"))
            .otherwise(None)
            .alias(c)
            for c in count_cols
        ]
    )

# %%
# 展示类别占比随时间的变化
fig = go.Figure()
for label in [-1, 0, 1]:
    col_name = str(label)
    if col_name in label_by_date.columns:
        fig.add_trace(
            go.Scatter(
                x=label_by_date["timestamp"].to_list(),
                y=label_by_date[col_name].to_numpy(),
                mode="lines",
                name=f"Label {label}",
            )
        )

# 显示文字：按日期计算的横截面标签占比（最高/最低 `{QUINTILE_THRESHOLD}`%）
# 显示文字：日期
fig.update_layout(
    height=400,
    title=f"Cross-sectional label proportions by date (top/bottom {QUINTILE_THRESHOLD}%)",
    xaxis_title="Date",
    yaxis_title="Proportion",
)
# 显示文字：三条近乎水平的直线跨越 2015 至 2024 年，显示每天 ETF 落在各横截面标签类别的占比。中性类略低于 0.6，两个极端类都略高于 0.2，完全重合，在图上只看成一条线。除 2016、2018 和 2019 年前后有几处仅一像素的台阶外，曲线均水平：能够计算前瞻收益的 ETF 数发生改变，五分位分界线因此落到了不同的计数上。
show_plotly_with_alt(
    fig,
    alt=(
        "Three flat lines across 2015 to 2024 showing the share of ETFs in each "
        "cross-sectional label class on each date. The neutral class sits just under "
        "0.6 and the two extreme classes sit just above 0.2, where they coincide exactly "
        "and plot as one line. The lines are horizontal apart from a few one-pixel steps "
        "around 2016, 2018 and 2019 where the number of ETFs with a forward return "
        "changes and the quintile cut lands on a different count."
    ),
)

# %%
# 展示横截面阈值随时间变化
cs_thresholds = (
    etf_with_fwd.group_by("timestamp")
    .agg(
        [
            pl.col("fwd_return").quantile(QUINTILE_THRESHOLD / 100).alias("bottom_threshold"),
            pl.col("fwd_return").quantile(1 - QUINTILE_THRESHOLD / 100).alias("top_threshold"),
        ]
    )
    .sort("timestamp")
)

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=cs_thresholds["timestamp"].to_list(),
        y=cs_thresholds["top_threshold"].to_numpy(),
        mode="lines",
        name="Top 20% Threshold",
        line=dict(color=COLORS["positive"]),
    )
)
fig.add_trace(
    go.Scatter(
        x=cs_thresholds["timestamp"].to_list(),
        y=cs_thresholds["bottom_threshold"].to_numpy(),
        mode="lines",
        name="Bottom 20% Threshold",
        line=dict(color=COLORS["negative"]),
    )
)
# 显示文字：最高和最低 `{QUINTILE_THRESHOLD}`% 的横截面分界点
# 显示文字：日期
# 显示文字：`{HORIZON}` 天收益率阈值
fig.update_layout(
    height=400,
    title=f"Cross-sectional cut points for the top and bottom {QUINTILE_THRESHOLD}%",
    xaxis_title="Date",
    yaxis_title=f"{HORIZON}-day return threshold",
)
# 显示文字：两条曲线跨越 2015 至 2024 年，分别给出每天界定 ETF 最高和最低五分位组的横截面收益率分界点。绿色的上五分位界限大多在 0 至 +10% 之间，红色的下五分位界限大多在 0 至 −10% 之间，两者通常相距约 10 个百分点。在 2017 年和 2024 年的平静时段，带宽收窄至几个百分点。2020 年 3 月带宽骤增，形成一个向上达 +26%、向下达 −40% 的尖峰。
show_plotly_with_alt(
    fig,
    alt=(
        "Two lines from 2015 to 2024 tracing the cross-sectional cut points that define "
        "the top and bottom ETF quintiles on each date. The green top-quintile line sits "
        "mostly between zero and plus ten percent and the red bottom-quintile line mostly "
        "between zero and minus ten percent, so the band between them is usually about "
        "ten percentage points wide. The band narrows to a few percentage points in the "
        "calm stretches of 2017 and 2024, and blows out in March 2020 to a single spike "
        "reaching plus twenty-six percent above and minus forty percent below."
    ),
)

# %% [markdown]
# 两张图从不同角度说明了同一件事。类别占比由标签构造方式固定，因此第一张图按设计就应近乎水平，不传递市场变化信息；其中的小台阶源自 ETF 数量变化，而非收益率变化。所有会变化的内容都被转移到第二张图：平静月份里，进入最高五分位只需几个百分点的收益率，市场失序时则可能要几十个百分点。用此类标签训练的模型面对的是恒定的类别平衡，但目标背后的经济含义不断变化。

# %% [markdown]
# <a id="triple-barrier-labels"></a>
#
# ## 三重障碍标签
#
# 以路径依赖的方式生成标签，刻画更接近实际的交易结果：
# - **上障碍**：触及止盈线 → +1。
# - **下障碍**：触及止损线 → -1。
# - **时间障碍**：上下障碍均未触及 → 按到期收益率赋标签。
#
# 此方法出自 De Prado 的 *Advances in Financial Machine Learning*。
#
# **使用哪些价格判断触及障碍。** `triple_barrier_labels` 在 `price_col` 之外还接收 `high_col`、`low_col` 和 `open_col`。提供这些字段时，会根据行情柱的高低范围判断触及障碍，跳空越过障碍则按开盘价成交。若像这里一样省略这些列，以便在单条序列上直观看清机制，则每根行情柱只剩收盘价：只有*收盘价*越过障碍才算触发，交易却按障碍价记账，而非实际越过它的收盘价。这两种简化都会让标签结果显得更好，后面将量化偏差有多大。

# %%
# 固定百分比障碍：止盈 2%，止损 1%
config = LabelingConfig.triple_barrier(
    upper_barrier=0.02,  # 2% 止盈
    lower_barrier=0.01,  # 1% 止损
    max_holding_period=20,  # 最多 20 天
    side=1,  # 只做多
)

labels_tb = triple_barrier_labels(
    spy,
    config=config,
    price_col="close",
    timestamp_col="timestamp",
    calculate_uniqueness=True,  # 计算样本权重
)

# 显示文字：三重障碍标签（固定百分比）：
print("Triple-Barrier Labels (Fixed %):")
# 显示文字：标签分布：
print("Label Distribution:")
display(labels_tb.group_by("label").len().sort("label"))

# 显示文字：触及障碍类型的分布：
print("Barrier Hit Distribution:")
display(labels_tb.group_by("barrier_hit").len().sort("barrier_hit"))

# %% [markdown]
# <a id="triple-barrier-path-visualization"></a>
#
# ### 三重障碍的价格路径图
#
# 下面每张图都是一笔交易。藏青色线段表示持仓期间，铜色叉号标出标签确定时的行情柱和记账价格，灰色点线则延续至二十天窗口结束，供读者看清标签刻意忽略了什么。尤其值得细看的是触及下障碍的例子：标签记了一笔 1% 的亏损，此后同一路径却继续跌至累计下跌 28%。这既说明了止损的意义，也说明了把交易标签当作整个市场路径的描述有何风险。

# %%
# 寻找各类障碍触发的例子
tb_with_price = labels_tb.join(
    spy.select(["timestamp", "close"]), on="timestamp", how="left"
).with_row_index("row_idx")


def plot_triple_barrier_example(
    df: pl.DataFrame, entry_idx: int, config: LabelingConfig, title: str
) -> go.Figure:
    # 中文说明
    # 绘制一笔三重障碍交易，在同一图上叠加障碍和退出点。
    """Plot a single triple-barrier trade example with barriers and the exit overlaid."""
    # 获取入场点
    entry_row = df.row(entry_idx, named=True)
    entry_price = entry_row["close"]
    entry_time = entry_row["timestamp"]
    exit_bars = entry_row["label_bars"]

    # 计算障碍价格
    upper_level = entry_price * (1 + config.upper_barrier)
    lower_level = entry_price * (1 - config.lower_barrier)

    # 获取前瞻价格路径
    forward_rows = df.filter(pl.col("timestamp") >= entry_time).head(config.max_holding_period + 1)
    times = forward_rows["timestamp"].to_list()
    prices = forward_rows["close"].to_numpy()

    fig = go.Figure()

    # 退出后的行情柱不属于该笔交易，仅作为背景显示，不计入持仓价格路径。
    if exit_bars is not None and exit_bars < len(times) - 1:
        fig.add_trace(
            go.Scatter(
                x=times[int(exit_bars) :],
                y=prices[int(exit_bars) :],
                mode="lines",
                name="After exit",
                line=dict(color=COLORS["neutral"], width=1, dash="dot"),
                opacity=0.5,
            )
        )
    held = int(exit_bars) + 1 if exit_bars is not None else len(times)

    # 持仓期间的价格路径
    fig.add_trace(
        go.Scatter(
            x=times[:held],
            y=prices[:held],
            mode="lines+markers",
            name="Price (position open)",
            line=dict(color=COLORS["blue"], width=2),
            marker=dict(size=4),
        )
    )

    # 退出点
    if exit_bars is not None and int(exit_bars) < len(times):
        fig.add_trace(
            go.Scatter(
                x=[times[int(exit_bars)]],
                y=[entry_row["label_price"]],
                mode="markers",
                name="Exit (booked)",
                marker=dict(color=COLORS["copper"], size=12, symbol="x"),
            )
        )

    # 入场点
    fig.add_trace(
        go.Scatter(
            x=[entry_time],
            y=[entry_price],
            mode="markers",
            name="Entry",
            marker=dict(color=COLORS["amber"], size=12, symbol="star"),
        )
    )

    # 上障碍（水平线）：将标签放在左侧，避开时间障碍的文字
    fig.add_hline(
        y=upper_level,
        line_dash="dash",
        line_color=COLORS["positive"],
        annotation_text=f"TP: {upper_level:.2f} (+{config.upper_barrier:.1%})",
        annotation_position="top left",
    )

    # 下障碍（水平线）
    fig.add_hline(
        y=lower_level,
        line_dash="dash",
        line_color=COLORS["negative"],
        annotation_text=f"SL: {lower_level:.2f} (-{config.lower_barrier:.1%})",
        annotation_position="bottom left",
    )

    # 时间障碍（终点处的垂直线）。为避开 Plotly 的日期时间问题，使用 add_shape，而不使用带注释的 add_vline。
    time_barrier = forward_rows["timestamp"].to_list()[-1] if len(forward_rows) > 0 else entry_time
    fig.add_shape(
        type="line",
        x0=time_barrier,
        x1=time_barrier,
        y0=0,
        y1=1,
        yref="paper",
        line=dict(color=COLORS["neutral"], dash="dot"),
    )
    # 显示文字：时间障碍
    fig.add_annotation(
        x=time_barrier,
        y=1,
        yref="paper",
        text="Time Barrier",
        showarrow=False,
        yshift=10,
    )

    # 显示文字：日期
    # 显示文字：价格
    fig.update_layout(
        height=350,
        title=title,
        xaxis_title="Date",
        yaxis_title="Price",
        showlegend=True,
    )
    return fig


# 寻找各类障碍的示例
if "barrier_hit" in labels_tb.columns:
    # 获取不同障碍触发点的行索引
    examples = []

    for barrier_type in ["upper", "lower", "time"]:
        matches = tb_with_price.filter(
            (pl.col("barrier_hit") == barrier_type) & (pl.col("close").is_not_null())
        )
        if len(matches) > 10:
            # 在数据集中段选一个例子
            idx = len(matches) // 2
            row_idx = matches["row_idx"][idx]
            examples.append((barrier_type, row_idx))

    alts = {
        "upper": (
            "One SPY trade entered at the close of 27 April 2020 near 264, with a dashed "
            "green take-profit line at 269.15 and a dashed red stop line at 261.23. The "
            "navy price line rises across two bars to the take-profit, where a copper cross "
            "marks the booked exit at 269.15. The remaining eighteen bars of the holding "
            "window are drawn as a faint dotted grey line that falls below the stop level "
            "in early May, recovers, and ends near 275 - none of it part of the trade, "
            "though a position still open would have been stopped out on the way."
        ),
        "lower": (
            "One SPY trade entered at the close of 25 February 2020 near 286, with a dashed "
            "green take-profit line at 291.44 and a dashed red stop line at 282.86. The navy "
            "price line falls across two bars through the stop, where a copper cross marks "
            "the booked exit at the barrier price. The rest of the holding window is a faint "
            "dotted grey line collapsing to about 205 by late March, a twenty-eight percent "
            "decline that the label does not see because the position closed on the second bar."
        ),
        "time": (
            "One SPY trade entered at the close of 1 June 2017 near 211, with a dashed green "
            "take-profit line at 215.25 well above the path and a dashed red stop line at "
            "208.92 well below it. The navy price line wanders between 210 and 213.2 for the "
            "whole twenty-bar window without touching either barrier, and a copper cross "
            "marks the exit at the final bar, where the vertical dotted time barrier sits. "
            "The closest approach is to the stop, roughly a point away near the end."
        ),
    }

    # 绘制示例
    for barrier_type, idx in examples[:3]:  # 最多绘制 3 个例子
        if idx < len(tb_with_price):
            fig = plot_triple_barrier_example(
                tb_with_price,
                idx,
                config,
                f"SPY triple-barrier trade closed by the {barrier_type} barrier",
            )
            show_plotly_with_alt(fig, alt=alts[barrier_type])

# %% [markdown]
# <a id="atr-based-barriers"></a>
#
# ### 基于 ATR 的障碍
#
# 按波动率调整的障碍可适应市场环境：
# - 低波动率 → 缩窄障碍，捕捉较小的波幅。
# - 高波动率 → 放宽障碍，避免频繁被来回震荡扫出场。

# %%
# 计算平均真实波幅（ATR），换算为相对价格的百分比障碍
atr_period = 14
atr_tp_multiple = 1.0  # 止盈为 1 倍 ATR
atr_sl_multiple = 0.5  # 止损为 0.5 倍 ATR（不对称设置，止损更紧）

spy_atr = (
    spy.with_columns(
        pl.max_horizontal(
            pl.col("high") - pl.col("low"),
            (pl.col("high") - pl.col("close").shift(1)).abs(),
            (pl.col("low") - pl.col("close").shift(1)).abs(),
        ).alias("true_range")
    )
    .with_columns(pl.col("true_range").rolling_mean(atr_period).alias("atr_dollar"))
    .with_columns(
        # 将障碍表示为入场价格的比例，以匹配使用收益率的引擎
        (atr_tp_multiple * pl.col("atr_dollar") / pl.col("close")).alias("upper_barrier_pct"),
        (atr_sl_multiple * pl.col("atr_dollar") / pl.col("close")).alias("lower_barrier_pct"),
    )
    .drop_nulls()
)

# %%
# 调用 triple_barrier_labels，逐行传入动态百分比障碍
atr_config = LabelingConfig.triple_barrier(
    upper_barrier="upper_barrier_pct",
    lower_barrier="lower_barrier_pct",
    max_holding_period=20,
    side=1,
)
labels_atr = triple_barrier_labels(
    spy_atr,
    config=atr_config,
    price_col="close",
    timestamp_col="timestamp",
)

# 显示文字：基于 ATR 的三重障碍标签：
print("ATR Triple-Barrier Labels:")
# 显示文字：ATR 周期：`{atr_period}`，止盈 `{atr_tp_multiple}` 倍 ATR，止损 `{atr_sl_multiple}` 倍 ATR
print(f"  ATR period: {atr_period}, TP: {atr_tp_multiple}x ATR, SL: {atr_sl_multiple}x ATR")
# 显示文字：标签分布：
print("Label Distribution:")
display(labels_atr.group_by("label").len().sort("label"))

if "barrier_hit" in labels_atr.columns:
    # 显示文字：触及障碍类型的分布：
    print("Barrier Hit Distribution:")
    display(labels_atr.group_by("barrier_hit").len().sort("barrier_hit"))

# 显示文字：ATR 占收盘价的百分比：
print("ATR as % of Close:")
display(spy_atr["upper_barrier_pct"].describe())

# %% [markdown]
# <a id="sample-weights-from-uniqueness"></a>
#
# ### 按独特性计算样本权重
#
# 重叠标签会机械地产生依赖，并存标签多的时段就会主导训练损失。按独特性加权，可避免这些时段在模型中占据压倒性权重。De Prado 提出了**基于独特性的样本权重**：越独特、与其他标签重叠越少的样本，权重越高。

# %%
if "sample_weight" in labels_tb.columns:
    # 显示文字：样本权重统计量：
    print("Sample Weight Statistics:")
    display(labels_tb["sample_weight"].describe())

    fig = px.histogram(
        labels_tb.filter(pl.col("sample_weight").is_not_null()).to_pandas(),
        x="sample_weight",
        nbins=50,
        title="Uniqueness-based sample weights, SPY triple-barrier labels",
    )
    # 显示文字：样本权重
    fig.update_layout(height=350, xaxis_title="Sample weight", yaxis_title="Count")
    # 显示文字：SPY 三重障碍标签按独特性计算的样本权重直方图，呈右偏。权重经过归一化，平均值为一。大部分落在 0 至 1.5 之间，众数接近 0.4，细长的右尾伸到 4 以上。因此，少数几乎没有重叠的标签，其权重是标签拥挤时段样本的好几倍。
    show_plotly_with_alt(
        fig,
        alt=(
            "A right-skewed histogram of uniqueness-based sample weights for the SPY "
            "triple-barrier labels. The weights are normalised to average one. The bulk "
            "sits between zero and one and a half with a mode near 0.4, and a long thin "
            "tail runs out past four. A minority of near-isolated labels therefore carry "
            "several times the weight of a label drawn from a crowded stretch."
        ),
    )

# %% [markdown]
# <a id="rich-triple-barrier-output"></a>
#
# ### 三重障碍的丰富输出
#
# 与简单的前瞻收益率标签不同，三重障碍输出包含**完整的交易结果**。这对最大有利/不利变动分析（笔记本 04）和仓位确定（第 20 章）很重要。

# %%
# 展示 triple_barrier_labels 生成的所有输出列
output_cols = [
    c for c in labels_tb.columns if c.startswith("label") or c in ("barrier_hit", "sample_weight")
]
# 显示文字：三重障碍输出列：
print("Triple-Barrier Output Columns:")
for col in output_cols:
    dtype = labels_tb[col].dtype
    print(f"  {col:<20} {str(dtype):<12} - {labels_tb[col].drop_nulls().head(1).to_list()}")

# %%
# 汇总表：按障碍类型列出平均收益率和持有期中位数
barrier_summary = (
    labels_tb.filter(pl.col("barrier_hit").is_not_null())
    .group_by("barrier_hit")
    .agg(
        count=pl.len(),
        mean_return=pl.col("label_return").mean(),
        median_bars=pl.col("label_bars").median(),
    )
    .sort("barrier_hit")
)
# 显示文字：按障碍类型统计的交易结果：
print("Trade Outcomes by Barrier Type:")
display(barrier_summary)

# %%
fig = px.histogram(
    labels_tb.filter(pl.col("label_return").is_not_null()).to_pandas(),
    x="label_return",
    color="barrier_hit",
    nbins=50,
    barmode="overlay",
    opacity=0.7,
    title="Booked label return by barrier type, SPY",
)
# 显示文字：标签记账收益率
fig.update_layout(height=350, xaxis_title="Booked label return", yaxis_title="Count")
# 显示文字：SPY 每笔三重障碍交易的标签记账收益率直方图，按触发平仓的障碍着色。几乎所有质量都集中在两道窄峰：约 1,250 笔触及下障碍的交易恰记为 −1%，约 1,100 笔触及上障碍的交易恰记为 +2%。中间几乎为空，只有约 160 笔触及时间障碍的交易零星分布在 +1% 附近。两道障碍之外都没有观测。
show_plotly_with_alt(
    fig,
    alt=(
        "A histogram of the booked label return for every SPY triple-barrier trade, "
        "coloured by which barrier closed it. Almost all the mass is two narrow spikes: "
        "about 1,250 lower-barrier trades at exactly minus one percent and about 1,100 "
        "upper-barrier trades at exactly plus two percent. Between them the axis is empty "
        "apart from a sliver of roughly 160 time-barrier trades scattered near plus one "
        "percent. Nothing lies beyond either barrier."
    ),
)

# %% [markdown]
# 两道尖峰恰在障碍上，因为只看收盘价触发的测试按障碍价记账，并不按真正越过障碍的收盘价记账。这项假设的影响可以测量：下面将各交易的记账价格与实际触发退出的收盘价比较。

# %% tags=["results"]
_triggered = (
    labels_tb.filter(pl.col("barrier_hit").is_in(["upper", "lower"]))
    .join(
        spy.select(pl.col("timestamp").alias("label_time"), pl.col("close").alias("exit_close")),
        on="label_time",
        how="left",
    )
    .with_columns(realized=(pl.col("exit_close") / pl.col("close") - 1))
)
# 显示文字：按障碍价记账与按触发退出的收盘价实现的收益：
print("Booked at the barrier vs realized at the close that crossed it:")
for hit in ("upper", "lower"):
    part = _triggered.filter(pl.col("barrier_hit") == hit)
    # 显示文字：`{hit:<6}`，笔数 n=`{len(part):>5}`，记账 `{part['label_return'].mean():+.4f}`，实际 `{part['realized'].mean():+.4f}`，差额 `{(part['realized'] - part['label_return']).mean():+.4f}`
    print(
        f"  {hit:<6} n={len(part):>5}  booked {part['label_return'].mean():+.4f}"
        f"   realized {part['realized'].mean():+.4f}"
        f"   gap {(part['realized'] - part['label_return']).mean():+.4f}"
    )
# 显示文字：所有触及价格障碍的退出：记账 `{_triggered['label_return'].mean():+.4f}`，实际 `{_triggered['realized'].mean():+.4f}`
print(
    f"  all barrier exits: booked {_triggered['label_return'].mean():+.4f}"
    f"   realized {_triggered['realized'].mean():+.4f}"
)

# %% [markdown]
# 按障碍价记账，上下两侧都会产生偏差，而且下障碍一侧的差额更大。触及上障碍时，触发退出的收盘价已高于止盈价，按止盈价记账就少计了部分收益。触及下障碍时，触发退出的收盘价已远低于止损价，按止损价记账就少计了部分损失。对所有触及价格障碍的退出事件取平均，标签收益高于按触发收盘价计算的收益。两侧的偏差大小不对称，无法抵消。
#
# 这项比较只说明，对于同一组退出事件，按障碍价和按触发收盘价记账会产生多大差异。它**没有**衡量采用 OHLC 检测的效果。提供 `high_col`、`low_col` 和 `open_col` 后，除了各笔交易的记账价格，触发退出的行情柱和触及的障碍也可能改变。在这种设置下，如果价格在一根行情柱内触及障碍且没有跳空越过障碍，仍按障碍价执行。要量化这一设置的影响，必须用它再生成一组标签作对照，仅给本轮退出事件重新定价无法得出结果。

# %% [markdown]
# <a id="sequential-bootstrap"></a>
#
# ### 序贯自助抽样
#
# 重叠标签会产生样本依赖。**序贯自助抽样**（De Prado，AFML 第 4 章）依据标签独特性生成自助抽样索引，优先抽取与其他样本同时重叠较少的标签。

# %%
# 提取标签生命周期对应的索引范围，用于计算独特性
tb_valid = labels_tb.filter(pl.col("label_bars").is_not_null()).with_row_index("idx")

starts = tb_valid["idx"].to_numpy().astype(np.int64)
ends = (starts + tb_valid["label_bars"].to_numpy().astype(np.int64)).clip(max=len(tb_valid) - 1)

# 根据索引计算独特性
uniqueness = calculate_label_uniqueness(starts, ends, n_bars=len(tb_valid))

# 显示文字：标签独特性：均值 `{uniqueness.mean():.3f}`，标准差 `{uniqueness.std():.3f}`
print(f"Label Uniqueness: mean={uniqueness.mean():.3f}, std={uniqueness.std():.3f}")
print(f"  Range: [{uniqueness.min():.3f}, {uniqueness.max():.3f}]")

# %%
# 序贯自助抽样与普通随机抽样比较
n_draws = min(len(starts), 500)
seq_indices = sequential_bootstrap(starts, ends, n_draws=n_draws, random_state=SEED)
naive_indices = np.random.default_rng(SEED).choice(len(starts), size=n_draws, replace=True)

# 比较抽中样本的独特性
seq_uniqueness = uniqueness[seq_indices]
naive_uniqueness = uniqueness[naive_indices]

# 显示文字：自助抽样对比：
print("Bootstrap Comparison:")
# 显示文字：序贯抽样的平均独特性：`{seq_uniqueness.mean():.3f}`
print(f"  Sequential mean uniqueness: {seq_uniqueness.mean():.3f}")
# 显示文字：普通抽样的平均独特性：`{naive_uniqueness.mean():.3f}`
print(f"  Naive mean uniqueness:      {naive_uniqueness.mean():.3f}")
print(f"  Improvement:                {(seq_uniqueness.mean() / naive_uniqueness.mean() - 1):.1%}")

# %% [markdown]
# 在同一坐标轴、同一分箱上叠加。并排子图会各自缩放，让两组几乎相同的分布看起来好像存在值得报告的差异。

# %%
bins = dict(start=0.0, end=float(uniqueness.max()), size=float(uniqueness.max()) / 30)
fig = go.Figure()
fig.add_trace(
    go.Histogram(
        x=naive_uniqueness,
        xbins=bins,
        name="Naive",
        marker_color=COLORS["neutral"],
        opacity=0.6,
    )
)
fig.add_trace(
    go.Histogram(
        x=seq_uniqueness,
        xbins=bins,
        name="Sequential",
        marker_color=COLORS["amber"],
        opacity=0.6,
    )
)
for values, color in ((naive_uniqueness, COLORS["neutral"]), (seq_uniqueness, COLORS["amber"])):
    fig.add_vline(x=float(values.mean()), line_dash="dash", line_color=color, line_width=1.5)
# 显示文字：`{n_draws}` 次抽样的独特性：普通抽样与序贯自助抽样
# 显示文字：所抽标签的平均独特性
fig.update_layout(
    height=320,
    barmode="overlay",
    title=f"Uniqueness of {n_draws} draws, naive vs sequential bootstrap",
    xaxis_title="Average uniqueness of the drawn label",
    yaxis_title="Count",
)
# 显示文字：同一坐标轴上叠加两张直方图：蓝灰色为普通随机抽样，琥珀色为序贯自助抽样，分别显示所抽标签的平均独特性，并用垂直虚线标出各自均值。两者都右偏，范围约 0.04 至 0.52，众数约 0.09，几乎处处重叠。低于 0.15 的密集段普通抽样的柱较高，自约 0.25 起序贯抽样的柱较高。两条均值线都落在 0.15 到 0.20 之间，间距远小于任一分布本身的离散幅度。
show_plotly_with_alt(
    fig,
    alt=(
        "Two overlaid histograms on one axis of the average uniqueness of the labels "
        "drawn by naive random sampling in slate and by sequential bootstrap in amber, "
        "with a dashed vertical line at each mean. Both are right-skewed over the same "
        "range from about 0.04 to 0.52 with a mode near 0.09, and they overlap almost "
        "everywhere. The naive histogram stands above the sequential one through the "
        "crowded low end below 0.15, and the sequential one is the taller of the two from "
        "about 0.25 outward. The two mean lines sit close together between 0.15 and 0.20, "
        "a separation far smaller than the spread of either distribution."
    ),
)

# %% [markdown]
# 两张直方图形状几乎一致，均值具体相差多少可查看上方打印的结果。偏移真实但很小：序贯抽样只会偏向较少重叠的标签，并不保证一定选到它们。它无法凭空制造原采样方案从未产生过的独立观测。用横跨许多行情柱的窗口给每根行情柱贴标签，本来就会重叠；下节测量剩下的有效观测量。

# %% [markdown]
# <a id="effective-sample-size"></a>
#
# ### 有效样本量
#
# 书中本节定义 $N_{\text{eff}} = \sum_{t,a} w_{t,a}$，并指出对每根行情柱都采样的固定期限标签，$N_{\text{eff}} \approx N / H$。
#
# 这只是近似关系。下面直接逐个计算标签的平均独特性 $w_{t,a}$，从而*测出* $N_{\text{eff}}$，再与快捷估计 $N/H$ 比较。计算按证券分别进行，因为并存度沿时间轴累积，而非横跨整个截面。单资产 SPY 和完整面板的结果都会列出，分别回答*一条*序列和*整个面板*各含多少独立观测。

# %% [markdown]
# 独特性只取决于标签在索引上的覆盖关系，与价格无关：标签 $i$ 在行情柱 $[i, i+H]$ 期间有效，$w_i$ 是在整个区间对 $1/c(u)$ 取平均。并存度按证券分别计算，因为两个不同 ETF 的标签不会产生该权重所衡量的同一时间序列重叠。因此面板数值是各证券结果之和，不能把堆叠后的数据帧当作一条序列一次算完。

# %%
N_nominal = len(etf_with_fwd)
n_symbols = etf_with_fwd["symbol"].n_unique()

# 对每根行情柱都采样的固定期限标签，独特性约为 1/H，因此 N_eff ≈ N/H。这是书中引用的近似值，保留它用于与实测比较。
N_eff_approx = N_nominal / HORIZON


def measure_n_eff(n_labels: int, h: int) -> tuple[float, float]:
    # 中文说明
    # 对 n_labels 个连续的 H 根行情柱标签，返回（平均独特性的均值，N_eff）。
    """Return (mean average-uniqueness, N_eff) for n_labels contiguous H-bar labels."""
    starts = np.arange(n_labels)
    w = calculate_label_uniqueness(starts, starts + h, n_bars=n_labels + h)
    return float(w.mean()), float(w.sum())


# 单资产：SPY。这是只研究一条时间序列时应引用的数字。
spy_labels = etf_with_fwd.filter(pl.col("symbol") == "SPY").height
spy_mean_u, spy_n_eff = measure_n_eff(spy_labels, HORIZON)

# 完整面板：对各证券的 N_eff 求和，各证券序列长短可能不同。
panel_n_eff = 0.0
for (_sym,), grp in etf_with_fwd.group_by("symbol"):
    if grp.height > HORIZON:
        panel_n_eff += measure_n_eff(grp.height, HORIZON)[1]

panel_mean_u = panel_n_eff / N_nominal
se_inflation = np.sqrt(N_nominal / panel_n_eff)

# 显示文字：固定期限 ETF 标签（H=`{HORIZON}`）：
print(f"Fixed-horizon ETF labels (H={HORIZON}):")
print(f"  Symbols:              {n_symbols}")
# 显示文字：面板名义样本数 N：`{N_nominal:,}`
print(f"  Nominal N (panel):    {N_nominal:,}")
print()
# 显示文字：SPY 标签数：`{spy_labels:,}`
print(f"  SPY: labels           {spy_labels:,}")
# 显示文字：平均独特性：`{spy_mean_u:.4f}`（≈ 1/(H+1) = `{1 / (HORIZON + 1):.4f}`）
print(f"       avg uniqueness   {spy_mean_u:.4f}   (≈ 1/(H+1) = {1 / (HORIZON + 1):.4f})")
print(f"       N_eff (measured) {spy_n_eff:,.0f}")
print()
# 显示文字：面板平均独特性：`{panel_mean_u:.4f}`
print(f"  Panel: avg uniqueness {panel_mean_u:.4f}")
print(f"         N_eff measured {panel_n_eff:,.0f}")
# 显示文字：N_eff ≈ N/H：`{N_eff_approx:,.0f}`（快捷估算，与实测相差 `{100 * (N_eff_approx / panel_n_eff - 1):.1f}`%）
print(
    f"         N_eff ≈ N/H    {N_eff_approx:,.0f}   (the shortcut, off by "
    f"{100 * (N_eff_approx / panel_n_eff - 1):.1f}%)"
)
# 显示文字：标准误膨胀倍数：√(N/N_eff) = `{se_inflation:.2f}` 倍（按 N 计算的置信区间窄了这么多）
print(
    f"  SE inflation:         √(N/N_eff) = {se_inflation:.2f}× "
    f"(confidence intervals based on N are this much too narrow)"
)
print()
# 显示文字：注意：一个标签若包含两个端点，就跨越 H+1 根行情柱，因此在最大程度重叠时，
print("  Note: a label spans H+1 bars inclusive of both endpoints, so maximal")
# 显示文字：独特性权重 w = 1/(H+1) = `{1 / (HORIZON + 1):.4f}`，而不是 1/H = `{1 / HORIZON:.4f}`。
print(f"  overlap gives w = 1/(H+1) = {1 / (HORIZON + 1):.4f}, not 1/H = {1 / HORIZON:.4f}.")
# 显示文字：因此实测 N_eff 略低于快捷近似 N/H。
print("  That is why the measured N_eff sits slightly below the N/H shortcut.")

# %% [markdown]
# <a id="trend-scanning-labels"></a>
#
# ## 趋势扫描标签
#
# De Prado 的自适应方法用 t 统计量识别趋势：向前扫描多个长度不同的窗口，选出统计显著性最高的一个。

# %%
labels_trend = trend_scanning_labels(
    spy,
    min_window=5,  # 最短 5 天
    max_window=20,  # 最长 20 天
    step=1,  # 检查每种窗口长度
    price_col="close",
)

# 显示文字：趋势扫描标签：
print("Trend Scanning Labels:")
# 显示文字：标签分布：
print("Label Distribution:")
display(labels_trend.group_by("label").len().sort("label"))

if "t_value" in labels_trend.columns:
    # 显示文字：t 值统计量：
    print("T-Value Statistics:")
    display(labels_trend["t_value"].describe())

# %% [markdown]
# <a id="what-the-trend-scanning-t-statistic-measures"></a>
#
# ### 趋势扫描的 t 统计量衡量什么
#
# 对于每根行情柱，方法在五至二十根行情柱的每一种窗口中，将**价格水平**对时间索引回归，再保留 t 统计量绝对值最大的窗口。两个不同的机制会放大这个数字，其中只有一个属于多重比较问题：
#
# 1. **筛选。** 报告的是十六个候选 t 值中的最大值，而非只抽取一次的结果。
# 2. **依赖。** 价格接近随机游走，因此对价格水平回归的残差具有强自相关。普通最小二乘标准误假设不存在这种相关，所以得出的标准误过小。
#
# 通常的做法针对第一点，将显著性门槛收紧到 $\alpha/k$。下方单元先应用这一修正，再对一条没有任何趋势结构的价格路径运行完全相同的扫描，检验多重比较是否才是真正的限制因素。

# %%
if "optimal_window" in labels_trend.columns:
    horizon_col = "optimal_window"
elif "best_window" in labels_trend.columns:
    horizon_col = "best_window"
else:
    horizon_col = None

N_CANDIDATES = 20 - 5 + 1  # 候选窗口数为 max_window - min_window + 1
ALPHA = 0.05
bonferroni_crit = sp_stats.norm.ppf(1 - ALPHA / (2 * N_CANDIDATES))

# %% [markdown]
# 用来比较 t 统计量的原假设是“没有趋势”。不假定零分布的形状，直接构造它：从 SPY 的日对数收益率中减去样本均值，再随机打乱剩余值。这样保留了 SPY 本身的收益离散程度和分布形状，去掉了漂移和时间顺序，所以任何窗口都没有内在趋势可供发现。去均值很重要，仅仅打乱仍会保留整个十年的累计涨幅，在各窗口中留下真实的斜率。扫描在这条路径上报告的结果，就是本来没有趋势时该方法也会给出的结果。

# %%
_log_returns = np.diff(np.log(spy["close"].to_numpy()))
_driftless = np.random.default_rng(SEED).permutation(_log_returns - _log_returns.mean())
_shuffled = np.log(spy["close"][0]) + np.concatenate([[0.0], np.cumsum(_driftless)])
spy_permuted = spy.with_columns(pl.Series("close", np.exp(_shuffled)))

labels_permuted = trend_scanning_labels(
    spy_permuted,
    min_window=5,
    max_window=20,
    step=1,
    price_col="close",
)

raw_t = labels_trend["t_value"].drop_nulls()
null_t = labels_permuted["t_value"].drop_nulls()

# %%
if horizon_col is not None:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Selected window", "|t|: SPY vs driftless"],
    )

    selected_horizons = labels_trend[horizon_col].drop_nulls().cast(pl.Int32, strict=False)
    fig.add_trace(
        go.Histogram(
            x=selected_horizons.to_numpy(),
            xbins=dict(start=4.5, end=20.5, size=1),
            name="Selected window",
            marker_color=COLORS["blue"],
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    T_AXIS_MAX = 45  # 少数几乎完美拟合的点远超图示范围，已在坐标轴上注明
    t_bins = dict(start=0, end=T_AXIS_MAX, size=1)
    n_clipped = int((raw_t.abs() > T_AXIS_MAX).sum() + (null_t.abs() > T_AXIS_MAX).sum())
    fig.add_trace(
        go.Histogram(
            x=raw_t.abs().to_numpy(),
            xbins=t_bins,
            name="SPY",
            marker_color=COLORS["blue"],
            opacity=0.6,
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Histogram(
            x=null_t.abs().to_numpy(),
            xbins=t_bins,
            name="Driftless path",
            marker_color=COLORS["amber"],
            opacity=0.6,
        ),
        row=1,
        col=2,
    )
    fig.add_vline(
        x=1.96,
        line_dash="dash",
        line_color=COLORS["negative"],
        annotation_text="t=1.96",
        annotation_position="bottom right",
        row=1,
        col=2,
    )

    # 显示文字：窗口长度（行情柱数）
    fig.update_xaxes(title_text="Window (bars)", row=1, col=1)
    # 显示文字：所选窗口的 |t|（有 `{n_clipped}` 个值超过 `{T_AXIS_MAX}`，未显示）
    fig.update_xaxes(
        title_text=f"|t| of the selected window ({n_clipped} beyond {T_AXIS_MAX} not shown)",
        row=1,
        col=2,
    )
    fig.update_yaxes(title_text="Count", row=1, col=1)
    fig.update_yaxes(title_text="Count", row=1, col=2)
    # 显示文字：趋势扫描：选中的窗口，以及与无漂移路径比较的 |t|
    fig.update_layout(
        height=360,
        barmode="overlay",
        font=dict(size=12),
        title_text="Trend scanning: selected window, and |t| against a driftless path",
    )
    # 显示文字：两幅子图。左图显示扫描为每根 SPY 行情柱选择的窗口长度分布，范围为五至二十。六至十九的频数近乎持平，五略高，而最大的候选窗口二十对应远高于其他柱的尖峰。右图叠加两组候选窗口被选中时的绝对 t 统计量：藏青色为 SPY，琥珀色为打乱其去均值收益所构造的无漂移随机游走。两种分布几乎重合：都从横轴左端急升，在五至七之间达到峰值，右尾延伸到二十以上。红色虚线临界值在横轴左端，线左边几乎没有观测。无漂移路径有一个点超出绘制范围，已在横轴标注。
    show_plotly_with_alt(
        fig,
        alt=(
            "Two panels. The left panel is a histogram of the window length the scan "
            "selects for each SPY bar, from five to twenty. The bars are near-level across "
            "the windows from six to nineteen, a little taller at five, and dwarfed by a "
            "single dominant spike at twenty, the longest window offered. "
            "The right panel overlays the absolute t-statistic of the selected window for "
            "SPY in navy and for a driftless random walk built from SPY's own demeaned "
            "returns in amber. The two distributions sit almost on top of each other: both "
            "climb steeply from the left edge of the axis, peak between five and seven, "
            "and trail off past twenty. The dashed red critical-value line stands at that "
            "left edge with almost no mass to its left. A single observation from the "
            "driftless path falls beyond the plotted range and is noted on the axis."
        ),
    )

# %% tags=["results"]
raw_significant = int((raw_t.abs() > 1.96).sum())
corrected_significant = int((raw_t.abs() > bonferroni_crit).sum())
null_significant = int((null_t.abs() > 1.96).sum())
at_max_window = int((selected_horizons == 20).sum())

# 显示文字：每根行情柱扫描的候选窗口数：`{N_CANDIDATES}`
print(f"Candidate windows scanned per bar:   {N_CANDIDATES}")
# 显示文字：Bonferroni 临界值：`{bonferroni_crit:.2f}`（未校正时为 1.96）
print(f"Bonferroni critical value:           {bonferroni_crit:.2f} (vs 1.96 uncorrected)")
# 显示文字：选中最长窗口：`{at_max_window:,}` / `{len(selected_horizons):,}`（`{at_max_window / len(selected_horizons):.1%}`）
print(
    f"  longest window selected:           {at_max_window:,} / {len(selected_horizons):,}"
    f" ({at_max_window / len(selected_horizons):.1%})"
)
print()
# 显示文字：SPY，按未校正的 5% 水平显著：`{raw_significant:,}` / `{len(raw_t):,}`（`{raw_significant / len(raw_t):.1%}`）
print(
    f"SPY, significant at 5% raw:          {raw_significant:,} / {len(raw_t):,}"
    f" ({raw_significant / len(raw_t):.1%})"
)
# 显示文字：SPY，Bonferroni 校正后显著：`{corrected_significant:,}` / `{len(raw_t):,}`（`{corrected_significant / len(raw_t):.1%}`）
print(
    f"SPY, significant after Bonferroni:   {corrected_significant:,} / {len(raw_t):,}"
    f" ({corrected_significant / len(raw_t):.1%})"
)
# 显示文字：无漂移路径，在 5% 水平显著：`{null_significant:,}` / `{len(null_t):,}`（`{null_significant / len(null_t):.1%}`）← 对这样的原假设，5% 水平的检验应仅拒绝 5%
print(
    f"Driftless path, significant at 5%:   {null_significant:,} / {len(null_t):,}"
    f" ({null_significant / len(null_t):.1%})   <- a 5% test should reject 5% here"
)
print()
# 显示文字：SPY 的 |t| 中位数：`{float(raw_t.abs().median()):.2f}`
print(f"Median |t|, SPY:                     {float(raw_t.abs().median()):.2f}")
# 显示文字：无漂移路径的 |t| 中位数：`{float(null_t.abs().median()):.2f}`
print(f"Median |t|, driftless path:          {float(null_t.abs().median()):.2f}")

# %% [markdown]
# 无漂移路径按构造不含任何趋势，但扫描仍将几乎每根行情柱都判为显著。其拒绝率与 SPY 几乎无法区分，绝对 t 统计量的中位数大小相同，连尾部分布也相吻合。一个检验在本应接受的原假设下如此频繁地拒绝，所衡量的就不是有没有趋势，而是价格水平回归的残差具有自相关；无论价格如何运动，这种自相关都存在。
#
# 相比之下，Bonferroni 校正只使拒绝率变动了几个百分点。它确实完成了自己的任务，因为报告的 t 的确是十六个候选中的最大值，但核心问题并不在这里。从所选窗口分布也可见同样的现象：扫描选中最长窗口的频率远高于任何其他窗口，因为只要存在任一方向的漂移，更长窗口就能带来更多观测、给出更大的 t 值。因此十六个候选既不独立，也不具可交换性。
#
# 趋势扫描仍能产生可用的标签：拟合斜率的**正负号**描述了该段路径，这正是 `label` 所记录的。无论校正前后，都不能将随附的 t 统计量径直解释为显著性。真要使用，应与上面那样的置换零分布作校准，而不是套用 Student t 分布表。

# %% [markdown]
# <a id="meta-labeling"></a>
#
# ## 元标签
#
# **元标签**把信号的方向与仓位决策分开：
#
# 1. 主模型生成方向信号（+1 做多，-1 做空）。
# 2. 用三重障碍标签判断各信号是否获利。
# 3. 第二个模型（元模型）学习*何时行动*以及*下多少仓位*。
#
# 这样将任务拆开：主模型负责*方向*，元模型负责*信心程度*。下面在 SPY 上演示构造方式。本书各案例本身没有采用元标签：每个案例只用一种标签期限训练一个模型，再由配置器决定仓位。但只要已有方向模型，这个做法就可以直接迁移。

# %%
# 简单主信号：当 20 天动量为正时买入
spy_meta = spy.with_columns(
    signal=pl.when(pl.col("close") > pl.col("close").shift(20)).then(1).otherwise(-1),
    fwd_return=(pl.col("close").shift(-HORIZON) / pl.col("close") - 1),
).drop_nulls()

# 生成元标签：该信号是否获利？
spy_meta = meta_labels(spy_meta, signal_col="signal", return_col="fwd_return")

# 显示文字：元标签分布：
print("Meta-Label Distribution:")
display(spy_meta.group_by("meta_label").len().sort("meta_label"))

# %% [markdown]
# 元标签法的后半步，是将元模型输出的概率映射为仓位。`compute_bet_size` 提供三种映射；下图在整个概率区间绘出映射函数本身，这也是对任何模型都适用的部分。

# %%
BET_SCALE = 5.0
prob_grid = pl.DataFrame({"p": np.linspace(0.0, 1.0, 201)})
curves = prob_grid.with_columns(
    linear=compute_bet_size("p", method="linear"),
    sigmoid=compute_bet_size("p", method="sigmoid", scale=BET_SCALE),
    discrete=compute_bet_size("p", method="discrete", threshold=0.5),
)

fig = go.Figure()
for name, color, dash in (
    ("linear", COLORS["neutral"], "dot"),
    ("sigmoid", COLORS["blue"], "solid"),
    ("discrete", COLORS["amber"], "solid"),
):
    fig.add_trace(
        go.Scatter(
            x=curves["p"].to_numpy(),
            y=curves[name].to_numpy(),
            mode="lines",
            name=name,
            line=dict(color=color, width=2, dash=dash),
        )
    )
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], line_width=0.8)
# 显示文字：仓位与元模型概率的关系（S 形函数尺度 `{BET_SCALE:g}`）
# 显示文字：元模型估计的成功概率
# 显示文字：仓位大小
fig.update_layout(
    height=360,
    title=f"Bet size against meta-model probability (sigmoid scale {BET_SCALE:g})",
    xaxis_title="Meta-model probability of success",
    yaxis_title="Bet size",
)
# 显示文字：三条曲线将横轴上从零到一的元模型概率映射到纵轴上的仓位。蓝灰色点线是线性映射，从负一延伸至正一，在概率 0.5 处穿过零。藏青色 S 形函数尺度为五，穿过相同的中点，在中段比直线更陡、两端更平，端点没有达到线性映射的完整范围。琥珀色离散映射是一条阶梯线，概率低于 0.5 时仓位为零，高于该值时跃升为一。
show_plotly_with_alt(
    fig,
    alt=(
        "Three curves mapping a meta-model probability on the horizontal axis, from zero "
        "to one, to a bet size on the vertical axis. The dotted slate linear mapping is a "
        "straight line from minus one to plus one crossing zero at a probability of 0.5. "
        "The navy sigmoid at scale five is an S through the same crossing point: steeper "
        "than the straight line through the middle and flatter at the ends, where it stops "
        "short of the full range the linear mapping reaches. The amber discrete mapping is "
        "a step that "
        "sits at zero below 0.5 and jumps to one above it."
    ),
)

# %%
spy_meta = spy_meta.with_columns(
    # 用两个置信水平替代训练好的元模型，仅作演示，未经概率校准。
    pseudo_prob=pl.col("meta_label").cast(pl.Float64) * 0.3 + 0.5,
).with_columns(
    bet_size=compute_bet_size("pseudo_prob", method="sigmoid", scale=BET_SCALE),
)

# 显示文字：仓位统计量（S 形函数法）：
print("Bet Size Statistics (sigmoid method):")
display(spy_meta["bet_size"].describe())

# %% [markdown]
# 上面的统计量虽有最小值和最大值，却谈不上有多少离散度，因为代用概率只有两个取值，只会触及曲线上的两个位置。这是占位示例的性质，不是元标签方法的限制：训练后的分类器会输出连续分数，整条曲线都会发挥作用。
#
# 这既是元标签能创造价值的地方，也是它容易误导的地方。用概率定仓位，效果取决于概率是否经过良好校准；以准确率或 AUC 为优化目标的分类器并不会因此自动校准。排对顺序和说准*实际发生频率*是两种不同的能力，只有后者才能用来确定仓位。

# %% [markdown]
# <a id="label-diagnostics"></a>
#
# ## 标签诊断
#
# 下面的函数提供了一个可复用的诊断模板。对任意标签列运行该函数，即可检查分布稳定性和类别平衡。这两项性质决定模型能否学到该标签的规律。


# %%
def label_diagnostics(
    df: pl.DataFrame,
    label_col: str,
    timestamp_col: str = "timestamp",
    title_prefix: str = "",
) -> None:
    # 中文说明
    # 为任意标签列生成诊断图。
    #
    # 支持连续标签（收益率）和离散标签（分类）。
    """
    Generate diagnostic plots for any label column.

    Works with both continuous (returns) and discrete (classification) labels.
    """
    labels = df[label_col].drop_nulls()
    n_unique = labels.n_unique()
    is_discrete = n_unique <= 10  # 启发式判断：不同取值较少时视为离散标签

    if is_discrete:
        # 离散标签诊断
        print(f"\n{'=' * 60}")
        # 显示文字：`{title_prefix}` 离散标签诊断
        print(f"{title_prefix} Discrete Label Diagnostics")
        print(f"{'=' * 60}")
        # 显示文字：不同的取值：`{labels.unique().sort().to_list()}`
        print(f"Unique values: {labels.unique().sort().to_list()}")

        # 统计各值的出现次数时排除空值
        df_non_null = df.drop_nulls(subset=[label_col])
        # 显示文字：各值计数：
        print("Value Counts:")
        display(df_non_null.group_by(label_col).len().sort(label_col))

        counts = df_non_null.group_by(label_col).len().sort(label_col)
        # 显示文字：`{title_prefix}` 各类标签的观测数
        fig = px.bar(
            counts.to_pandas(),
            x=label_col,
            y="len",
            title=f"{title_prefix} label counts by class",
        )
        # 显示文字：`{label_col}` 取值
        fig.update_layout(
            height=300,
            xaxis_title=f"{label_col} value",
            yaxis_title="Count",
            xaxis=dict(type="category"),
        )
        # 显示文字：柱状图显示 `{label_col}` 各取值对应的观测数。各类别及其计数如下
        show_plotly_with_alt(
            fig,
            alt=(
                f"A bar chart of how many observations carry each value of {label_col}. "
                f"The classes and their counts are "
                + ", ".join(
                    f"{v}: {n:,}"
                    for v, n in zip(
                        counts[label_col].to_list(), counts["len"].to_list(), strict=True
                    )
                )
                + "."
            ),
        )

        # 类别平衡随时间的变化
        if timestamp_col in df.columns:
            by_date = (
                df.group_by([timestamp_col, label_col])
                .len()
                .pivot(on=label_col, index=timestamp_col, values="len")
                .sort(timestamp_col)
            )
            # 计算各类占比（即使某日在某一类别没有记录也能正确处理）
            count_cols = [c for c in by_date.columns if c != timestamp_col]
            if count_cols:
                by_date = by_date.with_columns([pl.col(c).fill_null(0) for c in count_cols])
                by_date = by_date.with_columns(
                    pl.sum_horizontal([pl.col(c) for c in count_cols]).alias("_total")
                )
                by_date = by_date.with_columns(
                    [
                        pl.when(pl.col("_total") > 0)
                        .then(pl.col(c) / pl.col("_total"))
                        .otherwise(None)
                        .alias(f"{c}_pct")
                        for c in count_cols
                    ]
                )

            # 绘制各类占比
            fig = go.Figure()
            for col in by_date.columns:
                if col.endswith("_pct"):
                    fig.add_trace(
                        go.Scatter(
                            x=by_date[timestamp_col].to_list(),
                            y=by_date[col].to_numpy(),
                            mode="lines",
                            name=col.replace("_pct", ""),
                        )
                    )
            # 显示文字：`{title_prefix}` 各类别每日占比
            # 显示文字：日期
            fig.update_layout(
                height=300,
                title=f"{title_prefix} class proportions by date",
                xaxis_title="Date",
                yaxis_title="Proportion",
            )
            # 显示文字：每类一条线，显示从 `{by_date[timestamp_col].min()}` 至 `{by_date[timestamp_col].max()}` 每日各观测中 `{label_col}` 取该值的比例。绘制的类别如下
            show_plotly_with_alt(
                fig,
                alt=(
                    f"One line per class showing the share of observations carrying each "
                    f"value of {label_col} on each date, over "
                    f"{by_date[timestamp_col].min()} to {by_date[timestamp_col].max()}. "
                    f"The classes plotted are "
                    + ", ".join(
                        str(c).replace("_pct", "")
                        for c in by_date.columns
                        if str(c).endswith("_pct")
                    )
                    + "."
                ),
            )
    else:
        # 连续标签诊断
        print(f"\n{'=' * 60}")
        # 显示文字：`{title_prefix}` 连续标签诊断
        print(f"{title_prefix} Continuous Label Diagnostics")
        print(f"{'=' * 60}")
        display(labels.describe())

        fig = px.histogram(
            x=labels.to_numpy(),
            nbins=50,
            title=f"{title_prefix} label distribution",
        )
        # 显示文字：标签值
        fig.update_layout(height=300, xaxis_title="Label value", yaxis_title="Count")
        # 显示文字：`{label_col}` 共 `{len(labels):,}` 个观测的直方图。取值从 `{labels.min():.3f}` 到 `{labels.max():.3f}`，中位数为 `{labels.median():.3f}`，标准差为 `{labels.std():.3f}`。绘图区宽度大致相当于 `{(labels.max() - labels.min()) / labels.std():.0f}` 个标准差，大部分观测集中在中位数附近。
        show_plotly_with_alt(
            fig,
            alt=(
                f"A histogram of {len(labels):,} values of {label_col}. The distribution "
                f"runs from {labels.min():.3f} to {labels.max():.3f} with a median of "
                f"{labels.median():.3f} and a standard deviation of {labels.std():.3f}, "
                f"so the plotted range is roughly "
                f"{(labels.max() - labels.min()) / labels.std():.0f} standard deviations "
                f"wide and the mass is concentrated near the median."
            ),
        )

        # 有时间信息时绘制时间序列
        if timestamp_col in df.columns:
            fig = px.line(
                df.select([timestamp_col, label_col]).drop_nulls().to_pandas(),
                x=timestamp_col,
                y=label_col,
                title=f"{title_prefix} label value by date",
            )
            fig.update_layout(height=300, xaxis_title="Date", yaxis_title="Label value")
            # 显示文字：以 `{timestamp_col}` 为横轴绘制 `{label_col}` 的单条曲线，在中位数 `{labels.median():.3f}` 附近波动，范围从 `{labels.min():.3f}` 到 `{labels.max():.3f}`。标签为前瞻收益率，相邻点的窗口大部分重叠，因此曲线比独立抽样所得的序列平滑得多。
            show_plotly_with_alt(
                fig,
                alt=(
                    f"A single line of {label_col} plotted against {timestamp_col}, "
                    f"oscillating around a median of {labels.median():.3f} within a range "
                    f"of {labels.min():.3f} to {labels.max():.3f}. Because the label is a "
                    f"forward return, neighbouring points share most of their window and "
                    f"the line is far smoother than a series of independent draws."
                ),
            )


# 示例：对固定期限标签运行诊断
label_diagnostics(labels_returns, fh_label_col, title_prefix=f"Fixed Horizon ({HORIZON}d)")

# %% [markdown]
# <a id="label-method-comparison"></a>
#
# ## 标签方法比较
#
# 连续目标和离散目标分开作图，使用不同坐标轴，因为它们代表不同的量，放在同一轴上比较会混淆类别。同一幅图内的子图共用坐标轴，所以离散程度的差别来自标签本身，而不是各子图坐标轴范围不同造成的视觉假象。

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=[f"Fixed horizon, {HORIZON}-day", "Triple-barrier, booked return"],
    horizontal_spacing=0.1,
    shared_xaxes=True,
    shared_yaxes=True,
)

fh_values = labels_returns[fh_label_col].drop_nulls().to_numpy()
tb_values = labels_tb["label_return"].drop_nulls().to_numpy()
span = float(max(np.abs(fh_values).max(), np.abs(tb_values).max()))
ret_bins = dict(start=-span, end=span, size=2 * span / 60)

fig.add_trace(
    go.Histogram(
        x=fh_values,
        xbins=ret_bins,
        name="Fixed Horizon",
        marker_color=COLORS["blue"],
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Histogram(
        x=tb_values,
        xbins=ret_bins,
        name="TB Label Return",
        marker_color=COLORS["amber"],
        showlegend=False,
    ),
    row=1,
    col=2,
)

for col in (1, 2):
    # 显示文字：收益率
    fig.update_xaxes(title_text="Return", range=[-span, span], row=1, col=col)
fig.update_yaxes(title_text="Count", row=1, col=1)
# 显示文字：在同一个收益率坐标轴上比较连续目标
fig.update_layout(height=360, title_text="Continuous targets on a shared return axis")
# 显示文字：两张 SPY 标签值的直方图共用收益率横轴，约从负 0.33 到正 0.33。左图为固定期限的 21 天收益率，分布呈宽钟形，中心略高于零，两侧都可见尾部。右图为三重障碍记账收益率，窄峰挤在靠近中央的 −1% 和 +2% 两处；其余少数到时间障碍才退出的结果散布在两者之间，以这个尺度几乎看不见。障碍目标占据的范围只是固定期限目标的一小部分。
show_plotly_with_alt(
    fig,
    alt=(
        "Two histograms of SPY label values on the same return axis running from about "
        "minus 0.33 to plus 0.33. The left panel, fixed-horizon 21-day returns, is a broad "
        "bell centred slightly above zero with visible tails on both sides. The right "
        "panel, the booked triple-barrier return, is two thin spikes crowded together near "
        "the middle at minus one and plus two percent, with the small remainder of "
        "time-barrier exits spread too thinly between them to see at this scale. "
        "The barrier target occupies a small fraction of the range the fixed-horizon "
        "target spans."
    ),
)

# %% [markdown]
# 在相同坐标轴上，障碍标签不再像前瞻收益率的一个变种，其性质清楚显现：概率质量锁在相隔几个百分点的两个取值上，只有到时间障碍才退出的交易保留本身的期末收益率。
#
# 固定期限标签所包含的涨跌幅度信息都被舍弃了，换来的是先触及两道阈值中哪一道的信息。策略确实在这些阈值平仓时，这个取舍合适；模型需要预测变动幅度时，就不合适。

# %%
discrete_sets = [
    ("Fixed horizon binary", labels_binary[binary_label_col], COLORS["blue"]),
    ("Triple barrier", labels_tb["label"], COLORS["amber"]),
    ("ATR barrier", labels_atr["label"], COLORS["copper"]),
]

fig = make_subplots(
    rows=1,
    cols=3,
    subplot_titles=[name for name, _, _ in discrete_sets],
    horizontal_spacing=0.08,
    shared_yaxes=True,
)

for i, (name, series, color) in enumerate(discrete_sets, start=1):
    counts = series.drop_nulls().value_counts().sort(series.name).rename({series.name: "value"})
    fig.add_trace(
        go.Bar(
            x=[str(v) for v in counts["value"].to_list()],
            y=counts["count"].to_numpy(),
            name=name,
            marker_color=color,
            showlegend=False,
        ),
        row=1,
        col=i,
    )
    fig.update_xaxes(title_text="Class", type="category", row=1, col=i)

fig.update_yaxes(title_text="Count", row=1, col=1)
# 显示文字：离散目标，共用计数坐标轴
fig.update_layout(height=360, title_text="Discrete targets, shared count axis")
# 显示文字：三张类别计数柱状图共用纵轴。固定期限二元标签明显偏向一侧：约 780 根行情柱为 −1，约 1,710 根为 +1。三重障碍标签较为平衡，约 1,250 个为 −1、1,100 个为 +1，零类别约 160 个，对应持有至时间障碍的交易。ATR 障碍的两侧同样平衡，数量约为 1,270 和 1,230；零类别几乎看不见，因为按波动率校准的障碍几乎总在持有窗口内被触及。
show_plotly_with_alt(
    fig,
    alt=(
        "Three bar charts of class counts on a shared vertical axis. Fixed-horizon binary "
        "labels are lopsided: about 780 bars at minus one against about 1,710 at plus one. "
        "The triple-barrier labels are close to balanced, roughly 1,250 at minus one and "
        "1,100 at plus one, with a short bar near 160 at zero for trades that reached the "
        "time barrier. The ATR-barrier labels are balanced in the same way, about 1,270 "
        "and 1,230, with the zero class almost invisible because volatility-scaled "
        "barriers are nearly always reached inside the holding window."
    ),
)

# %% [markdown]
# 三类目标对“什么叫一个正收益月份”的定义并不相同。固定期限二元标签承袭了样本漂移：在 SPY 大体上涨的十年中，“上涨”自然更常见。因此即使什么也没学到，只预测多数类的分类器也能取得明显高于一半的准确率。两种障碍标签则都近于平衡，因为止损比止盈更紧，也更常被触及；这种平衡来自障碍的设置，不能证明障碍标签的信息量更高。ATR 版本几乎不会持有至时间障碍，因为按近期波动率设定的两个障碍通常落在价格二十天走过的范围内。

# %% [markdown]
# <a id="choosing-a-method"></a>
#
# ## 如何选择方法
#
# | 策略类型 | 推荐方法 | 原因 |
# |--------------|-------------------|-----------|
# | 因子择时（月度） | 固定期限 | 目标简单、平稳 |
# | 统计套利（日内） | 固定期限二元标签 | 速度重要 |
# | 横截面排名 | **横截面百分位** | 类别占比稳定 |
# | 主动交易 | 三重障碍（ATR） | 与交易机制匹配 |
# | 趋势跟踪 | 趋势扫描，只用斜率的正负号 | 期限自适应，忽略其 t 统计量 |
#
# **应考虑的因素**：
#
# 1. **锚点对齐**：按交易执行时点确定计算标签收益率的锚点。
# 2. **横截面与时间序列**：大多数股票或 ETF 策略需要横截面标签。
# 3. **路径依赖**：若策略包含止损，应使用三重障碍法。
# 4. **行情柱粒度**：在生产环境中，向障碍计算引擎提供 `high_col`、`low_col` 和 `open_col`。仅用收盘价检测时，凡因触及价格障碍而退出的交易，都按相应的障碍价记账。
# 5. **波动率适应性**：使用基于 ATR 的障碍应对变化的市场环境。

# %% [markdown]
# <a id="summary"></a>
#
# ## 小结
#
# <a id="key-takeaways"></a>
#
# ### 要点
#
# 1. **固定期限**适用于简单的回归和分类目标。
# 2. **滚动百分位**阈值会适应近期收益率分布，而该分布受过去一段时间的波动率和漂移共同影响。
# 3. **横截面百分位**按排名划分类别，因而类别占比保持稳定。市场变化体现在各组的收益率分界点上，而分界点的变动很容易被忽略。
# 4. **三重障碍**描述的是一笔交易的结果。交易一旦触及价格障碍，就按相应的障碍价记账，因此大多数交易的标签收益率集中在两个值上。只有少数持有至时间障碍的交易保留期末收益率。在这两种情况下，价格路径的其余信息都会被舍弃。
# 5. **趋势扫描**给出有用的自适应期限和趋势方向。其 t 统计量来自价格水平对时间的回归。即使价格路径满足无趋势的零假设，采用几乎任何常用阈值，检验仍会频繁拒绝该假设。
# 6. **锚点对齐**的选择会改变每一条收益率标签，但在本例中，两种锚点所得收益率之差的均值与零无法区分。
# 7. **标签重叠**使有效样本量大致降至名义样本量除以标签期限。样本加权和序贯自助抽样会降低重叠程度较高的样本的影响，但无法消除重叠。
#
# <a id="production-usage"></a>
#
# ### 生产中的用法
#
# 各案例都在自己的 `02_labels` 笔记本中计算标签。笔记本从该案例的 `config/setup.yaml` 读取标签期限和标签集合，无需在单元格中写死常量。读取标签期限的函数是 `utils.artifact_specs.resolve_label_horizon`。
#
# <a id="references"></a>
#
# ### 参考资料
#
# - Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
#   - 第 3 章：标签（三重障碍、元标签）
#   - 第 4 章：样本权重（独特性）
# - 用实证数据校准障碍的方法见 [`04_maximum_favorable_adverse_excursion`](04_maximum_favorable_adverse_excursion.ipynb)。
