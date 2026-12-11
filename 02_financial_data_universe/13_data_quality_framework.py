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
# <a id="data-quality-framework-validation-anomalies-and-remediation"></a>
#
# # 数据质量框架：验证、异常识别与修复
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 用美国股票日频 OHLCV 数据演示生产数据质量流程的四个支柱：结构验证（OHLC 约束、空值、重复项）、异常识别（异常收益、放量、价格不更新）、分布漂移（PSI）以及数据接入检查（缺口、重复项和公司行为识别）。所有检查都来自 `ml4t.data.validation` 和 `ml4t.data.anomaly` 模块。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - 运行 `OHLCVValidator` 并解读问题报告，包括人为注入错误后的报告。
# - 理解为何在同一阈值下，MAD、Z 分数和 IQR 标记的事件数不同。
# - 计算群体稳定性指数，了解分箱会丢掉哪些信息。
# - 利用同一文件中的拆股和股息列，评估公司行为检测器。
#
# <a id="book-reference"></a>
#
# ## 对应书中章节
# 第 2 章 §2.3（数据质量框架）。后续使用清洗后的面板的笔记本包括 `14_point_in_time_validation`（双时态数据检查）、`15_survivorship_bias_detection` 和 `17_complete_pipeline`。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
# - `ML4T_DATA_PATH` 下已有 Quandl/Wiki 美国股票 Parquet 数据（旧版数据集，止于 2018-03-27）。
# - 加载器 `data.load_us_equities`。
# - 库包 `ml4t.data.validation` 和 `ml4t.data.anomaly`。

# %%
# 中文说明
# 数据质量框架：验证、异常识别与修复。
"""Data Quality Framework: validation, anomaly detection, and remediation."""

import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl
import structlog
from ml4t.data.anomaly import (
    AnomalyManager,
    PriceStalenessDetector,
    ReturnOutlierDetector,
    VolumeSpikeDetector,
)
from ml4t.data.anomaly.config import (
    AnomalyConfig,
    PriceStalenessConfig,
    ReturnOutlierConfig,
    VolumeSpikeConfig,
)
from ml4t.data.validation import OHLCVValidator

from data import load_us_equities
from utils.paths import get_output_dir
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# <a id="quieting-the-library-not-the-interpreter"></a>
#
# ### 降低库的日志噪声，保留解释器警告
#
# 异常识别库和验证库通过 structlog 为每个代码的每个检测器记录一行日志，并绕过标准库的日志系统。如果不处理，下方单元就会大段输出库的调试日志，淹没自己的结果。把 structlog 的过滤级别设为 WARNING 即可，不影响 Python 自身的警告。全局调用 `warnings.filterwarnings("ignore")` 也能使输出安静，但会连同本篇必须看到的警告一起隐藏。比如，绘图调用若丢失替代说明文字会发出警告；在 Papermill 下，这个警告是发现该问题的唯一线索。

# %%
structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))


def _to_date(value: object) -> object:
    # 中文说明
    # 将 Polars 时间戳标量统一为 datetime.date，以便打印。
    """Normalize a polars timestamp scalar to a datetime.date for printing."""
    return value.date() if hasattr(value, "date") else value


# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 声明参数
#
# 所有检测器使用的阈值都集中声明，而不分散写在各次调用中。阅读对应章节之前，有两项尤其值得先了解。
#
# `OUTLIER_THRESHOLD` 原样传给三个检测器，它们分别将这个数乘以三种不同的尺度估计，因此在收益率尺度上得到三个不同的截断界限。第 2 节会实际测量这些界限，明确比较的是什么。
#
# `SYMBOLS` 包含五个大盘股代码，遵循旧版 Wiki/Quandl 数据中的写法，因此使用 FB 而非 META。
#
# `CORPORATE_ACTION_THRESHOLD` 是将隔夜变动视为候选公司行为的收益率门槛。Wiki/Quandl 面板自身就有实际拆股比例和除息金额列，因此第 4 节直接用它们评估阈值，而不只目测标记日期。

# %% tags=["parameters"]
SYMBOLS = ["AAPL", "MSFT", "GOOGL", "NVDA", "FB"]
DEMO_SYMBOL = "AAPL"

# 结构验证。
MAX_RETURN_THRESHOLD = 0.5  # 标记幅度超过此值的单日变动
STALENESS_DAYS_VALIDATOR = 5  # 价格连续相同达到这个次数即标记

# 异常识别。
OUTLIER_THRESHOLD = 3.0  # 乘以各方法尺度估计值的系数
OUTLIER_MIN_SAMPLES = 20
MAD_NORMAL_SCALE = 0.6745  # 标准正态分布的 MAD，用于把 MAD 缩放到类似标准差的单位
VOLUME_WINDOW = 20
VOLUME_THRESHOLD = 3.0
STALENESS_DAYS_DETECTOR = 3

# 分布漂移。
PSI_BINS = 10
PSI_MODERATE = 0.1  # 低于此值，表示无实质变化
PSI_SIGNIFICANT = 0.25  # 高于此值，需要采取行动

# 数据接入检查。
MAX_GAP_DAYS = 5  # 超过任何节假日与周末相连时可能出现的间隔
CORPORATE_ACTION_THRESHOLD = 0.25  # 被视为候选公司行为的隔夜收益率

# %%
OUTPUT_DIR = get_output_dir(2, "quality")

# %% [markdown]
# <a id="load-sample-data"></a>
#
# ## 加载样本数据
#
# 这里使用 2018 年以前的 Wiki/Quandl 美国股票面板。验证工具和异常检测器适用于任何含有 `timestamp / open / high / low / close / volume` 字段的数据框。
#
# 译注：原文此处写作“2018 年以前”，本笔记本的前置条件则注明该数据集截至 2018-03-27。

# %%
wiki_df = load_us_equities()
# 显示文字：已加载美国股票数据：`{len(wiki_df):,}` 行；`{wiki_df['timestamp'].min()}` 至 `{wiki_df['timestamp'].max()}`
print(
    f"US equities loaded: {len(wiki_df):,} rows; "
    f"{wiki_df['timestamp'].min()} to {wiki_df['timestamp'].max()}"
)

datasets = {
    symbol: (
        wiki_df.lazy()
        .filter(pl.col("symbol") == symbol)
        .select(["timestamp", "symbol", "open", "high", "low", "close", "volume"])
        .collect()
    )
    for symbol in SYMBOLS
}
missing = [s for s, df in datasets.items() if df.is_empty()]
if missing:
    raise RuntimeError(f"Symbols missing from Wiki/Quandl dataset: {missing}")

per_symbol_rows = pl.DataFrame(
    {
        "symbol": list(datasets),
        "rows": [len(df) for df in datasets.values()],
        "first": [_to_date(df["timestamp"].min()) for df in datasets.values()],
        "last": [_to_date(df["timestamp"].max()) for df in datasets.values()],
    }
)
per_symbol_rows

# %% [markdown]
# ---
#
# <a id="part-1-ohlc-invariant-validation"></a>
#
# ## 第 1 部分：验证 OHLC 约束
#
# **OHLC 约束**是由四个价格字段的定义决定的关系：
#
# | 约束 | 成立原因 |
# |--------------------|---------------------|
# | 最高价 >= 最低价 | 由定义决定 |
# | 最高价 >= 开盘价、收盘价 | 最高价是最大值 |
# | 最低价 <= 开盘价、收盘价 | 最低价是最小值 |
# | 价格 > 0 | 不应有负价格 |
# | 成交量 >= 0 | 不应有负成交量 |
#
# 出现违规可能是供应商数据错误、传输损坏，也可能是只对某些字段做了调整而遗漏其他字段。

# %%
validator = OHLCVValidator(
    check_nulls=True,
    check_price_consistency=True,
    negative_price_policy="forbid",
    check_negative_volume=True,
    check_duplicate_timestamps=True,
    check_chronological_order=True,
    check_price_staleness=True,
    check_extreme_returns=True,
    max_return_threshold=MAX_RETURN_THRESHOLD,
    staleness_threshold=STALENESS_DAYS_VALIDATOR,
)

validation_summary = pl.DataFrame(
    [
        {
            "symbol": sym,
            "passed": (r := validator.validate(df)).passed,
            "issues": len(r.issues),
            "critical": r.critical_count,
            "errors": r.error_count,
        }
        for sym, df in datasets.items()
    ]
)
validation_summary

# %% [markdown]
# <a id="a-check-that-passes-has-not-been-tested"></a>
#
# ### 检查通过，并不能证明检查有效
#
# 所有股票都通过了验证。干净的面板应当产生这个结果，失效的验证器也可能给出同样的结果。要区分这两种情况，可以让验证器检查已知有错的数据。下面在一只示例股票的数据中注入三个错误，验证器声称能够检出的三类问题各一个，然后核对报告是否检出了全部三个错误。

# %%
clean_df = datasets[DEMO_SYMBOL]
highs = clean_df["high"].to_numpy().copy()
lows = clean_df["low"].to_numpy().copy()
volumes = clean_df["volume"].to_numpy().copy()

FAULT_ROWS = slice(10, 13)
FAULT_VOLUME_ROW = 20
FAULT_NULL_ROW = 30

highs[FAULT_ROWS] = lows[FAULT_ROWS] - 1.0
volumes[FAULT_VOLUME_ROW] = -1000
# 这里需要真正的空值，而非 NumPy NaN。Polars 将 np.nan 存为浮点 NaN，空值检查会跳过它，只有真正的 null 才能检验 OHLCVValidator 的 check_nulls。
close_col = pl.Series("close", clean_df["close"].to_numpy()).scatter(FAULT_NULL_ROW, None)

dirty_df = pl.DataFrame(
    {
        "timestamp": clean_df["timestamp"],
        "symbol": clean_df["symbol"],
        "open": clean_df["open"],
        "high": highs,
        "low": lows,
        "close": close_col,
        "volume": volumes,
    }
)

dirty_result = validator.validate(dirty_df)
# 显示文字：是否通过验证：`{dirty_result.passed}`
print(f"Validation passed: {dirty_result.passed}")
# 显示文字：严重问题：`{dirty_result.critical_count}`，错误：`{dirty_result.error_count}`
print(f"Critical: {dirty_result.critical_count}, Errors: {dirty_result.error_count}")

_checks_fired = {issue.check for issue in dirty_result.issues}
for fault, check in [
    ("high below low", "price_consistency"),
    ("negative volume", "negative_volume"),
    ("null close", "null_values"),
]:
    print(f"  {fault:16s} -> {check:18s} {'fired' if check in _checks_fired else 'NOT FIRED'}")

dirty_issues = pl.DataFrame(
    [
        {
            "severity": issue.severity.name,
            "check": issue.check,
            "rows": issue.row_count or 0,
            "message": issue.message,
        }
        for issue in dirty_result.issues
    ]
)
dirty_issues

# %% [markdown]
# ---
#
# <a id="part-2-anomaly-detection"></a>
#
# ## 第 2 部分：异常识别
#
# 结构验证问的是数据在定义上是否可能；异常检测问的是结构上有效的数据是否异乎寻常：
#
# | 检测器 | 查找的现象 | 方法 |
# |------------------------|--------------------------------|-----------------------|
# | ReturnOutlierDetector | 闪崩、拆股、拉升 | MAD、Z 分数、IQR |
# | VolumeSpikeDetector | 异常交易活动 | 滚动 Z 分数 |
# | PriceStalenessDetector | 数据中断或证券缺乏流动性 | 检查价格连续不变 |

# %% [markdown]
# <a id="the-same-threshold-is-three-different-cutoffs"></a>
#
# ### 同一个阈值，对应三个不同的截断界限
#
# 三种收益异常检测方法都将标准化后的偏差与给定阈值比较，但用于标准化的尺度不同：
#
# - **MAD**：若 $|r - \mathrm{median}|$ 超过 $\tau \cdot \mathrm{MAD} /
#   c$，标记该收益。MAD 是相对于中位数的绝对偏差的中位数，常数 $c$ 在代码中声明为 `MAD_NORMAL_SCALE`，取标准正态分布的 MAD，以使所得尺度可与标准差相比。
# - **Z 分数**：若 $|r - \mathrm{mean}|$ 超过 $\tau \cdot \sigma$，即标记。
# - **IQR**：若 $r$ 落在 $[Q_1 - \tau \cdot \mathrm{IQR},\ Q_3 + \tau \cdot
#   \mathrm{IQR}]$ 之外，即标记。
#
# 因此，以同一阈值运行三种方法，比较的是三个不同的截断界限，并不是同一界限的三种实现。下一单元打印这个共用阈值在收益率尺度上实际产生的三个界限，便于结合边界理解之后的标记数量。

# %%
sample_df = datasets[DEMO_SYMBOL]
_returns = sample_df.select(pl.col("close").pct_change().alias("r"))["r"].drop_nulls()

_median = _returns.median()
_mad = (_returns - _median).abs().median()
_mean, _sd = _returns.mean(), _returns.std()
_q1, _q3 = _returns.quantile(0.25), _returns.quantile(0.75)
_iqr = _q3 - _q1

cutoffs = pl.DataFrame(
    {
        "method": ["mad", "zscore", "iqr"],
        "scale_estimate": [_mad, _sd, _iqr],
        "lower_cutoff": [
            _median - OUTLIER_THRESHOLD * _mad / MAD_NORMAL_SCALE,
            _mean - OUTLIER_THRESHOLD * _sd,
            _q1 - OUTLIER_THRESHOLD * _iqr,
        ],
        "upper_cutoff": [
            _median + OUTLIER_THRESHOLD * _mad / MAD_NORMAL_SCALE,
            _mean + OUTLIER_THRESHOLD * _sd,
            _q3 + OUTLIER_THRESHOLD * _iqr,
        ],
    }
)
# 显示文字：`{DEMO_SYMBOL}` 日收益率：阈值 `{OUTLIER_THRESHOLD}` 所对应的实际截断界限：
print(f"{DEMO_SYMBOL} daily returns, cutoffs implied by threshold {OUTLIER_THRESHOLD}:")
cutoffs

# %%
methods = ["mad", "zscore", "iqr"]

method_summary = pl.DataFrame(
    [
        {
            "method": m,
            "anomalies": len(
                ReturnOutlierDetector(
                    config=ReturnOutlierConfig(
                        method=m,
                        threshold=OUTLIER_THRESHOLD,
                        min_samples=OUTLIER_MIN_SAMPLES,
                    )
                ).detect(sample_df, symbol=DEMO_SYMBOL)
            ),
        }
        for m in methods
    ]
).join(cutoffs, on="method")
method_summary

# %% [markdown]
# 标记数取决于界限：区间最窄的方法标记最多，各方法标记数的先后与区间宽窄一一对应。
#
# 值得仔细说明为什么 MAD 最窄，因为直觉很容易把机制说反。MAD 是稳健的尺度估计，极端收益几乎不能改变它：它是绝对偏差的中位数，少数几个波动极大的交易日推不动这个中位数。标准差没有这样的保护，同一批极端交易日会把它抬高。因此对于厚尾收益序列，MAD 显著小于标准差 σ，以其构造的界限更紧，落到界外的收益自然更多。MAD 标记多，是因为估计尺度时*忽略*了尾部的影响，而非因为尺度估计对尾部更敏感。

# %%
fig = go.Figure(
    go.Bar(
        x=[m.upper() for m in method_summary["method"].to_list()],
        y=method_summary["anomalies"].to_list(),
        marker_color=COLORS["slate"],
        text=method_summary["anomalies"].to_list(),
        textposition="outside",
    )
)
# 显示文字：各方法标记的 `{DEMO_SYMBOL}` 异常收益
# 显示文字：标记事件数
fig.update_layout(
    title=f"{DEMO_SYMBOL} return outliers flagged, by method",
    xaxis_title="Method",
    yaxis_title="Events flagged",
    height=400,
)
# 显示文字：三根柱分别标记 MAD、ZSCORE 和 IQR，表示各方法发现的收益异常数。MAD 柱比另外两根高出数倍，后两根高度相近，其中 IQR 最低。
show_plotly_with_alt(
    fig,
    "A bar chart of three bars labelled MAD, ZSCORE and IQR, each showing how many return "
    "outliers that method flagged. The MAD bar is several times taller than the other two, "
    "which are of similar height to each other, with the IQR bar the shortest.",
)

# %% [markdown]
# <a id="what-the-detector-cannot-tell-you"></a>
#
# ### 检测器无法告诉你什么？
#
# 序列中被标出的最大变动并不是数据缺陷，而是未复权面板中的拆股和一次业绩公布后的股价暴跌。收益异常检测器只能定位大幅变动，不能判断成因。因此，下表是待调查事项，不是缺陷清单。第 4 节演示确定原因还需要什么。

# %%
mad_anomalies = ReturnOutlierDetector(
    config=ReturnOutlierConfig(
        method="mad", threshold=OUTLIER_THRESHOLD, min_samples=OUTLIER_MIN_SAMPLES
    )
).detect(sample_df, symbol=DEMO_SYMBOL)

top_mad = pl.DataFrame(
    [
        {
            "date": _to_date(a.timestamp),
            "return_pct": float(a.value),  # 该值已经是百分数
        }
        for a in sorted(mad_anomalies, key=lambda x: abs(x.value), reverse=True)[:5]
    ]
)
top_mad

# %%
returns_df = sample_df.with_columns((pl.col("close").pct_change() * 100).alias("return_pct"))
anomaly_dates = {_to_date(a.timestamp) for a in mad_anomalies}
flagged = returns_df.with_columns(
    pl.col("timestamp")
    .map_elements(lambda t: _to_date(t) in anomaly_dates, return_dtype=pl.Boolean)
    .alias("flagged")
)
flagged_pts = flagged.filter(pl.col("flagged"))

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=returns_df["timestamp"].to_list(),
        y=returns_df["return_pct"].to_list(),
        mode="lines",
        line=dict(color=COLORS["slate"], width=0.6),
        name="Daily return (%)",
    )
)
fig.add_trace(
    go.Scatter(
        x=flagged_pts["timestamp"].to_list(),
        y=flagged_pts["return_pct"].to_list(),
        mode="markers",
        marker=dict(color=COLORS["copper"], size=5),
        name="MAD-flagged",
    )
)
# 显示文字：`{DEMO_SYMBOL}` 日收益率及 MAD 标记的日期
# 显示文字：日期
# 显示文字：收益率（%）
fig.update_layout(
    title=f"{DEMO_SYMBOL} daily returns, with MAD-flagged days marked",
    xaxis_title="Date",
    yaxis_title="Return (%)",
    height=420,
)
# 显示文字：折线图展示近四十年的每日百分比收益，另用点标出异常日。大部分折线挤在宽数个百分点的密集带内，偶有大幅偏离，其中一次远低于序列其他任何位置。标记点始终位于带的外缘；在较早且波动较大的时期，比后期更密集。
show_plotly_with_alt(
    fig,
    "A line chart of daily percentage returns across nearly four decades, with flagged days "
    "marked as separate points. The line is a dense band a few percent wide with occasional "
    "long excursions, one of them reaching far below the rest of the series. The marked "
    "points sit on the outer edges of the band throughout, and are denser in the earlier and "
    "more volatile stretches than in the later years.",
)

# %% [markdown]
# <a id="volumespikedetector"></a>
#
# ### VolumeSpikeDetector 成交量突增检测器
#
# 当滚动窗口成交量 Z 分数超过阈值时作标记。

# %%
volume_anomalies = VolumeSpikeDetector(
    config=VolumeSpikeConfig(
        window=VOLUME_WINDOW,
        threshold=VOLUME_THRESHOLD,
        min_volume=0,
        min_samples=OUTLIER_MIN_SAMPLES,
    )
).detect(sample_df, symbol=DEMO_SYMBOL)

top_volume = pl.DataFrame(
    [
        {
            "date": _to_date(a.timestamp),
            "volume": int(a.value),
            "ratio_vs_avg": (
                a.value / a.metadata["average_volume"] if a.metadata.get("average_volume") else None
            ),
        }
        for a in sorted(volume_anomalies, key=lambda x: x.value, reverse=True)[:5]
    ]
)
# 显示文字：`{DEMO_SYMBOL}` 的成交量突增次数：`{len(volume_anomalies)}`
print(f"{DEMO_SYMBOL} volume spikes: {len(volume_anomalies)}")
top_volume

# %% [markdown]
# <a id="pricestalenessdetector"></a>
#
# ### PriceStalenessDetector 价格停滞检测器
#
# 标记连续多期价格完全相同的区间。单从数据文件看，行情源中断和证券没有成交都可能呈现这个样子。

# %%
stale_anomalies = PriceStalenessDetector(
    config=PriceStalenessConfig(max_unchanged_days=STALENESS_DAYS_DETECTOR, check_close_only=False)
).detect(sample_df, symbol=DEMO_SYMBOL)
# 显示文字：`{DEMO_SYMBOL}` 中价格连续不变超过 `{STALENESS_DAYS_DETECTOR}` 天的区间数：`{len(stale_anomalies)}`
print(
    f"{DEMO_SYMBOL} stale-price runs longer than {STALENESS_DAYS_DETECTOR} days: "
    f"{len(stale_anomalies)}"
)

# %% [markdown]
# <a id="anomalymanager-running-all-three-across-the-universe"></a>
#
# ### AnomalyManager：对整个投资范围运行三个检测器
#
# `AnomalyManager` 统一调度三个检测器，逐个代码报告结果。它把各检测器返回的记录直接拼接，不会合并同一事件；某一天若同时出现收益异常和成交量突增，就会出现两次。因此下表的“每行”列表示每条数据记录对应的事件数，并非出现事件的记录占比，可以大于一。

# %%
anomaly_config = AnomalyConfig(
    enabled=True,
    report_severity_threshold="warning",
    return_outliers=ReturnOutlierConfig(method="mad", threshold=OUTLIER_THRESHOLD),
    volume_spikes=VolumeSpikeConfig(window=VOLUME_WINDOW, threshold=VOLUME_THRESHOLD),
    price_staleness=PriceStalenessConfig(max_unchanged_days=STALENESS_DAYS_VALIDATOR),
)
manager = AnomalyManager(config=anomaly_config)
reports = manager.analyze_batch(datasets)

batch_summary = pl.DataFrame(
    [
        {
            "symbol": sym,
            "rows": len(datasets[sym]),
            "total_anomalies": len(rep.anomalies),
            "critical": len(rep.get_critical_anomalies()),
        }
        for sym, rep in reports.items()
    ]
).with_columns((pl.col("total_anomalies") / pl.col("rows")).alias("anomalies_per_row"))
batch_summary

# %% [markdown]
# ---
#
# <a id="part-3-population-stability-index-psi"></a>
#
# ## 第 3 部分：群体稳定性指数（PSI）
#
# PSI 衡量分布漂移，即近期数据是否仍服从历史基准的分布。先按分位数将基准样本分箱，计算当前序列分别有多少比例落入各箱，再求和：
#
# $$\mathrm{PSI} = \sum_i (p_i^{\text{current}} - p_i^{\text{baseline}})
# \log \frac{p_i^{\text{current}}}{p_i^{\text{baseline}}}$$
#
# 常用的解读阈值已在参数单元中声明，并在下方打印，不在本段硬写数字，以免文字说明与代码逐渐脱节。

# %%
# 显示文字：已声明的 PSI 解读阈值：
print("PSI reading thresholds, as declared:")
# 显示文字：低于 `{PSI_MODERATE:<12}`：无实质变化
print(f"  below {PSI_MODERATE:<12} no material change")
# 显示文字：`{f'{PSI_MODERATE} to {PSI_SIGNIFICANT}':<18}`：中度偏移，应调查
print(f"  {f'{PSI_MODERATE} to {PSI_SIGNIFICANT}':<18} moderate shift, investigate")
# 显示文字：高于 `{PSI_SIGNIFICANT:<12}`：显著偏移，应采取行动
print(f"  above {PSI_SIGNIFICANT:<12} significant shift, act")

# %% [markdown]
# <a id="the-binning-decides-what-the-measure-can-see"></a>
#
# ### 分箱方式决定了指标能看到什么
#
# 箱边界由基准样本分位数决定，因此最外侧边界就是基准样本自身的最小值和最大值。如果当前观测越过其中任一边界，就不会落入任何箱，普通直方图会默默丢弃它。
#
# 这恰恰会漏掉 PSI 要检测的现象。比基准样本中任何值都更极端的观测，是最强的漂移证据，而封闭的边界丢掉的正是这些观测。下面的实现把首尾两箱延伸至无穷，并报告这样找回多少条观测，使封闭边界的代价直接可见，而非想当然地认为很小。


# %%
def calculate_psi(
    baseline: pl.Series,
    current: pl.Series,
    n_bins: int = PSI_BINS,
    epsilon: float = 1e-6,
    open_outer_bins: bool = True,
) -> tuple[float, pl.DataFrame]:
    # 中文说明
    # 计算基准分布与当前分布之间的群体稳定性指数。
    #
    # 启用 `open_outer_bins` 时，首尾两箱分别延伸至 -inf 和 +inf，所有当前观测都被计入。关闭时，外围边界取基准自身的极值，超出范围的观测会被丢弃；这就是普通直方图的行为。
    """Population Stability Index between a baseline and a current distribution.

    With ``open_outer_bins`` the first and last bins extend to -inf and +inf, so every current
    observation is counted. With it off the outer edges are the baseline's own extremes and
    anything beyond them is dropped, which is the behaviour a plain histogram gives you.
    """
    baseline_clean = baseline.drop_nulls()
    current_clean = current.drop_nulls()

    percentiles = [i / n_bins for i in range(n_bins + 1)]
    bin_edges = [baseline_clean.quantile(p) for p in percentiles]

    unique_edges = [bin_edges[0]]
    for edge in bin_edges[1:]:
        if edge <= unique_edges[-1]:
            edge = unique_edges[-1] + epsilon
        unique_edges.append(edge)
    if open_outer_bins:
        unique_edges = [-np.inf, *unique_edges[1:-1], np.inf]

    baseline_counts = np.histogram(baseline_clean.to_numpy(), bins=unique_edges)[0]
    current_counts = np.histogram(current_clean.to_numpy(), bins=unique_edges)[0]
    baseline_pct = np.maximum(baseline_counts / len(baseline_clean), epsilon)
    current_pct = np.maximum(current_counts / len(current_clean), epsilon)

    psi_values = (current_pct - baseline_pct) * np.log(current_pct / baseline_pct)
    breakdown = pl.DataFrame(
        {
            "bin": list(range(1, n_bins + 1)),
            "baseline_pct": baseline_pct.round(4),
            "current_pct": current_pct.round(4),
            "psi_contribution": psi_values.round(4),
            "baseline_counted": baseline_counts,
            "current_counted": current_counts,
        }
    )
    return float(np.sum(psi_values)), breakdown


# %%
df = datasets[DEMO_SYMBOL].with_columns((pl.col("close").pct_change() * 100).alias("return_pct"))
midpoint = len(df) // 2
baseline_returns = df["return_pct"][:midpoint]
current_returns = df["return_pct"][midpoint:]

psi_value, psi_breakdown = calculate_psi(baseline_returns, current_returns)
psi_closed, closed_breakdown = calculate_psi(
    baseline_returns, current_returns, open_outer_bins=False
)

_current_n = current_returns.drop_nulls().len()
_dropped = _current_n - int(closed_breakdown["current_counted"].sum())
psi_severity = (
    "no material change"
    if psi_value < PSI_MODERATE
    else "moderate shift"
    if psi_value < PSI_SIGNIFICANT
    else "significant shift"
)
# 显示文字：`{DEMO_SYMBOL}` 日收益率 PSI：`{psi_value:.4f}`（`{psi_severity}`）
# 基准期：`{_to_date(df['timestamp'][0])}` 至 `{_to_date(df['timestamp'][midpoint])}`
# 当前期：`{_to_date(df['timestamp'][midpoint])}` 至 `{_to_date(df['timestamp'][-1])}`
print(
    f"{DEMO_SYMBOL} daily-return PSI: {psi_value:.4f} ({psi_severity})\n"
    f"Baseline: {_to_date(df['timestamp'][0])} to {_to_date(df['timestamp'][midpoint])}\n"
    f"Current:  {_to_date(df['timestamp'][midpoint])} to {_to_date(df['timestamp'][-1])}"
)
# 显示文字：若按基准自身的范围封闭外围分箱：PSI 为 `{psi_closed:.4f}`，当前期 `{_current_n:,}` 个观测中有 `{_dropped}` 个完全没有计入任何箱。
print(
    f"\nWith the outer bins closed at the baseline's own range: PSI {psi_closed:.4f}, "
    f"and {_dropped} of {_current_n:,} current observations counted in no bin at all."
)
# 显示文字：这些观测超出了基准样本所包含的一切情况，而该指标正是为了识别这种情况。
print(
    "  Those observations lie outside everything the baseline contained, which is the case "
    "the measure is for."
)
psi_breakdown

# %% [markdown]
# <a id="the-baseline-bins-are-not-equal-and-the-largest-one-drives-the-result"></a>
#
# ### 各箱的基准观测占比不等，单个箱就贡献了大部分 PSI
#
# 按分位数分箱，每个箱本应包含相同比例的基准观测，但上表中有两个箱偏离了这个比例。分位数边界无法拆分集中在同一数值上的概率质量。如果某个值出现得足够频繁，使它在排序后的样本中横跨分位数切点，那么分箱时，所有等于该值的观测都会落入同一个箱，导致相邻两箱的占比失衡。日收益率在零点恰好有这样的概率质量。下一单元将分别计算前后两半样本中零收益率的占比。
#
# 这种不均衡会影响对 PSI 的解读。查看各箱对 PSI 的贡献，就能看出总值主要来自哪个箱。

# %%
_zero_baseline = (baseline_returns.drop_nulls() == 0).sum()
_zero_current = (current_returns.drop_nulls() == 0).sum()
_n_baseline = baseline_returns.drop_nulls().len()
_n_current = current_returns.drop_nulls().len()
# 显示文字：收益率恰为零：基准期 `{_n_baseline:,}` 个中的 `{_zero_baseline:,}` 个（`{100 * _zero_baseline / _n_baseline:.2f}`%），当前期 `{_n_current:,}` 个中的 `{_zero_current:,}` 个（`{100 * _zero_current / _n_current:.2f}`%）
print(
    f"Returns of exactly zero: baseline {_zero_baseline:,} of {_n_baseline:,} "
    f"({100 * _zero_baseline / _n_baseline:.2f}%), current {_zero_current:,} of "
    f"{_n_current:,} ({100 * _zero_current / _n_current:.2f}%)"
)

_top = psi_breakdown.sort("psi_contribution", descending=True).row(0, named=True)
# 显示文字：贡献最大的单一分箱：第 `{_top['bin']}` 箱，贡献 `{_top['psi_contribution']:.4f}`，总 PSI 为 `{psi_value:.4f}`，即占 `{100 * _top['psi_contribution'] / psi_value:.0f}`%
print(
    f"Largest single contribution: bin {_top['bin']}, "
    f"{_top['psi_contribution']:.4f} of the total {psi_value:.4f} "
    f"({100 * _top['psi_contribution'] / psi_value:.0f}%)"
)
# 显示文字：该箱在基准期的占比为 `{psi_breakdown['baseline_pct'][_top['bin'] - 1]:.1%}`，并非均匀分组本应得到的 `{1 / PSI_BINS:.0%}`
print(
    f"  its baseline share is {psi_breakdown['baseline_pct'][_top['bin'] - 1]:.1%}, "
    f"not the {1 / PSI_BINS:.0%} an equal split would give"
)

# %% [markdown]
# 零收益并列组在前半段很大，后半段几乎消失；它旁边的箱贡献了整个统计量的大部分。一个自然的解释是最小报价单位：美国股票直到 2001 年才改为十进制报价，此前以分数报价，小幅变动可能被舍入为零。这个解释能用同一文件检验，因为它预测了并列组应在*什么时候*消失。

# %%
zeros_by_year = (
    df.drop_nulls("return_pct")
    .group_by(pl.col("timestamp").dt.year().alias("year"))
    .agg((pl.col("return_pct") == 0).mean().alias("zero_share"), pl.len().alias("days"))
    .sort("year")
)
# 显示文字：逐年统计 `{DEMO_SYMBOL}` 收益率恰为零的交易日占比：
print(f"Share of {DEMO_SYMBOL} days with a return of exactly zero, by year:")
with pl.Config(tbl_rows=-1):
    print(zeros_by_year)

# %% [markdown]
# 这一预测没有成立。并列组不是在十进制报价改革时缩小的，而是在更早几年的 1990 年代后期就开始缩小，2001 年前比例已降至约百分之二。原因可能是更早一次从八分之一美元改为十六分之一美元的报价调整，可能是该股票在此期间价位和换手率上升，也可能另有原因。一个发生在已知日期的报价单位变动与实际时间点不符，本分析也无法区分其他解释。
#
# 因此，结论只到证据所及之处。分布确实变了；统计量的大部分来自一个箱，该箱基准占比受到零收益并列组的影响，而这个组在 1990 年代后期因本文件无法确定的原因而缩小。总 PSI 容易让人以为收益率波动变得平缓；支持这层解读的其实是两端的分箱，它们的占比确实减少，但对统计量的贡献很小。
#
# 普遍规律是：**漂移分数能定位变化，不能解释变化原因。** 分箱贡献能把异常变成一个值得研究的问题，答案则需要序列以外的证据。

# %%
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=psi_breakdown["bin"].to_list(),
        y=(psi_breakdown["baseline_pct"] * 100).to_list(),
        name="Baseline %",
        marker_color=COLORS["slate"],
    )
)
fig.add_trace(
    go.Bar(
        x=psi_breakdown["bin"].to_list(),
        y=(psi_breakdown["current_pct"] * 100).to_list(),
        name="Current %",
        marker_color=COLORS["copper"],
    )
)
fig.add_hline(y=100 / PSI_BINS, line_dash="dash", line_color=COLORS["amber"], line_width=1)
# 显示文字：`{DEMO_SYMBOL}` 收益率的十分位分箱：基准期与当前期比较
# 显示文字：按基准期十分位数划分的箱
# 显示文字：观测占比（%）
fig.update_layout(
    title=f"{DEMO_SYMBOL} return-decile membership, baseline against current",
    xaxis_title="Baseline decile bin",
    yaxis_title="Share of observations (%)",
    barmode="group",
    height=420,
)
# 显示文字：分组柱状图横轴为基准期的十个十分位箱，每箱两根柱分别表示基准期与当前期占比，虚线标出百分之十。多数基准柱位于参考线上，但第五箱明显低于参考线，第六箱明显高于参考线。当前期最外侧的两端均低于参考线，中部的箱则超过参考线；第五箱最明显，当前柱是基准柱的两倍多。
show_plotly_with_alt(
    fig,
    "A grouped bar chart with ten baseline decile bins on the horizontal axis and two bars "
    "per bin, one for the baseline share and one for the current share, against a dashed "
    "reference line at ten percent. Most baseline bars sit on the reference line, but the "
    "fifth is well below it and the sixth well above. The current bars fall below the line in "
    "the outermost bins on both sides and rise above it through the middle, most sharply in "
    "the fifth bin, where the current bar is more than twice the baseline one.",
)

# %% [markdown]
# ---
#
# <a id="part-4-data-hygiene"></a>
#
# ## 第 4 部分：数据清理
#
# 检测数据缺口、去除重复记录，并标记可能的公司行为。

# %% [markdown]
# <a id="gap-detection"></a>
#
# ### 检测缺口
#
# 相邻记录跨周末相隔三个日历日；若周末一侧再接一个假日则为四天，两侧各接假日则为五天。阈值应高于正常日历可能产生的间隔，因此先打印实际步长分布，再据此判断阈值。要看分布是否断开：若正常间隔止于某值，而下一个有记录的间隔远大于它，在两者之间设阈值便能分开正常日历与异常事件；若两者平滑相连，则没有阈值能完成这个区分。


# %%
def detect_gaps(df: pl.DataFrame, max_gap_days: int = MAX_GAP_DAYS) -> pl.DataFrame:
    # 中文说明
    # 返回与上一时间戳间隔超过 `max_gap_days` 的记录。
    """Return rows whose gap from the previous timestamp exceeds `max_gap_days`."""
    return (
        df.sort("timestamp")
        .with_columns(
            pl.col("timestamp").diff().dt.total_days().alias("days_since_prev"),
            pl.col("timestamp").shift(1).alias("prev_timestamp"),
        )
        .filter(pl.col("days_since_prev") > max_gap_days)
        .select(["prev_timestamp", "timestamp", "days_since_prev"])
    )


# %%
gap_sizes = (
    pl.concat(
        [
            df.sort("timestamp")
            .with_columns(pl.col("timestamp").diff().dt.total_days().alias("days"))
            .select("days")
            .drop_nulls()
            for df in datasets.values()
        ]
    )
    .group_by("days")
    .len()
    .sort("days")
)
# 显示文字：各证券相邻两条记录之间相隔的日历天数，按整个投资范围汇总：
print("Calendar days between consecutive rows, pooled across the universe:")
print(gap_sizes)

gap_rows = []
for symbol, df in datasets.items():
    for row in detect_gaps(df).iter_rows(named=True):
        gap_rows.append(
            {
                "symbol": symbol,
                "prev_date": _to_date(row["prev_timestamp"]),
                "next_date": _to_date(row["timestamp"]),
                "days": int(row["days_since_prev"]),
            }
        )
gap_table = (
    pl.DataFrame(gap_rows)
    if gap_rows
    else pl.DataFrame({"symbol": [], "prev_date": [], "next_date": [], "days": []})
)
# 显示文字：超过 `{MAX_GAP_DAYS}` 天的缺口数：`{gap_table.height}`
print(f"\nGaps longer than {MAX_GAP_DAYS} days: {gap_table.height}")
gap_table

# %% [markdown]
# 所有缺口指向同一个日期，当时已上市的每个代码都遇到了它：2001 年 9 月 11 日事件后纽约证券交易所休市。另外两个代码当时尚未上市，可在本篇开头的覆盖表中核实。所有当时在交易的证券共同出现的缺口是市场事件；同类证券继续报价而单个代码存在缺口，才是值得调查的情形。

# %% [markdown]
# <a id="deduplication"></a>
#
# ### 去除重复记录
#
# 供应商增量更新时若重发一段重叠日期，就会产生重复记录。保留第一份还是最后一份，取决于原始行情与后续更正哪一个更可信，单看行数无法回答。

# %%
sample = datasets[DEMO_SYMBOL].head(100)
df_with_dups = pl.concat([sample, sample.head(10)]).sort("timestamp")
# 显示文字：原始数据：`{len(df_with_dups)}` 行；保留第一份：`{df_with_dups.unique(subset=['timestamp'], keep='first').shape[0]}` 行；保留最后一份：`{df_with_dups.unique(subset=['timestamp'], keep='last').shape[0]}` 行
print(
    f"Original: {len(df_with_dups)} rows; keep first: "
    f"{df_with_dups.unique(subset=['timestamp'], keep='first').shape[0]} rows; "
    f"keep last: {df_with_dups.unique(subset=['timestamp'], keep='last').shape[0]} rows"
)

# %% [markdown]
# <a id="corporate-action-detection-scored-against-the-files-own-answer"></a>
#
# ### 公司行为检测：用文件已有的答案评估
#
# 拆股和大额特别分派会造成远超正常范围的隔夜收益率，设置幅度阈值可以找到它们，但同样会标出所有真实的大幅涨跌，仅凭收益率分不清两者。
#
# 这里不必猜测。价格旁有 `split_ratio` 和 `ex-dividend` 两列，可据此评估检测结果：凡拆股比例不等于一的日期都发生了公司行为；未匹配到这些日期的标记则反映使用该阈值需付出的复核代价。


# %%
def detect_corporate_actions(
    df: pl.DataFrame, threshold: float = CORPORATE_ACTION_THRESHOLD
) -> pl.DataFrame:
    # 中文说明
    # 标记绝对幅度超过 `threshold` 的隔夜收益。
    """Flag overnight returns whose magnitude exceeds `threshold`."""
    return (
        df.with_columns(pl.col("close").shift(1).alias("prev_close"))
        .with_columns(((pl.col("open") / pl.col("prev_close")) - 1).alias("overnight_return"))
        .filter(pl.col("overnight_return").abs() > threshold)
        .select(["timestamp", "prev_close", "open", "overnight_return"])
    )


# %%
truth = (
    wiki_df.lazy()
    .filter(pl.col("symbol").is_in(SYMBOLS) & (pl.col("split_ratio") != 1.0))
    .select("symbol", "timestamp", "split_ratio")
    .collect()
)

events_rows = []
for symbol, df in datasets.items():
    for row in detect_corporate_actions(df).iter_rows(named=True):
        events_rows.append(
            {
                "symbol": symbol,
                "timestamp": row["timestamp"],
                "date": _to_date(row["timestamp"]),
                "prev_close": round(row["prev_close"], 2),
                "open": round(row["open"], 2),
                "overnight_pct": round(row["overnight_return"] * 100, 1),
            }
        )
events_table = pl.DataFrame(events_rows)

scored = events_table.join(truth, on=["symbol", "timestamp"], how="left")
_caught = truth.join(
    events_table.select("symbol", "timestamp").with_columns(pl.lit(True).alias("flagged")),
    on=["symbol", "timestamp"],
    how="left",
)
_recall_num = _caught.filter(pl.col("flagged").is_not_null()).height
_not_splits = scored.filter(pl.col("split_ratio").is_null())

# 显示文字：本投资范围内记录的拆股次数：`{truth.height}`
print(f"Recorded splits in this universe: {truth.height}")
# 显示文字：被 `{CORPORATE_ACTION_THRESHOLD:.0%}` 隔夜变动阈值标出的拆股：`{_recall_num}`
print(f"  flagged by the {CORPORATE_ACTION_THRESHOLD:.0%} overnight threshold: {_recall_num}")
# 显示文字：触发的标记总数：`{events_table.height}`
print(f"Flags raised in total: {events_table.height}")
# 显示文字：其中未匹配任何已记录拆股的标记：`{_not_splits.height}`（`{100 * _not_splits.height / events_table.height:.0f}`%）
print(
    f"  of which match no recorded split: {_not_splits.height} "
    f"({100 * _not_splits.height / events_table.height:.0f}%)"
)
_not_splits.select("symbol", "date", "prev_close", "open", "overnight_pct").sort("date")

# %% [markdown]
# 本投资范围内没有拆股被漏检，但约每三个标记就有一个根本匹配不到拆股。其中一个仍属公司行为，只是记录在同一文件的另一列：2014 年 4 月 GOOGL 的 C 类股分派出现在 `ex-dividend` 列，而非拆股比例列。这提醒我们，公司行为涉及多个字段。其余标记则是正常市场中的剧烈波动，其中包括一次业绩公布后的暴跌。
#
# 因此，检测器输出的是候选清单。此处能够计算误报率，只因文件自带答案；换一个没有公司行为记录的数据源，同样阈值给出同样的清单，结果却无从评分。差异在于有没有公司行为数据，而非检测代码是否不同。

# %%
fig = go.Figure()
for label, frame, color in [
    ("Matches a recorded split", scored.filter(pl.col("split_ratio").is_not_null()), "slate"),
    ("No recorded split", _not_splits, "copper"),
]:
    fig.add_trace(
        go.Scatter(
            x=frame["date"].to_list(),
            y=frame["overnight_pct"].to_list(),
            mode="markers",
            marker=dict(color=COLORS[color], size=8),
            text=frame["symbol"].to_list(),
            hovertemplate="%{text}<br>%{x|%Y-%m-%d}: %{y:.1f}%<extra></extra>",
            name=label,
        )
    )
for sign in (1, -1):
    fig.add_hline(
        y=sign * CORPORATE_ACTION_THRESHOLD * 100,
        line_dash="dash",
        line_color=COLORS["amber"],
        line_width=1,
    )
# 显示文字：按是否匹配拆股区分被标记的隔夜收益率
# 显示文字：日期
# 显示文字：隔夜收益率（%）
fig.update_layout(
    title="Flagged overnight returns, split-matched and not",
    xaxis_title="Date",
    yaxis_title="Overnight return (%)",
    height=420,
)
# 显示文字：散点图按日期展示被标记的隔夜收益率，用两种颜色区分是否匹配已记录的拆股。虚线为正负阈值。多数点位于负百分之五十附近，能匹配拆股，其中一点跌幅远深于其余点。未匹配点分布在正负两侧，多数刚刚越过阈值线。
show_plotly_with_alt(
    fig,
    "A scatter plot of flagged overnight returns against date, in two colours for whether the "
    "date matches a recorded split. Dashed reference lines mark the plus and minus threshold. "
    "Most points sit near minus fifty percent and are split-matched, with one far lower. The "
    "unmatched points are spread on both sides, mostly just outside the threshold lines.",
)

# %% [markdown]
# ---
#
# <a id="part-5-production-quality-pipeline"></a>
#
# ## 第 5 部分：生产环境的数据质量流程
#
# 把验证、异常识别和去重串联起来，遇到严重故障时将数据送入隔离区。


# %%
def quality_check_pipeline(
    df: pl.DataFrame,
    symbol: str,
    quarantine_dir: Path,
    anomaly_cfg: AnomalyConfig | None = None,
) -> tuple[pl.DataFrame, dict]:
    # 中文说明
    # 依次执行验证、异常识别和去重；遇到严重问题就隔离。
    """Run validation, then anomaly detection, then dedup; quarantine on critical issues."""
    results: dict = {
        "symbol": symbol,
        "timestamp": datetime.now().isoformat(),
        "input_rows": len(df),
        "actions": [],
    }

    validation = OHLCVValidator().validate(df)
    results["validation_issues"] = len(validation.issues)
    results["actions"].append(
        f"{'PASS' if validation.passed else 'FAIL'} Validation: {len(validation.issues)} issues"
    )

    if not validation.passed:
        critical = [i for i in validation.issues if i.severity.value == "critical"]
        if critical:
            quarantine_dir.mkdir(parents=True, exist_ok=True)
            path = quarantine_dir / f"{symbol}_{datetime.now():%Y%m%d_%H%M%S}.parquet"
            df.write_parquet(path)
            results["actions"].append(f"QUARANTINED: {path.name}")

    mgr = AnomalyManager(config=anomaly_cfg) if anomaly_cfg else AnomalyManager()
    report = mgr.analyze(df, symbol)
    results["anomaly_count"] = len(report.anomalies)
    results["actions"].append(f"Anomalies: {len(report.anomalies)}")

    duplicates = len(df) - df["timestamp"].n_unique()
    if duplicates > 0:
        df = df.unique(subset=["timestamp"], keep="last")
        results["actions"].append(f"Removed {duplicates} duplicates")

    results["output_rows"] = len(df)
    results["status"] = (
        "PASS" if validation.passed and not report.get_critical_anomalies() else "REVIEW"
    )
    return df, results


# %%
quarantine_dir = OUTPUT_DIR / "quarantine"
pipeline_rows = []
for symbol, df in datasets.items():
    _, result = quality_check_pipeline(df, symbol, quarantine_dir, anomaly_config)
    pipeline_rows.append(
        {
            "symbol": symbol,
            "status": result["status"],
            "input_rows": result["input_rows"],
            "output_rows": result["output_rows"],
            "validation_issues": result["validation_issues"],
            "anomalies": result["anomaly_count"],
        }
    )
pipeline_summary = pl.DataFrame(pipeline_rows)
pipeline_summary

# %% [markdown]
# ---
#
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **除非用已知错误测试过，否则全部通过说明不了验证器是否有效。** 这里每个代码都通过了；关闭所有检查的验证器也会如此。每类问题注入一个例子，确认相应检查确实触发，才能分辨两者，而设置只需三行。
#
# 2. **三种方法共用一个阈值，实际得到三个不同的截断界限。** MAD、Z 分数、IQR 分别用自己的尺度估计乘以阈值。在用原始数据单位打印界限之前，不能直接比较标记数。上文已列出界限，标记数的先后由区间宽窄决定。
#
# 3. **MAD 标记较多，因为估计尺度时它不理会尾部，而非格外容易被尾部带动。** 它采用偏差的中位数，极端交易日难以改变中位数，因此在厚尾序列中显著小于标准差，所得区间相应较窄。常见的直观解释正好弄反了机制。
#
# 4. **PSI 的大部分可能出自一个其实并不包含十分之一观测的箱。** 分位数边界切不开集中在同一数值上的质量；日收益率在零点正有这种集中，导致相邻两个箱不均衡。最大的偏差出现在并列组附近，而非分布两端。只有看分箱贡献才能发现这一点，总指标看不出来。为什么并列组缩小是另一个问题；上面的逐年计数排除了最直观的解释，却没有给出替代答案。
#
# 5. **PSI 的分箱方式还可能丢弃它本来要找的观测。** 基准分位数的端点止于基准自身的极值；当前期若出现比历史更极端的值，就不落入任何箱，被直方图排除。上文已打印被丢弃的数量。将最外侧分箱打开几乎没有额外代价，却能消除一个恰好针对最强漂移证据的盲点。
#
# 6. **异常检测器能生成待查清单，却不能自行结案。** 隔夜收益率阈值找到了此投资范围内的所有已记录拆股，但超过三分之一的标记根本不匹配拆股：一次公司行为记录在同一文件的另一列，其余是几次正常的大幅变动。只有因为这个文件同时提供拆股和股息列，才能给检测结果评分；若行情源不提供这些信息，同样的清单就无从评估。
#
# 7. **面对未复权面板，工作正常的检测器也会对真实事件报警。** 要么在上游复权，要么让流程在隔离数据前查询公司行为来源，否则实际发生市场变动的日期也会被隔离。
#
# **下一篇**：`14_point_in_time_validation` 在这里的结构检查之上加入时间维度，演示双时态查询。
