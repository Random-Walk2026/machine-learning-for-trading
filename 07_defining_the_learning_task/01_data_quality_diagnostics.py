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
# <a id="data-quality-diagnostics"></a>
#
# # 数据质量诊断
#
# **Docker 镜像**：`ml4t`
#
# **第 7 章：定义学习任务**
# **对应小节**：7.1 数据预处理与编码
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本篇对所有 ML4T 数据集进行**标准化诊断**，先评估，不做清洗。输出相当于一份“体检报告”，列出哪些数据集需要主动预处理，哪些已经可以直接使用。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 为金融面板数据编写可复用的诊断函数。
# 2. 理解缺失、重复、异常值和时间缺口等常见质量问题。
# 3. 识别各数据集特有且会影响机器学习流程设计的问题。
# 4. 建立系统的数据验证框架。
#
# <a id="book-reference"></a>
#
# ## 对应书中章节
#
# §7.1 强调**数据质量决定模型质量**。本篇将这条原则落实为特征工程开始前的一系列具体诊断。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 熟悉 ML4T 的七个数据集及其加载器（`data` 模块）。
# - 掌握 Polars 基础（`pl.DataFrame`、`group_by`、`with_columns`）。
# - 这里是整条流程的起点，无需其他笔记本的输出。
#
# <a id="data-contract"></a>
#
# ## 数据约定
#
# - **输入**：数据加载器提供的原始数据集（ETF、美国股票、加密资产等）。
# - **输出**：诊断报告和质量评估，原数据保持原样。

# %%
# 中文说明
# 数据质量诊断：检查所有 ML4T 数据集。
"""Data Quality Diagnostics - Survey all ML4T datasets."""

from __future__ import annotations

import logging
import warnings
from datetime import datetime
from typing import Any, Literal

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import display

from data import (
    load_cme_futures,
    load_crypto_perps,
    load_crypto_premium,
    load_etfs,
    load_firm_characteristics,
    load_fx_pairs,
    load_us_equities,
)
from utils.style import COLORS, show_plotly_with_alt  # 激活 ml4t 的 Plotly 模板


def quiet_ml4t_logging() -> None:
    # 中文说明
    # 避免 ml4t.diagnostic 的 INFO 级说明信息出现在输出单元中。
    #
    # 其各模块都会构建 `DiagnosticLogger`，在自己的叶级日志记录器上设置 INFO，并添加独立的 stderr 处理器，因此仅更改父记录器 `ml4t` 的级别无法生效。各叶级记录器在对应模块导入时才创建，所以下文两次导入 ml4t 后还要再次调用此函数，不能只在这里调用一次。
    """Keep ml4t.diagnostic's INFO narration out of the output cells.

    Each of its modules builds a `DiagnosticLogger`, which sets INFO on its own leaf
    logger and attaches its own stderr handler, so a level set on the `ml4t` parent
    never reaches them. The leaves come into existence when their module is imported,
    which is why this is called again after the two ml4t imports further down rather
    than once here.
    """
    for name, logger in logging.root.manager.loggerDict.items():
        if name.startswith("ml4t") and isinstance(logger, logging.Logger):
            logger.setLevel(logging.WARNING)


quiet_ml4t_logging()

# %% tags=["parameters"]
# 生产环境默认值
ETF_START_DATE = "2015-01-01"
US_EQUITIES_START_DATE = "1970-01-01"
CRYPTO_START_DATE = "2021-01-01T00:00:00+00:00"
CME_FUTURES_START_DATE = "2015-01-01"
FX_START_DATE = "2015-01-01T00:00:00+00:00"
FIRM_CHARACTERISTICS_START_DATE = "1990-01-01"


# %% [markdown]
# <a id="diagnostic-function-library"></a>
#
# ## 诊断函数库
#
# 这些函数可**跨数据集、跨章节复用**，接口一致：输入 DataFrame，返回诊断结果。

# %% [markdown]
# <a id="index-integrity-check"></a>
#
# ### 索引完整性检查
#
# 检验时间索引的数据类型、单调性与唯一性。对于面板数据，还要检查（日期，证券代码）组合是否唯一。
#
# 单调性检查应按原本读入的顺序看每个证券的行。如果先按证券和时间排序，再问时间是否有序，任何输入都会返回 True，即使原始记录本来是乱序的。在这里很容易无意中写出这种永远不会失败的检查；它本身恰是本篇力图发现的一类缺陷。


# %%
def check_index_integrity(
    df: pl.DataFrame,
    time_col: str = "timestamp",
    symbol_col: str | None = "symbol",
) -> dict[str, Any]:
    # 中文说明
    # 检查索引的数据类型、单调性与唯一性。
    #
    # 参数：
    #     df：输入 DataFrame。
    #     time_col：时间列名。
    #     symbol_col：证券代码列名；单资产数据使用 None。
    #
    # 返回：
    #     包含诊断结果的字典。
    """Check index integrity: dtype, monotonicity, uniqueness.

    Args:
        df: Input DataFrame
        time_col: Name of the time column
        symbol_col: Name of the symbol column (None for single-asset data)

    Returns:
        Dictionary with diagnostic results
    """
    results = {
        "time_col": time_col,
        "symbol_col": symbol_col,
        "n_rows": len(df),
        "checks": {},
    }

    # 检查时间列的数据类型
    time_dtype = df[time_col].dtype
    results["time_dtype"] = str(time_dtype)
    results["checks"]["valid_time_dtype"] = time_dtype in [pl.Date, pl.Datetime]

    # 检查时间列是否存在空值
    null_times = df[time_col].is_null().sum()
    results["null_times"] = null_times
    results["checks"]["no_null_times"] = null_times == 0

    if symbol_col and symbol_col in df.columns:
        # 面板数据：检查（日期，证券代码）的唯一性
        n_unique = df.select([time_col, symbol_col]).unique().height
        results["unique_pairs"] = n_unique
        results["checks"]["unique_date_symbol"] = n_unique == len(df)

        # `maintain_order=True` 保留各组内的原始行序，比较才有可能发现乱序。
        mono_check = df.group_by(symbol_col, maintain_order=True).agg(
            is_mono=(pl.col(time_col) == pl.col(time_col).sort()).all()
        )
        all_mono = mono_check["is_mono"].all()
        results["checks"]["monotonic_per_symbol"] = all_mono

        # 证券代码统计
        n_symbols = df[symbol_col].n_unique()
        results["n_symbols"] = n_symbols
    else:
        # 单资产：检查全局单调性
        is_sorted = (df[time_col] == df[time_col].sort()).all()
        results["checks"]["monotonic"] = is_sorted

        # 检查唯一性
        n_unique = df[time_col].n_unique()
        results["unique_times"] = n_unique
        results["checks"]["unique_times"] = n_unique == len(df)

    # 日期范围
    results["date_min"] = str(df[time_col].min())
    results["date_max"] = str(df[time_col].max())

    # 综合判定是否通过
    results["passed"] = all(results["checks"].values())

    return results


# %% [markdown]
# <a id="duplicate-detection"></a>
#
# ### 重复记录检测
#
# 查找完全重复（各列都相同）与近似重复（索引相同、取值不同）的记录。


# %%
def check_duplicates(
    df: pl.DataFrame,
    key_cols: list[str],
    value_cols: list[str] | None = None,
) -> dict[str, Any]:
    # 中文说明
    # 检测完全重复与近似重复的记录。
    #
    # 参数：
    #     df：输入 DataFrame。
    #     key_cols：定义唯一键的列，例如 ['timestamp', 'symbol']。
    #     value_cols：在键相同的记录中比较取值的列，用于检测近似重复。
    #
    # 返回：
    #     包含重复数和示例的字典。
    """Detect exact and near-duplicates.

    Args:
        df: Input DataFrame
        key_cols: Columns that define uniqueness (e.g., ['timestamp', 'symbol'])
        value_cols: Columns to check for value differences in near-duplicates

    Returns:
        Dictionary with duplicate counts and examples
    """
    results = {"key_cols": key_cols, "n_rows": len(df)}

    # 完全重复（所有列都相同）
    n_exact = len(df) - df.unique().height
    results["exact_duplicates"] = n_exact

    # 键重复（键相同，值可能不同）
    key_counts = df.group_by(key_cols).len()
    dupes = key_counts.filter(pl.col("len") > 1)
    n_key_dupes = dupes["len"].sum() - len(dupes) if len(dupes) > 0 else 0
    results["key_duplicates"] = n_key_dupes

    # 若存在重复键，且已指定要比较取值的列，则检查近似重复记录。
    if n_key_dupes > 0 and value_cols:
        # 近似重复：键相同而取值不同
        dupe_keys = dupes.select(key_cols)
        dupe_rows = df.join(dupe_keys, on=key_cols, how="inner")

        # 按键分组，检查各组内的值是否不同
        near_dupes = dupe_rows.group_by(key_cols).agg(
            [pl.col(c).n_unique().alias(f"{c}_nunique") for c in value_cols]
        )
        # 统计符合以下条件的键组数：组内至少有一个参与比较的列出现了 1 个以上的不同取值。
        vary_cols = [f"{c}_nunique" for c in value_cols]
        has_variation = near_dupes.select([(pl.col(c) > 1) for c in vary_cols]).select(
            pl.any_horizontal(pl.all())
        )

        n_near = has_variation.sum().item() if len(has_variation) > 0 else 0
        results["near_duplicates"] = n_near

        # 重复记录样本
        if n_key_dupes > 0 and len(dupe_rows) > 0:
            results["sample_duplicates"] = dupe_rows.head(5).to_dicts()
    else:
        results["near_duplicates"] = 0

    results["passed"] = n_exact == 0 and n_key_dupes == 0

    return results


# %% [markdown]
# <a id="coverage-report"></a>
#
# ### 覆盖情况报告
#
# 按字段、资产和时间段分析缺失模式。


# %%
def coverage_report(
    df: pl.DataFrame,
    time_col: str = "timestamp",
    symbol_col: str | None = "symbol",
    value_cols: list[str] | None = None,
) -> dict[str, Any]:
    # 中文说明
    # 生成覆盖情况报告：按字段、资产和时间分析缺失。
    #
    # 参数：
    #     df：输入 DataFrame。
    #     time_col：时间列名。
    #     symbol_col：证券代码列名，单资产时为 None。
    #     value_cols：要检查缺失的列，默认使用数值列。
    #
    # 返回：
    #     包含覆盖情况统计量的字典。
    """Generate coverage report: missingness by field, asset, time.

    Args:
        df: Input DataFrame
        time_col: Time column name
        symbol_col: Symbol column name (None for single-asset)
        value_cols: Columns to check for missingness (default: numeric columns)

    Returns:
        Dictionary with coverage statistics
    """
    results = {"n_rows": len(df), "n_cols": len(df.columns)}

    # 未指定时默认使用数值列
    if value_cols is None:
        value_cols = [
            c
            for c in df.columns
            if df[c].dtype in [pl.Float32, pl.Float64, pl.Int32, pl.Int64]
            and c not in [time_col, symbol_col]
        ]

    results["checked_cols"] = value_cols

    # 按列统计缺失
    col_missing = {}
    for col in value_cols:
        n_null = df[col].is_null().sum()
        pct_null = 100.0 * n_null / len(df) if len(df) > 0 else 0
        col_missing[col] = {"n_null": n_null, "pct_null": round(pct_null, 2)}

    results["by_column"] = col_missing

    # 缺失最严重的列
    sorted_cols = sorted(col_missing.items(), key=lambda x: x[1]["pct_null"], reverse=True)
    results["worst_columns"] = sorted_cols[:5]

    # 按资产统计缺失（仅面板数据）
    if symbol_col and symbol_col in df.columns:
        # 对每个证券统计至少有一个值缺失的行数
        symbol_missing = df.group_by(symbol_col).agg(
            [
                pl.len().alias("n_rows"),
                *[pl.col(c).is_null().sum().alias(f"{c}_null") for c in value_cols[:5]],
            ]
        )
        results["n_symbols"] = df[symbol_col].n_unique()

        # 查找缺失数据最多的证券
        null_cols = [f"{c}_null" for c in value_cols[:5]]
        if null_cols:
            symbol_missing = symbol_missing.with_columns(
                total_null=pl.sum_horizontal(null_cols)
            ).sort("total_null", descending=True)
            results["worst_symbols"] = symbol_missing.head(5).to_dicts()

    # 按时间段统计缺失
    time_missing = df.group_by(time_col).agg(
        [pl.col(c).is_null().sum().alias(f"{c}_null") for c in value_cols[:3]]
    )
    if value_cols:
        null_col = f"{value_cols[0]}_null"
        worst_dates = time_missing.sort(null_col, descending=True).head(5)
        results["worst_dates"] = worst_dates.to_dicts()

    # 总体覆盖率
    total_cells = len(df) * len(value_cols)
    total_missing = sum(v["n_null"] for v in col_missing.values())
    results["overall_coverage_pct"] = (
        round(100 * (1 - total_missing / total_cells), 2) if total_cells > 0 else 100
    )

    return results


# %% [markdown]
# <a id="coverage-heatmap"></a>
#
# ### 覆盖热力图
#
# 以时间 × 资产的方式展示面板数据的可用情况。
#
# 底层透视表只为*确有数据*的月份生成一行。如果供应商中断或采集遗漏使整个面板缺了一个月，这个月将从矩阵消失，而非显示为全零行。直接从该矩阵统计“所有资产均缺失的月份”，答案按构造就只能是零。必须先将索引补齐为连续月份，才有可能检测出这种缺口。


# %%
def coverage_heatmap(
    df: pl.DataFrame,
    time_col: str = "timestamp",
    symbol_col: str = "symbol",
    value_col: str = "close",
    title: str = "Data Coverage Heatmap",
    max_symbols: int = 50,
    order_by: Literal["symbol", "first_observation"] = "first_observation",
) -> tuple[go.Figure, np.ndarray]:
    # 中文说明
    # 创建时间 × 资产的覆盖热力图。
    #
    # 参数：
    #     df：输入 DataFrame。
    #     time_col：时间列名。
    #     symbol_col：证券代码列名。
    #     value_col：用于判断是否有数据的列。
    #     title：图标题。
    #     max_symbols：最多显示多少个证券代码，以保持可读性。
    #     order_by：横轴的列顺序。若按字母排序，上市时间点会散开，无幸存者偏差的面板看起来就像参差不齐、看不出规律的天际线。按首次观测时间排序，才能从同一数据中看出依次上市形成的阶梯。
    #
    # 返回：
    #     图形以及用于作图的覆盖矩阵（月 × 资产），供笔记本据实量化这一模式。
    """Create time × asset coverage heatmap.

    Args:
        df: Input DataFrame
        time_col: Time column name
        symbol_col: Symbol column name
        value_col: Column to check for presence
        title: Plot title
        max_symbols: Maximum symbols to show (for readability)
        order_by: Column order along the x axis. Alphabetical order scatters entry
            dates at random, so a survivorship-free panel reads as a ragged skyline
            with no visible structure. Ordering by first observation is what turns
            the same data into the listing staircase the pattern actually is.

    Returns:
        The figure, and the presence matrix it draws (months x assets), so the
        notebook can quantify the pattern rather than assert it.
    """
    # 按月聚合以缩小数据量
    coverage_df = (
        df.with_columns(period=pl.col(time_col).dt.truncate("1mo"))
        .group_by(["period", symbol_col])
        .agg(has_data=(pl.col(value_col).is_not_null().sum() > 0).cast(pl.Int8))
    )

    # 各列的顺序
    if order_by == "first_observation":
        symbols = (
            coverage_df.filter(pl.col("has_data") == 1)
            .group_by(symbol_col)
            .agg(first_seen=pl.col("period").min())
            .sort(["first_seen", symbol_col])[symbol_col]
            .to_list()
        )
    else:
        symbols = coverage_df[symbol_col].unique().sort().to_list()

    if len(symbols) > max_symbols:
        # 沿排序结果均匀抽样，使简化后的坐标轴保持原有形状
        symbols = symbols[:: len(symbols) // max_symbols][:max_symbols]
        coverage_df = coverage_df.filter(pl.col(symbol_col).is_in(symbols))

    pivot_df = coverage_df.pivot(
        values="has_data",
        index="period",
        on=symbol_col,
    ).sort("period")

    # 先将索引补齐成连续的月份范围，再使用矩阵。
    if len(pivot_df):
        full_months = pl.DataFrame(
            {
                "period": pl.datetime_range(
                    pivot_df["period"].min(),
                    pivot_df["period"].max(),
                    interval="1mo",
                    eager=True,
                ).cast(pivot_df["period"].dtype)
            }
        )
        pivot_df = full_months.join(pivot_df, on="period", how="left").fill_null(0).sort("period")

    # 透视表按首次出现的顺序生成列，与 `symbols` 不一定相同。应显式选列，以免横轴标签与其上方各列实际对应的资产错位。
    symbols = [s for s in symbols if s in pivot_df.columns]
    periods = pivot_df["period"].to_list()
    period_labels = [str(p)[:7] for p in periods]  # YYYY-MM 年月格式
    matrix = pivot_df.select(symbols).to_numpy()

    # 绘制热力图：有行情的月份填蓝色，缺失留白，使上市和退市形成的阶梯直观地显示“哪里有数据”。
    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=symbols,
            y=period_labels,
            colorscale=[[0, "white"], [1, COLORS["blue"]]],
            showscale=False,
            hovertemplate="Symbol: %{x}<br>Period: %{y}<br>Has data: %{z}<extra></extra>",
        )
    )

    # 限制图像的像素高度，使横跨数十年的月度面板仍是可读的图块，而非细长的竖条（588 个月 × 15 像素将超过 8000 像素高）。
    fig.update_layout(
        title=title,
        xaxis_title="Symbol",
        yaxis_title="Period",
        height=min(800, max(400, len(periods) * 15)),
        width=min(900, max(600, len(symbols) * 15)),
    )

    return fig, matrix


# %% [markdown]
# <a id="distribution-summary"></a>
#
# ### 分布摘要
#
# 计算描述性统计量并标记极端值。


# %%
def distribution_summary(
    df: pl.DataFrame,
    fields: list[str],
    extreme_threshold: float = 5.0,
) -> pl.DataFrame:
    # 中文说明
    # 计算分布统计量并标记极端值。
    #
    # 参数：
    #     df：输入 DataFrame。
    #     fields：需要汇总的字段。
    #     extreme_threshold：标记极端值的 Z 分数阈值。
    #
    # 返回：
    #     包含汇总统计量的 DataFrame。
    """Compute distribution statistics with extreme value flags.

    Args:
        df: Input DataFrame
        fields: Columns to summarize
        extreme_threshold: Z-score threshold for flagging extremes

    Returns:
        DataFrame with summary statistics
    """
    stats_list = []

    for field in fields:
        if field not in df.columns:
            continue

        col = df[field].drop_nulls()
        if len(col) == 0:
            continue

        # 基本统计量
        stats = {
            "field": field,
            "count": len(col),
            "null_pct": round(100 * df[field].is_null().sum() / len(df), 2),
            "mean": round(col.mean(), 6),
            "std": round(col.std(), 6),
            "min": round(col.min(), 6),
            "q25": round(col.quantile(0.25), 6),
            "median": round(col.median(), 6),
            "q75": round(col.quantile(0.75), 6),
            "max": round(col.max(), 6),
        }

        # 偏度与峰度（为保证稳健性，使用 NumPy 计算）
        arr = col.to_numpy()
        if len(arr) > 2 and np.std(arr) > 0:
            stats["skew"] = round(float(np.mean(((arr - np.mean(arr)) / np.std(arr)) ** 3)), 4)
            stats["kurtosis"] = round(
                float(np.mean(((arr - np.mean(arr)) / np.std(arr)) ** 4) - 3), 4
            )
        else:
            stats["skew"] = 0.0
            stats["kurtosis"] = 0.0

        # 极端值计数
        if stats["std"] > 0:
            z_scores = np.abs((arr - np.mean(arr)) / np.std(arr))
            n_extreme = int(np.sum(z_scores > extreme_threshold))
            stats["n_extreme"] = n_extreme
            stats["pct_extreme"] = round(100 * n_extreme / len(arr), 4)
        else:
            stats["n_extreme"] = 0
            stats["pct_extreme"] = 0.0

        stats_list.append(stats)

    return pl.DataFrame(stats_list)


# %% [markdown]
# <a id="outlier-flags"></a>
#
# ### 异常值标记
#
# 检测违反取值约束的数据和价格尖峰（在一根行情柱内反转）。


# %%
def outlier_flags(
    df: pl.DataFrame,
    price_cols: list[str] | None = None,
    volume_col: str | None = "volume",
    return_col: str | None = None,
    max_return_threshold: float = 2.0,
    high_spike_ratio: float = 1.5,
    low_spike_ratio: float = 0.5,
) -> dict[str, Any]:
    # 中文说明
    # 标记违反取值约束的数据和价格尖峰异常。
    #
    # 参数：
    #     df：输入 DataFrame。
    #     price_cols：需要检查取值约束的价格列。
    #     volume_col：检查是否存在负值的成交量列。
    #     return_col：检查极端跳动的收益率列。
    #     max_return_threshold：可合理接受的最大收益率，以相对前一期价格的比例表示。
    #     high_spike_ratio：最高价超过收盘价的该倍数时标记该行情柱。
    #     low_spike_ratio：最低价低于收盘价的该倍数时标记该行情柱。
    #
    # 返回：
    #     包含异常值计数和示例的字典。
    """Flag domain violations and spike anomalies.

    Args:
        df: Input DataFrame
        price_cols: Price columns to check for domain violations
        volume_col: Volume column to check for negative values
        return_col: Return column to check for extreme spikes
        max_return_threshold: Maximum plausible return, as a fraction of the prior price
        high_spike_ratio: Flag a bar whose high exceeds this multiple of its close
        low_spike_ratio: Flag a bar whose low falls below this multiple of its close

    Returns:
        Dictionary with outlier counts and examples
    """
    results = {"n_rows": len(df), "flags": {}}

    # 检查是否出现负价格
    if price_cols:
        for col in price_cols:
            if col in df.columns:
                n_negative = (df[col] < 0).sum()
                n_zero = (df[col] == 0).sum()
                results["flags"][f"{col}_negative"] = n_negative
                results["flags"][f"{col}_zero"] = n_zero

    # 检查是否出现负成交量
    if volume_col and volume_col in df.columns:
        n_neg_vol = (df[volume_col] < 0).sum()
        results["flags"]["negative_volume"] = n_neg_vol

    # 检查不可能的收益率
    if return_col and return_col in df.columns:
        impossible = df[return_col].abs() > max_return_threshold
        n_impossible = impossible.sum()
        results["flags"]["impossible_returns"] = n_impossible

        if n_impossible > 0:
            examples = df.filter(impossible).head(5)
            results["impossible_return_examples"] = examples.to_dicts()

    # 识别最高、最低和收盘价的列名，也涵盖经换月调整的面板（adj_*）。同一行情柱的各 OHLC 字段共享调整因子，因此调整不会改变下列比值，原始和调整后的面板均可使用相同的阈值。
    def _resolve(*names: str) -> str | None:
        return next((n for n in names if n in df.columns), None)

    hi_col = _resolve("high", "adj_high")
    lo_col = _resolve("low", "adj_low")
    cl_col = _resolve("close", "adj_close")
    if hi_col and lo_col and cl_col:
        high_spike = df[hi_col] > df[cl_col] * high_spike_ratio
        low_spike = df[lo_col] < df[cl_col] * low_spike_ratio
        n_spikes = (high_spike | low_spike).sum()
        results["flags"]["price_spikes"] = n_spikes

    # 汇总标记总数
    results["total_flags"] = sum(results["flags"].values())
    results["passed"] = results["total_flags"] == 0

    return results


# %% [markdown]
# <a id="dataset-registry"></a>
#
# ## 数据集注册表
#
# 集中记录各数据集名称对应的加载函数和元数据。


# %%
def load_dataset_safely(loader_func, *args, **kwargs):
    # 中文说明
    # 尝试加载数据集；若不可用则打印说明并返回 None。
    """Attempt to load a dataset, returning None with message if unavailable."""
    try:
        return loader_func(*args, **kwargs)
    except Exception as e:
        error_type = type(e).__name__
        # 显示文字：警告：无法加载，错误类型为 `{error_type}`
        print(f"  WARNING: Could not load: {error_type}")
        return None


# 定义数据集注册表
DATASET_REGISTRY = {
    "etfs": {
        "loader": load_etfs,
        "time_col": "timestamp",
        "symbol_col": "symbol",
        "freq": "daily",
        "price_cols": ["open", "high", "low", "close"],
        "volume_col": "volume",
        "description": "100 ETFs from Yahoo Finance",
    },
    "us_equities": {
        "loader": load_us_equities,
        "time_col": "timestamp",
        "symbol_col": "symbol",
        "freq": "daily",
        "price_cols": ["open", "high", "low", "close", "adj_close"],
        "volume_col": "volume",
        "description": "3,199 US equities (1962-2018)",
    },
    "crypto_perps": {
        "loader": lambda: load_crypto_perps(frequency="8h"),
        "time_col": "timestamp",
        "symbol_col": "symbol",
        "freq": "8h",
        "price_cols": ["open", "high", "low", "close"],
        "volume_col": "volume",
        "description": "Crypto perpetuals from Binance",
    },
    "crypto_premium": {
        "loader": lambda: load_crypto_premium(frequency="8h"),
        "time_col": "timestamp",
        "symbol_col": "symbol",
        "freq": "8h",
        "price_cols": [
            "premium_index_open",
            "premium_index_high",
            "premium_index_low",
            "premium_index_close",
        ],
        "volume_col": None,
        "description": "Crypto premium index from Binance",
    },
    "cme_futures": {
        "loader": lambda: load_cme_futures(tenors=[0]),
        "time_col": "session_date",
        "symbol_col": "product",
        "freq": "daily",
        # 对调整后的序列运行诊断，这也是下游的规范序列。同一行的 OHLC 共享一个 cum_ratio，调整不影响完整性检查。
        "price_cols": ["adj_open", "adj_high", "adj_low", "adj_close"],
        "volume_col": "volume",
        "description": "CME futures (front month)",
    },
    "fx_pairs": {
        "loader": lambda: load_fx_pairs(frequency="4h"),
        "time_col": "timestamp",
        "symbol_col": "symbol",
        "freq": "4h",
        "price_cols": ["open", "high", "low", "close"],
        "volume_col": "volume",
        "description": "FX pairs from OANDA",
    },
    "firm_characteristics": {
        "loader": load_firm_characteristics,
        "time_col": "timestamp",
        "symbol_col": "symbol",
        "freq": "monthly",
        "price_cols": [],
        "volume_col": None,
        "description": "Chen-Pelger-Zhu firm characteristics",
    },
}

# %% [markdown]
# <a id="per-dataset-diagnostics"></a>
#
# ## 逐个数据集诊断
#
# 对每个可用数据集运行全部诊断，将结果保留给汇总看板。

# %%
diagnostic_results = {}


# %%
def ensure_symbol_alias(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 必要时将规范资产标识符映射为证券代码列。
    """Expose the canonical asset identifier under the symbol name when needed."""
    if "asset" in df.columns and "symbol" not in df.columns:
        return df.with_columns(pl.col("asset").alias("symbol"))
    return df


# %%
def filter_from_start(df: pl.DataFrame, time_col: str, start_value: str) -> pl.DataFrame:
    # 中文说明
    # 按起始日期筛选，妥善处理时区和时间单位的差异。
    """Apply a start-date filter without tripping over timezone/unit differences."""
    start_date = datetime.fromisoformat(start_value).date()
    dtype = df.schema[time_col]
    if dtype == pl.Date:
        return df.filter(pl.col(time_col) >= pl.lit(start_date).cast(pl.Date))
    return df.filter(pl.col(time_col).dt.date() >= pl.lit(start_date).cast(pl.Date))


# %% [markdown]
# <a id="etf-universe"></a>
#
# ### ETF 证券池
#
# 来自 Yahoo Finance 的数据覆盖 9 类资产的 100 只 ETF。重点关注公司行动和证券代码变更造成的复权伪迹。

# %%
etfs = load_dataset_safely(DATASET_REGISTRY["etfs"]["loader"])

if etfs is not None:
    config = DATASET_REGISTRY["etfs"]
    tcol = config["time_col"]
    etfs = ensure_symbol_alias(etfs)
    etfs = filter_from_start(etfs, tcol, ETF_START_DATE)

    # 显示文字：已加载 `{len(etfs):,}` 行，`{etfs['symbol'].n_unique()}` 个证券代码
    print(f"Loaded {len(etfs):,} rows, {etfs['symbol'].n_unique()} symbols")
    # 显示文字：日期范围：`{etfs[tcol].min()}` 至 `{etfs[tcol].max()}`
    print(f"Date range: {etfs[tcol].min()} to {etfs[tcol].max()}")

# %%
if etfs is not None:
    # 索引完整性与重复记录
    idx_check = check_index_integrity(etfs, config["time_col"], config["symbol_col"])
    dupe_check = check_duplicates(
        etfs,
        key_cols=[config["time_col"], config["symbol_col"]],
        value_cols=config["price_cols"],
    )
    # 显示文字：索引完整性：`{('PASSED' if idx_check['passed'] else 'FAILED')}`
    print(f"Index Integrity: {'PASSED' if idx_check['passed'] else 'FAILED'}")
    # 显示文字：重复记录：`{('PASSED' if dupe_check['passed'] else 'FAILED')}`（完全重复 `{dupe_check['exact_duplicates']}`，键重复 `{dupe_check['key_duplicates']}`）
    print(
        f"Duplicates:      {'PASSED' if dupe_check['passed'] else 'FAILED'} "
        f"(exact: {dupe_check['exact_duplicates']}, key: {dupe_check['key_duplicates']})"
    )

# %%
if etfs is not None:
    # 覆盖率与异常值标记
    cov_report = coverage_report(
        etfs,
        config["time_col"],
        config["symbol_col"],
        config["price_cols"] + [config["volume_col"]],
    )
    outliers = outlier_flags(
        etfs,
        price_cols=config["price_cols"],
        volume_col=config["volume_col"],
    )
    print(f"Coverage: {cov_report['overall_coverage_pct']}%")
    print(f"Outliers: {'PASSED' if outliers['passed'] else 'FLAGGED'}")
    for flag, count in outliers["flags"].items():
        if count > 0:
            print(f"  {flag}: {count}")

# %%
if etfs is not None:
    # 分布摘要
    dist_summary = distribution_summary(etfs, config["price_cols"][:3])
    display(dist_summary)

    diagnostic_results["etfs"] = {
        "index": idx_check,
        "duplicates": dupe_check,
        "coverage": cov_report,
        "outliers": outliers,
    }

# %% [markdown]
# ETF 通过索引完整性和重复记录检查，OHLCV 字段几乎完整。若有异常值标记，更可能是 Yahoo Finance 复权造成的伪迹（将拆股比例应用到历史行情），未必是真实的价格异常。

# %% [markdown]
# <a id="us-equities"></a>
#
# ### 美国股票
#
# 这是本次调查中跨度最长的面板，也是唯一没有幸存者偏差的面板。重点关注低价股、拆股和退市事件。加载区间从 `US_EQUITIES_START_DATE` 开始，并未追溯至供应商有数据的第一年。

# %%
us_equities = load_dataset_safely(DATASET_REGISTRY["us_equities"]["loader"])

if us_equities is not None:
    config = DATASET_REGISTRY["us_equities"]
    us_equities = ensure_symbol_alias(us_equities)
    us_equities = filter_from_start(us_equities, "timestamp", US_EQUITIES_START_DATE)

    # 显示文字：已加载 `{len(us_equities):,}` 行，`{us_equities['symbol'].n_unique()}` 个证券代码
    print(f"Loaded {len(us_equities):,} rows, {us_equities['symbol'].n_unique()} symbols")
    # 显示文字：日期范围：`{us_equities['timestamp'].min()}` 至 `{us_equities['timestamp'].max()}`
    print(f"Date range: {us_equities['timestamp'].min()} to {us_equities['timestamp'].max()}")

# %%
if us_equities is not None:
    # 索引完整性
    idx_check = check_index_integrity(us_equities, config["time_col"], config["symbol_col"])
    # 显示文字：索引完整性：`{('PASSED' if idx_check['passed'] else 'FAILED')}`
    print(f"Index Integrity: {'PASSED' if idx_check['passed'] else 'FAILED'}")

    # 重复记录与覆盖率（沿用其他面板的整套检查；这是最大的数据集，也是最需要全面检查的一个）。
    dupe_check = check_duplicates(
        us_equities,
        key_cols=[config["time_col"], config["symbol_col"]],
        value_cols=config["price_cols"],
    )
    cov_report = coverage_report(
        us_equities,
        config["time_col"],
        config["symbol_col"],
        config["price_cols"] + [config["volume_col"]],
    )
    # 显示文字：重复记录：`{('PASSED' if dupe_check['passed'] else 'FAILED')}`（完全重复 `{dupe_check['exact_duplicates']}`，键重复 `{dupe_check['key_duplicates']}`）
    print(
        f"Duplicates:      {'PASSED' if dupe_check['passed'] else 'FAILED'} "
        f"(exact: {dupe_check['exact_duplicates']}, key: {dupe_check['key_duplicates']})"
    )
    print(f"Coverage: {cov_report['overall_coverage_pct']}%")

    # 低价股和极端收益率
    penny = us_equities.filter(pl.col("close") < 1)
    us_equities_ret = us_equities.sort(["symbol", "timestamp"]).with_columns(
        returns=pl.col("close").pct_change().over("symbol")
    )
    extreme_ret = us_equities_ret.filter(pl.col("returns").abs() > 1.0)
    # 显示文字：低价股（收盘价 < $1）：`{len(penny):,}` 行（`{100 * len(penny) / len(us_equities):.1f}`%）
    print(
        f"Penny stocks (close < $1): {len(penny):,} rows ({100 * len(penny) / len(us_equities):.1f}%)"
    )
    # 显示文字：极端收益率（>100%）：`{len(extreme_ret):,}` 行
    print(f"Extreme returns (>100%):   {len(extreme_ret):,} rows")

# %% [markdown]
# <a id="a-one-sided-filter-and-the-column-that-shows-it"></a>
#
# ### 看似双向的过滤条件，如何由拆股列核实
#
# 看到“极端收益率”很容易就把它当作“公司行动”而不再追查。这里本来就有 `split_ratio` 列，无需猜测；实际核对会得出相反的读法。
#
# 原始收益率的下界为 $-1$，因为价格不会跌到零以下。所以看似对称的 $|r| > 1$ 条件**只会在上涨时触发**。并股会使每股价格成倍上升，很容易越过阈值；正向拆股则按比例降低每股价格，无论拆分比例多大都达不到 $-1$。这种拆股无法由该过滤条件捕捉，是规则本身决定的。

# %%
if us_equities is not None:
    splits = us_equities_ret.filter(
        (pl.col("split_ratio") != 1) & pl.col("split_ratio").is_not_null()
    )
    forward = splits.filter(pl.col("split_ratio") > 1)
    reverse = splits.filter(pl.col("split_ratio") < 1)

    # 显示文字：被 |return| > 1.0 标记的行数：`{len(extreme_ret):,}`
    print(f"Rows flagged by |return| > 1.0:  {len(extreme_ret):,}")
    # 显示文字：已标记记录中的最小收益率：`{extreme_ret['returns'].min():+.4f}`
    print(f"  smallest flagged return:      {extreme_ret['returns'].min():+.4f}")
    # 显示文字：其中落在拆股日的记录数：`{splits.filter(pl.col('returns').abs() > 1.0).height:,}`
    print(
        f"  that are a split day:         {splits.filter(pl.col('returns').abs() > 1.0).height:,}"
    )
    # 显示文字：split_ratio != 1 的行数：`{len(splits):,}`
    print(f"\nRows with split_ratio != 1:      {len(splits):,}")
    # 显示文字：正向拆股（比例 > 1）：`{len(forward):,}` 次，当日收益率中位数 `{forward['returns'].median():+.4f}`，过滤器捕捉 `{forward.filter(pl.col('returns').abs() > 1.0).height:,}` 次
    print(
        f"  forward splits (ratio > 1):   {len(forward):,}, "
        f"median same-day return {forward['returns'].median():+.4f}, "
        f"caught by the filter: {forward.filter(pl.col('returns').abs() > 1.0).height:,}"
    )
    # 显示文字：并股（比例 < 1）：`{len(reverse):,}` 次，当日收益率中位数 `{reverse['returns'].median():+.4f}`，过滤器捕捉 `{reverse.filter(pl.col('returns').abs() > 1.0).height:,}` 次
    print(
        f"  reverse splits (ratio < 1):   {len(reverse):,}, "
        f"median same-day return {reverse['returns'].median():+.4f}, "
        f"caught by the filter: {reverse.filter(pl.col('returns').abs() > 1.0).height:,}"
    )

# %% [markdown]
# 已标记收益率的最小值仍是正数，一个数字就说明了全部：没有一行是因为下跌被标记。过滤器能捕捉大多数并股，却几乎捕捉不到正向拆股，尽管这里正向拆股的发生次数远多于并股，约为八比一。
#
# 因此，从“极端收益率”推断“公司行动”的方向有误。多数被标记的行*没有*拆股，绝大多数拆股也*没有*被标记。可推广的做法是：**当数据集直接记录了事件，就从相应列识别，而不要拿另一个指标的阈值去推断**。在认定某个规则是双向的之前，先核对该指标的取值边界。

# %%
if us_equities is not None:
    # 异常值标记
    outliers = outlier_flags(
        us_equities,
        price_cols=["open", "high", "low", "close"],
        volume_col="volume",
    )
    print(f"Outliers: {'PASSED' if outliers['passed'] else 'FLAGGED'}")
    for flag, count in outliers["flags"].items():
        if count > 0:
            print(f"  {flag}: {count}")

    diagnostic_results["us_equities"] = {
        "index": idx_check,
        "duplicates": dupe_check,
        "coverage": cov_report,
        "outliers": outliers,
        "penny_stocks": len(penny),
        "extreme_returns": len(extreme_ret),
        "extreme_return_min": extreme_ret["returns"].min(),
    }

# %% [markdown]
# 美国股票是最需要主动清洗的数据集。应过滤低价股，以免微观结构噪声主导横截面模型。收益率超过阈值的记录则要调查，不能直接删掉：上文显示，它们往往并非表面上疑似的公司行动。完整清洗流程见 `02_preprocessing_pipeline`。

# %% [markdown]
# <a id="coverage-heatmap-us-equities"></a>
#
# ### 美国股票的覆盖热力图
#
# 按时间和资产展示数据可用性。着色单元格代表该月有数据，白色代表缺失。**资产自左向右按首次出现的月份排列**，从而显出规律。如果按字母排序，同一面板会像高低错落的天际线，看不出结构，因为代码的拼写与上市时间无关。

# %%
if us_equities is not None:
    fig, matrix_for_summary = coverage_heatmap(
        us_equities,
        time_col="timestamp",
        symbol_col="symbol",
        value_col="close",
        title="US equities monthly coverage by asset, ordered by first month",
        max_symbols=50,
    )
    # 显示文字：资产（抽样）
    # 显示文字：月份
    fig.update_layout(
        xaxis_title="Asset (sampled)",
        yaxis_title="Month",
    )
    # 显示文字：美国股票样本的月度覆盖网格，月份沿纵轴向上递增，资产按首次交易月份从左向右排列。有数据的资产月份以颜色填充。着色与空白之间的边界呈向右上升的阶梯，每列的起点晚于左侧列。上缘的凹口表示资产在面板结束前已无后续数据。没有一整行全为空白。
    show_plotly_with_alt(
        fig,
        alt=(
            "Monthly coverage grid for a sample of US equities, months running up the "
            "vertical axis and assets ordered left to right by the month each first "
            "traded. Filled cells mark months in which the asset has data. The boundary "
            "between filled and empty is a staircase rising to the right, so each column "
            "begins later than the one to its left. Notches along the top edge mark "
            "assets whose data stops before the panel ends. No row is empty across its "
            "full width."
        ),
    )

# %% [markdown]
# 图上有两点值得细看。**向右上升的阶梯**是上市历史：每列始于该资产的第一个交易月，由于列按这个月份排序，各起点呈阶梯状，而非杂乱散布。**上边缘的不连续**则对应退市：在面板终点之前就中断的列代表已经退出的资产，但它的历史仍在数据里。这正是“无幸存者偏差”的含义，也说明为何必须在每个决策日按当时的信息重建证券池，不能套用今天的指数成分。
#
# 缺少哪些图形同样提供信息，但有两个看似对称的问题，这幅图只能回答其中之一。图中**没有贯穿全宽的空白行**：月份轴以面板自身的起止日期为界，覆盖连续的所有月份。若某个月完全没有交易记录，就会显示为空白行，这里没有出现，说明面板中没有留下整月供应中断或交易所休市的痕迹。
#
# 对列则不能用同样的推理。证券轴只由*出现在数据中*的资产组成，始终缺失的资产根本不会形成一列，更不会以空白列出现。因此图并不能证明“没有资产完全缺失”；要检验这一点，必须另有独立定义的预期证券池用来对照，本篇没有这份清单。下面只统计能够从这里实际观测的事项。
#
# 资产在中途消失又重新出现的内部缺口确实存在，但很少见。绝大部分缺失由资产何时进入、何时退出决定，所以 §7.1 的主要工作是构造证券池，而非填补缺失值。

# %%
# 量化热力图所示现象，使上面的解读可以核实
if us_equities is not None:
    _m = np.nan_to_num(matrix_for_summary.astype(float), nan=0.0)
    _interior = 0
    for _j in range(_m.shape[1]):
        _idx = np.flatnonzero(_m[:, _j] == 1)
        if len(_idx):
            _interior += int((_m[_idx[0] : _idx[-1] + 1, _j] == 0).sum())
    # 显示文字：抽样面板：`{_m.shape[0]}` 个月 × `{_m.shape[1]}` 项资产
    print(f"Sampled panel: {_m.shape[0]} months x {_m.shape[1]} assets")
    # 月份轴连续，因此以下计数确实可能非零；证券轴仅覆盖已观测证券，在这里无法表示“某资产每月均缺失”，所以不拿注定为零的数字充当结果。
    # 显示文字：所有资产均缺失的月份：`{int((_m.sum(axis=1) == 0).sum())}`
    print(f"  Months missing for every asset:       {int((_m.sum(axis=1) == 0).sum())}")
    # 显示文字：首月之后才上市的资产：`{int(sum((1 for j in range(_m.shape[1]) if _m[0, j] == 0)))}`
    print(
        f"  Assets listing after the first month: {int(sum(1 for j in range(_m.shape[1]) if _m[0, j] == 0))}"
    )
    # 显示文字：末月之前就停止出现的资产：`{int(sum((1 for j in range(_m.shape[1]) if _m[-1, j] == 0)))}`
    print(
        f"  Assets ending before the last month:  {int(sum(1 for j in range(_m.shape[1]) if _m[-1, j] == 0))}"
    )
    # 显示文字：内部缺口（中途缺失后重新出现）：`{_interior}` 个单元格
    print(f"  Interior gaps (absent, then back):    {_interior} cells")

# %% [markdown]
# <a id="crypto-perpetuals"></a>
#
# ### 加密资产永续合约
#
# 每周 7 天、每天 24 小时（24/7）交易，每 8 小时结算一次资金费。行情柱应准确对齐 UTC 的 00:00、08:00、16:00。

# %%
crypto_perps = load_dataset_safely(DATASET_REGISTRY["crypto_perps"]["loader"])

if crypto_perps is not None:
    config = DATASET_REGISTRY["crypto_perps"]
    crypto_perps = ensure_symbol_alias(crypto_perps)
    crypto_perps = filter_from_start(crypto_perps, "timestamp", CRYPTO_START_DATE)

    # 显示文字：已加载 `{len(crypto_perps):,}` 行，涵盖 `{crypto_perps['symbol'].n_unique()}` 个不同的合约代码
    print(f"Loaded {len(crypto_perps):,} rows, {crypto_perps['symbol'].n_unique()} symbols")

    idx_check = check_index_integrity(crypto_perps, config["time_col"], config["symbol_col"])
    cov_report = coverage_report(
        crypto_perps,
        config["time_col"],
        config["symbol_col"],
        config["price_cols"],
    )
    hours = crypto_perps["timestamp"].dt.hour()
    aligned = hours.is_in([0, 8, 16]).all()

    # 显示文字：索引完整性：`{('PASSED' if idx_check['passed'] else 'FAILED')}`
    print(f"Index Integrity: {'PASSED' if idx_check['passed'] else 'FAILED'}")
    print(f"Coverage: {cov_report['overall_coverage_pct']}%")
    # 显示文字：8 小时对齐检查：`{('PASSED' if aligned else 'FAILED')}`
    print(f"8-hour alignment: {'PASSED' if aligned else 'FAILED'}")

    diagnostic_results["crypto_perps"] = {
        "index": idx_check,
        "coverage": cov_report,
        "aligned_8h": aligned,
    }

# %% [markdown]
# <a id="crypto-premium-index"></a>
#
# ### 加密资产溢价指数
#
# 用于资金费套利策略的溢价指数，和永续合约一样为 8 小时频率，数值表示现货与期货之间的基差。

# %%
crypto_premium = load_dataset_safely(DATASET_REGISTRY["crypto_premium"]["loader"])

if crypto_premium is not None:
    config = DATASET_REGISTRY["crypto_premium"]
    crypto_premium = ensure_symbol_alias(crypto_premium)
    crypto_premium = filter_from_start(crypto_premium, "timestamp", CRYPTO_START_DATE)

    # 显示文字：已加载 `{len(crypto_premium):,}` 行，涵盖 `{crypto_premium['symbol'].n_unique()}` 个不同的交易品种代码
    print(f"Loaded {len(crypto_premium):,} rows, {crypto_premium['symbol'].n_unique()} symbols")

    idx_check = check_index_integrity(crypto_premium, config["time_col"], config["symbol_col"])
    dist = distribution_summary(crypto_premium, config["price_cols"])
    # 显示文字：索引完整性：`{('PASSED' if idx_check['passed'] else 'FAILED')}`
    print(f"Index Integrity: {'PASSED' if idx_check['passed'] else 'FAILED'}")
    display(dist)

    diagnostic_results["crypto_premium"] = {"index": idx_check}

# %% [markdown]
# 两套加密资产数据都通过了完整性检查。24/7 交易不需要考虑周末休市缺口，但面板期间的退市（币种被交易所下架）会导致覆盖突然下降。

# %% [markdown]
# <a id="cme-futures"></a>
#
# ### CME 期货
#
# 按交易时段对齐的日线，跨合约月换月时保持序列连续。

# %%
cme_futures = load_dataset_safely(DATASET_REGISTRY["cme_futures"]["loader"])

if cme_futures is not None:
    config = DATASET_REGISTRY["cme_futures"]
    cme_futures = filter_from_start(cme_futures, "session_date", CME_FUTURES_START_DATE)

    products = cme_futures["product"].unique().sort().to_list()
    # 显示文字：已加载 `{len(cme_futures):,}` 行，`{len(products)}` 个产品
    print(f"Loaded {len(cme_futures):,} rows, {len(products)} products")
    print(f"Products: {', '.join(products)}")

    idx_check = check_index_integrity(cme_futures, config["time_col"], config["symbol_col"])
    cov_by_product = (
        cme_futures.group_by("product")
        .agg(
            pl.len().alias("n_rows"),
            pl.col("adj_close").is_null().sum().alias("n_null_close"),
        )
        .sort("product")
    )
    # 显示文字：索引完整性：`{('PASSED' if idx_check['passed'] else 'FAILED')}`
    print(f"Index Integrity: {'PASSED' if idx_check['passed'] else 'FAILED'}")
    display(cov_by_product)

    diagnostic_results["cme_futures"] = {"index": idx_check, "n_products": len(products)}

# %% [markdown]
# <a id="fx-pairs"></a>
#
# ### 外汇货币对
#
# 4 小时行情柱应当有周末缺口：市场在美国东部时间周五 17:00 收市，周日 17:00 重开。受夏令时影响，开市时间对应 UTC 的 21:00 或 22:00。因此周日开市时刻及之后的行情属于正常市场数据。周六和周日开市以前的行情处于交易周之外，才值得过滤。

# %%
fx_pairs = load_dataset_safely(DATASET_REGISTRY["fx_pairs"]["loader"])

if fx_pairs is not None:
    config = DATASET_REGISTRY["fx_pairs"]
    fx_pairs = ensure_symbol_alias(fx_pairs)
    fx_pairs = filter_from_start(fx_pairs, "timestamp", FX_START_DATE)

    # 显示文字：已加载 `{len(fx_pairs):,}` 行，`{fx_pairs['symbol'].n_unique()}` 个货币对
    print(f"Loaded {len(fx_pairs):,} rows, {fx_pairs['symbol'].n_unique()} pairs")

    idx_check = check_index_integrity(fx_pairs, config["time_col"], config["symbol_col"])
    # Polars 的 dt.weekday() 遵循 ISO 编号：周一为 1，……，周六为 6，周日为 7。
    FX_REOPEN_HOUR_UTC = 21
    fx_pairs_with_weekday = fx_pairs.with_columns(
        weekday=pl.col("timestamp").dt.weekday(),
        hour=pl.col("timestamp").dt.hour(),
    )
    weekend_data = fx_pairs_with_weekday.filter(pl.col("weekday").is_in([6, 7]))
    reopen_bars = weekend_data.filter(
        (pl.col("weekday") == 7) & (pl.col("hour") >= FX_REOPEN_HOUR_UTC)
    )
    anomalous_weekend = weekend_data.filter(
        (pl.col("weekday") == 6) | (pl.col("hour") < FX_REOPEN_HOUR_UTC)
    )
    cov_report = coverage_report(
        fx_pairs,
        config["time_col"],
        config["symbol_col"],
        config["price_cols"],
    )

    # 显示文字：索引完整性：`{('PASSED' if idx_check['passed'] else 'FAILED')}`
    print(f"Index Integrity: {'PASSED' if idx_check['passed'] else 'FAILED'}")
    # 显示文字：周末行情柱：`{len(weekend_data)}` 根（`{len(reopen_bars)}` 根属于正常的周日重开，`{len(anomalous_weekend)}` 根异常）
    print(
        f"Weekend bars: {len(weekend_data)} "
        f"({len(reopen_bars)} Sunday reopen, expected; "
        f"{len(anomalous_weekend)} anomalous)"
    )
    print(f"Coverage: {cov_report['overall_coverage_pct']}%")

    diagnostic_results["fx_pairs"] = {
        "index": idx_check,
        "coverage": cov_report,
        "weekend_data": len(weekend_data),
        "reopen_bars": len(reopen_bars),
        "anomalous_weekend": len(anomalous_weekend),
    }

# %% [markdown]
# 外汇从美国东部时间周日 17:00 重开后连续交易到周五收市，因此 UTC 周日 21:00 及以后的行情属于预期市场数据。周六和周日白天的行情处于交易周之外，才是应过滤的异常。

# %% [markdown]
# <a id="firm-characteristics"></a>
#
# ### 公司特征
#
# Chen、Pelger 与 Zhu 的学术月度面板含 46 个预先计算好的特征，另有 `ret`、`timestamp` 和 `split` 指示列。数据覆盖由上游规则决定：凡不满足原论文数据可用性要求的行，在发布面板前就被删除。因此保留下来的各列很完整，但相较于直接连接 CRSP 与 Compustat 得到的数据，实际覆盖的*公司—月份*组合明显减少。

# %%
firm_char = load_dataset_safely(DATASET_REGISTRY["firm_characteristics"]["loader"])

if firm_char is not None:
    config = DATASET_REGISTRY["firm_characteristics"]
    firm_char = filter_from_start(firm_char, "timestamp", FIRM_CHARACTERISTICS_START_DATE)

    n_dates = firm_char["timestamp"].n_unique()
    # 显示文字：已加载 `{len(firm_char):,}` 行，`{n_dates}` 个月，`{len(firm_char.columns)}` 列
    print(f"Loaded {len(firm_char):,} rows, {n_dates} months, {len(firm_char.columns)} columns")

    idx_check = check_index_integrity(firm_char, config["time_col"], config["symbol_col"])
    # 显示文字：索引完整性：`{('PASSED' if idx_check['passed'] else 'FAILED')}`
    print(f"Index integrity: {'PASSED' if idx_check['passed'] else 'FAILED'}")
    # 显示文字：`{idx_check['n_symbols']:,}` 家公司，`{idx_check['unique_pairs']:,}` 个不同的公司—月份组合
    print(f"  {idx_check['n_symbols']:,} firms, {idx_check['unique_pairs']:,} unique firm-months")

    # 选取部分列之前先按字母排序，以便复现
    char_cols = sorted(c for c in firm_char.columns if c not in ["timestamp", "split", "ret"])[:10]
    cov_report = coverage_report(firm_char, config["time_col"], None, char_cols)
    # 显示文字：覆盖率（抽取 10 个特征）：`{cov_report['overall_coverage_pct']}`%
    print(f"Coverage (sample of 10 chars): {cov_report['overall_coverage_pct']}%")
    for col, stats in cov_report["worst_columns"][:5]:
        print(f"  {col}: {stats['pct_null']:.1f}% null")

    diagnostic_results["firm_characteristics"] = {
        "index": idx_check,
        "coverage": cov_report,
        "n_characteristics": len(char_cols),
    }

# %% [markdown]
# 抽样特征在列层面完全覆盖，因为上游只保留特征向量有效的公司—月份。代价体现在行数上：大量小盘公司的月份被整行剔除。这才是 §7.1 所说“因可观察的覆盖规则而缺失”的恰当理解。下游笔记本不应尝试重建被剔除的行，而应将该面板视为已经在源头应用了原作者覆盖规则的数据。

# %% [markdown]
# <a id="summary-dashboard"></a>
#
# ## 汇总看板
#
# 横向比较所有数据集。


# %%
def rag_status(
    passed: bool | None, warning_threshold: float | None = None, value: float | None = None
) -> str:
    # 中文说明
    # 将检查的通过或失败转换为红黄绿状态。
    """Convert pass/fail to RAG status."""
    if passed is None:
        return "N/A"
    if passed:
        if warning_threshold is not None and value is not None and value < warning_threshold:
            return "WARN"
        return "OK"
    return "FAIL"


# %%
summary_rows = []

for name, results in diagnostic_results.items():
    row = {"Dataset": name}

    if "index" in results:
        row["Index"] = rag_status(results["index"]["passed"])
    else:
        row["Index"] = "N/A"

    if "duplicates" in results:
        row["Duplicates"] = rag_status(results["duplicates"]["passed"])
    else:
        row["Duplicates"] = "N/A"

    if "coverage" in results:
        cov_pct = results["coverage"]["overall_coverage_pct"]
        passed = cov_pct >= 95
        row["Coverage"] = f"{rag_status(passed, 99, cov_pct)} ({cov_pct}%)"
    else:
        row["Coverage"] = "N/A"

    if "outliers" in results:
        row["Outliers"] = rag_status(results["outliers"]["passed"])
    else:
        row["Outliers"] = "N/A"

    summary_rows.append(row)

summary_df = pl.DataFrame(summary_rows)
summary_df

# %% [markdown]
# 所有数据集都通过索引完整性检查。市场数据（ETF、加密资产、期货和外汇）的覆盖率很高。抽取的公司特征列覆盖完整，但不常见的特征会更稀疏。美国股票中有一批价格尖峰被标为异常；`02_preprocessing_pipeline` 将用取值约束过滤与尖峰检测来处理它们。

# %% [markdown]
# <a id="normality-testing"></a>
#
# ## 正态性检验
#
# **Jarque–Bera 检验**联合检验偏度和峰度是否与正态分布相符。金融收益率通常有厚尾且不对称，因而几乎总会拒绝正态性假设。

# %%
from ml4t.diagnostic.evaluation.distribution.tests import jarque_bera_test

quiet_ml4t_logging()

if "etfs" in diagnostic_results:
    etfs_returns = (
        etfs.sort(["symbol", "timestamp"])
        .with_columns(pl.col("close").pct_change().over("symbol").alias("returns"))
        .filter(pl.col("returns").is_not_null() & pl.col("returns").is_finite())
    )

    spy_returns = etfs_returns.filter(pl.col("symbol") == "SPY")["returns"].to_numpy()
    jb_result = jarque_bera_test(spy_returns)

    # 显示文字：Jarque–Bera 正态性检验（SPY 日收益率）
    print("Jarque-Bera Normality Test (SPY Daily Returns)")
    print(f"  Statistic:       {jb_result.statistic:.1f}")
    print(f"  P-value:         {jb_result.p_value:.2e}")
    print(f"  Skewness:        {jb_result.skewness:.3f}")
    # 显示文字：超额峰度：`{jb_result.excess_kurtosis:.3f}`
    print(f"  Excess Kurtosis: {jb_result.excess_kurtosis:.3f}")
    print(f"  Normal:          {jb_result.is_normal}")

# %% [markdown]
# SPY 日收益率强烈拒绝正态性（$p \approx 0$），主要由超额峰度（厚尾）驱动。该结果支持使用稳健缩放与缩尾处理来处理金融收益率，而非普通 Z 分数标准化。实际的缩尾做法见 `02_preprocessing_pipeline`。

# %% [markdown]
# <a id="stationarity-quick-check"></a>
#
# ### 平稳性快速检查
#
# 价格具有趋势，因此非平稳；收益率通常平稳。这支持使用收益率而非价格作为机器学习特征和标签。第 9 章将正式介绍平稳性检验。

# %%
from ml4t.diagnostic.evaluation.stationarity import analyze_stationarity
from statsmodels.tools.sm_exceptions import InterpolationWarning

warnings.filterwarnings(
    "ignore",
    category=InterpolationWarning,
    module=r"ml4t\.diagnostic\.evaluation\.stationarity\.kpss_test",
)
quiet_ml4t_logging()

if "etfs" in diagnostic_results:
    spy_prices = etfs.filter(pl.col("symbol") == "SPY").sort("timestamp")["close"].to_numpy()

    price_stat = analyze_stationarity(spy_prices)
    return_stat = analyze_stationarity(spy_returns)

    # 显示文字：SPY 价格——综合判定：`{price_stat.consensus}`
    print(f"SPY Prices  - Consensus: {price_stat.consensus}")
    # 显示文字：SPY 收益率——综合判定：`{return_stat.consensus}`
    print(f"SPY Returns - Consensus: {return_stat.consensus}")

# %% [markdown]
# 价格具有单位根，收益率则没有。这是建模通常输入收益率（或差分）而非价格水平的依据。第 9 章将正式介绍时间序列分析，包括 ADF、KPSS 和 Phillips–Perron 检验。
#
# KPSS 通过查表给出 p 值。若统计量超出表格范围，便返回最接近的表列边界值，不进行插值。上面的单元仅对这个模块关闭由此产生的 `InterpolationWarning`：综合判定取决于统计量落在临界值的哪一侧，不取决于 p 值的第四位小数，因此截断不会影响这里解读的结果。

# %% [markdown]
# <a id="key-findings"></a>
#
# ## 主要发现
#
# 本次诊断后，可将数据集分成两组。
#
# **可直接使用**（无需结构性清洗）：
# - **ETF**：OHLCV 覆盖完整，异常标记反映 Yahoo 复权造成的伪迹。
# - **加密资产永续合约与溢价指数**：覆盖完整，时间戳与 8 小时周期对齐。
# - **CME 期货**：各产品的行情柱均按交易时段对齐，没有缺失收盘价。
# - **公司特征**：由其构造方式决定，列层面覆盖完整；下游模型继承原论文的覆盖规则。
#
# **需要主动预处理**（见 `02_preprocessing_pipeline`）：
# 1. **美国股票**：过滤低价股、处理极端收益率、复核价格尖峰。收益率阈值标记的每一行都是*上涨*，因此公司行动应由 `split_ratio` 确认，不能从收益率大小推测；详见前面**美国股票**一节的拆股分析。
# 2. **外汇货币对**：几乎所有周末时间戳都是周日重开时或之后的正常行情，应保留。只有周六和周日白天的行情是应过滤的异常，在 §7.2 的即期与远期分析前处理即可。
#
# 上述两组有意只作定性归纳。下面的单元根据已存诊断结果计算数量，使数字与每次运行一致，不会因写在正文中而过时。

# %% tags=["results"]
us_diag = diagnostic_results.get("us_equities")
if us_diag is not None:
    penny_pct = 100 * us_diag["penny_stocks"] / us_diag["index"]["n_rows"]
    spike_bars = us_diag["outliers"]["flags"].get("price_spikes", 0)
    # 显示文字：美国股票
    print("US equities")
    # 显示文字：低于 $1 的行数：`{us_diag['penny_stocks']:>10,}`（`{penny_pct:.1f}`%）
    print(f"  rows below $1:              {us_diag['penny_stocks']:>10,}  ({penny_pct:.1f}%)")
    # 显示文字：|return| > 1 的行数：`{us_diag['extreme_returns']:>10,}`
    print(f"  rows with |return| > 1:     {us_diag['extreme_returns']:>10,}")
    # 显示文字：其中最小的收益率：`{us_diag['extreme_return_min']:>+10.4f}`
    print(f"  smallest such return:       {us_diag['extreme_return_min']:>+10.4f}")
    # 显示文字：存在价格尖峰的行情柱：`{spike_bars:>10,}`
    print(f"  price-spike bars:           {spike_bars:>10,}")

fx_diag = diagnostic_results.get("fx_pairs")
if fx_diag is not None:
    # 显示文字：外汇货币对
    print("\nFX pairs")
    # 显示文字：周末时间戳：`{fx_diag['weekend_data']:>10,}`
    print(f"  weekend timestamps:         {fx_diag['weekend_data']:>10,}")
    # 显示文字：周日重开，属正常：`{fx_diag['reopen_bars']:>10,}`
    print(f"  Sunday reopen, expected:    {fx_diag['reopen_bars']:>10,}")
    # 显示文字：周六或周日白天：`{fx_diag['anomalous_weekend']:>10,}`
    print(f"  Saturday or Sunday daytime: {fx_diag['anomalous_weekend']:>10,}")

# %% [markdown]
# 下一篇将应用这些清洗步骤，并演示按训练与测试的切分边界进行预处理，以防止信息泄漏。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **索引完整性**是基础：时间单调性和唯一性都必须通过，并且检查必须确实有可能失败。先排序再问数据是否有序，对任何输入都会得到 True。
# 2. **列覆盖不等于面板覆盖**：即使整行缺失，已存在的列仍可报告完整；空值计数只能看见实际存在的行。
# 3. **违反取值约束**（价格或成交量为负）提示数据质量有问题。
# 4. **从记录事件的列识别事件**：`split_ratio` 能直接识别拆股，而 `|return| > 1` 阈值从构造上就是单向的，几乎会漏掉所有正向拆股。
# 5. **交易日历对齐**对外汇（周末）和加密资产（24/7 交易）都很重要。
#
# **接下来**：`02_preprocessing_pipeline` 介绍清洗与尊重数据切分边界的预处理。
# **书中内容**：§7.1 讨论为什么数据质量决定模型质量。
