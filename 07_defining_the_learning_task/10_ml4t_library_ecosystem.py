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

# %%
# 中文说明
# ml4t 库生态系统——第 7-12 章共用的数据加载、特征计算与信号诊断工具。
"""The ml4t Library Ecosystem - unified data, feature, and diagnostic libraries for Chapters 7-12."""

# %% [markdown]
# <a id="the-ml4t-library-ecosystem"></a>
#
# # ml4t 库生态系统
#
# **Docker 镜像**：`ml4t`
#
# **第 7 章：定义学习任务**
# **对应小节**：7.1 数据预处理与编码
#
# <a id="purpose"></a>
#
# ## 本笔记本的用途
#
# 第 7-12 章会反复用到 **ml4t 库生态系统**。本笔记本介绍其中的三个库，分别用于加载数据（`ml4t-data`）、计算特征（`ml4t-engineer`）和评估特征（`ml4t-diagnostic`）。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 通过 `ml4t-data` 提供的统一接口加载数据集
# 2. 在 `ml4t-engineer` 的特征注册表中查找特征并进行计算
# 3. 通过列表、字典或 YAML 配置特征，使计算可以复现
# 4. 将库的计算结果与手工实现对照，验证特征
# 5. 初步了解如何用 `ml4t-diagnostic` 评估特征（完整流程见 `05_signal_evaluation`）
# 6. 判断什么时候适合调用库，什么时候适合自己编写代码
#
# <a id="data-policy"></a>
#
# ## 数据说明
#
# 所有示例均使用**真实的 ETF 数据**，没有使用合成数据。
#
# <a id="prerequisites"></a>
#
# ## 预备知识
#
# - `01_data_quality_diagnostics` 介绍了本笔记本使用的 ETF 数据集结构。
# - 熟悉 Polars 的基础操作（`with_columns`、`over`、`lazy`）。

# %%
from __future__ import annotations

from datetime import datetime

import numpy as np
import polars as pl
from IPython.display import display
from ml4t.diagnostic.signal import analyze_signal
from ml4t.engineer import compute_features
from ml4t.engineer.core.registry import get_registry

from data import load_etfs

# %% tags=["parameters"]
# 生产环境默认值；在持续集成环境中，Papermill 会注入参数来覆盖这些设置
SPY_START_DATE = "2015-01-01"

# %% [markdown]
# <a id="ml4t-data-unified-data-loaders"></a>
#
# ## ml4t-data：统一的数据加载接口
#
# 第 2 章介绍了七个数据集。`data` 模块为它们提供一致的加载接口。每个加载器都返回一个 Polars DataFrame，其中的列使用标准化名称。

# %%
etfs = load_etfs()
# 显示文字：ETF 样本范围：共 `{len(etfs):,}` 行，含 `{etfs['symbol'].n_unique()}` 个证券代码
print(f"ETF universe: {len(etfs):,} rows, {etfs['symbol'].n_unique()} symbols")
print(f"Columns: {etfs.columns}")
# 显示文字：日期范围：从 `{etfs['timestamp'].min()}` 至 `{etfs['timestamp'].max()}`
print(f"Date range: {etfs['timestamp'].min()} to {etfs['timestamp'].max()}")

# %%
# 演示时只选取 SPY
spy = etfs.filter(
    (pl.col("symbol") == "SPY")
    & (pl.col("timestamp") >= datetime.fromisoformat(SPY_START_DATE).date())
).sort("timestamp")

# 显示文字：SPY：共 `{len(spy):,}` 行，始于 `{spy['timestamp'].min()}`，止于 `{spy['timestamp'].max()}`
print(f"SPY: {len(spy):,} rows from {spy['timestamp'].min()} to {spy['timestamp'].max()}")

# %% [markdown]
# <a id="ml4t-engineer-feature-registry"></a>
#
# ## ml4t-engineer：特征注册表
#
# `ml4t-engineer` 提供 120+ 个预先实现的特征。它们使用一致的命名方式，并经过参考实现校验（适用时以 TA-Lib 为参照）。每个特征还附有说明其用法的元数据。

# %%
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
# 注册表中的每项特征都有默认参数、输入要求和文字说明。如果该特征有通用的闭式公式，条目中也会列出。这样的特征约占总数的四分之一。动量和价格变换类特征通常有闭式公式，而依赖估计量的波动率和市场微观结构特征通常没有。通过这些元数据，无须阅读源代码就能查找所需特征并了解其用途。

# %%
for feature_name in ["rsi", "atr", "garman_klass_volatility"]:
    meta = registry.get(feature_name)
    print(f"\n{'=' * 50}")
    print(f"Feature:     {meta.name}")
    print(f"Category:    {meta.category}")
    print(f"Description: {meta.description}")
    print(f"Formula:     {meta.formula or '(not recorded)'}")
    print(f"Parameters:  {meta.parameters}")
    # 显示文字：输入类型：`{meta.input_type}`
    print(f"Input type:  {meta.input_type}")

# %% [markdown]
# <a id="config-driven-feature-computation"></a>
#
# ## 通过配置计算特征
#
# `compute_features()` 接受三种输入形式。下面依次从最简便的写法讲到最便于复现的写法。
#
# 1. **名称列表**：使用默认参数
# 2. **字典列表**：分别为各个特征指定自定义参数
# 3. **YAML 配置**：将配置保存下来，供处理流程重复使用

# %% [markdown]
# <a id="simple-feature-list"></a>
#
# ### 简单的特征列表

# %%
result = compute_features(spy, ["rsi", "sma", "ema", "atr"])

new_cols = [c for c in result.columns if c not in spy.columns]
# 显示文字：已计算 `{len(new_cols)}` 个特征：`{new_cols}`
print(f"Computed {len(new_cols)} features: {new_cols}")
display(result.select(["timestamp", "close"] + new_cols).tail(5))

# %% [markdown]
# <a id="parameterized-features"></a>
#
# ### 为特征指定参数
#
# 使用字典列表，可以明确指定各个特征的参数。每次调用时，每个特征名称对应一个输出列，因此一次调用只能为同一特征指定一组参数。若要计算*同一*指标在多个周期下的取值（多时间尺度分析的常见做法），应对每组参数分别调用一次 `compute_features`，为输出列加上后缀，再合并各组结果。

# %% [markdown]
# 下列每一项都指定了一个特征及其参数。布林带沿用 TA-Lib 的做法，分别设置上、下轨的标准差倍数，因此两条轨道到移动平均线的距离可以不同。

# %%
parameterized = [
    {"name": "rsi", "params": {"period": 10}},
    {"name": "atr", "params": {"period": 20}},
    {"name": "bollinger_bands", "params": {"period": 20, "nbdevup": 2.0, "nbdevdn": 2.0}},
]

result = compute_features(spy, parameterized)

new_cols = [c for c in result.columns if c not in spy.columns]
# 显示文字：按指定参数计算的特征（共 `{len(new_cols)}` 列）：`{', '.join(new_cols)}`
print(f"Parameterized features ({len(new_cols)} columns): {', '.join(new_cols)}")

# %%
# 计算同一指标的多个周期：每个周期单独调用一次，为列名加上后缀后再合并。
rsi_multi = spy.select(["timestamp"])
for period in (10, 21, 63):
    horizon = compute_features(spy, [{"name": "rsi", "params": {"period": period}}])
    rsi_multi = rsi_multi.join(
        horizon.select(["timestamp", pl.col("rsi").alias(f"rsi_{period}")]),
        on="timestamp",
    )

rsi_cols = [c for c in rsi_multi.columns if c != "timestamp"]
# 显示文字：不同周期的 RSI 列：`{rsi_cols}`
print(f"Multi-horizon RSI columns: {rsi_cols}")
display(rsi_multi.tail(5))

# %% [markdown]
# <a id="yaml-configuration-production"></a>
#
# ### YAML 配置（生产环境）
#
# 把特征配置保存在 YAML 中，便可在不同笔记本和案例研究中复现同样的计算。
#
# ```yaml
# features:
#   - name: rsi
#     params:
#       period: 14
#
#   - name: macd
#     params:
#       fast: 12
#       slow: 26
#       signal: 9
#
#   - name: atr
#     params:
#       period: 14
# ```
#
# 加载方式：`compute_features(df, config_path="features.yaml")`

# %% [markdown]
# <a id="validation-library-vs-manual"></a>
#
# ## 验证：将库的计算结果与手工实现对照
#
# 库使用与 TA-Lib 一致的 Wilder 平滑法，而直接编写的简易实现可能按跨度（span）计算指数加权均值（EWM）。下面对照两种实现，了解结果为什么不同。


# %%
def manual_rsi(df: pl.DataFrame, period: int = 14) -> pl.DataFrame:
    # 中文说明
    # 手工计算 RSI，使用按跨度计算的 EWM，而非 Wilder 平滑法。
    """Manual RSI using EWM span (not Wilder's smoothing)."""
    return (
        df.with_columns(pl.col("close").diff().alias("delta"))
        .with_columns(
            pl.when(pl.col("delta") > 0).then(pl.col("delta")).otherwise(0).alias("gain"),
            pl.when(pl.col("delta") < 0).then(-pl.col("delta")).otherwise(0).alias("loss"),
        )
        .with_columns(
            pl.col("gain").ewm_mean(span=period, adjust=False).alias("avg_gain"),
            pl.col("loss").ewm_mean(span=period, adjust=False).alias("avg_loss"),
        )
        .with_columns(
            (100 - 100 / (1 + pl.col("avg_gain") / pl.col("avg_loss"))).alias("rsi_manual"),
        )
    )


manual_result = manual_rsi(spy.select(["timestamp", "close"]))
library_result = compute_features(spy, [{"name": "rsi", "params": {"period": 14}}])

comparison = manual_result.join(
    library_result.select(["timestamp", "rsi"]),
    on="timestamp",
    how="inner",
).select(["timestamp", "rsi_manual", "rsi"])

# 显示文字：RSI 对照（手工实现的 EWM 与库中的 Wilder 平滑法）：
print("RSI comparison (manual EWM vs library Wilder's):")
display(comparison.filter(pl.col("rsi").is_not_null()).tail(10))

# 两列数据的开头都可能因预热窗口而出现 NaN 或 null。在 Polars 中，NaN 与 null 是两种不同的值，求均值前要把两者都排除。
diff = comparison.filter(
    pl.col("rsi").is_not_null()
    & pl.col("rsi").is_not_nan()
    & pl.col("rsi_manual").is_not_null()
    & pl.col("rsi_manual").is_not_nan()
).with_columns((pl.col("rsi") - pl.col("rsi_manual")).abs().alias("abs_diff"))
# 显示文字：平均绝对差：`{diff['abs_diff'].mean():.4f}`
print(f"Mean absolute difference: {diff['abs_diff'].mean():.4f}")
# 显示文字：差异来自平滑方法的选择（按跨度计算的 EWM 与 Wilder 平滑法）。
print("Differences are due to smoothing method (EWM span vs Wilder's).")

# %% [markdown]
# <a id="when-to-use-the-library-vs-manual-code"></a>
#
# ### 什么时候调用库，什么时候手工实现
#
# | 适合使用 ml4t-engineer 的情形 | 适合手工实现的情形 |
# |---|---|
# | 计算标准指标（RSI、MACD、ATR） | 构建自定义阿尔法因子 |
# | 搭建生产流程 | 通过演示讲解原理 |
# | 与 TA-Lib 的结果交叉核验 | 实现非标准的指标变体 |

# %% [markdown]
# <a id="ml4t-diagnostic-feature-evaluation-preview"></a>
#
# ## ml4t-diagnostic：特征评估预览
#
# 第三个库 `ml4t-diagnostic` 衔接特征计算与效果检验。算出特征后，`analyze_signal()` 会检验该特征在横截面上能否预测未来收益，并报告信息系数（因子值与未来收益的秩相关系数）、该系数的 t 统计量，以及分位数组之间的收益差。这里在完整的 ETF 面板上调用一次，演示如何把 `ml4t-engineer` 的输出交给 `ml4t-diagnostic`。笔记本 `05_signal_evaluation` 介绍完整流程，包括信息系数的信息比率（ICIR）、各分位数组收益的单调性、换手率和半衰期。

# %%
# 先在整个 ETF 横截面上计算一个动量因子，再评估其效果。
panel = etfs.sort(["symbol", "timestamp"])
factor = (
    panel.group_by("symbol", maintain_order=True)
    .map_groups(lambda g: compute_features(g, [{"name": "mom", "params": {"period": 21}}]))
    .select(["timestamp", "symbol", pl.col("mom").alias("factor")])
    .drop_nulls()
)
prices = panel.select(["timestamp", "symbol", pl.col("close").alias("price")])

signal = analyze_signal(
    factor,
    prices,
    periods=(1, 5, 21),
    quantiles=5,
    date_col="timestamp",
    asset_col="symbol",
    price_col="price",
    factor_col="factor",
)

# 显示文字：评估覆盖 `{signal.n_assets}` 项资产、`{signal.n_dates:,}` 个日期
print(f"Evaluated on {signal.n_assets} assets over {signal.n_dates:,} dates")
for horizon in ("1D", "5D", "21D"):
    # 显示文字：`{horizon:>3s}`  IC=`{signal.ic[horizon]:+.4f}`  t 统计量=`{signal.ic_t_stat[horizon]:+.2f}`  分位组收益差=`{signal.spread[horizon]:+.4f}`
    print(
        f"  {horizon:>3s}  IC={signal.ic[horizon]:+.4f}  "
        f"t-stat={signal.ic_t_stat[horizon]:+.2f}  "
        f"quantile spread={signal.spread[horizon]:+.4f}"
    )

# %% [markdown]
# 在这组 ETF 上，21 日动量因子的横截面 IC 接近零，t 统计量也没有达到通常采用的显著性门槛。单个原始指标很少能独立预测收益。第 8 至第 12 章将通过特征工程和基于模型的组合方法，把原始特征转化成可用的交易信号。本例着重演示两个库的接口如何衔接：`ml4t-engineer` 生成因子，`ml4t-diagnostic` 评估因子，中间无须另写适配代码。

# %% [markdown]
# <a id="key-polars-patterns-for-feature-engineering"></a>
#
# ## 特征工程中常用的 Polars 写法
#
# 书中大部分特征工程代码都用到了下面三种写法。

# %% [markdown]
# <a id="groupby--rolling-via-over"></a>
#
# ### 用 `.over()` 进行分组滚动计算
#
# Polars 用 `.over()` 表达式来书写窗口函数。这类运算可以并行执行，速度明显快于 pandas 的 `groupby().transform()`。

# %%
multi_symbol = etfs.filter(pl.col("symbol").is_in(["SPY", "QQQ", "IWM"])).sort(
    ["symbol", "timestamp"]
)

features = multi_symbol.with_columns(
    pl.col("close").pct_change().over("symbol").alias("ret_1d"),
    (pl.col("close").pct_change().rolling_std(21).over("symbol") * np.sqrt(252)).alias("vol_21d"),
    pl.col("close").rolling_mean(21).over("symbol").alias("sma_21"),
)

# 显示文字：通过窗口函数计算的特征：
print("Window function features:")
display(features.select(["symbol", "timestamp", "close", "ret_1d", "vol_21d"]).tail(10))

# %% [markdown]
# **写法要点**：把所有变换放在同一次 `with_columns()` 调用中，以便并行执行。切勿将它们拆成多次调用再串起来。

# %% [markdown]
# <a id="asof-joins-point-in-time-matching"></a>
#
# ### ASOF 连接（按当时可得的信息匹配）
#
# ASOF 连接按最接近的时间戳匹配记录。以下任务尤其需要这种匹配：
#
# - 将成交与报价匹配
# - 对齐基本面数据（将公告日期对应到交易日期）
# - 对齐宏观数据（将发布日期对应到交易日期）

# %%
trades = spy.select(["timestamp", "close"]).rename({"close": "trade_price"}).head(1000)

quotes = (
    spy.select(["timestamp", "close"])
    .rename({"close": "quote_price"})
    .with_columns(pl.col("timestamp").cast(pl.Date))
    .head(1000)
)

matched = trades.sort("timestamp").join_asof(
    quotes.sort("timestamp"),
    on="timestamp",
    strategy="backward",
)

# 显示文字：ASOF 连接结果（为每笔成交匹配最近一次报价）：
print("ASOF join result (most recent quote for each trade):")
display(matched.head(5))

# %% [markdown]
# **要求**：两个 DataFrame 都必须按连接键排序。使用 `strategy="backward"` 向过去查找，以确保匹配只用到当时可得的信息。

# %% [markdown]
# <a id="lazy-evaluation-large-file-processing"></a>
#
# ### 惰性求值（处理大文件）
#
# 处理大文件时，`scan_parquet()` 会将筛选条件下推至存储层。这里先用加载器取得数据，再用 `LazyFrame` 演示惰性 API 的写法。

# %%
# 在生产环境中，这一步通常会直接对文件调用 pl.scan_parquet。
spy_lazy = (
    load_etfs(symbols=["SPY"], start_date="2020-01-01")
    .lazy()
    .select(["timestamp", "close", "volume"])
    .with_columns(pl.col("close").pct_change().alias("returns"))
)

result = spy_lazy.collect()
# 显示文字：惰性查询结果：共 `{len(result):,}` 行
print(f"Lazy query: {len(result):,} rows")
# 显示文字：查询计划：
# `{spy_lazy.explain()}`
print(f"\nQuery plan:\n{spy_lazy.explain()}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **ml4t-data** 为七个数据集提供统一的加载接口
# 2. **ml4t-engineer** 通过注册表 API 提供 120+ 个经过验证的特征
# 3. **通过配置驱动计算**（列表、字典、YAML）有助于复现结果
# 4. **ml4t-diagnostic** 通过 `analyze_signal` 对照未来收益评估特征，完整流程见笔记本 `05_signal_evaluation`
# 5. **生产流程使用库**，教学演示或开发自定义因子时手工实现
# 6. **Polars 的常用写法**（`.over()`、ASOF 连接、惰性扫描）支撑整套处理流程
#
# **下一步**：第 8 章的笔记本先手工构建特征，以解释背后的经济逻辑，再在案例研究的处理流程中使用特征注册表。
