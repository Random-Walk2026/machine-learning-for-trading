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
# <a id="outcome-choice-and-causal-credibility-in-crypto-funding-premiums"></a>
#
# # 加密资产资金费率溢价：结果变量的选择如何影响因果结论的可信度
#
# **第 15 章：使用机器学习估计因果效应**
# **Docker 镜像**：`ml4t`
# **对应章节**：第 15.2 节讨论结果变量的选择，第 15.3 节介绍验证流程，第 15.4 节（表 15.2）对照两种结果变量。
#
# <a id="purpose"></a>
#
# ## 目的
# 同一种处理作用于两种结果时，因果结论的可信程度可能截然不同。这里的处理是溢价*状态*，并非实际支付的资金费用：永续合约相对现货的溢价高出均值两个标准差以上，形成资金费压力与套利激励。一个结果变量是未来收益，任何影响加密市场的因素都可能影响这个较宽泛的市场变量；另一个是未来溢价回归，资金费机制可以直接作用于它。在估计器、调整集和整套验证方法完全相同的情况下，我们对这两个结果得出了不同结论。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# 完成本笔记本后，你将能够：
# - LO1：在 DoWhy 中指定有向无环图（DAG），读懂它识别出的调整集。
# - LO2：说明处理与结果之间机制的直接程度如何限制因果结论的可信度。
# - LO3：判断对于给定的处理与结果组合，现有控制变量能否合理地阻断它所开启的后门路径。
# - LO4：解读偏 R² 敏感性分析及其报告的稳健性值。
#
# <a id="cross-references"></a>
#
# ## 相关内容
# - **上游**：来自 `data/crypto/download.py` 的加密资产溢价指数与永续合约 OHLCV 数据。
# - **下游**：[`04_dml_crypto_regime`](04_dml_crypto_regime.ipynb) 对相同数据应用 DML，考察跨市场状态的异质性。
# - **相关笔记本**：[`01_library_overview`](01_library_overview.ipynb) 介绍 DoWhy 在本章工具库中的用途。
#
# <a id="data-requirements"></a>
#
# ## 数据要求
# - 8 小时频率的加密资产溢价指数，通过 `load_crypto_premium(frequency="8h")` 加载。
# - 1 小时频率的加密资产永续期货 OHLCV，通过 `load_crypto_perps(frequency="1h")` 加载。
#
# 两者均由 `data/crypto/download.py` 生成。
#
# <a id="causal-design"></a>
#
# ## 因果分析设计
#
# | 结果变量 | 机制 | 主要验证检验 |
# |---|---|---|
# | 未来 24 小时收益 | 间接的情绪与风险渠道 | 样本外稳定性、安慰剂日期平移、收益及溢价回归两种尺度上的负对照、偏 R² 敏感性分析 |
# | 未来 24 小时溢价 | 套利压力的直接渠道 | 样本外稳定性、安慰剂日期平移、收益及溢价回归两种尺度上的负对照、偏 R² 敏感性分析 |
#
# 笔记本末尾列出根据计算结果生成的对照表。
#
# <a id="causal-design-contract"></a>
#
# ## 因果设计的具体约定
#
# | 要素 | 定义 |
# |---|---|
# | 观测单位 | 一根 BTC 8 小时 K 线 |
# | 处理变量 | `extreme_high_premium` = `premium_zscore > 2`（标记溢价状态的二元指标） |
# | 结果变量 | `fwd_return_24h`（3 根 K 线）及 `fwd_premium_change`（3 根 K 线） |
# | 控制变量 | `return_24h`、`volatility_24h`（均向后回看，严格早于处理） |
# | 效应修饰变量 | 本笔记本未使用 |
# | 识别假设 | 在指定的 DAG 下，选择仅取决于可观测因素，没有同期未观测共同原因 |
# | 主要失效情形 | 未观测混杂（情绪冲击）、不恰当的控制变量、处理时点错置 |
# | 估计目标 | 进入极高溢价状态的平均处理效应（ATE），与溢价 z 分数增加一个单位的边际效应不同 |
#
# **前置知识**：工具背景见 [`01_library_overview`](01_library_overview.ipynb)。

# %% [markdown]
# <a id="the-crypto-funding-rate-mechanism"></a>
#
# ## 加密永续合约的资金费率机制
#
# 在永续期货市场上：
# - **溢价** =（永续合约价格 − 现货价格）／现货价格。
# - **资金费率**决定定期支付的资金费用，旨在缩小价差。
# - **溢价偏高** $\rightarrow$ 多头向空头支付资金费用 $\rightarrow$ 多头面临平仓压力。
#
# **两个因果问题**：
# 1. 极高溢价会引起未来**收益**变化吗？这是方向交易者想知道的问题。
# 2. 极高溢价会引起溢价**回归**吗？这是套利者据以行动的问题。
#
# 两个问题的处理相同，区别在于从处理到结果之间还隔着多少其他市场因素。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备工作
#
# 按警告的类别和来源模块过滤三条第三方警告。DoWhy 编译的正则表达式与文档字符串含有未转义的反斜杠，Python 会在导入时警告。用于解析图字符串的 pydot 调用了 pyparsing 已经更名的方法。第三条来自 DoWhy 的 `robustness_value_func` 中不会触发的分支：在默认显著性水平下，该分支会用 `1 / f_critical` 作比较，而 `f_critical` 按构造为零，比较对象因此是无穷大，分支永远不会执行。收敛警告和其他所有数值警告仍会显示。

# %% [markdown]
# <a id="timing-protocol"></a>
#
# ## 时点约定
#
# 这里的因果有效性完全依赖以下顺序：计算每个混杂因素所用的 K 线都必须在测量处理之前收盘，计算每个结果所用的 K 线则在处理之后开始。
#
# ```
# Time:        t-168h         t-24h           t            t+24h
#              |               |              |              |
#              +-- premium_ma -+              |              |
#              +-- premium_std +              |              |
#                              +- return_24h -+              |
#                              +- volatility_24h -+          |
#                                              |              |
#                                    premium_zscore (treatment)
#                                    extreme_high_premium (treatment: z > 2)
#                                              |              |
#                                              +- fwd_return_24h --+
#                                              +- fwd_premium_change -+
#
# Key: All confounders computed BEFORE treatment decision time.
# Outcome is strictly FORWARD-looking from treatment time.
# ```
#
# <!-- ml4t-zh-fence:fc1834994f97c44e -->
# **围栏内容（中文对照）**
#
# ```text
# 时间：       t-168h         t-24h           t            t+24h
#              |               |              |              |
#              +-- premium_ma -+              |              |
#              +-- premium_std +              |              |
#                              +- return_24h -+              |
#                              +- volatility_24h -+          |
#                                              |              |
#                                    premium_zscore（处理）
#                                    extreme_high_premium（处理：z > 2）
#                                              |              |
#                                              +- fwd_return_24h --+
#                                              +- fwd_premium_change -+
#
# 图例：所有混杂因素都在处理决策时点之前计算。
# 结果严格从处理时点向未来衡量。
# ```
# <!-- /ml4t-zh-fence -->

# %%
# 中文说明
# 加密资产溢价的因果推断：演示结果变量的选择为何影响因果结论的可信度。
"""Causal Inference on Crypto Premiums - demonstrate why outcome choice matters for causal credibility."""

import warnings
from datetime import datetime

import dowhy
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import polars as pl
import statsmodels.api as sm
from dowhy import CausalModel
from IPython.display import Markdown, display
from scipy import stats

from data import load_crypto_perps, load_crypto_premium
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# 按类别与模块过滤三条第三方警告；详见上文说明。
warnings.filterwarnings("ignore", category=SyntaxWarning, module=".*dowhy")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="pydot")
warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
    message="divide by zero encountered in scalar divide",
    module=".*linear_sensitivity_analyzer",
)

# 兼容 networkx 3.x（d_separated 已移至 d_separation 下）
if not hasattr(nx.algorithms, "d_separated") and hasattr(
    nx.algorithms.d_separation, "is_d_separator"
):
    nx.algorithms.d_separated = nx.algorithms.d_separation.is_d_separator


# %% tags=["parameters"]
MAX_SYMBOLS = 0
START_DATE = "2019-01-01"
SEED = 42

# %%
set_global_seeds(SEED)

# 显示文字：DoWhy 版本：`{dowhy.__version__}`
print(f"DoWhy version: {dowhy.__version__}")

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置

# %%
# 配置参数，读者可自行调整
N_SAMPLES = 20000
EXTREME_THRESHOLD = 2.0  # z 分数阈值
REFUTATION_SIMULATIONS = 50

# 后门调整集仅声明一次。下方两张 DAG 都从相同的两个控制变量向处理及各自的结果连边，因此识别出相同的调整集，本笔记本所有估计器与诊断都以这两个变量为条件。
CONTROLS = ("return_24h", "volatility_24h")

# 训练集与测试集的划分日期（按时间划分）
TRAIN_END_DATE = "2023-06-30"

rng = np.random.default_rng(SEED)

# %% [markdown]
# <a id="1-load-and-prepare-data"></a>
#
# ## 1. 加载并整理数据

# %%
# 通过标准加载器读取溢价指数（8 小时频率）与 OHLCV（1 小时，之后重采样至 8 小时）
premium = load_crypto_premium(frequency="8h")
ohlcv_1h = load_crypto_perps(frequency="1h")

# 显示文字：溢价数据（8 小时）：`{premium.shape}`
print(f"Premium data (8h): {premium.shape}")
# 显示文字：OHLCV 数据（1 小时）：`{ohlcv_1h.shape}`
print(f"OHLCV data (1h): {ohlcv_1h.shape}")

# %%
# 专门考察 BTC，以便进行清晰的单资产分析
btc_prem = premium.filter(pl.col("symbol") == "BTCUSDT").sort("timestamp")

# 将 1 小时 OHLCV 重采样为 8 小时，以匹配溢价数据的频率
btc_ohlcv_1h = ohlcv_1h.filter(pl.col("symbol") == "BTCUSDT").sort("timestamp")
btc_ohlcv = (
    btc_ohlcv_1h.group_by_dynamic("timestamp", every="8h")
    .agg(
        pl.col("open").first(),
        pl.col("high").max(),
        pl.col("low").min(),
        pl.col("close").last(),
        pl.col("volume").sum(),
    )
    .sort("timestamp")
)

# 按 8 小时时间戳合并溢价与 OHLCV
btc = btc_prem.join(
    btc_ohlcv.select(["timestamp", "close", "volume"]),
    on="timestamp",
    how="inner",
)

# 显示文字：BTC 数据（8 小时）：`{btc.shape}`
print(f"BTC data (8h): {btc.shape}")
# 显示文字：日期范围：`{btc['timestamp'].min()}` 至 `{btc['timestamp'].max()}`
print(f"Date range: {btc['timestamp'].min()} to {btc['timestamp'].max()}")

# %% [markdown]
# <a id="feature-engineering"></a>
#
# ### 特征工程
#
# 构造每个混杂因素所用的 K 线都必须在测量处理前收盘，这由各滚动窗口上的 `shift(1)` 保证。以 8 小时为周期，3 根 K 线覆盖 24 小时，21 根覆盖 7 天。
#
# 本单元还构造两个负对照结果：它们都是 24 小时窗口，窗口终点比处理*早* 48 小时，因此处理不可能影响它们。一个衡量收益，一个衡量溢价变化，为每个主要效应提供各自同量纲的对照。

# %%
# 第 1 步：基础特征
btc = btc.with_columns(
    pl.col("premium_index_close").alias("premium"),
    pl.col("close").pct_change().alias("return_8h"),
)

# 第 2 步：滚动特征（只回看过去）
# 在 8 小时频率下，21 根 K 线 = 7 天，3 根 K 线 = 24 小时
btc = btc.with_columns(
    # 滚动统计量：7 天窗口（21 根 8 小时 K 线），滞后 1 根
    pl.col("premium").shift(1).rolling_mean(window_size=21).alias("premium_ma"),
    pl.col("premium").shift(1).rolling_std(window_size=21).alias("premium_std"),
    # 24 小时收益与波动率：3 根 8 小时 K 线，滞后 1 根
    pl.col("return_8h").shift(1).rolling_sum(window_size=3).alias("return_24h"),
    pl.col("return_8h").shift(1).rolling_std(window_size=3).alias("volatility_24h"),
)

# 第 3 步：处理（在时点 t 测量）和结果（向前看）
btc = btc.with_columns(
    # 时点 t 的溢价 z 分数（处理）
    ((pl.col("premium") - pl.col("premium_ma")) / pl.col("premium_std")).alias("premium_zscore"),
    # 未来溢价变化：从 t 到 t+24h，跨越 3 根 K 线（结果 2：回归）
    (pl.col("premium").shift(-3) - pl.col("premium")).alias("fwd_premium_change"),
    # 未来收益：从 t 到 t+24h，跨越 3 根 K 线（结果 1：收益）
    pl.col("close").pct_change(n=3).shift(-3).alias("fwd_return_24h"),
    # 负对照：每种结果尺度各一个
    pl.col("close").pct_change(n=3).shift(6).alias("past_return_48h"),
    (pl.col("premium").shift(6) - pl.col("premium").shift(9)).alias("past_premium_change_48h"),
)

# 第 4 步：二元处理变量
btc = btc.with_columns(
    (pl.col("premium_zscore") > EXTREME_THRESHOLD).cast(pl.Int32).alias("extreme_high_premium"),
)

# 删除空值
btc = btc.drop_nulls()

# 显示文字：特征工程后的数据形状：`{btc.shape}`
print(f"After feature engineering: {btc.shape}")

# %% [markdown]
# <a id="2-traintest-split"></a>
#
# ## 2. 划分训练集与测试集
#
# 采用第 15.2 节所述、符合处理前信息时序的时间划分。
#
# 结果是未来 24 小时值（3 根 8 小时 K 线），所以截止点以前最后 `HORIZON_BARS` 根 K 线内的训练记录要到测试窗口*之内*才会实现其结果。剔除这段边界区域，所有训练结果就都能在测试期开始之前完全观测。把分割边界转成数据本身的时间戳类型，可避免时间精度或时区不匹配。

# %%
HORIZON_BARS = 3  # 8 小时频率下的未来 24 小时结果
PURGE_HOURS = 8 * HORIZON_BARS

train_end = datetime.fromisoformat(TRAIN_END_DATE)
train_end_lit = pl.lit(train_end).cast(btc["timestamp"].dtype)
purge_boundary_lit = pl.lit(train_end - pd.Timedelta(hours=PURGE_HOURS)).cast(
    btc["timestamp"].dtype
)

# 按时间划分，并按预测期限剔除边界记录：训练行的结果必须在测试期开始前实现。
train_data = btc.filter(pl.col("timestamp") <= purge_boundary_lit)
test_data = btc.filter(pl.col("timestamp") > train_end_lit)

# 用最近的观测截取 N_SAMPLES 条样本，不做随机抽样
if len(test_data) > N_SAMPLES:
    test_data = test_data.tail(N_SAMPLES)

train_sample_size = min(len(train_data), N_SAMPLES)
train_data = train_data.tail(train_sample_size)

# 转换为 pandas 格式，供 DoWhy 使用
df_train = train_data.to_pandas()
df_test = test_data.to_pandas()

# 显示文字：训练集：`{len(df_train):,}` 条观测（截至 `{TRAIN_END_DATE}`），极高溢价占比：`{df_train['extreme_high_premium'].mean():.1%}`
print(
    f"Train: {len(df_train):,} obs (up to {TRAIN_END_DATE}), "
    f"extreme rate: {df_train['extreme_high_premium'].mean():.1%}"
)
# 显示文字：测试集：`{len(df_test):,}` 条观测（`{TRAIN_END_DATE}` 之后），极高溢价占比：`{df_test['extreme_high_premium'].mean():.1%}`
print(
    f"Test:  {len(df_test):,} obs (after {TRAIN_END_DATE}), "
    f"extreme rate: {df_test['extreme_high_premium'].mean():.1%}"
)

# %% [markdown]
# <a id="3-descriptive-statistics-is-there-anything-to-explain"></a>
#
# ## 3. 描述性统计：是否存在值得解释的现象？
#
# 在提出因果问题之前，需要先确定关联是否存在。用训练集拟合 AR(1) 回归，以溢价 z 分数解释未来溢价变化，衡量这种关联；下方的两个回归比例则统计，在任一方向出现极端读数后，24 小时内溢价向均值回归的频率。

# %%
slope, intercept, r, p, se = stats.linregress(
    df_train["premium_zscore"], df_train["fwd_premium_change"]
)

# 显示文字：AR(1)：premium_zscore → fwd_premium_change（训练集）
print("AR(1): premium_zscore -> fwd_premium_change (train)")
# 显示文字：斜率：`{slope:.6f}`，t=`{slope / se:.1f}`，p=`{p:.2e}`，R²=`{r ** 2:.3f}`
print(f"  Slope: {slope:.6f}, t={slope / se:.1f}, p={p:.2e}, R2={r**2:.3f}")

# 回归比例
extreme_high = df_train["premium_zscore"] > EXTREME_THRESHOLD
extreme_low = df_train["premium_zscore"] < -EXTREME_THRESHOLD

if extreme_high.sum() > 0:
    high_reverts = (df_train.loc[extreme_high, "fwd_premium_change"] < 0).mean()
    # 显示文字：极高溢价 → 24 小时内下降：`{high_reverts:.1%}`
    print(f"  Extreme HIGH -> drops in 24h: {high_reverts:.1%}")

if extreme_low.sum() > 0:
    low_reverts = (df_train.loc[extreme_low, "fwd_premium_change"] > 0).mean()
    # 显示文字：极低溢价 → 24 小时内上升：`{low_reverts:.1%}`
    print(f"  Extreme LOW  -> rises in 24h: {low_reverts:.1%}")

# %% [markdown]
# 关联确实存在，而且相当明显。下面要分辨的是：它反映了溢价状态对后续结果的影响，还是同一股力量同时出现在处理和结果中？这个答案又在多大程度上取决于选用了哪个结果变量？

# %% [markdown]
# <a id="4-causal-graph-specification"></a>
#
# ## 4. 指定因果图
#
# 以 DAG 表达我们的领域知识。处理变量 `extreme_high_premium` 具有方向性，表示溢价 z 分数超过阈值。将极高与极低溢价混在一起会导致相互抵消，使用单向指标可以避免这个问题。
#
# ```
#     return_24h ---------> extreme_high_premium
#          |                        |
#          v                        v
#     volatility_24h -----> OUTCOME
# ```
#
# <!-- ml4t-zh-fence:c71b4c77ab1d35c9 -->
# **围栏内容（中文对照）**
#
# ```text
#     return_24h ---------> extreme_high_premium
#          |                        |
#          v                        v
#     volatility_24h -----> 结果变量
# ```
# <!-- /ml4t-zh-fence -->
#
# 两个混杂因素（近期收益和波动率）都影响处理与结果，由此产生的后门路径必须通过调整集阻断。下文的敏感性分析量化的是，还要有多强的*额外*未观测混杂才足以改变结论。

# %%
# 收益结果的 DAG（混杂较多）
graph_returns = """
digraph {
    return_24h -> extreme_high_premium;
    return_24h -> fwd_return_24h;

    volatility_24h -> extreme_high_premium;
    volatility_24h -> fwd_return_24h;

    extreme_high_premium -> fwd_return_24h;
}
"""

# 溢价回归结果的 DAG（机制更直接）
graph_reversion = """
digraph {
    return_24h -> extreme_high_premium;
    return_24h -> fwd_premium_change;

    volatility_24h -> extreme_high_premium;
    volatility_24h -> fwd_premium_change;

    extreme_high_premium -> fwd_premium_change;
}
"""


# %% [markdown]
# 特意不为两个负对照结果画 DAG。二者都早于处理，在正确的图中不应有从 `extreme_high_premium` 指向它们的边。这样一来，DoWhy 的后门识别必然返回零：这条路径是被图本身排除的，结果没有说明数据的情况。第 9 节在相同调整集上使用 OLS 回归直接测量残余关联，作为安慰剂诊断，而非可识别的因果效应。

# %% [markdown]
# <a id="identifying-the-adjustment-set"></a>
#
# ### 识别调整集
#
# DoWhy 的 `identify_effect` 对 DAG 应用后门准则，确定要以哪些变量为条件，才能阻断混杂路径。下方的估计目标列出了识别到的调整集。

# %%
# 用收益的因果图演示识别
model_demo = CausalModel(
    data=df_train,
    treatment="extreme_high_premium",
    outcome="fwd_return_24h",
    graph=graph_returns,
)
estimand_demo = model_demo.identify_effect(proceed_when_unidentifiable=True)
print(estimand_demo)

# %% [markdown]
# 后门调整集是 `{return_24h, volatility_24h}`。这两个可观测混杂因素位于处理和结果之间的非因果路径上。以它们为条件，可阻断虚假关联，同时让因果路径 `extreme_high_premium` $\rightarrow$ `outcome` 保持开放。两张图只有结果变量不同，混杂结构完全一致，因此共用同一调整集。

# %% [markdown]
# <a id="5-causal-analysis-helper-functions"></a>
#
# ## 5. 因果分析辅助函数
#
# 将分析流程拆成三个可复用阶段：估计、反驳检验和敏感性分析。

# %% [markdown]
# <a id="fit-and-estimate"></a>
#
# ### 拟合与估计
#
# 构建 `CausalModel`，以适用后门准则识别估计目标，再利用线性回归估计平均处理效应（ATE）。


# %%
def fit_and_estimate(df, outcome_col, graph):
    # 中文说明
    # 用 DoWhy 的后门准则识别并估计因果效应。
    #
    # 返回由估计结果、估计目标及模型构成的元组（estimate, estimand, model）。
    """Identify and estimate causal effect using DoWhy backdoor criterion.

    Returns (estimate, estimand, model) tuple.
    """
    model = CausalModel(
        data=df,
        treatment="extreme_high_premium",
        outcome=outcome_col,
        graph=graph,
    )
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    estimate = model.estimate_effect(
        estimand,
        method_name="backdoor.linear_regression",
    )
    return estimate, estimand, model


# %% [markdown]
# <a id="hac-standard-errors"></a>
#
# ### HAC 标准误
#
# DoWhy 的 `linear_regression` 估计器报告的是假设独立同分布的标准误。对于 8 小时加密资产序列，滚动窗口构造的混杂因素与相互重叠的前瞻结果都有持续性，因此残差天然存在自相关。对每个 DoWhy 估计，我们还在相同调整集上拟合 OLS 回归，使用 Newey–West HAC 标准误。这样既保留 DoWhy 的教学流程，又提供与数据结构相符的推断。


# %%
def estimate_backdoor_ols_hac(
    df,
    outcome_col,
    treatment_col="extreme_high_premium",
    controls=CONTROLS,
    maxlags=HORIZON_BARS,
):
    # 中文说明
    # 调整后的处理效应及其 HAC（Newey–West）标准误。
    #
    # 滞后阶数默认取 `HORIZON_BARS`，即前瞻结果跨越的 8 小时 K 线数。这是相邻结果发生重叠、其残差按构造相关的窗口长度。点估计在数值精度内与 `backdoor.linear_regression` 一致，但标准误不同。
    """Adjusted treatment effect with HAC (Newey-West) standard errors.

    The lag count defaults to `HORIZON_BARS`, the number of 8-hour bars the forward outcome
    spans, because that is the window over which consecutive outcomes overlap and their
    residuals are correlated by construction. The point estimate matches
    `backdoor.linear_regression` up to numerical precision; the standard error does not.
    """
    cols = [treatment_col, *controls]
    X = sm.add_constant(df[cols])
    y = df[outcome_col]
    model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    return {
        "effect": float(model.params[treatment_col]),
        "se_hac": float(model.bse[treatment_col]),
        "t_hac": float(model.tvalues[treatment_col]),
        "p_hac": float(model.pvalues[treatment_col]),
    }


# %% [markdown]
# <a id="refutation-tests"></a>
#
# ### 反驳检验
#
# 对每个估计运行 DoWhy 的两项反驳检验。**安慰剂处理**检验随机置换处理列，保持边际分布不变，同时打破真正的处理与结果联系：若置换后估计仍然很大，产生该结果的就是处理以外的因素。**随机共同原因**检验在调整集中加入独立的随机抽样变量，该变量不可能混杂任何关系；若估计随之改变，说明它对调整集自身不够稳定。
#
# 两项检验都报告相对于原估计的比例，不给出通过或失败的二元判断。多小才算小，取决于估计自身的标准误，而该比例没有反映标准误。


# %%
def run_refutations(model, estimand, estimate, n_sims=20):
    # 中文说明
    # 运行安慰剂处理与随机共同原因两项反驳检验。
    #
    # 返回按检验名称索引的字典，值为相对于原估计的比率：一个衡量安慰剂效应的绝对大小，另一个衡量加入随机共同原因引起的偏移。两者均无量纲，便于比较两种结果变量。
    """Run the placebo-treatment and random-common-cause refuters.

    Returns a dict mapping test name to a ratio against the original estimate: the placebo
    effect's magnitude, and the shift the random common cause induces. Both are unitless,
    so they compare across the two outcomes.
    """
    denominator = max(abs(estimate.value), 1e-8)

    refute_placebo = model.refute_estimate(
        estimand,
        estimate,
        method_name="placebo_treatment_refuter",
        placebo_type="permute",
        num_simulations=n_sims,
    )
    refute_random = model.refute_estimate(
        estimand,
        estimate,
        method_name="random_common_cause",
        num_simulations=n_sims,
    )
    return {
        "Placebo treatment |effect| / |original|": abs(refute_placebo.new_effect) / denominator,
        "Random common cause |shift| / |original|": abs(refute_random.new_effect - estimate.value)
        / denominator,
    }


# %% [markdown]
# <a id="sensitivity-analysis"></a>
#
# ### 敏感性分析
#
# 第 15.3 节将敏感性问题表述为：*遗漏的混杂因素需要多强，才能推翻结果？* 对线性后门估计，这个问题有闭式解：**稳健性值**是调整可观测变量后，某个未观测混杂因素分别与处理和结果所需达到的偏 $R^2$，使估计降到零（Cinelli 与 Hazlett，2020）。DoWhy 通过 `simulation_method="linear-partial-R2"` 计算这个值。
#
# 使用偏 $R^2$ 才能将两个结果相互比较。它是残余方差的比例，不受结果变量量纲影响；因此以百分比表示的未来收益与以指数点表示的溢价变化可以画在同一轴上。将可观测控制变量作为 `benchmark_common_causes` 传递，还能把假想混杂因素的强度表示为已纳入模型的混杂因素强度的若干倍。


# %%
def run_sensitivity(model, estimand, estimate, benchmark_covariates):
    # 中文说明
    # 线性后门估计的偏 R² 敏感性分析。
    #
    # 返回 DoWhy 的 LinearSensitivityAnalyzer。它的 `stats` 包含稳健性值、在 5% 显著性水平下的稳健性值，以及未经敏感性修正的估计的 t 统计量。`compute_bias_adjusted(r2tu, r2yu)` 返回假设遗漏的混杂因素具有给定强度时所剩的效应估计。
    """Partial-R2 sensitivity analysis for a linear backdoor estimate.

    Returns DoWhy's LinearSensitivityAnalyzer. Its `stats` carry the robustness value, the
    robustness value at the 5% significance level, and the t-statistic of the unadjusted
    estimate; `compute_bias_adjusted(r2tu, r2yu)` returns the estimate an omitted confounder
    of that strength would leave.
    """
    return model.refute_estimate(
        estimand,
        estimate,
        method_name="add_unobserved_common_cause",
        simulation_method="linear-partial-R2",
        benchmark_common_causes=list(benchmark_covariates),
        effect_fraction_on_treatment=[1],
        effect_fraction_on_outcome=[1],
        # 若不关闭这一选项，DoWhy 会自行绘制等高线图并调用 plt.show()；下方图形在同一坐标轴上对两种结果展示同类信息。
        plot_estimate=False,
    )


# %% [markdown]
# <a id="6-analysis-a-returns-as-outcome"></a>
#
# ## 6. 分析 A：以收益为结果
#
# 先检验极高溢价是否会*引起* BTC 未来收益变化。这里的机制是间接的：高溢价反映看涨情绪，而这种情绪也可能通过其他渠道推动收益。

# %%
n_sims = REFUTATION_SIMULATIONS

# 在训练集上估计
est_ret_train, estd_ret_train, model_ret_train = fit_and_estimate(
    df_train, "fwd_return_24h", graph_returns
)
# 在测试集上估计（样本外）
est_ret_test, _, _ = fit_and_estimate(df_test, "fwd_return_24h", graph_returns)

ate_diff_ret = abs(est_ret_train.value - est_ret_test.value) / max(abs(est_ret_train.value), 1e-6)
stable_ret = ate_diff_ret < 0.5

# 显示文字：ATE（训练集）：`{est_ret_train.value:.6f}`
print(f"ATE (train): {est_ret_train.value:.6f}")
# 显示文字：ATE（测试集）：`{est_ret_test.value:.6f}`
print(f"ATE (test):  {est_ret_test.value:.6f}")
# 显示文字：训练与测试之差：`{ate_diff_ret:.1%}` `{('(stable)' if stable_ret else '(unstable)')}`
print(f"Train/test difference: {ate_diff_ret:.1%} {'(stable)' if stable_ret else '(unstable)'}")

# %%
# 在同一调整集上使用 HAC 修正进行推断
hac_ret = estimate_backdoor_ols_hac(df_train, "fwd_return_24h")
# 显示文字：OLS+HAC 效应：`{hac_ret['effect']:.6f}`，标准误：`{hac_ret['se_hac']:.6f}`，t：`{hac_ret['t_hac']:.2f}`，p：`{hac_ret['p_hac']:.3f}`
print(
    f"OLS+HAC effect: {hac_ret['effect']:.6f}, "
    f"SE: {hac_ret['se_hac']:.6f}, "
    f"t: {hac_ret['t_hac']:.2f}, "
    f"p: {hac_ret['p_hac']:.3f}"
)

# %% [markdown]
# DoWhy 的反驳检验从 numpy 的旧版全局随机流中抽样，因此每组反驳检验开始前均重新设置种子。否则，第二个结果的抽样将取决于第一个结果消耗了多少随机数。

# %%
np.random.seed(SEED)
refut_ret = run_refutations(model_ret_train, estd_ret_train, est_ret_train, n_sims)
for test_name, ratio in refut_ret.items():
    print(f"  {test_name}: {ratio:.3f}")

# %%
sens_ret = run_sensitivity(model_ret_train, estd_ret_train, est_ret_train, CONTROLS)
rv_ret = float(sens_ret.stats["robustness_value"])
# 显示文字：未经修正的 t 统计量（独立同分布假设）：`{sens_ret.stats['t_statistic']:.2f}`
print(f"Unadjusted t-statistic (iid): {sens_ret.stats['t_statistic']:.2f}")
# 显示文字：稳健性值：`{rv_ret:.4f}`
print(f"Robustness value: {rv_ret:.4f}")

# %% [markdown]
# 稳健性值回答的问题可以结合读者对加密市场的了解来判断：若某个遗漏混杂因素能同时解释处理和结果各自残余方差的这一比例，估计就会降至零。
#
# 这是拟合过程的代数性质，与抽样不确定性有别。稳健性值取决于处理与结果之间的偏 $R^2$；OLS 拟合通过恒等式 $t^2 / \mathit{df} = R^2 / (1 - R^2)$ 确定它。将独立同分布标准误替换为 HAC 标准误，会改变对估计精度的判断，但不会改变拟合系数或遗漏变量偏差公式所用的残余方差，因而稳健性值也不会变化。
#
# 正由于两者有别，这里没有报告 DoWhy *在某个显著性水平下*的稳健性值。后者关注需要多强的混杂才会使估计在统计上与零无法区分，涉及标准误。上面的 OLS+HAC 回归表明，对相互重叠的 24 小时结果使用独立同分布标准误并不合适。

# %% [markdown]
# <a id="7-analysis-b-premium-reversion-as-outcome"></a>
#
# ## 7. 分析 B：以溢价回归为结果
#
# 接下来检验极高溢价是否会引起溢价*回归*。这里的机制很直接：高溢价触发套利交易，套利者卖出永续合约、买入现货，这两笔交易本身就会推动溢价向零回落。

# %%
# 在训练集上估计
est_rev_train, estd_rev_train, model_rev_train = fit_and_estimate(
    df_train, "fwd_premium_change", graph_reversion
)
# 在测试集上估计（样本外）
est_rev_test, _, _ = fit_and_estimate(df_test, "fwd_premium_change", graph_reversion)

ate_diff_rev = abs(est_rev_train.value - est_rev_test.value) / max(abs(est_rev_train.value), 1e-6)
stable_rev = ate_diff_rev < 0.5

# 显示文字：ATE（训练集）：`{est_rev_train.value:.6f}`
print(f"ATE (train): {est_rev_train.value:.6f}")
# 显示文字：ATE（测试集）：`{est_rev_test.value:.6f}`
print(f"ATE (test):  {est_rev_test.value:.6f}")
# 显示文字：训练与测试之差：`{ate_diff_rev:.1%}` `{('(stable)' if stable_rev else '(unstable)')}`
print(f"Train/test difference: {ate_diff_rev:.1%} {'(stable)' if stable_rev else '(unstable)'}")

# %%
# 在同一调整集上使用 HAC 修正进行推断
hac_rev = estimate_backdoor_ols_hac(df_train, "fwd_premium_change")
# 显示文字：OLS+HAC 效应：`{hac_rev['effect']:.6f}`，标准误：`{hac_rev['se_hac']:.6f}`，t：`{hac_rev['t_hac']:.2f}`，p：`{hac_rev['p_hac']:.3f}`
print(
    f"OLS+HAC effect: {hac_rev['effect']:.6f}, "
    f"SE: {hac_rev['se_hac']:.6f}, "
    f"t: {hac_rev['t_hac']:.2f}, "
    f"p: {hac_rev['p_hac']:.3f}"
)

# %%
np.random.seed(SEED)
refut_rev = run_refutations(model_rev_train, estd_rev_train, est_rev_train, n_sims)
for test_name, ratio in refut_rev.items():
    print(f"  {test_name}: {ratio:.3f}")

# %%
sens_rev = run_sensitivity(model_rev_train, estd_rev_train, est_rev_train, CONTROLS)
rv_rev = float(sens_rev.stats["robustness_value"])
# 显示文字：未经修正的 t 统计量（独立同分布假设）：`{sens_rev.stats['t_statistic']:.2f}`
print(f"Unadjusted t-statistic (iid): {sens_rev.stats['t_statistic']:.2f}")
# 显示文字：稳健性值：`{rv_rev:.4f}`
print(f"Robustness value: {rv_rev:.4f}")

# %% [markdown]
# 稳健性值较大，并不意味着溢价回归的因果结论已可靠无虞。流动性、资金费交易拥挤程度、交易所信用风险及全市场杠杆，都可能同时影响是否进入极端溢价状态及其消退速度，而调整集没有包含其中任何一项。稳健性值限定的是：一个仍能推翻估计的混杂因素，最弱可以弱到什么程度。它给论证设了下限，并未证明论证成立。溢价回归和处理本身也是机械相连的，两者来自同一溢价序列，因此观察到的衰减有一部分只是极端读数后的普通均值回归。

# %% [markdown]
# <a id="8-side-by-side-comparison"></a>
#
# ## 8. 并列比较

# %%
comparison = pd.DataFrame(
    {
        "Metric": [
            "ATE (train)",
            "ATE (test)",
            "OOS drift",
            "Robustness value",
        ],
        "Returns": [
            f"{est_ret_train.value:.6f}",
            f"{est_ret_test.value:.6f}",
            f"{ate_diff_ret:.1%}",
            f"{rv_ret:.4f}",
        ],
        "Reversion": [
            f"{est_rev_train.value:.6f}",
            f"{est_rev_test.value:.6f}",
            f"{ate_diff_rev:.1%}",
            f"{rv_rev:.4f}",
        ],
    }
).set_index("Metric")

display(comparison)

# %% [markdown]
# <a id="how-fast-each-estimate-decays-under-omitted-confounding"></a>
#
# ### 在遗漏混杂因素时，两项估计各自衰减得有多快？
#
# 每条曲线展示某一强度的遗漏混杂因素会使估计剩下多少，用相对于本笔记本实际报告估计值的比例表示。两条曲线都从 1 开始，因为强度为零的混杂不会改变结果；随后各自在自己的稳健性值处穿过零。绘制比例才能把两种结果放在同一坐标轴上，因为两个 ATE 本身相差五倍，而且单位不同。

# %%
confounder_grid = np.linspace(0.0, 0.35, 71)


def bias_adjusted_fraction(analyzer, unadjusted_estimate):
    # 中文说明
    # 沿 r2tu = r2yu 取值，以未经修正的估计为基数，计算偏差修正后估计所占的比例。
    """Bias-adjusted estimate as a fraction of the unadjusted one, along r2tu = r2yu."""
    adjusted = [
        float(analyzer.compute_bias_adjusted(strength, strength)["bias_adjusted_estimate"])
        for strength in confounder_grid
    ]
    return np.asarray(adjusted) / unadjusted_estimate


ret_fraction = bias_adjusted_fraction(sens_ret, est_ret_train.value)
rev_fraction = bias_adjusted_fraction(sens_rev, est_rev_train.value)

fig, ax = plt.subplots(figsize=(8, 5))
# 显示文字：未来收益（间接渠道）
ax.plot(confounder_grid, ret_fraction, color=COLORS["blue"], label="Forward returns (indirect)")
# 显示文字：溢价回归（直接渠道）
ax.plot(
    confounder_grid,
    rev_fraction,
    color=COLORS["copper"],
    linestyle="--",
    label="Premium reversion (direct)",
)
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.8)
ax.axvline(rv_ret, color=COLORS["blue"], linewidth=0.8, alpha=0.6)
ax.axvline(rv_rev, color=COLORS["copper"], linewidth=0.8, alpha=0.6)
ax.set_ylim(-1.0, 1.1)
# 显示文字：遗漏混杂因素与处理、与结果的偏 $R^2$
ax.set_xlabel("Partial $R^2$ of an omitted confounder with treatment and with outcome")
# 显示文字：偏差修正后的 ATE／报告的 ATE
ax.set_ylabel("Bias-adjusted ATE / reported ATE")
# 显示文字：偏差修正后的效应随遗漏混杂强度的变化
ax.set_title("Bias-adjusted effect against omitted-confounder strength")
ax.legend()

# 显示文字：折线图的纵轴为偏差修正后平均处理效应占报告值的比例，横轴为遗漏混杂因素分别与处理和结果之间的偏 R²。两条曲线在左侧均从 1 开始。未来收益曲线陡降，很靠近左边缘就穿过零，随后继续降至明显低于零。溢价回归曲线下降平缓，接近横轴范围右端时才穿过零。每个过零点都有垂线标记。
show_with_alt(
    fig,
    "Line chart of the bias-adjusted average treatment effect as a fraction of the "
    "reported estimate, against the partial R-squared an omitted confounder would have "
    "with both the treatment and the outcome. Both curves start at one on the left. The "
    "forward-returns curve falls steeply and crosses zero very close to the left edge, "
    "continuing well below it. The premium-reversion curve declines gradually and crosses "
    "zero near the right of the range. A vertical line marks each crossing point.",
)

# %% [markdown]
# <a id="9-additional-validation-placebo-date-and-negative-control"></a>
#
# ## 9. 进一步验证：安慰剂日期与负对照
#
# 除上述敏感性分析外，第 15.3 节还介绍两项验证检验。**安慰剂日期检验**将处理分配平移几天，如果效应真实可信，一旦处理的时间放错，效应应该消失。**负对照结果**是处理不可能影响的处理前变量，因此调整后若仍存在关联，反映的是混杂或信息泄漏，而非处理效应。

# %% [markdown]
# <a id="placebo-date-test"></a>
#
# ### 安慰剂日期检验
#
# 将处理（`extreme_high_premium`）向后面的日期平移 21 根 K 线（8 小时频率下为 7 天）。现在每行的处理值都来自一周以前，远在 24 小时机制窗口之外。若原效应具有因果性，安慰剂效应应接近零。

# %%
shift_periods = 21  # 8 小时频率下的 7 天

# 平移处理变量，再次估计两种结果的效应
df_placebo = df_train.copy()
df_placebo["extreme_high_premium"] = df_placebo["extreme_high_premium"].shift(shift_periods)
df_placebo = df_placebo.dropna()

est_placebo_rev, _, _ = fit_and_estimate(df_placebo, "fwd_premium_change", graph_reversion)
est_placebo_ret, _, _ = fit_and_estimate(df_placebo, "fwd_return_24h", graph_returns)

placebo_df = pd.DataFrame(
    {
        "Outcome": ["Forward Returns", "Premium Reversion"],
        "Original ATE": [
            f"{est_ret_train.value:.6f}",
            f"{est_rev_train.value:.6f}",
        ],
        "Placebo ATE (7d shift)": [
            f"{est_placebo_ret.value:.6f}",
            f"{est_placebo_rev.value:.6f}",
        ],
        "Ratio |placebo/original|": [
            f"{abs(est_placebo_ret.value) / max(abs(est_ret_train.value), 1e-8):.1%}",
            f"{abs(est_placebo_rev.value) / max(abs(est_rev_train.value), 1e-8):.1%}",
        ],
    }
).set_index("Outcome")

display(placebo_df)

# %% [markdown]
# 在安慰剂检验中，可信的因果效应应向零缩小，因为提前一周测量的处理没有机制影响当前结果。若安慰剂 ATE 仍接近原值，意味着关联跟随的是序列中持续存在的某种因素，并不依赖处理恰在原定时点出现。两个结果的量纲不同，使用比率更便于解读。

# %% [markdown]
# <a id="negative-control-outcomes"></a>
#
# ### 负对照结果
#
# 为每个主要结果各选一个同量纲的负对照：收益 ATE 使用 `past_return_48h`（一个终点早于处理 48 小时的 24 小时收益）；回归 ATE 使用 `past_premium_change_48h`（同样终点早于处理 48 小时的 24 小时溢价变化）。
#
# 正确的负对照 DAG 不含任何 `extreme_high_premium → past_*` 边，因此 DoWhy 在后门识别时不会赋予因果效应：是*图结构本身*排除了该路径，`fit_and_estimate` 按构造就会返回零。这对于可识别性检验是正确行为，却不能量化数据中仍剩多少*残余关联*。
#
# 为了获得这个诊断量，分别将过去的结果对处理与混杂因素作 OLS 回归，使用 HAC 标准误。若处理系数明显偏离零，说明后门调整并未阻断全部混杂路径，尽管处理在因果上不可能真正影响处理前的结果。

# %%
neg_ret_assoc = estimate_backdoor_ols_hac(df_train, "past_return_48h")
neg_rev_assoc = estimate_backdoor_ols_hac(df_train, "past_premium_change_48h")

neg_ratio_ret = abs(neg_ret_assoc["effect"]) / max(abs(hac_ret["effect"]), 1e-8)
neg_ratio_rev = abs(neg_rev_assoc["effect"]) / max(abs(hac_rev["effect"]), 1e-8)

# 显示文字：收益结果（用 OLS+HAC 衡量负对照关联）：
print("Returns outcome (negative-control association via OLS+HAC):")
# 显示文字：past_return_48h 对处理变量的回归：`{neg_ret_assoc['effect']:.6f}`（标准误 `{neg_ret_assoc['se_hac']:.6f}`，t `{neg_ret_assoc['t_hac']:.2f}`，p `{neg_ret_assoc['p_hac']:.3f}`）
print(
    f"  past_return_48h ~ treatment: {neg_ret_assoc['effect']:.6f} "
    f"(SE {neg_ret_assoc['se_hac']:.6f}, t {neg_ret_assoc['t_hac']:.2f}, "
    f"p {neg_ret_assoc['p_hac']:.3f})"
)
# 显示文字：相对于收益的 OLS+HAC 效应：`{neg_ratio_ret:.1%}`
print(f"  Relative to returns OLS+HAC effect: {neg_ratio_ret:.1%}")
# 显示文字：溢价回归结果（用 OLS+HAC 衡量负对照关联）：
print("Reversion outcome (negative-control association via OLS+HAC):")
# 显示文字：past_premium_change_48h 对处理变量的回归：`{neg_rev_assoc['effect']:.6f}`（标准误 `{neg_rev_assoc['se_hac']:.6f}`，t `{neg_rev_assoc['t_hac']:.2f}`，p `{neg_rev_assoc['p_hac']:.3f}`）
print(
    f"  past_premium_change_48h ~ treatment: {neg_rev_assoc['effect']:.6f} "
    f"(SE {neg_rev_assoc['se_hac']:.6f}, t {neg_rev_assoc['t_hac']:.2f}, "
    f"p {neg_rev_assoc['p_hac']:.3f})"
)
# 显示文字：相对于溢价回归的 OLS+HAC 效应：`{neg_ratio_rev:.1%}`
print(f"  Relative to reversion OLS+HAC effect: {neg_ratio_rev:.1%}")

# %% [markdown]
# 相对于各自的主要效应，两项残余关联都应小到可以忽略。若只有一个结果的比率较大，说明该结果所对应的主要结论仍受未被后门调整阻断的混杂影响。由于 DAG 的结构已排除这条因果路径，应将其解读为安慰剂诊断，而非可识别的因果效应。

# %% [markdown]
# <a id="10-what-separates-the-two-outcomes"></a>
#
# ## 10. 两种结果的差别在哪里？
#
# 两项分析采用完全相同的估计器、调整集和样本。差别在于处理与结果之间隔着多少市场因素，而这正是各项诊断检测到的差异。
#
# <a id="forward-returns"></a>
#
# ### 未来收益
# ```
# market_sentiment -> { premium, returns }   (backdoor path, unmeasured)
#           premium -> returns               (causal path, indirect)
# ```
#
# <!-- ml4t-zh-fence:115e949f361de2c0 -->
# **围栏内容（中文对照）**
#
# ```text
# market_sentiment -> { 溢价，收益 }         （后门路径，未测量）
#           溢价 -> 收益                     （间接因果路径）
# ```
# <!-- /ml4t-zh-fence -->
# 投机性需求、杠杆和风险偏好都可能同时推动资金费溢价与后续收益，构成调整集需要阻断的后门路径。`return_24h` 和 `volatility_24h` 只能代理部分因素，因而这条路径仍有部分开放。负对照检验在处理前收益上发现的残余关联，就是直接证据。
#
# <a id="premium-reversion"></a>
#
# ### 溢价回归
# ```
# premium -> funding pressure -> arbitrage -> premium reversion   (causal path, direct)
# ```
#
# <!-- ml4t-zh-fence:d6a8035cfa408c66 -->
# **围栏内容（中文对照）**
#
# ```text
# 溢价 -> 资金费压力 -> 套利 -> 溢价回归                          （直接因果路径）
# ```
# <!-- /ml4t-zh-fence -->
# 在高溢价状态下，资金费提高了持有永续合约多头的成本，促使交易者卖出永续合约、买入现货，从而压缩溢价。这条路径较短，同样的未观测情绪较难脱离处理单独影响结果。路径也短到带有一定的机械性，因为处理和结果是由同一溢价序列构成的。

# %% [markdown]
# <a id="11-practical-implications"></a>
#
# ## 11. 实践含义
#
# - **先选结果变量，再选估计器。** 选什么结果，决定存在哪些后门路径，以及现有控制变量能否在保留处理自身机制的同时阻断这些路径。宽泛的市场结果可能经调整集遗漏的各种因素开启后门，任何估计器都不能弥补这个问题。
# - **使用针对不同失效原因的检验。** 安慰剂日期平移能发现与时点无关的效应；负对照能发现调整后仍留下的关联；样本外漂移能发现只拟合某一个时期的情况；稳健性值说明多弱的未知混杂因素就足以抹去估计效应。每项检验都看不到其他检验能够发现的一些问题。
# - **结合估计本身的尺度理解样本外漂移。** 当估计值很小时，很大的相对漂移仍可能完全落在标准误的范围内。解读时应与 HAC 标准误对照，不宜使用固定阈值。

# %% [markdown]
# <a id="12-results-summary"></a>
#
# ## 12. 结果汇总

# %%
# 显示文字：训练样本：`{len(df_train):,}`  |  测试样本：`{len(df_test):,}`
print(f"Train samples: {len(df_train):,}  |  Test samples: {len(df_test):,}")
# 显示文字：处理：极高溢价（z > `{EXTREME_THRESHOLD}`）
print(f"Treatment: extreme high premium (z > {EXTREME_THRESHOLD})\n")
# 显示文字：收益：训练集 ATE `{est_ret_train.value:.6f}`，测试集 ATE `{est_ret_test.value:.6f}`，样本外漂移 `{ate_diff_ret:.1%}`，稳健性值 `{rv_ret:.4f}`
print(
    f"Returns   -- ATE train: {est_ret_train.value:.6f}, test: {est_ret_test.value:.6f}, "
    f"OOS drift: {ate_diff_ret:.1%}, robustness value: {rv_ret:.4f}"
)
# 显示文字：溢价回归：训练集 ATE `{est_rev_train.value:.6f}`，测试集 ATE `{est_rev_test.value:.6f}`，样本外漂移 `{ate_diff_rev:.1%}`，稳健性值 `{rv_rev:.4f}`
print(
    f"Reversion -- ATE train: {est_rev_train.value:.6f}, test: {est_rev_test.value:.6f}, "
    f"OOS drift: {ate_diff_rev:.1%}, robustness value: {rv_rev:.4f}"
)

# %% [markdown]
# <a id="reading-the-four-diagnostics-together"></a>
#
# ### 综合解读四项诊断
#
# 没有哪一项诊断能够单独决定比较结果，它们也并非相互独立。下面的单元用上文算出的数值并列报告四项诊断。

# %%
# 显示文字：| 诊断 | 未来收益 | 溢价回归 | 数值较小意味着什么 |
# |---|---|---|---|
# | 样本外漂移 | `{ate_diff_ret:.1%}` | `{ate_diff_rev:.1%}` | 在未用于拟合的数据上，估计仍可复现 |
# | 安慰剂日期比率（平移 7 天） | `{abs(est_placebo_ret.value) / max(abs(est_ret_train.value), 1e-08):.1%}` | `{abs(est_placebo_rev.value) / max(abs(est_rev_train.value), 1e-08):.1%}` | 效应依赖处理在正确时点发生 |
# | 负对照／主要效应 | `{neg_ratio_ret:.1%}` | `{neg_ratio_rev:.1%}` | 调整后，与处理前结果的残余关联很小 |
# | 稳健性值 | `{rv_ret:.4f}` | `{rv_rev:.4f}` | 此项数值*越大越好*：数值较小时，较弱的混杂就足以推翻估计 |
display(
    Markdown(
        "| Diagnostic | Forward returns | Premium reversion | What a smaller number means |\n"
        "|---|---|---|---|\n"
        f"| Out-of-sample drift | {ate_diff_ret:.1%} | {ate_diff_rev:.1%} | "
        "the estimate reproduces on data it was not fitted on |\n"
        f"| Placebo-date ratio (7d shift) | "
        f"{abs(est_placebo_ret.value) / max(abs(est_ret_train.value), 1e-8):.1%} | "
        f"{abs(est_placebo_rev.value) / max(abs(est_rev_train.value), 1e-8):.1%} | "
        "the effect depends on the treatment landing at the right time |\n"
        f"| Negative control / headline | {neg_ratio_ret:.1%} | {neg_ratio_rev:.1%} | "
        "the adjustment leaves little association with a pre-treatment outcome |\n"
        f"| Robustness value | {rv_ret:.4f} | {rv_rev:.4f} | "
        "*larger* is better here: a weaker confounder suffices to overturn a small one |\n"
    )
)

# %% [markdown]
# 四项诊断中，负对照的判断力最强，因为只有负对照结果在设计上就不可能受处理影响。它检出的任何关联都来自残余混杂或信息泄漏，不能解释为微弱但真实的效应。稳健性值也指向同一结论，但两者衡量的内容不同。稳健性值以现有调整正确为前提，考察额外的混杂因素需要多强才能推翻估计；负对照则提供证据，表明现有调整并不充分。负对照并未给出这类混杂因素与处理或结果之间的偏 $R^2$，因此不能把它当作对稳健性值所用度量的实际测量。
#
# 从样本外漂移看，两种结果之间只有程度上的差异。两项估计从训练期到测试期都发生了相当大的变化，按绝对标准衡量，两者都不稳定。两项结论都只以单一资产的短期样本为依据，其中溢价回归的结论相对更站得住脚。
#
# 这四项诊断都不能确立溢价回归效应的因果性。它们排除的是几种具体的失效情形：处理日期错置后仍出现效应，在处理之后发生的结果上也出现效应（译注：原文此处写的是处理先于结果，但按前文的负对照设计，此处应为在处理之前已经实现的结果上也检出关联），结果在样本外消失，以及任意微弱的混杂因素都足以抹去估计效应。因果论证所依靠的是机制本身：资金费提高了持有永续合约多头的成本，使交易者确有动机卖出永续合约、买入现货。各项诊断检验的是观察结果是否与这一机制相符。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **结果变量属于研究设计的一部分。** 两个问题本身都值得研究，差别在于它们开启了多少条后门路径，以及两个控制变量是否足以阻断这些路径。这正是诊断的对象。
# 2. **越贴近机制的结果越容易论证，也越容易得到近乎机械的解释。** 溢价回归与处理非常接近，极端读数后的普通均值回归便能解释其中一部分；这是机制更直接所付出的代价。
# 3. **报告估计通过和未通过哪些检查**，同时报告足以推翻估计的遗漏混杂强度。稳健性值接近零，表示很难将估计效应与数据无法观测的混杂区分。
# 4. **按数据中的依赖结构修正标准误。** 以 8 小时为频率的前瞻结果相互重叠，基于独立同分布假设的标准误因此偏小。这里的每项估计都按结果期限设定 Newey–West 滞后阶数重新计算。
# 5. **混杂因素先于处理，处理先于结果。** 训练窗口的边界要按结果期限剔除记录，确保任何训练数据行的结果都不会在测试期内才实现。
