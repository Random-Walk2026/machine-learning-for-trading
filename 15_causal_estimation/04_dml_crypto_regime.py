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
# <a id="double-machine-learning-on-crypto-premium-index-with-regime-conditioning"></a>
#
# # 按市场状态分析加密资产溢价指数：双重机器学习
#
# **第 15 章：使用机器学习估计因果效应**
# **Docker 镜像**：`ml4t`
#
# **对应章节**：第 15.4 节介绍 DML，第 15.3 节介绍反驳检验。
#
# <a id="purpose"></a>
#
# ## 目的
# 将双重机器学习用于永续期货溢价：溢价偏高会导致接下来 8 小时的收益改变吗？市场平静与波动剧烈时，答案有何不同？面板中的十九种永续合约共享每一个时间戳，因此笔记本后半部分还要说明：统计修正怎样确定哪些观测在时间上“邻近”？
#
# 调整处理前可观测的控制变量后，目标是估计 14 天溢价 z 分数变化一个单位对下一根 K 线收益的边际效应：
#
# $$\theta = \frac{\partial}{\partial t}\, E[Y(t)] \bigm|_{t = \text{premium z-score}}$$
#
# 分市场状态的估计在每个波动率分层内使用相同的估计目标，得到各子组的平均处理效应（ATE）。这与条件平均处理效应（CATE）不同：CATE 要用一个模型估计异质性，这里则按状态分别拟合。
#
# <a id="causal-design-contract"></a>
#
# ## 因果分析设计
#
# | 要素 | 本笔记本的设定 |
# |---|---|
# | 观测单位 | 加密永续合约面板中的“资产代码 × 8 小时 K 线”（19 个资产代码） |
# | 处理变量 | `premium_zscore_14d`（连续值） |
# | 结果变量 | `fwd_ret_8h`（下一根 K 线的收益） |
# | 控制变量（EconML 中的 W） | `price_vol_14d`、`funding_rate`、`premium_dev_mean_14d`、`premium_vol_72h`、`vol_ratio_short`、`premium_persistence_7d` |
# | 效应修饰变量（X） | 波动率状态（高／低），通过按状态分层的 DML 和单模型中的交互项引入 |
# | 识别假设 | 给定六个控制变量后，选择取决于可观测因素；控制变量严格使用处理前信息构建 |
# | 主要失效情形 | 由溢价衍生的控制变量可能导致不良控制偏差；处理时点与控制变量窗口错位；控制变量未捕捉跨资产传染 |
# | 估计目标 | z 分数变动一个单位的边际效应、各波动率状态内的 ATE，以及 T × 市场状态的交互系数 |
#
# **学习目标**：
# - 在多资产面板上拟合 DML，并报告按 K 线计数的标准误。
# - 分别估计不同波动率状态的处理效应，在一个模型内检验差异。
# - 构建分块置换，使区块实际跨越的时间与标注时长一致。
#
# **方法说明**（依据 Chernozhukov 等，2017）：
# - **WalkForwardCV**：按决策时点交叉拟合，剔除标签重叠样本并设置隔离期。
# - **Driscoll–Kraay 标准误**：先按时间戳汇总回归得分，再应用 Newey–West 核，使同一根 K 线内的十九种永续合约计为一个时期。
# - **在资产内部做分块置换**：保留安慰剂处理变量自身的持续性。
#
# **时点约定**：混杂因素使用 `t` 之前已经知道的预计算特征；处理变量是 `t` 时测量的 `premium_zscore_14d`，结果变量是随后的那根 K 线的收益。
#
# **相关内容**：
# - 第 15 章：[`03_econml_dml`](03_econml_dml.ipynb)（ETF 动量的 DML 分析）。
# - 第 8 章：加密资产溢价特征。
# - 第 14 章：潜在因子市场状态识别。
#
# **前置条件**：DML 方法见 [`03_econml_dml`](03_econml_dml.ipynb)；加密资产溢价数据来自第 2 章的数据流水线。

# %% [markdown]
# <a id="1-setup-and-imports"></a>
#
# ## 1. 准备工作与导入

# %%
# 中文说明
# 按市场状态分析加密资产溢价指数的双重机器学习：估计不同市场状态下的因果效应。
"""Double Machine Learning on Crypto Premium Index with Regime Conditioning: estimate regime-conditional causal effects."""

import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from ml4t.diagnostic.splitters import WalkForwardCV
from plotly.subplots import make_subplots
from sklearn.ensemble import GradientBoostingRegressor

import utils.style  # noqa: F401  # registers + activates the ml4t Plotly template
from case_studies.utils.causal import (
    block_permute,
    empirical_permutation_p,
    manual_dml_timeseries,
)
from utils.modeling import load_modeling_dataset
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# 每次拟合辅助模型时，scikit-learn 都会提示，拟合传入带特征名的数据框，预测传入不带名称的数组。这是 EconML 的内部调用。收敛与数值警告仍会显示。
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.utils.validation")

# 使用 statsmodels 计算 HAC 标准误
import statsmodels.api as sm
from econml.dml import LinearDML
from statsmodels.regression.linear_model import OLS

# %% [markdown]
# <a id="settings-and-what-the-bandwidth-is-derived-from"></a>
#
# ### 参数设置，以及带宽从何而来
#
# 本例中，序列相关修正的带宽有明确依据，不能任意指定。同一资产的相邻观测在计算溢价 z 分数时共享长达 14 天的输入，因此修正要覆盖该窗口，`HAC_LAGS` 将这段时间换算成 8 小时 K 线数。未来收益只跨一根 K 线，不存在重叠，因此与 21 天标签不同，它不会增加所需带宽。

# %% tags=["parameters"]
# 配置参数，读者可修改
CASE_STUDY_ID = "crypto_perps_funding"
PRIMARY_LABEL = "fwd_ret_8h"
MAX_SYMBOLS = 0
SEED = 42
CV_FOLDS = 5
MAX_SAMPLES = 30000  # 数据量过大时按时间截取子样本

# 交叉验证参数
EMBARGO_PERIODS = 3  # 8 小时频率下 3 根 K 线 = 24 小时隔离期
EMBARGO_PCT = 0.01

# 反驳检验参数
N_PLACEBO_PERMUTATIONS = 100
# 置换块长度（以 8 小时 K 线计）。分别试用 1 天、7 天、14 天的区块，使安慰剂能保留 14 天溢价 z 分数处理变量产生的自相关，而不只保留短期依赖。
BLOCK_SIZES = [3, 21, 42]
BLOCK_SIZE_HEADLINE = 21  # 主检验使用 7 天区块（处理信号的一个半衰期）

# 带宽取处理变量自身的窗口长度，单位为 K 线（见上文）
BARS_PER_DAY = 3  # 8 小时 K 线
TREATMENT_WINDOW_DAYS = 14  # premium_zscore_14d（14 天溢价 z 分数）
HAC_LAGS = TREATMENT_WINDOW_DAYS * BARS_PER_DAY

# %%
set_global_seeds(SEED)

# BLOCK_SIZES 与 BLOCK_SIZE_HEADLINE 在参数单元中并列声明，很容易改出不一致：扫描对每种块长度拟合一行，下方主结果取自 BLOCK_SIZE_HEADLINE 指定的那行。将检查放在注入点之后的第一个单元中，既可覆盖 papermill 参数替换，也能在开始耗时的置换之前及时报错。
if BLOCK_SIZE_HEADLINE not in BLOCK_SIZES:
    raise ValueError(
        f"BLOCK_SIZE_HEADLINE={BLOCK_SIZE_HEADLINE} is not one of the block sizes the sweep "
        f"runs ({BLOCK_SIZES}), so the headline row would not exist. Add it to BLOCK_SIZES "
        f"or pick a headline from the grid."
    )

# 显示文字：加密资产溢价指数 DML 配置：
print("DML Crypto Premium Index Configuration:")
# 显示文字：案例研究：`{CASE_STUDY_ID}`
print(f"  Case study: {CASE_STUDY_ID}")
print(f"  Label: {PRIMARY_LABEL}")
# 显示文字：交叉验证折数：`{CV_FOLDS}`
print(f"  CV Folds: {CV_FOLDS}")
# 显示文字：隔离期：`{EMBARGO_PERIODS}` 根 K 线（24 小时）
print(f"  Embargo: {EMBARGO_PERIODS} bars (24h)")

# %% [markdown]
# <a id="2-load-pre-computed-features-from-modeling-pipeline"></a>
#
# ## 2. 从建模流水线加载预计算特征
#
# 用 `load_modeling_dataset()` 加载第 8 章预计算的溢价特征和标签，合并完成后即可分析，无须手动加载 OHLCV 或自行构造混杂变量。只使用真实数据。建模数据集缺失时，笔记本将明确报错，避免无声切换至合成替代数据。

# %%
# 只使用真实数据；加载失败即停止。
mds = load_modeling_dataset(CASE_STUDY_ID, PRIMARY_LABEL, max_symbols=MAX_SYMBOLS)

treatment_col = "premium_zscore_14d"
confounder_cols = [
    "price_vol_14d",
    "funding_rate",
    "premium_dev_mean_14d",
    "premium_vol_72h",
    "vol_ratio_short",
    "premium_persistence_7d",
]

available = set(mds.dataset.columns)
missing = [c for c in [treatment_col] + confounder_cols if c not in available]
if missing:
    raise RuntimeError(
        f"Required columns missing from modeling dataset "
        f"{CASE_STUDY_ID}/{PRIMARY_LABEL}: {missing}. "
        f"Available features: {mds.feature_names[:20]}... "
        f"Rebuild the Ch8 features pipeline for case study '{CASE_STUDY_ID}'."
    )

# %%
# 用已加载的特征构建分析数据框
outcome_col = mds.label_col
date_col = mds.date_col

analysis_cols = [date_col] + mds.entity_cols + [treatment_col, outcome_col] + confounder_cols
df = (
    mds.dataset.select([c for c in analysis_cols if c in available])
    .drop_nulls()
    .sort(date_col)
    .to_pandas()
)

if len(df) > MAX_SAMPLES:
    # 截取最近 MAX_SAMPLES 个不同时间戳，确保横截面完整。若在堆叠的多资产面板上用 iloc 按行取尾部，就会导致时间戳边界处只保留部分资产。
    rows_per_ts = df.groupby(date_col).size().median()
    n_ts = int(np.ceil(MAX_SAMPLES / max(rows_per_ts, 1)))
    keep_ts = df[date_col].drop_duplicates().iloc[-n_ts:]
    df = df[df[date_col].isin(keep_ts)].reset_index(drop=True)
    # 显示文字：从 `{len(keep_ts):,}` 个不同时间戳中选取最近 `{n_ts}` 个（`{len(df):,}` 行）
    print(
        f"Taking most recent {n_ts} timestamps ({len(df):,} rows) "
        f"from {len(keep_ts):,} unique timestamps"
    )

# 按时间戳确定全市场状态，阈值滞后一根 K 线（见上文）。
market_vol = (
    df.groupby(date_col)["price_vol_14d"].median().sort_index().rename("market_vol").to_frame()
)
market_vol["vol_threshold"] = (
    market_vol["market_vol"].shift(1).rolling(168, min_periods=50).median()
)
market_vol["high_vol_regime"] = (market_vol["market_vol"] > market_vol["vol_threshold"]).astype(
    "Int64"
)

df = df.merge(
    market_vol[["high_vol_regime"]],
    left_on=date_col,
    right_index=True,
    how="left",
)
df = df.dropna(subset=["high_vol_regime"]).reset_index(drop=True)
df["high_vol_regime"] = df["high_vol_regime"].astype(int)

# 显示文字：分析数据：`{df.shape[0]:,}` 行
print(f"Analysis data: {df.shape[0]:,} rows")
# 显示文字：日期范围：`{df[date_col].min()}` 至 `{df[date_col].max()}`
print(f"Date range: {df[date_col].min()} to {df[date_col].max()}")
# 显示文字：处理变量：`{treatment_col}`，结果变量：`{outcome_col}`
print(f"Treatment: {treatment_col}, Outcome: {outcome_col}")
print(f"Confounders: {confounder_cols}")
if "symbol" in df.columns:
    # 显示文字：资产数：`{df['symbol'].nunique()}`
    print(f"Assets: {df['symbol'].nunique()}")

# %% [markdown]
# <a id="the-panel-keys"></a>
#
# ### 面板的键
#
# 每行对应一个资产代码的一根 8 小时 K 线，数据框按时间戳排序，因此连续十九行实际上是同一时段的十九种永续合约，而非十九个时段。下文所有需要定义“附近”的修正——标准误、交叉拟合折、隔离期和置换块——都使用下面两个数组，并按决策时点计数。若按行计数，`maxlags` 取十二时，整个带宽甚至未跨出一根 K 线。

# %%
entity_col = mds.entity_cols[0]
decision_times = df[date_col].to_numpy()
entities = df[entity_col].to_numpy()
time_codes = pd.factorize(decision_times, sort=False)[0]

# 显示文字：`{len(df):,}` 行，涵盖 `{len(np.unique(decision_times)):,}` 个决策时点与 `{df[entity_col].nunique()}` 个实体（每根 K 线 `{len(df) / len(np.unique(decision_times)):.0f}` 行）
print(
    f"{len(df):,} rows over {len(np.unique(decision_times)):,} decision times "
    f"and {df[entity_col].nunique()} entities "
    f"({len(df) / len(np.unique(decision_times)):.0f} rows per bar)"
)


def driscoll_kraay(endog, exog, times, maxlags=HAC_LAGS):
    # 中文说明
    # 拟合 OLS，返回带 Driscoll–Kraay 标准误的结果。
    #
    # `cov_type="hac-groupsum"` 先按决策时点汇总回归得分，再应用 Newey–West 核，带宽因此按 K 线而非行计数；同一时段各永续合约的共同变动得到吸收，不会被当作额外的独立时期。这与 `case_studies/utils/causal.py` 对各案例的调用方式相同。
    """Fit OLS and return it with Driscoll-Kraay standard errors.

    `cov_type="hac-groupsum"` aggregates the regression score by decision time before
    applying the Newey-West kernel, so the bandwidth counts bars rather than rows and
    whatever the perpetuals share within one bar is absorbed instead of being counted as
    extra periods. Same call as `case_studies/utils/causal.py` makes for the case studies.
    """
    return (
        OLS(endog, exog)
        .fit()
        .get_robustcov_results(
            cov_type="hac-groupsum",
            time=pd.factorize(times, sort=False)[0],
            maxlags=maxlags,
            use_correction="hac",
            df_correction=False,
        )
    )


# %% [markdown]
# <a id="3-define-treatment-outcome-and-confounders"></a>
#
# ## 3. 定义处理变量、结果和混杂因素

# %%
T = df[treatment_col].values
Y = df[outcome_col].values
X = df[confounder_cols].values
regime = df["high_vol_regime"].values

# 显示文字：因果设定：
print("\nCausal Setup:")
# 显示文字：处理（T）：`{treatment_col}`，范围 [`{T.min():.6f}`，`{T.max():.6f}`]
print(f"  Treatment (T): {treatment_col}, range [{T.min():.6f}, {T.max():.6f}]")
# 显示文字：结果（Y）：`{outcome_col}`，范围 [`{Y.min():.4f}`，`{Y.max():.4f}`]
print(f"  Outcome (Y): {outcome_col}, range [{Y.min():.4f}, {Y.max():.4f}]")
# 显示文字：混杂因素（X）：`{len(confounder_cols)}` 个变量
print(f"  Confounders (X): {len(confounder_cols)} variables")
# 显示文字：市场状态：`{regime.sum():,}` 条高波动记录，`{(1 - regime).sum():,}` 条低波动记录
print(f"  Regime: {regime.sum():,} high-vol, {(1 - regime).sum():,} low-vol")

# %% [markdown]
# <a id="4-naive-estimate-biased"></a>
#
# ## 4. 朴素估计（存在偏差）

# %%
# 显示文字：朴素估计（OLS，忽略混杂因素）……
print("\nNaive Estimate (OLS, ignoring confounders)...")

T_with_const = np.column_stack([np.ones(len(T)), T])

ols_naive_iid = OLS(Y, T_with_const).fit()
naive_effect = float(ols_naive_iid.params[1])
se_naive_iid = float(ols_naive_iid.bse[1])

ols_naive = driscoll_kraay(Y, T_with_const, decision_times)
se_naive_hac = float(np.sqrt(np.asarray(ols_naive.cov_params())[1, 1]))
t_stat_naive = naive_effect / se_naive_hac

# 显示文字：朴素效应：`{naive_effect:.4f}`
print(f"  Naive effect: {naive_effect:.4f}")
print(f"  SE (IID): {se_naive_iid:.4f}")
# 显示文字：标准误（Driscoll–Kraay，`{HAC_LAGS}` 根 K 线）：`{se_naive_hac:.4f}`
print(f"  SE (Driscoll-Kraay, {HAC_LAGS} bars): {se_naive_hac:.4f}")
# 显示文字：标准误放大倍数（DK／IID）：`{se_naive_hac / se_naive_iid:.2f}` 倍
print(f"  SE inflation (DK/IID): {se_naive_hac / se_naive_iid:.2f}x")
# 显示文字：t 统计量（Driscoll–Kraay）：`{t_stat_naive:.2f}`
print(f"  t-stat (Driscoll-Kraay): {t_stat_naive:.2f}")

# %% [markdown]
# <a id="5-dml-with-walk-forward-cv--embargo"></a>
#
# ## 5. 使用前向滚动交叉验证与隔离期的 DML
#
# 使用 `utils.causal` 中的共享函数 `manual_dml_timeseries`。

# %%
# 显示文字：使用前向滚动交叉验证与隔离期进行双重机器学习……
print("\nDouble Machine Learning with walk-forward CV + embargo...")

dml_result = manual_dml_timeseries(
    Y,
    T,
    X,
    n_folds=CV_FOLDS,
    embargo=EMBARGO_PERIODS,
    return_residuals=True,
    groups=decision_times,
    hac_maxlags=HAC_LAGS,
)

dml_effect = dml_result["theta"]
dml_se_iid = dml_result["se_iid"]
dml_se_hac = dml_result["se_hac"]
dml_t_stat = dml_result["t_stat_hac"]
Y_res = dml_result.get("Y_res", np.zeros_like(Y))
T_res = dml_result.get("T_res", np.zeros_like(T))

# 这是剔除控制变量所解释的变动后，处理变量剩余的部分。第二阶段用它解释结果残差，因此它的方差就是估计器的整个分母。
cross_fitted = np.isfinite(Y_res) & np.isfinite(T_res)
treatment_residual_share = float(T_res[cross_fitted].var() / T[cross_fitted].var())

# 显示文字：DML 结果（前向滚动交叉验证，隔离 `{EMBARGO_PERIODS}` 根 K 线）：
print(f"\nDML Results (walk-forward CV with {EMBARGO_PERIODS}-bar embargo):")
# 显示文字：DML 效应：`{dml_effect:.4f}`
print(f"  DML effect: {dml_effect:.4f}")
print(f"  SE (IID): {dml_se_iid:.4f}")
# 显示文字：标准误（Driscoll–Kraay）：`{dml_se_hac:.4f}`
print(f"  SE (Driscoll-Kraay): {dml_se_hac:.4f}")
# 显示文字：标准误放大倍数：`{dml_se_hac / dml_se_iid:.2f}` 倍
print(f"  SE inflation: {dml_se_hac / dml_se_iid:.2f}x")
# 显示文字：t 统计量（Driscoll–Kraay）：`{dml_t_stat:.2f}`
print(f"  t-stat (Driscoll-Kraay): {dml_t_stat:.2f}")
# 显示文字：剔除控制变量影响后保留的处理方差：`{treatment_residual_share:.1%}`（`{cross_fitted.sum():,}` 条交叉拟合记录）
print(
    f"  Treatment variance surviving the controls: {treatment_residual_share:.1%} "
    f"({cross_fitted.sum():,} cross-fitted rows)"
)

# %% [markdown]
# <a id="6-compare-naive-vs-dml"></a>
#
# ## 6. 对比朴素估计与 DML

# %%
bias = naive_effect - dml_effect
bias_pct = bias / abs(dml_effect) * 100 if dml_effect != 0 else 0

comparison_df = pd.DataFrame(
    {
        "Naive": [naive_effect, se_naive_hac, t_stat_naive],
        "DML": [dml_effect, dml_se_hac, dml_t_stat],
    },
    index=["Effect", "SE (Driscoll-Kraay)", "t-stat"],
)
display(comparison_df)

# 显示文字：混杂偏差（朴素估计 − DML）：`{bias:.4f}`（`{bias_pct:+.1f}`%）
print(f"Confounding bias (naive - DML): {bias:.4f} ({bias_pct:+.1f}%)")

# %% [markdown]
# <a id="7-regime-conditional-effects"></a>
#
# ## 7. 不同市场状态下的效应
#
# **估计目标与术语。** 本笔记本的目标是在调整可观测的处理前控制变量后，估计 14 天溢价 z 分数变化一个单位，对下一根 K 线收益的边际效应：
#
# $$
# \theta = \frac{\partial}{\partial t}\, E[Y(t)] \bigm|_{t = \text{premium z-score}}
# $$
#
# 按市场状态分别估计，就是在每个波动率分层中使用这一相同目标，得到的是**子组 ATE**。条件平均处理效应（CATE）指用一个模型（如因果森林、X 学习器）估计个体层面或给定协变量时的异质性。这里是逐状态重复估计，并未拟合一个统一的异质性模型。

# %% [markdown]
# <a id="a-subgroup-is-episodes-so-its-standard-error-needs-the-whole-grid"></a>
#
# ### 子组由若干不连续时段组成，标准误需要完整的时间网格
#
# 下面的两次拟合都在各自状态内重新估计所有部分，包括辅助模型。这相当于采用不同于全样本的估计器，而非仅用同一个估计器减少几行数据。这一特点使它们值得考察，却也打断了时间网格。
#
# 一种状态对应一组**持续时段**，不一定是一个连续区间。市场会反复进入和退出高波动状态；下方单元会打印各状态有多少个时段、各持续多久。如果只传入某状态自己的时间戳，协方差估计器会把它们连续编号，前一时段的最后一根 K 线与下一时段的第一根 K 线就会被视作邻居，无论实际隔了多久。带宽 `HAC_LAGS` 因而数的是*保留下来*的 K 线，可能跨越该状态并未出现的数周。
#
# 因此，交叉拟合在状态内部完成，标准误则在完整网格上计算。把结果残差和处理残差放回原来所属的 K 线，其余 K 线均填零。零对于该时段的汇总得分没有贡献，符合该状态未发生时的情况；而全零行既不改变 `X'X` 也不改变 `X'y`，故斜率保持不变，只修正本应修正的部分。每次拟合都并列打印过滤网格与完整网格的结果。
#
# 状态间的**差异**仍由下文的交互模型估计。后者对全样本拟合一次回归，无须使用上述填补。

# %%
# 显示文字：按状态估计处理效应（波动率分层 ATE）……
print("\nRegime-Conditional Treatment Effects (Regime-Stratified ATE)...")

low_vol_mask = regime == 0
high_vol_mask = regime == 1

# 时段结构：一次状态持续期由连续处于该状态的时间戳组成，向前或向后都无法再纳入一个属于该状态的相邻时间戳。
regime_by_time = pd.Series(regime, index=decision_times).groupby(level=0).first().sort_index()
episode_id = (regime_by_time != regime_by_time.shift()).cumsum()
episode_lengths = regime_by_time.groupby([regime_by_time, episode_id]).size()
for label, name in ((0, "Low"), (1, "High")):
    # 缩小 MAX_SAMPLES 时，可能有一种状态完全没有记录，因为生成波动率标签前必须先有 50 个历史时间戳用于确定阈值。
    if label not in episode_lengths.index.get_level_values(0):
        # 显示文字：`{name}` 波动状态：本样本中有 0 个时段
        print(f"  {name}-vol regime: 0 episodes in this sample")
        continue
    lengths = episode_lengths.loc[label]
    # 显示文字：`{name}` 波动状态：`{len(lengths)}` 个时段，时长中位数 `{lengths.median():.0f}` 根 K 线，最长 `{lengths.max()}` 根
    print(
        f"  {name}-vol regime: {len(lengths)} episodes, "
        f"median {lengths.median():.0f} bars, longest {lengths.max()} bars"
    )


def regime_effect(mask, name):
    # 中文说明
    # 在一个状态内部交叉拟合，再在完整时间网格上求标准误。
    #
    # 一种状态由多个时段组成，中间夹有另一状态的 K 线。若把筛选后的时间戳传给标准误计算，剔除区间两端的 K 线会变成相邻，带宽 42 数的是 42 根*保留下来*的 K 线，日历跨度可能长达数月。因此，将两组残差放回完整网格，该状态未出现时填零。零得分不会为该根 K 线的汇总增加任何贡献，正好反映该状态不活跃的情况，核函数也恢复按真实经过的 K 线计数。填补全零行既不改变 X'X 也不改变 X'y，斜率不变，只有标准误会变，正是我们希望达到的效果。
    #
    # `manual_dml_timeseries` 运行的第二阶段是 `Y_res = alpha + theta * T_res`。采用扩展窗口时，交叉拟合残差的均值不一定为零，所以需要截距。填补后的设计矩阵必须把截距保留为单独一列：子组拟合使用的行取一，其余取零，才能由相同行估计相同的两个系数，否则比较的就不是同一个回归。未落入任何测试折的行返回 NaN，也通过这一列排除。
    #
    # 下面两项检查都按 K 线数计数。该面板中某状态的 150 行只有约八根 K 线，既不足以完成带隔离期的五折拟合，更远远不足以支持 42 根 K 线带宽的核；即使通过拟合前的检查，交叉拟合也仍可能全部返回 NaN。不可用的子组必须返回 NaN，否则全零设计也能顺利拟合，返回恰为零的效应与恰为零的标准误，把原本无法估计的情形伪装成精确估计的零效应。
    """Cross-fit within one regime, then take the standard error on the full time grid.

    A regime is a set of episodes with the other regime's bars between them. Handing the
    filtered timestamps to the standard-error step makes the bars either side of a removed
    stretch adjacent, so a bandwidth of 42 counts 42 *retained* bars and can reach across
    months of calendar time. The residualized pair comes back on the full grid instead,
    zero wherever this regime was not active: a zero score adds nothing to that bar's
    aggregate, which is what an inactive bar contributes, and the kernel counts bars again.
    The slope is unchanged by the padding - a zero row moves neither X'X nor X'y - so only
    the standard error moves, which is the point.

    The second stage `manual_dml_timeseries` runs is `Y_res = alpha + theta * T_res`, with
    the intercept there because cross-fitting residuals need not be mean zero under an
    expanding window. The padded design has to carry that intercept as a column rather than
    drop it, or the two regressions being compared are not the same regression: it is one on
    the rows the subgroup fit used, zero everywhere else, so the same rows estimate the same
    two coefficients. Rows in no test fold come back NaN and are left out by the same column.

    Both guards below count bars, not rows. A regime of 150 rows is eight bars of this
    panel, too few for five folds with an embargo and far too few for a kernel with a
    42-bar bandwidth, and cross-fitting can still come back all-NaN from a regime that
    clears the pre-fit guard. An unusable subgroup has to return NaN: a design of zeros
    fits without complaint and reports an effect of exactly zero with a standard error of
    exactly zero, which reads as a perfectly estimated null where there is no estimate.
    """
    if np.unique(decision_times[mask]).size <= HAC_LAGS:
        # 显示文字：`{name}`：
        #     K 线数少于带宽要求的 `{HAC_LAGS}` 根
        print(f"\n  {name}:\n    Fewer bars than the {HAC_LAGS}-bar bandwidth")
        return float("nan"), float("nan"), float("nan")

    fit = manual_dml_timeseries(
        Y[mask],
        T[mask],
        X[mask],
        n_folds=CV_FOLDS,
        embargo=EMBARGO_PERIODS,
        groups=decision_times[mask],
        hac_maxlags=HAC_LAGS,
        return_residuals=True,
    )
    # 截距列在子组拟合使用的行取一，其余位置取零；见上方文档字符串。
    used = np.zeros(len(decision_times), dtype=bool)
    used[mask] = np.isfinite(fit["Y_res"]) & np.isfinite(fit["T_res"])
    y_full = np.zeros(len(decision_times))
    t_full = np.zeros(len(decision_times))
    used_bars = np.unique(decision_times[used]).size
    if used_bars <= HAC_LAGS:
        # 显示文字：`{name}`：
        #     交叉拟合后剩余 `{used_bars}` 根可用 K 线，少于带宽要求的 `{HAC_LAGS}` 根
        print(
            f"\n  {name}:\n    Cross-fitting left {used_bars} usable bars, fewer than the "
            f"{HAC_LAGS}-bar bandwidth"
        )
        return float("nan"), float("nan"), float("nan")

    y_full[used] = fit["Y_res"][used[mask]]
    t_full[used] = fit["T_res"][used[mask]]
    design = np.column_stack([used.astype(float), t_full])
    model = driscoll_kraay(y_full, design, decision_times)
    effect, se, t_stat = float(model.params[1]), float(model.bse[1]), float(model.tvalues[1])

    print(f"\n  {name}:")
    # 显示文字：效应：`{effect:.4f}`（t=`{t_stat:.2f}`，标准误=`{se:.4f}`）
    print(f"    Effect: {effect:.4f} (t={t_stat:.2f}, SE={se:.4f})")
    # 显示文字：如果使用过滤后的网格，标准误为 `{fit['se_hac']:.4f}`；该网格按保留的 K 线计数，未反映实际经过的时段
    print(
        f"    Standard error on the filtered grid would be {fit['se_hac']:.4f}, "
        f"which counts retained bars rather than elapsed ones"
    )
    return effect, se, t_stat


effect_low, se_low_hac, t_low = regime_effect(low_vol_mask, "Low Volatility Regime")
effect_high, se_high_hac, t_high = regime_effect(high_vol_mask, "High Volatility Regime")

# %%
# 这里近似假定子组独立，更合适的处理见下文交互模型。
effect_diff = effect_high - effect_low
se_diff_independent = np.sqrt(se_low_hac**2 + se_high_hac**2)
t_diff_independent = (
    effect_diff / se_diff_independent
    if np.isfinite(effect_diff) and se_diff_independent > 0
    else float("nan")
)

# 显示文字：状态差异（独立性近似）：`{effect_diff:.4f}`
print(f"\n  Regime Difference (independence approximation): {effect_diff:.4f}")
# 显示文字：标准误：`{se_diff_independent:.4f}`，t=`{t_diff_independent:.2f}`
print(f"    SE: {se_diff_independent:.4f}, t={t_diff_independent:.2f}")

# %% [markdown]
# 上文计算两项估计之差的方差时，直接将两个子组估计的方差相加，相当于假定两项估计来自独立抽样。子样本互不重叠，并不足以保证两项估计相互独立。两个子组都取自同一个市场，生成两组残差时也采用了相同的辅助模型设定，只是在各子组内分别拟合。
#
# 交互模型更适合估计这一差异。它在残差化后的全样本上拟合一次回归，纳入处理变量、市场状态及二者的乘积。乘积项的系数给出两种状态之间的处理效应差异，其标准误也来自这次联合拟合。纳入状态主效应后，两种状态可以有各自的截距，从而将处理效应的差异与状态间的基准水平差异区分开来。

# %%
keep = ~np.isnan(T_res) & ~np.isnan(Y_res)
T_res_int = T_res[keep]
Y_res_int = Y_res[keep]
regime_int = regime[keep]

if len(T_res_int) > 100:
    interaction_design = np.column_stack(
        [
            np.ones(len(T_res_int)),
            regime_int,
            T_res_int,
            T_res_int * regime_int,
        ]
    )
    interaction_model = driscoll_kraay(Y_res_int, interaction_design, decision_times[keep])
    interaction_effect = float(interaction_model.params[3])
    interaction_se = float(interaction_model.bse[3])
    interaction_t = float(interaction_model.tvalues[3])
    interaction_p = float(interaction_model.pvalues[3])

    # 显示文字：状态交互项（Driscoll–Kraay，单一模型）：`{interaction_effect:.4f}`
    print(f"\n  Regime Interaction (Driscoll-Kraay, single model): {interaction_effect:.4f}")
    # 显示文字：标准误：`{interaction_se:.4f}`，t=`{interaction_t:.2f}`，p=`{interaction_p:.3f}`
    print(f"    SE: {interaction_se:.4f}, t={interaction_t:.2f}, p={interaction_p:.3f}")
    # 所报告的差异、标准误及 t 统计量都来自同一次拟合；若将两子组分别估计的差异与交互项的 t 值搭配，就会混用两个模型。
    effect_diff_reported = interaction_effect
    t_diff = interaction_t
    se_diff = interaction_se
    diff_source = "interaction, single Driscoll-Kraay fit"
else:
    interaction_effect = interaction_se = interaction_t = interaction_p = float("nan")
    effect_diff_reported = effect_diff
    t_diff = t_diff_independent
    se_diff = se_diff_independent
    diff_source = "difference of the two subgroup fits, independence approximation"

# 显示文字：→ 交互项的 |t|：`{abs(t_diff):.2f}`
print(f"  -> |t| on the interaction: {abs(t_diff):.2f}")

# %% [markdown]
# <a id="8-econml-comparison"></a>
#
# ## 8. 与 EconML 比较
#
# `LinearDML` 按传入的数据折交叉拟合。`WalkForwardCV` 按传入的位置计量 `label_horizon` 和隔离期；若传入面板行，只会剔除一根 K 线的一部分，还可能让折边界切开横截面。下面先按排好序的 K 线生成折，再按归属关系扩展到观测行，与 `manual_dml_timeseries` 接收 `groups` 后的内部处理一致。

# %%
# 显示文字：与 EconML LinearDML 比较……
print("\nEconML LinearDML Comparison...")

n_bars = int(time_codes.max()) + 1
bar_splitter = WalkForwardCV(
    n_splits=CV_FOLDS,
    label_horizon=EMBARGO_PERIODS,
    embargo_pct=EMBARGO_PCT,
    expanding=True,
)
panel_folds = [
    (
        np.flatnonzero(np.isin(time_codes, train_bars)),
        np.flatnonzero(np.isin(time_codes, test_bars)),
    )
    for train_bars, test_bars in bar_splitter.split(np.arange(n_bars).reshape(-1, 1))
]

linear_dml = LinearDML(
    model_y=GradientBoostingRegressor(n_estimators=50, max_depth=3, random_state=SEED),
    model_t=GradientBoostingRegressor(n_estimators=50, max_depth=3, random_state=SEED),
    cv=panel_folds,
    random_state=SEED,
)
# 混杂因素通过 W 传入，状态划分仍采用分层处理（见上文）。
# T 按一维传入；若传列向量，每次辅助模型拟合都会发出形状警告。
linear_dml.fit(Y, T, W=X)

econml_effect = float(linear_dml.ate())
ci_lower, ci_upper = (float(v) for v in linear_dml.ate_interval(alpha=0.05))

# 显示文字：EconML 效应：`{econml_effect:.4f}`
print(f"  EconML effect: {econml_effect:.4f}")
print(f"  95% CI: [{ci_lower:.4f}, {ci_upper:.4f}]")
# 显示文字：手动 DML 效应：`{dml_effect:.4f}`
print(f"  Manual DML effect: {dml_effect:.4f}")
print(f"  Difference: {abs(econml_effect - dml_effect):.6f}")

# %% [markdown]
# <a id="9-refutation-tests"></a>
#
# ## 9. 反驳检验
#
# **分块置换**打断处理变量与结果变量的对应关系，同时保留处理变量自身的持续性。普通随机打乱会一并破坏这种持续性，使安慰剂分布过窄，因而让观测到的效应显得过于容易与安慰剂结果区分开来。
#
# 置换**在每个合约内部**进行，先将该合约按时间排序的 K 线划成块，再打乱块的顺序。如果只传入数组，`block_permute` 就会按面板行数计量 `block_size`。这里每个 8 小时时段都有十九行，分别对应十九个永续合约。因此，按 21 行划出的所谓“七天块”主要包含同一时段内不同合约的观测，远远覆盖不了单个合约的七天历史，效果近似于本检验要避免的随机打乱。传入 `groups` 和 `units` 后，下文考察的三种块长度才分别对应单个合约自身历史中的一天、七天和十四天，块长度之间的比较才有意义。
#
# 处理变量是 14 天溢价 z 分数，若干控制变量也采用多日窗口。在这三种块长度中，十四天的块覆盖了处理变量的整个输入窗口。
#
# **比较的是 t 统计量，而非效应大小。** 控制变量可以解释处理变量的大部分方差，第 5 节输出了剩余方差的占比。置换后，控制变量无法再解释处理变量，其残差方差因而大得多。处理残差的方差构成第二阶段估计的分母，因此无论是否确有因果效应，单是分母变大，就会使安慰剂效应的估计值更接近零。仅此一点就会使未经标准化的安慰剂效应分布偏窄，用它来评判观测效应，会得出标准误无法支持的显著性结论。每次置换都用该次的效应估计除以该次的标准误，得到 t 统计量。尺度差异由此抵消，检验所考察的问题便是：处理与结果之间的对应关系是否强于打乱后产生的对应关系？
#
# 每次安慰剂检验都使用待检验的估计器，折数和隔离期也相同。如果安慰剂拟合使用较少的折，估计器就会不同，参与交叉拟合的行数也会改变。这些差异会影响零分布的中心，使其无法反映仅由效应缺失所决定的位置。
#
# **消除尺度差异后仍有局限。** 这种做法消除了一种已知偏差，却不能保证检验得到正确校准。置换检验有效的前提是被置换的标签在零假设下可交换。如果具有持续性的混杂因素能够预测处理变量，这一条件就不成立，因为打乱处理变量会同时破坏效应和混杂关系。本身有偏的估计值于是会远离其置换零分布，而检验报告的正是这段距离。在十二个真实效应恰为零的合成面板上，即使采用学生化比较，仍有五个面板在常用的 5% 显著性水平下拒绝了零假设。下文比较不同块长度下观测结果与置换结果的差距，不能据此确认检验的实际显著性水平。

# %%
block_sweep_rows = []

for block_size in BLOCK_SIZES:
    # 显示文字：块大小 `{block_size}` 根 K 线（`{block_size * 8 // 24}` 天）：进行 `{N_PLACEBO_PERMUTATIONS}` 次置换……
    print(
        f"\n  Block size {block_size} bars "
        f"({block_size * 8 // 24}d): {N_PLACEBO_PERMUTATIONS} permutations..."
    )
    placebo_t_stats = []
    placebo_effects_block = []
    rng = np.random.default_rng(SEED)

    for _ in range(N_PLACEBO_PERMUTATIONS):
        T_placebo = block_permute(
            T,
            block_size,
            rng=rng,
            groups=decision_times,
            units=entities,
            expected_step="8h",
        )
        perm_result = manual_dml_timeseries(
            Y,
            T_placebo,
            X,
            n_folds=CV_FOLDS,  # 沿用原估计自身的设置，见上文说明
            embargo=EMBARGO_PERIODS,
            groups=decision_times,
            hac_maxlags=HAC_LAGS,
        )
        if np.isfinite(perm_result["t_stat_hac"]):
            placebo_t_stats.append(perm_result["t_stat_hac"])
            placebo_effects_block.append(perm_result["theta"])

    if len(placebo_t_stats) >= 10:
        p_mean = float(np.mean(placebo_t_stats))
        p_std = float(np.std(placebo_t_stats))
        z = (dml_t_stat - p_mean) / p_std if p_std > 0 else np.inf
        # 使用加一修正，下限为 1 / (n + 1)，其中 n 只统计返回有限 t 值的抽样次数，而非请求的次数。此量并非错误发现率。
        block_p = empirical_permutation_p(np.asarray(placebo_t_stats), dml_t_stat)
    else:
        p_mean = p_std = z = block_p = float("nan")

    block_sweep_rows.append(
        {
            "block_size": block_size,
            "n_successful": len(placebo_t_stats),
            "block_days": block_size / BARS_PER_DAY,
            "placebo_t_mean": p_mean,
            "placebo_t_std": p_std,
            "placebo_effect_std": float(np.std(placebo_effects_block))
            if placebo_effects_block
            else float("nan"),
            "z_score": z,
            "permutation_p": block_p,
        }
    )

block_sweep_df = pd.DataFrame(block_sweep_rows).set_index("block_size")
# 显示文字：分块置换的多种块长度比较：
print("\nBlock-permutation sweep:")
display(block_sweep_df)

# 从 7 天块（21 根 K 线）对应行提取主要结果
headline = block_sweep_df.loc[BLOCK_SIZE_HEADLINE]
placebo_t_mean = headline["placebo_t_mean"]
placebo_t_std = headline["placebo_t_std"]
z_score = headline["z_score"]
permutation_p = headline["permutation_p"]

# 显示文字：主结果所用块长度：`{BLOCK_SIZE_HEADLINE}` 根 K 线（同一资产 `{BLOCK_SIZE_HEADLINE / BARS_PER_DAY:.0f}` 天的 K 线）。观测 t=`{dml_t_stat:.2f}`，安慰剂 t 分布的中心为 `{placebo_t_mean:.2f}`，标准差为 `{placebo_t_std:.2f}`：z=`{z_score:.2f}`，置换 p=`{permutation_p:.4f}`（下限 `{1 / (headline['n_successful'] + 1):.4f}`）
print(
    f"\nHeadline block size: {BLOCK_SIZE_HEADLINE} bars "
    f"({BLOCK_SIZE_HEADLINE / BARS_PER_DAY:.0f}d of one symbol's bars). "
    f"observed t={dml_t_stat:.2f} against a placebo t distribution centred at "
    f"{placebo_t_mean:.2f} with spread {placebo_t_std:.2f}: "
    f"z={z_score:.2f}, permutation p={permutation_p:.4f} "
    f"(floor {1 / (headline['n_successful'] + 1):.4f})"
)
# 显示文字：安慰剂效应与观测效应的尺度不同：前者的标准差为 `{headline['placebo_effect_std']:.6f}`，后者的 Driscoll–Kraay 标准误为 `{dml_se_hac:.6f}`，所以应比较 t 统计量。
print(
    "  Placebo effects are on a different scale from the observed one: their spread is "
    f"{headline['placebo_effect_std']:.6f} against a Driscoll-Kraay standard error of "
    f"{dml_se_hac:.6f}, which is why the comparison is made on t-statistics."
)

# %% [markdown]
# <a id="10-visualization"></a>
#
# ## 10. 可视化

# %%
# 残差化散点图：原始关系与 DML 调整后关系
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Raw: Premium Index vs Forward Return", "Residualized (DML)"),
)

plot_rng = np.random.default_rng(SEED)
sample_idx = plot_rng.choice(len(T), size=min(2000, len(T)), replace=False)
fig.add_trace(
    go.Scatter(
        x=T[sample_idx],
        y=Y[sample_idx],
        mode="markers",
        marker=dict(size=3, opacity=0.3, color=COLORS["blue"]),
        name="Raw",
    ),
    row=1,
    col=1,
)

valid_res = ~np.isnan(Y_res) & ~np.isnan(T_res) & (Y_res != 0) & (T_res != 0)
if valid_res.sum() > 100:
    sample_res_idx = plot_rng.choice(
        np.where(valid_res)[0], size=min(2000, valid_res.sum()), replace=False
    )
    fig.add_trace(
        go.Scatter(
            x=T_res[sample_res_idx],
            y=Y_res[sample_res_idx],
            mode="markers",
            marker=dict(size=3, opacity=0.3, color=COLORS["amber"]),
            name="Residualized",
        ),
        row=1,
        col=2,
    )

# %%
# 叠加回归线，展示朴素斜率与 DML 斜率
x_range = np.linspace(T.min(), T.max(), 100)
fig.add_trace(
    go.Scatter(
        x=x_range,
        y=naive_effect * x_range,
        mode="lines",
        line=dict(color=COLORS["negative"], width=2),
        name="Naive slope",
    ),
    row=1,
    col=1,
)

if valid_res.sum() > 100:
    x_range_res = np.linspace(T_res[valid_res].min(), T_res[valid_res].max(), 100)
    fig.add_trace(
        go.Scatter(
            x=x_range_res,
            y=dml_effect * x_range_res,
            mode="lines",
            line=dict(color=COLORS["negative"], width=2),
            name="DML slope",
        ),
        row=1,
        col=2,
    )

# 显示文字：溢价 z 分数（处理）
fig.update_xaxes(title_text="Premium z-score (treatment)", row=1, col=1)
# 显示文字：未来 8 小时收益
fig.update_yaxes(title_text="Forward 8h return", row=1, col=1)
# 显示文字：残差化后的溢价（T_res）
fig.update_xaxes(title_text="Residualized premium (T_res)", row=1, col=2)
# 显示文字：残差化后的收益（Y_res）
fig.update_yaxes(title_text="Residualized return (Y_res)", row=1, col=2)
# 显示文字：溢价与未来收益：原始关系与残差化后的关系
fig.update_layout(
    height=440,
    title_text="Premium against forward return, raw and after residualization",
    margin=dict(t=90, b=70, l=70, r=40),
    # 每个子图只有一片散点和一条拟合线，轴标题也已给出对应变量；原图例只会重复两个同色的斜率条目。
    showlegend=False,
)
# 子图标题的默认字号为 16 磅，比上方的整图标题还大。
fig.update_annotations(font_size=12)
# 显示文字：左右两幅散点图：左图用一组样本绘制原始溢价 z 分数与未来 8 小时收益；右图用交叉拟合记录，在控制混杂后绘制处理残差与结果残差。两图各有一条经过原点的拟合直线，左侧为朴素斜率，右侧为 DML 斜率；两片点云都几乎占满各自子图的整个高度，两条线相比之下都接近平坦。
show_plotly_with_alt(
    fig,
    "Two scatter panels. The left plots a sample of the raw premium z-scores against the "
    "forward 8-hour return; the right plots the residualized treatment against the "
    "residualized outcome on the cross-fitted rows, after the confounders are partialled "
    "out. Each panel carries one straight fitted line through the origin, the naive slope "
    "on the left and the DML slope on the right, and both lines are close to flat against "
    "point clouds that span the full height of their panels.",
)

# %%
# 比较市场状态；若某子组为 NaN，则略去，不画成零高度的柱。
regime_bars = [
    (label, effect, se, colour)
    for label, effect, se, colour in (
        ("Low Vol", effect_low, se_low_hac, COLORS["blue"]),
        ("High Vol", effect_high, se_high_hac, COLORS["amber"]),
        ("Overall", dml_effect, dml_se_hac, COLORS["neutral"]),
    )
    if np.isfinite(effect) and np.isfinite(se)
]

bar_labels, bar_effects, bar_ses, bar_colours = (list(column) for column in zip(*regime_bars))

fig2 = go.Figure()
fig2.add_trace(
    go.Bar(
        x=bar_labels,
        y=bar_effects,
        error_y=dict(type="data", array=[1.96 * se for se in bar_ses]),
        marker_color=bar_colours,
    )
)
# 显示文字：不同波动率状态下调整后的溢价效应
# 显示文字：波动率状态
# 显示文字：因果效应（每单位溢价指数变化对应的收益变化）
fig2.update_layout(
    title="Adjusted premium effect by volatility regime",
    xaxis_title="Volatility regime",
    yaxis_title="Causal effect (unit return per unit premium-index)",
    height=440,
    margin=dict(t=90, b=60, l=80, r=40),
)
# 显示文字：柱状图表示 `{', '.join(bar_labels)}` 各状态下调整后的溢价效应，各有 95% 误差线。与误差线相比，柱形很小，且每条误差线都跨过零。
show_plotly_with_alt(
    fig2,
    f"Bar chart of the adjusted premium effect for {', '.join(bar_labels)}, each with a "
    "95 percent error bar. The bars are small relative to their error bars, and every "
    "error bar spans zero.",
)

# %% [markdown]
# 这里没有给出两种状态的效应估计之比。两项估计相对各自标准误都很小，求比等于将两个连符号都无法由数据确定的数字相除，商可因缺乏信息意义的原因大幅变动。交互项可以回答同一问题，并提供相应的标准误。

# %%
# 供要点回顾使用的定量汇总
se_inflation_naive = se_naive_hac / se_naive_iid
se_inflation_dml = dml_se_hac / dml_se_iid
# 显示文字：Driscoll–Kraay 相对独立同分布标准误的倍数：朴素估计 `{se_inflation_naive:.1f}` 倍，DML `{se_inflation_dml:.1f}` 倍
print(f"Driscoll-Kraay over iid SE, naive: {se_inflation_naive:.1f}x, DML: {se_inflation_dml:.1f}x")
# 显示文字：混杂偏差（朴素估计与 DML 相比）：`{bias_pct:+.1f}`%
print(f"Confounding bias (naive vs DML): {bias_pct:+.1f}%")
# 显示文字：状态交互项（高波动减低波动）：`{effect_diff_reported:+.6f}`（t=`{t_diff:.2f}`）
print(f"Regime interaction (high minus low): {effect_diff_reported:+.6f} (t={t_diff:.2f})")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **处理变量有相应的经济机制。** 溢价偏高时，资金费提高永续合约多头的持有成本，因而有理由预期溢价会收窄，也有较间接的理由预期收益可能受到影响。`02_dowhy_causal_graph` 估计前者，本笔记本讨论后者。
#
# 2. **估计能够支持什么结论，往往更取决于标准误，而非估计器。** 上文的放大倍数比较独立同分布标准误与另一种标准误，后者将每根 8 小时 K 线计作一个时期，而非十九个时期。效应必须结合后者产生的区间判断。
#
# 3. **应在一个模型内估计状态差异。** 直接相加两个子组的方差假设两项估计相互独立，但它们来自同一个市场，即使子集不相交也未必独立。仅保留某状态的多个时段后，又会失去标准误所需的连续时间网格。在残差化的全样本上拟合交互项可同时避免这两个问题，一次使用所有时段的拟合就能同时得到差异及其标准误。
#
# 4. **分块置换必须沿时间分块。** 这个面板若直接以裸数组调用 `block_permute`，得到的将是 K 线内的打乱。现在一天、七天和十四天的块确实不同，比较它们才有意义。
#
# 5. **安慰剂与原估计需要共同的比较尺度。** 置换处理时也会打断它与控制变量的关系，因此安慰剂估计器的分母远大于待检验估计器的分母。使用 t 统计量，双方都按各自标准误衡量；若直接比较效应大小，就是在比较两种不同的估计器，并将其差异误作证据。
#
# **下一步**：[`05_momentum_causal_trading`](05_momentum_causal_trading.ipynb) 将不同状态下的效应用于设定仓位。

# %% [markdown]
# <a id="11-summary"></a>
#
# ## 11. 汇总

# %%
# 合并结果表
summary_rows = [
    ("Naive OLS", naive_effect, se_naive_hac, t_stat_naive, "n/a"),
    ("DML (overall)", dml_effect, dml_se_hac, dml_t_stat, f"{bias_pct:+.1f}%"),
    ("DML (low vol)", effect_low, se_low_hac, t_low, "n/a"),
    ("DML (high vol)", effect_high, se_high_hac, t_high, "n/a"),
]

summary_df = pl.DataFrame(
    {
        "Estimator": [r[0] for r in summary_rows],
        "Effect": [r[1] for r in summary_rows],
        "SE (Driscoll-Kraay)": [r[2] for r in summary_rows],
        "t-stat": [r[3] for r in summary_rows],
        "Bias vs DML": [r[4] for r in summary_rows],
    }
)
summary_df

# %%
# 反驳检验与状态差异
refutation_str = (
    f"observed t={dml_t_stat:.2f}, z={z_score:.2f} on the placebo t distribution, "
    f"permutation p={permutation_p:.4f}"
    if np.isfinite(z_score)
    else "insufficient successful permutations"
)
# 显示文字：状态差异：`{effect_diff_reported:.4f}`（t=`{t_diff:.2f}`，`{diff_source}`）
print(f"Regime difference: {effect_diff_reported:.4f} (t={t_diff:.2f}, {diff_source})")
# 显示文字：分块置换反驳检验：`{refutation_str}`
print(f"Block permutation refutation: {refutation_str}")

# %% [markdown]
# **如何阅读表格。** “Bias vs DML”（相对 DML 的偏差）一列将未调整斜率与调整后斜率的差异表示为调整后估计的比例，衡量六个控制变量原先贡献了多少，不能说明剩余估计中有多少具有因果性。状态分组行和下方的交互项回答平静市场与高波动市场的效应是否不同；只有交互项的标准误考虑了两组来自同一市场这一点。
#
# 分块置换构造了与观测估计进行比较的零分布。在各资产内部沿各自的 K 线序列置换，可让处理保留实际具有的持续性，从而拓宽零分布。破坏持续性的乱序会让分布过窄，无端夸大观测效应与安慰剂的可区分程度。如第 9 节所述，零分布是 t 统计量的分布：置换后的处理不再被控制变量吸收，其残余方差（第二阶段分母）比观测处理大一个数量级。原始安慰剂效应较小源于这种算术关系，与因果性无关。
