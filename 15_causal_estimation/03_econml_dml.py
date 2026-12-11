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
# <a id="double-machine-learning-for-momentum-causal-effect"></a>
#
# # 用双重机器学习估计动量的因果效应
#
# **第 15 章：因果估计**
# **Docker 镜像**：`ml4t`
# **对应章节**：DML 理论及其在 ETF 因子上的应用见第 15.4 节。
#
# <a id="purpose"></a>
#
# ## 目的
# 在 ETF 面板上，**双重机器学习**（DML）在调整波动率与市场状态之后，估计动量信号对未来收益的影响。除了估计效应，本笔记本还探讨一个问题：任何需要界定“邻近”观测的修正方法，用在面板上都可能失效。标准误、交叉验证折、置换块与时间子样本若不另行指定，默认都按行计数；在堆叠的面板里，下一行通常是另一只 ETF，而非下一个交易日。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - LO1：解释混杂如何影响因子回归，以及调整可以和不可以恢复哪些信息。
# - LO2：使用 EconML 为连续处理变量拟合 DML 估计器。
# - LO3：比较原始估计与调整后估计，判断偏差方向。
# - LO4：按决策时点构建数据折、计算标准误和执行置换。
# - LO5：解读反驳检验，包括识别实际上没有反驳能力的检验。
#
# <a id="cross-references"></a>
#
# ## 相关内容
# - **上游**：第 8 章（ETF 动量特征）。
# - **下游**：第 16 章（策略模拟）、第 19 章（风险管理）。
# - **相关笔记本**：[`02_dowhy_causal_graph`](02_dowhy_causal_graph.ipynb)（图方法）、[`04_dml_crypto_regime`](04_dml_crypto_regime.ipynb)（市场状态效应）。
#
# <a id="methodological-notes"></a>
#
# ## 方法说明
# 依据 Chernozhukov 等（2017）和 de Prado（2018）：
# - 使用 ml4t-diagnostics 的 **WalkForwardCV**，按面板的决策时点生成折，并剔除标签重叠样本、设置隔离期。
# - 使用 **Driscoll–Kraay 标准误**，先按决策时点汇总，再应用 Newey–West 核。
# - **在实体内部进行分块置换**，保留安慰剂处理的持续性。
#
# **前置条件**：参阅 [`02_dowhy_causal_graph`](02_dowhy_causal_graph.ipynb) 了解 DoWhy 流程，并用特征流水线构建 ETF 建模数据集。
#
# <a id="causal-design-contract"></a>
#
# ## 因果分析设计
#
# | 要素 | 本笔记本的设定 |
# |---|---|
# | 观测单位 | ETF 建模面板中一只 ETF 在某一日期的一行 |
# | 处理变量 | `skip_recent_6_1`，6/1 动量因子（连续值） |
# | 结果变量 | `fwd_ret_21d`，未来 21 天收益 |
# | 控制变量（EconML 中的 W） | `vol_21d`、`vol_126d`、`regime`、`yield_curve_slope`，均只使用过去、发生在处理前的信息 |
# | 效应修饰变量（X） | 本例无，目标是固定 ATE。X 参数的用法见 `04_dml_crypto_regime` |
# | 识别假设 | 给定四个控制变量后，选择取决于可观测因素；处理前信息充分 |
# | 主要失效情形 | 未观测混杂（情绪或宏观冲击）、辅助模型设定不当、交叉验证未按日期分组而导致面板时间泄漏 |
# | 估计目标 | 经调整后，6/1 动量变动一个单位对未来 21 天收益的边际效应 |

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备工作

# %%
# 中文说明
# 动量因果效应的双重机器学习：估计动量对未来收益的因果效应。
"""Double Machine Learning for Momentum Causal Effect - estimate causal effect of momentum on forward returns."""

import warnings

import numpy as np
import pandas as pd
from ml4t.diagnostic.splitters import WalkForwardCV
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge

from case_studies.utils.causal import (
    block_permute,
    empirical_permutation_p,
    manual_dml_timeseries,
)
from utils.modeling import load_modeling_dataset
from utils.reproducibility import set_global_seeds

# 每次拟合辅助模型时，scikit-learn 都会重复提示，拟合使用带特征名的数据框，预测使用不带名称的数组。这是 EconML 的内部操作。收敛和数值警告仍会显示。
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.utils.validation")

# 使用 statsmodels 计算 HAC 标准误
import statsmodels.api as sm
from econml.dml import LinearDML
from statsmodels.regression.linear_model import OLS

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置

# %% tags=["parameters"]
# 配置参数，读者可自行修改
CASE_STUDY_ID = "etfs"
PRIMARY_LABEL = "fwd_ret_21d"
MAX_SYMBOLS = 0
CV_FOLDS = 5
MAX_SAMPLES = 50000  # 数据量过大时按时间选取子样本
SEED = 42

# WalkForwardCV 的交叉验证参数
FORWARD_HORIZON = 21  # 未来 21 天收益
LABEL_HORIZON = FORWARD_HORIZON  # 剔除标签窗口重叠的样本
EMBARGO_PCT = 0.01  # 测试集之后设置 1% 隔离期

# 反驳检验参数
N_PLACEBO_PERMUTATIONS = 100
BLOCK_SIZE = 21  # 置换块大小（与前瞻期限一致）

# %%
set_global_seeds(SEED)
print(f"Seed: {SEED}")

# %% [markdown]
# <a id="1-load-etf-features-from-modeling-pipeline"></a>
#
# ## 1. 从建模流水线加载 ETF 特征
#
# 用 `load_modeling_dataset()` 加载并合并预先计算的特征（第 8 章）、时序特征（第 9 章）和标签，可直接进行分析。只使用真实数据。若没有建模数据集，笔记本将明确报错并停止，避免悄悄换成合成数据，产出外观上无法区分来源的数字。

# %%
# 加载失败即停止，避免回退到合成数据。
mds = load_modeling_dataset(CASE_STUDY_ID, PRIMARY_LABEL, max_symbols=MAX_SYMBOLS)

treatment_col = "skip_recent_6_1"
outcome_col = mds.label_col
confounder_cols = ["vol_21d", "vol_126d", "regime", "yield_curve_slope"]
entity_col = mds.entity_cols[0]

available = set(mds.dataset.columns)
missing = [c for c in [treatment_col, outcome_col] + confounder_cols if c not in available]
if missing:
    raise RuntimeError(
        f"Required columns missing from modeling dataset "
        f"{CASE_STUDY_ID}/{PRIMARY_LABEL}: {missing}. "
        f"Available features: {mds.feature_names[:20]}... "
        f"Set ML4T_DATA_PATH and rebuild the Ch8 features pipeline for case "
        f"study '{CASE_STUDY_ID}'."
    )

# 按日期排序并转换为 pandas，供 sklearn／econml 使用
analysis_cols = [mds.date_col] + mds.entity_cols + [treatment_col, outcome_col] + confounder_cols
df = (
    mds.dataset.select([c for c in analysis_cols if c in available])
    .drop_nulls()
    .sort(mds.date_col)
    .to_pandas()
)
# 如果数据量过大，就按时间选取子样本：取最近 N 个不同日期的全部记录，以保留每日完整的横截面。在堆叠面板上，`df.iloc[-MAX_SAMPLES:]` 会按行截取，使最后一个日期的横截面不完整。（译注：原文写的是“最后一个日期”。按本例的日期升序排列，取最后若干行时，可能只保留部分资产的是所取区间的第一个日期。）
if len(df) > MAX_SAMPLES:
    rows_per_date = df.groupby(mds.date_col).size().median()
    n_dates = int(np.ceil(MAX_SAMPLES / max(rows_per_date, 1)))
    keep_dates = df[mds.date_col].drop_duplicates().iloc[-n_dates:]
    df = df[df[mds.date_col].isin(keep_dates)].reset_index(drop=True)
    # 显示文字：从 `{len(keep_dates):,}` 个日期中选取最近 `{n_dates}` 个日期（`{len(df):,}` 行）
    print(f"Taking most recent {n_dates} dates ({len(df):,} rows) from {len(keep_dates):,} dates")

# 显示文字：分析数据：`{df.shape[0]:,}` 行 × `{df.shape[1]}` 列
print(f"Analysis data: {df.shape[0]:,} rows × {df.shape[1]} columns")
# 显示文字：日期范围：`{df[mds.date_col].min()}` 至 `{df[mds.date_col].max()}`
print(f"Date range: {df[mds.date_col].min()} to {df[mds.date_col].max()}")
# 显示文字：处理变量：`{treatment_col}`，结果变量：`{outcome_col}`
print(f"Treatment: {treatment_col}, Outcome: {outcome_col}")

# %% [markdown]
# <a id="the-panel-keys-and-why-everything-below-needs-them"></a>
#
# ### 面板的键，以及后续步骤为何都需要它们
#
# 这里的一行同时对应一只 ETF *和*一个日期。数据框按日期排序，因而相邻两行通常是同一天的不同 ETF，而非同一 ETF 的相邻两个交易日。本笔记本中凡是需要定义“邻近”的修正，包括标准误、交叉验证折、置换块和时间子样本，都必须按决策时点计数。若对这个数据框按行计数，就会把同一天横截面的一小段误作三周。
#
# 下方两个数组保存所需的时间及实体信息，四个环节都会用到它们。

# %%
decision_times = df[mds.date_col].to_numpy()
entities = df[entity_col].to_numpy()

unique_dates = np.sort(pd.unique(decision_times))
date_position = pd.Series(np.arange(len(unique_dates)), index=unique_dates)
row_date_position = date_position.reindex(decision_times).to_numpy()

# 显示文字：`{len(df):,}` 行，覆盖 `{len(unique_dates):,}` 个决策时点和 `{df[entity_col].nunique()}` 个实体（每个决策时点 `{len(df) / len(unique_dates):.0f}` 行）
print(
    f"{len(df):,} rows over {len(unique_dates):,} decision times "
    f"and {df[entity_col].nunique()} entities "
    f"({len(df) / len(unique_dates):.0f} rows per decision time)"
)


def panel_folds(n_splits):
    # 中文说明
    # 按决策时点生成前向滚动折，然后扩展到面板各行。
    #
    # WalkForwardCV 根据传入的位置计算 `label_horizon` 和隔离期长度。传入面板行时，实际剔除的仅为一个日期的一小部分；传入排序后的唯一日期，才会剔除前瞻收益真正跨越的 21 个交易日。根据日期是否属于相应集合还原行索引，就不会让折边界切开一个横截面。
    """Walk-forward folds built over decision times, then expanded to panel rows.

    WalkForwardCV counts `label_horizon` and the embargo in the positions it is handed. Fed
    the panel's rows it would purge a fraction of one date; fed the ordered unique dates it
    purges the 21 trading days the forward return actually spans. The row indices come back
    by membership, so no fold boundary cuts through a cross-section.
    """
    splitter = WalkForwardCV(
        n_splits=n_splits,
        label_horizon=LABEL_HORIZON,
        embargo_pct=EMBARGO_PCT,
        expanding=True,
    )
    folds = []
    for train_dates, test_dates in splitter.split(np.arange(len(unique_dates)).reshape(-1, 1)):
        folds.append(
            (
                np.flatnonzero(np.isin(row_date_position, train_dates)),
                np.flatnonzero(np.isin(row_date_position, test_dates)),
            )
        )
    return folds


# %% [markdown]
# <a id="2-the-unadjusted-slope"></a>
#
# ## 2. 未经调整的斜率
#
# 只以动量解释未来收益，拟合 OLS 回归，不加其他变量。它是解读调整后估计时的比较基准，设定上包含混杂：波动率与收益率曲线所处状态都会影响动量信号及未来收益，所以斜率包含这些因素和动量本身的贡献。混杂把斜率推向哪个方向，是下文比较要回答的实证问题。

# %% [markdown]
# <a id="which-robust-standard-error-a-panel-takes"></a>
#
# ### 面板应采用哪种稳健标准误？
#
# 21 天收益的标签窗口相互重叠，导致同一 ETF 的相邻观测相关，通常会使用带宽等于标签期限的 Newey–West 标准误。但在这个数据框上，照搬该做法会把修正用错方向：`cov_type="HAC"` 沿行应用核，而这里的 21 行只相当于一天横截面的约五分之一，相当于把同一天的不同 ETF 当成连续多个交易日。
#
# **Driscoll–Kraay** 是适合面板的版本。它先按决策时点汇总回归得分，再对所得时间序列应用 Newey–West 核，因而既能处理重叠导致的时间相关，也能处理同一天不同 ETF 间的共变。statsmodels 使用 `cov_type="hac-groupsum"`，同时传入 `time` 参数来实现；`case_studies/utils/causal.py` 对每个案例也采用同样的调用。

# %%
y = df[outcome_col].values
X_with_const = sm.add_constant(df[[treatment_col]])

ols_iid = OLS(y, X_with_const).fit()
naive_estimate = float(ols_iid.params.iloc[1])
se_iid = float(ols_iid.bse.iloc[1])

# Driscoll–Kraay：核作用在决策时点上，带宽取标签期限，因为相邻两个未来 21 天收益的窗口在每 21 天中有 20 天重叠。
HAC_LAGS = FORWARD_HORIZON
time_codes = pd.factorize(decision_times, sort=False)[0]
ols_dk = ols_iid.get_robustcov_results(
    cov_type="hac-groupsum",
    time=time_codes,
    maxlags=HAC_LAGS,
    use_correction="hac",
    df_correction=False,
)
se_hac = float(np.sqrt(np.asarray(ols_dk.cov_params())[1, 1]))
t_stat_hac = naive_estimate / se_hac

naive_ci = (naive_estimate - 1.96 * se_hac, naive_estimate + 1.96 * se_hac)

print("=" * 60)
# 显示文字：朴素估计（忽略混杂）
print("NAIVE ESTIMATE (ignoring confounders)")
print("=" * 60)
# 显示文字：系数：`{naive_estimate:.6f}`
print(f"Coefficient: {naive_estimate:.6f}")
# 显示文字：标准误（独立同分布）：`{se_iid:.6f}`
print(f"Standard Error (IID): {se_iid:.6f}")
# 显示文字：标准误（Driscoll–Kraay）：`{se_hac:.6f}`
print(f"Standard Error (Driscoll-Kraay): {se_hac:.6f}")
# 显示文字：标准误放大倍数（DK／IID）：`{se_hac / se_iid:.2f}` 倍
print(f"SE Inflation (DK/IID): {se_hac / se_iid:.2f}x")
# 显示文字：95% 置信区间（Driscoll–Kraay）：[`{naive_ci[0]:.6f}`，`{naive_ci[1]:.6f}`]
print(f"95% CI (Driscoll-Kraay): [{naive_ci[0]:.6f}, {naive_ci[1]:.6f}]")
# 显示文字：t 统计量（Driscoll–Kraay）：`{t_stat_hac:.2f}`
print(f"t-statistic (Driscoll-Kraay): {t_stat_hac:.2f}")

# %% [markdown]
# <a id="3-double-machine-learning-estimate-under-observed-confounder-adjustment"></a>
#
# ## 3. 调整已观测混杂因素后的双重机器学习估计
#
# DML 通过三步正交化估计效应：
#
# 1. **用混杂因素预测结果**：$\hat{Y} = g(X)$ → 残差 $\tilde{Y} = Y - \hat{Y}$。
# 2. **用混杂因素预测处理**：$\hat{T} = m(X)$ → 残差 $\tilde{T} = T - \hat{T}$。
# 3. **用处理残差解释结果残差**：$\tilde{Y} \sim \theta \tilde{T}$。
#
# 系数 $\theta$ 是处理效应的*正交化*估计，其前提是所指定的控制变量捕捉了相关的处理前混杂变动。DML 能降低估计对辅助模型误差的敏感度，但它本身无法解决未观测混杂、同时性、干扰或不恰当控制变量造成的偏差。
#
# 用 `WalkForwardCV` 生成折，而不用 `KFold` 或 `TimeSeriesSplit`，因为对前瞻标签进行交叉拟合需要后两者均不提供的两项措施。**剔除重叠样本**会删去 21 天标签窗口与测试窗口重叠的训练行；**隔离期**在测试窗口之后留下空档，防止自相关延续到下一个训练集（Chernozhukov 等，2017；de Prado，2018）。

# %% [markdown]
# 将混杂因素传入 EconML 的 `W` 参数，这里存放残差化所用的控制变量。`X` 则用来传入效应修饰变量，允许处理效应随这些变量变化。即使把普通混杂因素传入 `X`，仍然能得到一个 ATE，表面上并不会出错；但到了 `04_dml_crypto_regime`，两个参数传入的是不同变量，这一区别直接决定了模型究竟估计什么。

# %%
Y = df[outcome_col].to_numpy()
T = df[treatment_col].to_numpy()
W = df[confounder_cols].to_numpy()  # 用于残差化的控制变量

# 先按决策时点生成前向滚动折，再扩展至观测行（见上文 `panel_folds`）。
cv = panel_folds(CV_FOLDS)
# 显示文字：按决策时点使用 WalkForwardCV（label_horizon=`{LABEL_HORIZON}` 个交易日，隔离期=`{EMBARGO_PCT:.1%}`）
print(
    f"Using WalkForwardCV over decision times (label_horizon={LABEL_HORIZON} trading days, "
    f"embargo={EMBARGO_PCT:.1%})"
)
for i, (train_idx, test_idx) in enumerate(cv):
    # 显示文字：第 `{i}` 折：训练 `{len(train_idx):,}` 行，测试 `{len(test_idx):,}` 行
    print(f"  fold {i}: train {len(train_idx):,} rows, test {len(test_idx):,} rows")

dml = LinearDML(
    model_y=GradientBoostingRegressor(n_estimators=50, max_depth=3, random_state=SEED),
    model_t=GradientBoostingRegressor(n_estimators=50, max_depth=3, random_state=SEED),
    cv=cv,
    random_state=SEED,
)

dml.fit(Y, T, W=W)

dml_estimate = float(dml.ate())
dml_ci_lower, dml_ci_upper = (float(v) for v in dml.ate_interval(alpha=0.05))
bias = naive_estimate - dml_estimate
bias_pct = 100 * bias / abs(dml_estimate) if dml_estimate != 0 else float("inf")

# %%
print("\n" + "=" * 60)
# 显示文字：双重机器学习估计（控制混杂因素）
print("DOUBLE ML ESTIMATE (controlling for confounders)")
print("=" * 60)
# 显示文字：平均处理效应：`{dml_estimate:.6f}`
print(f"Average Treatment Effect: {dml_estimate:.6f}")
if not np.isnan(dml_ci_lower):
    print(f"95% CI: [{dml_ci_lower:.6f}, {dml_ci_upper:.6f}]")
else:
    # 显示文字：95% 置信区间：无法获得（EconML 推断返回 NaN，可能是第一阶段残差化出现数值退化）
    print(
        "95% CI: unavailable (EconML inference returned NaN - "
        "likely numerically degenerate first-stage residualization)"
    )

print("\n" + "=" * 60)
# 显示文字：比较：朴素估计与 DML
print("COMPARISON: Naive vs DML")
print("=" * 60)
# 显示文字：朴素估计：`{naive_estimate:.6f}`
print(f"Naive estimate: {naive_estimate:.6f}")
# 显示文字：DML 估计：`{dml_estimate:.6f}`
print(f"DML estimate:   {dml_estimate:.6f}")
# 显示文字：偏差（朴素估计 − DML）：`{bias:.6f}`
print(f"Bias (Naive - DML): {bias:.6f}")
# 显示文字：偏差百分比：`{bias_pct:.1f}`%
print(f"Bias percentage: {bias_pct:.1f}%")

if abs(naive_estimate) > abs(dml_estimate):
    # 显示文字：→ 调整后的效应较小：控制变量所代表的因素放大了原始斜率
    print("\n-> The adjusted effect is smaller: the controls were inflating the raw slope")
else:
    # 显示文字：→ 调整后的效应较大：控制变量所代表的因素掩盖了部分斜率
    print("\n-> The adjusted effect is larger: the controls were masking part of the slope")

# %% [markdown]
# **解读**：朴素 OLS 估计既包含动量的因果效应，也包含共同混杂因素（波动率、市场状态）引起的虚假相关。DML 先从处理和结果中分别剔除由混杂因素解释的部分，再估计最终系数；这种正交化可去除所控制的混杂。
#
# 偏差方向揭示混杂结构。如果朴素效应的绝对值小于 DML 估计，则混杂因素*掩盖*了真实效应；例如，高波动率同时压低动量和收益。若朴素效应较大，则混杂因素*放大*了表观预测能力。
#
# **对下游的影响**：根据原始斜率确定的仓位也会带上混杂因素的那部分贡献。当波动率和市场状态未分别对冲时，应依据调整后的估计设定仓位；两者的差距反映原始斜率中夹带了多少其他因素的影响。

# %% [markdown]
# <a id="4-the-same-estimate-assembled-by-hand"></a>
#
# ## 4. 手动实现同一项估计
#
# `case_studies/utils/causal.py` 中的 `manual_dml_timeseries` 显式执行三个步骤：在设有隔离期的前向滚动折上交叉拟合两个辅助模型，提取残差，再用一个残差解释另一个。传入 `groups` 后，它按决策时点构造折并报告 Driscoll–Kraay 标准误；若不传入，两件事都会按行处理。

# %%
# 使用共享的手动 DML 实现
dml_result = manual_dml_timeseries(
    df[outcome_col].values,
    df[treatment_col].values,
    df[confounder_cols].values,
    n_folds=CV_FOLDS,
    embargo=LABEL_HORIZON,
    groups=decision_times,
    horizon=FORWARD_HORIZON,
)

manual_ate = dml_result["theta"]
manual_se_iid = dml_result["se_iid"]
manual_se_hac = dml_result["se_hac"]
manual_t_hac = dml_result["t_stat_hac"]
manual_ci = (manual_ate - 1.96 * manual_se_hac, manual_ate + 1.96 * manual_se_hac)

print("\n" + "=" * 60)
print("MANUAL DML WITH WALK-FORWARD CV + EMBARGO")
print("=" * 60)
# 显示文字：ATE 估计：`{manual_ate:.6f}`
print(f"ATE estimate: {manual_ate:.6f}")
# 显示文字：标准误（独立同分布）：`{manual_se_iid:.6f}`
print(f"Standard Error (IID): {manual_se_iid:.6f}")
# 显示文字：标准误（HAC）：`{manual_se_hac:.6f}`
print(f"Standard Error (HAC): {manual_se_hac:.6f}")
# 显示文字：标准误放大倍数（HAC／IID）：`{manual_se_hac / manual_se_iid:.2f}` 倍
print(f"SE Inflation (HAC/IID): {manual_se_hac / manual_se_iid:.2f}x")
print(f"95% CI (HAC): [{manual_ci[0]:.6f}, {manual_ci[1]:.6f}]")
# 显示文字：t 统计量（Driscoll–Kraay）：`{manual_t_hac:.2f}`
print(f"t-statistic (Driscoll-Kraay): {manual_t_hac:.2f}")

# %% [markdown]
# <a id="5-refutation-tests"></a>
#
# ## 5. 反驳检验
#
# **因果有效性的关键检查**：使用反驳检验验证 DML 估计。
#
# 1. **时间安慰剂**：将 Y 对 T 的*领先值*作回归；若无反向因果，效应应接近零。
# 2. **分块置换**：成块打乱处理变量，以保留其自相关。
# 3. **子样本稳定性**：检查效应在不同时间子样本中是否稳定。

# %%
print("\n" + "=" * 60)
print("REFUTATION TESTS")
print("=" * 60)

# 在每个资产代码内部取领先值。若整表按行平移，边界处会混入另一只 ETF。
# 显示文字：1. 时间安慰剂检验（使用处理变量的领先值）
print("\n1. TEMPORAL PLACEBO TEST (lead of treatment)")
df_placebo = df.sort_values([entity_col, mds.date_col]).copy()
df_placebo["treatment_lead"] = df_placebo.groupby(entity_col)[treatment_col].shift(-FORWARD_HORIZON)
# 拟合前恢复日期顺序。平移时需要以实体为主排序；划分折时则应使每个决策时点的全部行相邻。`manual_dml_timeseries` 会拒绝未排序或不连续的组，以免悄悄将同一天拆进两个折。
df_placebo = (
    df_placebo.dropna(subset=["treatment_lead", outcome_col])
    .sort_values(mds.date_col, kind="stable")
    .reset_index(drop=True)
)

if len(df_placebo) > 100:
    placebo_result = manual_dml_timeseries(
        df_placebo[outcome_col].values,
        df_placebo["treatment_lead"].values,
        df_placebo[confounder_cols].values,
        n_folds=CV_FOLDS,
        embargo=LABEL_HORIZON,
        groups=df_placebo[mds.date_col].to_numpy(),
        horizon=FORWARD_HORIZON,
    )
    placebo_effect = placebo_result["theta"]

    # 显示文字：领先处理的效应（DML）：`{placebo_effect:.6f}`
    print(f"   Lead treatment effect (DML): {placebo_effect:.6f}")
    # 显示文字：原始 DML 效应：`{manual_ate:.6f}`
    print(f"   Original DML effect:         {manual_ate:.6f}")
    # 显示文字：绝对值比率 |领先效应／原效应|：`{abs(placebo_effect) / abs(manual_ate):.3f}`
    print(f"   Ratio |lead / original|:     {abs(placebo_effect) / abs(manual_ate):.3f}")
else:
    placebo_effect = None
    # 显示文字：用于安慰剂检验的数据不足
    print("   Insufficient data for placebo test")

# %% [markdown]
# **如何解读时间安慰剂。** 这里检验得到的比率接近 1，不能据此说明存在反向因果。处理变量是动量信号，在 21 个交易日内几乎不动，所以按预测期限平移后的安慰剂与真实处理几乎是同一个变量，自然产生相似效应。对于持续性如此强的处理，平移信号的安慰剂检验没有反驳能力。
#
# 下方的分块置换有机会做到这一点，因为它能在保留处理自身持续性的同时打断处理与结果的对应关系，但前提是沿时间分块。

# %% [markdown]
# <a id="blocks-along-time-not-along-rows"></a>
#
# ### 按时间分块，而非按行分块
#
# 给 `block_permute` 传入裸数组时，`BLOCK_SIZE` 按数组中的位置计数。在这个数据框中，一个块只占一天横截面的约五分之一，即同一天的少数几只 ETF。置换这样的块会破坏检验本应保留的序列依赖，相当于做了独立同分布式打乱。`block_permute` 自身的文档字符串就提醒过，这种打乱会让安慰剂检验过于容易通过。
#
# 传入 `groups` 和 `units` 后，置换在每只 ETF 内部分别进行。此时 `BLOCK_SIZE` 按该 ETF 自身依时间排列的交易日计数，一个块才真正对应所说的三周。
#
# 每次安慰剂置换都重新运行待检验的估计器，并沿用相同的折数和隔离期。如果安慰剂估计用三折，而原估计用五折，两者实际上使用了不同的估计器，参与交叉拟合的观测行数也不同。这样一来，零分布的中心就取决于这些差异，无法反映没有效应时应有的位置。即使是观测统计量本身，也会随这两种设置而改变。

# %%
# 检验 2：分块置换检验（使用共享的 block_permute）
# 显示文字：2. 分块置换检验（`{N_PLACEBO_PERMUTATIONS}` 次置换）
print(f"\n2. BLOCK PERMUTATION TEST ({N_PLACEBO_PERMUTATIONS} permutations)")
placebo_effects = []
placebo_t_stats = []
permutation_failures = 0
T_original = df[treatment_col].values
rng = np.random.default_rng(SEED)

for i in range(N_PLACEBO_PERMUTATIONS):
    T_permuted = block_permute(
        T_original,
        BLOCK_SIZE,
        rng=rng,
        groups=decision_times,
        units=entities,
    )

    df_perm = df.copy()
    df_perm[treatment_col] = T_permuted

    try:
        perm_result = manual_dml_timeseries(
            df_perm[outcome_col].values,
            df_perm[treatment_col].values,
            df_perm[confounder_cols].values,
            n_folds=CV_FOLDS,  # 沿用原估计本身的设定，见上文说明
            embargo=LABEL_HORIZON,
            groups=decision_times,
            horizon=FORWARD_HORIZON,
        )
        if np.isfinite(perm_result["t_stat_hac"]):
            placebo_t_stats.append(perm_result["t_stat_hac"])
            placebo_effects.append(perm_result["theta"])
        else:
            permutation_failures += 1
    except Exception as exc:
        permutation_failures += 1
        # 显示文字：第 `{i}` 次置换失败：`{type(exc).__name__}`：`{exc}`
        print(f"   Permutation {i} failed: {type(exc).__name__}: {exc}")

PERMUTATION_MIN_SUCCESS = max(10, int(0.5 * N_PLACEBO_PERMUTATIONS))
# 显示文字：置换：`{len(placebo_effects)}` 次成功，`{permutation_failures}` 次失败
print(f"   Permutations: {len(placebo_effects)} successful, {permutation_failures} failed")
if len(placebo_effects) < PERMUTATION_MIN_SUCCESS:
    raise RuntimeError(
        f"Block-permutation placebo: only {len(placebo_effects)} successful "
        f"runs (need ≥{PERMUTATION_MIN_SUCCESS}); refuter cannot be trusted."
    )

# %% [markdown]
# <a id="compared-on-t-statistics-not-on-effect-sizes"></a>
#
# ### 比较 t 统计量，而非效应大小
#
# 置换处理变量也会打断它与控制变量之间的联系。第二阶段将残差化后的结果变量对残差化后的处理变量作回归，因此处理变量中可由控制变量解释的变动已从分母中剔除。置换后，控制变量无法再解释处理变量，其残差方差随之增大。无论是否存在真实效应，安慰剂效应都会因此机械性地小于观测效应。把未经标准化的观测效应与这样的分布比较，会得出标准误并不支持的显著性结论。每次置换都用该次的效应估计值除以该次估计的标准误，得到 t 统计量。这样便抵消了尺度差异，只留下处理与结果之间的对应关系。
#
# p 值是安慰剂分布中至少与观测统计量同样极端的抽样所占的比例。由于观测统计量本身也是该分布可能产生的一次抽样，计算时使用加一修正。如果没有这项修正，只要没有一次安慰剂抽样达到观测统计量的极端程度，程序就会报告 p 值为零，而有限次数的置换无法确立这一结论。抽样 n 次时，可报告的最小值为 1 / (n + 1)，程序会将这一下限与 p 值一并打印。这个量过去曾被误称为错误发现率。
#
# **抵消尺度差异后仍有哪些局限？** 这样做消除了一种已知偏差，却无法保证检验得到正确校准。置换检验的有效性要求被置换的标签在零假设下可交换。当具有持续性的混杂因素可以预测处理变量时，这一条件就不成立。置换在打破效应的同时也打破了混杂关系，因此本身有偏的估计值会远离其置换零分布，检验报告的就是这段距离。在十二个真实效应恰为零、混杂因素具有持续性 AR(1) 结构的合成面板上，按常用的 5% 显著性水平比较，使用学生化统计量仍有五个面板拒绝零假设，直接比较效应估计值则有十一个。`10_case_study_insights` 记录了这项测量。下方的计数应解读为观测结果与打乱处理后的结果相比有多极端，不能直接当作显著性水平。

# %%
if len(placebo_t_stats) > 10:
    placebo_mean = np.mean(placebo_t_stats)
    placebo_std = np.std(placebo_t_stats)
    z_score = (manual_t_hac - placebo_mean) / placebo_std if placebo_std > 0 else np.inf
    # 加一修正使下文的下限为 1 / (n + 1)，见上文说明。
    permutation_p = empirical_permutation_p(np.asarray(placebo_t_stats), manual_t_hac)

    # 显示文字：安慰剂 t 统计量均值：`{placebo_mean:.4f}`
    print(f"   Placebo t mean: {placebo_mean:.4f}")
    # 显示文字：安慰剂 t 统计量标准差：`{placebo_std:.4f}`
    print(f"   Placebo t std:  {placebo_std:.4f}")
    # 显示文字：观测 t 统计量（Driscoll–Kraay）：`{manual_t_hac:.4f}`
    print(f"   Observed t (Driscoll-Kraay): {manual_t_hac:.4f}")
    # 显示文字：相对安慰剂分布的 z 分数：`{z_score:.2f}`
    print(f"   Z-score vs placebo: {z_score:.2f}")
    # 显示文字：置换 p 值：`{permutation_p:.4f}`（下限 `{1 / (len(placebo_t_stats) + 1):.4f}`）
    print(
        f"   Permutation p-value: {permutation_p:.4f} (floor {1 / (len(placebo_t_stats) + 1):.4f})"
    )

    # 显示文字：至少与观测统计量同样极端的安慰剂抽样次数：`{int(round(permutation_p * (len(placebo_t_stats) + 1))) - 1}`／`{len(placebo_t_stats)}`
    print(
        f"   Placebo draws at least as extreme: "
        f"{int(round(permutation_p * (len(placebo_t_stats) + 1))) - 1} of {len(placebo_t_stats)}"
    )
    # 显示文字：安慰剂效应的标准差为 `{np.std(placebo_effects):.6f}`，Driscoll–Kraay 标准误为 `{manual_se_hac:.6f}`。不论二者的比值如何，上面的比较都使用 t 统计量
    print(
        f"   Placebo effect spread {np.std(placebo_effects):.6f} against a Driscoll-Kraay "
        f"standard error of {manual_se_hac:.6f}; the comparison above is on t-statistics, "
        f"which holds whatever the ratio of those two turns out to be"
    )
else:
    # 显示文字：成功完成的置换次数不足
    print("   Insufficient successful permutations")
    z_score = None
    permutation_p = None

# %% [markdown]
# **z 分数与 p 值可能给出不同印象，应以计数为准。** z 分数以安慰剂标准差为单位，衡量观测 t 统计量离安慰剂*均值*有多远，对应以该均值为中心的正态分布。置换 p 值则直接计算多少个安慰剂抽样的绝对值达到观测统计量的幅度。当安慰剂分布不以零附近为中心时，两者回答不同的问题，只有计数直接描述该检验实际构造的零分布。因此应先查看上文打印的计数及其旁边的均值、标准差，再看 z 分数。
#
# **此处的零分布并不以零为中心，应先调查原因。** 如果置换确实实现了“没有关联”，安慰剂统计量理应围绕零。两种直观解释都经不起核查：按资产代码对拟合残差去均值后，安慰剂估计仍为正；按日期去均值后也如此。因此，这一现象既不能用保留下来的资产间成分解释，也不能用保留下来的日期间成分解释。真正原因在这里尚无定论。在弄清前，应优先读计数：不管分布中心在哪里，“置换处理有多常达到观测统计量的幅度”仍是成立的问题。z 分数则是用安慰剂标准差衡量与该中心的距离，描述的是一个原因尚未弄清的分布。

# %% [markdown]
# 在决策时点切分前后两段，保证任何一段都不会只包含某个横截面的一部分。前面截取子样本时保留完整日期，原因也相同。

# %%
# 显示文字：3. 子样本稳定性检验（按时间分为前后两半）
print("\n3. SUBSET STABILITY TEST (temporal halves)")
midpoint_date = unique_dates[len(unique_dates) // 2]
df_first_half = df[decision_times < midpoint_date]
df_second_half = df[decision_times >= midpoint_date]

if len(df_first_half) > 100 and len(df_second_half) > 100:
    result_first = manual_dml_timeseries(
        df_first_half[outcome_col].values,
        df_first_half[treatment_col].values,
        df_first_half[confounder_cols].values,
        n_folds=3,
        groups=df_first_half[mds.date_col].to_numpy(),
        horizon=FORWARD_HORIZON,
    )
    result_second = manual_dml_timeseries(
        df_second_half[outcome_col].values,
        df_second_half[treatment_col].values,
        df_second_half[confounder_cols].values,
        n_folds=3,
        groups=df_second_half[mds.date_col].to_numpy(),
        horizon=FORWARD_HORIZON,
    )

    effect_first = result_first["theta"]
    se_first = result_first["se_hac"]
    effect_second = result_second["theta"]
    se_second = result_second["se_hac"]

    # 显示文字：前半段效应：`{effect_first:.6f}`（标准误：`{se_first:.6f}`）
    print(f"   First half effect:  {effect_first:.6f} (SE: {se_first:.6f})")
    # 显示文字：后半段效应：`{effect_second:.6f}`（标准误：`{se_second:.6f}`）
    print(f"   Second half effect: {effect_second:.6f} (SE: {se_second:.6f})")

    diff = abs(effect_first - effect_second)
    diff_se = np.sqrt(se_first**2 + se_second**2)
    diff_z = diff / diff_se if diff_se > 0 else 0

    # 显示文字：差值：`{diff:.6f}`（z = `{diff_z:.2f}`）
    print(f"   Difference: {diff:.6f} (z = {diff_z:.2f})")

    # 显示文字：前半段：`{midpoint_date}` 之前的 `{len(df_first_half):,}` 行
    print(f"   First half: {len(df_first_half):,} rows before {midpoint_date}")
    # 显示文字：后半段：自 `{midpoint_date}` 起的 `{len(df_second_half):,}` 行
    print(f"   Second half: {len(df_second_half):,} rows from {midpoint_date}")
else:
    # 显示文字：子样本检验的数据不足
    print("   Insufficient data for subset test")

# %% [markdown]
# <a id="6-nuisance-model-sensitivity"></a>
#
# ## 6. 对辅助模型选择的敏感性
#
# DML 结果依赖辅助模型的质量。下面比较不同选择。

# %%
results = []

nuisance_models = [
    ("Linear", Ridge(alpha=1.0), Ridge(alpha=1.0)),
    (
        "GBM (shallow)",
        GradientBoostingRegressor(n_estimators=50, max_depth=2, random_state=SEED),
        GradientBoostingRegressor(n_estimators=50, max_depth=2, random_state=SEED),
    ),
    (
        "GBM (deep)",
        GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=SEED),
        GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=SEED),
    ),
]

cv_sensitivity = panel_folds(3)

for name, model_y, model_t in nuisance_models:
    dml_test = LinearDML(model_y=model_y, model_t=model_t, cv=cv_sensitivity, random_state=SEED)
    dml_test.fit(Y, T, W=W)
    ate = float(dml_test.ate())
    results.append({"Nuisance Model": name, "ATE Estimate": ate})

sensitivity_df = pd.DataFrame(results)
print("\n" + "=" * 60)
print("NUISANCE MODEL SENSITIVITY")
print("=" * 60)
print(sensitivity_df.to_string(index=False))
# 当不同设定给出的估计在零两侧对称分布时，用绝对值作比会得到 1.00 倍，看上去好像毫无差异，而这恰好是选择辅助模型改变结论方向、而不只是改变幅度的情况。使用带正负号的取值范围就不会掩盖这一点。
lo = float(sensitivity_df["ATE Estimate"].min())
hi = float(sensitivity_df["ATE Estimate"].max())
# 显示文字：`{len(sensitivity_df)}` 种辅助模型设定得到的估计从 `{lo:.6f}` 到 `{hi:.6f}`，极差为 `{hi - lo:.6f}`，单位与 `{outcome_col}` 相同
print(
    f"\nAcross {len(sensitivity_df)} nuisance specifications the estimate spans "
    f"{lo:.6f} to {hi:.6f}, a range of {hi - lo:.6f} in {outcome_col} units"
)
# 显示文字：各设定的符号是否一致：`{('all' if lo * hi > 0 else 'not all')}`
print(f"  Specifications agreeing in sign: {'all' if lo * hi > 0 else 'not all'}")

# %% [markdown]
# <a id="7-results-summary"></a>
#
# ## 7. 结果汇总

# %%
print("\n" + "=" * 60)
print("CHAPTER 15 NOTEBOOK RESULTS: 03_econml_dml.py")
print("=" * 60)

results_summary = {
    "naive_estimate": naive_estimate,
    "naive_se_iid": se_iid,
    "naive_se_hac": se_hac,
    "naive_ci_lower": naive_ci[0],
    "naive_ci_upper": naive_ci[1],
    "manual_dml_estimate": manual_ate,
    "manual_dml_se_iid": manual_se_iid,
    "manual_dml_se_hac": manual_se_hac,
}

if dml_estimate is not None:
    results_summary["econml_dml_estimate"] = dml_estimate
    results_summary["econml_dml_ci_lower"] = dml_ci_lower
    results_summary["econml_dml_ci_upper"] = dml_ci_upper
    results_summary["bias_from_confounding"] = bias
    results_summary["bias_pct"] = bias_pct

if z_score is not None:
    results_summary["placebo_z_score"] = z_score
if permutation_p is not None:
    results_summary["permutation_p"] = permutation_p

for key, value in results_summary.items():
    if isinstance(value, float):
        print(f"{key}: {value:.6f}")
    else:
        print(f"{key}: {value}")

# %% [markdown]
# <a id="key-methodological-points"></a>
#
# ## 关键方法问题
#
# <a id="the-four-choices-that-decide-whether-the-estimate-means-anything"></a>
#
# ### 决定估计是否有意义的四项选择
# 1. **按决策时点交叉拟合，并剔除重叠标签、设置隔离期。** 删除标签窗口与测试窗口重叠的训练行，测试窗口之后再留缓冲区（Chernozhukov 等，2017；de Prado，2018）。
# 2. **使用 Driscoll–Kraay 标准误。** 沿时间方向修正序列相关性，并纳入同一日期的横截面依赖，避免把相关资产当作额外的独立观测。
# 3. **在实体内部分块置换。** 用仍保留原有持续性的处理变量构造安慰剂分布。
# 4. **遍历多种辅助模型。** 点估计依赖第一阶段的拟合，不同设定之间的分散程度如实反映结论的不确定范围。

# %% [markdown]
# <a id="three-intervals-on-one-effect"></a>
#
# ### 同一个效应的三种不确定性描述
#
# 对同一个量，本笔记本给出三种并不一致的不确定性描述。EconML 的 `ate_interval` 将残差化后的各观测视为独立抽样。手动 DML 使用 Driscoll–Kraay 标准误，先按决策时点聚合，从而吸收各只 ETF 在同一天共享的变动。置换检验则将估计与在每只 ETF 内打乱处理变量得到的零分布作比较。
#
# 结果有差异不能单独归咎于其中任何一种方法。这是使用面板数据的代价：区间是否可信，取决于它对哪些观测彼此独立的处理是否合理。52,000 条“ETF－交易日”记录并不等于 52,000 次独立观测。

# %%
se_inflation = se_hac / se_iid

# 显示文字：定量结果
print("Quantitative Findings")
print("-" * 40)
# 显示文字：标准误放大倍数，Driscoll–Kraay 相对独立同分布：`{se_inflation:.2f}` 倍
print(f"SE inflation, Driscoll-Kraay over iid: {se_inflation:.2f}x")
if dml_estimate is not None:
    direction = "larger" if abs(naive_estimate) > abs(dml_estimate) else "smaller"
    # 显示文字：调整使斜率改变了 `{abs(bias_pct):.1f}`%。按绝对值比较，未经调整的估计相对于调整后估计的大小关系为 `{direction}`。
    print(
        f"Adjustment moves the slope by {abs(bias_pct):.1f}% - the unadjusted estimate is "
        f"{direction} in magnitude"
    )
    if not np.isnan(dml_ci_lower):
        # 显示文字：EconML DML：`{dml_estimate:.6f}`，独立同分布 95% 置信区间 [`{dml_ci_lower:.6f}`，`{dml_ci_upper:.6f}`]，宽度 `{dml_ci_upper - dml_ci_lower:.6f}`
        print(
            f"EconML DML: {dml_estimate:.6f}, iid 95% CI "
            f"[{dml_ci_lower:.6f}, {dml_ci_upper:.6f}], width {dml_ci_upper - dml_ci_lower:.6f}"
        )
    else:
        # 显示文字：EconML DML：`{dml_estimate:.6f}`（无可用区间）
        print(f"EconML DML: {dml_estimate:.6f} (interval unavailable)")
# 显示文字：手动 DML：`{manual_ate:.6f}`，Driscoll–Kraay 95% 置信区间 [`{manual_ci[0]:.6f}`，`{manual_ci[1]:.6f}`]，宽度 `{manual_ci[1] - manual_ci[0]:.6f}`
print(
    f"Manual DML:  {manual_ate:.6f}, Driscoll-Kraay 95% CI "
    f"[{manual_ci[0]:.6f}, {manual_ci[1]:.6f}], width {manual_ci[1] - manual_ci[0]:.6f}"
)
# 显示文字：朴素 OLS：`{naive_estimate:.6f}`，Driscoll–Kraay 95% 置信区间 [`{naive_ci[0]:.6f}`，`{naive_ci[1]:.6f}`]
print(
    f"Naive OLS:   {naive_estimate:.6f}, Driscoll-Kraay 95% CI [{naive_ci[0]:.6f}, {naive_ci[1]:.6f}]"
)
if z_score is not None:
    # 显示文字：安慰剂 z 分数（根据 t 统计量）：`{z_score:.2f}`
    print(f"Placebo z-score (on t-statistics): {z_score:.2f}")
if permutation_p is not None:
    # 显示文字：置换 p 值：`{permutation_p:.4f}`
    print(f"Permutation p-value: {permutation_p:.4f}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **DML 提供经过调整的估计，仍需要识别假设。** 只有在所依赖的假设成立时，正交化系数才能作因果解释：处理前控制变量充分、满足正值性、没有干扰效应，并且指定的 DAG 正确。
#
# 2. **稳健标准误必须匹配数据的方向。** 21 天标签相互重叠，独立同分布标准误因而偏小。在堆叠面板上，普通 Newey–West 修正沿错了方向，滞后实际上跨的是横截面。Driscoll–Kraay 先按决策时点聚合。上文打印的标准误放大倍数衡量的正是这一修正带来的差异。
#
# 3. **手动 DML 与 EconML 原理一致，数值可以不同。** 点估计会随辅助模型的灵活性而动，第 6 节展示了变化的幅度。Neyman 正交性保证的是对辅助模型误差的一阶敏感度性质，不保证选择不同辅助模型都得到一致的数值。
#
# 4. **反驳检验所用的单位必须名实相符。** 只有按各实体自身的交易日分块，置换才会保留自相关。对展平的面板作相同调用，只会打乱同一天横截面的一段，变成原本要避免的独立同分布式乱序。前向滚动折及时间对半分割也需要遵循相同的单位要求。
#
# 5. **混杂偏差的符号应由结果决定。** 本例中控制变量使动量斜率朝一个方向变化；在 `02_dowhy_causal_graph` 中，对加密资产资金费溢价的调整却朝另一个方向。具体到本份数据，应查看上面实际打印的比较数值来判断。
