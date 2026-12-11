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
# <a id="factor-zoo-validation-via-post-double-selection-lasso"></a>
#
# # 用双重选择后 LASSO 检验“因子动物园”
#
# **第 15 章：因果机器学习**
#
# 本笔记本用双重选择后 LASSO 检验，在控制十个主成分后，动态管理组合的因子收益能否为 SPY 提供额外的时间序列解释力。这是一个精简的因子张成检验，用到本章介绍的 Belloni–Chernozhukov–Hansen 变量选择思路。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 区分朴素的单因子关联与给定其他控制变量后的因子载荷。
# - 使用遵循时间顺序的交叉验证，实施两次 LASSO 选择。
# - 将两次选中变量的并集纳入含截距的 OLS 回归，并使用 HAC 推断。
# - 解释这一练习能就众多候选因子确立什么、不能确立什么。
#
# **对应章节**：第 14 章第 14.1 节（为何研究潜在因子），以及第 15 章第 15.4 节（用 DML 分离因子效应）。
#
# **前置知识**：[`01_pca_equity_sectors`](../14_latent_factors/01_pca_equity_sectors.ipynb) 和 [`03_econml_dml`](03_econml_dml.ipynb)。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备工作
#
# ETF 数据是日频数据，因此按样本量的立方根确定 Newey–West 带宽，作为处理序列依赖的透明默认规则。带宽在去掉 60 天预热期之后计算。

# %%
# 中文说明
# 使用双重选择后 LASSO 验证因子张成关系。
"""Factor-spanning validation with post-double-selection LASSO."""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import statsmodels.api as sm
from sklearn.decomposition import PCA
from sklearn.linear_model import Lasso
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt, zero_line

# %% tags=["parameters"]
START_DATE = "2006-01-01"
END_DATE = "2024-12-31"
MIN_OBSERVATIONS = 252
N_PCA_FACTORS = 10
N_CV_SPLITS = 5
N_ALPHAS = 60
SIGNIFICANCE_LEVEL = 0.05
MAX_SYMBOLS = 0  # 0 = all eligible symbols
OUTCOME_SYMBOL = "SPY"
WARMUP = 60
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="1-build-a-balanced-disjoint-etf-panel"></a>
#
# ## 1. 构建平衡面板，将目标 ETF 与构造因子的资产分开
#
# 从因子构建范围中排除 SPY，只将它用作结果变量。源数据中各 ETF 的成立日期不同。将成立前的观测填为零相当于虚构收益，因此只保留历史较长且在所要求样本的每个日期都有观测的资产代码。
#
# 这个准入规则基于当前整理的 ETF 清单，无法还原历史上每个时点实际可用的资产范围。因此这里只是样本内教学练习，不能视为已消除幸存者偏差的回测，也没有留出任何样本。

# %%
etf_data = load_etfs(start_date=START_DATE, end_date=END_DATE).sort(["symbol", "timestamp"])

duplicate_keys = etf_data.select(pl.struct("symbol", "timestamp").is_duplicated().sum()).item()
if duplicate_keys:
    raise ValueError(f"ETF input contains {duplicate_keys} duplicate symbol-timestamp keys")

etf_returns = etf_data.with_columns(
    pl.col("close").pct_change().over("symbol").alias("return")
).drop_nulls(subset=["return"])

n_source_dates = etf_returns["timestamp"].n_unique()
symbol_coverage = etf_returns.group_by("symbol").len().sort("symbol")
eligible_symbols = symbol_coverage.filter(
    (pl.col("len") == n_source_dates) & (pl.col("len") >= MIN_OBSERVATIONS)
)["symbol"].to_list()

if OUTCOME_SYMBOL not in eligible_symbols:
    raise ValueError(f"Outcome {OUTCOME_SYMBOL!r} lacks complete sample coverage")
if MAX_SYMBOLS > 0:
    eligible_symbols = eligible_symbols[:MAX_SYMBOLS]
    if OUTCOME_SYMBOL not in eligible_symbols:
        eligible_symbols.append(OUTCOME_SYMBOL)

# %% [markdown]
# 先按覆盖情况筛选，再透视为宽表，得到真正的平衡面板。通过判断空值与有限值的断言，可在执行时核实没有使用填补。

# %%
return_wide = (
    etf_returns.filter(pl.col("symbol").is_in(eligible_symbols))
    .pivot(on="symbol", index="timestamp", values="return")
    .sort("timestamp")
)

symbols_all = [column for column in return_wide.columns if column != "timestamp"]
if len(symbols_all) <= N_PCA_FACTORS + 1:
    raise ValueError("The balanced universe is too small for the requested PCA basis")
if return_wide.select(pl.sum_horizontal(pl.exclude("timestamp").null_count())).item() != 0:
    raise ValueError("Balanced return panel contains missing values")

returns_all = return_wide.select(symbols_all).to_numpy().astype(np.float64)
if not np.isfinite(returns_all).all():
    raise ValueError("Balanced return panel contains non-finite values")

outcome_idx = symbols_all.index(OUTCOME_SYMBOL)
outcome_return = returns_all[:, outcome_idx]
zoo_mask = np.ones(returns_all.shape[1], dtype=bool)
zoo_mask[outcome_idx] = False
zoo_returns = returns_all[:, zoo_mask]
zoo_symbols = [symbol for symbol in symbols_all if symbol != OUTCOME_SYMBOL]
T, N = zoo_returns.shape

# 显示文字：分析窗口：`{return_wide['timestamp'].min()}` 至 `{return_wide['timestamp'].max()}`（`{T:,}` 个交易日）
print(
    f"Analysis window: {return_wide['timestamp'].min()} to {return_wide['timestamp'].max()} "
    f"({T:,} trading days)"
)
# 显示文字：结果变量：`{OUTCOME_SYMBOL}`；因子构建范围：`{N}` 只历史较长的 ETF
print(f"Outcome: {OUTCOME_SYMBOL}; factor-building universe: {N} long-history ETFs")
# 显示文字：填补的缺失收益数：0
print("Missing returns imputed: 0")

# %% [markdown]
# <a id="2-extract-principal-component-controls"></a>
#
# ## 2. 提取主成分控制变量
#
# 标准化防止高波动 ETF 主导协方差结构。由于这些控制变量明确只用于样本内分析，最终的主成分基底在完整的预热后推断样本上拟合，不确定性以这个估计的基底为条件。下方变量选择则会在每一折内重新拟合标准化与 PCA 两项变换。

# %%
pca_scaler = StandardScaler()
zoo_returns_inference = zoo_returns[WARMUP:]
zoo_returns_scaled = pca_scaler.fit_transform(zoo_returns_inference)
pca = PCA(n_components=N_PCA_FACTORS, random_state=SEED)
factor_returns = pca.fit_transform(zoo_returns_scaled)

factor_names = [f"PC{i + 1}" for i in range(N_PCA_FACTORS)]
variance_table = pl.DataFrame(
    {
        "factor": factor_names,
        "variance_explained": pca.explained_variance_ratio_,
        "cumulative_variance": np.cumsum(pca.explained_variance_ratio_),
    }
).with_columns(pl.selectors.numeric().round(4))

# 显示文字：`{N_PCA_FACTORS}` 个主成分累计解释的方差比例：`{pca.explained_variance_ratio_.sum():.1%}`
print(
    f"Cumulative variance explained by {N_PCA_FACTORS} PCs: {pca.explained_variance_ratio_.sum():.1%}"
)
variance_table

# %% [markdown]
# <a id="3-construct-lagged-managed-portfolio-factors"></a>
#
# ## 3. 构建滞后的动态管理组合因子
#
# 每个组合使用截至 $t-1$ 的信息确定多头篮子与空头篮子，然后记录它们在 $t$ 的收益。四个候选因子仅在排序指标和回看窗口上有区别。

# %%
momentum_20d = np.zeros(T)
for t in range(20, T):
    momentum = zoo_returns[t - 20 : t].sum(axis=0)
    top = momentum >= np.percentile(momentum, 80)
    bottom = momentum <= np.percentile(momentum, 20)
    momentum_20d[t] = zoo_returns[t, top].mean() - zoo_returns[t, bottom].mean()

momentum_60d = np.zeros(T)
for t in range(60, T):
    momentum = zoo_returns[t - 60 : t].sum(axis=0)
    top = momentum >= np.percentile(momentum, 80)
    bottom = momentum <= np.percentile(momentum, 20)
    momentum_60d[t] = zoo_returns[t, top].mean() - zoo_returns[t, bottom].mean()

# %% [markdown]
# 低波动与均值回归组合反向使用排名：分别买入最低波动或近期表现最差的五分位组，卖出相反的一组。

# %%
low_vol = np.zeros(T)
for t in range(60, T):
    volatility = zoo_returns[t - 60 : t].std(axis=0)
    low = volatility <= np.percentile(volatility, 20)
    high = volatility >= np.percentile(volatility, 80)
    low_vol[t] = zoo_returns[t, low].mean() - zoo_returns[t, high].mean()

mean_reversion = np.zeros(T)
for t in range(5, T):
    recent_return = zoo_returns[t - 5 : t].sum(axis=0)
    losers = recent_return <= np.percentile(recent_return, 20)
    winners = recent_return >= np.percentile(recent_return, 80)
    mean_reversion[t] = zoo_returns[t, losers].mean() - zoo_returns[t, winners].mean()

# %% [markdown]
# 统一的预热期会在推断前去掉初始化的零值。这里的年化夏普比率只用于描述，不作为筛选标准。

# %%
candidate_names = ["Mom_20d", "Mom_60d", "LowVol", "MeanRev"]
candidates = np.column_stack([momentum_20d, momentum_60d, low_vol, mean_reversion])[WARMUP:]
outcome_trimmed = outcome_return[WARMUP:]
controls_trimmed = factor_returns
HAC_LAGS = max(1, int(len(outcome_trimmed) ** (1 / 3)))

candidate_summary = pl.DataFrame(
    {
        "factor": candidate_names,
        "annualized_sharpe": [
            candidates[:, i].mean() / candidates[:, i].std(ddof=1) * np.sqrt(252)
            for i in range(len(candidate_names))
        ],
        "daily_volatility": [candidates[:, i].std(ddof=1) for i in range(len(candidate_names))],
    }
).with_columns(pl.selectors.numeric().round(4))

# 显示文字：推断样本：`{len(outcome_trimmed):,}` 天；Newey–West 带宽：`{HAC_LAGS}` 阶滞后
print(f"Inference sample: {len(outcome_trimmed):,} days; Newey-West bandwidth: {HAC_LAGS} lags")
candidate_summary

# %% [markdown]
# <a id="4-match-the-naive-and-conditional-estimands"></a>
#
# ## 4. 对齐朴素估计和条件估计的目标
#
# 因子均值检验与回归载荷回答不同问题。下方比较固定估计目标：朴素斜率来自以一个候选因子解释 SPY 的回归；选择后的斜率还加入选定的 PCA 控制变量。两个模型均含截距，并使用相同的 Newey–West 协方差估计器。


# %%
def ols_hac_test(outcome: np.ndarray, design: np.ndarray, hac_lags: int) -> dict[str, float]:
    # 中文说明
    # 在含截距、使用 HAC 协方差的 OLS 回归中估计第一个斜率。
    """Estimate the first slope in an intercept-inclusive OLS-HAC regression."""
    design_2d = design.reshape(-1, 1) if design.ndim == 1 else design
    model = sm.OLS(outcome, sm.add_constant(design_2d)).fit(
        cov_type="HAC", cov_kwds={"maxlags": hac_lags}
    )
    return {
        "coef": float(model.params[1]),
        "se": float(model.bse[1]),
        "t_stat": float(model.tvalues[1]),
        "p_value": float(model.pvalues[1]),
    }


# %%
naive_results = []
for index, name in enumerate(candidate_names):
    result = ols_hac_test(outcome_trimmed, candidates[:, index], HAC_LAGS)
    naive_results.append({"factor": name, **result})

naive_table = pl.DataFrame(naive_results).with_columns(
    pl.col("coef", "se").round(4),
    pl.col("t_stat").round(2),
    pl.col("p_value").round(4),
)
naive_table

# %% [markdown]
# <a id="5-select-controls-without-leaking-future-folds"></a>
#
# ## 5. 选择控制变量时防止未来折的信息泄漏
#
# 每次 LASSO 都使用扩展窗口的时间序列切分。流水线在每个训练折内重新拟合输入缩放器、PCA 基底及控制变量缩放器，因此后来的观测不能改变较早验证期的预测。使用固定且覆盖面广的 alpha 网格，避免利用全期目标序列来设定候选惩罚强度。


# %%
def fit_lasso_selector(target: np.ndarray, pca_inputs: np.ndarray) -> dict:
    # 中文说明
    # 通过交叉验证对 PCA–LASSO 流水线调参，各折仅用本折训练数据拟合变换，最后返回使用选定参数在全样本上拟合后选中的变量集合。
    """Tune a fold-local PCA-LASSO pipeline and return its full-sample support."""
    alpha_grid = np.geomspace(1e-8, 1e-2, N_ALPHAS)
    pipeline = make_pipeline(
        StandardScaler(),
        PCA(n_components=N_PCA_FACTORS, random_state=SEED),
        StandardScaler(),
        Lasso(max_iter=20_000, random_state=SEED),
    )
    search = GridSearchCV(
        pipeline,
        {"lasso__alpha": alpha_grid},
        cv=TimeSeriesSplit(n_splits=N_CV_SPLITS),
        scoring="neg_mean_squared_error",
        # 网格很小，设计矩阵只有几千行；如果每个核心都启动一个工作进程，会把整台机器的资源都从同时运行的其他笔记本那里抢走。
        n_jobs=1,
    )
    search.fit(pca_inputs, target)
    coefficients = search.best_estimator_.named_steps["lasso"].coef_
    return {
        "selected": np.flatnonzero(np.abs(coefficients) > 1e-10),
        "alpha": float(search.best_params_["lasso__alpha"]),
    }


# %% [markdown]
# 第一次选择找出能够解释 SPY 的 PCA 控制变量，第二次找出与候选因子相关的 PCA 控制变量。取两者的并集，可以避免只看一条预测方程时遗漏重要控制变量，从而保护目标因子的斜率估计。


# %%
def double_selection_test(
    outcome: np.ndarray,
    candidate: np.ndarray,
    controls: np.ndarray,
    pca_inputs: np.ndarray,
    control_names: list[str],
    hac_lags: int,
) -> dict:
    # 中文说明
    # 针对一个候选因子的斜率，执行双重选择后的估计与 HAC 推断。
    """Run post-double-selection and HAC inference for one candidate slope."""
    outcome_selection = fit_lasso_selector(outcome, pca_inputs)
    candidate_selection = fit_lasso_selector(candidate, pca_inputs)
    selected_union = sorted(
        set(outcome_selection["selected"]) | set(candidate_selection["selected"])
    )

    final_design = candidate.reshape(-1, 1)
    if selected_union:
        final_design = np.column_stack([candidate, controls[:, selected_union]])
    inference = ols_hac_test(outcome, final_design, hac_lags)

    return {
        **inference,
        "n_outcome": len(outcome_selection["selected"]),
        "n_candidate": len(candidate_selection["selected"]),
        "n_union": len(selected_union),
        "outcome_alpha": outcome_selection["alpha"],
        "candidate_alpha": candidate_selection["alpha"],
        "selected_names": [control_names[i] for i in selected_union],
    }


# %% [markdown]
# <a id="6-run-post-double-selection-for-the-four-candidates"></a>
#
# ## 6. 对四个候选因子实施双重选择后估计

# %%
post_results = []
for index, name in enumerate(candidate_names):
    result = double_selection_test(
        outcome_trimmed,
        candidates[:, index],
        controls_trimmed,
        zoo_returns_inference,
        factor_names,
        HAC_LAGS,
    )
    post_results.append({"factor": name, **result})

post_table = pl.DataFrame(post_results).select(
    "factor",
    pl.col("coef").round(4),
    pl.col("se").round(4),
    pl.col("t_stat").round(2),
    pl.col("p_value").round(4),
    "n_outcome",
    "n_candidate",
    "n_union",
)
post_table

# %% [markdown]
# <a id="7-compare-uncertainty-and-selection-breadth"></a>
#
# ## 7. 比较不确定性和入选控制变量的范围
#
# 左图比较控制 PCA 前后 SPY 对同一因子的载荷，并给出常用双侧水平下的 Newey–West 区间。右图显示两步 LASSO 各自选中了什么。最终回归中并集的含义要结合这两次选择理解：如果结果方程保留整个基底，无论候选因子方程选了哪些成分，并集都是全部成分。这时双重选择后的估计实际上就等同于控制全部成分。

# %%
factor_positions = np.arange(len(candidate_names))
naive_coef = np.array([result["coef"] for result in naive_results])
naive_se = np.array([result["se"] for result in naive_results])
post_coef = np.array([result["coef"] for result in post_results])
post_se = np.array([result["se"] for result in post_results])
outcome_selected = np.array([result["n_outcome"] for result in post_results])
candidate_selected = np.array([result["n_candidate"] for result in post_results])
figure_subtitle = (
    f"HAC estimates; {N}-ETF factor zoo; {return_wide['timestamp'].min()} "
    f"to {return_wide['timestamp'].max()}"
)

# %% [markdown]
# 系数子图除了用颜色外，也用位置与标记形状区分两项估计，因此灰度显示仍可辨认。选择数量的条形从零开始。

# %%
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"], sharey=True)

axes[0].errorbar(
    naive_coef,
    factor_positions - 0.12,
    xerr=1.96 * naive_se,
    fmt="o",
    color=COLORS["neutral"],
    capsize=3,
    label="Naive",
)
axes[0].errorbar(
    post_coef,
    factor_positions + 0.12,
    xerr=1.96 * post_se,
    fmt="s",
    color=COLORS["blue"],
    capsize=3,
    label="Post-double-selection",
)
zero_line(axes[0], axis="x")
axes[0].set_yticks(factor_positions, candidate_names)
# 显示文字：SPY 载荷（斜率）
axes[0].set_xlabel("SPY loading (slope)")
_ = axes[0].legend(loc="best")

# 显示文字：为 SPY 选中
axes[1].barh(
    factor_positions - 0.18,
    outcome_selected,
    height=0.34,
    color=COLORS["blue"],
    alpha=0.85,
    label="Selected for SPY",
)
# 显示文字：为候选因子选中
axes[1].barh(
    factor_positions + 0.18,
    candidate_selected,
    height=0.34,
    color=COLORS["amber"],
    alpha=0.85,
    label="Selected for the candidate",
)
axes[1].set_xlim(0, N_PCA_FACTORS)
# 显示文字：入选的 PCA 控制变量（个数）
axes[1].set_xlabel("Selected PCA controls (count)")
# 结果方程的 LASSO 对每个候选因子都保留了全部十个成分，因此每根深蓝柱都占满横轴，子图内没有空闲角落。若把图例放在里面，就会叠在同色的柱上难以辨认，因此将其放在子图上方。
axes[1].legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, fontsize=8)
axes[1].invert_yaxis()

# 显示文字：控制 PCA 前后 SPY 的因子载荷
add_message_title(
    axes[0],
    "SPY loading before and after PCA conditioning",
    subtitle=figure_subtitle,
)
# 显示文字：两幅子图共用列出候选因子名称的纵轴。左图中，各因子的 SPY 载荷分别用朴素估计和双重选择后估计绘制，两者在纵向略微错开，标记形状不同，均带水平 Newey–West 区间，并在零处绘制垂直参考线。右图是分组水平条形图，显示对每个因子，两步 LASSO 各自选中了十个 PCA 控制变量中的多少个；一根柱代表 SPY 方程，另一根代表候选因子方程，图例加以区分。最终回归使用两者的并集。
show_with_alt(
    fig,
    "Two panels sharing a vertical axis of candidate factor names. The left panel plots each "
    "factor's SPY loading twice, the naive estimate and the post-double-selection estimate at "
    "slightly offset heights with different marker shapes, each with a horizontal "
    "Newey-West interval and a vertical line at zero. The right panel is a grouped "
    "horizontal bar chart of how many of the ten PCA controls each LASSO selected for that "
    "factor, one bar for the SPY equation and one for the candidate equation, with a legend "
    "naming them; the regression uses their union.",
)

# %% [markdown]
# **解读**：朴素斜率同时反映各动态管理因子与 SPY 的关系，以及因子与广泛市场共同变动的相关性。加入 PCA 基底后，系数绝对值向零收缩，HAC 区间包含零。结果方程的 LASSO 保留全部十个主成分，因此这个低维例子实际上成了一个保守的、控制全部主成分的张成检验。
#
# 本例并非直接复现 Feng、Giglio 与 Xiu（2020）。他们的目标是利用大量测试资产估计横截面的随机折现因子（SDF）载荷。这里的目标是对不属于因子构建范围的单只 ETF 估计条件时间序列载荷，从而单独展示双重选择后估计的机制，并不声称估计了 SDF 或因果效应。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **比较相同的目标**：两列都在检验 SPY 对候选因子的载荷，条件估计唯一的区别是加入所选的 PCA 控制变量。
# 2. **变量选择内部也要做时序验证**：使用扩展窗口，并在各折内部缩放和拟合 PCA，防止后续观测进入较早的验证过程。
# 3. **序列依赖会改变不确定性**：使用含截距的 Newey–West 推断，取代基于独立同分布的均值检验以及手动 HC1 计算。
# 4. **缺失数据的处理属于估计目标的一部分**：分析使用历史较长的资产构建平衡面板，避免将成立前的观测转成零收益。
# 5. **适用范围仍有限**：所得系数是样本内关联，以估计的主成分和当前整理的 ETF 资产范围为条件。要进行横截面 SDF 推断及符合历史时点的资产定价验证，还需要更丰富的设计。
#
# **与第 15.3 节的联系**：双重选择后估计通过取两类控制变量的并集，保护一个目标系数；一类变量预测结果，另一类预测目标因子。若推进至生产级研究，下一步需要加入与历史时点相符的资产范围、横截面测试资产，以及针对所估 SDF 载荷设计的推断方法。
