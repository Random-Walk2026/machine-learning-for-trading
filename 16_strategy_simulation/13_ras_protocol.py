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
# <a id="charging-a-strategy-for-the-class-it-was-chosen-from"></a>
#
# # 根据候选集合对入选策略的表现作扣减
#
# **Docker 镜像**：`ml4t`
#
# **书中对应内容**：第 16 章第 16.7 节，策略层面的过拟合控制。
#
# 本篇使用 `ml4t-diagnostic` 演示如何用 Rademacher Anti-Serum（RAS）方法检测回测过拟合。
#
# **学习目标**
#
# - 估计有限策略集合的经验 Rademacher 复杂度。
# - 按原始采样频率的单位计算 RAS 下界，再将结果年化。
# - 对比 RAS 与折减夏普比率（DSR）的假设和输出。
# - 解读针对夏普比率、信息系数和参数网格的 RAS 诊断结果。
#
# **前置知识**：熟悉夏普比率、信息系数、多重检验和 NumPy 数组运算。
#
# <a id="two-corrections-two-different-questions"></a>
#
# ## 两种修正方法回答两个不同的问题
#
# | 比较维度 | DSR | RAS |
# |--------|-----|-----|
# | 相关性 | 原始试验次数需另行调整为有效试验次数 | 使用候选策略的表现矩阵 |
# | 假设 | 对夏普比率的抽样分布作渐近近似 | 次高斯假设下的有限样本下界 |
# | 输出 | 超过选择基准的尾概率 | 表现下界 |
# | 计算 | 已知试验统计量后可用闭式公式计算 | 用蒙特卡洛方法估计复杂度 |
#
# <a id="the-vocabulary-defined-once"></a>
#
# ## 术语定义
#
# - **Rademacher 复杂度（R̂）**：衡量候选集合拟合随机符号的能力。
# - **Massart 界**：考虑尺度的有限候选集合上界。
# - **RAS 调整**：θ ≥ θ̂ - 2R̂ - estimation_error
# - **数据窥探偏差**：挑选“最佳”策略所产生的选择偏差。
#
# <a id="references"></a>
#
# ## 参考文献
#
# - Paleologo, G. (2024). "Elements of Quantitative Investing"，第 8 章。
# - Mohri, Rostamizadeh & Talwalkar (2018). "Foundations of Machine Learning"

# %%
# 中文说明
# 演示如何以 Rademacher 复杂度校正策略选择带来的偏差。
"""Demonstrate Rademacher complexity adjustments for strategy selection."""

import math

import numpy as np

# 可视化
import plotly.graph_objects as go

# ml4t-diagnostic 的 RAS 函数
from ml4t.diagnostic.evaluation.stats import (
    deflated_sharpe_ratio_from_statistics,
    rademacher_complexity,
    ras_ic_adjustment,
    ras_sharpe_adjustment,
)
from plotly.subplots import make_subplots
from scipy import stats

from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
# 正式运行的默认设置；Papermill 在此单元之后注入覆盖值
N_SIMULATIONS = 5000
CLASS_PERIODS = 252
CLASS_CANDIDATES = 100
SWEEP_PERIODS = 504
SWEEP_CANDIDATES = 500
IC_PERIODS = 252
IC_SIGNALS = 50
IC_TRUE_SIGNALS = 5
IC_TRUE_VALUE = 0.03
IC_KAPPA = 0.1
IC_HURDLE = 0.01
GRID_HURDLE = 0.5
HOURLY_DAYS = 90
CHECK_SHARPE = 1.0
CHECK_SAMPLES = 504
CHECK_TRIALS = 100
CHECK_VARIANCE = 0.3
CONFIDENCE = 0.05
SEED = 42

# %% [markdown]
# <a id="what-each-setting-decides"></a>
#
# ### 各项设置决定什么？
#
# **蒙特卡洛抽样次数。** 复杂度估计要对多少个随机符号向量取平均。它只控制复杂度估计的精度。
#
# **候选策略集合实验。** 设定候选个数及历史长度，在相同数量下比较独立、相关和完全相同的候选集合。固定数量与历史长度，才能让差异反映依赖关系，而非规模不同。
#
# **参数扫描实验。** 在一个较大的相关候选集合上应用夏普比率调整。候选越多，扣减越大；历史越长，扣减越小。
#
# **信号实验。** 确定候选信号数、其中真实信号的数目，以及真实信号的强度。所选参数让少数真信号混在大量噪声中，这正是调整所应对的情况。
#
# **置信度。** 定义允许下界失效的概率。数值越小，所要求的保证越强，相应扣减也越大。

# %%
set_global_seeds(SEED)
EULER_MASCHERONI = 0.5772156649

# %% [markdown]
# <a id="a-deflated-sharpe-ratio-to-compare-against"></a>
#
# ### 用于对照的经校正夏普比率
#
# 这里包含一个独立的 DSR 辅助函数，使我们能在相同数据上比较其输出与 RAS 调整。


# %%
def _expected_max_sharpe(variance_trials: float, n_trials: int) -> float:
    # 中文说明
    # 以原始采样频率为单位的试验夏普比率最大值的期望。
    """Expected maximum trial Sharpe in its native sampling frequency."""
    if n_trials <= 1 or variance_trials <= 0:
        return 0.0
    z1 = stats.norm.ppf(1.0 - (1.0 / n_trials))
    z2 = stats.norm.ppf(1.0 - (np.exp(-1.0) / n_trials))
    weight = (1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2
    return float(np.sqrt(variance_trials) * weight)


# %% [markdown]
# 格式化函数将按原频率计算与年化展示分开，以免 DSR 基准与实际观察到的夏普比率使用不同单位。


# %%
def _format_dsr_result(
    probability: float,
    z_score: float,
    expected_max: float,
    annualizer: float,
    observed_sharpe: float,
    confidence_level: float,
) -> dict[str, float | bool]:
    # 中文说明
    # 按本篇使用的年化尺度给出 DSR 的各组成项。
    """Expose DSR components on the annualized scale used by the notebook."""
    expected_max_annual = expected_max * annualizer
    return {
        "dsr": probability,
        "z_score": z_score,
        # 采用 `sf` 而非 `1 - cdf`：用一减去接近一的概率会发生相消，只剩少量有效数字，从 z = 9 起甚至恰好返回 0。
        "p_value": float(stats.norm.sf(z_score)),
        "expected_max_sharpe": expected_max_annual,
        "adjusted_sharpe": observed_sharpe - expected_max_annual,
        "is_significant": probability >= confidence_level,
    }


# %% [markdown]
# 本地 DSR 辅助函数明确写出了这一单位换算过程。它是下文在固定输入下进行比较的教学基准，不能替代库中的实现。


# %%
def deflated_sharpe_ratio(
    observed_sharpe: float,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    n_samples: int = 252,
    n_trials: int = 1,
    variance_trials: float = 0.0,
    confidence_level: float = 0.95,
    return_format: str = "probability",
    return_components: bool = False,
    periods_per_year: int = 252,
) -> float | dict[str, float | bool]:
    # 中文说明
    # 根据年化夏普统计量和原始频率的观测数计算 DSR。
    """Compute DSR from annualized Sharpe statistics and native observations."""
    annualizer = np.sqrt(periods_per_year)
    observed_native = observed_sharpe / annualizer
    variance_native = max(variance_trials, 0.0) / periods_per_year
    expected_max = _expected_max_sharpe(variance_native, n_trials)
    variance = 1.0 - skewness * observed_native + ((kurtosis - 1.0) / 4.0) * observed_native**2
    denominator = np.sqrt(max(variance, 1e-12))
    z_score = (observed_native - expected_max) * np.sqrt(max(n_samples - 1, 1)) / denominator
    probability = float(stats.norm.cdf(z_score))
    components = _format_dsr_result(
        probability, float(z_score), expected_max, annualizer, observed_sharpe, confidence_level
    )
    if return_components:
        return components
    if return_format == "probability":
        return probability
    if return_format == "zscore":
        return float(z_score)
    if return_format == "adjusted_sharpe":
        return float(components["adjusted_sharpe"])
    if return_format == "p_value":
        return float(components["p_value"])
    raise ValueError(f"Unknown return_format: {return_format}")


# %% [markdown]
# <a id="the-same-inputs-through-the-library"></a>
#
# ### 用库函数处理相同输入
#
# 上方辅助函数按论文列出方程，在非正态方差项中代入观察到的夏普比率。库函数则以调整后的基准评估该方差，还支持辅助函数未实现的修正。两者行为一致，但小数末位可能不同。这里并排比较，让差异显而易见。

# %%
local_probability = deflated_sharpe_ratio(
    observed_sharpe=CHECK_SHARPE,
    skewness=0.0,
    kurtosis=3.0,
    n_samples=CHECK_SAMPLES,
    n_trials=CHECK_TRIALS,
    variance_trials=CHECK_VARIANCE,
    return_format="probability",
)
library_probability = deflated_sharpe_ratio_from_statistics(
    observed_sharpe=CHECK_SHARPE / np.sqrt(252),
    n_samples=CHECK_SAMPLES,
    n_trials=CHECK_TRIALS,
    variance_trials=CHECK_VARIANCE / 252,
    skewness=0.0,
    excess_kurtosis=0.0,
).probability
# 显示文字：本地实现：`{local_probability:.4f}`
print(f"Local implementation: {local_probability:.4f}")
print(f"ml4t-diagnostic:      {library_probability:.4f}")

# %% [markdown]
# <a id="1-what-rademacher-complexity-measures"></a>
#
# ## 1. Rademacher 复杂度衡量什么？
#
# Rademacher 复杂度衡量一组策略拟合随机噪声的能力：
#
# $$\hat{R} = \mathbb{E}_\epsilon\left[\max_n \frac{\epsilon^T x^n}{T}\right]$$
#
# 其中 $\epsilon$ 是由相互独立的随机符号构成的向量，每个分量以相同概率取正一或负一。


# %%
def normalize_column_norms(values: np.ndarray) -> np.ndarray:
    # 中文说明
    # 将各候选路径归一化，使欧几里得范数为 sqrt(T)。
    """Normalize each candidate path to Euclidean norm sqrt(T)."""
    target_norm = np.sqrt(values.shape[0])
    norms = np.linalg.norm(values, axis=0)
    return values * (target_norm / np.maximum(norms, 1e-12))


# %% [markdown]
# Massart 有限集合上界取决于候选路径范数中的最大值。如果输入矩阵没有归一化，必须保留这一尺度。


# %%
def massart_upper_bound(performance: np.ndarray) -> float:
    # 中文说明
    # 按矩阵自身的单位返回 Massart 的有限集合上界。
    """Return Massart's finite-class bound in the matrix's native units."""
    n_periods, n_candidates = performance.shape
    max_norm = np.linalg.norm(performance, axis=0).max()
    return float(max_norm * np.sqrt(2 * np.log(n_candidates)) / n_periods)


# %%
class_rng = np.random.default_rng(SEED)
class_shape = (CLASS_PERIODS, CLASS_CANDIDATES)

X_uncorrelated = normalize_column_norms(class_rng.standard_normal(class_shape))
base_strategy = class_rng.standard_normal(CLASS_PERIODS)
X_correlated = normalize_column_norms(
    base_strategy[:, None] + class_rng.standard_normal(class_shape) * 0.1
)
X_identical = normalize_column_norms(np.repeat(base_strategy[:, None], CLASS_CANDIDATES, axis=1))

R_uncorrelated = rademacher_complexity(X_uncorrelated, N_SIMULATIONS, SEED)
R_correlated = rademacher_complexity(X_correlated, N_SIMULATIONS, SEED)
R_identical = rademacher_complexity(X_identical, N_SIMULATIONS, SEED)
massart_bound = massart_upper_bound(X_uncorrelated)

# 显示文字：每个集合有 `{CLASS_CANDIDATES}` 个候选，横跨 `{CLASS_PERIODS}` 个时期
print(f"Candidates in each class: {CLASS_CANDIDATES}, over {CLASS_PERIODS} periods")
# 显示文字：该候选数与尺度对应的 Massart 上界：`{massart_bound:.4f}`
print(f"Massart bound for this count and scale: {massart_bound:.4f}")
# 显示文字：独立候选：`{R_uncorrelated:.4f}`（`{R_uncorrelated / massart_bound:.0%}`）
print(f"  Independent candidates: {R_uncorrelated:.4f} ({R_uncorrelated / massart_bound:.0%})")
# 显示文字：相关候选：`{R_correlated:.4f}`（`{R_correlated / massart_bound:.0%}`）
print(f"  Correlated candidates:  {R_correlated:.4f} ({R_correlated / massart_bound:.0%})")
# 显示文字：完全相同的候选：`{R_identical:.4f}`（`{R_identical / massart_bound:.0%}`）
print(f"  Identical candidates:   {R_identical:.4f} ({R_identical / massart_bound:.0%})")

# %%
# 将经验复杂度与相同的标准化上界比较。
fig = go.Figure()

strategies = ["Uncorrelated", "Correlated", "Identical"]
R_values = [R_uncorrelated, R_correlated, R_identical]

fig.add_trace(
    go.Bar(
        x=strategies,
        y=R_values,
        marker_color=[COLORS["blue"], COLORS["amber"], COLORS["positive"]],
        name="R̂",
    )
)

fig.add_hline(
    y=massart_bound,
    line_dash="dash",
    line_color=COLORS["negative"],
    annotation_text="Massart's bound",
)

# 显示文字：不同候选相关结构的 Rademacher 复杂度
# 显示文字：Rademacher 复杂度（R̂）
fig.update_layout(
    title="Rademacher complexity by candidate correlation structure",
    yaxis_title="Rademacher Complexity (R̂)",
    height=400,
)

# 显示文字：柱形图比较 `{len(strategies)}` 种候选集合结构的 Rademacher 复杂度估计，每个结构一根柱。红色虚线标出这一规模下有限集合的 Massart 上界。在这里统一了尺度，上界仅取决于候选数，因此每根柱都以同一条线作参照。
show_plotly_with_alt(
    fig,
    (
        f"Bar chart of the estimated Rademacher complexity for {len(strategies)} candidate-"
        "class structures, one bar per structure, with a dashed red line marking Massart's "
        "bound for a finite class of this size. The bound depends only on the candidate "
        "count, so it is the same for every bar and is what each estimate is being read "
        "against."
    ),
)

# %% [markdown]
# 固定候选个数、样本量和列范数之后，各候选之间的共同变动越多，构造出的集合的经验复杂度就越低。RAS 因而能区分紧密相关的一组参数与相同数量、彼此几乎独立的多次试验。

# %% [markdown]
# <a id="2-the-charge-applied-to-a-candidate-class"></a>
#
# ## 2. 候选策略集合需要扣减多少？
#
# Paleologo 的 Rademacher Anti-Serum 方法给出的下界为：
#
# $$\theta_n \geq \hat{\theta}_n - 2\hat{R} - 3\sqrt{\frac{2\log(2/\delta)}{T}} - \sqrt{\frac{2\log(2N/\delta)}{T}}$$
#
# 界中每一项均以单期、按波动率标准化的收益为单位。仅在展示时才将观察到的估计值及其下界年化。

# %%
sweep_rng = np.random.default_rng(SEED)
sweep_base = sweep_rng.standard_normal(SWEEP_PERIODS) * 0.01 + 0.0002
strategy_returns = (
    sweep_base[:, None] + sweep_rng.standard_normal((SWEEP_PERIODS, SWEEP_CANDIDATES)) * 0.005
)

# 用单期夏普比率单位表示每条路径，不减去其均值。
return_volatility = np.std(strategy_returns, axis=0, ddof=1)
standardized_returns = strategy_returns / return_volatility
observed_sharpe_native = np.mean(standardized_returns, axis=0)
observed_sharpe = observed_sharpe_native * np.sqrt(252)

# 显示文字：候选数：`{SWEEP_CANDIDATES}`，覆盖 `{SWEEP_PERIODS}` 天
print(f"Candidates: {SWEEP_CANDIDATES} over {SWEEP_PERIODS} days")
# 显示文字：观察到的最高年化夏普比率：`{np.max(observed_sharpe):.3f}`
print(f"  Largest observed annualized Sharpe: {np.max(observed_sharpe):.3f}")
# 显示文字：均值：`{np.mean(observed_sharpe):.3f}`
print(f"  Mean:                               {np.mean(observed_sharpe):.3f}")
print(f"  Smallest:                           {np.min(observed_sharpe):.3f}")

# %%
R_hat = rademacher_complexity(standardized_returns, N_SIMULATIONS, SEED)
massart_returns = massart_upper_bound(standardized_returns)

# 显示文字：该候选集合的 Rademacher 复杂度：`{R_hat:.4f}`
print(f"Rademacher complexity of this candidate class: {R_hat:.4f}")
# 显示文字：相同数量及尺度下的 Massart 上界：`{massart_returns:.4f}`
print(f"Massart bound for the same count and scale:    {massart_returns:.4f}")
# 显示文字：该集合的复杂度达到上界的 `{R_hat / massart_returns:.0%}`
print(f"The class realizes {R_hat / massart_returns:.0%} of the bound")

# %%
# 先用原始单位计算下界，再为展示而年化。
adjusted_sharpe_native = ras_sharpe_adjustment(
    observed_sharpe=observed_sharpe_native,
    complexity=R_hat,
    n_samples=SWEEP_PERIODS,
    n_strategies=SWEEP_CANDIDATES,
    delta=CONFIDENCE,
)
adjusted_sharpe = adjusted_sharpe_native * np.sqrt(252)

# 比较点估计为正和 RAS 下界为正的候选数。
n_positive_raw = np.sum(observed_sharpe > 0)
n_positive_ras = np.sum(adjusted_sharpe > 0)

sweep_best = int(np.argmax(observed_sharpe))
# 显示文字：夏普比率为正的候选：
print("Candidates whose Sharpe is positive:")
# 显示文字：按点估计：`{n_positive_raw}`/`{SWEEP_CANDIDATES}`（`{n_positive_raw / SWEEP_CANDIDATES:.0%}`）
print(
    f"  As a point estimate:  {n_positive_raw}/{SWEEP_CANDIDATES}"
    f" ({n_positive_raw / SWEEP_CANDIDATES:.0%})"
)
# 显示文字：按下界：`{n_positive_ras}`/`{SWEEP_CANDIDATES}`（`{n_positive_ras / SWEEP_CANDIDATES:.0%}`）
print(
    f"  As a lower bound:     {n_positive_ras}/{SWEEP_CANDIDATES}"
    f" ({n_positive_ras / SWEEP_CANDIDATES:.0%})"
)
# 显示文字：观察值最高的候选：
print("Largest observed candidate:")
# 显示文字：点估计：`{observed_sharpe[sweep_best]:.3f}`
print(f"  Point estimate: {observed_sharpe[sweep_best]:.3f}")
# 显示文字：下界：`{adjusted_sharpe[sweep_best]:.3f}`
print(f"  Lower bound:    {adjusted_sharpe[sweep_best]:.3f}")
print(f"  Charged:        {observed_sharpe[sweep_best] - adjusted_sharpe[sweep_best]:.3f}")

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["Lower bound against estimate", "Both distributions"],
)

fig.add_trace(
    go.Scatter(
        x=observed_sharpe,
        y=adjusted_sharpe,
        mode="markers",
        marker=dict(
            size=5,
            color=np.where(adjusted_sharpe > 0, COLORS["positive"], COLORS["negative"]),
            opacity=0.5,
        ),
        name="Candidates",
    ),
    row=1,
    col=1,
)

sr_range = [float(np.min(observed_sharpe)), float(np.max(observed_sharpe))]
fig.add_trace(
    go.Scatter(
        x=sr_range,
        y=sr_range,
        mode="lines",
        line=dict(dash="dash", color=COLORS["neutral"]),
        name="No adjustment",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Histogram(
        x=observed_sharpe,
        name="Observed",
        marker_color=COLORS["blue"],
        opacity=0.6,
        nbinsx=30,
    ),
    row=1,
    col=2,
)
fig.add_trace(
    go.Histogram(
        x=adjusted_sharpe,
        name="RAS lower bound",
        marker_color=COLORS["amber"],
        opacity=0.6,
        nbinsx=30,
    ),
    row=1,
    col=2,
)

fig.add_hline(y=0, line_dash="dot", line_color=COLORS["negative"], row=1, col=1)
fig.add_vline(x=0, line_dash="dot", line_color=COLORS["negative"], row=1, col=1)
fig.add_vline(x=0, line_dash="dash", line_color=COLORS["negative"], row=1, col=2)

fig.update_layout(
    title=(
        "RAS lower bound and observed Sharpe across the candidate set"
        f"<br><sup>{SWEEP_CANDIDATES} correlated candidates over {SWEEP_PERIODS} days; "
        "annualized Sharpe ratios</sup>"
    ),
    height=430,
    barmode="overlay",
    margin=dict(t=110),
)
# 显示文字：观察到的夏普比率
fig.update_xaxes(title_text="Observed Sharpe ratio", row=1, col=1)
# 显示文字：夏普比率下界
fig.update_yaxes(title_text="Lower bound on the Sharpe ratio", row=1, col=1)
# 显示文字：年化夏普比率
fig.update_xaxes(title_text="Annualized Sharpe ratio", row=1, col=2)
# 显示文字：候选数
fig.update_yaxes(title_text="Candidate count", row=1, col=2)

# 显示文字：对 `{SWEEP_CANDIDATES:,}` 个相关候选进行扫描，以两幅图显示结果。左图为观察到的夏普比率与 RAS 下界的散点，每个点一个候选，对角虚线代表没有调整。右图在同一夏普比率坐标轴上叠加观察值与调整后下界的直方图，两者的偏移就是扣减效果。这里使用相关候选，是因为 Rademacher 界本来就旨在处理这种情况。
show_plotly_with_alt(
    fig,
    (
        f"Two panels over a sweep of {SWEEP_CANDIDATES:,} correlated candidates. The left "
        "panel scatters the RAS lower bound against the observed Sharpe, one point per "
        "candidate, with a dashed diagonal marking no adjustment. The right panel overlays "
        "two histograms on one Sharpe axis, the observed ratios and the adjusted lower "
        "bounds, so the shift between them is the adjustment. Correlated rather than "
        "independent candidates, because that is the case the Rademacher bound is meant to "
        "handle."
    ),
)

# %% [markdown]
# 下界的分布相对点估计左移，因为 RAS 同时扣除候选集合的复杂度和有限样本的不确定性。因此，选中的夏普比率即使看似诱人，也必须在扣减之后让下界越过决策门槛，证据才能经得起对搜索过程的校正。

# %% [markdown]
# <a id="3-the-same-class-through-both-corrections"></a>
#
# ## 3. 用两种方法修正同一个集合
#
# 对比两种多重检验校正方法。

# %%
# 比较 RAS 与 DSR
best_sharpe = np.max(observed_sharpe)
variance_trials = np.var(observed_sharpe, ddof=1)

# DSR 分析
dsr_result = deflated_sharpe_ratio(
    observed_sharpe=best_sharpe,
    n_trials=SWEEP_CANDIDATES,
    variance_trials=variance_trials,
    n_samples=SWEEP_PERIODS,
    return_components=True,
)

# RAS 分析（最佳策略）
ras_adjusted_best = adjusted_sharpe[sweep_best]

# 显示文字：=== RAS 与 DSR 的比较 ===
print("=== RAS vs DSR Comparison ===")
# 显示文字：观察到的最佳夏普比率：`{best_sharpe:.3f}`
print(f"\nBest observed Sharpe: {best_sharpe:.3f}")
print("\nDSR Analysis:")
# 显示文字：最大值的期望（E[max]）：`{dsr_result['expected_max_sharpe']:.3f}`
print(f"  Expected max (E[max]): {dsr_result['expected_max_sharpe']:.3f}")
# 显示文字：DSR 概率：`{dsr_result['dsr']:.3f}`
print(f"  DSR probability: {dsr_result['dsr']:.3f}")
print(f"  p-value: {dsr_result['p_value']:.4f}")

# 显示文字：RAS 分析：
print("\nRAS Analysis:")
# 显示文字：Rademacher 复杂度：`{R_hat:.4f}`
print(f"  Rademacher complexity: {R_hat:.4f}")
# 显示文字：调整后的夏普比率 SR：`{ras_adjusted_best:.3f}`
print(f"  Adjusted SR: {ras_adjusted_best:.3f}")
# 显示文字：调整幅度：`{best_sharpe - ras_adjusted_best:.3f}`
print(f"  Adjustment magnitude: {best_sharpe - ras_adjusted_best:.3f}")
# 显示文字：95% 下界是否为正：`{('Yes' if ras_adjusted_best > 0 else 'No')}`
print(f"  Positive 95% lower bound: {'Yes' if ras_adjusted_best > 0 else 'No'}")

# %% [markdown]
# DSR 与 RAS 回答不同问题。DSR 给出相对于选择基准的尾概率；RAS 给出有限样本下界。两者同时阅读，才不至于把概率错当成有保证的最低表现。

# %% [markdown]
# <a id="4-the-same-charge-on-signal-quality-rather-than-returns"></a>
#
# ## 4. 将相同的扣减用于信号质量

# %%
ic_rng = np.random.default_rng(SEED)
ic_matrix = ic_rng.uniform(-0.05, 0.05, size=(IC_PERIODS, IC_SIGNALS))
ic_matrix[:, :IC_TRUE_SIGNALS] += IC_TRUE_VALUE
observed_ic = np.mean(ic_matrix, axis=0)

# 显示文字：候选信号：`{IC_SIGNALS}` 个，其中 `{IC_TRUE_SIGNALS}` 个具有真实信号值
print(f"Candidate signals: {IC_SIGNALS}, of which {IC_TRUE_SIGNALS} carry a real value")
# 显示文字：每个信号的观测数：`{IC_PERIODS}`
print(f"Observations per signal: {IC_PERIODS}")
# 显示文字：观察到的最高均值：`{np.max(observed_ic):.4f}`
print(f"Largest observed mean:   {np.max(observed_ic):.4f}")
# 显示文字：所有候选的平均值：`{np.mean(observed_ic):.4f}`
print(f"Mean across candidates:  {np.mean(observed_ic):.4f}")

# %%
# 以调整所用的相同有界 IC 单位计算复杂度。
R_hat_ic = rademacher_complexity(ic_matrix, N_SIMULATIONS, SEED)

# 对 IC 进行 RAS 调整
adjusted_ic = ras_ic_adjustment(
    observed_ic=observed_ic,
    complexity=R_hat_ic,
    n_samples=IC_PERIODS,
    delta=CONFIDENCE,
    kappa=IC_KAPPA,
)

ic_above_raw = int(np.sum(observed_ic > IC_HURDLE))
ic_above_ras = int(np.sum(adjusted_ic > IC_HURDLE))
real_above_raw = int(np.sum(observed_ic[:IC_TRUE_SIGNALS] > IC_HURDLE))
real_above_ras = int(np.sum(adjusted_ic[:IC_TRUE_SIGNALS] > IC_HURDLE))
noise_above_raw = int(np.sum(observed_ic[IC_TRUE_SIGNALS:] > IC_HURDLE))
noise_above_ras = int(np.sum(adjusted_ic[IC_TRUE_SIGNALS:] > IC_HURDLE))

# 显示文字：信号集合的 Rademacher 复杂度：`{R_hat_ic:.4f}`
print(f"Rademacher complexity of the signal class: {R_hat_ic:.4f}")
# 显示文字：按点估计越过门槛的信号：`{ic_above_raw}`/`{IC_SIGNALS}`
print(f"Signals clearing the hurdle, as a point estimate: {ic_above_raw}/{IC_SIGNALS}")
# 显示文字：按下界越过门槛的信号：`{ic_above_ras}`/`{IC_SIGNALS}`
print(f"Signals clearing it as a lower bound:             {ic_above_ras}/{IC_SIGNALS}")
# 显示文字：在 `{IC_TRUE_SIGNALS}` 个真信号中：原始估计通过 `{real_above_raw}` 个，下界通过 `{real_above_ras}` 个
print(f"  Of the {IC_TRUE_SIGNALS} real signals:   {real_above_raw} raw, {real_above_ras} bounded")
# 显示文字：在 `{IC_SIGNALS - IC_TRUE_SIGNALS}` 个零假设信号中：原始估计通过 `{noise_above_raw}` 个，下界通过 `{noise_above_ras}` 个
print(
    f"  Of the {IC_SIGNALS - IC_TRUE_SIGNALS} null signals:  "
    f"{noise_above_raw} raw, {noise_above_ras} bounded"
)

# %% [markdown]
# 在这个有界的构造示例中，原始门槛识别出了人为设置均值偏移的信号，但 RAS 下界仍较保守。它诊断的是有限样本下搜索产生的不确定性，不能据此认为这些合成信号可以盈利交易。

# %% [markdown]
# <a id="5-a-parameter-sweep-is-a-candidate-class"></a>
#
# ## 5. 参数网格本身就是候选集合
#
# 只对三个设置做网格搜索，感觉不像是在测试上百种策略，危险之处正源于此：候选数是各轴取值数的乘积，而人们常常没有把它记下来。七个回看期乘五个持有期再乘四个持仓个数，就是一百四十个候选，每一个都算一次试验。
#
# 下方路径是人工生成的相关抽样，并非在真实价格上运行的动量策略。这里没有计算排名或再平衡，任何参数值都没有实际影响收益序列，网格只用来确定候选规模。本节衡量的是具有这种网格形态与共同波动程度的集合应被扣减多少。

# %%
grid_rng = np.random.default_rng(SEED)
grid_axes = {"lookback": 7, "holding": 5, "positions": 4}
grid_size = math.prod(grid_axes.values())

grid_base = grid_rng.standard_normal(SWEEP_PERIODS) * 0.01 + 0.0001
grid_returns = grid_base[:, None] + grid_rng.standard_normal((SWEEP_PERIODS, grid_size)) * 0.003
standardized_daily = grid_returns / np.std(grid_returns, axis=0, ddof=1)
daily_sharpe_native = np.mean(standardized_daily, axis=0)
sharpe_ratios = daily_sharpe_native * np.sqrt(252)

R_hat_daily = rademacher_complexity(standardized_daily, N_SIMULATIONS, SEED)
massart_daily = massart_upper_bound(standardized_daily)
adjusted_sharpe_daily = ras_sharpe_adjustment(
    observed_sharpe=daily_sharpe_native,
    complexity=R_hat_daily,
    n_samples=SWEEP_PERIODS,
    n_strategies=grid_size,
    delta=CONFIDENCE,
) * np.sqrt(252)

grid_best = int(np.argmax(sharpe_ratios))
# 显示文字：网格维度：`{grid_axes}`
print(f"Grid axes: {grid_axes}")
# 显示文字：网格实际检验的候选数：`{grid_size}`
print(f"Candidates the grid actually tests: {grid_size}")
# 显示文字：Rademacher 复杂度：`{R_hat_daily:.4f}`，Massart 上界：`{massart_daily:.4f}`
print(f"Rademacher complexity: {R_hat_daily:.4f}, Massart bound: {massart_daily:.4f}")
# 显示文字：观察到的最高年化夏普比率：`{sharpe_ratios[grid_best]:.3f}`
print(f"Largest observed annualized Sharpe: {sharpe_ratios[grid_best]:.3f}")
# 显示文字：扣减后该值的下界：`{adjusted_sharpe_daily[grid_best]:.3f}`
print(f"Its lower bound after the charge:   {adjusted_sharpe_daily[grid_best]:.3f}")
# 显示文字：夏普比率超过 `{GRID_HURDLE}` 的候选：
print(f"Candidates clearing a Sharpe of {GRID_HURDLE}:")
# 显示文字：按点估计：`{int(np.sum(sharpe_ratios > GRID_HURDLE))}`
print(f"  As point estimates: {int(np.sum(sharpe_ratios > GRID_HURDLE))}")
# 显示文字：按下界：`{int(np.sum(adjusted_sharpe_daily > GRID_HURDLE))}`
print(f"  As lower bounds:    {int(np.sum(adjusted_sharpe_daily > GRID_HURDLE))}")

# %% [markdown]
# 在一百四十次相关抽样中观察到的最大值之所以很大，正因为进行了这么多次抽样，这正是下界要扣减的因素。此处的扣减足以将下界推至远低于零。用两年数据支撑一百四十个候选时，有限样本保证就是如此严格。它并未断定策略不好，只是说明证据无法排除其表现不佳的可能。
#
# 实际教训更多关乎记录。网格搜索的试验数是所有轴的乘积，也要计入某人曾经扫描、后来弃用的轴。如果只把自己还记得的策略数输入校正，就没有真正校正整个搜索过程。

# %% [markdown]
# <a id="6-the-same-class-at-a-different-sampling-frequency"></a>
#
# ## 6. 在另一采样频率上考察同类候选
#
# 下界计算中很容易弄错年化的位置。RAS 表达式中每一项均按单期、波动率标准化的单位计算，因此要先在数据原本的频率上计算下界，再缩放。若先将观察到的夏普比率年化，再减去单期复杂度，就混用了单位，会悄悄低估应扣的幅度。
#
# 小时序列能让差异显现，因为其年化系数不是 252 的平方根。这里的路径仍是人工生成、彼此相关的序列，没有载入资金费率，也没有构建任何仓位。

# %%
hourly_rng = np.random.default_rng(SEED)
hourly_periods = 24 * HOURLY_DAYS
hourly_grid_size = 5 * 4 * 4

hourly_base = hourly_rng.standard_normal(hourly_periods) * 0.002 + 0.00005
hourly_returns = (
    hourly_base[:, None] + hourly_rng.standard_normal((hourly_periods, hourly_grid_size)) * 0.001
)
# 显示文字：小时频率的候选：`{hourly_grid_size}` 个，共 `{hourly_periods:,}` 个小时观测
print(f"Hourly candidates: {hourly_grid_size} over {hourly_periods:,} hourly observations")

# 根据标准化路径计算原频率和年化的夏普比率估计。
hourly_annualizer = np.sqrt(24 * 365)
hourly_volatility = np.std(hourly_returns, axis=0, ddof=1)
standardized_hourly = hourly_returns / hourly_volatility
hourly_sharpe_native = np.mean(standardized_hourly, axis=0)
hourly_sharpe = hourly_sharpe_native * hourly_annualizer

# %%
# 在每期夏普比率的单位上应用 RAS。
R_hat_hourly = rademacher_complexity(standardized_hourly, N_SIMULATIONS, SEED)
massart_hourly = massart_upper_bound(standardized_hourly)

adjusted_hourly_native = ras_sharpe_adjustment(
    observed_sharpe=hourly_sharpe_native,
    complexity=R_hat_hourly,
    n_samples=hourly_periods,
    n_strategies=hourly_grid_size,
    delta=CONFIDENCE,
)
adjusted_hourly = adjusted_hourly_native * hourly_annualizer

# 显示文字：此频率的年化系数：sqrt(24 x 365) = `{hourly_annualizer:.1f}`
print(f"Annualizer at this frequency: sqrt(24 x 365) = {hourly_annualizer:.1f}")
# 显示文字：Rademacher 复杂度：`{R_hat_hourly:.4f}`，Massart 上界：`{massart_hourly:.4f}`
print(f"Rademacher complexity: {R_hat_hourly:.4f}, Massart bound: {massart_hourly:.4f}")
# 显示文字：观察到的最高年化夏普比率：`{np.max(hourly_sharpe):.2f}`
print(f"Largest observed annualized Sharpe: {np.max(hourly_sharpe):.2f}")
# 显示文字：最高下界：`{np.max(adjusted_hourly):.2f}`
print(f"Largest lower bound:                {np.max(adjusted_hourly):.2f}")
# 显示文字：夏普比率下界超过 1 的候选：`{int(np.sum(adjusted_hourly > 1.0))}`/`{hourly_grid_size}`
print(
    f"Candidates whose lower bound clears a Sharpe of 1: "
    f"{int(np.sum(adjusted_hourly > 1.0))}/{hourly_grid_size}"
)

# %% [markdown]
# 小时序列的观测数比日度序列多一个数量级，但扣减并未消失。样本量增加会缩小下界中的估计误差项，不会缩小复杂度项。复杂度衡量的是候选集合能在多大程度上与噪声对齐，而非噪声有多少。
#
# 这里的年化系数是 8,760 的平方根，而非 252 的平方根，因此要先计算下界，再应用年化系数。若先将观测到的夏普比率年化，再减去单期复杂度，那么对这种采样频率的策略，实际扣减的幅度大约只有应扣幅度的六分之一。

# %% [markdown]
# <a id="references"></a>
#
# ## 参考文献
#
# - Paleologo, G.（2024），《量化投资要素》（Elements of Quantitative Investing），第 8 章。
# - Mohri、Rostamizadeh 和 Talwalkar（2018），《机器学习基础》（Foundations of Machine Learning）。
# - GitHub 项目：https://github.com/RSv618/rademacher-anti-serum

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - Rademacher 复杂度衡量候选矩阵实际拟合随机符号的能力，因此试验之间的依赖关系直接进入计算，而非通过原始试验次数间接体现。
# - RAS 必须使用按波动率标准化的单期收益计算，标准化时不减去均值。年化在计算完成后进行，用于展示结果。
# - DSR 给出经过选择校正的概率，RAS 给出表现下界。两者互补，不能互换。
# - 纳入候选集合的复杂度和抽样不确定性后，即使点估计很高，下界也可能无法越过门槛。
#
# **局限。** 这些示例使用人工生成的独立同分布路径，以便单独考察公式。实际交易收益往往存在序列依赖和市场状态变化，需要采用能处理依赖关系的重抽样方法或据此设计集中不等式界。示例也省略了交易成本与投资组合构建。
#
# 本笔记本实现了第 16 章第 16.7 节讨论的策略层面过拟合控制方法。接下来可运行 `14_cost_sensitivity`，检验执行成本假设改变后，所选策略是否仍然可行。
#
# <a id="the-three-calls-in-order"></a>
#
# ## 按顺序执行三次调用
#
# ```python
# from ml4t.diagnostic.evaluation.stats import (
#     rademacher_complexity,
#     ras_sharpe_adjustment,
#     ras_ic_adjustment,
# )
#
# # Step 1: Standardize without demeaning, then compute native estimates
# standardized = candidate_returns / candidate_returns.std(axis=0, ddof=1)
# observed_native = standardized.mean(axis=0)
# R_hat = rademacher_complexity(standardized, n_simulations=5000)
#
# # Step 2: Apply RAS adjustment
# adjusted_native = ras_sharpe_adjustment(
#     observed_native,
#     complexity=R_hat,
#     n_samples=n_periods,
#     n_strategies=n_candidates,
#     delta=confidence,
# )
#
# # Step 3: Annualize only after applying the native-unit bound
# adjusted_sharpe = adjusted_native * np.sqrt(periods_per_year)
# positive_lower_bound = adjusted_sharpe > 0
# ```
#
# <!-- ml4t-zh-fence:1e6233a30973a24a -->
# **代码注释（中文对照）**
#
# - 第 7 行：步骤 1：标准化时不减去均值，然后以原始计量单位计算估计值。
# - 第 12 行：步骤 2：应用 RAS 校正。
# - 第 21 行：步骤 3：先在原始计量单位下应用界限，再做年化换算。
# <!-- /ml4t-zh-fence -->
#
# <a id="which-correction-to-reach-for"></a>
#
# ## 何时使用哪种校正
#
# | 情形 | 做法 |
# |----------|-----|
# | 试验彼此独立或相关性低 | 比较两种方法，并说明各自的假设 |
# | 参数扫描产生相关候选 | 使用 RAS，或先估算有效试验数再使用 DSR |
# | 快速诊断 | 使用 DSR，并说明采用原始试验次数的局限 |
# | 报告研究结果 | 报告诊断结果、输入与假设 |
