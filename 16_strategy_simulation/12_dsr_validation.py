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
# <a id="correcting-a-sharpe-ratio-for-the-search-that-found-it"></a>
#
# # 针对寻找策略的搜索过程校正夏普比率
#
# **Docker 镜像**：`ml4t`
#
# **书中对应内容**：第 16 章第 16.7 节，策略层面的过拟合控制。
#
# 本篇通过 `ml4t-diagnostic` 中的**折减夏普比率（Deflated Sharpe Ratio，DSR）全面验证回测结果**。
#
# <a id="what-the-corrections-do"></a>
#
# ## 这些修正做什么？
#
# 1. **校正选择偏差**：调整同时检验多种策略所带来的影响。
# 2. **调整非正态性**：考虑偏度与峰度。
# 3. **概率解释**：衡量相对于选择基准的单侧证据。
# 4. **实用门槛**：什么情况下夏普比率具有统计显著性？
#
# <a id="why-a-selected-sharpe-needs-a-different-benchmark"></a>
#
# ## 为什么选出的夏普比率需要不同的基准？
#
# 如果测试 N 个策略并保留观察到的最大夏普比率：
#
# - **零假设下最大夏普比率的期望**：E[max(SR₁,...,SRₙ)] ≈ √(2 log N) × σ_SR。
# - **选出来的夏普比率可能具有误导性**：零假设下的比较基准会随试验次数上升。
# - **DSR 的修正**：将观察到的夏普比率与考虑试验次数的基准比较。
#
# <a id="references"></a>
#
# ## 参考文献
#
# - Bailey, D.H. 和 López de Prado, M.（2014），《折减夏普比率》（The Deflated Sharpe Ratio）。
# - López de Prado, M.（2018），《金融机器学习进阶》（Advances in Financial Machine Learning），第 14 章。

# %%
# 中文说明
# 检验针对选择偏差及非正态收益对夏普比率所作的修正。
"""Validate Sharpe-ratio corrections for selection bias and non-normal returns."""

from itertools import combinations

import numpy as np
import plotly.graph_objects as go
import polars as pl

# ml4t-diagnostic 诊断库
from ml4t.diagnostic.evaluation.stats import (
    compute_pbo,
    deflated_sharpe_ratio_from_statistics,
    rademacher_complexity,
    ras_sharpe_adjustment,
)
from plotly.subplots import make_subplots
from scipy import stats

from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
# 正式运行的默认设置；Papermill 在此单元之后注入覆盖值
N_SIMULATIONS = 10000
NULL_STRATEGIES = 100
NULL_PERIODS = 252
SELECTED_SHARPE = 1.5
VARIANT_COUNT = 30
VARIANT_TRUE_SHARPE = 0.5
VARIANT_PERIODS = 504
NONNORMAL_TRIALS = 50
SEED = 42

# %% [markdown]
# <a id="what-each-setting-decides"></a>
#
# ### 各个设置决定什么？
#
# **零假设下的策略池。** 指定模拟多少个毫无优势的策略，每个策略的历史记录有多长。数量决定最大观测夏普比率可能有多高，历史长度则决定单个估计有多少噪声。两者都是下文校正的输入。
#
# **入选策略的夏普比率。** 第 2 至第 4 节反复使用同一个策略的夏普比率。这个值在多数人看来相当不错，这正是例子的用意：让读者看到一个看似成功的结果，经折减后如何变化。
#
# **变体扫描。** 第二个实验让每个候选拥有*相同*的真实优势，因此最高观测夏普比率由真实优势加上“恰好最高”的运气构成。变体个数与记录长度决定了后一部分的大小。

# %%
set_global_seeds(SEED)
rng = np.random.default_rng(SEED)
EULER_MASCHERONI = 0.5772156649


# %% [markdown]
# <a id="the-deflated-sharpe-ratio-step-by-step"></a>
#
# ### 逐步计算折减夏普比率
#
# 使用一套独立的 DSR 实现，逐步展示数学计算。下方会与 `ml4t-diagnostic` 的正式辅助函数比较。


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
# 按年化报告口径格式化 DSR 的组成项。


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
# 由年化输入和原始频率的观测数计算折减夏普比率。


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
    if return_format in {"adjusted_sharpe", "adjusted"}:
        return float(components["adjusted_sharpe"])
    if return_format == "p_value":
        return float(components["p_value"])
    raise ValueError(f"Unknown return_format: {return_format}")


# %% [markdown]
# <a id="the-same-thing-from-the-library"></a>
#
# ### 用库函数完成相同计算
#
# 上面的实现明确展示了数学计算。实际分析和各案例的笔记本中直接使用 `ml4t-diagnostic`。库不只是照搬上述基本公式：它按有限样本的多重试验约定缩放跨试验夏普比率方差，并在调整后的基准上计算非正态方差项。它还支持处理自相关，并提供最低业绩记录长度（MinTRL）诊断。本地函数在非正态方差项中使用实际观察到的夏普比率，以直接呈现论文公式。

# %%
check_sharpe, check_skew, check_kurt, check_n = 1.5, -0.3, 4.0, 252
check_trials, check_variance = 50, 0.5

local_probability = deflated_sharpe_ratio(
    observed_sharpe=check_sharpe,
    skewness=check_skew,
    kurtosis=check_kurt,
    n_samples=check_n,
    n_trials=check_trials,
    variance_trials=check_variance,
    return_format="probability",
)
library_result = deflated_sharpe_ratio_from_statistics(
    observed_sharpe=check_sharpe / np.sqrt(252),  # 库按数据的原始频率计算
    n_samples=check_n,
    n_trials=check_trials,
    variance_trials=check_variance / 252,
    skewness=check_skew,
    excess_kurtosis=check_kurt - 3.0,
)

# 显示文字：本地实现：`{local_probability:.4f}`
print(f"Local implementation:  {local_probability:.4f}")
print(f"ml4t-diagnostic:       {library_result.probability:.4f}")
# 显示文字：库估计所需的最短业绩记录：`{library_result.min_trl_years:.1f}` 年
print(f"Library minimum track record: {library_result.min_trl_years:.1f} years")
# 显示文字：库判断样本是否足够：`{library_result.has_adequate_sample}`
print(f"Library says the sample is adequate: {library_result.has_adequate_sample}")

# %% [markdown]
# <a id="the-uncorrected-version-for-comparison"></a>
#
# ### 对照：不做选择偏差校正的版本
#
# 下方是本篇验证示例使用的本地实现。


# %%
# 在本地实现 probabilistic_sharpe_ratio（ml4t-diagnostic 中不含此函数）
def probabilistic_sharpe_ratio(
    observed_sr: float,
    benchmark_sr: float = 0.0,
    n_observations: int = 252,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    periods_per_year: int = 252,
) -> float:
    # 中文说明
    # 由年化夏普比率和原始频率的观测数计算 PSR。
    """Compute PSR from annualized Sharpes and native-frequency observations."""
    annualizer = np.sqrt(periods_per_year)
    observed_native = observed_sr / annualizer
    benchmark_native = benchmark_sr / annualizer
    variance = 1.0 - skewness * observed_native + ((kurtosis - 1.0) / 4.0) * observed_native**2
    se_sr = np.sqrt(max(variance, 1e-12) / max(n_observations - 1, 1))
    z = (observed_native - benchmark_native) / se_sr
    return float(stats.norm.cdf(z))


# %% [markdown]
# <a id="1-what-the-deflated-sharpe-ratio-adjusts-for"></a>
#
# ## 1. 折减夏普比率针对哪些因素调整？
#
# DSR 对观察到的夏普比率进行以下调整：
#
# 1. **试验次数（K）**：测试的策略越多，最大值的期望越高。
# 2. **非正态性**：收益的偏斜和厚尾会抬高夏普比率。
# 3. **试验间的方差**：被测试策略的夏普比率可能具有较大离散性。
#
# $$DSR = \Phi\!\left(\frac{(\widehat{SR}-SR_0^*)\sqrt{T-1}}
# {\sqrt{1-\gamma_3\widehat{SR}+\frac{\gamma_4-1}{4}\widehat{SR}^{\,2}}}\right)$$
#
# 式中的夏普比率均按收益序列的原始频率度量。辅助函数允许输入年化夏普比率，并在内部进行单位转换。


# %%
def simulate_null_universe(n_strategies: int, n_periods: int, daily_vol: float = 0.01) -> dict:
    # 中文说明
    # 期望收益严格为零的一组策略的夏普比率。
    """Sharpe ratios of strategies whose expected return is exactly zero."""
    draws = rng.normal(0, daily_vol, size=(n_strategies, n_periods))
    sharpes = draws.mean(axis=1) / draws.std(axis=1, ddof=1) * np.sqrt(252)
    return {
        "sharpes": sharpes,
        "mean_sharpe": float(sharpes.mean()),
        "max_sharpe": float(sharpes.max()),
        "min_sharpe": float(sharpes.min()),
        "variance_sharpe": float(sharpes.var(ddof=1)),
    }


results = simulate_null_universe(NULL_STRATEGIES, NULL_PERIODS)

# 用两种方法估计：这么多个零假设夏普比率中的最大值应当落在哪里。
crude_expected_max = np.sqrt(252 / NULL_PERIODS) * np.sqrt(2 * np.log(NULL_STRATEGIES))
gumbel_expected_max = _expected_max_sharpe(
    results["variance_sharpe"] / 252, NULL_STRATEGIES
) * np.sqrt(252)

# 显示文字：期望收益均为零的模拟策略数：`{NULL_STRATEGIES}`
print(f"Strategies simulated, all with zero expected return: {NULL_STRATEGIES}")
# 显示文字：每个策略的观测天数：`{NULL_PERIODS}`
print(f"Days per strategy: {NULL_PERIODS}")
# 显示文字：观察到的平均夏普比率：`{results['mean_sharpe']:.3f}`
print(f"Mean observed Sharpe:    {results['mean_sharpe']:.3f}")
# 显示文字：观察到的最低夏普比率：`{results['min_sharpe']:.3f}`
print(f"Worst observed Sharpe:   {results['min_sharpe']:.3f}")
# 显示文字：观察到的最高夏普比率：`{results['max_sharpe']:.3f}`
print(f"Best observed Sharpe:    {results['max_sharpe']:.3f}")
# 显示文字：试验间方差：`{results['variance_sharpe']:.3f}`
print(f"Variance across trials:  {results['variance_sharpe']:.3f}")
# 显示文字：最佳值的期望，sqrt(2 log N) 近似：`{crude_expected_max:.3f}`
print(f"Expected best, sqrt(2 log N) approximation: {crude_expected_max:.3f}")
# 显示文字：最佳值的期望，极值公式：`{gumbel_expected_max:.3f}`
print(f"Expected best, extreme-value formula:       {gumbel_expected_max:.3f}")

# %% [markdown]
# 打印两种估计是因为它们指向不同的量。$\sqrt{2\log N}$ 是常见的简便上界，它位于期望之上，而不等于期望。极值表达式给出的是最大值的期望，折减夏普比率内部用的也是后者。
#
# 另一个要点是，两者都不是对上方这一批具体结果的预测。一百次抽样的最大值本身也是分布很宽的随机变量，单批结果落在其期望的任一侧都很平常。校正是以期望为基础，而不依赖某一批刚好生成了什么。因此这里打印的最大值并不能支持或否定其中任何一个表达式。
#
# 打印跨试验的夏普比率方差也是同样的道理，它是校正的输入。在本例中，其真值由业绩记录的长度决定，与所模拟策略的特质无关。对于一年的日度数据，真值接近一。但在一百次试验上*实际测得*的方差，不同批次之间的波动可以达到自身的三分之一。下文各节都传入实测值，而非假设的名义值，因此校正也会带着这部分噪声。

# %%
# 绘制分布
fig = go.Figure()

fig.add_trace(
    go.Histogram(
        x=results["sharpes"],
        nbinsx=30,
        name="Observed Sharpes",
        marker_color=COLORS["blue"],
        opacity=0.7,
    )
)

# 添加标记
fig.add_vline(
    x=0,
    line_dash="dash",
    line_color=COLORS["neutral"],
    annotation_text="True SR=0",
)
fig.add_vline(
    x=results["max_sharpe"],
    line_dash="dash",
    line_color=COLORS["negative"],
    annotation_text=f"Max={results['max_sharpe']:.2f}",
)

# 显示文字：各受测策略观察到的夏普比率分布
# 显示文字：观察到的夏普比率
fig.update_layout(
    title="Distribution of observed Sharpe ratios across the tested strategies",
    xaxis_title="Observed Sharpe Ratio",
    yaxis_title="Count",
    height=400,
)
# 显示文字：直方图展示 `{NULL_STRATEGIES:,}` 个毫无优势的模拟策略的夏普比率，第一条竖虚线标出真实夏普比率零值，第二条标出样本中的最大值。所有策略的真实夏普比率按构造完全相同，所以分布的离散性来自抽样噪声，最大值说明在这么多个候选中挑最优，单凭噪声就可得到什么结果。
show_plotly_with_alt(
    fig,
    (
        f"Histogram of the observed Sharpe ratios from {NULL_STRATEGIES:,} strategies "
        "simulated with no edge at all, with a dashed vertical line at the true Sharpe of "
        "zero and a second at the largest value the sample produced. Every strategy here has "
        "the same true Sharpe by construction, so the spread is sampling noise and the "
        "maximum is what selecting the best of this many produces from noise alone."
    ),
)

# %% [markdown]
# <a id="2-what-the-correction-costs-a-good-looking-strategy"></a>
#
# ## 2. 看似优秀的策略会被折减多少？
#
# 用 `ml4t-diagnostic` 计算经过适当修正的 DSR。

# %%
# 生成观察到的夏普比率为 1.5 的“入选”策略
n_periods = NULL_PERIODS
target_sharpe = SELECTED_SHARPE

# 生成对应目标夏普比率的收益
daily_vol = 0.01
daily_mean = (target_sharpe * daily_vol) / np.sqrt(252)
returns = rng.normal(daily_mean, daily_vol, n_periods)

# 计算统计量
observed_sharpe = np.mean(returns) / np.std(returns, ddof=1) * np.sqrt(252)
skewness = stats.skew(returns)
kurtosis = stats.kurtosis(returns) + 3  # 将超额峰度换算成原始峰度

# 显示文字：观察到的夏普比率：`{observed_sharpe:.3f}`
print(f"Observed Sharpe: {observed_sharpe:.3f}")
print(f"Skewness: {skewness:.3f}")
# 显示文字：超额峰度：`{kurtosis - 3:.3f}`
print(f"Excess Kurtosis: {kurtosis - 3:.3f}")

# %%
trials_list = [1, 5, 10, 25, 50, 100, 200, 500]
dsr_results = []
variance_trials = results["variance_sharpe"]

for k in trials_list:
    # 计算 DSR
    dsr_result = deflated_sharpe_ratio(
        observed_sharpe=observed_sharpe,
        skewness=skewness,
        kurtosis=kurtosis,
        n_samples=n_periods,
        n_trials=k,
        variance_trials=variance_trials,
        return_format="probability",
    )

    dsr_results.append({"n_trials": k, "dsr_probability": dsr_result})

dsr_df = pl.DataFrame(dsr_results)

# %% [markdown]
# **DSR 随试验次数的变化**（多重检验折减：观察到的夏普比率相同，试验越多，零假设基准越高，DSR 越低）：

# %%
dsr_df

# %%
# 绘制 DSR 如何随试验次数增加而下降
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=dsr_df.get_column("n_trials").to_list(),
        y=(dsr_df.get_column("dsr_probability") * 100).to_list(),
        mode="lines+markers",
        name="DSR Probability",
        line={"color": COLORS["blue"], "width": 2},
    )
)
fig.add_hline(
    y=95,
    line_dash="dash",
    line_color=COLORS["positive"],
    annotation_text="95% confidence",
)
fig.add_hline(
    y=50,
    line_dash="dash",
    line_color=COLORS["negative"],
    annotation_text="50-50 chance",
)
# 显示文字：折减夏普概率随受测策略数的变化
# 显示文字：测试的策略数量
# 显示文字：DSR 概率（%）
fig.update_layout(
    title="Deflated Sharpe probability against the number of strategies tested",
    xaxis_title="Number of Strategies Tested",
    yaxis_title="DSR probability (%)",
    xaxis_type="log",
    height=500,
)
_n_trials_ticks = dsr_df.get_column("n_trials").to_list()
fig.update_xaxes(
    tickmode="array",
    tickvals=_n_trials_ticks,
    ticktext=[str(t) for t in _n_trials_ticks],
)
# 显示文字：折线图纵轴为折减夏普概率（百分比），横轴为测试的策略数，对数刻度。虚线标出 95% 和 50 两个参照水平（后者同样以百分比计）。整条曲线固定同一观测夏普比率，只改变试验次数，因此曲线反映的仅是折减效应。
show_plotly_with_alt(
    fig,
    (
        "Line chart of the deflated Sharpe probability in percent against the number of "
        "strategies tested, on a logarithmic horizontal axis, with dashed reference lines at "
        "95 percent and at 50. One observed Sharpe is held fixed across the whole curve and "
        "only the trial count varies, so the curve is the deflation alone rather than a "
        "change in the estimate."
    ),
)

# %% [markdown]
# <a id="3-the-same-result-in-three-units"></a>
#
# ## 3. 同一结果的三种表示
#
# DSR 函数支持多种输出格式，以满足不同使用情形。

# %%
k = 50
dsr_inputs = {
    "observed_sharpe": observed_sharpe,
    "skewness": skewness,
    "kurtosis": kurtosis,
    "n_samples": n_periods,
    "n_trials": k,
    "variance_trials": variance_trials,
}
dsr_prob = deflated_sharpe_ratio(**dsr_inputs, return_format="probability")
dsr_zscore = deflated_sharpe_ratio(**dsr_inputs, return_format="zscore")
dsr_adjusted = deflated_sharpe_ratio(**dsr_inputs, return_format="adjusted")

print("=" * 60)
# 显示文字：DSR 结果（观测 SR=`{observed_sharpe:.3f}`，共 K=`{k}` 次试验）
print(f"DSR RESULTS (Observed SR={observed_sharpe:.3f}, K={k} trials)")
print("=" * 60)
# 显示文字：高于选择基准的概率：`{dsr_prob:.1%}`
print(f"\nProbability above the selection benchmark: {dsr_prob:.1%}")
print(f"Z-score: {dsr_zscore:.3f}")
# 显示文字：调整后的夏普比率：`{dsr_adjusted:.3f}`
print(f"Adjusted Sharpe: {dsr_adjusted:.3f}")

# %% [markdown]
# <a id="4-how-much-skewness-and-kurtosis-matter"></a>
#
# ## 4. 偏度与峰度的影响有多大？
#
# 收益的偏度与峰度会显著影响夏普比率的可靠性。

# %%
# 分析非正态性的影响
skewness_values = [-1.5, -0.5, 0, 0.5, 1.5]
kurtosis_values = [3, 5, 7, 10]  # 原始峰度（正态分布 = 3）

results_matrix = []

for skew in skewness_values:
    for kurt in kurtosis_values:
        dsr = deflated_sharpe_ratio(
            observed_sharpe=SELECTED_SHARPE,
            skewness=skew,
            kurtosis=kurt,
            n_samples=NULL_PERIODS,
            n_trials=NONNORMAL_TRIALS,
            variance_trials=variance_trials,
            return_format="probability",
        )
        results_matrix.append(
            {
                "skewness": skew,
                "kurtosis": kurt,
                "excess_kurtosis": kurt - 3,
                "dsr_probability": dsr,
            }
        )

nonnorm_df = pl.DataFrame(results_matrix)

# %%
pivot = nonnorm_df.pivot(on="kurtosis", index="skewness", values="dsr_probability")
skew_col = pivot.get_column("skewness").to_list()
kurt_cols = [c for c in pivot.columns if c != "skewness"]
z_values = pivot.select(kurt_cols).to_numpy() * 100

fig = go.Figure(
    data=go.Heatmap(
        z=z_values,
        x=[f"k={k}" for k in kurt_cols],
        y=[f"s={s:.1f}" for s in skew_col],
        # 使用顺序色阶：折减概率没有适合发散色阶的中点。红绿渐变又容易让人把高值格理解为“更好”，这一判断并不在本参数网格的含义之内。
        colorscale=[[0, COLORS["silver"]], [1, COLORS["blue"]]],
        colorbar={"title": "DSR %"},
        text=np.round(z_values, 1),
        texttemplate="%{text}%",
        textfont={"size": 12},
    )
)

# 显示文字：不同偏度和峰度下的折减夏普概率
fig.update_layout(
    title="Deflated Sharpe probability by skewness and kurtosis",
    xaxis_title="Kurtosis",
    yaxis_title="Skewness",
    height=400,
)
# 显示文字：热力图在偏度和峰度的网格上展示折减夏普概率（百分比），每个格子对应一个带标签的参数组合。整个网格固定观测夏普比率、样本长度与试验次数，使表面仅反映两项非正态修正本身的作用。横纵轴分别为两个矩，因此沿一行可读一个矩的变化，沿一列则可读另一个矩的变化。
show_plotly_with_alt(
    fig,
    (
        "Heatmap of the deflated Sharpe probability in percent over a grid of skewness and "
        "kurtosis settings, one cell per pair, each labelled. The observed Sharpe, sample "
        "length and trial count are held fixed across the grid, so the surface isolates what "
        "the two non-normality corrections do on their own. Rows and columns are the two "
        "moments, so a row reads as one moment varying and a column as the other."
    ),
)

# %% [markdown]
# <a id="5-selecting-the-largest-sharpe-from-variants-that-all-work-equally-well"></a>
#
# ## 5. 从真实表现相同的变体中挑选最高夏普比率
#
# 第 1 节观察了当所有策略都无效时选择偏差的表现。这次是更难且更贴近实际的情形：所有候选都具备*相同*的真实优势，因此对它们排序无法发现真正的优劣。最高观测夏普比率领先其他策略的部分完全源于运气，校正需要扣除的就是这部分。
#
# 这里的收益来自参数化分布抽样，并非在价格数据上运行策略。没有载入 ETF 数据，也没有计算信号。用真实数据进行类似扫描的版本见各案例研究。

# %%
# 生成人工构造的 30 个变体，使各变体的真实夏普比率相同。
n_variants = VARIANT_COUNT
true_sharpe = VARIANT_TRUE_SHARPE
n_periods = VARIANT_PERIODS
daily_vol = 0.015
daily_mean = true_sharpe * daily_vol / np.sqrt(252)

variant_results = []
variant_returns = np.empty((n_periods, n_variants))

for i in range(n_variants):
    candidate_returns = rng.normal(daily_mean, daily_vol, n_periods)
    variant_returns[:, i] = candidate_returns
    obs_sharpe = candidate_returns.mean() / candidate_returns.std(ddof=1) * np.sqrt(252)
    variant_results.append(
        {
            "variant": i + 1,
            "observed_sharpe": obs_sharpe,
            "skewness": stats.skew(candidate_returns),
            "kurtosis": stats.kurtosis(candidate_returns) + 3,
        }
    )

variants_df = pl.DataFrame(variant_results)
best = variants_df.filter(pl.col("observed_sharpe") == pl.col("observed_sharpe").max()).row(
    0, named=True
)

# 显示文字：已抽取 `{n_variants}` 个模拟策略变体
print(f"Sampled {n_variants} synthetic strategy variants")
# 显示文字：最佳变体（编号 `{int(best['variant'])}`）：
print(f"\nBest variant (#{int(best['variant'])}):")
# 显示文字：观察到的夏普比率：`{best['observed_sharpe']:.3f}`
print(f"  Observed Sharpe: {best['observed_sharpe']:.3f}")
print(f"  Skewness: {best['skewness']:.3f}")
print(f"  Kurtosis: {best['kurtosis']:.3f}")

# %%
# 计算各变体夏普比率之间的方差
variance_across_variants = variants_df.get_column("observed_sharpe").var()

# 为最佳变体计算 DSR
dsr_best = deflated_sharpe_ratio(
    observed_sharpe=best["observed_sharpe"],
    skewness=best["skewness"],
    kurtosis=best["kurtosis"],
    n_samples=n_periods,
    n_trials=n_variants,
    variance_trials=variance_across_variants,
    return_format="probability",
)

# 同时计算未经多重检验校正的原始 PSR
psr_best = probabilistic_sharpe_ratio(
    observed_sr=best["observed_sharpe"],
    benchmark_sr=0.0,
    skewness=best["skewness"],
    kurtosis=best["kurtosis"],
    n_observations=n_periods,
)

print("=" * 60)
print("DSR ADJUSTMENT ON BEST-OF-30 SYNTHETIC VARIANTS")
print("=" * 60)
# 显示文字：抽取的变体数：`{n_variants}`
print(f"\nVariants sampled: {n_variants}")
# 显示文字：各变体之间的方差：`{variance_across_variants:.4f}`
print(f"Variance across variants: {variance_across_variants:.4f}")
# 显示文字：最佳变体的夏普比率：`{best['observed_sharpe']:.3f}`
print(f"\nBest variant Sharpe: {best['observed_sharpe']:.3f}")
# 显示文字：未经多重检验校正（PSR）：
print("\nWithout multiple-testing correction (PSR):")
# 显示文字：SR > 0 的概率：`{psr_best:.1%}`
print(f"  Probability SR > 0: {psr_best:.1%}")
# 显示文字：经多重检验校正（DSR）：
print("\nWith multiple-testing correction (DSR):")
# 显示文字：高于选择基准的概率：`{dsr_best:.1%}`
print(f"  Probability above selection benchmark: {dsr_best:.1%}")
# 显示文字：在 95% 置信水平下：`{('SIGNIFICANT' if dsr_best > 0.95 else 'NOT SIGNIFICANT')}`
print(f"\n{'SIGNIFICANT' if dsr_best > 0.95 else 'NOT SIGNIFICANT'} at 95% confidence")

# %% [markdown]
# <a id="6-a-second-correction-with-a-different-idea-of-the-penalty"></a>
#
# ## 6. 用另一种思路计算扣减
#
# DSR 和 RAS 都应对回测过拟合，但各有侧重：
#
# - **DSR**：校正多重检验，关注测试了多少个策略。
# - **RAS**：按复杂度扣减，关注候选收益集合拟合随机符号的容易程度。
#
# RAS 下界适用于将收益缩放到单位方差后的单期夏普比率。因此代码先以每个变体自身的波动率除其收益，再测量复杂度，从单期比率中扣去两项惩罚，最后才将下界年化，以便和年化的 DSR 数字并列。

# %%
# 使用同一候选收益集合计算复杂度，分别将各变体的方差缩放为一。
standardized_variants = variant_returns / variant_returns.std(axis=0, ddof=1)
R_hat = rademacher_complexity(
    standardized_variants,
    n_simulations=1000,
    random_state=SEED,
)
annualizer = np.sqrt(252)


def ras_per_period(observed_annual_sharpe: float):
    # 中文说明
    # 调整一个年化夏普比率的 RAS 函数，内部所有项都按单期单位计算。
    """RAS adjustment of one annualized Sharpe ratio, with every term in per-period units."""
    return ras_sharpe_adjustment(
        observed_sharpe=np.array([observed_annual_sharpe / annualizer]),
        complexity=R_hat,
        n_samples=n_periods,
        n_strategies=n_variants,
        delta=0.05,
        return_result=True,
    )


ras_best = ras_per_period(best["observed_sharpe"])
ras_adjusted = float(ras_best.adjusted_values[0] * annualizer)

# 经 DSR 调整的夏普比率
dsr_adjusted_sharpe = deflated_sharpe_ratio(
    observed_sharpe=best["observed_sharpe"],
    skewness=best["skewness"],
    kurtosis=best["kurtosis"],
    n_samples=n_periods,
    n_trials=n_variants,
    variance_trials=variance_across_variants,
    return_format="adjusted",
)

print("=" * 60)
# 显示文字：DSR 与 RAS 比较
print("DSR vs RAS COMPARISON")
print("=" * 60)
# 显示文字：观察到的夏普比率：`{best['observed_sharpe']:.3f}`
print(f"\nObserved Sharpe: {best['observed_sharpe']:.3f}")
# 显示文字：DSR 调整后的夏普比率：`{dsr_adjusted_sharpe:.3f}`
print(f"\nDSR Adjusted Sharpe: {dsr_adjusted_sharpe:.3f}")
# 显示文字：RAS 调整后的夏普比率：`{ras_adjusted:.3f}`
print(f"RAS Adjusted Sharpe: {ras_adjusted:.3f}")
# 显示文字：Rademacher 复杂度：`{R_hat:.4f}`
print(f"\nRademacher Complexity: {R_hat:.4f}")
# 显示文字：年化 RAS 扣减：数据窥探项为 `{ras_best.data_snooping_penalty * annualizer:.2f}`，估计误差项为 `{ras_best.estimation_error * annualizer:.2f}`
print(
    f"Annualized RAS penalties: data snooping {ras_best.data_snooping_penalty * annualizer:.2f}, "
    f"estimation error {ras_best.estimation_error * annualizer:.2f}"
)
print("\nInterpretation:")
# 显示文字：DSR 针对已测试的 `{n_variants}` 次试验作扣减
print(f"  DSR penalizes for {n_variants} trials tested")
# 显示文字：RAS 针对候选收益集合的复杂度作扣减（R=`{R_hat:.4f}`）
print(f"  RAS penalizes the candidate return class (R={R_hat:.4f})")

# %% [markdown]
# 两项 RAS 扣减来源不同。数据窥探项是标准化变体复杂度的两倍，候选族包含的独立收益模式越多，其值就越高。估计误差项只取决于样本长度、变体数量和 `delta`，因为下界必须对所有变体同时成立。年化时再乘以年内期数的平方根。下方扫描固定两项扣减，只改变观察到的比率，因此 RAS 曲线是将对角线向下平移两项扣减之和。

# %%
# 在一系列观测夏普比率上展示校正结果
observed_range = np.linspace(0.5, 2.5, 20)

dsr_adjusted_list = []
ras_adjusted_list = []

for sr in observed_range:
    dsr_adj = deflated_sharpe_ratio(
        observed_sharpe=sr,
        skewness=-0.3,
        kurtosis=4.0,
        n_samples=n_periods,
        n_trials=n_variants,
        variance_trials=variance_across_variants,
        return_format="adjusted",
    )

    ras_adj = float(ras_per_period(sr).adjusted_values[0] * annualizer)

    dsr_adjusted_list.append(dsr_adj)
    ras_adjusted_list.append(ras_adj)

# %%
# 绘制 DSR 和 RAS 调整的比较
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=observed_range,
        y=observed_range,
        mode="lines",
        name="Observed (no adjustment)",
        line={"dash": "dash", "color": COLORS["neutral"]},
    )
)
fig.add_trace(
    go.Scatter(
        x=observed_range,
        y=dsr_adjusted_list,
        mode="lines+markers",
        name="DSR Adjusted",
        line={"color": COLORS["blue"]},
    )
)
fig.add_trace(
    go.Scatter(
        x=observed_range,
        y=ras_adjusted_list,
        mode="lines+markers",
        name="RAS Adjusted",
        line={"color": COLORS["amber"]},
    )
)

# 显示文字：两种修正下调整后的夏普比率与观测夏普比率的关系
# 显示文字：观察到的夏普比率
# 显示文字：调整后的夏普比率
fig.update_layout(
    title="Adjusted against observed Sharpe ratio, under two corrections",
    xaxis_title="Observed Sharpe Ratio",
    yaxis_title="Adjusted Sharpe Ratio",
    height=500,
)
# 显示文字：折线图展示调整后的夏普比率相对于观测值的变化。RAS 和 DSR 各用一条线，灰色对角虚线表示完全没有校正。两种方法都对横轴上相同的观测值做调整，因此曲线与对角线的竖直距离就是该方法在此处的扣减。两者单位都是年化夏普比率，RAS 的复杂度项不依赖观测值，所以它的曲线始终位于对角线下方固定距离。
show_plotly_with_alt(
    fig,
    (
        "Line chart of adjusted against observed Sharpe ratio, with the RAS and DSR "
        "adjustments as separate lines and a dashed grey diagonal marking no adjustment at "
        "all. Both adjustments are applied to the same observed values on the horizontal "
        "axis, so vertical distance from the diagonal is each method's penalty at that "
        "observation. Both are in annualized Sharpe units, and the RAS line sits a constant "
        "penalty below the diagonal because its complexity term does not depend on the "
        "observed value."
    ),
)

# %% [markdown]
# <a id="7-choosing-between-them-and-what-a-threshold-implies"></a>
#
# ## 7. 如何在两者之间选择，门槛又意味着什么？
#
# <a id="when-each-one-applies"></a>
#
# ### 不同使用情形
#
# | 情形 | 建议方法 |
# |-----------|--------------------|
# | 测试了许多策略变体 | DSR |
# | 复杂的机器学习模型 | RAS |
# | 优化策略参数 | DSR |
# | 选择特征 | RAS |
# | 两者均适用 | 两者都算，报告较保守者 |
#
# <a id="what-a-strategy-has-to-clear"></a>
#
# ### 策略需要越过怎样的门槛？
#
# 所需的观测夏普比率无法从一张通用表中直接查得。它取决于样本长度、试验间的离散度、偏度和峰度。下方计算固定这些假设，对每个试验次数分别求解门槛。

# %%
# 计算不同试验次数下达到显著所需的最小夏普比率
trial_counts = [5, 10, 25, 50, 100, 200, 500]
min_sharpes = []

for k in trial_counts:
    # 二分搜索使 DSR > 0.95 的最小夏普比率
    low, high = 0.5, 4.0

    while high - low > 0.01:
        mid = (low + high) / 2
        dsr = deflated_sharpe_ratio(
            observed_sharpe=mid,
            skewness=-0.3,
            kurtosis=4.0,
            n_samples=VARIANT_PERIODS,
            n_trials=k,
            variance_trials=variance_across_variants,
            return_format="probability",
        )

        if dsr < 0.95:
            low = mid
        else:
            high = mid

    min_sharpes.append({"n_trials": k, "min_sharpe_95": (low + high) / 2})

min_sharpe_df = pl.DataFrame(min_sharpes)

# %% [markdown]
# 下表列出不同试验次数下，策略要越过折减门槛所需达到的观测夏普比率。应在开始搜索之前阅读，它说明搜索必须找到什么样的结果。

# %%
min_sharpe_df

# %% [markdown]
# <a id="8-asking-whether-the-selection-itself-was-stable"></a>
#
# ## 8. 选择过程本身稳定吗？
#
# PBO（回测过拟合概率）补充了 DSR，关注*选择过程*本身。把观测划为偶数个区块，组合对称交叉验证（CSCV）将一半区块用于样本内（IS），其补集用于样本外（OOS）。问题是：样本内选中的策略，在样本外有多大比例落入排名后半？
#
# 输入矩阵的每一行都必须代表一个互补的 CSCV 切分，各单元格则必须由对应策略的收益序列计算。分别独立生成随机的 IS 和 OOS 分数矩阵，并不能实现这一机制。
#
# 使用实际模拟出的完整收益序列构建两个诊断场景：
#
# 1. **纯噪声策略池。** 每个候选的真实 SR = 0。按样本内最大值选择，其实是在选择噪声。
# 2. **混合策略池。** 少数候选具备真实优势，其余为噪声。稳定的候选可能在 IS 和 OOS 中都保持优势。

# %%
PBO_OBSERVATIONS = 4800
N_BLOCKS = 10
N_STRATEGIES = 20
PBO_TRUE_SR_SIGNAL = 1.5
DSR_PASS_THRESHOLD = 0.95
PBO_REJECT_THRESHOLD = 0.25


# %% [markdown]
# 为 DSR 与 PBO 比较模拟各候选的历史收益。


# %%
def simulate_strategy_returns(
    true_sr_by_strategy: np.ndarray,
    n_observations: int,
    daily_vol: float = 0.01,
    seed: int = 0,
) -> np.ndarray:
    # 中文说明
    # 为每个候选策略模拟一段收益历史。
    """Simulate one return history for every candidate strategy."""
    rng = np.random.default_rng(seed)
    daily_means = true_sr_by_strategy * daily_vol / np.sqrt(252)
    return rng.normal(
        loc=daily_means,
        scale=daily_vol,
        size=(n_observations, len(true_sr_by_strategy)),
    )


# %%
def _sharpe_from_moments(count: int, sums: np.ndarray, sums_sq: np.ndarray) -> np.ndarray:
    # 中文说明
    # 由充分统计量计算年化的样本夏普比率。
    """Compute annualized sample Sharpes from sufficient statistics."""
    means = sums / count
    variances = np.maximum((sums_sq - sums**2 / count) / (count - 1), 1e-12)
    return means / np.sqrt(variances) * np.sqrt(252)


# %% [markdown]
# 构造互补的 CSCV 样本内和样本外夏普比率矩阵。


# %%
def cscv_sharpe_matrices(
    strategy_returns: np.ndarray,
    n_blocks: int,
) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 为每一种 CSCV 组合生成一对互补的 IS/OOS 夏普比率行。
    """Build complementary IS/OOS Sharpe rows for every CSCV combination."""
    if n_blocks < 2 or n_blocks % 2:
        raise ValueError("n_blocks must be an even integer of at least 2")
    blocks = np.array_split(strategy_returns, n_blocks, axis=0)
    counts = np.array([len(block) for block in blocks])
    sums = np.stack([block.sum(axis=0) for block in blocks])
    sums_sq = np.stack([(block**2).sum(axis=0) for block in blocks])
    total_count, total_sums = counts.sum(), sums.sum(axis=0)
    total_sums_sq = sums_sq.sum(axis=0)
    split_indices = list(combinations(range(n_blocks), n_blocks // 2))
    is_sharpes = np.empty((len(split_indices), strategy_returns.shape[1]))
    oos_sharpes = np.empty_like(is_sharpes)
    for row, selected in enumerate(split_indices):
        selected = np.asarray(selected)
        is_count = int(counts[selected].sum())
        is_sums = sums[selected].sum(axis=0)
        is_sums_sq = sums_sq[selected].sum(axis=0)
        is_sharpes[row] = _sharpe_from_moments(is_count, is_sums, is_sums_sq)
        oos_sharpes[row] = _sharpe_from_moments(
            total_count - is_count, total_sums - is_sums, total_sums_sq - is_sums_sq
        )
    return is_sharpes, oos_sharpes


# %% [markdown]
# <a id="when-nothing-works"></a>
#
# ### 当所有策略都无效时
#
# 按样本内最大值挑选，就是在挑噪声。输出报告这个模拟面板中排名不稳定的发生频率。

# %%
true_sr_noise = np.zeros(N_STRATEGIES)
noise_returns = simulate_strategy_returns(
    true_sr_noise,
    n_observations=PBO_OBSERVATIONS,
    seed=42,
)
is_noise, oos_noise = cscv_sharpe_matrices(noise_returns, N_BLOCKS)
pbo_noise = compute_pbo(is_performance=is_noise, oos_performance=oos_noise)
pbo_noise_dict = pbo_noise.to_dict() if hasattr(pbo_noise, "to_dict") else pbo_noise

# 显示文字：纯噪声情形的 PBO：`{pbo_noise_dict['pbo']:.1%}`（按噪声选择无法持续保持样本外优势）
print(
    f"All-noise PBO: {pbo_noise_dict['pbo']:.1%} "
    "(selection on noise has no persistent OOS advantage)"
)

# %% [markdown]
# <a id="when-something-does"></a>
#
# ### 当确实存在有效策略时
#
# 模拟中预设的真相是：策略 0、7 和 14 具有稳定的正期望收益，其他策略是噪声。输出测量由此产生的 PBO。

# %%
true_sr_mixed = np.zeros(N_STRATEGIES)
true_sr_mixed[[0, 7, 14]] = PBO_TRUE_SR_SIGNAL
mixed_returns = simulate_strategy_returns(
    true_sr_mixed,
    n_observations=PBO_OBSERVATIONS,
    seed=42,
)
is_mixed, oos_mixed = cscv_sharpe_matrices(mixed_returns, N_BLOCKS)
pbo_mixed = compute_pbo(is_performance=is_mixed, oos_performance=oos_mixed)
pbo_mixed_dict = pbo_mixed.to_dict() if hasattr(pbo_mixed, "to_dict") else pbo_mixed

# 显示文字：混合策略池的 PBO：`{pbo_mixed_dict['pbo']:.1%}`（稳定的优势可能在互补样本中延续）
print(
    f"Mixed-edge PBO: {pbo_mixed_dict['pbo']:.1%} "
    "(stable edge can persist across complementary samples)"
)

# %% [markdown]
# <a id="the-two-side-by-side"></a>
#
# ### 并排比较两种场景
#
# 下表对照这两种情形，展示在本次抽样中，加入均值稳定为正的候选是否改变了 PBO。

# %%
# 后续本节及图中使用的主要场景
is_performance = is_mixed
oos_performance = oos_mixed
pbo_result = pbo_mixed
pbo_result_dict = pbo_mixed_dict
pbo_value = pbo_result_dict["pbo"]

pl.DataFrame(
    {
        "scenario": [
            "All noise (SR=0 for all)",
            f"Mixed (3 strategies with SR={PBO_TRUE_SR_SIGNAL:g})",
        ],
        "pbo": [pbo_noise_dict["pbo"], pbo_mixed_dict["pbo"]],
        "n_combinations": [
            pbo_noise_dict.get("n_combinations", 0),
            pbo_mixed_dict.get("n_combinations", 0),
        ],
        "degradation_mean": [
            pbo_noise_dict.get("degradation_mean", pbo_noise_dict.get("degradation")),
            pbo_mixed_dict.get("degradation_mean", pbo_mixed_dict.get("degradation")),
        ],
    }
)

# %% [markdown]
# <a id="how-the-block-count-changes-the-answer"></a>
#
# ### 区块数如何改变答案？
#
# 区块数决定 CSCV 能形成多少个互补切分。这里对同一个含真信号和噪声的收益面板重新分区，既不改变数据，也不改变 IS/OOS 的样本量。

# %%
block_counts = [4, 6, 8, 10, 12, 16]
pbo_by_blocks = []

for n_blocks in block_counts:
    is_perf, oos_perf = cscv_sharpe_matrices(mixed_returns, n_blocks)
    pbo_res = compute_pbo(is_performance=is_perf, oos_performance=oos_perf)
    pbo_res_dict = pbo_res.to_dict() if hasattr(pbo_res, "to_dict") else pbo_res
    pbo_by_blocks.append(
        {
            "n_blocks": n_blocks,
            "pbo": pbo_res_dict["pbo"],
            "n_combinations": pbo_res_dict.get("n_combinations", 0),
        }
    )

pbo_blocks_df = pl.DataFrame(pbo_by_blocks)

# %% [markdown]
# 在同一个模拟收益面板上比较 **PBO 与 CSCV 区块数**的关系：

# %%
pbo_blocks_df

# %%
# 绘制 PBO 对 CSCV 区块数的敏感性。
fig = make_subplots(specs=[[{"secondary_y": True}]])
fig.add_trace(
    go.Scatter(
        x=pbo_blocks_df["n_blocks"].to_list(),
        y=(pbo_blocks_df["pbo"] * 100).to_list(),
        name="PBO (%)",
        mode="lines+markers",
        line={"color": COLORS["blue"]},
    ),
    secondary_y=False,
)

fig.add_trace(
    go.Scatter(
        x=pbo_blocks_df["n_blocks"].to_list(),
        y=pbo_blocks_df["n_combinations"].to_list(),
        name="Combinations",
        mode="lines+markers",
        line={"color": COLORS["amber"]},
    ),
    secondary_y=True,
)

# 显示文字：不同区块数对应的回测过拟合概率与组合数
# 显示文字：CSCV 区块数
fig.update_layout(
    title="Backtest overfitting probability and combination count, by block count",
    xaxis_title="Number of CSCV blocks",
    height=400,
)
fig.add_hline(y=50, line_dash="dash", line_color=COLORS["neutral"], secondary_y=False)
fig.update_yaxes(title_text="PBO (%)", range=[-5, 100], secondary_y=False)
# 显示文字：组合数量
fig.update_yaxes(
    title_text="Number of combinations",
    type="log",
    tickmode="array",
    tickvals=pbo_blocks_df["n_combinations"].to_list(),
    # 根据实际取值格式化刻度标签。若手写标签列表，更改区块数网格后就可能标在错误的刻度上。
    ticktext=[f"{n:,}" for n in pbo_blocks_df["n_combinations"].to_list()],
    secondary_y=True,
)
# 显示文字：双轴折线图的横轴为 CSCV 区块数。左轴以百分比表示回测过拟合概率，虚线标出 50 的参照水平（单位为百分比）；对数右轴表示相应区块数能形成的训练/测试组合数。两条序列放在同一幅图，是因为二者都由相同的区块数决定，并不表示衡量的是相关数量。
show_plotly_with_alt(
    fig,
    (
        "Dual-axis line chart against the number of CSCV blocks. The left axis carries the "
        "backtest overfitting probability in percent with a dashed reference line at 50; the "
        "right, logarithmic, axis carries the number of train/test combinations the block "
        "count produces. The two series share a panel because both are consequences of the "
        "same block count, and they measure unrelated quantities."
    ),
)

# %% [markdown]
# <a id="dsr-and-pbo-answer-different-questions"></a>
#
# ### DSR 与 PBO 回答不同问题
#
# DSR 把选中的夏普比率与经多重检验调整的基准比较。PBO 则评估样本内的选择在互补样本中是否稳定。下面的收益面板为每个候选设定随区块而变的优势，跨区块平均后为零，从而引入时间不稳定性，而不虚构相互独立的 IS/OOS 评分矩阵。结果由实际算出的诊断决定，例子没有预设哪种方法一定通过或失败。


# %%
def simulate_regime_sensitive_returns(
    n_observations: int,
    n_strategies: int,
    n_blocks: int,
    seed: int,
    block_sharpe_scale: float = 3.0,
    daily_vol: float = 0.01,
) -> np.ndarray:
    # 中文说明
    # 模拟期望收益随时间区块改变的候选策略。
    """Simulate candidates whose expected returns vary across time blocks."""
    rng = np.random.default_rng(seed)
    block_sharpes = rng.normal(0, block_sharpe_scale, (n_blocks, n_strategies))
    block_sharpes -= block_sharpes.mean(axis=0, keepdims=True)
    result = np.empty((n_observations, n_strategies))
    for indices, block_sr in zip(
        np.array_split(np.arange(n_observations), n_blocks), block_sharpes
    ):
        daily_means = block_sr * daily_vol / np.sqrt(252)
        result[indices] = rng.normal(daily_means, daily_vol, (len(indices), n_strategies))
    return result


# %%
true_n_trials = 200
reported_n_trials = 10
overfit_returns = simulate_regime_sensitive_returns(
    n_observations=PBO_OBSERVATIONS,
    n_strategies=true_n_trials,
    n_blocks=N_BLOCKS,
    seed=123,
)
is_perf_overfit, oos_perf_overfit = cscv_sharpe_matrices(overfit_returns, N_BLOCKS)
best_idx = int(np.argmax(is_perf_overfit[0]))
best_is_sharpe = float(is_perf_overfit[0, best_idx])
best_oos_sharpe = float(oos_perf_overfit[0, best_idx])
first_blocks = np.array_split(overfit_returns, N_BLOCKS, axis=0)[: N_BLOCKS // 2]
first_is_returns = np.concatenate(first_blocks)[:, best_idx]
is_skewness = float(stats.skew(first_is_returns))
is_kurtosis = float(stats.kurtosis(first_is_returns) + 3)
is_sharpe_variance = float(np.var(is_perf_overfit[0], ddof=1))

# %%
# 分别以少报的和真实的试验次数计算 DSR，并与 PBO 对照
dsr_underreported = deflated_sharpe_ratio(
    observed_sharpe=best_is_sharpe,
    skewness=is_skewness,
    kurtosis=is_kurtosis,
    n_samples=len(first_is_returns),
    n_trials=reported_n_trials,
    variance_trials=is_sharpe_variance,
    return_format="probability",
)

dsr_true = deflated_sharpe_ratio(
    observed_sharpe=best_is_sharpe,
    skewness=is_skewness,
    kurtosis=is_kurtosis,
    n_samples=len(first_is_returns),
    n_trials=true_n_trials,
    variance_trials=is_sharpe_variance,
    return_format="probability",
)

pbo_overfit = compute_pbo(
    is_performance=is_perf_overfit,
    oos_performance=oos_perf_overfit,
)
pbo_overfit_dict = pbo_overfit.to_dict() if hasattr(pbo_overfit, "to_dict") else pbo_overfit

# %%
print("\n" + "=" * 70)
print("CASE STUDY: TRIAL CORRECTION AND TEMPORAL STABILITY")
print("=" * 70)
# 显示文字：实际测试的试验次数：`{true_n_trials}`
print(f"\nTrue trials tested: {true_n_trials}")
# 显示文字：报告的试验次数：`{reported_n_trials}`
print(f"Reported trials: {reported_n_trials}")
# 显示文字：最佳策略的样本内夏普比率：`{best_is_sharpe:.2f}`
print(f"\nBest strategy IS Sharpe: {best_is_sharpe:.2f}")
# 显示文字：最佳策略的样本外夏普比率：`{best_oos_sharpe:.2f}`
print(f"Best strategy OOS Sharpe: {best_oos_sharpe:.2f}")
# 显示文字：表现下降幅度：`{best_is_sharpe - best_oos_sharpe:.2f}`
print(f"Performance degradation: {(best_is_sharpe - best_oos_sharpe):.2f}")

_ur_verdict = "passes" if dsr_underreported >= DSR_PASS_THRESHOLD else "fails"
_true_verdict = "passes" if dsr_true >= DSR_PASS_THRESHOLD else "fails"
_pbo_verdict = (
    "flags instability" if pbo_overfit_dict["pbo"] > PBO_REJECT_THRESHOLD else "does not flag"
)

print("\n--- DETECTION RESULTS ---")
# 显示文字：DSR（少报的试验次数=`{reported_n_trials}`）：`{dsr_underreported:.1%}`，`{_ur_verdict}`
print(f"DSR (under-reported trials={reported_n_trials}): {dsr_underreported:.1%}, {_ur_verdict}")
# 显示文字：DSR（真实试验次数=`{true_n_trials}`）：`{dsr_true:.1%}`，`{_true_verdict}`
print(f"DSR (true trial count={true_n_trials}): {dsr_true:.1%}, {_true_verdict}")
# 显示文字：PBO（全部 CSCV 切分）：`{pbo_overfit_dict['pbo']:.1%}`，`{_pbo_verdict}`
print(f"PBO (all CSCV splits): {pbo_overfit_dict['pbo']:.1%}, {_pbo_verdict}")
# 显示文字：DSR 按相应的试验次数基准评估选定切分上的结果。
print("\nDSR tests the selected split against its trial benchmark.")
# 显示文字：PBO 检验在样本内选中的策略能否在互补的时间区块中保持较高的相对排名。
print("PBO tests whether selection persists across complementary time blocks.")

# %% [markdown]
# <a id="which-of-the-three-to-reach-for"></a>
#
# ### 三种方法如何选择？
#
# | 方法 | 最适用的条件 | 衡量的对象 |
# |--------|----------|----------|
# | **DSR** | 已知试验次数和试验间的离散程度 | 高于选择基准的证据 |
# | **PBO** | 采用 CSCV 选择策略 | 样本内选中的策略在样本外排名低于中位数的频率 |
# | **RAS** | 有候选策略表现矩阵 | 基于复杂度的表现下界 |
#
# **决策框架**：
#
# 1. 已知试验次数和跨试验离散程度时用 DSR。
# 2. 有互补 CSCV 切分的表现记录时用 PBO。
# 3. 可取得候选收益或预测集合时用 RAS。
# 4. 查看诊断结果前先设定决策门槛。
# 5. 把这些诊断作为互补证据，不能直接当成部署规则。
#
# **建议**：使用多种方法，其中任何一种提出疑点，都应进一步调查。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# <a id="what-to-take-away"></a>
#
# ### 应掌握的结论
#
# 1. **选择偏差可以测量**：零假设下最大的夏普比率随试验次数上升。
# 2. **非正态性的影响依情况而定**：偏度和峰度改变 DSR 的分母。如果观测夏普低于基准，更大的分母会使负的 z 分数靠近零，概率可能略升；若高于基准，影响方向相反。
# 3. **DSR 给出经校准的统计量**：其比较基准考虑了选择过程。
# 4. **PBO 使用 CSCV**：每一种样本内区块分配都与其样本外补集配对。
# 5. **结合多种方法**：DSR、PBO 和 RAS 共同提供更全面的过拟合诊断。
#
# <a id="what-to-do"></a>
#
# ### 实际操作
#
# 1. **记录每一次试验**：保存所有测试过的策略变体。
# 2. **将 DSR 与原始夏普一同报告**：披露完整的试验次数。
# 3. **采用现实的参数**：计算中考虑收益的非正态性。
# 4. **预先登记门槛**：查看结果之前就确定决策标准。
#
# <a id="the-checklist"></a>
#
# ### 检查清单
#
# - [ ] 计入每个测试过的策略变体，包括提前放弃的变体。
# - [ ] 测量这些变体间的夏普比率方差，而非直接假设某一数值。
# - [ ] 测量入选策略收益的偏度和峰度。
# - [ ] 使用上述各项计算折减夏普比率。
# - [ ] 由同一收益面板的互补 CSCV 切分计算 PBO。
# - [ ] 比较三种修正并调查结果分歧之处。
# - [ ] 应用在所有计算之前已写下的门槛。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 本篇所有策略都来自参数化抽样。现实中的候选策略共享数据、特征和信号，因此夏普比率相互相关，有效独立试验数小于试验总数。直接输入原始总数会过度折减；使用有效次数则需要先估算它。
# - 本篇假定试验次数已知。实务中很少有人完整记录那些看一眼就放弃的变体。第 8 节演示了少报如何改变答案。
# - 修正方法把收益分布的矩当作已知输入。记录较短时，这些矩本身估计误差就很大，会传入折减后的概率，但这里没有展示这层不确定性。
# - PBO 假设各区块可以交换。若某策略的真实优势在样本期内逐渐衰减，统计量会正确标为“不稳定”，但将它理解成过拟合就可能误判。

# %%
# 汇总
print("=" * 80)
print("OVERFITTING DETECTION SUMMARY")
print("=" * 80)

print("\n1. SELECTION BIAS DEMONSTRATION:")
# 显示文字：- 测试了 100 个零假设策略，最佳策略的 SR = `{results['max_sharpe']:.2f}`
print(f"   - Tested 100 null strategies, best had SR = {results['max_sharpe']:.2f}")
# 显示文字：- 所有候选均按期望收益为零生成
print("   - Every candidate was generated with zero expected return")

print("\n2. DSR DECAY WITH TRIALS:")
# 显示文字：- 1 次试验：DSR = `{dsr_df.row(0, named=True)['dsr_probability']:.1%}`
print(f"   - 1 trial: DSR = {dsr_df.row(0, named=True)['dsr_probability']:.1%}")
# 显示文字：- 100 次试验：DSR = `{dsr_df.row(5, named=True)['dsr_probability']:.1%}`
print(f"   - 100 trials: DSR = {dsr_df.row(5, named=True)['dsr_probability']:.1%}")
# 显示文字：- 500 次试验：DSR = `{dsr_df.row(7, named=True)['dsr_probability']:.1%}`
print(f"   - 500 trials: DSR = {dsr_df.row(7, named=True)['dsr_probability']:.1%}")

print("\n3. CASE STUDY RESULT:")
# 显示文字：- 最高分的合成变体：SR = `{best['observed_sharpe']:.2f}`
print(f"   - Best synthetic variant: SR = {best['observed_sharpe']:.2f}")
# 显示文字：- 未经校正（PSR）：`{psr_best:.1%}`
print(f"   - Without correction (PSR): {psr_best:.1%}")
# 显示文字：- 经过 DSR 校正：`{dsr_best:.1%}`
print(f"   - With DSR correction: {dsr_best:.1%}")

# 显示文字：4. DSR 与 RAS 比较：
print("\n4. DSR vs RAS:")
# 显示文字：- DSR 调整后的夏普比率：`{dsr_adjusted_sharpe:.3f}`
print(f"   - DSR adjusted Sharpe: {dsr_adjusted_sharpe:.3f}")
# 显示文字：- RAS 调整后的夏普比率：`{ras_adjusted:.3f}`
print(f"   - RAS adjusted Sharpe: {ras_adjusted:.3f}")

print("\n5. PBO ANALYSIS:")
# 显示文字：- 回测过拟合概率：`{pbo_value:.1%}`
print(f"   - Probability of Backtest Overfitting: {pbo_value:.1%}")
# 显示文字：- 根据全部互补 CSCV 切分计算
print("   - Computed from all complementary CSCV splits")

print("\n" + "=" * 80)
