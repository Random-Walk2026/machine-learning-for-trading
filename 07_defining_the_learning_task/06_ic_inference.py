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
# <a id="ic-inference-hac-adjustment-and-block-bootstrap"></a>
#
# # IC 推断：HAC 调整与分块自助法
#
# **Docker 镜像**：`ml4t`
#
# **第 7 章：定义学习任务**
# **对应小节**：7.3 用特征和标签评估做初步筛选
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本篇讨论**信息系数（IC）的统计推断**。我们有多大把握认为信号的 IC 不只是噪声？下面对存在自相关的 IC 序列进行 HAC 调整，并用分块自助法构建稳健的置信区间。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 理解直接套用普通 t 统计量为何不适合 IC 推断。
# 2. 用 HAC（Newey–West）调整得到合适的标准误。
# 3. 实现分块自助法，构造不依赖特定分布假设的置信区间。
# 4. 区分实际意义与统计显著性。
# 5. 根据经 HAC 调整的有效样本量，规划所需的业绩记录长度。
#
# <a id="data-policy"></a>
#
# ## 数据约定
#
# 示例使用案例研究存储库中的**真实 ETF 数据**。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - `05_signal_evaluation` 生成 IC 时间序列，本篇对它进行正式统计推断。
# - 了解自相关、Newey–West HAC 估计量及分块自助法。

# %%
# 中文说明
# IC 推断：信息系数的统计检验与置信区间。
"""IC Inference - statistical testing and confidence intervals for information coefficients."""

from __future__ import annotations

import json
import logging
import warnings

import numpy as np
import plotly.graph_objects as go
import polars as pl
from arch.bootstrap import StationaryBootstrap
from IPython.display import display
from ml4t.diagnostic.evaluation.autocorrelation import analyze_autocorrelation
from ml4t.diagnostic.metrics import compute_ic_hac_stats
from ml4t.diagnostic.signal import analyze_signal
from plotly.subplots import make_subplots
from scipy import stats

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import (  # 导入 utils.style 会启用 ml4t 的 Plotly 模板
    COLORS,
    show_plotly_with_alt,
)

# 减少 ml4t 的 INFO 日志。子记录器会自行设置级别，仅提高父记录器的级别无法静默它们，需显式配置每个已创建的 ml4t 日志记录器。
for _lg in list(logging.root.manager.loggerDict):
    if _lg.startswith("ml4t"):
        logging.getLogger(_lg).setLevel(logging.WARNING)

# %% tags=["parameters"]
SEED = 42
START_DATE = ""
N_BOOT = 2000
# 前瞻收益期限，以交易日计。本篇所有考虑依赖性的设置都由它推导，包括动量回溯期、IC 评估期限、HAC 截断滞后阶数，以及自助抽样的块长。
LABEL_HORIZON = 21

# %%
set_global_seeds(SEED)


# %% [markdown]
# <a id="the-autocorrelation-problem"></a>
#
# ## 自相关问题
#
# IC 时间序列会因为下列原因呈现**自相关**：
#
# 1. 期限较长时**前瞻收益窗口重叠**。
# 2. **信号具有持续性**（动量不会每天翻转）。
# 3. **市场状态具有持续性**（市场会在趋势或区间状态中停留）。
#
# 普通 t 统计量假设观测独立同分布，会**低估标准误**，从而夸大显著性。

# %%
# 加载真实 ETF 数据并计算动量信号
etfs = load_etfs()

if START_DATE:
    etfs = etfs.filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())

# 按与标签相同的期限计算动量
factor_df = (
    etfs.sort(["symbol", "timestamp"])
    .with_columns(
        [
            (pl.col("close") / pl.col("close").shift(LABEL_HORIZON).over("symbol") - 1).alias(
                "factor"
            )
        ]
    )
    .filter(pl.col("factor").is_not_null())
    .select(["timestamp", "symbol", "factor"])
)

prices_df = etfs.select(["timestamp", "symbol", "close"]).rename({"close": "price"})

# 运行信号分析以获得 IC 序列
result = analyze_signal(
    factor_df,
    prices_df,
    periods=(LABEL_HORIZON,),
    quantiles=5,
    ic_method="spearman",
    date_col="timestamp",
    asset_col="symbol",
)

ic_series = np.array(result.ic_series.get(f"{LABEL_HORIZON}D", []))
# 显示文字：IC 序列长度：`{len(ic_series)}`
print(f"IC series length: {len(ic_series)}")
# 显示文字：平均 IC：`{np.mean(ic_series):.4f}`
print(f"Mean IC: {np.mean(ic_series):.4f}")

# %% [markdown]
# <a id="autocorrelation-in-ic-series"></a>
#
# ### IC 序列的自相关
#
# 直接查看自相关结构。


# %%
# 计算自相关函数
def compute_acf(series, nlags=20):
    # 中文说明
    # 计算自相关函数。
    """Compute autocorrelation function."""
    n = len(series)
    series = series - np.mean(series)
    acf = []
    for lag in range(nlags + 1):
        if lag == 0:
            acf.append(1.0)
        else:
            acf.append(np.corrcoef(series[lag:], series[:-lag])[0, 1])
    return np.array(acf)


n_acf_lags = LABEL_HORIZON - 1
acf_values = compute_acf(ic_series, nlags=n_acf_lags)

# 白噪声的显著性界限
n = len(ic_series)
sig_bound = 1.96 / np.sqrt(n)

fig = go.Figure()

n_significant_lags = sum(abs(acf_values[1:]) > sig_bound)

fig.add_trace(
    go.Bar(
        x=list(range(1, n_acf_lags + 1)),
        y=acf_values[1:],
        name="ACF",
        marker_color=[
            COLORS["amber"] if abs(v) > sig_bound else COLORS["blue"] for v in acf_values[1:]
        ],
    )
)

fig.add_hline(
    y=sig_bound, line_dash="dash", line_color=COLORS["negative"], annotation_text="95% band"
)
fig.add_hline(y=-sig_bound, line_dash="dash", line_color=COLORS["negative"])
fig.add_hline(y=0, line_color=COLORS["neutral"])

# 显示文字：逐日 IC 序列的自相关，滞后 1 至 `{LABEL_HORIZON - 1}` 阶
# 显示文字：滞后天数
fig.update_layout(
    title=f"Autocorrelation of the daily IC series, lags 1 to {LABEL_HORIZON - 1}",
    xaxis_title="Lag (days)",
    yaxis_title="Autocorrelation",
    template="ml4t",
    height=350,
)
# 显示文字：柱状图展示逐日 IC 序列在不同滞后期的自相关，从滞后一天到比标签期限少一天为止。零两侧的红色虚线是白噪声界限。滞后一阶的柱略高于 0.8，之后平滑地近乎线性下降，在十六阶附近进入界限以内。此前的柱均为琥珀色，表示超出界限；只有最后几阶处在界限内，画为藏青色。
show_plotly_with_alt(
    fig,
    alt=(
        "A bar chart of the autocorrelation of the daily IC series against lag, from one "
        "day out to one day short of the label horizon, with dashed red lines marking the "
        "white-noise band either side of zero. The bars start just above 0.8 at lag one "
        "and fall away in a smooth, almost linear decline, reaching the band around lag "
        "sixteen. Every bar up to that point is amber, marking it outside the band; only "
        "the last few lags are inside it and drawn in navy."
    ),
)
# 显示文字：自相关显著的滞后阶数：`{n_significant_lags}`/`{n_acf_lags}`
print(f"\nSignificant autocorrelation lags: {n_significant_lags}/{n_acf_lags}")

# %% [markdown]
# 自相关平滑下降，到接近标签期限处进入白噪声区间。这符合窗口重叠的解释：相隔 $k$ 天的两个 IC 值共享 $h - k$ 天的收益率，所以 $k$ 越大，共享窗口越小。这也符合信号排名持续性的解释，本图并未分离两者。它同样不能说明*超过*期限后会怎样，因为图画到 $h-1$ 为止；受市场状态或缓慢变化的信号影响，秩相关系数序列的依赖性可能延续至重叠期以外。本节所需的结论已经足够明确：普通 t 统计量将这些值当作独立抽样，实际并不独立。

# %% [markdown]
# <a id="library-autocorrelation-analysis"></a>
#
# ### 使用库进行自相关分析
#
# 库实现还包括偏自相关函数（PACF）和 **Ljung–Box 综合检验**，后者检验“直至滞后 $L$ 阶的所有自相关系数均为零”的联合原假设。

# %%
acf_analysis = analyze_autocorrelation(ic_series, max_lags=LABEL_HORIZON - 1, alpha=0.05)

# 显示文字：=== ml4t-diagnostic 自相关分析 ===
print("=== ml4t-diagnostic Autocorrelation Analysis ===\n")
# 显示文字：显著的 ACF 滞后阶数：`{acf_analysis.significant_acf_lags}`
print(f"Significant ACF lags:  {acf_analysis.significant_acf_lags}")
# 显示文字：显著的 PACF 滞后阶数：`{acf_analysis.significant_pacf_lags}`
print(f"Significant PACF lags: {acf_analysis.significant_pacf_lags}")
# 显示文字：是否为白噪声：`{acf_analysis.is_white_noise}`
print(f"Is white noise:        {acf_analysis.is_white_noise}")
# 显示文字：建议的 ARIMA 阶数：`{acf_analysis.suggested_arima_order}`
print(f"Suggested ARIMA order: {acf_analysis.suggested_arima_order}")

# %% [markdown]
# <a id="hac-newey-west-adjustment"></a>
#
# ## HAC（Newey–West）调整
#
# HAC（异方差与自相关一致）标准误考虑 IC 序列的序列相关性。
#
# Newey–West 估计量使用自协方差的加权和：
#
# $$\hat{\sigma}^2_{HAC} = \hat{\gamma}_0 + 2\sum_{j=1}^{L} w_j \hat{\gamma}_j$$
#
# 其中 $w_j = 1 - j/(L+1)$（Bartlett 核），$L$ 是截断滞后阶数。
#
# **本例的 $L$ 不宜仅按样本量决定。** 常用自动规则 $L = \lfloor 4(T/100)^{2/9} \rfloor$ 只看 $T$，对本序列会给出 9。标签是 $h$ 天的*重叠*前瞻收益，因此对于每个 $j < h$，日期 $t$ 和 $t+j$ 的结果窗口都有重叠。信号又是 21 天动量，横截面排序变化较慢。用持续性排名评价重叠的收益，会使 IC 在大致相当于标签期限的时段内共同变动。
#
# **这两个条件都在起作用，仅有重叠并不充分。** IC 是秩相关系数，不是收益率。如果每天都独立重抽信号排序，无论收益窗口重叠多大，IC 仍可能不呈现序列相关。因此 $h-1$ 不是关于重叠标签的定理，而是**为持续性信号所选、考虑标签期限的保守带宽**。其量级得到上图实测 ACF 的支持：直到滞后约 16 阶，自相关才回到白噪声区间内。
#
# 难以辩护的是 $L = 9$，因为选择它的规则既没看标签，也没看信号。传入 `label_horizon` 会让库选择 $L = \max(h-1, \text{auto rule})$；这项选择的根据是实测 ACF，下一节会量化它的影响。

# %% [markdown]
# <a id="what-the-bandwidth-is-worth"></a>
#
# ### 带宽选择会产生多大影响
#
# 不直接假定差别大小，而在同一 IC 序列上用两种带宽实际估计。下方的分块自助法按长度为 $h$ 的连续块重新采样，已经考虑到窗口重叠。若 HAC 的带宽不照顾重叠，两者就不会一致。这时差距源于带宽选择，而非两类估计量本身的差异，这也是并排比较的意义。自助法一节会展示两边都考虑期限后结果如何吻合。
#
# 调用估计器时若省略 `label_horizon`，会引发 `UserWarning`，提醒对重叠标签使用自动带宽可能不够保守。这是库正确发出的警告；下面有意触发它，但仅在这次调用中将其静默，以免被误当成本次运行出错。

# %%
# 计算经 HAC 调整的统计量
hac_result = compute_ic_hac_stats(ic_series, label_horizon=LABEL_HORIZON)

# 同一个估计器，这次让带宽由样本量规则决定。这里有意省略 label_horizon，库也会恰当地警告；只对本次调用按类别和消息内容静默该警告，以免误判为故障。
with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        message="label_horizon was not provided.*",
    )
    hac_auto = compute_ic_hac_stats(ic_series)
# 显示文字：=== 带宽：按样本量的规则与考虑标签期限的规则 ===
print("=== Bandwidth: sample-size rule vs label-horizon aware ===\n")
# 显示文字：自动规则 L=`{hac_auto['effective_lags']:>3}`，SE=`{hac_auto['hac_se']:.6f}`，t=`{hac_auto['t_stat']:.4f}`，p=`{hac_auto['p_value']:.4f}`
print(
    f"  auto rule            L={hac_auto['effective_lags']:>3}  "
    f"SE={hac_auto['hac_se']:.6f}  t={hac_auto['t_stat']:.4f}  p={hac_auto['p_value']:.4f}"
)
# 显示文字：考虑标签期限 label_horizon=`{LABEL_HORIZON:<8}`，L=`{hac_result['effective_lags']:>3}`，SE=`{hac_result['hac_se']:.6f}`，t=`{hac_result['t_stat']:.4f}`，p=`{hac_result['p_value']:.4f}`
print(
    f"  label_horizon={LABEL_HORIZON:<8} L={hac_result['effective_lags']:>3}  "
    f"SE={hac_result['hac_se']:.6f}  t={hac_result['t_stat']:.4f}  p={hac_result['p_value']:.4f}"
)
# 显示文字：标准误之比（考虑期限 / 自动规则）：`{hac_result['hac_se'] / hac_auto['hac_se']:.3f}` 倍
print(f"\n  SE ratio (horizon-aware / auto): {hac_result['hac_se'] / hac_auto['hac_se']:.3f}x")

# 比较普通推断与 HAC 推断
naive_se = np.std(ic_series, ddof=1) / np.sqrt(len(ic_series))
naive_t = np.mean(ic_series) / naive_se

# 显示文字：=== 普通推断与 HAC 推断 ===
print("=== Naive vs HAC Inference ===\n")
# 显示文字：HAC 截断滞后阶数：`{hac_result['effective_lags']}`（考虑期限：标签期限 `{LABEL_HORIZON}` → L = `{LABEL_HORIZON - 1}`，与前面的实测 ACF 一致）
print(
    f"HAC lag truncation: {hac_result['effective_lags']} "
    f"(horizon-aware choice: label horizon {LABEL_HORIZON} -> L = {LABEL_HORIZON - 1}, "
    f"consistent with the measured ACF above)"
)
# 显示文字：平均 IC：`{hac_result['mean_ic']:.4f}`
print(f"Mean IC: {hac_result['mean_ic']:.4f}")
# 显示文字：标准误：
print("\nStandard Errors:")
# 显示文字：普通标准误：`{naive_se:.4f}`
print(f"  Naive SE:    {naive_se:.4f}")
print(f"  HAC SE:      {hac_result['hac_se']:.4f}")
# 显示文字：膨胀倍数：`{hac_result['hac_se'] / naive_se:.2f}` 倍
print(f"  Inflation:   {hac_result['hac_se'] / naive_se:.2f}x")

print("\nt-Statistics:")
# 显示文字：普通 t 值：`{naive_t:.2f}`
print(f"  Naive t:     {naive_t:.2f}")
# 显示文字：HAC 调整的 t 值：`{hac_result['t_stat']:.2f}`
print(f"  HAC t:       {hac_result['t_stat']:.2f}")

print("\np-Values:")
# 显示文字：普通 p 值：`{2 * stats.t.sf(abs(naive_t), len(ic_series) - 1):.4f}`
print(f"  Naive p:     {2 * stats.t.sf(abs(naive_t), len(ic_series) - 1):.4f}")
# 显示文字：HAC 调整的 p 值：`{hac_result['p_value']:.4f}`
print(f"  HAC p:       {hac_result['p_value']:.4f}")

# 显著性结论
alpha = 0.05
naive_sig = "Yes" if abs(naive_t) > stats.t.ppf(1 - alpha / 2, len(ic_series) - 1) else "No"
hac_sig = "Yes" if hac_result["p_value"] < alpha else "No"

# 显示文字：在 α=0.05 水平下显著吗？
print("\nSignificant at α=0.05?")
print(f"  Naive:       {naive_sig}")
print(f"  HAC:         {hac_sig}")

if naive_sig == "Yes" and hac_sig == "No":
    # 显示文字：警告：普通检验显示显著，HAC 调整之后不再显著！
    print("\n  WARNING: Naive test finds significance that HAC adjustment removes!")

# %% [markdown]
# <a id="effective-sample-size"></a>
#
# ### 有效样本量
#
# HAC 标准误的膨胀倍数体现自相关将有效样本量缩减了多少：
#
# $$T_{eff} = T \times \left(\frac{\sigma_{naive}}{\sigma_{HAC}}\right)^2$$

# %%
# 计算有效样本量
inflation_factor = hac_result["hac_se"] / naive_se
effective_n = len(ic_series) / (inflation_factor**2)

# 显示文字：=== 有效样本量 ===
print("=== Effective Sample Size ===\n")
# 显示文字：实际观测数：`{len(ic_series)}`
print(f"Actual observations: {len(ic_series)}")
# 显示文字：HAC 膨胀倍数：`{inflation_factor:.2f}` 倍
print(f"HAC inflation factor: {inflation_factor:.2f}x")
# 显示文字：有效样本量：`{effective_n:.0f}`
print(f"Effective sample size: {effective_n:.0f}")
# 显示文字：效率损失：`{(1 - effective_n / len(ic_series)) * 100:.0f}`%
print(f"Efficiency loss: {(1 - effective_n / len(ic_series)) * 100:.0f}%")

# %% [markdown]
# <a id="block-bootstrap-for-robust-ci"></a>
#
# ## 用分块自助法构造稳健置信区间
#
# IC 序列存在自相关时，**独立同分布自助法无效**。这里采用**分块自助法**，每次重抽一段连续观测，从而保留依赖结构。
#
# 常见方法有两种：
# 1. **移动块自助法（MBB）**：固定块长。
# 2. **平稳自助法**：块长随机，服从几何分布。
#
# 这里用 `arch` 库的 `StationaryBootstrap` 做稳健推断。


# %%
# 实现分块自助法
def block_bootstrap_ic_ci(
    ic_series: np.ndarray,
    n_bootstrap: int = 1000,
    block_length: int = 21,
    alpha: float = 0.05,
    random_state: int = 42,
) -> dict:
    # 中文说明
    # 计算平均 IC 的分块自助置信区间。
    #
    # 使用 `arch.bootstrap` 的 Politis–Romano 平稳自助法。随机块长取自几何分布，期望长度等于 block_length。
    #
    # 参数
    # ----------
    # ic_series : array
    #     IC 值的时间序列。
    # n_bootstrap : int
    #     自助抽样的重复次数。
    # block_length : int
    #     期望块长，即几何分布的均值。
    # alpha : float
    #     显著性水平，默认为 0.05，对应 95% 置信区间。
    # random_state : int
    #     随机种子，用于复现。
    #
    # 返回
    # -------
    # 包含均值、置信区间上下界和自助分布的字典。
    """
    Compute block bootstrap confidence interval for mean IC.

    Uses the Politis-Romano stationary bootstrap from `arch.bootstrap`:
    random block lengths drawn from a geometric distribution with
    expected length equal to ``block_length``.

    Parameters
    ----------
    ic_series : array
        Time series of IC values
    n_bootstrap : int
        Number of bootstrap replications
    block_length : int
        Expected block length (mean of the geometric distribution)
    alpha : float
        Significance level (default 0.05 for 95% CI)
    random_state : int
        Random seed for reproducibility

    Returns
    -------
    dict with mean, CI bounds, and bootstrap distribution
    """
    ic_series = np.array(ic_series)

    bs = StationaryBootstrap(block_length, ic_series, seed=random_state)
    bootstrap_means = np.array([np.mean(data[0][0]) for data in bs.bootstrap(n_bootstrap)])

    # 百分位数置信区间
    ci_lower = np.percentile(bootstrap_means, 100 * alpha / 2)
    ci_upper = np.percentile(bootstrap_means, 100 * (1 - alpha / 2))

    return {
        "mean": np.mean(ic_series),
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "bootstrap_std": np.std(bootstrap_means),
        "bootstrap_means": bootstrap_means,
        "method": "Stationary Bootstrap",
        "block_length": block_length,
    }


# %%
# 运行分块自助法
n_boot = N_BOOT
block_result = block_bootstrap_ic_ci(
    ic_series, n_bootstrap=n_boot, block_length=LABEL_HORIZON, random_state=SEED
)

# 与 HAC 置信区间比较
hac_ci_lower = hac_result["mean_ic"] - 1.96 * hac_result["hac_se"]
hac_ci_upper = hac_result["mean_ic"] + 1.96 * hac_result["hac_se"]

# 显示文字：=== 分块自助法与 HAC 置信区间 ===
print("=== Block Bootstrap vs HAC Confidence Intervals ===\n")
# 显示文字：方法：`{block_result['method']}`（块长 = `{block_result['block_length']}`）
print(f"Method: {block_result['method']} (block length={block_result['block_length']})")
# 显示文字：自助抽样重复次数：`{n_boot}`
print(f"Bootstrap replications: {n_boot}")
# 显示文字：平均 IC：`{block_result['mean']:.4f}`
print(f"\nMean IC: {block_result['mean']:.4f}")
# 显示文字：95% 置信区间：
print("\n95% Confidence Intervals:")
# 显示文字：分块自助法：[`{block_result['ci_lower']:.4f}`，`{block_result['ci_upper']:.4f}`]
print(f"  Block Bootstrap: [{block_result['ci_lower']:.4f}, {block_result['ci_upper']:.4f}]")
# 显示文字：HAC（Newey–West）置信区间：[`{hac_ci_lower:.4f}`，`{hac_ci_upper:.4f}`]
print(f"  HAC (Newey-West): [{hac_ci_lower:.4f}, {hac_ci_upper:.4f}]")
# 显示文字：标准误：
print("\nStandard Errors:")
# 显示文字：分块自助法：`{block_result['bootstrap_std']:.4f}`
print(f"  Block Bootstrap: {block_result['bootstrap_std']:.4f}")
print(f"  HAC:             {hac_result['hac_se']:.4f}")

# 置信区间是否包含零？
ci_includes_zero = block_result["ci_lower"] <= 0 <= block_result["ci_upper"]
# 显示文字：分块自助法置信区间包含零：`{('Yes' if ci_includes_zero else 'No')}`
print(f"\nBlock Bootstrap CI includes zero: {'Yes' if ci_includes_zero else 'No'}")

# %% [markdown]
# <a id="library-vs-manual-bootstrap-when-to-use-each"></a>
#
# ### 库实现与手写自助法分别适用于何时
#
# `ml4t-diagnostic` 库的 `stationary_bootstrap_ic()` 用于**横截面**自助抽样。输入单个日期的预测与收益数组，按资产成对重新采样，再计算 Spearman IC。需要估计单个横截面 IC 的置信区间时，这种方法很有用。
#
# 要对 IC 序列本身作**时间序列**推断，例如问“多个日期的平均 IC 是否显著异于零”，合适的工具是上面的分块自助法，它能够保留时间依赖。
#
# ```python
# # Cross-sectional bootstrap (library) - CI for one date's IC
# from ml4t.diagnostic.evaluation.stats.hac_standard_errors import stationary_bootstrap_ic
# result = stationary_bootstrap_ic(signals_t, returns_t, n_samples=1000)
#
# # Time-series bootstrap (manual) - CI for mean IC across dates
# block_bootstrap_ic_ci(ic_series, n_bootstrap=2000, block_length=21)
# ```
#
# <!-- ml4t-zh-fence:6c2fc17a630d5043 -->
# **代码注释（中文对照）**
#
# - 第 1 行：横截面自助法（库实现）：估计单日 IC 的置信区间
# - 第 5 行：时间序列自助法（手写实现）：估计跨日期平均 IC 的置信区间
# <!-- /ml4t-zh-fence -->
#
# 本篇始终采用手写的分块自助法，因为要检验的是*跨时间平均的* IC 是否显著为正。

# %%
# 显示文字：=== 分块自助法汇总（推荐用于 IC 时间序列）===
print("=== Block Bootstrap Summary (recommended for IC time series) ===\n")
print(f"  IC: {block_result['mean']:.4f}")
# 显示文字：自助法标准误：`{block_result['bootstrap_std']:.4f}`
print(f"  Bootstrap SE: {block_result['bootstrap_std']:.4f}")
print(f"  95% CI: [{block_result['ci_lower']:.4f}, {block_result['ci_upper']:.4f}]")
print(f"  HAC CI: [{hac_ci_lower:.4f}, {hac_ci_upper:.4f}]")

# %%
# 绘制自助分布
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["Bootstrap distribution of mean IC", "95% CI: block bootstrap vs HAC"],
)

# 自助分布
fig.add_trace(
    go.Histogram(
        x=block_result["bootstrap_means"],
        nbinsx=50,
        name="Bootstrap means",
        marker_color=COLORS["blue"],
        opacity=0.7,
    ),
    row=1,
    col=1,
)

# 标注置信区间
fig.add_vline(
    x=block_result["ci_lower"],
    line_dash="dash",
    line_color=COLORS["negative"],
    annotation_text="2.5%",
    row=1,
    col=1,
)
fig.add_vline(
    x=block_result["ci_upper"],
    line_dash="dash",
    line_color=COLORS["negative"],
    annotation_text="97.5%",
    row=1,
    col=1,
)
fig.add_vline(
    x=0, line_dash="dot", line_color=COLORS["neutral"], annotation_text="Null", row=1, col=1
)

# 置信区间比较
methods = ["Block Bootstrap", "HAC"]
ci_lowers = [block_result["ci_lower"], hac_ci_lower]
ci_uppers = [block_result["ci_upper"], hac_ci_upper]
means = [block_result["mean"], hac_result["mean_ic"]]

for i, method in enumerate(methods):
    # 以误差棒显示置信区间
    fig.add_trace(
        go.Scatter(
            x=[method],
            y=[means[i]],
            error_y=dict(
                type="data",
                symmetric=False,
                array=[ci_uppers[i] - means[i]],
                arrayminus=[means[i] - ci_lowers[i]],
            ),
            mode="markers",
            marker=dict(size=12, color=[COLORS["blue"], COLORS["amber"]][i]),
            name=method,
        ),
        row=1,
        col=2,
    )

fig.add_hline(y=0, line_dash="dot", line_color=COLORS["neutral"], row=1, col=2)

# 显示文字：平均 IC：分块自助分布与两种区间估计
fig.update_layout(
    title="Mean IC: block-bootstrap distribution and the two interval estimates",
    height=400,
    template="ml4t",
    showlegend=False,
)
# 显示文字：平均 IC
fig.update_xaxes(title_text="Mean IC", row=1, col=1)
# 显示文字：频数
fig.update_yaxes(title_text="Frequency", row=1, col=1)
fig.update_yaxes(title_text="Mean IC", row=1, col=2)

# 显示文字：两幅子图。左图为平均 IC 的分块自助分布直方图，呈以零为中心的对称钟形，延伸到约正负 0.045。红色虚线标出第 2.5 和 97.5 百分位；零假设的点线恰位于众数。右图将两种区间估计并排画成带误差棒的点，藏青色代表分块自助法，琥珀色代表 HAC。两个点估计都在零值点线上，两区间均跨过零，上下延伸幅度相近，两种方法从图上难以区分。
show_plotly_with_alt(
    fig,
    alt=(
        "Two panels. The left panel is a histogram of the block-bootstrap distribution of "
        "the mean IC, a symmetric bell centred on zero and running out to roughly plus and "
        "minus 0.045, with dashed red lines marking the 2.5th and 97.5th percentiles and a "
        "dotted line at the null, which falls on the mode. "
        "The right panel plots the two interval estimates side by side as a point with "
        "error bars: the block bootstrap in navy and HAC in amber. Both point estimates "
        "sit on the dotted zero line and both intervals span it, reaching roughly the "
        "same distance above and below, so the two methods are hard to tell apart."
    ),
)

# %% [markdown]
# 两组区间非常接近，几乎可以重叠，符合带宽一节的预期：HAC 的截断滞后阶数一旦配合标签期限，就与按相同长度分块的自助法吻合。两者的结论也相同：区间都包含零，所以在当前样本量下，无论用哪种考虑依赖的推断方法，平均 IC 都不能与无预测能力的零值区分。

# %% [markdown]
# <a id="practical-vs-statistical-significance"></a>
#
# ## 实际意义与统计显著性
#
# IC 时间序列均值是否具有统计显著性，与信号在经济上是否可交易，是两个不同的问题。
#
# 不存在一个固定的 IC 量级，超过它就一定可以检出。可检出性取决于标准误，本篇已经针对这个样本量、这条序列及这个标签期限估计了适用的 HAC 标准误。下面直接使用这个估计值，不套经验表：先报告在给定置信水平下能够与零区分的最小平均 IC，再用同一检验考察一系列候选值。
#
# 扣费后的净盈亏需另算，`05_signal_evaluation` 的盈亏平衡分析以及第 16 至 18 章的案例成本模型会处理这一问题。即使一个因子通过了以下检验，也仍可能亏钱。

# %% tags=["results"]
IC_CANDIDATES = (0.01, 0.02, 0.03, 0.05, 0.10)
CONFIDENCE = 0.95

z_crit = stats.norm.ppf(0.5 + CONFIDENCE / 2)
hac_se = hac_result["hac_se"]
min_detectable_ic = z_crit * hac_se

# 显示文字：样本：`{len(ic_series):,}` 个逐日 IC 值，标签期限 `{LABEL_HORIZON}`
print(f"Sample: {len(ic_series):,} daily IC values, label horizon {LABEL_HORIZON}")
# 显示文字：HAC 标准误：`{hac_se:.4f}`（截断滞后阶数 `{hac_result['effective_lags']}`）
print(f"HAC standard error: {hac_se:.4f}  (lag truncation {hac_result['effective_lags']})")
# 显示文字：在 `{CONFIDENCE:.0%}` 置信水平下可与零区分的最小 |平均 IC|：`{min_detectable_ic:.4f}`
print(f"Smallest |mean IC| separable from zero at {CONFIDENCE:.0%}: {min_detectable_ic:.4f}")
print()
print(f"{'candidate IC':>13}{'t vs 0':>9}{'separable':>11}")
print("-" * 33)
for candidate in IC_CANDIDATES:
    t_stat = candidate / hac_se
    print(f"{candidate:>13.2f}{t_stat:>9.2f}{'yes' if t_stat > z_crit else 'no':>11}")
print()
# 显示文字：本序列实际观测到的平均 IC：`{hac_result['mean_ic']:.4f}`（t=`{hac_result['t_stat']:.2f}`）
print(f"This series' observed mean IC: {hac_result['mean_ic']:.4f} (t={hac_result['t_stat']:.2f})")

# %%
# 实际意义分析
# 显示文字：=== 实际意义分析 ===
print("=== Practical Significance Analysis ===\n")

observed_ic = np.mean(ic_series)
# 显示文字：观测 IC：`{observed_ic:.4f}`
print(f"Observed IC: {observed_ic:.4f}")
# 显示文字：HAC t 统计量：`{hac_result['t_stat']:.2f}`
print(f"HAC t-stat: {hac_result['t_stat']:.2f}")
# 显示文字：HAC p 值：`{hac_result['p_value']:.4f}`
print(f"HAC p-value: {hac_result['p_value']:.4f}")

# 扣除成本后的解读。简化模型：净 IC ≈ IC - cost_factor × turnover。假定每月换手率约 50%，往返成本 10bps。
turnover_assumption = 0.5  # 月换手率 50%
cost_per_trade = 0.001  # 10bps，即 10 个基点
cost_impact = turnover_assumption * cost_per_trade * 12  # 年化

# 显示文字：成本假设：
print("\nCost assumptions:")
# 显示文字：月换手率：`{turnover_assumption:.0%}`
print(f"  Monthly turnover: {turnover_assumption:.0%}")
# 显示文字：往返成本：`{cost_per_trade * 10000:.0f}` 基点
print(f"  Round-trip cost: {cost_per_trade * 10000:.0f} bps")
# 显示文字：年度成本拖累：`{cost_impact:.2%}`
print(f"  Annual cost drag: {cost_impact:.2%}")

# 粗略估算 IR：IR ≈ IC × √(252) × 某个乘数。这是简化的 Grinold 近似。
ir_approx = observed_ic * np.sqrt(252)
# 显示文字：Grinold IR 近似值（未扣费）：`{ir_approx:.2f}`
print(f"\nGrinold IR approximation (raw): {ir_approx:.2f}")
# 显示文字：（这是原始的扣费前上界，净 IR 取决于换手率与成本；
print("  (This is a raw, pre-cost upper bound - net IR depends on turnover and costs;")
# 显示文字：`05_signal_evaluation` 的盈亏平衡成本分析用于判断可行性。）
print("   the break-even cost analysis in `05_signal_evaluation` evaluates feasibility.)")

# %% [markdown]
# <a id="track-record-planning"></a>
#
# ## 规划所需的观测记录
#
# 要有把握地估计 IC，需要多少观测？
#
# 根据经 HAC 调整的有效样本量：
#
# $$T_{required} = \left(\frac{z_{\alpha/2} \times \sigma_{IC}}{IC_{target}}\right)^2 \times \text{HAC inflation}^2$$


# %%
def min_track_record_ic(
    target_ic: float,
    ic_std: float,
    confidence: float = 0.95,
    hac_inflation: float = 1.5,
) -> int:
    # 中文说明
    # 计算在给定置信水平上确认 IC 所需的最短记录。
    #
    # 使用经 HAC 调整的有效样本量。
    #
    # 参数
    # ----------
    # target_ic : float
    #     希望检出的最小 IC。
    # ic_std : float
    #     IC 序列的标准差。
    # confidence : float
    #     要求的置信水平。
    # hac_inflation : float
    #     HAC 标准误膨胀因子，根据手头 IC 序列实际计算 hac_se / naive_se，而非预先假定。
    #
    # 返回
    # -------
    # int：所需的最少实际观测期数，不是有效期数。
    """
    Minimum track record to confirm IC with given confidence.

    Uses HAC-adjusted effective sample size.

    Parameters
    ----------
    target_ic : float
        Minimum IC we want to detect
    ic_std : float
        Standard deviation of IC series
    confidence : float
        Required confidence level
    hac_inflation : float
        HAC SE inflation factor, measured as ``hac_se / naive_se`` on the
        IC series in hand rather than assumed

    Returns
    -------
    int : minimum periods needed (actual, not effective)
    """
    z = stats.norm.ppf((1 + confidence) / 2)

    # 未作 HAC 调整的基本公式
    base_n = (z * ic_std / target_ic) ** 2

    # 按自相关进行调整
    actual_n = base_n * (hac_inflation**2)

    return int(np.ceil(actual_n))


# %%
# 所需观测记录长度
ic_std_observed = np.std(ic_series)
hac_inflation = hac_result["hac_se"] / naive_se

# 显示文字：=== 检出 IC 所需的最短观测记录 ===
print("=== Minimum Track Record for IC Detection ===\n")
# 显示文字：观测 IC 的标准差：`{ic_std_observed:.4f}`
print(f"Observed IC std: {ic_std_observed:.4f}")
# 显示文字：HAC 膨胀倍数：`{hac_inflation:.2f}` 倍
print(f"HAC inflation factor: {hac_inflation:.2f}x")
print()

target_ics = [0.01, 0.02, 0.03, 0.05]
track_record_rows = []
for target in target_ics:
    min_90 = min_track_record_ic(target, ic_std_observed, 0.90, hac_inflation)
    min_95 = min_track_record_ic(target, ic_std_observed, 0.95, hac_inflation)
    min_99 = min_track_record_ic(target, ic_std_observed, 0.99, hac_inflation)
    track_record_rows.append(
        {
            "target_ic": target,
            "days_90pct": min_90,
            "years_90pct": round(min_90 / 252, 1),
            "days_95pct": min_95,
            "years_95pct": round(min_95 / 252, 1),
            "days_99pct": min_99,
            "years_99pct": round(min_99 / 252, 1),
        }
    )

track_record_df = pl.DataFrame(track_record_rows)
# 显示文字：各置信水平下需要的横截面 IC 观测天数：
print("Days of cross-sectional IC observations needed at each confidence level:")
display(track_record_df)

# %% [markdown]
# <a id="interpretation"></a>
#
# ### 解读
#
# 需要相当长的记录，原因如下：
#
# 1. **IC 的噪声大**：逐日横截面 IC 的方差较高。
# 2. **自相关减少有效样本量**：前瞻收益重叠使标准误膨胀，倍数见上面输出。
# 3. **效应小需要大样本**：前面给出的可与零区分的最小平均 IC，是该序列的检出门槛。它随样本和依赖结构改变，没有固定不变的经验值。
#
# **含义**：若仅凭一两年的数据就宣称因子“有预测力”，应审慎看待。应使用该因子自身的标准误考察它，不能直接照搬表格中的阈值。上方单元已用本序列演示这个步骤。

# %% [markdown]
# <a id="ic-inference-report"></a>
#
# ## IC 推断报告
#
# 导出结构化报告供下游使用。

# %%
# 生成 IC 推断报告
inference_report = {
    "signal_name": f"momentum_{LABEL_HORIZON}d",
    "n_observations": len(ic_series),
    "mean_ic": round(float(np.mean(ic_series)), 4),
    "ic_std": round(float(np.std(ic_series)), 4),
    "inference": {
        "naive": {
            "se": round(float(naive_se), 4),
            "t_stat": round(float(naive_t), 2),
            "p_value": round(float(2 * stats.t.sf(abs(naive_t), len(ic_series) - 1)), 4),
        },
        "hac": {
            "se": round(float(hac_result["hac_se"]), 4),
            "t_stat": round(float(hac_result["t_stat"]), 2),
            "p_value": round(float(hac_result["p_value"]), 4),
            "inflation_factor": round(float(hac_inflation), 2),
        },
        "block_bootstrap": {
            "method": block_result["method"],
            "block_length": block_result["block_length"],
            "n_replications": n_boot,
            "se": round(float(block_result["bootstrap_std"]), 4),
            "ci_95_lower": round(float(block_result["ci_lower"]), 4),
            "ci_95_upper": round(float(block_result["ci_upper"]), 4),
        },
    },
    "effective_sample_size": round(float(effective_n), 0),
    "ci_includes_zero": bool(ci_includes_zero),
    "autocorrelation_lags_significant": int(n_significant_lags),
}

# 显示文字：=== IC 推断报告 ===
print("=== IC Inference Report ===\n")
print(json.dumps(inference_report, indent=2))

# %% [markdown]
# <a id="summary"></a>
#
# ## 小结
#
# <a id="key-concepts"></a>
#
# ### 核心概念
#
# | 概念 | 含义 |
# |---------|-------------|
# | **HAC 标准误** | 用 Newey–West 方法估计平均 IC 的标准误，计入 IC 序列的自相关 |
# | **分块自助法** | 通过按块重采样保留依赖结构 |
# | **有效样本量 N** | 计入自相关后，样本实际包含的信息量所对应的观测数 |
# | **观测记录** | 检出给定 IC 所需的最少观测数 |
#
# <a id="best-practices"></a>
#
# ### 实践做法
#
# 1. **始终使用经 HAC 调整的 t 统计量**，普通 t 统计量会高估显著性。
# 2. **报告分块自助置信区间**，该方法不依赖特定分布假设且较稳健。
# 3. **考虑实际意义**，IC 带来的优势必须足以覆盖成本拖累。
# 4. **规划足够长的观测记录**，1–2 年的数据通常不足以检出较小的 IC。
# 5. **检查有效样本量**，它可能远小于实际观测数。
#
# <a id="api-reference"></a>
#
# ### API 参考
#
# ```python
# from ml4t.diagnostic.metrics import compute_ic_hac_stats
#
# # HAC-adjusted statistics
# hac = compute_ic_hac_stats(ic_series, label_horizon=21)
# print(f"HAC t-stat: {hac['t_stat']:.2f}")
# print(f"HAC p-value: {hac['p_value']:.4f}")
#
# # Block bootstrap (requires arch library)
# from arch.bootstrap import StationaryBootstrap
# bs = StationaryBootstrap(21, ic_series)  # 21-day blocks
# ci = bs.conf_int(np.mean, 1000, method='percentile')
# ```
#
# <!-- ml4t-zh-fence:847d3fa4fc4be16f -->
# **代码注释（中文对照）**
#
# - 第 3 行：经 HAC 调整的统计量
# - 第 8 行：分块自助抽样（需要 arch 库）
# - 第 10 行：以 21 天为块长
# <!-- /ml4t-zh-fence -->
#
# <a id="next-notebooks"></a>
#
# ### 后续笔记本
#
# - [`07_multiple_testing`](07_multiple_testing.ipynb)：评估多个因子时控制错误发现率。
# - [`08_causal_sanity_checks`](08_causal_sanity_checks.ipynb)：因果证伪检验。
