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

# %% [markdown] tags=[]
# <a id="multiple-testing-and-selection-bias"></a>
#
# # 多重检验与选择偏差
#
# **Docker 镜像**：`ml4t`
#
# **第 7 章：定义学习任务**
# **对应小节**：7.4 记录搜索范围与多重检验
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本篇讨论**因子动物园问题**：同时测试很多信号时，即使每次推断方法都正确，经筛选后“最佳”信号的表现仍会因选择偏差而被夸大。下面介绍错误发现率（FDR）控制及考虑候选集合复杂度的校正。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 理解选择最高 IC 为何高估真实水平。
# 2. 使用 Benjamini–Hochberg 方法控制 FDR。
# 3. 对相关因子使用 Rademacher 复杂度（RAS）调整。
# 4. 建立可操作流程：HAC p 值 → BH 校正 → 显著发现。
#
# <a id="the-factor-zoo-problem"></a>
#
# ## 因子动物园问题
#
# Harvey、Liu 和 Zhu（2016）统计，到 2015 年学术文献中已发表数百个因子。按常规显著性水平检验这么多候选，即使没有一个真正有效，出现两位数的错误发现也是*预期结果*。计算方法就是候选数乘以显著性水平，后文将按本篇参数打印数值。
#
# 因此他们建议在认定一个新因子时，大幅提高 t 统计量门槛。所提阈值将在下方 **Harvey 等人（2016）的阈值**一节打印。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - `06_ic_inference` 对每个因子作 HAC 推断，所得 p 值将用于本篇的 BH、Holm 和 Rademacher 校正。
# - 了解族错误率（FWER）、错误发现率（FDR）及经过筛选后夏普比率的分布。

# %% tags=[]
# 中文说明
# 多重检验：用 Bonferroni、FDR 和折减夏普比率校正评估策略。
"""Multiple Testing - Bonferroni, FDR, and deflated Sharpe corrections for strategy evaluation."""

from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from ml4t.diagnostic.evaluation.stats import (
    benjamini_hochberg_fdr,
    compute_min_trl,
    compute_pbo,
    deflated_sharpe_ratio,
    holm_bonferroni,
    min_trl_fwer,
    multiple_testing_summary,
    rademacher_complexity,
    ras_ic_adjustment,
)
from ml4t.diagnostic.metrics import compute_ic_hac_stats, pooled_ic
from plotly.subplots import make_subplots
from scipy import stats

from data import load_etfs
from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import (  # 导入 utils.style 会启用 ml4t 的 Plotly 模板
    COLORS,
    show_plotly_with_alt,
)

# %% tags=["parameters"]
SEED = 42
# 根据章节目录而非当前工作目录解析路径。执行器会将 cwd 设为章节目录，若按仓库相对路径写死，会将出版图数据多写进一级目录，使图书制图流程仍然从预期路径读取旧版本。
OUTPUT_DIR = get_chapter_dir(7) / "output"
N_FACTORS = 100
N_PERIODS = 252
N_ASSETS = 50
N_FIGURE_SIMS = 200
N_RAD_SIMS = 5000
N_FACTORS_ZOO = 300
N_TRUE_ZOO = 15
N_PERIODS_ZOO = 1260
N_ASSETS_ZOO = 100
ETF_START_DATE = "2010-01-01"
ETF_LABEL_HORIZON = 5  # 同时决定前瞻收益期限及对应 HAC 的滞后截断
# 合成面板每一期都独立抽取，因此标签不重叠。显式声明单期期限表达了这个前提，无需让库猜测。
NON_OVERLAPPING = 1
N_RAD_ETF = 5000
N_STRATEGIES_DSR = 50
N_DAYS_DSR = 756
N_STRAT_PBO = 20
N_COMBOS_PBO = 50

# %% tags=[]
set_global_seeds(SEED)


# %% [markdown] tags=[]
# <a id="the-selection-bias-problem"></a>
#
# ## 选择偏差问题
#
# 检验 N 个因子并保留得分最高的一个时：
# - **观测 IC**：max(IC₁, IC₂, ..., ICₙ)
# - **真实 IC**：通常低得多
#
# 在所有因子均为噪声的原假设下，最大值的期望近似为：
#
# $$E[\max IC] \approx \sqrt{2 \ln N} \times \sigma_{IC}$$
#
# 这就是纯凭偶然筛出的最高 IC 的期望值，也就是这里的选择偏差。

# %% tags=[]
# 用合成因子模拟选择偏差问题
rng = np.random.default_rng(42)

n_factors = N_FACTORS
n_periods = N_PERIODS
n_assets = N_ASSETS

# 生成因子：全部为噪声，均无真正的预测能力
factor_signals = rng.standard_normal((n_periods, n_assets, n_factors))
forward_returns = rng.standard_normal((n_periods, n_assets)) * 0.02

# 为每个因子计算 IC
observed_ics = []
ic_series_all = []

for f in range(n_factors):
    ics = []
    for t in range(n_periods):
        ic = pooled_ic(factor_signals[t, :, f], forward_returns[t, :], method="spearman")
        ics.append(ic)

    ic_series_all.append(ics)
    observed_ics.append(np.mean(ics))

observed_ics = np.array(observed_ics)
ic_series_all = np.array(ic_series_all)

# %% tags=[]
# 按 IC 排出的“最佳”因子
best_idx = np.argmax(observed_ics)
best_ic = observed_ics[best_idx]

# 原假设下最大值的期望：sqrt(2 * ln(N)) * std(IC)。注意此处以观测 IC 的标准差估计 sigma_IC。
ic_std = np.std(observed_ics)
expected_max_null = np.sqrt(2 * np.log(n_factors)) * ic_std

print(
    pl.DataFrame(
        {
            "metric": [
                "Factors tested",
                "Sample (days)",
                "True IC",
                "IC mean",
                "IC std",
                "IC max (selected)",
                "IC min",
                "E[max] under null",
            ],
            "value": [
                f"{n_factors}",
                f"{n_periods}",
                "0.0000",
                f"{np.mean(observed_ics):.4f}",
                f"{ic_std:.4f}",
                f"{best_ic:.4f}",
                f"{np.min(observed_ics):.4f}",
                f"{expected_max_null:.4f}",
            ],
        }
    )
)

# %% tags=[]
# 绘制选择偏差
fig = go.Figure()

fig.add_trace(
    go.Histogram(
        x=observed_ics,
        nbinsx=25,
        name="Factor ICs",
        marker_color=COLORS["blue"],
        opacity=0.7,
    )
)

fig.add_vline(
    x=best_ic,
    line_dash="dash",
    line_color=COLORS["amber"],
    annotation_text=f"Selected: {best_ic:.4f}",
)

fig.add_vline(
    x=0,
    line_dash="dot",
    line_color=COLORS["neutral"],
    annotation_text="True IC = 0",
)

# 显示文字：`{N_FACTORS}` 个纯噪声因子的平均 IC，标出筛选出的因子
# 显示文字：平均 IC
fig.update_layout(
    title=f"Mean IC of {N_FACTORS} pure-noise factors, with the selected one marked",
    xaxis_title="Mean IC",
    yaxis_title="Count",
    height=350,
)

# 显示文字：直方图显示一百个完全由噪声构造的因子的平均 IC，各因子真实 IC 全部为零。分布围绕标出真实值的点线近乎对称，大致跨越负 0.02 到正 0.02。琥珀色虚线标出 IC 最高的因子，它处于分布最右端，明显远离分布主体，也远离生成全部样本时的真实值。
show_plotly_with_alt(
    fig,
    alt=(
        "A histogram of the mean IC of a hundred factors built entirely from noise, so "
        "every one of them has a true IC of zero. The distribution is roughly symmetric "
        "about the dotted line marking that true value, spanning about minus 0.02 to plus "
        "0.02. An amber dashed line marks the factor with the highest IC, standing at the "
        "extreme right edge of the distribution, well clear of the bulk and of the true "
        "value the whole sample was drawn from."
    ),
)

# %% [markdown] tags=[]
# 分布以零为中心，因为对这里每个因子来说，零都是真值。标出的线表示从这个分布抽取一百次后的最大值，最大值并不能估计被挑选那项的真实水平。把获选因子的观测 IC 当作其真实 IC 报告，就是选择偏差问题的全部症结：各项都没有量错，报出的数字却仍然错了，因为它没有反映筛选这一步。

# %% [markdown] tags=[]
# <a id="publication-figure-artifact"></a>
#
# ### 供出版图使用的数据文件
#
# 正文的本节插图读取紧凑的 NumPy 数据文件，修改图形格式时无须重跑零假设模拟。

# %% tags=[]


def _vectorized_rank_ic(signals_3d: np.ndarray, returns_2d: np.ndarray) -> np.ndarray:
    sig_ranks = stats.rankdata(signals_3d, axis=1)
    ret_ranks = stats.rankdata(returns_2d, axis=1)
    sig_ranks -= sig_ranks.mean(axis=1, keepdims=True)
    ret_ranks -= ret_ranks.mean(axis=1, keepdims=True)
    numer = (sig_ranks * ret_ranks[:, :, np.newaxis]).sum(axis=1)
    denom_sig = np.sqrt((sig_ranks**2).sum(axis=1))
    denom_ret = np.sqrt((ret_ranks**2).sum(axis=1, keepdims=True))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num(numer / (denom_sig * denom_ret), nan=0.0).mean(axis=0)


def _vectorized_ic_with_pvals(
    signals_3d: np.ndarray, returns_2d: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    sig_ranks = stats.rankdata(signals_3d, axis=1)
    ret_ranks = stats.rankdata(returns_2d, axis=1)
    sig_ranks -= sig_ranks.mean(axis=1, keepdims=True)
    ret_ranks -= ret_ranks.mean(axis=1, keepdims=True)
    numer = (sig_ranks * ret_ranks[:, :, np.newaxis]).sum(axis=1)
    denom_sig = np.sqrt((sig_ranks**2).sum(axis=1))
    denom_ret = np.sqrt((ret_ranks**2).sum(axis=1, keepdims=True))
    with np.errstate(divide="ignore", invalid="ignore"):
        ics = np.nan_to_num(numer / (denom_sig * denom_ret), nan=0.0)
    mean_ics = ics.mean(axis=0)
    se_ics = ics.std(axis=0) / np.sqrt(ics.shape[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stats = np.nan_to_num(mean_ics / se_ics, nan=0.0)
    p_values_figure = 2 * stats.norm.sf(np.abs(t_stats))
    return mean_ics, p_values_figure


def write_figure_7_6_artifact() -> Path:
    figure_rng = np.random.default_rng(SEED)
    figure_signals = figure_rng.standard_normal((N_PERIODS, N_ASSETS, N_FACTORS))
    figure_returns = figure_rng.standard_normal((N_PERIODS, N_ASSETS)) * 0.02
    figure_observed_ics = _vectorized_rank_ic(figure_signals, figure_returns)
    figure_best_ic = np.max(figure_observed_ics)
    figure_expected_max = np.sqrt(2 * np.log(N_FACTORS)) * np.std(figure_observed_ics)

    best_ics = np.empty(N_FIGURE_SIMS)
    n_naive_reject = np.empty(N_FIGURE_SIMS, dtype=int)
    n_bh_reject = np.empty(N_FIGURE_SIMS, dtype=int)
    bh_threshold = np.arange(1, N_FACTORS + 1) / N_FACTORS * 0.05

    for sim in range(N_FIGURE_SIMS):
        sim_signals = figure_rng.standard_normal((N_PERIODS, N_ASSETS, N_FACTORS))
        sim_returns = figure_rng.standard_normal((N_PERIODS, N_ASSETS)) * 0.02
        sim_ics, sim_pvals = _vectorized_ic_with_pvals(sim_signals, sim_returns)
        best_ics[sim] = np.max(sim_ics)
        n_naive_reject[sim] = int(np.sum(sim_pvals < 0.05))
        sorted_p = np.sort(sim_pvals)
        reject_idx = np.where(sorted_p <= bh_threshold)[0]
        n_bh_reject[sim] = int(reject_idx[-1] + 1) if len(reject_idx) else 0

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    artifact = OUTPUT_DIR / "figure_7_6_multiple_testing.npz"
    np.savez(
        artifact,
        observed_ics=figure_observed_ics,
        best_ic=figure_best_ic,
        expected_max=figure_expected_max,
        best_ics=best_ics,
        n_naive_reject=n_naive_reject,
        n_bh_reject=n_bh_reject,
        n_factors=N_FACTORS,
        n_sims=N_FIGURE_SIMS,
    )
    return artifact


figure_7_6_artifact = write_figure_7_6_artifact()
# 显示文字：已写入出版图数据文件：`{figure_7_6_artifact}`
print(f"Wrote publication figure artifact: {figure_7_6_artifact}")

# %% [markdown] tags=[]
# <a id="benjamini-hochberg-fdr-control"></a>
#
# ## 用 Benjamini–Hochberg 方法控制 FDR
#
# **错误发现率（FDR）**控制被拒绝的原假设中，错误发现所占比例的期望：
#
# $$FDR = E\left[\frac{\text{False Positives}}{\text{All Discoveries}}\right]$$
#
# BH 步骤：
# 1. 将 p 值排序：p₍₁₎ ≤ p₍₂₎ ≤ ... ≤ p₍ₙ₎。
# 2. 找出满足 p₍ₖ₎ ≤ (k/n) × α 的最大 k。
# 3. 拒绝第 1、2、……、k 个原假设。

# %% [markdown] tags=[]
# 这里的 p 值已做 HAC 调整。后续校正将输入的 p 值视为既定数值，若输入普通 p 值，`06_ic_inference` 所讨论的依赖性问题就会原封不动地进入校正流程。
#
# 对合成面板的每次 HAC 调用均传入 `NON_OVERLAPPING`，因为各期是独立抽取的，标签不重叠。这是关于数据本身的判断，值得明确写出：若不传参，库只能根据样本量推断带宽，并警告这种选择可能不够保守。该警告适用于真实的重叠标签，却不适用于这里。后面的 ETF 因子搜索则会传入实际标签期限。

# %% tags=[]
p_values = []
for f in range(n_factors):
    hac_stats = compute_ic_hac_stats(ic_series_all[f], label_horizon=NON_OVERLAPPING)
    p_values.append(hac_stats["p_value"])

p_values = np.array(p_values)

# 应用 Benjamini–Hochberg 校正
bh_result = benjamini_hochberg_fdr(p_values, alpha=0.05, return_details=True)

# 统计发现数
naive_significant = np.sum(p_values < 0.05)
bh_significant = np.sum(bh_result["rejected"])

print(
    pl.DataFrame(
        {
            "method": ["Naive (p < 0.05)", "BH-FDR (alpha=0.05)"],
            "discoveries": [naive_significant, bh_significant],
            "expected_fp": [int(n_factors * 0.05), 0],
        }
    )
)

# %% tags=[]
# 可视化 BH 步骤
fig = make_subplots(rows=1, cols=2, subplot_titles=["P-Value Distribution", "BH Procedure"])

# p 值直方图（原假设成立时应服从均匀分布）
fig.add_trace(
    go.Histogram(
        x=p_values,
        nbinsx=20,
        name="P-values",
        marker_color=COLORS["blue"],
    ),
    row=1,
    col=1,
)

fig.add_vline(x=0.05, line_dash="dash", line_color=COLORS["amber"], row=1, col=1)

# BH 步骤示意图
sorted_idx = np.argsort(p_values)
sorted_p = p_values[sorted_idx]
ranks = np.arange(1, n_factors + 1)
bh_threshold = (ranks / n_factors) * 0.05

fig.add_trace(
    go.Scatter(
        x=ranks,
        y=sorted_p,
        mode="markers",
        name="Sorted p-values",
        marker=dict(size=5, color=COLORS["blue"]),
    ),
    row=1,
    col=2,
)

fig.add_trace(
    go.Scatter(
        x=ranks,
        y=bh_threshold,
        mode="lines",
        name="BH threshold",
        line=dict(dash="dash", color=COLORS["amber"]),
    ),
    row=1,
    col=2,
)

# 显示文字：噪声因子的 p 值与 Benjamini–Hochberg 阈值
fig.update_layout(
    height=350,
    title_text="P-values of the noise factors, and the Benjamini-Hochberg threshold",
)
fig.update_xaxes(title_text="P-value", row=1, col=1)
fig.update_yaxes(title_text="Count", row=1, col=1)
# 显示文字：排名
fig.update_xaxes(title_text="Rank", row=1, col=2)
fig.update_yaxes(title_text="P-value", row=1, col=2)

# 显示文字：两幅子图。左图为一百个噪声因子的 p 值直方图，零到一之间大致平坦，符合真正原假设下的均匀分布；靠近左侧的琥珀色虚线标出显著性水平。右图按排名绘制已排序的 p 值，曲线从接近零升到一；表示 BH 阈值的琥珀色虚线贴近底部，缓慢上升。除最前面几个名次外，排序曲线处处高于阈值线，没有 p 值低到足以宣告发现。
show_plotly_with_alt(
    fig,
    alt=(
        "Two panels. The left panel is a histogram of the p-values across the hundred "
        "noise factors: roughly flat between zero and one, which is what a uniform "
        "distribution under a true null looks like, with a dashed amber line at the "
        "significance level near the left edge. The right panel plots the sorted p-values "
        "against their rank as a rising curve from near zero to one, with the "
        "Benjamini-Hochberg threshold drawn as a dashed amber line rising almost flat "
        "along the bottom. The sorted curve sits above the threshold line everywhere "
        "except at the very lowest ranks, so no p-value is far enough below it to be "
        "declared a discovery."
    ),
)

# %% [markdown] tags=[]
# <a id="holm-bonferroni-fwer-control"></a>
#
# ### 用 Holm–Bonferroni 方法控制族错误率
#
# BH 控制 **FDR**，即被拒绝假设中错误发现比例的期望。Holm–Bonferroni 控制 **FWER**，即*至少出现一个*错误发现的概率。
#
# 如果哪怕一个假阳性也难以接受，例如部署将承担实际资金风险的新策略，就应使用 FWER。

# %% tags=[]
# 对同一组 p 值应用 Holm–Bonferroni 校正
holm_result = holm_bonferroni(p_values, alpha=0.05)
holm_significant = np.sum(holm_result["rejected"])

print(
    pl.DataFrame(
        {
            "method": ["Naive (p < 0.05)", "BH-FDR (alpha=0.05)", "Holm-Bonferroni (alpha=0.05)"],
            "discoveries": [naive_significant, bh_significant, holm_significant],
            "controls": ["Nothing", "FDR", "FWER"],
            "guarantee": [
                "None",
                "E[FP/discoveries] <= alpha",
                "P(any FP) <= alpha",
            ],
        }
    )
)

# %% [markdown] tags=[]
# <a id="rademacher-complexity-ras"></a>
#
# ## Rademacher 复杂度（RAS）
#
# 因子之间相关时，Rademacher 复杂度能提供比假设独立更精细的界限。RAS（Rademacher Anti-Serum）调整考虑了候选假设类的实际复杂度。
#
# 其直觉是：测试同一因子的 100 个变体，筛选风险小于测试 100 个真正独立的因子。

# %% [markdown] tags=[]
# <a id="two-scales-and-why-the-distinction-matters"></a>
#
# ### 两种尺度，为何必须区分
#
# Rademacher 复杂度从逐期表现矩阵估计，**输入矩阵用什么单位，输出就是什么单位**。这里的两个问题需要两种不同尺度，混用会产生不易察觉的错误：
#
# - *这组候选之间的相关程度如何？* 将 $\hat{R}$ 与 Massart 界 $\sqrt{2\log N / T}$ 比较。Massart 给出 $N$ 个**标准化**均值最大值的界，只有在 IC 标准化后比较才有意义。
# - *应该从观测 IC 中扣除多少？* RAS 界 $\theta_N \ge \hat{\theta}_N - 2\hat{R} - 2\kappa\sqrt{\log(2/\delta)/T}$ 要从 IC 中减去 $2\hat{R}$，因此这里的 $\hat{R}$ 必须用 **IC 的原始单位**表示。
#
# 标准化要将每个因子列除以该因子自身**逐期** IC 的标准差，即同一因子的 IC 跨日期的离散程度，不是各因子平均 IC 之间的离散程度。两种量在本例相差一个数量级以上，下方会同时打印出来，以便核对换算。若把标准化尺度的 $\hat{R}$ 直接用于扣减，惩罚会比候选集的任何 IC 都大很多倍。这样的界会拒绝全部因子，数据说什么都一样。

# %% tags=[]
# 分别在两种尺度上计算 Rademacher 复杂度
ic_matrix = ic_series_all.T  # 矩阵形状：(T, N)
ic_matrix_norm = (ic_matrix - np.mean(ic_matrix, axis=0)) / np.std(ic_matrix, axis=0, ddof=1)

n_rad_sims = N_RAD_SIMS
# 标准化尺度：可与 Massart 界比较，用于回答“候选集的相关程度如何”
R_hat_norm = rademacher_complexity(ic_matrix_norm, n_simulations=n_rad_sims, random_state=42)
# IC 的原始单位：下方 RAS 扣减所用的尺度
R_hat = rademacher_complexity(ic_matrix, n_simulations=n_rad_sims, random_state=42)

# Massart 界（独立因子的理论上界）
massart_bound = np.sqrt(2 * np.log(n_factors) / n_periods)

print(
    pl.DataFrame(
        {
            "metric": [
                "R-hat (standardized)",
                "Massart bound",
                "Ratio",
                "R-hat (IC units, used by RAS)",
                "per-period IC std (mean over factors, the divisor)",
                "implied scale: R-hat raw / R-hat standardized",
                "std of the averaged ICs across factors (NOT the divisor)",
            ],
            "value": [
                f"{R_hat_norm:.4f}",
                f"{massart_bound:.4f}",
                f"{R_hat_norm / massart_bound:.1%}",
                f"{R_hat:.6f}",
                f"{np.mean(np.std(ic_matrix, axis=0, ddof=1)):.6f}",
                f"{R_hat / R_hat_norm:.6f}",
                f"{np.std(observed_ics, ddof=1):.6f}",
            ],
        }
    )
)

# %% [markdown] tags=[]
# 比值接近一，说明各因子近乎独立，应施加完整的多重检验惩罚。比值明显小于一，表明候选因子之间存在相关性，因此有效假设数低于名义假设数。
#
# RAS 惩罚按绝对数值扣减，不按比例收缩。先将两倍的 Rademacher 平均值与估计项相加，再从观测 IC 中扣除这个总和，得到下界。下方单元会分别报告这两个惩罚分量及所得下界。显著性按库自身的约定判定：调整后的 IC 大于零即判为显著。

# %% [markdown] tags=[]
# `kappa` 是集中不等式（Hoeffding）项所需的界，约束的是被拿来平均的*逐期* IC 观测，而非已经平均后的 IC。这里容易犯与前一复杂度项相同的单位错误。平均 IC 很小，容易让人顺手给 kappa 一个小值；但逐期 Spearman IC 的取值范围是负一到正一的整个区间。
#
# **正式报告的界使用 Spearman 的完整取值范围。** Hoeffding 需要一个在*看到数据之前*就确定的界。样本中的观测最大值来自同一份用于求界的数据，以它替代预定上界，得到的不会是常数更小却仍保守的界，而是完全失去了有效覆盖率保证；后续的“显著”标记也就没有意义。
#
# 这里还计算了经验最大值，将它并排列出，但**仅供敏感性分析**：假设观测到的范围会继续保持，那么估计项会有多大。不能依据该行宣布显著。之所以展示两行，是因为其差距就是在仅一年数据上要求分布无关界限的真实成本，只列一个数字会遮住它。

# %% tags=[]
KAPPA = 1.0  # Spearman IC 的完整取值范围：不依赖额外假设，可用于推断
kappa_empirical = float(np.max(np.abs(ic_matrix)))  # 仅用于敏感性分析，数值依赖样本

ras = ras_ic_adjustment(
    observed_ic=observed_ics,
    complexity=R_hat,
    n_samples=n_periods,
    delta=0.05,
    kappa=KAPPA,
    return_result=True,
)
ras_sensitivity = ras_ic_adjustment(
    observed_ic=observed_ics,
    complexity=R_hat,
    n_samples=n_periods,
    delta=0.05,
    kappa=kappa_empirical,
    return_result=True,
)
print(
    pl.DataFrame(
        {
            "kappa": [
                f"{KAPPA:.4f}  (Spearman support)",
                f"{kappa_empirical:.4f}  (observed per-period |IC| max)",
            ],
            "role": ["REPORTED bound", "sensitivity only (data-dependent)"],
            "best adjusted IC": [
                f"{np.max(ras.adjusted_values):+.4f}",
                f"{np.max(ras_sensitivity.adjusted_values):+.4f}",
            ],
            "significant": [
                f"{int(np.sum(ras.adjusted_values > 0))}/{n_factors}",
                "not a valid claim",
            ],
        }
    )
)
adjusted_ics = ras.adjusted_values

# 打印两个组成项。哪项占主导取决于 kappa、N 和 T。
n_positive_raw = int(np.sum(observed_ics > 0))

print(
    pl.DataFrame(
        {
            "metric": [
                "Positive IC before RAS",
                "Significant after RAS (adj IC > 0)",
                "Best observed IC",
                "Data-snooping penalty (2 R-hat)",
                "Estimation error",
                "Best adjusted IC (lower bound)",
            ],
            "value": [
                f"{n_positive_raw}/{n_factors}",
                f"{ras.n_significant}/{n_factors}",
                f"{best_ic:.4f}",
                f"{ras.data_snooping_penalty:.4f}",
                f"{ras.estimation_error:.4f}",
                f"{adjusted_ics[best_idx]:.4f}",
            ],
        }
    )
)

# %% [markdown] tags=[]
# 全部 100 个因子都是纯噪声。许多因子碰巧有正的原始 IC，但没有任何因子的 RAS 保守下界超过零，这与设定相符。惩罚按 IC 单位作绝对扣减，不是给每个 IC 打同一个百分比折扣。其中，数据窥探项 $2\hat{R}$ 是搜索整组候选的代价；估计项 $2\kappa\sqrt{\log(2/\delta)/T}$ 是样本有限的代价。
#
# 两项现已统一为 IC 尺度，大小才有意义。请从上表直接读取，因为哪一项较大不是方法本身的固定特性，而会随 $\kappa$、$N$、$T$ 改变：搜索项随候选数量与相关程度而变，估计项则与 $\kappa/\sqrt{T}$ 成比例。这个面板只有一年数据，而且要求 $\kappa$ 不依赖分布假设，因此有限样本的代价远大于搜索本身。延长样本或扩大搜索范围，这个次序就会改变。
#
# 作者曾两次将这一段的次序写错，两个方向都错过。这正是应打印各项而不能只靠文字叙述的原因：一旦重跑使原有次序失效，正文中的断言却还留着。
#
# 相比最大的观测 IC，总扣减也是其数倍，足以使所有候选都通不过。这恰是正确结果，因为这里每个候选按构造都是噪声。
#
# 将复杂度换回 IC 单位，比较才真正反映数据。若沿用标准化尺度，仅搜索惩罚一项就会比上面打印的最大 IC 高一个数量级，不管 IC 实际多少都拒绝。对所有输入永远返回同一答案的界，事实上什么也没有测量。

# %% [markdown] tags=[]
# <a id="harvey-et-al-2016-thresholds"></a>
#
# ## Harvey 等人（2016）的阈值
#
# 基于文献中已有数百个因子的“因子动物园”，Harvey 等人建议，认定新因子时的 t 统计量阈值应高于单次检验标准。下面集中声明并打印这些阈值，而不把数值写死在正文中。后续单元会实际使用它们，这样阐释与代码不会逐渐脱节。

# %% tags=["results"]
HARVEY_THRESHOLDS = (
    ("traditional", 2.0, "the level a single test would use"),
    ("modern", 3.0, "accounts for the factors already searched"),
    ("strict", 3.5, "for a paper claiming a new factor"),
)
SINGLE_TEST_ALPHA = 0.05

print(f"{'context':<14}{'t >':>6}   rationale")
print("-" * 66)
for label, threshold, rationale in HARVEY_THRESHOLDS:
    print(f"{label:<14}{threshold:>6.1f}   {rationale}")

# 显示文字：按 `{SINGLE_TEST_ALPHA:.0%}` 的显著性水平搜索 `{N_FACTORS_ZOO}` 个全部为噪声的候选，预期仍会得到 `{N_FACTORS_ZOO * SINGLE_TEST_ALPHA:.0f}` 个“发现”，因此需要提高阈值。
print(
    f"\nAt a {SINGLE_TEST_ALPHA:.0%} level, searching {N_FACTORS_ZOO} candidates that are "
    f"all noise still yields\n{N_FACTORS_ZOO * SINGLE_TEST_ALPHA:.0f} expected "
    f"'discoveries' - which is the reason the threshold moves."
)

# %% tags=[]
# 模拟因子动物园情景
n_factors_zoo = N_FACTORS_ZOO
n_true = N_TRUE_ZOO
n_periods_zoo = N_PERIODS_ZOO
n_assets_zoo = N_ASSETS_ZOO

true_ic = 0.03

# 显示文字：因子动物园：`{n_factors_zoo}` 个因子（`{n_true}` 个真实因子，IC=`{true_ic}`），`{n_periods_zoo}` 天（`{n_periods_zoo // 252}` 年），`{n_assets_zoo}` 个资产
print(
    f"Factor zoo: {n_factors_zoo} factors ({n_true} true, IC={true_ic}), "
    f"{n_periods_zoo} days ({n_periods_zoo // 252} years), {n_assets_zoo} assets"
)

# %% tags=[]
# 生成因子信号与收益率
rng_zoo = np.random.default_rng(123)
factor_signals_zoo = rng_zoo.standard_normal((n_periods_zoo, n_assets_zoo, n_factors_zoo))

# Returns = base noise + contribution from true factors only
base_returns = rng_zoo.standard_normal((n_periods_zoo, n_assets_zoo)) * 0.02
true_signal = factor_signals_zoo[:, :, :n_true].sum(axis=2) * true_ic * 0.01
forward_returns_zoo = base_returns + true_signal

# 计算 IC 及 HAC 调整的 p 值
zoo_results = []
is_true_factor = np.array([f < n_true for f in range(n_factors_zoo)])

for f in range(n_factors_zoo):
    ics = []
    for t in range(n_periods_zoo):
        ic = pooled_ic(factor_signals_zoo[t, :, f], forward_returns_zoo[t, :], method="spearman")
        ics.append(ic)

    hac = compute_ic_hac_stats(ics, label_horizon=NON_OVERLAPPING)

    zoo_results.append(
        {
            "factor": f"Factor_{f + 1:03d}",
            "mean_ic": np.mean(ics),
            "t_stat_hac": hac["t_stat"],
            "p_value_hac": hac["p_value"],
            "is_true": f < n_true,
        }
    )

zoo_df = pl.DataFrame(zoo_results)

# %% tags=[]
# 应用不同阈值
alpha = 0.05

# 普通阈值：t > 2.0
naive_sig = zoo_df.filter(pl.col("t_stat_hac").abs() > 2.0)
naive_tp = naive_sig.filter(pl.col("is_true")).height
naive_fp = naive_sig.filter(~pl.col("is_true")).height

# Harvey 阈值：t > 3.0
harvey_sig = zoo_df.filter(pl.col("t_stat_hac").abs() > 3.0)
harvey_tp = harvey_sig.filter(pl.col("is_true")).height
harvey_fp = harvey_sig.filter(~pl.col("is_true")).height

# BH-FDR 错误发现率控制
p_values_zoo = zoo_df["p_value_hac"].to_numpy()
bh_zoo = benjamini_hochberg_fdr(p_values_zoo, alpha=0.05, return_details=True)
bh_significant = bh_zoo["rejected"]
bh_tp = np.sum(bh_significant & is_true_factor)
bh_fp = np.sum(bh_significant & ~is_true_factor)

# Holm–Bonferroni（控制 FWER）
holm_zoo = holm_bonferroni(p_values_zoo, alpha=0.05)
holm_significant_zoo = np.array(holm_zoo["rejected"])
holm_tp = np.sum(holm_significant_zoo & is_true_factor)
holm_fp = np.sum(holm_significant_zoo & ~is_true_factor)


def _fdr(fp, total):
    # 中文说明
    # 以假阳性数除以总发现数，计算本次实际错误发现比例。
    """Compute realized false discovery rate as false positives / total discoveries."""
    return round(fp / total, 3) if total > 0 else 0.0


methods_data = [
    ("Naive (t > 2.0)", naive_sig.height, naive_tp, naive_fp),
    ("Harvey (t > 3.0)", harvey_sig.height, harvey_tp, harvey_fp),
    ("BH-FDR (alpha=0.05)", int(np.sum(bh_significant)), bh_tp, bh_fp),
    ("Holm-Bonf (alpha=0.05)", int(np.sum(holm_significant_zoo)), holm_tp, holm_fp),
]

print(
    pl.DataFrame(
        {
            "method": [m[0] for m in methods_data],
            "discoveries": [m[1] for m in methods_data],
            "true_pos": [m[2] for m in methods_data],
            "false_pos": [m[3] for m in methods_data],
            "realized_fdr": [_fdr(m[3], m[1]) for m in methods_data],
            "power": [round(m[2] / n_true, 3) for m in methods_data],
        }
    )
)

# %% tags=[]
# 绘制因子动物园结果
fig = make_subplots(
    rows=1, cols=2, subplot_titles=["t-Statistic Distribution", "Method Comparison"]
)

# t 统计量分布
t_stats = zoo_df["t_stat_hac"].to_numpy()
true_mask = is_true_factor

fig.add_trace(
    go.Histogram(
        x=t_stats[~true_mask],
        name="Noise factors",
        marker_color=COLORS["neutral"],
        opacity=0.6,
        nbinsx=30,
    ),
    row=1,
    col=1,
)

fig.add_trace(
    go.Histogram(
        x=t_stats[true_mask],
        name="True factors",
        marker_color=COLORS["blue"],
        opacity=0.8,
        nbinsx=15,
    ),
    row=1,
    col=1,
)

# 阈值线与注释
for thresh, label, color in [(2.0, "t=2.0", COLORS["amber"]), (3.0, "t=3.0", COLORS["blue"])]:
    for sign in [1, -1]:
        fig.add_vline(x=sign * thresh, line_dash="dash", line_color=color, row=1, col=1)
    fig.add_annotation(
        x=thresh,
        y=1,
        yref="paper",
        text=label,
        showarrow=False,
        font=dict(size=10, color=color),
        xanchor="left",
        yanchor="top",
        xshift=3,
        row=1,
        col=1,
    )

# 方法比较：使用色觉友好的蓝色与橙色
methods = ["Naive (t>2)", "Harvey (t>3)", "BH-FDR", "Holm-Bonf"]
tp_counts = [naive_tp, harvey_tp, bh_tp, holm_tp]
fp_counts = [naive_fp, harvey_fp, bh_fp, holm_fp]

fig.add_trace(
    go.Bar(x=methods, y=tp_counts, name="True Positives", marker_color=COLORS["blue"]),
    row=1,
    col=2,
)
fig.add_trace(
    go.Bar(x=methods, y=fp_counts, name="False Positives", marker_color=COLORS["amber"]),
    row=1,
    col=2,
)

fig.add_hline(
    y=n_true,
    line_dash="dot",
    line_color=COLORS["neutral"],
    row=1,
    col=2,
    annotation_text=f"N true = {n_true}",
    annotation_position="top left",
)

# 显示文字：因子动物园的 t 统计量，以及各筛选规则的发现数
fig.update_layout(
    height=400,
    barmode="stack",
    title_text="Factor-zoo t-statistics, and discoveries by selection rule",
)
# 显示文字：t 统计量（经 HAC 调整）
fig.update_xaxes(title_text="t-statistic (HAC)", row=1, col=1)
fig.update_yaxes(title_text="Count", row=1, col=1)
fig.update_yaxes(title_text="Count", row=1, col=2)

# 显示文字：两幅子图。左图叠加真实因子与噪声因子经 HAC 调整后的 t 统计量：噪声呈以零为中心的高钟形，真实因子分布较低且分散，向右延伸到 t 大于五，几条垂直虚线标出候选阈值。右图为四种筛选规则各画一根堆叠柱，将发现分为真阳性和假阳性，点线标出真正非零的因子数。普通规则的柱远高于点线，顶部有大段假阳性。Harvey 阈值只留下很少的假阳性，两种校正程序则完全没有假阳性；最严格的程序为了做到这一点漏掉了几个真实因子，柱高落在点线下方。
show_plotly_with_alt(
    fig,
    alt=(
        "Two panels. The left panel overlays the HAC t-statistics of the true factors and "
        "the noise factors; the noise distribution is a tall bell centred on zero, the "
        "true factors a low scatter reaching out to the right past a t of five, and "
        "dashed vertical lines mark the several candidate thresholds. The right panel is "
        "a stacked bar for each of four selection rules, splitting that rule's "
        "discoveries into true positives and false positives, with a dotted line at the "
        "number of factors that are genuinely non-null. The naive rule stands well above "
        "that line with a large false-positive block on top. The Harvey threshold keeps "
        "only a sliver of false positives, and the two correction procedures show none at "
        "all - the strictest of them landing below the line, having given up several "
        "genuine factors to get there."
    ),
)

# %% [markdown] tags=[]
# <a id="practical-pipeline"></a>
#
# ## 实际评估流程
#
# 评估多个因子时，建议采用以下步骤：
#
# 1. 为每个因子**计算经 HAC 调整的 p 值**。
# 2. **应用 BH-FDR 校正**以控制错误发现率。
# 3. **报告校正后的 p 值**以及最终发现。
# 4. 若因子彼此相关（例如只修改参数的多个变体），**考虑 RAS 调整**。

# %% tags=[]
# 构建发现结果表
discovery_df = zoo_df.with_columns(
    [
        pl.Series("bh_rejected", bh_zoo["rejected"]),
        pl.Series("adjusted_p", bh_zoo["adjusted_p_values"]),
    ]
)

# 只保留达到发现门槛的候选
discoveries = discovery_df.filter(pl.col("bh_rejected")).sort("mean_ic", descending=True)

# 显示文字：经 BH-FDR 筛选发现 `{discoveries.height}`/`{n_factors_zoo}` 个因子
print(f"BH-FDR discoveries: {discoveries.height}/{n_factors_zoo} factors")

if discoveries.height > 0:
    print(
        discoveries.select(
            ["factor", "mean_ic", "t_stat_hac", "p_value_hac", "adjusted_p", "is_true"]
        )
    )
else:
    # 显示文字：在 α=0.05 水平下没有发现
    print("No discoveries at α=0.05")
    # 显示文字：按 IC 排名前 5 的候选：
    print("\nTop 5 candidates by IC:")
    print(
        discovery_df.sort("mean_ic", descending=True)
        .head(5)
        .select(["factor", "mean_ic", "t_stat_hac", "p_value_hac", "adjusted_p", "is_true"])
    )

# %% [markdown] tags=[]
# <a id="exploration-vs-confirmation-pass"></a>
#
# ### 探索阶段与确认阶段
#
# 本章的*将探索与确认分开*一节建议分两个阶段评估：
#
# 1. **探索**：用前一部分数据筛查全部候选，根据候选在各折中的表现是否稳定来决定其能否晋级，而非按峰值表现挑选。
# 2. **确认**：在留出数据上只重新评估已晋级的候选，比较范围因此缩小。
#
# 由于搜索集缩小到仅包含已晋级的候选，确认阶段能更严格地控制 FDR。

# %% tags=[]
# 将模拟数据分为探索集（前 80%）和确认集（后 20%）
n_explore = int(n_periods_zoo * 0.8)

explore_signals = factor_signals_zoo[:n_explore]
explore_returns = forward_returns_zoo[:n_explore]
confirm_signals = factor_signals_zoo[n_explore:]
confirm_returns = forward_returns_zoo[n_explore:]

# 探索阶段：为所有因子计算 IC 与 HAC p 值
explore_p_values = np.zeros(n_factors_zoo)
explore_ics = np.zeros(n_factors_zoo)

for f in range(n_factors_zoo):
    ics = [
        pooled_ic(explore_signals[t, :, f], explore_returns[t, :], method="spearman")
        for t in range(n_explore)
    ]
    hac = compute_ic_hac_stats(ics, label_horizon=NON_OVERLAPPING)
    explore_p_values[f] = hac["p_value"]
    explore_ics[f] = np.mean(ics)

# 对探索阶段应用 BH（完整搜索集）
explore_bh = benjamini_hochberg_fdr(explore_p_values, alpha=0.10, return_details=True)
promoted_idx = np.where(explore_bh["rejected"])[0]

# %% tags=[]
# 确认阶段：只重新评估晋级候选
if len(promoted_idx) > 0:
    confirm_p_values = np.zeros(len(promoted_idx))
    confirm_ics = np.zeros(len(promoted_idx))

    for i, f in enumerate(promoted_idx):
        ics = [
            pooled_ic(confirm_signals[t, :, f], confirm_returns[t, :], method="spearman")
            for t in range(len(confirm_returns))
        ]
        hac = compute_ic_hac_stats(ics, label_horizon=NON_OVERLAPPING)
        confirm_p_values[i] = hac["p_value"]
        confirm_ics[i] = np.mean(ics)

    # 对确认阶段应用 BH（缩小后的搜索集）
    confirm_bh = benjamini_hochberg_fdr(confirm_p_values, alpha=0.05, return_details=True)
    confirmed_mask = confirm_bh["rejected"]
    confirmed_idx = promoted_idx[confirmed_mask]

    # 分别统计两个阶段的真阳性和假阳性
    explore_tp = np.sum(is_true_factor[promoted_idx])
    explore_fp = len(promoted_idx) - explore_tp
    confirm_tp = np.sum(is_true_factor[confirmed_idx])
    confirm_fp = len(confirmed_idx) - confirm_tp

    results = pl.DataFrame(
        {
            "stage": ["Exploration (all factors)", "Confirmation (promoted only)"],
            "search_set": [n_factors_zoo, len(promoted_idx)],
            "discoveries": [len(promoted_idx), len(confirmed_idx)],
            "true_positives": [int(explore_tp), int(confirm_tp)],
            "false_positives": [int(explore_fp), int(confirm_fp)],
            "realized_fdr": [
                round(explore_fp / len(promoted_idx), 3),
                round(confirm_fp / len(confirmed_idx), 3) if len(confirmed_idx) > 0 else 0.0,
            ],
        }
    )
    print(results)
else:
    # 显示文字：探索阶段没有候选晋级
    print("No candidates promoted from exploration pass")

# %% [markdown] tags=[]
# 确认阶段的搜索集较小，只包含已晋级的候选，因此 BH 校正的惩罚较轻。同时，确认阶段使用留出数据，避免把用于筛选候选的同一份数据再用来确认结果。正是这种重复使用会使探索阶段的发现率虚高。这一两阶段流程落实了本章提出的“将探索与确认分开”原则。

# %% [markdown] tags=[]
# <a id="applied-example-etf-feature-search"></a>
#
# ### 应用示例：ETF 特征搜索
#
# 下方搜索在调用 HAC 时传入 `label_horizon`。前瞻收益率按多天窗口逐日采样，因此 IC 序列对应的标签存在重叠。若不传入期限，库只会按样本量选截断阶数，这正是 `06_ic_inference` 所纠正的问题。前面的合成因子动物园各期独立抽取，自动规则只在那里适用。
#
# 前面的模拟利用已知真值来验证校正的效果。现在将同样的流程用于真实 ETF 证券池的特征，数据与笔记本 05、06、08 相同。
#
# 我们计算 13 个候选特征，包括 6 个回溯期的动量、3 个期限的反转、已实现波动率和成交量比率，并用 HAC 推断逐一检验 IC 显著性。对同时进行的 13 次检验做 BH-FDR 校正后，还有多少能通过？

# %% tags=[]
# 加载 ETF 数据，计算候选特征
etfs_real = load_etfs()
etf_start = datetime.strptime(ETF_START_DATE, "%Y-%m-%d")
etf_end = datetime(2024, 1, 1)

TREASURY_SYMS = ["IEF", "TLT", "SHY", "AGG", "BND", "TIP", "GOVT", "BNDX", "VGSH"]

panel = (
    etfs_real.filter(
        (pl.col("timestamp") >= etf_start)
        & (pl.col("timestamp") < etf_end)
        & ~pl.col("symbol").is_in(TREASURY_SYMS)
    )
    .sort(["symbol", "timestamp"])
    .with_columns(
        (pl.col("close").shift(-ETF_LABEL_HORIZON).over("symbol") / pl.col("close"))
        .log()
        .alias("fwd_5d"),
        pl.col("close").pct_change().shift(1).over("symbol").alias("ret_lag1"),
    )
    .with_columns(
        *[
            (pl.col("close") / pl.col("close").shift(lb).over("symbol") - 1).alias(f"mom_{lb}d")
            for lb in [5, 10, 20, 40, 60, 120]
        ],
        (-pl.col("ret_lag1")).alias("rev_1d"),
        (-pl.col("ret_lag1").rolling_mean(3).over("symbol")).alias("rev_3d"),
        (-pl.col("ret_lag1").rolling_mean(5).over("symbol")).alias("rev_5d"),
        (pl.col("ret_lag1").rolling_std(10).over("symbol") * np.sqrt(252)).alias("rvol_10d"),
        (pl.col("ret_lag1").rolling_std(20).over("symbol") * np.sqrt(252)).alias("rvol_20d"),
        (
            pl.col("volume").rolling_mean(5).over("symbol")
            / pl.col("volume").rolling_mean(20).over("symbol")
        ).alias("vratio_5_20"),
        (
            pl.col("volume").rolling_mean(20).over("symbol")
            / pl.col("volume").rolling_mean(60).over("symbol")
        ).alias("vratio_20_60"),
    )
)

# %% tags=[]
FEAT_COLS = {
    "mom_5d": "Momentum 5d",
    "mom_10d": "Momentum 10d",
    "mom_20d": "Momentum 20d",
    "mom_40d": "Momentum 40d",
    "mom_60d": "Momentum 60d",
    "mom_120d": "Momentum 120d",
    "rev_1d": "Reversal 1d",
    "rev_3d": "Reversal 3d",
    "rev_5d": "Reversal 5d",
    "rvol_10d": "RVol 10d",
    "rvol_20d": "RVol 20d",
    "vratio_5_20": "Vol Ratio 5/20",
    "vratio_20_60": "Vol Ratio 20/60",
}

panel = panel.drop_nulls(subset=["fwd_5d"] + list(FEAT_COLS.keys()))

# 显示文字：ETF 面板：`{len(panel):,}` 行，`{panel['symbol'].n_unique()}` 个证券代码，`{panel['timestamp'].n_unique():,}` 个日期
print(
    f"ETF panel: {len(panel):,} rows, {panel['symbol'].n_unique()} symbols, "
    f"{panel['timestamp'].n_unique():,} dates"
)
# 显示文字：候选特征数：`{len(FEAT_COLS)}`
print(f"Candidate features: {len(FEAT_COLS)}")

# %% tags=[]
# 逐特征计算横截面 IC 并作 HAC 推断
groups = panel.partition_by("timestamp", as_dict=True)

etf_test_results = []
all_ic_series = []

for col, name in FEAT_COLS.items():
    ics = []
    for _key, grp in groups.items():
        if len(grp) < 20:
            continue
        f, y = grp[col].to_numpy(), grp["fwd_5d"].to_numpy()
        if np.std(f) < 1e-10 or np.std(y) < 1e-10:
            continue
        rho, _ = stats.spearmanr(f, y)
        if not np.isnan(rho):
            ics.append(rho)

    # 按标签期限选择截断阶数，见本单元上方的说明。
    hac = compute_ic_hac_stats(ics, label_horizon=ETF_LABEL_HORIZON)
    etf_test_results.append(
        {"feature": name, "ic": hac["mean_ic"], "t_hac": hac["t_stat"], "p_hac": hac["p_value"]}
    )
    all_ic_series.append(ics)

# %% tags=[]
# 应用 BH-FDR、Holm–Bonferroni 校正与 Rademacher 分析
etf_p = np.array([r["p_hac"] for r in etf_test_results])
etf_bh = benjamini_hochberg_fdr(etf_p, alpha=0.05, return_details=True)
etf_holm = holm_bonferroni(etf_p, alpha=0.05)

# 在相关的 IC 矩阵上计算 Rademacher 复杂度
min_len = min(len(s) for s in all_ic_series) if all_ic_series else 0
if min_len > 1:
    ic_mat = np.column_stack([s[:min_len] for s in all_ic_series])
    ic_z = (ic_mat - ic_mat.mean(axis=0)) / (ic_mat.std(axis=0, ddof=1) + 1e-10)
    n_rad_etf = N_RAD_ETF
    R_etf = rademacher_complexity(ic_z, n_simulations=n_rad_etf, random_state=42)
    massart_etf = np.sqrt(2 * np.log(len(FEAT_COLS)) / min_len)
else:
    # 显示文字：警告：用于 Rademacher 复杂度的数据不足（min_len=0），跳过
    print("Warning: Insufficient data for Rademacher complexity (min_len=0), skipping")
    R_etf = float("nan")
    massart_etf = float("nan")

etf_results_df = pl.DataFrame(
    {
        "feature": [r["feature"] for r in etf_test_results],
        "IC": [round(r["ic"], 4) for r in etf_test_results],
        "HAC_t": [round(r["t_hac"], 2) for r in etf_test_results],
        "p_HAC": [round(r["p_hac"], 4) for r in etf_test_results],
        "BH": list(etf_bh["rejected"]),
        "Holm": list(etf_holm["rejected"]),
    }
).sort("p_HAC")
display(etf_results_df)

n_naive_etf = int(np.sum(etf_p < 0.05))
n_bh_etf = int(np.sum(etf_bh["rejected"]))
n_holm_etf = int(np.sum(etf_holm["rejected"]))

# 显示文字：未经多重检验校正（p < 0.05）：`{n_naive_etf}`/`{len(FEAT_COLS)}`
print(f"\nNaive (p < 0.05): {n_naive_etf}/{len(FEAT_COLS)}")
# 显示文字：BH-FDR 校正（alpha=0.05）：`{n_bh_etf}`/`{len(FEAT_COLS)}`
print(f"BH-FDR (alpha=0.05):  {n_bh_etf}/{len(FEAT_COLS)}")
# 显示文字：Holm–Bonf 校正（alpha=0.05）：`{n_holm_etf}`/`{len(FEAT_COLS)}`
print(f"Holm-Bonf (alpha=0.05): {n_holm_etf}/{len(FEAT_COLS)}")
# 显示文字：Rademacher 分析：R_hat=`{R_etf:.4f}`，Massart 界=`{massart_etf:.4f}`，比值=`{R_etf / massart_etf:.0%}`
print(
    f"\nRademacher: R_hat={R_etf:.4f}, Massart={massart_etf:.4f}, ratio={R_etf / massart_etf:.0%}"
)

# %% tags=[]
# 各特征的 IC，按 BH-FDR 显著性着色
sort_idx = np.argsort(etf_p)
sorted_names = [etf_test_results[i]["feature"] for i in sort_idx]
sorted_ics = [etf_test_results[i]["ic"] for i in sort_idx]
sorted_bh = [bool(etf_bh["rejected"][i]) for i in sort_idx]
colors_etf = [COLORS["amber"] if b else COLORS["neutral"] for b in sorted_bh]

fig = go.Figure(
    go.Bar(
        y=sorted_names,
        x=sorted_ics,
        orientation="h",
        marker_color=colors_etf,
    )
)
fig.add_vline(x=0, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：搜索的 ETF 特征的平均 IC，按 p 值排序
# 显示文字：平均 IC（HAC 推断）
fig.update_layout(
    title="Mean IC of the searched ETF features, ordered by p-value",
    xaxis_title="Mean IC (HAC)",
    height=400,
)
# 显示文字：水平柱状图展示各候选 ETF 特征的平均 IC，使用 HAC 推断，最不显著的在顶端，最显著的在底部。由于没有任何一个达到发现标准，全部柱都用同一种中性色。数值从五天动量特征的约负 0.008 到十天已实现波动率特征的约正 0.026，顶部那些最短的柱中正负都有。虚线标示零。
show_plotly_with_alt(
    fig,
    alt=(
        "A horizontal bar chart of the mean HAC IC of each searched ETF feature, ordered "
        "so the least significant sits at the top and the most significant at the bottom. "
        "The bars are all the same neutral colour, because none of them was declared a "
        "discovery. Magnitudes run from about minus 0.008 for a five-day momentum feature "
        "to about plus 0.026 for a ten-day realized-volatility feature, and both signs "
        "appear among the smallest bars at the top. A dashed line marks zero."
    ),
)

# %% [markdown] tags=[]
# 所有柱都采用同一种颜色，因为没有任何候选通过阈值；在这个错误发现率水平下，搜索没有找到足以称为发现的特征。IC 最大的两个都是已实现波动率特征，绝对值也并不小。这一点值得留意：从搜索过的一组候选中得到貌似可观的 IC 还不能算作证据，正是校正揭示了这一点。

# %% [markdown] tags=[]
# 上方打印的 Rademacher 比值明显低于一，反映了多个动量变体的高度相关性。测试六个回溯期并非六次独立试验。即便有效搜索惩罚相对较轻，经 HAC 推断和 BH-FDR 校正后，仍然没有特征通过。
#
# 本次扫描包含彼此相关的动量、反转、波动率和成交量特征；依据 HAC 推断，在上面设定的 BH-FDR 水平下没有发现。对单个特征与收益率之间的双变量 IC 进行筛查，只是筛选手段之一。第 11–12 章将在多变量环境中评估同样的特征，届时关注的是特征对已拟合模型的条件贡献，而非单特征显著性。这里的校正用于确保*被选入*后续流程的特征不只是因选择偏差而晋级。

# %% [markdown] tags=[]
# <a id="output-discovery-report"></a>
#
# ## 输出：发现报告
#
# 下面的 JSON 结构可作为生产日志的模板。将搜索集大小、校正方法和各方法的发现数与 Rademacher 分析一起记录，使报告内容自足且可审计。

# %% tags=[]
# 构建结构化输出：基础报告包含普通阈值和 Harvey 阈值
discovery_report = {
    "n_factors_tested": n_factors_zoo,
    "n_true_factors": n_true,
    "sample_periods": n_periods_zoo,
    "methods": {
        "naive_t2": {
            "threshold": "t > 2.0",
            "discoveries": int(naive_sig.height),
            "true_positives": int(naive_tp),
            "false_positives": int(naive_fp),
            "fdr": round(naive_fp / naive_sig.height, 3) if naive_sig.height > 0 else 0,
            "power": round(naive_tp / n_true, 3),
        },
        "harvey_t3": {
            "threshold": "t > 3.0",
            "discoveries": int(harvey_sig.height),
            "true_positives": int(harvey_tp),
            "false_positives": int(harvey_fp),
            "fdr": round(harvey_fp / harvey_sig.height, 3) if harvey_sig.height > 0 else 0,
            "power": round(harvey_tp / n_true, 3),
        },
    },
}

# %% tags=[]
# 加入 FDR、Holm–Bonferroni 和 Rademacher 分析结果
discovery_report["methods"]["bh_fdr"] = {
    "alpha": 0.05,
    "discoveries": int(np.sum(bh_significant)),
    "true_positives": int(bh_tp),
    "false_positives": int(bh_fp),
    "fdr": round(bh_fp / np.sum(bh_significant), 3) if np.sum(bh_significant) > 0 else 0,
    "power": round(bh_tp / n_true, 3),
}
discovery_report["methods"]["holm_bonferroni"] = {
    "alpha": 0.05,
    "discoveries": int(np.sum(holm_significant_zoo)),
    "true_positives": int(holm_tp),
    "false_positives": int(holm_fp),
    "fdr": round(holm_fp / np.sum(holm_significant_zoo), 3)
    if np.sum(holm_significant_zoo) > 0
    else 0,
    "power": round(holm_tp / n_true, 3),
}
discovery_report["rademacher_analysis"] = {
    # 标准化尺度：用于同 Massart 界比较
    "empirical_complexity_standardized": round(float(R_hat_norm), 4),
    "massart_bound": round(float(massart_bound), 4),
    "complexity_ratio": round(float(R_hat_norm / massart_bound), 3),
    # IC 原始单位：用于计算 RAS 扣减
    "empirical_complexity_ic_units": round(float(R_hat), 6),
}

# %% tags=[]
print(json.dumps(discovery_report, indent=2))

# %% [markdown] tags=[]
# <a id="deflated-sharpe-ratio-dsr"></a>
#
# ## 折减夏普比率（DSR）
#
# 当评估对象是策略的夏普比率而非因子 IC 时，**折减夏普比率**（Bailey 与 López de Prado，2014）可对尝试多种策略后择优带来的选择偏差作调整。
#
# DSR 回答：“给定我测试了 N 个策略并选取夏普最高者，这个夏普确实为正的概率是多少？”
#
# $$DSR = P\left[\hat{SR} > E\left[\max_{k \in K} SR_k\right] \mid H_0\right]$$

# %% tags=[]
# 模拟纯噪声策略的收益序列
rng_dsr = np.random.default_rng(99)
n_strategies = N_STRATEGIES_DSR
n_days = N_DAYS_DSR

strategy_returns = [rng_dsr.standard_normal(n_days) * 0.01 for _ in range(n_strategies)]

# 对全部策略应用 DSR，选出最佳者并加以调整
dsr_result = deflated_sharpe_ratio(strategy_returns, frequency="daily")

print(
    pl.DataFrame(
        {
            "metric": [
                "Strategies tested",
                "Sample (days)",
                "Best Sharpe (ann.)",
                "E[max] under null (ann.)",
                "Excess over E[max] (ann.)",
                "DSR probability",
                "Significant (95%)",
            ],
            "value": [
                f"{n_strategies}",
                f"{n_days}",
                f"{dsr_result.sharpe_ratio_annualized:.2f}",
                # expected_max_sharpe 和 deflated_sharpe 同 dsr_result.sharpe_ratio 一样按单期计算，须先年化，使这一列的数值使用同一尺度。
                f"{dsr_result.expected_max_sharpe * np.sqrt(252):.2f}",
                f"{dsr_result.deflated_sharpe * np.sqrt(252):.2f}",
                f"{dsr_result.probability:.1%}",
                f"{dsr_result.is_significant}",
            ],
        }
    )
)

# %% [markdown] tags=[]
# **上表的每一行都使用年化尺度。** 这一点很重要：库返回的 `sharpe_ratio`、`expected_max_sharpe` 和 `deflated_sharpe` 都是单期值，而 `sharpe_ratio_annualized` 已年化。未经转换就将它们并列，相邻两行可能相差一个交易年期数的平方根倍数。只有统一尺度，表中最值得进行的比较——最高夏普与原假设下预期最大夏普之比照——才有意义。
#
# 按同一尺度看，结论很直观。纯噪声策略中的最佳者有看似很好的年化夏普，而*原假设下*预期的最大值只比它低一点。几乎全部表观业绩都来自选择。折减后只剩下少量超额，DSR 概率远未达到通常要求的置信水平。`expected_max_sharpe` 使这一点清晰可见：*即使所有策略都毫无能力*，筛出来的冠军看起来也会这么好。

# %% [markdown] tags=[]
# <a id="probability-of-backtest-overfitting-pbo"></a>
#
# ## 回测过拟合概率（PBO）
#
# PBO（Bailey 等，2017）估计样本内排名第一的策略在样本外落入后半区的概率。PBO 超过二分之一，通常会被解读为严重过拟合；这一经验法则有一项限制，本篇用实测来说明。
#
# 该方法采用组合净化交叉验证（CPCV）：将数据分为 S 组，选一半作样本内，其余作样本外，对全部 $\binom{S}{S/2}$ 种组合重复评估。
#
# 第 16 章介绍完整的 CPCV 切分实现。本篇用预先计算的样本内/样本外业绩演示 `compute_pbo()`。

# %% tags=[]
# 模拟各策略的样本内/样本外业绩
rng_pbo = np.random.default_rng(77)
n_strat_pbo = N_STRAT_PBO
n_combos = N_COMBOS_PBO

# 原假设下，样本内与样本外是相互独立的噪声
is_performance = rng_pbo.standard_normal((n_combos, n_strat_pbo))
oos_performance = rng_pbo.standard_normal((n_combos, n_strat_pbo))

# 给予一个策略少量样本内优势（模拟过拟合）
is_performance[:, 0] += 1.5  # 样本内看上去表现优异

pbo_result = compute_pbo(is_performance, oos_performance)

print(
    pl.DataFrame(
        {
            "metric": [
                "Strategies",
                "IS/OOS combinations",
                "PBO",
                "IS-best median OOS rank",
                "Degradation (mean +/- std)",
            ],
            "value": [
                f"{n_strat_pbo}",
                f"{n_combos}",
                f"{pbo_result.pbo:.1%}",
                f"{pbo_result.is_best_rank_oos_median:.1f} / {n_strat_pbo}",
                f"{pbo_result.degradation_mean:.2f} +/- {pbo_result.degradation_std:.2f}",
            ],
        }
    )
)

# %% [markdown] tags=[]
# 这里的比较基准是**二分之一，而不是零**。策略 0 得到了很大的样本内优势，除此之外并无特殊之处。它在样本外的表现与另外十九个策略一样，服从标准正态分布。因此，样本内选出的策略靠噪声胜出，其样本外排名服从均匀分布，约有一半的机会落在中位数以下。如果这种筛选并未带来真实优势，那么测得的 PBO 接近二分之一就是*正确*结果。上面打印的样本外排名中位数恰在所有策略的正中间，从另一个角度说明了同一点。
#
# 因此，“PBO 超过二分之一表示严重过拟合”这条经验法则要慎用。不能把二分之一当作及格线，以为只要略低于它就可以放心。如果某策略的优势完全是筛选造成的假象，其 PBO 就*等于*二分之一。用当前数量的组合估计 PBO，抽样误差足以使点估计略低于二分之一，这与策略毫无优势完全相容。真正令人放心的是 PBO 接近零，而且样本内排名第一的策略在样本外仍位居前列。
#
# PBO 是 DSR 的有力补充。DSR 关注夏普比率的虚增，PBO 则直接衡量样本内表现最佳的配置在样本外是否*退化*。第 16 章介绍如何对实际的 CPCV 回测切分应用 PBO。

# %% [markdown] tags=[]
# 下表的 FWER 调整由各候选策略的夏普比率有多分散决定。如果所有候选得分完全相同，再增加搜索数量也不会提供任何新信息。若将试验间方差设为零，校正就会失效，每列都退化成单次检验的答案。这里采用上面折减夏普搜索实际呈现的离散度，所以表格反映的是那次真实搜索的代价，而非某次假想搜索的代价。

# %% [markdown] tags=[]
# <a id="minimum-track-record-length-mintrl"></a>
#
# ## 最短业绩记录长度（MinTRL）
#
# 需要多长的记录才能相信某个夏普比率？`compute_min_trl()` 给出达到统计显著性所需的最少观测数，并对收益非正态等特性作调整，包括偏度、峰度和自相关。`min_trl_fwer()` 还会按已测试的策略数进一步调整。

# %% tags=[]
# MinTRL 表：改变夏普比率与策略数量
sharpes = [0.5, 1.0, 1.5, 2.0]
n_trials_list = [1, 10, 100]

# 采用上面 DSR 搜索的实际离散度，见本单元之前的说明。
variance_trials_observed = dsr_result.variance_trials
# 显示文字：DSR 搜索中的 `{n_strategies}` 个策略的夏普离散度：方差 `{variance_trials_observed:.6f}`（单期标准差 `{np.sqrt(variance_trials_observed):.4f}`）
print(
    f"Sharpe dispersion across the {n_strategies} strategies searched for the DSR: "
    f"variance={variance_trials_observed:.6f} (per-period sd={np.sqrt(variance_trials_observed):.4f})"
)

rows = []
for sr in sharpes:
    row = {"sharpe": sr}
    for n in n_trials_list:
        if n == 1:
            result = compute_min_trl(
                observed_sharpe=sr / np.sqrt(252),
                target_sharpe=0.0,
                frequency="daily",
            )
        else:
            result = min_trl_fwer(
                observed_sharpe=sr / np.sqrt(252),
                n_trials=n,
                variance_trials=variance_trials_observed,
                target_sharpe=0.0,
                frequency="daily",
            )
        years = result.min_trl_years
        row[f"N={n}"] = "never" if years == float("inf") else f"{years:.1f}y"
    rows.append(row)

mintrl_df = pl.DataFrame(rows)
display(mintrl_df)

# %% [markdown] tags=[]
# **解读**：应沿行横向看，不要只沿列上下看。每一行中，搜索范围越广，所需记录越长，但不同夏普水平所需长度的增长速度不同。
#
# 最低夏普那一行，即使完全没有搜索也需要十多年的日频数据；尝试过少数几个候选之后，无论积累多长记录都无法确认，这就是表中 `never` 的含义：所需记录增长得比更长记录所提供的证据还快。高一档夏普在未搜索时用两三年就能确认，试过少数几个候选后却需要超过一整个职业生涯的记录，到一百个候选后也变成 `never`。只有最高夏普那一行在全部搜索规模下都仍能在一个职业生涯内得到确认。
#
# 各列之所以不同，完全取决于候选策略的夏普本身有差异。FWER 校正对*搜索*定价：一组得分完全相同的候选并不产生搜索成本，一组分数分散的候选就贵得多。较高夏普可以挽回一些空间，但沿一行从左到右的次序并不会翻转。
#
# 这与笔记本 06 中对 IC 观测记录长度的规划相呼应：无论 IC 还是夏普，通常都需要比从业者想象中更长的历史。

# %% [markdown] tags=[]
# <a id="one-call-production-alternative"></a>
#
# ## 一次调用完成的生产方案
#
# `multiple_testing_summary()` 将手写的 HAC → BH/Holm 流程封装成一次调用。在算好各因子的检验结果之后使用。

# %% tags=[]
# 用因子动物园模拟中已算出的 HAC 统计量构建检验结果
test_results = [
    {
        "name": r["factor"],
        "p_value": r["p_value_hac"],
        "t_stat": r["t_stat_hac"],
    }
    for r in zoo_results
]

summary_bh = multiple_testing_summary(test_results, method="benjamini_hochberg", alpha=0.05)

summary_df = pl.DataFrame(
    {
        "metric": [
            "Tests",
            "Significant (uncorrected)",
            "Significant (BH-FDR)",
            "Correction method",
        ],
        "value": [
            str(summary_bh["n_tests"]),
            str(summary_bh["n_significant_uncorrected"]),
            str(summary_bh["n_significant_corrected"]),
            summary_bh["correction_method"],
        ],
    }
)
display(summary_df)

# %% [markdown] tags=[]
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
# | **选择偏差** | 测试多个因子时，观测到的最佳 IC 或夏普比率被高估 |
# | **BH-FDR** | 控制错误发现比例的期望值 |
# | **Holm–Bonferroni** | 控制出现*任何一个*错误发现的概率（FWER） |
# | **Rademacher 复杂度** | 为相关假设提供更紧的界 |
# | **折减夏普比率** | 对从 N 个策略中择优造成的最佳夏普比率虚增作调整 |
# | **PBO** | 样本内表现最佳的配置在样本外退化最严重的概率（第 16 章详述）。译注：原表写作“degrades worst OOS”，本篇正文将 PBO 定义为样本内排名第一的配置在样本外落入后半区的概率。 |
# | **MinTRL** | 夏普比率达到统计显著性所需的最短业绩记录长度 |
# | **Harvey 阈值** | 已发表文献为认定新因子而提出的较高 t 统计量门槛 |
#
# <a id="when-to-use-what"></a>
#
# ### 各方法的适用场景
#
# | 场景 | 工具 |
# |-----------|------|
# | 用 IC 筛查大量因子 | BH-FDR 或 Holm–Bonferroni |
# | 彼此相关的因子变体 | Rademacher（RAS）调整 |
# | 按夏普比率选出最佳策略 | 折减夏普比率 |
# | 验证回测结果 | PBO + DSR |
# | 规划数据收集 | MinTRL |
#
# <a id="next-notebooks"></a>
#
# ### 后续笔记本
#
# - [`08_causal_sanity_checks`](08_causal_sanity_checks.ipynb)：因果证伪检验。
# - 第 8 章的笔记本介绍因子正交性与稳健性分析。
# - 第 16 章介绍如何结合 CPCV 回测切分完整实施 PBO。
