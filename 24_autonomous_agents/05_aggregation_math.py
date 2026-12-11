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
# <a id="from-opinions-to-probabilities"></a>
#
# # 从多个意见得到一个概率
#
# **Docker 镜像**：`ml4t`
#
# 多个智能体分别为同一个问题给出了概率。最自然的做法是取平均，这也是很强的基准。但简单平均把读了同一篇文章的三个智能体视作三个独立观测，而且，只要均值相同，它对意见严重分裂和意见一致的两组预测也一视同仁。本笔记本介绍如何在算术上作出改进，以及怎样辨别改进方法所依赖的假设是否有依据。
#
# 本节不调用模型。全部计算都使用解析式，或在数百条以内的合成预测上进行网格搜索，因此适合在多智能体笔记本之前阅读。一组预测究竟值多少，取决于相关性与校准，而非提示词写法。
#
# **学习目标**
#
# - 将多个概率预测合成一个，并说明每种合并规则对预测者作了什么假设。
# - 计算多样性因子，用它确定小组意见一致时，聚合值应偏离基础发生率多远。
# - 只改变假设的相关性，观察聚合结果能移动多远，并用这个范围判断能在多大程度上信任极端化调整。
# - 在已经揭晓的预测上拟合校准指数，将其固定，再在它从未见过的观测上评分。
#
# **书中位置**：第 24 章第 24.7 节（多智能体预测系统：聚合）。
#
# **预备条件**：无。本节没有任何模型调用。

# %%
# 中文说明
# 从多个意见得到一个概率：多智能体预测的聚合数学。
"""From Opinions to Probabilities - aggregation math for multi-agent forecasting."""

import sys

from utils.paths import get_chapter_dir

sys.path.insert(0, str(get_chapter_dir(24)))

import math

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from agent_pipeline import (
    MODEL_CALIBRATION_D,
    find_optimal_d,
    logodds_extremize,
    neyman_extremize,
    neyman_extremize_weighted,
    platt_scale,
)

from utils.reproducibility import set_global_seeds
from utils.style import show_with_alt

# %% tags=["parameters"]
N_FORECASTERS = 3
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="the-averaging-problem"></a>
#
# ## 简单平均的问题
#
# 假设三位彼此独立的分析师都认为 NVIDIA 盈利超预期的概率是 65%。简单平均仍是 65%，但三项独立来源都得到这个判断，我们理应*更加*有把握。
#
# **Neyman 极端化**将这个想法写成公式：当预测者一致时，应让聚合结果从基础概率（50%）向外移动，移动幅度由**多样性因子** $d$ 决定：
#
# $$d = \sqrt{\frac{n}{1 + (n-1)\rho}}$$
#
# 其中 $n$ 是预测者数量，$\rho$ 是两两相关系数。
#
# $$p_{\text{extreme}} = p_{\text{base}} + d \cdot (\bar{p} - p_{\text{base}})$$

# %%
# 三位预测者都给出 65%，比较不同的相关性假设
probs = [0.65, 0.65, 0.65]

# 相互独立（rho=0）：多样性带来的收益最大
result_independent = neyman_extremize(probs, base=0.5, correlation=0.0)
# 显示文字：相互独立（ρ=0.0）：d=`{result_independent.extremization_factor:.2f}`，p=`{result_independent.extremized_probability:.2f}`
print(
    f"Independent (ρ=0.0): d={result_independent.extremization_factor:.2f}, "
    f"p={result_independent.extremized_probability:.2f}"
)

# 假设中度相关（rho=0.3）：示例情景
result_moderate = neyman_extremize(probs, base=0.5, correlation=0.3)
# 显示文字：中度相关（ρ=0.3）：d=`{result_moderate.extremization_factor:.2f}`，p=`{result_moderate.extremized_probability:.2f}`
print(
    f"Moderate (ρ=0.3):    d={result_moderate.extremization_factor:.2f}, "
    f"p={result_moderate.extremized_probability:.2f}"
)

# 假设高度相关（rho=0.7）：共同阅读研究材料的示例情景
result_correlated = neyman_extremize(probs, base=0.5, correlation=0.7)
# 显示文字：高度相关（ρ=0.7）：d=`{result_correlated.extremization_factor:.2f}`，p=`{result_correlated.extremized_probability:.2f}`
print(
    f"Correlated (ρ=0.7):  d={result_correlated.extremization_factor:.2f}, "
    f"p={result_correlated.extremized_probability:.2f}"
)

# %% [markdown]
# **观察结果**：三位预测者均给出 65%，若相互独立，聚合值为 76%；若高度相关，则只有 67%。多样性因子 $d$ 量化每位预测者新增了多少信息。当大家读的都是同一份卖方研究（$\rho=0.7$）时，增加分析师几乎不会改变聚合判断。

# %% [markdown]
# <a id="visualizing-the-extremization-factor"></a>
#
# ## 绘制极端化因子
#
# 预测者数量和相关性变化时，$d$ 怎样变化？

# %%
# 分图 (a)：d 与预测者数量
correlations = [0.0, 0.1, 0.3, 0.5, 0.7]
n_range = list(range(2, 12))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for rho in correlations:
    d_values = [
        min(3.0, math.sqrt(n / (1 + (n - 1) * rho)) if (1 + (n - 1) * rho) > 0 else 1.0)
        for n in n_range
    ]
    axes[0].plot(n_range, d_values, marker="o", markersize=4, label=f"ρ={rho}")

# 显示文字：预测者数量
axes[0].set_xlabel("Number of Forecasters")
# 显示文字：多样性因子 d
axes[0].set_ylabel("Diversity Factor d")
# 显示文字：相关性限制多样性收益
axes[0].set_title("Correlation Caps the Diversity Benefit")
axes[0].legend()
# 显示文字：d=1（不作极端化调整）
_ = axes[0].axhline(1.0, color="gray", linestyle="--", alpha=0.5, label="d=1 (no extremization)")

# 分图 (b)：聚合概率与相关性
mean_p = 0.65
base = 0.5
rho_range = np.linspace(0, 0.9, 50)
for n in [2, 3, 5, 8]:
    agg_probs = []
    for rho in rho_range:
        d_raw = math.sqrt(n / (1 + (n - 1) * rho)) if (1 + (n - 1) * rho) > 0 else 1.0
        d = max(1.0, min(3.0, d_raw))
        p_extreme = base + d * (mean_p - base)
        agg_probs.append(max(0.01, min(0.99, p_extreme)))
    axes[1].plot(rho_range, agg_probs, label=f"n={n}")

# 显示文字：预测者间相关系数（ρ）
axes[1].set_xlabel("Forecaster Correlation (ρ)")
# 显示文字：聚合概率
axes[1].set_ylabel("Aggregate Probability")
# 显示文字：聚合概率随相关性变化（均值 = 65%）
axes[1].set_title("Aggregate Probability vs Correlation (mean=65%)")
axes[1].legend()
axes[1].axhline(0.65, color="gray", linestyle="--", alpha=0.5)

# 显示文字：两张数学图展示假设不同智能体相关性时的极端化因子，以及这些因子怎样变换给定的平均概率。图中的相关系数都是示例输入。
show_with_alt(
    fig,
    "Two mathematical plots show the extremization factor for assumed agent correlations and how those factors transform a fixed mean probability. The correlations are illustrative inputs.",
)

# %% [markdown]
# **解读**：辅助函数及分图 (a) 将 $d$ 的上限设为 3.0，这是实现选择。若没有这个上限，相互独立情形下多样性因子随 $\sqrt{n}$ 增长。这里的相关性是示例假设，不是对金融分析师相互依赖程度的测量。
#
# - **(a)** 增加预测者会提高 $d$，但边际收益递减，尤其在相关性较高时如此。如果 $\rho=0.5$，人数从 3 增到 8 对 $d$ 的改变很小。
# - **(b)** 在零相关时，8 位预测者都给出 65%，聚合值可推至 92%；当 $\rho=0.7$ 时，同样 8 人只能推至 68%。**相关性才是多样性益处的实质性约束。**

# %% [markdown]
# <a id="disagreement-when-forecasters-diverge"></a>
#
# ## 当预测意见出现分歧
#
# 本公式使用均值、智能体数和假设的误差相关系数，不使用各概率估计的离散程度。只要人数、基础发生率和相关性固定，相同的均值就产生相同的聚合结果。

# %%
# 情景：专家之间意见不一致
divergent = [0.30, 0.90, 0.93]
result_divergent = neyman_extremize(divergent, base=0.5, correlation=0.3)

# 显示文字：各专家给出的概率：`{divergent}`
print(f"Specialist probabilities: {divergent}")
# 显示文字：简单平均：`{sum(divergent) / len(divergent):.2f}`
print(f"Simple mean: {sum(divergent) / len(divergent):.2f}")
# 显示文字：Neyman 极端化（ρ=0.3）：`{result_divergent.extremized_probability:.2f}`（d=`{result_divergent.extremization_factor:.2f}`）
print(
    f"Neyman (ρ=0.3): {result_divergent.extremized_probability:.2f} "
    f"(d={result_divergent.extremization_factor:.2f})"
)

# 对照：意见高度一致
tight = [0.70, 0.72, 0.71]
result_tight = neyman_extremize(tight, base=0.5, correlation=0.3)

# 显示文字：意见高度一致的概率组：`{tight}`
print(f"\nTight agreement: {tight}")
# 显示文字：简单平均：`{sum(tight) / len(tight):.2f}`
print(f"Simple mean: {sum(tight) / len(tight):.2f}")
print(f"Neyman (ρ=0.3): {result_tight.extremized_probability:.2f}")

# %% [markdown]
# **观察结果：**两组平均概率都是 71%，极端化后的概率也相同。第一组的显著分歧值得单独检查；这个基于均值的公式不会因为分歧扩大而自动降低判断力度。

# %% [markdown]
# <a id="platt-scaling-post-hoc-calibration"></a>
#
# ## Platt 缩放：事后校准
#
# **Platt 缩放**根据观测到的校准表现调整概率。其公式为：
#
# $$p' = \frac{d \cdot p^a}{d \cdot p^a + (1-p)^a}$$
#
# - $a > 1$ 将概率推离 0.5，适合原预测不够自信的情形。
# - $a < 1$ 将概率拉向 0.5，适合原预测过于自信的情形。
# - $d$ 使中点发生非对称移动。
#
# 在代数上，这与本章的逻辑函数参数化 $p' = \sigma(a \cdot \text{logit}(p) + \log d)$ 等价。令 $b = \log d$ 即可在两种记法间对应。

# %%
fig, ax = plt.subplots(figsize=(8, 6))

p_range = np.linspace(0.01, 0.99, 100)

# 不同的 a 值
for a, label in [
    (0.5, "a=0.5 (compress)"),
    (1.0, "a=1.0 (identity)"),
    (1.5, "a=1.5 (extremize)"),
    (2.0, "a=2.0 (strong extremize)"),
]:
    calibrated = [platt_scale(p, a=a, d=1.0) for p in p_range]
    ax.plot(p_range, calibrated, label=label)

# 显示文字：完全校准
ax.plot([0, 1], [0, 1], "k--", alpha=0.3, label="Perfect calibration")
# 显示文字：原始概率
ax.set_xlabel("Original Probability")
# 显示文字：校准后概率
ax.set_ylabel("Calibrated Probability")
# 显示文字：Platt 缩放：参数 a 的影响
ax.set_title("Platt Scaling: Effect of Parameter a")
ax.legend(loc="upper left")
ax.set_aspect("equal")
# 显示文字：给定不同的 Platt 斜率，将对应的概率变换与恒等线比较。这些曲线说明的是公式，不能视为对模型校准情况的实测。
show_with_alt(
    fig,
    "Probability transformations for fixed Platt slopes are compared with the identity line. These curves illustrate the formula, not measured model calibration.",
)

# %% [markdown]
# 参数高于一时，变换曲线从对角线向外弯曲，将概率推向两端；低于一时，曲线将概率拉向中心。某个预测者应该向哪个方向调整，单凭曲线看不出来。需要对照已经揭晓的预测，并在拟合变换时未用过的观测上衡量。否则，所报告的改善只会反映变换本来就是为这些点拟合的。

# %% [markdown]
# <a id="weighting-the-panel"></a>
#
# ## 对预测小组加权
#
# 智能体并非总是可以互换。如果设计上有充分理由赋予某个智能体更高权重，例如它专门研究相关行业，或在这类问题上有可查的历史记录，那么均值应改为加权均值，同时还要相应调整小组规模。如果三名智能体中一名占据几乎全部权重，信息量就不能按三名预测者来算。
#
# **赫芬达尔指数**衡量这种集中度。将归一化权重分别平方再相加得到该指数，其倒数相当于达到相同集中度所需的等权预测者人数：
#
# $$\text{HI} = \sum w_i^2, \qquad n_{\text{weight}} = \frac{1}{\text{HI}}$$
#
# 均匀权重恰好还原小组人数；将全部权重集中给一个智能体，结果就是一。然后进一步调整相关性，得到 $n_{\text{adjusted}} = n_{\text{weight}} / [1 + (n_{\text{weight}} - 1)\rho]$。这个调整后的数值就是 $d^2$。

# %%
# 具有不同置信水平的三名智能体
probs_w = [0.72, 0.58, 0.65]
weights_equal = [1.0, 1.0, 1.0]
weights_skewed = [0.8, 0.3, 0.5]  # 第一名智能体最有信心

result_equal = neyman_extremize_weighted(probs_w, weights_equal, base=0.5, correlation=0.3)
result_skewed = neyman_extremize_weighted(probs_w, weights_skewed, base=0.5, correlation=0.3)

pl.DataFrame(
    [
        {
            "weighting": "equal",
            "mean": result_equal.raw_probability,
            "extremized": result_equal.extremized_probability,
            "d": result_equal.extremization_factor,
            "n_eff": result_equal.effective_n,
        },
        {
            "weighting": "skewed",
            "mean": result_skewed.raw_probability,
            "extremized": result_skewed.extremized_probability,
            "d": result_skewed.extremization_factor,
            "n_eff": result_skewed.effective_n,
        },
    ]
)

# %% [markdown]
# **观察结果**：当权重偏向一方，加权均值向最有信心的智能体（0.72）靠拢；与此同时，有效样本量下降，向外极端化的力度也减弱。这可防止在置信权重集中于一个意见时出现过度极端化。

# %% [markdown]
# <a id="log-odds-extremization"></a>
#
# ## 在对数赔率空间极端化
#
# 除了 Neyman 方法，还可在**对数赔率空间**操作，使变换天然关于 0.5 对称：
#
# $$p' = \sigma(a \cdot \text{logit}(p)), \quad \text{logit}(p) = \log\frac{p}{1-p}$$
#
# 它与 Platt 缩放作用相同，参数的读法则更直接：$a > 1$ 使概率更极端，$a < 1$ 将概率向中间压缩。

# %%
fig, ax = plt.subplots(figsize=(8, 6))

p_range = np.linspace(0.01, 0.99, 100)

for a, label in [
    (0.5, "a=0.5 (compress)"),
    (1.0, "a=1.0 (identity)"),
    (1.5, "a=1.5 (moderate extremize)"),
    (2.0, "a=2.0 (strong extremize)"),
]:
    calibrated = [logodds_extremize(p, a) for p in p_range]
    ax.plot(p_range, calibrated, label=label)

ax.plot([0, 1], [0, 1], "k--", alpha=0.3, label="Identity")
# 显示文字：原始概率
ax.set_xlabel("Original Probability")
# 显示文字：校准后概率
ax.set_ylabel("Calibrated Probability")
# 显示文字：对数赔率极端化
ax.set_title("Log-Odds Extremization")
ax.legend(loc="upper left")
ax.set_aspect("equal")
# 显示文字：比较固定对数赔率缩放曲线与原样保留的概率。系数越大，概率被推离二分之一就越远。
show_with_alt(
    fig,
    "Fixed log-odds scaling curves are compared with unchanged probabilities. Larger coefficients push probabilities farther from one half.",
)

# %% [markdown]
# **解读**：对数赔率极端化所得曲线与 Platt 缩放非常相似，但计算发生在更易解释的空间中。参数 $a$ 直接控制将概率推向 0 或 1 的力度。AIA Forecaster 使用这种方式进行模型层面的校准。

# %% [markdown]
# <a id="per-model-calibration"></a>
#
# ## 按模型校准
#
# 不同语言模型具有不同的校准特征，因此可以为每个模型在历史预测上分别调节极端化参数 $d$。下表列出的只是示例起点，并非出自 AIA 论文。论文建议所有预测者统一使用 $d=\sqrt{3}$，避免按模型分别调参。

# %%
pl.DataFrame({"model": list(MODEL_CALIBRATION_D.keys()), "d": list(MODEL_CALIBRATION_D.values())})

# %% [markdown]
# **说明**：这些值是示例起点，不能当作论文给定的常数。实践中应在自己的已结算预测上用 `find_optimal_d` 调节 $d$，或者采用论文统一的 $d=\sqrt{3}$。

# %% [markdown]
# <a id="finding-the-optimal-calibration-parameter"></a>
#
# ## 寻找最优校准参数
#
# 给定一组已结算预测，可以在网格上搜索使 Brier 分数最小的参数 $a$。这是利用已知结果校准预测系统的一种有统计依据的方法。

# %%
# 用于演示的模拟已结算预测
set_global_seeds(SEED)
n_questions = 24
true_probs = np.random.beta(2, 2, n_questions)
outcomes = (np.random.random(n_questions) < true_probs).astype(float)
# 智能体稍欠自信（概率被压向 0.5）
raw_forecasts = [0.5 + 0.6 * (p - 0.5) + np.random.normal(0, 0.05) for p in true_probs]
raw_forecasts = [max(0.05, min(0.95, p)) for p in raw_forecasts]

result_cal = find_optimal_d(raw_forecasts, outcomes)
# 显示文字：最优 a：`{result_cal.optimal_d:.3f}`
print(f"Optimal a:        {result_cal.optimal_d:.3f}")
# 显示文字：校准前 Brier 分数：`{result_cal.brier_before:.4f}`
print(f"Brier (before):   {result_cal.brier_before:.4f}")
# 显示文字：校准后 Brier 分数：`{result_cal.brier_after:.4f}`
print(f"Brier (after):    {result_cal.brier_after:.4f}")
print(f"Improvement:      {result_cal.improvement_pct:.1f}%")

# %%
# 绘制校准效果
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 校准前
axes[0].scatter(raw_forecasts, outcomes, alpha=0.6, s=40)
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.3)
# 显示文字：预测概率
axes[0].set_xlabel("Predicted Probability")
# 显示文字：实际结果（0 或 1）
axes[0].set_ylabel("Outcome (0 or 1)")
axes[0].set_title("Before Calibration")

# 校准后
calibrated = [logodds_extremize(p, result_cal.optimal_d) for p in raw_forecasts]
axes[1].scatter(calibrated, outcomes, alpha=0.6, s=40, color="tab:orange")
axes[1].plot([0, 1], [0, 1], "k--", alpha=0.3)
# 显示文字：校准后概率
axes[1].set_xlabel("Calibrated Probability")
axes[1].set_ylabel("Outcome (0 or 1)")
axes[1].set_title("After Calibration")

# 显示文字：分别绘出合成的概率与结果配对在指定校准变换前后的情形。它演示算术过程，不是留出样本上的预测证据。
show_with_alt(
    fig,
    "Synthetic probability and outcome pairs appear before and after the declared calibration transform. This is an arithmetic demonstration, not held-out forecasting evidence.",
)

# %% [markdown]
# **观察结果**：最优 $a > 1$ 表明原始预测不够自信，被压向了 0.5。校准把极端预测进一步推离 0.5，降低了这个含 24 道题的演示集上的 Brier 分数。但在只有 24 道题的小组中，Brier 改善幅度主要受抽样噪声影响；为实际部署的系统调节 $a$，需要更大规模的已结算预测集，并另设留出验证。

# %% [markdown]
# <a id="sensitivity-analysis-how-many-agents-do-you-need"></a>
#
# ## 敏感性分析：究竟需要多少智能体？
#
# 一个实际问题是：给定语言模型调用预算，应该运行多少名专家智能体？

# %%
fig, ax = plt.subplots(figsize=(8, 5))

# 固定各智能体的概率，改变 n 和 rho
for rho in [0.1, 0.3, 0.5]:
    effective_n = []
    agent_counts = list(range(1, 11))
    for n in agent_counts:
        denom = 1 + (n - 1) * rho
        d = math.sqrt(n / denom) if denom > 0 else 1.0
        effective_n.append(d**2)

    ax.plot(agent_counts, effective_n, "o-", label=f"ρ={rho}")

# 显示文字：相互独立时 n_eff = n
ax.plot(agent_counts, agent_counts, "k--", alpha=0.3, label="n_eff = n (independent)")
# 显示文字：智能体数量
ax.set_xlabel("Number of Agents")
# 显示文字：有效样本量 N（信息含量）
ax.set_ylabel("Effective N (information content)")
# 显示文字：边际收益递减：有效样本量 N 与智能体数量
ax.set_title("Diminishing Returns: Effective N vs Agent Count")
ax.legend()
# 显示文字：在给定相关性假设下，有效小组规模随智能体数增长，逐渐趋近相应的相关系数倒数上限。
show_with_alt(
    fig,
    "Effective panel size grows with agent count for assumed correlations and approaches the corresponding reciprocal-correlation ceiling.",
)

# %% [markdown]
# 增加最初几名智能体时，有效规模上升很快，之后逐渐变平，趋于只由相关性决定的上限：对固定的 $\rho > 0$，无论再加入多少智能体，最终趋近 $1/\rho$。这个上限回答了预算问题。超过曲线明显转弯的位置后，再增加一个智能体要付出全额费用，却只能得到不到一份独立观测的信息。要买到更多信息，应通过使用不同证据、不同问题表述或不同模型降低 $\rho$，而不只是增加 $n$。
#
# 这项算术展示在某个假设相关性下公式会产生什么结果。相关性本身尚无人估计，因此这里并未实测信息增益。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **均值是其他方法必须在样本外超越的基准。**极端化与校准都只是对均值的调整。在评估所用数据上拟合调整，等于尚未真正评估。
# 2. **极端化依赖独立性假设。**如果智能体只是因为阅读了同样三篇文章而意见一致，它们合在一起仍只带来一份观测。决定性因素是 $\rho$，本公式将它当作输入，并不自行估计。
# 3. **小组内的分散程度未进入公式。**在平均值相同且假设相关性相同的情况下，一组三人即使分别给出 20、65 和 90 三个百分数，也会与另一组三人彼此预测仅差一个百分点的情况产生相同聚合结果。要使离散程度本身发挥作用，需要估计依赖结构或使用另一条规则。
# 4. **增加智能体会遇到由相关性决定的上限。**有效规模趋近 $1/\rho$。要获得更多多样性，就得改变智能体读到的内容，单纯运行更多副本效果有限。
# 5. **先拟合、再固定校准参数，最后在参数从未见过的数据上评估。**其他顺序只能说明曲线对用来描出它的样本点拟合得多好。
#
# **当前实现的已知局限。**本页结果都以尚未实测的相关系数为条件，且假设小组成员可交换，即每一对成员共用同一个 $\rho$。为使输出有定义而添加的截断不属于理论本身，因此聚合值若接近边界，部分原因是实现上的截断。校准演示使用由已知过程生成的模拟预测，这是最容易处理的情况；真实预测小组样本少、结果揭晓慢，也并非同分布。
#
# **下一步**：[`06_multi_agent_research`](06_multi_agent_research.ipynb) 检验对同一问题运行多个完全相同的研究智能体，是否真的会产生值得聚合的意见，还是最终全都落在相同位置。
#
# **书中位置**：第 24.7 节讨论聚合理论，以及它与孔多塞陪审团定理及预测市场设计的联系。
