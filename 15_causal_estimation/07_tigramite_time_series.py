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
# <a id="time-series-causal-discovery-with-pcmci"></a>
#
# # 使用 PCMCI 发现时间序列中的因果结构
#
# **第 15 章：因果机器学习**
# **Docker 镜像**：`ml4t`
# **对应章节**：PCMCI 理论及 ADIA Lab 的研究启示见第 15.6 节。
#
# <a id="purpose"></a>
#
# ## 目的
# 本笔记本演示**因果发现**：不事先指定有向无环图，而从时间序列数据中学习候选因果结构。我们比较 PCMCI 与传统的 Granger 因果检验，展示如何在多资产金融时间序列中发现领先与滞后关系。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# 完成本笔记本后，你将能够：
# - LO1：应用 PCMCI 算法开展时间序列因果发现。
# - LO2：对照 Granger 因果检验的局限与 PCMCI 的优势。
# - LO3：解读带时间滞后的候选因果图。
# - LO4：通过自助重采样分析评估边的稳定性。
#
# <a id="methodology-reference"></a>
#
# ## 方法参考
# Runge 等（2019），《Detecting and quantifying causal associations in large nonlinear time series datasets》（在大型非线性时间序列数据集中检测并量化因果关联），发表于 *Science Advances*。
#
# <a id="key-concepts"></a>
#
# ## 核心概念
# 1. **因果发现**：从数据推断 DAG，而非事先指定它。
# 2. **PCMCI 算法**：PC 骨架筛选加瞬时条件独立性（MCI）检验。
# 3. **时间滞后**：因果关系可能延迟发生。
# 4. **稳定性分析**：使用自助法评估边的可靠性。
#
# **前置条件**：工具背景见 [`01_library_overview`](01_library_overview.ipynb)；ETF 的 OHLCV 数据来自第 2 章流水线。

# %% [markdown]
# <a id="important-methodological-notes"></a>
#
# ## 重要方法说明
#
# <a id="multiple-testing-correction"></a>
#
# ### 多重检验校正
#
# PCMCI 将两项统计决策分开。`pc_alpha` 用于正则化 PC1 阶段的父节点选择，并非对最终 MCI 检验的多重性校正。本笔记本让 Tigramite 选择 `pc_alpha`，再对 MCI 的 p 值显式应用 Benjamini–Hochberg 错误发现率校正。
#
# <a id="lag-selection"></a>
#
# ### 滞后选择
#
# `MAX_LAG` 界定可发现的延迟因果效应范围。我们根据金融市场一周的反应窗口，预先指定五个交易日。自相关函数（ACF）用于描述序列自身的依赖性，不能用于排除不同变量之间可能存在的延迟因果影响。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备工作

# %%
# 中文说明
# 使用 PCMCI 发现时间序列中的因果结构：寻找金融时间序列中的领先与滞后因果关系。
"""Time Series Causal Discovery with PCMCI - discover lead-lag causal relationships in financial time series."""

from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from data import load_etfs, load_macro
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, apply_ml4t_style, show_with_alt

# %% tags=["parameters"]
MAX_LAG = 5
ALPHA_LEVEL = 0.05
N_BOOTSTRAP = 100
N_SAMPLES = 500
SEED = 42
BLOCK_SIZE = 20  # 自助重采样的块长度（保留自相关）
STABILITY_THRESHOLD = 0.5  # 一条边至少要出现在这一比例的自助样本中
# 对每一对变量，逐一检验1..GRANGER_MAX_LAG 范围内的各个滞后阶数。
GRANGER_MAX_LAG = 3

set_global_seeds(SEED)
apply_ml4t_style()
plt.rcParams["axes.titleweight"] = "bold"

# %%
# 导入 Tigramite 组件
import tigramite
from tigramite import data_processing as pp
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.pcmci import PCMCI

version = getattr(tigramite, "__version__", "unknown")
# 显示文字：Tigramite 版本：`{version}`
print(f"Tigramite version: {version}")

# 显示文字：自助重采样重复次数：`{N_BOOTSTRAP}`
print(f"Bootstrap replications: {N_BOOTSTRAP}")

# %% [markdown]
# <a id="1-load-multi-asset-time-series"></a>
#
# ## 1. 加载多资产时间序列

# %%
import polars as pl

# %% [markdown]
# 只使用真实数据。加载失败即停止，使持续集成环境以及尚未配置 `ML4T_DATA_PATH` 的全新读者环境都不会在真实数据的标题下发布合成数值。

# %%
etf_tickers = ["SPY", "IEF", "GLD"]

etf_df = load_etfs(symbols=etf_tickers, start_date="2020-01-01", end_date="2024-06-01").select(
    ["symbol", "timestamp", "close"]
)
etf_wide = etf_df.pivot(on="symbol", index="timestamp", values="close").sort("timestamp")

macro_data = load_macro(start_date="2020-01-01", end_date="2024-06-01")
vix_col = "vixcls" if "vixcls" in macro_data.columns else "VIXCLS"

vix_df = macro_data.select(["timestamp", vix_col]).rename(
    {"timestamp": "timestamp", vix_col: "VIX"}
)

etf_wide = etf_wide.with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
vix_df = vix_df.with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
combined = etf_wide.join(vix_df, on="timestamp", how="inner").sort("timestamp")
prices = combined.to_pandas().set_index("timestamp")
returns = prices.pct_change().dropna().iloc[-N_SAMPLES:]
var_names = list(returns.columns)

# 显示文字：已加载收益数据：`{returns.shape}`，变量为 `{var_names}`
print(f"Loaded returns: {returns.shape}, {var_names}")

# %% [markdown]
# <a id="2-inspect-serial-dependence-within-the-causal-horizon"></a>
#
# ## 2. 检查因果搜索期限内的序列依赖
#
# 搜索期限仍用预先确定的五个交易日。各序列自身的自相关快速衰减，不能排除来自其他序列的延迟影响，因此不用 ACF 改写 `MAX_LAG`。

# %%


def compute_acf(series, max_lag=20):
    # 中文说明
    # 计算直至 max_lag 阶的自相关函数。
    """Compute autocorrelation function up to max_lag."""
    acf_values = []
    series = np.asarray(series)
    for lag in range(max_lag + 1):
        if lag == 0:
            acf_values.append(1.0)
        else:
            corr = np.corrcoef(series[lag:], series[:-lag])[0, 1]
            acf_values.append(corr)
    return acf_values


print("\n=== SERIAL-DEPENDENCE DIAGNOSTIC ===\n")

# 为各变量计算 ACF
acf_results = {}
for var in var_names:
    acf = compute_acf(returns[var].values, max_lag=10)
    acf_results[var] = acf

    # 找出 ACF 降到 0.1 以下时的滞后阶数
    decay_lag = next((i for i, a in enumerate(acf) if abs(a) < 0.1), 10)
    # 显示文字：`{var}`：ACF 在滞后 `{decay_lag}` 阶时衰减至 <0.1
    print(f"{var}: ACF decays to <0.1 at lag {decay_lag}")

# 显示文字：预先声明的因果搜索期限：MAX_LAG = `{MAX_LAG}` 个交易日
print(f"\nPredeclared causal horizon: MAX_LAG = {MAX_LAG} trading days")
# 显示文字：ACF 描述序列自身的持续性，不负责选择因果搜索期限。
print("The ACF describes own-series persistence; it does not select the causal horizon.")

# %% [markdown]
# 图中可见，日收益序列自身的持续性有限。由于一个序列对另一个序列的影响可能在自身 ACF 衰减后才出现，PCMCI 仍检验整个一周期限。

# %%
_lags = np.arange(len(next(iter(acf_results.values()))))
_series_colors = [COLORS["blue"], COLORS["amber"], COLORS["copper"], COLORS["neutral"]]

fig, ax = plt.subplots(figsize=(9, 5))
for (var, acf), color in zip(acf_results.items(), _series_colors):
    ax.plot(_lags, acf, marker="o", markersize=4, linewidth=1.5, color=color, label=var)
# 显示文字：|ACF| < 0.1 区域
ax.axhspan(-0.1, 0.1, color=COLORS["slate"], alpha=0.12, label="|ACF| < 0.1 band")
ax.axhline(0, color=COLORS["neutral"], linestyle="-", linewidth=0.8)
ax.axvline(
    MAX_LAG, color=COLORS["negative"], linestyle="--", linewidth=1.2, label=f"MAX_LAG = {MAX_LAG}"
)
# 显示文字：滞后（交易日）
ax.set_xlabel("Lag (trading days)")
ax.set_ylabel("Autocorrelation")
# 显示文字：不同滞后阶数的收益自相关与因果搜索窗口
ax.set_title("Return autocorrelation by lag, against the causal search window")
ax.legend(loc="upper right", frameon=False, ncol=2)
# 显示文字：折线图以交易日滞后数为横轴，自相关为纵轴，每个序列一条线，每一阶均有标记。水平阴影带表示自相关绝对值小于十分之一的区域，水平线标出零，垂直虚线标出因果搜索的最大滞后。按定义，零阶时所有序列都从 1 开始；到第一阶即落入阴影带，此后始终留在其中。
show_with_alt(
    fig,
    "Line chart of autocorrelation against lag in trading days, one line per series, with a "
    "marker at each lag. A shaded horizontal band marks the region where the absolute "
    "autocorrelation is below one tenth, a horizontal line marks zero, and a dashed vertical "
    "line marks the maximum lag the causal search uses. Every series starts at one by "
    "definition at lag zero and drops inside the band by the first lag, where they all stay.",
)

# %% [markdown]
# <a id="3-prepare-data-for-tigramite"></a>
#
# ## 3. 为 Tigramite 准备数据

# %%
# 转换为 Tigramite 格式
data_array = returns.values
dataframe = pp.DataFrame(data_array, var_names=var_names)

try:
    shape = dataframe.values.shape if hasattr(dataframe.values, "shape") else data_array.shape
except Exception:
    shape = data_array.shape
# 显示文字：Tigramite 数据框形状：`{shape}`
print(f"Tigramite dataframe shape: {shape}")
# 显示文字：变量名：`{dataframe.var_names}`
print(f"Variable names: {dataframe.var_names}")

# %% [markdown]
# <a id="4-pcmci-with-explicit-false-discovery-rate-control"></a>
#
# ## 4. 显式控制错误发现率的 PCMCI
#
# `pc_alpha=None` 让 Tigramite 选择 PC1 的正则化参数。随后 `fdr_method="fdr_bh"` 对所有受检连接的最终 MCI p 值进行校正，因此返回的 `p_matrix` 中是 BH 校正后的 p 值。

# %%
# 使用偏相关检验初始化 PCMCI
parcorr = ParCorr(significance="analytic")
pcmci = PCMCI(dataframe=dataframe, cond_ind_test=parcorr, verbosity=1)

# 显示文字：正在运行 PCMCI 算法……
print("\nRunning PCMCI algorithm...")
# 显示文字：最大滞后阶数：`{MAX_LAG}`
print(f"Max lag: {MAX_LAG}")
# 显示文字：显著性水平：`{ALPHA_LEVEL}`
print(f"Alpha level: {ALPHA_LEVEL}")
# 显示文字：多重检验规则：采用 Benjamini–Hochberg 错误发现率校正
print("Multiple-testing policy: Benjamini-Hochberg FDR correction")

results = pcmci.run_pcmci(
    tau_max=MAX_LAG,
    pc_alpha=None,
    alpha_level=ALPHA_LEVEL,
    fdr_method="fdr_bh",
)

# 显示文字：PCMCI 运行完毕！
print("\nPCMCI completed!")

# %% [markdown]
# <a id="5-interpret-discovered-causal-graph"></a>
#
# ## 5. 解读发现的候选因果图
#
# 以 `ALPHA_LEVEL` 为阈值，筛选 Tigramite 经过 BH 校正的 MCI p 值。

# %%
p_matrix = results["p_matrix"]

print("\n" + "=" * 60)
# 显示文字：发现的候选因果连接（PCMCI，经 BH-FDR 校正）
print("DISCOVERED CAUSAL LINKS (PCMCI, BH-FDR adjusted)")
print("=" * 60)

significant_links = []
n_vars = len(var_names)

# Tigramite 矩阵索引：p_matrix[source, target, lag]。
# p_matrix[i, j, tau] 检验的是：滞后 tau 期的源变量 i 是否影响目标变量 j？
for i in range(n_vars):  # 源变量
    for j in range(n_vars):  # 目标变量
        for tau in range(1, MAX_LAG + 1):
            if p_matrix[i, j, tau] < ALPHA_LEVEL:
                val = results["val_matrix"][i, j, tau]
                link = {
                    "from": var_names[i],
                    "to": var_names[j],
                    "lag": tau,
                    "strength": val,
                    "p_value": p_matrix[i, j, tau],
                }
                significant_links.append(link)
                # 显示文字：`{var_names[i]}`[t-`{tau}`] → `{var_names[j]}`[t]（连接强度=`{val:.3f}`，p=`{p_matrix[i, j, tau]:.4f}`）
                print(
                    f"{var_names[i]}[t-{tau}] -> {var_names[j]}[t]  "
                    f"(strength={val:.3f}, p={p_matrix[i, j, tau]:.4f})"
                )

if not significant_links:
    # 显示文字：在显著性水平 alpha = `{ALPHA_LEVEL}` 下未发现显著的滞后因果连接
    print(f"No significant LAGGED causal links found at alpha = {ALPHA_LEVEL}")
else:
    # 显示文字：显著连接总数：`{len(significant_links)}`
    print(f"\nTotal significant links: {len(significant_links)}")

# %% [markdown]
# <a id="6-bootstrap-stability-analysis"></a>
#
# ## 6. 自助重采样稳定性分析
#
# 发现的边可能不稳定。使用分块自助法评估哪些边能够在多个重采样中反复出现。对金融应用来说，这是检验稳健性的重要一步。


# %%
LAG_CONTEXT = 2 * MAX_LAG  # Tigramite 在每个数据集开头所做的截断；见下方文档字符串


def block_bootstrap_blocks(values, block_size, rng, context=LAG_CONTEXT):
    # 中文说明
    # 有放回地抽取区块，为每个区块附上计算滞后所需的历史观测，再将各块分别作为一个数据集堆叠起来。
    #
    # 返回的数组形状为 (blocks, context + block_size, variables)，各块不会首尾拼接成一条序列。若直接拼接，一个区块的末行就会紧邻另一个区块的首行，PCMCI 的每项滞后检验都会把这种邻接当成真实的时间顺序。当块长为二十、最大滞后为五时，每处接缝有四分之一的滞后配对连接了时间上不连续的行。这些配对不携带原序列的依赖信息，因此这种污染会使每条边的估计都向零假设偏移，偏差方向恰与用该图得出的结论一致。使用 `analysis_mode="multiple"` 将各块作为单独的数据集传入时，Tigramite 会汇总各块的信息，整个过程都不会形成跨块配对。
    #
    # 每个数据集都包含其区块开始之前的 `context` 行真实历史观测。如果缺少这些历史观测，按此处的默认设置，Tigramite 的 `2 * tau_max` 截断会去掉每个二十行区块的前十行，也就是一半。这样，重采样拟合只能使用 250 条观测，而接受稳定性检验的原拟合使用了 490 条观测。这种样本量差异也会在图上表现为不稳定。
    """Draw blocks with replacement, stacked as separate datasets with lag context.

    The blocks are returned as an array of shape (blocks, context + block_size, variables)
    rather than concatenated into one series. Concatenating them would put the last row of
    one block next to the first row of another, and every lagged test PCMCI runs would then
    read that adjacency as time: with a block of twenty and a maximum lag of five, a quarter
    of the lagged pairs at each seam join rows that are not consecutive. Those pairs carry no
    dependence, so the contamination biases every edge toward the null - the same direction
    as the conclusion the chart is used to draw. Passed as separate datasets to
    `analysis_mode="multiple"`, tigramite pools the blocks without ever forming a pair across
    two of them.

    Each dataset carries `context` rows of real history before its block. Without them
    tigramite's `2 * tau_max` cut takes the first ten rows of every twenty-row block at the
    defaults here, half of it, and the resample runs on 250 usable observations against the
    490 of the fit whose stability it is measuring - which also reads as instability on the
    chart.
    """
    n = len(values)
    n_blocks = n // block_size
    starts = rng.integers(context, n - block_size + 1, size=n_blocks)
    return np.stack([values[start - context : start + block_size] for start in starts])


# 显示文字：自助重采样稳定性分析（n=`{N_BOOTSTRAP}`，block_size=`{BLOCK_SIZE}`）……
print(f"\nBootstrap stability analysis (n={N_BOOTSTRAP}, block_size={BLOCK_SIZE})...")

boot_rng = np.random.default_rng(SEED)
edge_counts = defaultdict(int)
for b in range(N_BOOTSTRAP):
    boot_blocks = block_bootstrap_blocks(returns.values, BLOCK_SIZE, boot_rng)
    boot_df = pp.DataFrame(boot_blocks, var_names=var_names, analysis_mode="multiple")
    boot_pcmci = PCMCI(
        dataframe=boot_df, cond_ind_test=ParCorr(significance="analytic"), verbosity=0
    )

    boot_results = boot_pcmci.run_pcmci(
        tau_max=MAX_LAG,
        pc_alpha=None,
        alpha_level=ALPHA_LEVEL,
        fdr_method="fdr_bh",
    )
    for i in range(n_vars):
        for j in range(n_vars):
            for tau in range(1, MAX_LAG + 1):
                if boot_results["p_matrix"][i, j, tau] < ALPHA_LEVEL:
                    edge_counts[(var_names[i], var_names[j], tau)] += 1

    if (b + 1) % 20 == 0:
        print(f"  Completed {b + 1}/{N_BOOTSTRAP} bootstraps...")

# %%
# 报告边的稳定性
edge_stability = {edge: count / N_BOOTSTRAP for edge, count in edge_counts.items()}

# 显示文字：--- 边的稳定性（阈值：`{STABILITY_THRESHOLD:.0%}`）---
print(f"\n--- Edge Stability (threshold: {STABILITY_THRESHOLD:.0%}) ---\n")
stable_edges = []
for edge, stability in sorted(edge_stability.items(), key=lambda x: -x[1]):
    source, target, lag = edge
    status = "STABLE" if stability >= STABILITY_THRESHOLD else "unstable"
    # 显示文字：`{source}`[t-`{lag}`] → `{target}`[t]：重现比例 `{stability:.0%}`（`{status}`）
    print(f"{source}[t-{lag}] -> {target}[t]: {stability:.0%} ({status})")
    if stability >= STABILITY_THRESHOLD:
        stable_edges.append(edge)

# 显示文字：边的总数：`{len(edge_stability)}`，稳定的边数：`{len(stable_edges)}`
print(f"\nTotal edges: {len(edge_stability)}, Stable: {len(stable_edges)}")

# %% [markdown]
# 稳定性图将一次 PCMCI 拟合扩展为关于样本稳健性的判断。每根柱表示在多少比例的分块自助样本中能重新发现这条边，虚线表示 `STABILITY_THRESHOLD` 设定的阈值。如果原拟合发现一条边但重采样很少重现，它可能只是这份样本特有的现象；若多数重采样都能找回它，这一发现才经受了重复检验。

# %%
if edge_stability:
    _ranked = sorted(edge_stability.items(), key=lambda kv: kv[1], reverse=True)[:10]
    _labels = [f"{s}[t-{lag}] -> {t}" for (s, t, lag), _ in _ranked]
    _freqs = [v * 100 for _, v in _ranked]
    _bar_colors = [
        COLORS["amber"] if f >= STABILITY_THRESHOLD * 100 else COLORS["blue"] for f in _freqs
    ]

    fig, ax = plt.subplots(figsize=(9, max(3, 0.5 * len(_ranked) + 1.5)))
    ypos = np.arange(len(_ranked))
    ax.barh(ypos, _freqs, color=_bar_colors)
    # 显示文字：`{STABILITY_THRESHOLD:.0%}` 稳健性阈值
    ax.axvline(
        STABILITY_THRESHOLD * 100,
        color=COLORS["negative"],
        linestyle="--",
        linewidth=1.2,
        label=f"{STABILITY_THRESHOLD:.0%} robustness threshold",
    )
    ax.set_yticks(ypos)
    ax.set_yticklabels(_labels)
    ax.invert_yaxis()
    # 显示文字：能重现该边的分块自助样本比例（%）
    ax.set_xlabel("Share of block-bootstrap resamples recovering the edge (%)")
    ax.set_xlim(0, 100)
    # 显示文字：各滞后边在分块自助样本中重现的比例
    ax.set_title("Share of block-bootstrap resamples recovering each lagged edge")
    ax.legend(loc="lower right", frameon=False)
    # 显示文字：水平柱状图显示最常被重新发现的十条滞后边，频率最高者在顶部。每根柱表示发现该边的分块自助样本比例，横轴从百分之零到百分之百。垂直虚线标记稳健性阈值，达标的柱画为琥珀色，其余为蓝色。
    show_with_alt(
        fig,
        "Horizontal bar chart of the ten lagged edges most often recovered, most frequent at "
        "the top, each bar the share of block-bootstrap resamples that found it on an axis "
        "running from zero to one hundred percent. A dashed vertical line marks the "
        "robustness threshold, and a bar reaching it is drawn in amber against blue for the "
        "rest.",
    )
else:
    # 显示文字：所有自助样本均未发现任何边，对零结果的判断一致。
    print("No edges recovered in any bootstrap resample - the null is unanimous.")

# %% [markdown]
# <a id="7-balanced-interpretation-of-null-results"></a>
#
# ## 7. 平衡解读零结果
#
# 未发现显著的滞后连接，不能证明市场有效。

# %%
print("\n" + "=" * 60)
print("INTERPRETATION OF RESULTS")
print("=" * 60)

if len(significant_links) == 0:
    explanations = [
        "Market efficiency could remove lagged predictability, but this is not proof.",
        "Power may be insufficient: daily returns are noisy and weak links need longer samples.",
        "Effects may exist at intraday horizons and vanish in daily aggregation.",
        "Linear ParCorr may miss nonlinear or state-dependent relationships.",
        "Structural breaks may require rolling or regime-conditional analysis.",
    ]
    # 显示文字：在 alpha=0.05 水平下未发现显著的滞后因果连接。
    print("No significant lagged causal links detected at alpha=0.05.")
    # 显示文字：可能的解释：
    print("\nPossible interpretations:")
    for i, item in enumerate(explanations, 1):
        print(f"  {i}. {item}")
    # 显示文字：建议：检查滞后阶数、数据频率和样本窗口的敏感性。
    print("\nRecommendation: run lag, frequency, and sample-window sensitivity checks.")
else:
    # 显示文字：发现 `{len(significant_links)}` 条显著的滞后连接。
    print(f"Found {len(significant_links)} significant lagged links.")
    # 显示文字：在自助重采样间稳定的连接数：`{len(stable_edges)}`
    print(f"Stable across bootstraps: {len(stable_edges)}")
    # 显示文字：稳定的边可优先列为待样本外验证的假设。
    print("Stable edges are higher-priority hypotheses for out-of-sample validation.")
    # 显示文字：不稳定的边证据较弱，不宜据此作出交易决策。
    print("Unstable edges are weak evidence and should not drive trading decisions.")

# %% [markdown]
# <a id="8-comparison-with-granger-causality"></a>
#
# ## 8. 与 Granger 因果检验比较
#
# **此处 Granger 因果检验的局限**：
# 1. 仅按变量对检验，忽略多变量混杂。
# 2. 假设线性关系。
# 3. 对滞后阶数选择敏感。
# 4. 可能因共同原因而发现虚假关系。
#
# **PCMCI 的优势**：
# 1. 能从多变量角度在面板其余变量中选取条件。
# 2. 在因果充分性假设下，对选出的可观测父节点取条件。
# 3. 同时检验多个滞后阶数。
# 4. 对多变量 MCI 检验显式控制错误发现率。
#
# PCMCI 可减轻面板内已经观测到的共同驱动因素所导致的偏差，却无法消除隐藏混杂，因此所发现的连接仍应视为有待检验的假设。

# %%
from scipy import stats as sp_stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from statsmodels.stats.multitest import multipletests


def simple_granger_test(X, Y, max_lag=5):
    # 中文说明
    # 对 X 是否 Granger 影响 Y 逐个滞后阶数执行两变量 F 检验，并返回相应 p 值。
    """Pairwise Granger F test of X on Y at each lag order, with its p-value."""
    n = len(X)
    results = []

    for lag in range(1, max_lag + 1):
        # 受限模型：Y_t ~ Y_{t-1}, ..., Y_{t-lag}
        Y_lags = np.column_stack([Y[lag - i - 1 : n - i - 1] for i in range(lag)])
        Y_target = Y[lag:]

        model_r = LinearRegression().fit(Y_lags, Y_target)
        mse_r = mean_squared_error(Y_target, model_r.predict(Y_lags))

        # 非受限模型：Y_t ~ Y_{t-1}, ..., Y_{t-lag}, X_{t-1}, ..., X_{t-lag}
        X_lags = np.column_stack([X[lag - i - 1 : n - i - 1] for i in range(lag)])
        XY_lags = np.column_stack([Y_lags, X_lags])

        model_u = LinearRegression().fit(XY_lags, Y_target)
        mse_u = mean_squared_error(Y_target, model_u.predict(XY_lags))

        df_denom = n - 3 * lag - 1
        f_stat = (mse_r - mse_u) / mse_u * df_denom / lag
        results.append(
            {
                "lag": lag,
                "f_stat": f_stat,
                "p_value": float(sp_stats.f.sf(f_stat, lag, df_denom)),
                "mse_reduction": (mse_r - mse_u) / mse_r,
            }
        )

    return results


# %% [markdown]
# 每对变量的每个滞后阶数都对应一次独立设置的检验，因此，只有像 PCMCI 一侧那样校正 Granger 一侧，比较才公平。下方各个 F 统计量都有自己的 p 值，再对整组选用 Benjamini–Hochberg 校正。只报告各阶数中最大的 F 而不校正，实际就是本节列为 Granger 弱点的滞后选择敏感性。

# %%
print("\n" + "=" * 60)
print("GRANGER CAUSALITY (PAIRWISE) COMPARISON")
print("=" * 60)
# 显示文字：Granger 在此按变量对检验：只控制目标自身的历史，没有控制其他变量。
print("Granger is pairwise: it conditions on the target's own past and on nothing else.")

pairs_to_test = [("SPY", "IEF"), ("IEF", "VIX"), ("SPY", "VIX")]

granger_rows = []
for x_name, y_name in pairs_to_test:
    if x_name in returns.columns and y_name in returns.columns:
        for row in simple_granger_test(
            returns[x_name].values, returns[y_name].values, max_lag=GRANGER_MAX_LAG
        ):
            granger_rows.append({"from": x_name, "to": y_name, **row})

if granger_rows:
    granger_df = pd.DataFrame(granger_rows)
    granger_df["p_adj_bh"] = multipletests(granger_df["p_value"], method="fdr_bh")[1]
    granger_df["reject_at_alpha"] = granger_df["p_adj_bh"] < ALPHA_LEVEL
    display(
        granger_df[["from", "to", "lag", "f_stat", "p_value", "p_adj_bh", "reject_at_alpha"]].round(
            4
        )
    )
    # 显示文字：在 alpha = `{ALPHA_LEVEL}` 下，`{len(granger_df)}` 项按变量对和滞后阶数进行的检验中，有 `{int(granger_df['reject_at_alpha'].sum())}` 项通过 BH 校正后仍显著。
    print(
        f"{int(granger_df['reject_at_alpha'].sum())} of {len(granger_df)} pairwise "
        f"lag-order tests survive BH correction at alpha = {ALPHA_LEVEL}."
    )

# %% [markdown]
# <a id="9-results-summary"></a>
#
# ## 9. 结果汇总

# %%
print("\n" + "=" * 60)
print("CHAPTER 15 NOTEBOOK RESULTS: 07_tigramite_time_series.py")
print("=" * 60)

results_summary = {
    "n_samples": len(returns),
    "n_variables": len(var_names),
    "variable_names": var_names,
    "max_lag_tested": MAX_LAG,
    "alpha_level": ALPHA_LEVEL,
    "n_bootstrap": N_BOOTSTRAP,
    "stability_threshold": STABILITY_THRESHOLD,
}

results_summary["n_significant_links"] = len(significant_links)
results_summary["n_stable_edges"] = len(stable_edges)
results_summary["stable_edges"] = [f"{e[0]}[t-{e[2]}]->{e[1]}" for e in stable_edges]

for key, value in results_summary.items():
    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    elif isinstance(value, list) and len(value) > 3:
        print(f"{key}: [{len(value)} items]")
    else:
        print(f"{key}: {value}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# <a id="what-the-evidence-supports"></a>
#
# ### 证据支持哪些结论？
#
# 1. **显式控制多重检验**：让 Tigramite 调整 `pc_alpha` 来选择父节点，再用经 BH-FDR 校正的 MCI p 值发现候选连接。
# 2. **预先声明因果搜索期限**：依据一周的反应窗口检验五个交易日，ACF 仅用于描述序列依赖。
# 3. **自助法稳定性**：在多数分块自助样本中都能重现的边才值得报告，`STABILITY_THRESHOLD` 界定达到要求的最低比例。
# 4. **平衡解读**：没有显著发现可能有多种原因，市场有效只是其中一种解释。
#
# <a id="practical-interpretation"></a>
#
# ### 实践解读
#
# - Granger 检验变量对，PCMCI 则以面板中选定的其他变量为条件。
# - 自助法稳定性分析可以区分反复出现的边和特定样本中的偶然发现。
# - 发现的结构提供统计证据，尚不足以证明因果关系。
# - 检验力不足、聚合效应、非线性或市场状态变化，也都可能产生零结果。
