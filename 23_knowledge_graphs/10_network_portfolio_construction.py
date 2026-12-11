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
# <a id="financial-networks-for-portfolio-construction"></a>
#
# # 利用金融网络构建投资组合
#
# **第 23 章：金融人工智能中的知识图谱**
#
# **Docker 镜像**：`ml4t`
#
# 本笔记本演示如何用**网络理论**构建投资组合并诊断风险。先形成可投资范围、估计相关网络，再在独立的后续窗口评估。
#
# **学习目标**：
# - 根据真实价格构建相关网络并提取最小生成树（MST）
# - 计算描述 MST 结构的中心性指标
# - 构建按网络分散配置的组合，降低中心节点的权重
# - 在简化情景下进行不依赖更新顺序的冲击传播敏感性分析
#
# **教材对应内容**：第 23 章第 23.5 节（金融网络中的相关性与投资组合）
#
# **先修内容**：熟悉相关矩阵和投资组合构建。
# 需要美国股票数据集（含 3,199 只现存或已退市证券）。
#
# 依据：Konstantinov 等（2023），《Financial Networks》（金融网络）。

# %%
# 中文说明
# 用金融网络构建投资组合并分析对冲击的敏感性。
"""Financial networks for portfolio construction and shock-sensitivity analysis."""

from __future__ import annotations

from logging import getLogger

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import polars as pl
from IPython.display import Markdown, display
from matplotlib.colors import LinearSegmentedColormap
from scipy.sparse.csgraph import minimum_spanning_tree

from data import load_us_equities
from utils.reproducibility import set_global_seeds
from utils.style import (
    COLORS,
    FIGSIZE,
    add_message_title,
    format_pct_axis,
    ml4t_palette,
    show_with_alt,
)

# %% tags=["parameters"]
# 正式运行的默认值，测试时由 Papermill 覆盖
N_ASSETS = 100
ESTIMATION_DAYS = 504
EVALUATION_DAYS = 252
# 先给度中心性加上该数再取倒数，使度为零的节点仍有有限分数。第 6 节衡量它对权重的影响。
CENTRALITY_FLOOR = 0.01
MAX_WEIGHT = 0.10
# 只有当日出现报价的证券数达到此值，才认定为市场交易日。第 2 节用它剔除被数据商错标在节假日的零散记录。抽样缩小后的面板需要调低该阈值。
MIN_SYMBOLS_PER_DATE = 1_000
SEED = 42

# %%
set_global_seeds(SEED)
getLogger("matplotlib.font_manager").setLevel("ERROR")

# %% [markdown]
# <a id="1-configuration"></a>
#
# ## 1. 配置

# %%
# 配置
MIN_DATE = "2015-01-01"

# 权重上限若低于 1/N，问题便不可行：N 项资产中，每一项均低于该上限时，总权重不可能为一，连等权配置都无法满足。
if MAX_WEIGHT * N_ASSETS < 1:
    raise ValueError(f"MAX_WEIGHT={MAX_WEIGHT} cannot hold {N_ASSETS} assets summing to one")
# 显示文字：资产数：`{N_ASSETS}`
print(f"Assets: {N_ASSETS}")
# 显示文字：估计期交易日数：`{ESTIMATION_DAYS}`
print(f"Estimation days: {ESTIMATION_DAYS}")
# 显示文字：评估期交易日数：`{EVALUATION_DAYS}`
print(f"Evaluation days: {EVALUATION_DAYS}")
# 显示文字：最早日期：`{MIN_DATE}`
print(f"Min date: {MIN_DATE}")

# %% [markdown]
# <a id="2-load-real-market-data"></a>
#
# ## 2. 加载真实市场数据
#
# 加载美国股票数据，定义覆盖广泛市场的交易日历，只用估计窗口形成投资范围。

# %%
# 标准数据加载器返回 `symbol` 和 `timestamp`。
df = load_us_equities(start_date=MIN_DATE)
df = df.with_columns((pl.col("adj_close") * pl.col("adj_volume")).alias("dollar_volume"))

# 显示文字：已载入 `{len(df):,}` 行
print(f"Loaded {len(df):,} rows")
# 显示文字：日期范围：`{df['timestamp'].min()}` 至 `{df['timestamp'].max()}`
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
# 显示文字：不重复证券代码数：`{df['symbol'].n_unique()}`
print(f"Unique symbols: {df['symbol'].n_unique()}")


# %%
# 少量数据商记录落在非交易日。要求当天具有广泛的证券覆盖，可去除这些记录，在确定投资范围时也无须查看未来收益。
market_dates = (
    df.group_by("timestamp")
    .agg(pl.col("symbol").n_unique().alias("symbols_observed"))
    .filter(pl.col("symbols_observed") >= MIN_SYMBOLS_PER_DATE)
    .sort("timestamp")["timestamp"]
)
required_dates = ESTIMATION_DAYS + EVALUATION_DAYS
if len(market_dates) < required_dates + 1:
    raise ValueError(
        f"Need {required_dates + 1} dates carrying {MIN_SYMBOLS_PER_DATE} symbols or more, "
        f"found {len(market_dates)}"
    )

return_dates = market_dates.tail(required_dates + 1)
analysis_dates = return_dates.tail(required_dates)
estimation_dates = analysis_dates.head(ESTIMATION_DAYS)
evaluation_dates = analysis_dates.tail(EVALUATION_DAYS)
estimation_start, estimation_end = estimation_dates.min(), estimation_dates.max()
evaluation_start, evaluation_end = evaluation_dates.min(), evaluation_dates.max()

# 显示文字：估计期：`{estimation_start}` 至 `{estimation_end}`
print(f"Estimation: {estimation_start} to {estimation_end}")
# 显示文字：评估期：`{evaluation_start}` 至 `{evaluation_end}`
print(f"Evaluation: {evaluation_start} to {evaluation_end}")

# %%
# 只对截至估计期末已可用的观测排名。要求估计期历史完整，是事先规定的入选条件。
avg_dollar_volume = (
    df.filter(pl.col("timestamp").is_in(estimation_dates.implode()))
    .group_by("symbol")
    .agg(pl.col("dollar_volume").mean().alias("avg_dv"), pl.len().alias("n_obs"))
    .filter(pl.col("n_obs") == ESTIMATION_DAYS)
    .sort(["avg_dv", "symbol"], descending=[True, False])
    .head(N_ASSETS)
)
if avg_dollar_volume.height != N_ASSETS:
    raise ValueError(f"Need {N_ASSETS} eligible symbols, found {avg_dollar_volume.height}")

selected_symbols = avg_dollar_volume["symbol"].to_list()
df_filtered = df.filter(
    pl.col("symbol").is_in(selected_symbols) & pl.col("timestamp").is_in(return_dates.implode())
)

# 显示文字：仅根据估计期成交金额选出 `{len(selected_symbols)}` 只证券
print(f"\nSelected {len(selected_symbols)} symbols using estimation-only dollar volume")
# 显示文字：证券代码示例：`{selected_symbols[:10]}`
print(f"Sample symbols: {selected_symbols[:10]}")

# %% [markdown]
# <a id="3-compute-returns-and-correlation-network"></a>
#
# ## 3. 计算收益率与相关网络
#
# 将两两收益相关系数映射为距离度量 $$d_{ij}=\sqrt{2\,(1-\rho_{ij})}$$，其范围为 $[0, 2]$，并满足三角不等式，因此可明确地基于这些距离构建最小生成树。

# %%
# 先计算日收益率，再划分时间窗口。
df_filtered = df_filtered.sort(["symbol", "timestamp"])
df_filtered = df_filtered.with_columns(
    (pl.col("adj_close") / pl.col("adj_close").shift(1).over("symbol") - 1).alias("returns")
)

# 将数据透视为宽表，沿用估计期形成的固定列顺序。
returns_wide = (
    df_filtered.pivot(
        on="symbol",
        index="timestamp",
        values="returns",
    )
    .select(["timestamp", *selected_symbols])
    .sort("timestamp")
)

# %% [markdown]
# 固定范围中的证券后来可能退出市场，也可能零星缺少报价。将相应收益记为零，相当于当天账面价值不变。下方仅在真正参与分析的日期上统计这一处理，显式披露现金处理与沿用旧估值的假定。收益由两个收盘价计算，因此整个面板第一行的收益按构造对每个代码都为空；若对全表计数，就会为每只证券虚增一个与退出或缺失报价无关、分析也从未用到的空值。

# %%
analysis_frame = returns_wide.filter(pl.col("timestamp").is_in(analysis_dates.implode()))
missing_by_window = analysis_frame.select(pl.exclude("timestamp").is_null().sum()).sum_horizontal()[
    0
]
evaluation_missing = (
    returns_wide.filter(pl.col("timestamp").is_in(evaluation_dates.implode()))
    .select(pl.exclude("timestamp").is_null().sum())
    .sum_horizontal()[0]
)
returns_wide = returns_wide.fill_null(0.0)

estimation_frame = returns_wide.filter(pl.col("timestamp").is_in(estimation_dates.implode()))
evaluation_frame = returns_wide.filter(pl.col("timestamp").is_in(evaluation_dates.implode()))
estimation_returns = estimation_frame.drop("timestamp").to_numpy()
evaluation_returns = evaluation_frame.drop("timestamp").to_numpy()
evaluation_index = evaluation_frame["timestamp"].to_list()

asset_names = selected_symbols
n_assets = len(asset_names)

# 显示文字：估计期收益率：`{estimation_returns.shape}`
print(f"Estimation returns: {estimation_returns.shape}")
# 显示文字：评估期收益率：`{evaluation_returns.shape}`
print(f"Evaluation returns: {evaluation_returns.shape}")
# 显示文字：分析窗口内补为 0 的证券－日期收益：`{analysis_frame.height * N_ASSETS:,}` 个中有 `{missing_by_window}` 个
print(
    f"Missing symbol-date returns set to 0 within the analysis window: {missing_by_window} "
    f"of {analysis_frame.height * N_ASSETS:,}"
)
# 显示文字：评估期内的缺失收益：`{evaluation_missing}`
print(f"Missing returns within evaluation: {evaluation_missing}")
# 显示文字：证券代码示例：`{asset_names[:5]}`
print(f"Sample symbols: {asset_names[:5]}")

# %%
assert estimation_returns.shape == (ESTIMATION_DAYS, N_ASSETS)
assert evaluation_returns.shape == (EVALUATION_DAYS, N_ASSETS)
assert np.isfinite(estimation_returns).all()
assert np.isfinite(evaluation_returns).all()
assert estimation_end < evaluation_start

# %%
# 只用估计期收益计算相关矩阵。
corr_matrix = np.corrcoef(estimation_returns.T)

# 将相关系数映射为用于 MST 的距离（公式见上文 Markdown）。
distance_matrix = np.sqrt(2 * (1 - np.clip(corr_matrix, -1, 1)))
np.fill_diagonal(distance_matrix, 0)

# 显示文字：相关矩阵形状：`{corr_matrix.shape}`
print(f"Correlation matrix shape: {corr_matrix.shape}")
# 显示文字：相关系数范围：[`{corr_matrix.min():.3f}`, `{corr_matrix.max():.3f}`]
print(f"Correlation range: [{corr_matrix.min():.3f}, {corr_matrix.max():.3f}]")
# 显示文字：距离范围：[`{distance_matrix.min():.3f}`, `{distance_matrix.max():.3f}`]
print(f"Distance range: [{distance_matrix.min():.3f}, {distance_matrix.max():.3f}]")

# 分析相关结构
corr_values = corr_matrix[np.triu_indices(n_assets, k=1)]
# 显示文字：平均相关系数：`{corr_values.mean():.3f}`
print(f"\nAverage correlation: {corr_values.mean():.3f}")
# 显示文字：相关系数中位数：`{np.median(corr_values):.3f}`
print(f"Median correlation: {np.median(corr_values):.3f}")

# %% [markdown]
# <a id="4-minimum-spanning-tree"></a>
#
# ## 4. 最小生成树
#
# 从相关网络中提取层次结构。


# %%
def compute_mst(distance_matrix: np.ndarray) -> tuple[np.ndarray, list]:
    # 中文说明
    # 根据距离矩阵计算最小生成树。
    """Compute minimum spanning tree from distance matrix."""
    # 使用最小生成树函数 scipy.sparse.csgraph.minimum_spanning_tree
    mst = minimum_spanning_tree(distance_matrix).toarray()

    # 转换为对称形式
    mst = mst + mst.T

    # 提取边
    edges = []
    for i in range(len(mst)):
        for j in range(i + 1, len(mst)):
            if mst[i, j] > 0:
                edges.append((i, j, mst[i, j]))

    return mst, edges


# %%
mst_matrix, mst_edges = compute_mst(distance_matrix)

# 显示文字：MST 边数：`{len(mst_edges)}`
print(f"MST edges: {len(mst_edges)}")
# 显示文字：预期边数（N-1）：`{n_assets - 1}`
print(f"Expected edges (N-1): {n_assets - 1}")

# 验证 MST 性质
total_distance = sum(e[2] for e in mst_edges)
# 显示文字：MST 总距离：`{total_distance:.3f}`
print(f"Total MST distance: {total_distance:.3f}")

# 展示部分 MST 连边（相关性最高的配对）
sorted_edges = sorted(mst_edges, key=lambda e: e[2])
# 显示文字：联系最紧密的配对（距离最低 = 相关性最高）：
print("\nMost connected pairs (lowest distance = highest correlation):")
for i, j, d in sorted_edges[:5]:
    rho = 1 - d**2 / 2  # 换算回相关系数
    print(f"  {asset_names[i]} - {asset_names[j]}: ρ={rho:.3f}")

# %% [markdown]
# <a id="5-network-centrality-metrics"></a>
#
# ## 5. 网络中心性指标
#
# 计算描述所估计 MST 结构的各类中心性。


# %% [markdown]
# <a id="degree-centrality"></a>
#
# ### 度中心性
#
# 衡量各资产与其余节点中多大比例直接相连。在这棵估计出的相关树中，高度数节点构成结构上的枢纽。


# %%
def compute_degree_centrality(adjacency: np.ndarray) -> np.ndarray:
    # 中文说明
    # 计算归一化的度中心性。
    """Compute degree centrality (normalized)."""
    binary_adj = (adjacency > 0).astype(float)
    degrees = binary_adj.sum(axis=1)
    return degrees / (len(degrees) - 1)


# %% [markdown]
# <a id="betweenness-centrality"></a>
#
# ### 介数中心性
#
# MST 中穿过某个节点的最短路径占比。连接原本分离簇的桥梁节点得分最高。此处使用 NetworkX，按 MST 边距离计算。


# %%
def build_mst_graph(mst_matrix: np.ndarray, n: int) -> nx.Graph:
    # 中文说明
    # 根据对称 MST 距离矩阵构建 NetworkX 加权图。
    """Build a weighted NetworkX graph from the symmetric MST distance matrix."""
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    for i in range(len(mst_matrix)):
        for j in range(i + 1, len(mst_matrix)):
            if mst_matrix[i, j] > 0:
                graph.add_edge(i, j, weight=mst_matrix[i, j])
    return graph


# %% [markdown]
# <a id="closeness-centrality"></a>
#
# ### 接近中心性
#
# 某节点到其余所有节点的 MST 平均最短路径距离的倒数。靠近树中心的资产，与其他资产间的相关距离路径较短。


# %%
# 在 MST 邻接矩阵上计算度中心性；介数中心性和接近中心性通过 NetworkX 按 MST 边距离求最短路径获得。
mst_graph = build_mst_graph(mst_matrix, n_assets)
degree_centrality = compute_degree_centrality(mst_matrix)
betweenness_dict = nx.betweenness_centrality(mst_graph, weight="weight")
closeness_dict = nx.closeness_centrality(mst_graph, distance="weight")
betweenness_centrality = np.array([betweenness_dict[i] for i in range(n_assets)])
closeness_centrality = np.array([closeness_dict[i] for i in range(n_assets)])

# 创建中心性 DataFrame
centrality_df = pl.DataFrame(
    {
        "symbol": asset_names,
        "degree": degree_centrality,
        "betweenness": betweenness_centrality,
        "closeness": closeness_centrality,
    }
)

print("TOP 10 ASSETS BY CENTRALITY (MST)")

# 按综合得分排序
centrality_df = centrality_df.with_columns(
    ((pl.col("degree") + pl.col("betweenness") + pl.col("closeness")) / 3).alias("composite")
)

top_central = centrality_df.sort("composite", descending=True).head(10)
print(top_central)

# %% [markdown]
# **解读**：中心性高的资产是所估计 MST 的枢纽。
# 中心性描述相关网络的结构，无法据此证明因果影响或系统重要性。

# %% [markdown]
# <a id="6-network-based-portfolio-construction"></a>
#
# ## 6. 利用网络构建投资组合
#
# 运用中心性指标构建分散化组合。


# %% [markdown]
# <a id="network-diversified-weights"></a>
#
# ### 网络分散配置权重
#
# 用中心性的倒数加权，有意降低估计 MST 枢纽的权重。


# %%
def project_capped_weights(raw_weights: np.ndarray, max_weight: float) -> np.ndarray:
    # 中文说明
    # 将非负评分投影为总和为一、且不超过单项上限的权重。
    """Project nonnegative scores to sum to one without violating a weight cap."""
    if max_weight <= 0 or max_weight * len(raw_weights) < 1:
        raise ValueError("max_weight is infeasible for this portfolio size")
    scores = np.asarray(raw_weights, dtype=float)
    if (scores < 0).any() or not np.isfinite(scores).all() or scores.sum() <= 0:
        raise ValueError("raw_weights must be finite, nonnegative, and nonzero")

    weights = np.zeros_like(scores)
    free = np.ones(len(scores), dtype=bool)
    remaining = 1.0
    while free.any():
        free_scores = scores[free]
        if free_scores.sum() > 0:
            proposal = free_scores / free_scores.sum() * remaining
        else:
            proposal = np.full(free.sum(), remaining / free.sum())
        capped = proposal > max_weight
        if not capped.any():
            weights[free] = proposal
            break
        free_idx = np.flatnonzero(free)
        weights[free_idx[capped]] = max_weight
        free[free_idx[capped]] = False
        remaining = 1.0 - weights.sum()
    return weights


# %% [markdown]
# 组合规则借助上面的有上限单纯形投影，将中心性倒数评分转换为可行权重。


# %%
def network_diversified_weights(
    centrality: np.ndarray,
    max_weight: float = MAX_WEIGHT,
    floor: float = CENTRALITY_FLOOR,
) -> np.ndarray:
    # 中文说明
    # 用中心性倒数构建组合权重。
    #
    # 中心性高的资产是所估计 MST 中的枢纽，因此该规则按构造会降低它们的权重。
    """
    Construct portfolio weights using inverse centrality.

    High-centrality assets are estimated MST hubs, so the rule
    underweights them by construction.
    """
    inverse_cent = 1 / (centrality + floor)
    return project_capped_weights(inverse_cent, max_weight)


# %% [markdown]
# <a id="benchmark-portfolios"></a>
#
# ### 基准组合
#
# 使用等权与波动率倒数配置作为比较基准。


# %%
def equal_weight_portfolio(n: int) -> np.ndarray:
    # 中文说明
    # 简单等权组合。
    """Simple equal weight portfolio."""
    return np.ones(n) / n


# %% [markdown]
# <a id="inverse-volatility-weights"></a>
#
# ### 波动率倒数权重
#
# 各资产按自身波动率的倒数加权，是简明的风险配置基准。（带约束的最小方差优化器还会使用完整协方差结构，本篇使用计算更轻的波动率倒数规则。）


# %%
def inverse_volatility_weights(returns: np.ndarray, max_weight: float = MAX_WEIGHT) -> np.ndarray:
    # 中文说明
    # 按估计窗口波动率的倒数给各资产分配权重。
    """Weight assets by inverse estimation-window volatility."""
    cov = np.cov(returns.T)
    vols = np.sqrt(np.diag(cov))
    inv_vol = 1 / (vols + 1e-8)
    return project_capped_weights(inv_vol, max_weight)


# %%
# 构建不同投资组合
w_equal = equal_weight_portfolio(n_assets)
w_inv_vol = inverse_volatility_weights(estimation_returns)
w_network_div = network_diversified_weights(degree_centrality)

# 投资组合统计量
portfolios = {
    "Equal Weight": w_equal,
    "Inverse Volatility": w_inv_vol,
    "Network Diversified": w_network_div,
}

print("PORTFOLIO CONCENTRATION ANALYSIS")

# %%
concentration_rows = []
for name, weights in portfolios.items():
    hhi = np.sum(weights**2)
    effective_n = 1 / hhi
    max_weight = weights.max()
    concentration_rows.append(
        {
            "portfolio": name,
            "hhi": hhi,
            "effective_names": effective_n,
            "max_weight": max_weight,
        }
    )
    assert np.isclose(weights.sum(), 1.0)
    assert weights.min() >= 0
    assert weights.max() <= MAX_WEIGHT + 1e-12

concentration = pl.DataFrame(concentration_rows)
print(concentration)

# %% [markdown]
# <a id="concentration-finding"></a>
#
# ### 关于集中度的发现
#
# 对有效持仓数，等权配置给出的是上限。有效持仓数等于赫芬达尔指数的倒数。对 N 项资产，每项配置 1/N 时，这个有效持仓数取最大值 N，因此其他规则都不可能超过等权。等权的最大单项权重为 1/N，在本投资范围内也远低于持仓上限。在该指标上报告网络组合“相对等权”的数字，能说明的只是它距离上限还有多远。
#
# 真正带来信息的是离上限的差距。可比的另一规则也应有自己的取舍，例如上面已计算的波动率倒数配置。

# %%
equal_concentration = concentration.filter(pl.col("portfolio") == "Equal Weight").row(0, named=True)
concentration = concentration.with_columns(
    (pl.col("effective_names") / float(n_assets)).alias("share_of_ceiling")
)
if not np.isclose(equal_concentration["effective_names"], n_assets):
    raise RuntimeError(
        f"equal weight scored {equal_concentration['effective_names']:.4f} effective names "
        f"rather than the {n_assets} its construction guarantees"
    )
print(concentration)

network_concentration = concentration.filter(pl.col("portfolio") == "Network Diversified").row(
    0, named=True
)
inv_vol_concentration = concentration.filter(pl.col("portfolio") == "Inverse Volatility").row(
    0, named=True
)
# 显示文字：**发现：** 等权按定义达到 `{n_assets}` 只有效持仓的上限。网络分散组合为 `{network_concentration['effective_names']:.1f}` 只，相当于上限的 `{network_concentration['share_of_ceiling']:.0%}`；波动率倒数组合为 `{inv_vol_concentration['effective_names']:.1f}` 只（`{inv_vol_concentration['share_of_ceiling']:.0%}`）。网络组合最大单项权重为 `{network_concentration['max_weight']:.1%}`，而上限为 `{MAX_WEIGHT:.0%}`。
display(
    Markdown(
        f"**Finding:** equal weight reaches the ceiling of {n_assets} effective names "
        f"by construction. Network diversification holds "
        f"{network_concentration['effective_names']:.1f}, "
        f"{network_concentration['share_of_ceiling']:.0%} of it, against "
        f"{inv_vol_concentration['effective_names']:.1f} "
        f"({inv_vol_concentration['share_of_ceiling']:.0%}) for inverse volatility. "
        f"The largest network position is {network_concentration['max_weight']:.1%} "
        f"against a {MAX_WEIGHT:.0%} cap."
    )
)

# %% [markdown]
# 集中度表完全由估计期末已固定的权重决定。它展示各规则为实现自身目标牺牲了多少资金分散程度；若以等权这种只追求资金分散的规则为参照，其他规则无法在同一指标上分配得更均匀。

# %% [markdown]
# <a id="what-the-centrality-floor-does"></a>
#
# ### 中心性平滑常数的作用
#
# 在取倒数之前，先给每个资产的中心性加上 `CENTRALITY_FLOOR`。这个常数决定了规则能在多大程度上区分那些连接较少的资产。这棵树中叶节点的中心性为 1/(N-1)，与该常数处于同一数量级，因此在投影之前，加上该常数会使叶节点的原始评分大约减半。完全去掉该常数，遇到孤立节点时就会出现除零。缩小该常数会拉大评分差距，直到权重上限抵消进一步扩大的差异。

# %%
floor_rows = []
for candidate_floor in (CENTRALITY_FLOOR / 10, CENTRALITY_FLOOR, CENTRALITY_FLOOR * 10):
    candidate_weights = network_diversified_weights(degree_centrality, floor=candidate_floor)
    floor_rows.append(
        {
            "floor": candidate_floor,
            "effective_names": 1 / np.sum(candidate_weights**2),
            "max_weight": candidate_weights.max(),
            "weight_ratio_leaf_to_hub": float(
                candidate_weights.max() / candidate_weights[int(np.argmax(degree_centrality))]
            ),
        }
    )
floor_sensitivity = pl.DataFrame(floor_rows)
# 显示文字：权重对 CENTRALITY_FLOOR 的敏感性：
print("Sensitivity of the weights to CENTRALITY_FLOOR:")
print(floor_sensitivity)

# %% [markdown]
# <a id="7-stylized-shock-propagation-sensitivity"></a>
#
# ## 7. 简化情景下的冲击传播敏感性
#
# 这项确定性练习沿超过阈值的相关关系扩散冲击。它没有建立因果传染模型，也没有估算组合实际损失。


# %%
def simulate_shock_diffusion(
    corr_matrix: np.ndarray,
    shock_asset: int,
    shock_magnitude: float = -0.10,
    contagion_threshold: float = 0.5,
    attenuation: float = 0.5,
    max_rounds: int = 5,
) -> dict:
    # 中文说明
    # 在设定相关阈值后的图上同步扩散冲击。
    """Diffuse a shock synchronously through a thresholded correlation graph."""
    n = len(corr_matrix)
    impacted = np.zeros(n, dtype=bool)
    impacts = np.zeros(n)
    impacted[shock_asset] = True
    impacts[shock_asset] = shock_magnitude
    frontier = np.array([shock_asset])
    rounds = 0

    while len(frontier) and rounds < max_rounds:
        proposals = np.zeros(n)
        for source in frontier:
            eligible = (~impacted) & (corr_matrix[source] > contagion_threshold)
            propagated = impacts[source] * corr_matrix[source] * attenuation
            proposals[eligible] = np.minimum(proposals[eligible], propagated[eligible])
        frontier = np.flatnonzero(proposals < 0)
        impacts[frontier] = proposals[frontier]
        impacted[frontier] = True
        rounds += 1

    return {
        "shocked_asset": shock_asset,
        "n_impacted": int(impacted.sum()),
        "impacts": impacts,
        "propagation_rounds": rounds,
    }


# %% [markdown]
# 各情景按 MST 度数给资产排序，扩散沿超过阈值的相关关系进行，而 MST 也由同一组相关系数构建。因此，除非阈值施加了树结构本身不具备的约束，否则“度数高的节点能触及更多资产”基本只是在重述树是如何构建的。下方统计究竟有多少资产配对跨过阈值。

# %%
CONTAGION_THRESHOLD = 0.5
pairs_above_threshold = int((corr_values > CONTAGION_THRESHOLD).sum())
# 显示文字：相关系数高于 `{CONTAGION_THRESHOLD}` 的配对：`{len(corr_values):,}` 对中有 `{pairs_above_threshold:,}` 对（`{pairs_above_threshold / len(corr_values):.1%}`）
print(
    f"Pairs with correlation above {CONTAGION_THRESHOLD}: {pairs_above_threshold:,} of "
    f"{len(corr_values):,} ({pairs_above_threshold / len(corr_values):.1%})"
)

# %%
# 比较来自 MST 高度数节点和低度数节点的冲击。
print("STYLIZED SHOCK-DIFFUSION SENSITIVITY")

# 找出中心性最高和最低的资产。argmin 只在度数为正的节点中运行，然后映射回原资产索引。
high_central_idx = int(np.argmax(degree_centrality))
positive_degree_idx = np.where(degree_centrality > 0)[0]
low_central_idx = int(positive_degree_idx[np.argmin(degree_centrality[positive_degree_idx])])

# 一棵生成树的所有叶节点都同为最低度数，所以被选中的低中心性资产只是许多并列节点之一。报告并列数量。
min_centrality = degree_centrality[low_central_idx]
tied_at_minimum = int(np.isclose(degree_centrality, min_centrality).sum())
# 显示文字：连接最少的资产：`{asset_names[low_central_idx]}`，共有 `{tied_at_minimum}` 项资产以中心性 `{min_centrality:.4f}` 并列
print(
    f"Least connected asset: {asset_names[low_central_idx]}, one of {tied_at_minimum} "
    f"tied at centrality {min_centrality:.4f}"
)

scenarios = [
    ("High centrality shock", high_central_idx),
    ("Low centrality shock", low_central_idx),
]

shock_rows = []
for name, idx in scenarios:
    result = simulate_shock_diffusion(corr_matrix, idx, contagion_threshold=CONTAGION_THRESHOLD)
    shock_rows.append(
        {
            "scenario": name,
            "symbol": asset_names[idx],
            "assets_reached": result["n_impacted"],
            "rounds": result["propagation_rounds"],
            "equal_weight_sensitivity": float(result["impacts"] @ w_equal),
            "network_weight_sensitivity": float(result["impacts"] @ w_network_div),
        }
    )

shock_summary = pl.DataFrame(shock_rows)
print(shock_summary)

# %% [markdown]
# <a id="shock-sensitivity-finding"></a>
#
# ### 关于冲击敏感性的发现
#
# 下方比较仅针对实际运行的情景，其结论限定于这种简化扩散规则。

# %%
high_shock, low_shock = shock_rows
same_reach = high_shock["assets_reached"] == low_shock["assets_reached"]
# 显示文字：**发现：** 来自高度数节点 `{high_shock['symbol']}` 与低度数节点 `{low_shock['symbol']}` 的冲击波及
# 显示文字：相同的 `{high_shock['assets_reached']}` 项资产
# 显示文字：的资产数分别为 `{high_shock['assets_reached']}` 与 `{low_shock['assets_reached']}`
# 显示文字：。即便如此，在等权下这两个冲击的敏感性仍不同，分别为 `{high_shock['equal_weight_sensitivity']:.1%}` 和 `{low_shock['equal_weight_sensitivity']:.1%}`。差别在于各资产承受的冲击幅度，而非受影响的资产数。另一项对照应固定情景、改变权重向量：对 `{high_shock['symbol']}` 的冲击，改用网络权重后，敏感性从 `{high_shock['equal_weight_sensitivity']:.1%}` 变为 `{high_shock['network_weight_sensitivity']:.1%}`。
display(
    Markdown(
        f"**Finding:** the high-degree {high_shock['symbol']} shock and the "
        f"low-degree {low_shock['symbol']} shock reach "
        + (
            f"the same {high_shock['assets_reached']} assets"
            if same_reach
            else f"{high_shock['assets_reached']} and {low_shock['assets_reached']} assets"
        )
        + f". Their sensitivities still differ, "
        f"{high_shock['equal_weight_sensitivity']:.1%} against "
        f"{low_shock['equal_weight_sensitivity']:.1%} under equal weights, so the "
        f"difference is in how large an impact each asset receives rather than in "
        f"how many receive one. Holding the scenario fixed and changing the weight "
        f"vector is the separate comparison: the {high_shock['symbol']} shock moves "
        f"from {high_shock['equal_weight_sensitivity']:.1%} to "
        f"{high_shock['network_weight_sensitivity']:.1%} on the network weights."
    )
)

# %% [markdown]
# 波及范围不能区分这两个情景。扩散在上述经阈值筛选的图上运行五轮，而网络足够稠密，冲击只要从其连通部分内出发，便会覆盖同一组资产。起点改变的是传播路径，路径决定各资产所受影响的大小。每项影响等于初始冲击乘以抵达该资产的沿途相关系数，并在每跳乘以衰减系数。因此，两项冲击即使触及相同资产，传到各处的幅度也可能截然不同。
#
# 所以情景间差异描述的是固定权重向量下的冲击幅度，不能拿来解读权重的影响。比较权重应在同一情景中，对同一冲击分别以等权、网络权重估算。即便出现覆盖面差异，也不能据此证明 MST 中心性能识别系统重要资产，否则只是从构树用的相关矩阵中读回树的构造。
#
# 表中报告组合加权敏感性，不能把各资产假设所受影响简单相加当成组合损失。同步更新使结果与循环顺序无关。

# %% [markdown]
# <a id="8-performance-backtest"></a>
#
# ## 8. 业绩回测
#
# 将估计期末已固定的权重用于后续评估窗口。`returns @ weights` 每天持有目标权重，这意味着每日再平衡：持续持有本会产生的权重漂移，在每个交易日都通过交易消除。收益未扣交易及融资成本，而每日恢复固定目标恰会产生这些成本。


# %%
def backtest_portfolio(returns: np.ndarray, weights: np.ndarray) -> dict:
    # 中文说明
    # 每日再平衡至固定权重的组合在评估期的扣费前指标。
    """Gross evaluation metrics for a portfolio rebalanced daily to fixed weights."""
    portfolio_returns = returns @ weights

    # 年化指标
    ann_return = portfolio_returns.mean() * 252
    ann_vol = portfolio_returns.std() * np.sqrt(252)
    sharpe = ann_return / ann_vol if ann_vol > 0 else 0

    # 回撤
    cumulative = (1 + portfolio_returns).cumprod()
    running_max = np.maximum.accumulate(np.concatenate(([1.0], cumulative)))[1:]
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = drawdown.min()

    return {
        "ann_return": ann_return,
        "ann_volatility": ann_vol,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_drawdown,
        "portfolio_returns": portfolio_returns,
        "growth": cumulative,
        "drawdown": drawdown,
    }


# %%
print("BACKTEST RESULTS")

results = {}
result_rows = []
for name, weights in portfolios.items():
    metrics = backtest_portfolio(evaluation_returns, weights)
    results[name] = metrics
    result_rows.append(
        {
            "portfolio": name,
            "annualized_return": metrics["ann_return"],
            "annualized_volatility": metrics["ann_volatility"],
            "sharpe_ratio": metrics["sharpe_ratio"],
            "max_drawdown": metrics["max_drawdown"],
        }
    )
    assert all(np.isfinite(value) for key, value in result_rows[-1].items() if key != "portfolio")

performance = pl.DataFrame(result_rows)
print(performance)

# %% [markdown]
# <a id="evaluation-finding"></a>
#
# ### 关于评估的发现
#
# 以下对照由实际输出生成，报告后续窗口表现，不将一次历史划分推广为普遍业绩结论。

# %%
best_result = performance.sort("sharpe_ratio", descending=True).row(0, named=True)
network_result = performance.filter(pl.col("portfolio") == "Network Diversified").row(0, named=True)
equal_result = performance.filter(pl.col("portfolio") == "Equal Weight").row(0, named=True)
# 显示文字：**发现：** `{best_result['portfolio']}` 的评估期夏普比率最高（`{best_result['sharpe_ratio']:.2f}`）。网络分散组合的夏普比率为 `{network_result['sharpe_ratio']:.2f}`，最大回撤 `{network_result['max_drawdown']:.1%}`；等权的两项结果为 `{equal_result['sharpe_ratio']:.2f}` 和 `{equal_result['max_drawdown']:.1%}`。
display(
    Markdown(
        f"**Finding:** {best_result['portfolio']} has the highest evaluation Sharpe "
        f"({best_result['sharpe_ratio']:.2f}). Network diversified records "
        f"{network_result['sharpe_ratio']:.2f} with a {network_result['max_drawdown']:.1%} "
        f"maximum drawdown, versus {equal_result['sharpe_ratio']:.2f} and "
        f"{equal_result['max_drawdown']:.1%} for equal weight."
    )
)

# %% [markdown]
# **解读**：这是对后续单一的 252 个交易日窗口的评估，并未用作模型
# 选择。这个对照描述本期结果，不能证明某种加权规则会在其他期间跑赢。

# %% [markdown]
# <a id="growth-and-drawdown-comparison"></a>
#
# ### 比较净值增长与回撤
#
# 比较一美元本金的扣费前增长路径，以及对应的回撤路径。

# %%
leader = performance.sort("sharpe_ratio", descending=True)["portfolio"][0]
strategy_colors = dict(zip(portfolios, ml4t_palette(3, categorical=True), strict=True))
fig, (ax_growth, ax_drawdown) = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)
for name, metrics in results.items():
    ax_growth.plot(evaluation_index, metrics["growth"], label=name, color=strategy_colors[name])
    ax_drawdown.plot(evaluation_index, metrics["drawdown"], color=strategy_colors[name])
    ax_drawdown.fill_between(
        evaluation_index, metrics["drawdown"], 0, color=strategy_colors[name], alpha=0.08
    )
# 显示文字：初始 1 美元的净值
ax_growth.set_ylabel("Growth of $1")
# 显示文字：回撤（%）
ax_drawdown.set_ylabel("Drawdown (%)")
# 显示文字：评估日期
ax_drawdown.set_xlabel("Evaluation date")
ax_drawdown.set_ylim(top=0)
format_pct_axis(ax_drawdown)
ax_growth.legend(loc="upper left")
# 显示文字：三种权重规则下的一美元净值与回撤
# 显示文字：`{evaluation_start}` 至 `{evaluation_end}`；扣费前收益，每日再平衡至估计期末固定的权重
add_message_title(
    ax_growth,
    "Growth of a dollar and drawdown, three weighting rules",
    subtitle=(
        f"{evaluation_start} to {evaluation_end}; gross returns, rebalanced daily to "
        "weights fixed at the estimation boundary"
    ),
)
# 显示文字：两个上下排列的面板共享评估期日期轴。上图绘出 `{', '.join(portfolios)}` 的一美元净值，期末分别为
# 显示文字：。下图在零线以下展示各回撤路径，三者中最深的回撤为 `{abs(min((results[name]['max_drawdown'] for name in portfolios))) * 100:.1f}`%，出现在窗口最后几周。
show_with_alt(
    fig,
    f"Two stacked panels sharing a date axis over the evaluation window. The upper "
    f"panel plots growth of one dollar for {', '.join(portfolios)}, ending at "
    + ", ".join(f"{results[name]['growth'][-1]:.2f} for {name.lower()}" for name in portfolios)
    + f". The lower panel plots their drawdown paths below zero, with a maximum "
    f"drawdown across the three of "
    f"{abs(min(results[name]['max_drawdown'] for name in portfolios)) * 100:.1f} "
    "percent, in the final weeks of the window.",
)

# %% [markdown]
# <a id="centrality-vs-portfolio-weight"></a>
#
# ### 中心性与组合权重
#
# 网络分散规则按定义降低 MST 高度数节点的权重。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
# 显示文字：网络分散组合
ax.scatter(
    degree_centrality,
    w_network_div * 100,
    alpha=0.6,
    color=COLORS["blue"],
    s=30,
    label="Network Diversified",
)
# 显示文字：等权组合
ax.scatter(
    degree_centrality,
    np.full(n_assets, 100 / n_assets),
    alpha=0.4,
    color=COLORS["copper"],
    s=20,
    marker="x",
    label="Equal Weight",
)
# 只标注度数最高的枢纽，以免文字重叠遮挡整体模式。
hub_idx = int(np.argmax(degree_centrality))
ax.annotate(
    asset_names[hub_idx],
    (degree_centrality[hub_idx], w_network_div[hub_idx] * 100),
    xytext=(-4, 8),
    textcoords="offset points",
    fontsize=8,
    ha="right",
)
# 显示文字：度中心性
ax.set_xlabel("Degree Centrality")
# 显示文字：投资组合权重（%）
ax.set_ylabel("Portfolio Weight (%)")
# 显示文字：组合权重与 MST 度中心性
# 显示文字：权重使用截至 `{estimation_end}` 的数据估计，已验证上限为 `{MAX_WEIGHT:.0%}`
add_message_title(
    ax,
    "Portfolio weight against MST degree centrality",
    subtitle=f"weights estimated through {estimation_end}; cap verified at {MAX_WEIGHT:.0%}",
)
ax.legend()
# 显示文字：`{n_assets}` 项资产的散点图，横轴为 MST 度中心性，纵轴为百分比权重。网络分散组合的点沿双曲线分布，连接最少的资产权重为 `{w_network_div.max() * 100:.1f}`%，标出的枢纽 `{asset_names[hub_idx]}` 权重为 `{w_network_div[hub_idx] * 100:.1f}`%。等权的叉号在 `{100 / n_assets:.1f}`% 处构成水平线。
show_with_alt(
    fig,
    f"A scatter of portfolio weight in percent against MST degree centrality for "
    f"{n_assets} assets. The network-diversified points trace a hyperbola: the "
    f"least connected assets sit at a weight of "
    f"{w_network_div.max() * 100:.1f} percent and the labelled hub "
    f"{asset_names[hub_idx]} at {w_network_div[hub_idx] * 100:.1f} percent. The "
    f"equal-weight crosses sit on a flat line at {100 / n_assets:.1f} percent.",
)

# %% [markdown]
# 这一反向关系直接来自 $w_i \propto 1/(c_i + 0.01)$。图形展示的是规则自身，不能作为中心性能够预测未来收益或亏损的独立证据。

# %% [markdown]
# <a id="9-summary-statistics"></a>
#
# ## 9. 汇总统计量

# %%
summary_stats = {
    "Data source": "Wiki Prices (real data)",
    "Assets analyzed": n_assets,
    "Estimation range": f"{estimation_start} to {estimation_end}",
    "Evaluation range": f"{evaluation_start} to {evaluation_end}",
    "Estimation days": ESTIMATION_DAYS,
    "Evaluation days": EVALUATION_DAYS,
    "MST edges": len(mst_edges),
    "Avg correlation": f"{corr_values.mean():.3f}",
    "Median correlation": f"{np.median(corr_values):.3f}",
    "Network portfolio HHI": f"{np.sum(w_network_div**2):.4f}",
    "Network portfolio Sharpe": f"{results['Network Diversified']['sharpe_ratio']:.2f}",
    "Equal weight Sharpe": f"{results['Equal Weight']['sharpe_ratio']:.2f}",
}

print("NOTEBOOK RESULTS FOR CHAPTER 23.5")

for key, value in summary_stats.items():
    print(f"  {key:35s}: {value}")

# %% [markdown]
# <a id="10-visualization-estimated-mst"></a>
#
# ## 10. 可视化估计得到的 MST
#
# 绘制估计窗口的树，只标注中心性最高的节点，使拓扑结构保持清晰。

# %%
# 使用固定随机种子的弹簧布局，仅给一个枢纽加标签，避免大面积标签遮挡网络结构。
positions = nx.spring_layout(mst_graph, seed=SEED, weight="weight")

centrality_cmap = LinearSegmentedColormap.from_list(
    "ml4t_centrality", [COLORS["silver_muted"], COLORS["blue"]]
)
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
nx.draw_networkx_edges(mst_graph, positions, ax=ax, edge_color=COLORS["silver_muted"], width=0.8)
nodes = nx.draw_networkx_nodes(
    mst_graph,
    positions,
    ax=ax,
    node_size=70 + 1_500 * degree_centrality,
    node_color=degree_centrality,
    cmap=centrality_cmap,
    edgecolors=COLORS["blue"],
    linewidths=0.4,
)
hub_x, hub_y = positions[hub_idx]
ax.annotate(
    asset_names[hub_idx],
    (hub_x, hub_y),
    xytext=(6, 6),
    textcoords="offset points",
    fontsize=8,
)
# 显示文字：MST 度中心性
fig.colorbar(nodes, ax=ax, shrink=0.75, label="MST degree centrality")
# 显示文字：估计窗口内的最小生成树
# 显示文字：节点大小与颜色表示度中心性，仅标注首要枢纽
add_message_title(
    ax,
    "The estimation-window minimum spanning tree",
    subtitle="node size and colour encode degree centrality; only the top hub is labelled",
)
ax.set_axis_off()
# 显示文字：含 `{n_assets}` 项资产、`{len(mst_edges)}` 条边的最小生成树，采用弹簧布局。节点大小和颜色表示度中心性，范围为 `{degree_centrality.min():.3f}` 至 `{degree_centrality.max():.3f}`。最大、颜色最深的节点标为 `{asset_names[hub_idx]}`，周围是由小而浅色的叶节点组成的链条。
show_with_alt(
    fig,
    f"A spring-layout network diagram of the {n_assets}-asset minimum spanning tree "
    f"with {len(mst_edges)} edges. Node size and colour encode degree centrality, "
    f"which runs from {degree_centrality.min():.3f} to {degree_centrality.max():.3f}. "
    f"The largest and darkest node, labelled {asset_names[hub_idx]}, sits among "
    f"chains of small pale leaf nodes.",
)

# %% [markdown]
# 节点大小与颜色表示估计窗口 MST 的度中心性。较大的节点正是中心性倒数规则会自动降低权重的枢纽。

# %% [markdown]
# <a id="11-verification"></a>
#
# ## 11. 验证

# %%
print("NOTEBOOK EXECUTION COMPLETE")
# 显示文字：数据：Wiki Prices（真实市场数据）
print("Data: Wiki Prices (real market data)")
# 显示文字：资产数：`{n_assets}`
print(f"Assets: {n_assets}")
# 显示文字：MST 边数：`{len(mst_edges)}`
print(f"MST edges: {len(mst_edges)}")
# 显示文字：中心性范围：[`{degree_centrality.min():.3f}`, `{degree_centrality.max():.3f}`]
print(f"Centrality range: [{degree_centrality.min():.3f}, {degree_centrality.max():.3f}]")
# 显示文字：估计期末：`{estimation_end}`
print(f"Estimation end: {estimation_end}")
# 显示文字：评估期初：`{evaluation_start}`
print(f"Evaluation start: {evaluation_start}")
# 显示文字：网络组合夏普比率：`{results['Network Diversified']['sharpe_ratio']:.2f}`
print(f"Network portfolio Sharpe: {results['Network Diversified']['sharpe_ratio']:.2f}")
# 显示文字：基于网络的组合评估完成。
print("Network-based portfolio evaluation complete.")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **相关距离**：用 $d = \sqrt{2(1 - \rho)}$ 将相关系数转换为距离，满足三角不等式，因而可以构建 MST，揭示市场层次结构。
# 2. **中心性是图属性**：度、介数和接近中心性描述各项资产在估计 MST 中的连接情况。它们不能证明因果影响或系统重要性。
# 3. **独立的后续评估**：在后面的 252 个交易日扣费前评估之前，投资范围、网络、波动率及三套权重均已固定。输出表报告由此产生的集中度与风险。
# 4. **冲击敏感性**：同步扩散使简化情景不受更新顺序影响；使用组合权重计算敏感性，避免将假设的单项资产影响之和误作组合损失。
# 5. **MST 可视化**：MST 将稠密相关矩阵投影为一棵树，使簇结构和桥梁节点得以直观检查。本篇仅作扣费前的单窗口描述性比较，不能据此主张未来能跑赢。
#
# **后续内容**：如何将这些网络产生的 GNN 嵌入
# 作为机器学习模型的特征，见 `06_gnn_feature_engineering.py`。
# **教材**：第 23.5 节详细讨论金融网络理论及其
# 投资组合应用。
