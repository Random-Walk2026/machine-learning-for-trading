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
# <a id="hierarchical-risk-parity-hrp"></a>
#
# # 层次风险平价（HRP）
#
# **Docker 镜像**：`ml4t`
#
# 本笔记本演示 Marcos López de Prado 提出的现代投资组合构建方法——层次风险平价。它通过聚类、准对角化和递归二分降低配置权重对协方差估计噪声的敏感性。
#
# **学习目标**：
# - 理解经典均值－方差优化在实际应用中为何可能不稳定（“马科维茨诅咒”）
# - 实现 HRP 的三个步骤：聚类、准对角化、递归二分
# - 用树状图展示资产的层次结构
# - 通过前推回测比较 HRP、带收缩的均值－方差优化及启发式配置，再结合资产数与观测数之比解读排名，理解这一比例如何影响 HRP 发挥作用的条件
#
# **教材对应内容**：第 17 章第 17.6 节（使用层次风险
# 平价优化配置稳定性）
#
# **先修内容**：`02_mean_variance_optimization`、ETF 价格数据

# %% [markdown]
# <a id="1-setup-and-imports"></a>
#
# ## 1. 设置与导入

# %%
# 中文说明
# 层次风险平价：对资产聚类后，使用方差倒数进行配置。
"""Hierarchical Risk Parity: cluster assets and allocate using inverse variance."""

import hashlib
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from IPython.display import HTML, display
from ml4t.backtest import (
    BacktestConfig,
    CommissionType,
    DataFeed,
    Engine,
    ExecutionMode,
    Strategy,
)
from ml4t.backtest.config import SlippageType
from ml4t.backtest.execution.rebalancer import RebalanceConfig, TargetWeightExecutor
from ml4t.diagnostic.evaluation import PortfolioAnalysis
from ml4t.diagnostic.visualization import create_portfolio_dashboard
from plotly.subplots import make_subplots
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf

from case_studies.utils.backtest_loaders import compute_allocator_metrics
from case_studies.utils.registry.queries import load_prediction_index
from data import load_etfs
from utils.paths import get_case_study_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, add_message_title, show_plotly_with_alt, show_with_alt

# %% tags=["parameters"]
# 正式运行使用的默认值。进行持续集成测试时，Papermill 会覆盖这些值。
START_DATE = "2010-01-01"
SEED = 42

# %%
set_global_seeds(SEED)

# 在前推回测中跟踪各配置方法回退到备用方案的次数。
fallback_count: dict[str, int] = {}

# %% [markdown]
# <a id="2-where-mean-variance-optimization-is-fragile"></a>
#
# ## 2. 均值－方差优化在何处容易失稳
#
# 均值－方差优化要对估计的协方差矩阵求逆。求逆会放大最小特征值对应方向的影响，而样本对这些特征值估计得最差，因此输入的细微误差可能导致权重大幅变化。资产数相对观测数越多，这种不稳定性越强。有 $N$ 项资产、$T$ 期观测时，一旦 $N > T$，样本协方差矩阵便是奇异的；在达到该界限之前，矩阵条件就可能已经很差。
#
# HRP 的应对措施是完全避开求逆；收缩估计则先将估计值拉向条件良好的目标，再求逆。本笔记本两种方法都运行，第 12 节将结合比例 $N/T$ 解读比较结果。该比例只是估计难度的影响因素之一，不能单凭它选择应对方法。矩阵的条件还取决于资产间如何联动：若资产高度相关，即使 $N/T$ 较低，矩阵也可能比独立资产下比例更高的情形更为病态。单一投资范围的一个窗口无法确定两种方法通常在何时有效，第 12 节只说明本例中谁表现得更好。参见第 17.6 节。

# %% [markdown]
# <a id="3-data-acquisition"></a>
#
# ## 3. 获取数据
#
# 这 15 只具名 ETF 构成固定的教学投资范围，成分并未按各历史时点重建。因此，静态示例和前推比较均以这个事后选定的范围为条件，不能视为对投资范围选择的无偏检验。

# %%
# 分散配置的 ETF 投资范围
ETF_UNIVERSE = {
    # 美国股票
    "SPY": "S&P 500",
    "QQQ": "NASDAQ 100",
    "IWM": "Russell 2000",
    # 国际股票
    "EFA": "EAFE Developed",
    "EEM": "Emerging Markets",
    # 固定收益
    "AGG": "US Aggregate Bond",
    "TLT": "Long Treasury",
    "HYG": "High Yield",
    # 另类投资
    "GLD": "Gold",
    "VNQ": "Real Estate",
    "DBC": "Commodities",
    # 行业
    "XLF": "Financials",
    "XLE": "Energy",
    "XLK": "Technology",
    "XLV": "Healthcare",
}

SYMBOLS = list(ETF_UNIVERSE.keys())
END_DATE = "2024-01-01"

# %%
# 从标准 ETF 数据集加载数据
# 显示文字：正在加载 ETF 数据……
print("Loading ETF data...")
etf_data = load_etfs()
etf_filtered = etf_data.filter(
    (pl.col("symbol").is_in(SYMBOLS))
    & (pl.col("timestamp") >= pl.lit(START_DATE).str.to_datetime())
    & (pl.col("timestamp") <= pl.lit(END_DATE).str.to_datetime())
)

close_prices = (
    etf_filtered.select(["timestamp", "symbol", "close"])
    .pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
    .to_pandas()
    .set_index("timestamp")
    .ffill()
    .dropna()
)
returns = close_prices.pct_change().dropna()
# 显示文字：已加载 `{close_prices.shape[1]}` 只 ETF 的 `{len(returns):,}` 天数据
print(f"Loaded {len(returns):,} days for {close_prices.shape[1]} ETFs")

# %% [markdown]
# <a id="4-the-hrp-algorithm"></a>
#
# ## 4. HRP 算法
#
# HRP 分为三步：
#
# <a id="step-1-tree-clustering"></a>
#
# ### 第一步：树形聚类
# 使用凝聚型聚类，依据资产间的相关结构建立层次关系。
#
# $$d_{ij} = \sqrt{\frac{1-\rho_{ij}}{2}}$$
#
# <a id="step-2-quasi-diagonalization"></a>
#
# ### 第二步：准对角化
# 按聚类层次重新排列协方差矩阵，使相似资产相邻。
#
# <a id="step-3-recursive-bisection"></a>
#
# ### 第三步：递归二分
# 反复将组合一分为二来分配风险，分给各组的权重与各自的簇内组合方差成反比。


# %%
def correlation_distance(corr_matrix: np.ndarray) -> np.ndarray:
    # 中文说明
    # 将相关矩阵转换为取值有界的距离矩阵。
    """Convert a correlation matrix to a bounded distance matrix."""
    return np.sqrt(np.clip(0.5 * (1 - corr_matrix), 0.0, 1.0))


# %% [markdown]
# <a id="step-1-hierarchical-clustering"></a>
#
# #### 第一步：层次聚类


# %%
def cluster_assets(returns: pd.DataFrame, method: str = "ward") -> np.ndarray:
    # 中文说明
    # 按相关距离对资产进行层次聚类。
    #
    # 参数：returns 为资产收益率 DataFrame；method 为联接方法（'ward'、'single'、'complete'、'average'）。
    #
    # 返回值：联接矩阵。
    """
    Perform hierarchical clustering on assets based on correlation distance.

    Args:
        returns: DataFrame of asset returns
        method: Linkage method ('ward', 'single', 'complete', 'average')

    Returns:
        linkage matrix
    """
    corr = returns.corr().values
    dist = correlation_distance(corr)
    # 转为压缩形式的距离矩阵（上三角）
    dist_condensed = squareform(dist, checks=False)
    return linkage(dist_condensed, method=method)


# %% [markdown]
# <a id="step-2-leaf-ordering"></a>
#
# #### 第二步：叶节点排序


# %%
def get_quasi_diagonal_order(link: np.ndarray) -> list[int]:
    # 中文说明
    # 从联接矩阵获得准对角排序。
    #
    # 重新排列资产，使相似的资产彼此相邻。
    """
    Get the quasi-diagonal ordering from linkage matrix.

    This reorders assets so that similar ones are adjacent.
    """
    return list(leaves_list(link))


# %% [markdown]
# 子组合内部按方差倒数加权时的组合方差；每次二分正是据此比较两个半组。


# %%
def cluster_variance(cov: np.ndarray, indices: list[int]) -> float:
    # 中文说明
    # 在资产子集内按方差倒数分配权重，计算簇的组合方差。
    """Compute cluster variance using inverse-variance weights within a subset."""
    if len(indices) == 1:
        return float(cov[indices[0], indices[0]])
    c = cov[np.ix_(indices, indices)]
    ivp = 1 / np.diag(c)
    ivp /= ivp.sum()
    return float(np.dot(ivp, np.dot(c, ivp)))


# %% [markdown]
# <a id="step-3-recursive-bisection-allocation"></a>
#
# #### 第三步：递归二分配置


# %%
def recursive_bisection(
    cov: np.ndarray,
    sorted_idx: list[int],
) -> np.ndarray:
    # 中文说明
    # 递归拆分排好序的资产簇，并分配权重。
    """Allocate weights by recursively splitting ordered clusters."""
    n = len(sorted_idx)
    weights = np.ones(n)
    sorted_position = {original: position for position, original in enumerate(sorted_idx)}
    clusters = [sorted_idx]

    while clusters:
        new_clusters = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue

            mid = len(cluster) // 2
            left = cluster[:mid]
            right = cluster[mid:]

            left_var = cluster_variance(cov, left)
            right_var = cluster_variance(cov, right)

            alpha = 1 - left_var / (left_var + right_var)
            weights[[sorted_position[i] for i in left]] *= alpha
            weights[[sorted_position[i] for i in right]] *= 1 - alpha

            if len(left) > 1:
                new_clusters.append(left)
            if len(right) > 1:
                new_clusters.append(right)

        clusters = new_clusters

    final_weights = np.zeros(n)
    final_weights[np.asarray(sorted_idx)] = weights

    return final_weights / final_weights.sum()


# %% [markdown]
# 从协方差矩阵得到权重向量，依次执行以下三步。


# %%
def hrp_portfolio(returns: pd.DataFrame) -> np.ndarray:
    # 中文说明
    # 计算 HRP 投资组合权重。
    #
    # 参数：returns，包含资产收益率的 DataFrame。
    #
    # 返回值：投资组合权重数组。
    """
    Compute HRP portfolio weights.

    Args:
        returns: DataFrame of asset returns

    Returns:
        Array of portfolio weights
    """
    # 第一步：聚类
    link = cluster_assets(returns)

    # 第二步：准对角化
    sorted_idx = get_quasi_diagonal_order(link)

    # 第三步：递归二分
    cov = returns.cov().values
    weights = recursive_bisection(cov, sorted_idx)

    return weights


# %% [markdown]
# <a id="5-visualizing-the-asset-hierarchy"></a>
#
# ## 5. 可视化资产层次结构

# %%
# 计算用于绘图的联接矩阵
link = cluster_assets(returns)
branch_colors = [COLORS["blue"], COLORS["copper"], COLORS["positive"], COLORS["neutral"]]

# 创建树状图
fig, ax = plt.subplots(figsize=(14, 8))
dendrogram(
    link,
    labels=[ETF_UNIVERSE.get(s, s) for s in returns.columns],
    leaf_rotation=45,
    leaf_font_size=10,
    link_color_func=lambda node_id: branch_colors[(node_id - len(returns.columns)) % 4],
    ax=ax,
)
# 显示文字：距离（基于相关性）
ax.set_ylabel("Distance (based on correlation)")
ax.set_xlabel("ETF")
# 显示文字：按相关距离对十五只 ETF 进行层次聚类
# 显示文字：Ward 联接法，固定的教学投资范围
add_message_title(
    ax,
    "Hierarchical clustering of fifteen ETFs on correlation distance",
    subtitle="Ward linkage, fixed teaching universe",
)
# 显示文字：十五只 ETF 按相关距离绘制的树状图。债券基金与黄金基金在一个分支较低处汇合，股票与行业基金则在另一分支汇合。
show_with_alt(
    fig,
    "Dendrogram of fifteen ETFs on correlation distance, with the bond and gold funds joining low on one branch and the equity and sector funds on another.",
)

# %% [markdown]
# 从叶节点向上读图。两只 ETF 若在较低处合并，表明它们在该段历史中走势相近。合并高度是 SciPy 的 Ward 距离，对应于该次合并导致的簇内离差平方和增量的单调变换。因此，合并的两个组越不相似，高度越高。叶节点最初以相关距离度量，而合并高度并不等于两组间的相关距离。
#
# 真正传入配置步骤的只有叶节点顺序。第二步按树给出的从左至右次序重排协方差矩阵。第三步在每一层按资产数量平分这一序列，不再参考合并高度。因此，所得两半未必对应树状图上的簇，第 7 节将跟踪前两次切分来说明这一点。

# %% [markdown]
# <a id="6-quasi-diagonal-covariance-matrix"></a>
#
# ## 6. 准对角协方差矩阵
#
# 聚类之后，重新排列协方差矩阵，以展示其中的块状结构。

# %%
# 获取准对角顺序
sorted_idx = get_quasi_diagonal_order(link)
sorted_symbols = [returns.columns[i] for i in sorted_idx]
sorted_labels = [ETF_UNIVERSE.get(s, s) for s in sorted_symbols]

# 重新排列协方差矩阵
cov_original = returns.cov()
cov_reordered = cov_original.iloc[sorted_idx, sorted_idx]
cov_colorscale = [
    [0.0, COLORS["negative"]],
    [0.5, COLORS["silver"]],
    [1.0, COLORS["blue"]],
]

# %%
fig = make_subplots(
    rows=1, cols=2, subplot_titles=["Original Covariance Matrix", "Quasi-Diagonal (Reordered)"]
)
fig.add_trace(
    go.Heatmap(
        z=cov_original.values,
        x=cov_original.columns,
        y=cov_original.index,
        colorscale=cov_colorscale,
        zmid=0,
        showscale=False,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Heatmap(
        z=cov_reordered.values,
        x=sorted_symbols,
        y=sorted_symbols,
        colorscale=cov_colorscale,
        zmid=0,
        showscale=True,
    ),
    row=1,
    col=2,
)
# 显示文字：原始排序与准对角排序下的协方差矩阵
fig.update_layout(
    title="Covariance matrix in the original and the quasi-diagonal ordering",
    height=560,
    width=1100,
    margin=dict(l=90, r=90, b=110, t=100),
)
fig.update_xaxes(tickangle=45, tickfont_size=10, automargin=True)
fig.update_yaxes(tickfont_size=10, automargin=True)
# 显示文字：ETF 交易代码
fig.update_xaxes(title_text="ETF ticker", row=1, col=1)
fig.update_xaxes(title_text="ETF ticker", row=1, col=2)
fig.update_yaxes(title_text="ETF ticker", row=1, col=1)
# 显示文字：两张协方差热力图并排展示。左图使用原始顺序，右图经过准对角重排，较大的数值沿对角线聚成若干块。
show_plotly_with_alt(
    fig,
    "Two covariance heatmaps side by side, the original ordering on the left and the quasi-diagonal reordering on the right, in which the large values group into blocks along the diagonal.",
)

# %% [markdown]
# <a id="7-compute-hrp-weights"></a>
#
# ## 7. 计算 HRP 权重

# %%
# 计算 HRP 权重
hrp_weights = hrp_portfolio(returns)

# 创建权重 DataFrame
weights_df = pd.DataFrame(
    {
        "Symbol": returns.columns,
        "Name": [ETF_UNIVERSE.get(s, s) for s in returns.columns],
        "HRP Weight": hrp_weights,
    }
)
weights_df = weights_df.sort_values("HRP Weight", ascending=False)

# %%
# 可视化
# 显示文字：各 ETF 的 HRP 权重，按从高到低排列
fig = px.bar(
    weights_df,
    x="Name",
    y="HRP Weight",
    title="HRP weight per ETF, largest first",
    color="HRP Weight",
    color_continuous_scale=[COLORS["silver_muted"], COLORS["blue"]],
)
# 显示文字：组合权重
fig.update_layout(
    height=400,
    xaxis_tickangle=45,
    xaxis_title="ETF",
    yaxis_title="Portfolio weight",
    yaxis_tickformat=".0%",
)
# 显示文字：各 ETF 的 HRP 权重条形图，按从高到低排序。一只债券基金占据组合的大部分权重，其余资产的条形高度迅速下降。
show_plotly_with_alt(
    fig,
    "Bars of HRP weight per ETF, sorted from largest to smallest, with one bond fund holding the majority of the portfolio and the rest falling away sharply.",
)

# %% [markdown]
# <a id="where-that-concentration-comes-from"></a>
#
# ### 这种集中从何而来
#
# HRP 常被用来应对均值－方差优化产生的集中持仓。因此，当某项资产的权重占据绝对优势时，有必要解释其成因。这里的集中正是算法按定义计算的结果。
#
# 递归二分在每一层按数量将*已排序的资产列表*分成两半。切分点不取自联接树自身的簇边界，得到的两半可能与树状图上的簇不同。资金分配给两半时，各自份额与其簇的组合方差成反比。看两次切分就能理解其效果。


# %%
def trace_bisection(cov: np.ndarray, sorted_idx: list[int], columns, levels: int = 2) -> None:
    # 中文说明
    # 打印切分出的两个半组、各自的年化簇方差，以及相应的分配比例。
    """Print the halves, their annualized cluster variances, and the resulting split share."""
    clusters, depth = [sorted_idx], 0
    while clusters and depth < levels:
        next_clusters = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            mid = len(cluster) // 2
            left, right = cluster[:mid], cluster[mid:]
            left_var, right_var = cluster_variance(cov, left), cluster_variance(cov, right)
            alpha = 1 - left_var / (left_var + right_var)
            # 显示文字：在深度 `{depth}` 处切分：
            print(f"  split at depth {depth}:")
            # 显示文字：`{[columns[i] for i in left]}`
            #       年化簇方差为 `{left_var * 252:.4f}`，因此该组分得本分支资金的 `{alpha:.1%}`
            print(
                f"    {[columns[i] for i in left]}\n"
                f"      annualized cluster variance {left_var * 252:.4f} -> {alpha:.1%} of the branch"
            )
            # 显示文字：`{[columns[i] for i in right]}`
            #       年化簇方差为 `{right_var * 252:.4f}`，因此该组分得本分支资金的 `{1 - alpha:.1%}`
            print(
                f"    {[columns[i] for i in right]}\n"
                f"      annualized cluster variance {right_var * 252:.4f} -> {1 - alpha:.1%} of the branch"
            )
            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters
        depth += 1


# 显示文字：递归二分的前两层：
print("First two levels of the recursive bisection:")
trace_bisection(returns.cov().values, get_quasi_diagonal_order(link), list(returns.columns))
print()
# 显示文字：单一最大持仓权重：`{weights_df['HRP Weight'].max():.1%}`
print(f"Weight in the single largest holding: {weights_df['HRP Weight'].max():.1%}")
# 显示文字：前三大持仓的合计权重：`{weights_df['HRP Weight'].nlargest(3).sum():.1%}`
print(f"Weight in the three largest: {weights_df['HRP Weight'].nlargest(3).sum():.1%}")

# %% [markdown]
# 在两次切分中，低方差半组都取得了大部分资金，而且各层份额逐层相乘。最终债券和黄金占据组合大部，在这组资产内部，波动率最低的持仓又取得其中大部分资金。
#
# 这正是方差倒数配置按其定义运行的结果。HRP 同样会集中持仓，只是更偏向*低方差*资产，而非协方差逆矩阵碰巧偏好的资产。这样是否更好，要看估计窗口内较低的已实现方差能否比协方差逆矩阵更好地指引未来。下面的前推比较可以探讨这个问题，单凭静态示例无法回答。

# %% [markdown]
# <a id="8-comparison-hrp-vs-other-methods"></a>
#
# ## 8. 比较 HRP 与其他方法


# %%
def inverse_volatility_weights(returns: pd.DataFrame) -> np.ndarray:
    # 中文说明
    # 波动率倒数权重（风险平价）。
    """Inverse volatility (risk parity) weights."""
    vols = returns.std().values
    inv_vols = 1 / vols
    return inv_vols / inv_vols.sum()


# %% [markdown]
# <a id="equal-weight-baseline"></a>
#
# #### 等权基准


# %%
def equal_weights(n: int) -> np.ndarray:
    # 中文说明
    # 等权重。
    """Equal weights."""
    return np.ones(n) / n


# %% [markdown]
# <a id="minimum-variance-baseline"></a>
#
# #### 最小方差基准
#
# 仅做多的投影从 $w = \Sigma^{-1}\mathbf{1}/(\mathbf{1}^{\top}\Sigma^{-1}\mathbf{1})$ 开始，将负权重截为零，再对剩余资金重新归一化。


# %%
def minimum_variance_weights(returns: pd.DataFrame) -> np.ndarray:
    # 中文说明
    # 最小方差组合（不需要输入预期收益率）。
    """Minimum variance portfolio (no expected returns input)."""
    cov = returns.cov().values
    n = len(returns.columns)

    try:
        cov_inv = np.linalg.inv(cov)
        ones = np.ones(n)
        weights = cov_inv @ ones
        weights /= weights.sum()
        # 仅做多投影：先将负值截为零，再重新归一化，使权重之和为 1
        weights = np.clip(weights, 0, None)
        total = weights.sum()
        return weights / total if total > 0 else equal_weights(n)
    except np.linalg.LinAlgError:
        return equal_weights(n)


# %% [markdown]
# <a id="ledoit-wolf-shrinkage-baseline"></a>
#
# #### Ledoit-Wolf 收缩基准


# %%
def mvo_shrinkage_weights(returns: pd.DataFrame) -> np.ndarray:
    # 中文说明
    # 使用 Ledoit-Wolf 收缩的均值－方差优化。
    """MVO with Ledoit-Wolf shrinkage."""
    # 用 Ledoit-Wolf 收缩获得稳健的协方差估计
    lw = LedoitWolf().fit(returns)
    cov_shrunk = lw.covariance_

    # 用收缩后的协方差计算最小方差解
    n = len(returns.columns)
    try:
        cov_inv = np.linalg.inv(cov_shrunk)
        ones = np.ones(n)
        weights = cov_inv @ ones
        weights /= weights.sum()
        # 仅做多投影：先将负值截为零，再重新归一化，使权重之和为 1
        weights = np.clip(weights, 0, None)
        total = weights.sum()
        return weights / total if total > 0 else equal_weights(n)
    except np.linalg.LinAlgError:
        return equal_weights(n)


# %%
# 计算所有方法的权重
n_assets = len(returns.columns)

all_weights = pd.DataFrame(
    {
        "Symbol": returns.columns,
        "Name": [ETF_UNIVERSE.get(s, s) for s in returns.columns],
        "Equal": equal_weights(n_assets),
        "Inv Vol": inverse_volatility_weights(returns),
        "Min Var (LW)": mvo_shrinkage_weights(returns),
        "HRP": hrp_weights,
    }
)

# %%
# 可视化：比较权重
fig = go.Figure()

# 每种配置方法用一种颜色，沿用四种方法在全文中的排列顺序。等权是基准，用中性灰色；HRP 是本笔记本的研究对象，用主色。第 9 节的净值曲线沿用相同配色。
methods = ["Equal", "Inv Vol", "Min Var (LW)", "HRP"]
ALLOCATOR_COLORS = [COLORS["neutral"], COLORS["amber"], COLORS["copper"], COLORS["blue"]]

for method, color in zip(methods, ALLOCATOR_COLORS, strict=True):
    fig.add_trace(
        go.Bar(
            name=method,
            x=all_weights["Name"],
            y=all_weights[method],
            marker_color=color,
        )
    )

# 显示文字：四种配置方法下各 ETF 的组合权重
# 显示文字：组合权重
fig.update_layout(
    title="Portfolio weight per ETF under four allocators",
    barmode="group",
    xaxis_tickangle=45,
    xaxis_title="ETF",
    yaxis_title="Portfolio weight",
    yaxis_tickformat=".0%",
    height=500,
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
)
# 显示文字：分组条形图比较等权、波动率倒数、收缩最小方差和 HRP 下各 ETF 的组合权重。两种基于方差的方法把组合大部分资金配置给综合债券基金；等权组合中，各资产的条形等高。
show_plotly_with_alt(
    fig,
    "Grouped bars of portfolio weight per ETF for equal weight, inverse volatility, shrinkage "
    "minimum variance and HRP. The two variance-based allocators put the bulk of the "
    "portfolio in the aggregate bond fund, while the equal-weight bars sit at the same "
    "height across the universe.",
)

# %% [markdown]
# <a id="9-walk-forward-backtest-with-ml-predictions"></a>
#
# ## 9. 结合机器学习预测的前推回测
#
# 前几节展示了给定协方差矩阵时，HRP *如何*分配资金。现在把它放进一个更接近实践的交易策略：
#
# 1. 加载 ETF 案例的 GBM 前推预测（第 12 章）。
# 2. 在每个再平衡日，使用当时最新可用的预测*选出*排名前 $N$ 的资产。
# 3. 对选出的子集应用 HRP 和其他方法，仅用历史收益率估计协方差。
#
# 选资产由前推验证信号驱动，而配置器只能使用截至再平衡日可得的信息。目标配置自下一根 K 线起生效。

# %% [markdown]
# 资产选择使用 ETF 案例中验证集信息系数（IC）最高的 GBM 所产生的前推验证预测。HRP 本身只需要协方差矩阵。预测决定各配置器为*哪些*资产分配仓位，不属于配置器输入；所有配置器使用完全相同的入选名单。
#
# 运行时从 `case_studies/etfs/run_log/registry.db` 找出验证 IC 最高的 GBM 检查点。代码未写死 `prediction_hash`，因此重跑 GBM 参数扫描后，输入对比实验的预测会自动随结果更新，无须修改本笔记本。
#
# 模型注册表在验证数据上排名并评估，因此下面展示的是配置方法在选模环节已经见过的样本上的行为，不能作为样本外表现估计。

# %%
etf_case_dir = get_case_study_dir("etfs")
etf_registry_path = etf_case_dir / "run_log" / "registry.db"
etf_registry_sha256 = hashlib.sha256(etf_registry_path.read_bytes()).hexdigest()
prediction_index = load_prediction_index(
    "etfs",
    label="fwd_ret_21d",
    split="validation",
    family="gbm",
    case_dir=etf_case_dir,
)
if prediction_index.is_empty():
    raise RuntimeError("No registered ETF GBM validation predictions are available")
best_ic = prediction_index["ic_mean"][0]
if best_ic is None or not np.isfinite(best_ic):
    raise RuntimeError("The leading ETF GBM validation prediction has no finite IC")
leaders = prediction_index.filter((pl.col("ic_mean") - best_ic).abs() <= 1e-12)
if leaders.height != 1:
    hashes = leaders["prediction_hash"].to_list()
    raise RuntimeError(f"Ambiguous best-IC ETF GBM predictions: {hashes}")
best_gbm = leaders.row(0, named=True)
ETF_GBM_PRED_HASH = best_gbm["prediction_hash"]

# %% [markdown]
# 验证选中的预测 Parquet 文件，并记录不可变的输入哈希值。

# %%
PRED_PATH = etf_case_dir / "run_log" / "predictions" / ETF_GBM_PRED_HASH / "predictions.parquet"
if not PRED_PATH.exists():
    raise FileNotFoundError(
        f"Resolved best-IC GBM hash {ETF_GBM_PRED_HASH} (config={best_gbm['config_name']}) "
        f"has no predictions parquet at {PRED_PATH}. Re-run case_studies/etfs/07_gbm.py."
    )
# 显示文字：已定位最佳 IC 的 GBM：哈希=`{ETF_GBM_PRED_HASH}`，配置=`{best_gbm['config_name']}`，IC=`{best_gbm['ic_mean']:.4f}`
print(
    f"Resolved best-IC GBM: hash={ETF_GBM_PRED_HASH}, config={best_gbm['config_name']}, "
    f"IC={best_gbm['ic_mean']:.4f}"
)
# 显示文字：ETF 模型注册表 SHA-256：`{etf_registry_sha256}`
print(f"ETF registry SHA-256: {etf_registry_sha256}")
# 显示文字：预测 Parquet 文件 SHA-256：`{hashlib.sha256(PRED_PATH.read_bytes()).hexdigest()}`
print(f"Prediction parquet SHA-256: {hashlib.sha256(PRED_PATH.read_bytes()).hexdigest()}")

upstream_preds = pl.read_parquet(PRED_PATH).select("timestamp", "symbol", "prediction")
# 显示文字：已加载 ETF 的 GBM 预测：`{upstream_preds.height:,}` 行，`{upstream_preds['symbol'].n_unique()}` 个代码，`{upstream_preds['timestamp'].min()}` 至 `{upstream_preds['timestamp'].max()}`
print(
    f"Loaded ETF GBM predictions: {upstream_preds.height:,} rows, "
    f"{upstream_preds['symbol'].n_unique()} symbols, "
    f"{upstream_preds['timestamp'].min()} to {upstream_preds['timestamp'].max()}"
)


# %% [markdown]
# <a id="asset-selection-rule"></a>
#
# ### 资产选择规则
#
# 每个再平衡日通过截至该时点的关联（as-of join）取得各证券代码最近可用的预测，仅在固定教学范围内排名，并选择前 $N$ 项。如果当天尚无可用预测（例如早于第一折前推验证），则返回空列表，跳过本次再平衡。


# %%
def select_top_assets(
    date: pd.Timestamp,
    full_returns: pd.DataFrame,
    predictions: pl.DataFrame,
    top_n: int,
) -> list[str]:
    # 中文说明
    # 按 `date` 当时可得的最新 GBM 预测，选择排名前 N 的资产。
    #
    # Polars 的 `group_by` 不保证行顺序。如果第 N 名附近出现并列，不同运行可能选出不同的资产。这里用证券代码作第二排序键，使选择可复现。
    """Select top-N assets by latest available GBM prediction at `date`.

    Polars `group_by` does not guarantee row order, and ties at the top-N
    cutoff would otherwise produce non-deterministic selections across runs.
    We secondary-sort by symbol so the selection is reproducible.
    """
    as_of = predictions.filter(pl.col("timestamp") <= date)
    if as_of.is_empty():
        return []
    latest = (
        as_of.sort("timestamp")
        .group_by("symbol")
        .agg(pl.col("prediction").last())
        .filter(pl.col("symbol").is_in(full_returns.columns.to_list()))
        .filter(pl.col("prediction").is_finite())
        .sort(["prediction", "symbol"], descending=[True, False])
    )
    return latest.head(top_n)["symbol"].to_list()


# %% [markdown]
# <a id="guarding-against-a-covariance-the-allocator-cannot-use"></a>
#
# ### 防范配置器无法使用的协方差矩阵
#
# 将入选资产权重映射回全投资范围前，先验证各配置器生成的仅做多权重。若协方差矩阵奇异或权重向量无效，则明确回退为等权，并将该方法的回退计数加一。


# %%
def allocate_selected_assets(
    full_columns: pd.Index,
    top_assets: list[str],
    selected_returns: pd.DataFrame,
    allocation_fn,
    method: str = "allocator",
    date: pd.Timestamp | None = None,
) -> pd.Series:
    # 中文说明
    # 将有效的入选资产权重映射到全投资范围；若回退到等权，显式报告。
    """Map valid selected weights to the full universe, with a reported equal-weight fallback."""
    weights = pd.Series(0.0, index=full_columns)
    try:
        alloc_weights = np.asarray(allocation_fn(selected_returns), dtype=float)
        if alloc_weights.shape != (len(top_assets),):
            raise ValueError(
                f"allocator returned shape {alloc_weights.shape}, expected {(len(top_assets),)}"
            )
        if not np.isfinite(alloc_weights).all() or (alloc_weights < 0).any():
            raise ValueError("allocator returned non-finite or negative weights")
        total = alloc_weights.sum()
        if total <= 0:
            raise ValueError("allocator returned non-positive total weight")
        alloc_weights = alloc_weights / total
        for asset, weight in zip(top_assets, alloc_weights, strict=False):
            weights[asset] = weight
    except (np.linalg.LinAlgError, ValueError) as exc:
        warnings.warn(
            f"{method} singular/invalid for {len(top_assets)} assets at {date}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        fallback_count[method] = fallback_count.get(method, 0) + 1
        for asset in top_assets:
            weights[asset] = 1.0 / len(top_assets)
    return weights


# %% [markdown]
# <a id="rebalance-decision"></a>
#
# ### 再平衡决策
#
# 根据截至决策时点的历史收益和注册表中最新可用的预测生成目标。返回 `None` 将延续原目标，避免把信号出现前的基准收益计入结果。


# %%
def rebalance_target(
    returns: pd.DataFrame,
    predictions: pl.DataFrame,
    date: pd.Timestamp,
    allocation_fn,
    top_n: int,
    lookback: int,
    method: str,
    min_history: int,
) -> pd.Series | None:
    # 中文说明
    # 返回在 `date` 当天决定的目标；历史数据或信号不足时返回 None。
    """Return the target decided at `date`, or None when history/signal is unavailable."""
    loc = returns.index.get_loc(date)
    hist_returns = returns.iloc[max(0, loc - lookback) : loc]
    if len(hist_returns) < min_history:
        return None
    top_assets = select_top_assets(date, returns, predictions, top_n)
    if len(top_assets) < 2:
        return None
    return allocate_selected_assets(
        returns.columns,
        top_assets,
        hist_returns[top_assets],
        allocation_fn,
        method=method,
        date=date,
    )


# %% [markdown]
# <a id="walk-forward-backtest-engine"></a>
#
# ### 前推回测引擎


# %%
def walk_forward_backtest(
    returns: pd.DataFrame,
    allocation_fn,
    predictions: pl.DataFrame,
    lookback: int,
    rebalance_freq: str,
    top_n: int,
    min_history: int,
    method: str = "allocator",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # 中文说明
    # 在两次月末决策之间持有仓位，允许权重随收益自然漂移。
    """Hold positions between month-end decisions and let weights drift with returns."""
    rebalance_dates = set(returns.groupby(returns.index.to_period(rebalance_freq)).tail(1).index)
    portfolio_returns, target_history = [], []
    current_weights = pending_target = None
    for date in returns.index:
        # 在前一交易日收盘时确定的目标，成为下一交易日开盘时的配置。
        if pending_target is not None:
            current_weights = pending_target
            pending_target = None
        if current_weights is not None:
            asset_returns = returns.loc[date]
            daily_ret = float((asset_returns * current_weights).sum())
            portfolio_returns.append({"date": date, "return": daily_ret})
            end_values = current_weights * (1.0 + asset_returns)
            current_weights = end_values / end_values.sum()
        if date in rebalance_dates:
            target = rebalance_target(
                returns, predictions, date, allocation_fn, top_n, lookback, method, min_history
            )
            if target is not None:
                pending_target = target
                target_history.append(
                    {"date": date, **{f"w_{s}": target[s] for s in returns.columns}}
                )

    return (
        pd.DataFrame(portfolio_returns).set_index("date"),
        pd.DataFrame(target_history).set_index("date"),
    )


# %% [markdown]
# 回测由四个设置决定，所有配置器使用相同设置。`LOOKBACK` 指定估计协方差所用的回看历史，此处为一年的交易日。对五只入选资产而言，样本量远多于所需。`TOP_N` 指定预测每月从十五只资产中选出多少只，是判断此处资产数与观测数之比是否接近 HRP 设计情形的关键。`REBALANCE_FREQ` 指定在月末决策，即每年十二次，其间持仓不动。`MIN_HISTORY` 是配置器可用于决定仓位的最短历史窗口；若低于该值就跳过再平衡，以免用过少样本估计。

# %%
LOOKBACK = 252
TOP_N = 5
REBALANCE_FREQ = "M"
MIN_HISTORY = 60

allocation_methods = {
    "Equal Weight": lambda r: equal_weights(len(r.columns)),
    "Inverse Volatility": inverse_volatility_weights,
    "Min Variance (LW)": mvo_shrinkage_weights,
    "HRP": hrp_portfolio,
}

results = {}
weights_all = {}

# 显示文字：正在运行前推回测……
print("Running walk-forward backtests...")
for name, alloc_fn in allocation_methods.items():
    print(f"  {name}...")
    ret_df, w_df = walk_forward_backtest(
        returns=returns,
        allocation_fn=alloc_fn,
        predictions=upstream_preds,
        lookback=LOOKBACK,
        rebalance_freq=REBALANCE_FREQ,
        top_n=TOP_N,
        method=name,
        min_history=MIN_HISTORY,
    )
    results[name] = ret_df["return"]
    weights_all[name] = w_df

# 显示文字：所有回测已完成
print("All backtests complete")

# 合并为 DataFrame
portfolio_returns = pd.DataFrame(results)


# %% [markdown]
# <a id="gross-backtest-metrics"></a>
#
# ### 扣费前回测指标
#
# 向量化比较将配置效应单独列出，未扣除实施成本。在业绩旁同时报告换手率。下文的执行对照采用已声明的佣金与滑点假设，在下一根 K 线成交。


# %%
def _weights_wide_to_long(weights_df: pd.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 将完整的目标权重矩阵转为标准的时间戳、证券代码、权重三列格式。
    """Convert dense target weights to canonical timestamp/symbol/weight format."""
    wide = weights_df.reset_index()
    ts_col = wide.columns[0]
    wide = wide.rename(columns={ts_col: "timestamp"})
    long = wide.melt(id_vars=["timestamp"], var_name="symbol", value_name="weight")
    long["symbol"] = long["symbol"].str.replace("w_", "", regex=False)
    return pl.from_pandas(long[["timestamp", "symbol", "weight"]]).sort(["timestamp", "symbol"])


# %% [markdown]
# 为每种配置方法计算指标。完整的月末目标权重保留新建持仓和权重明确置零的平仓记录，然后才按证券代码计算权重差以衡量换手。

# %%
allocator_metrics: dict[str, dict] = {}
metrics_list = []
for name in portfolio_returns.columns:
    returns_arr = portfolio_returns[name].to_numpy()
    monthly_targets = weights_all[name]
    weights_long = _weights_wide_to_long(monthly_targets)
    m = compute_allocator_metrics(
        pl.Series("returns", returns_arr),
        weights_df=weights_long,
        ann_factor=np.sqrt(252),
    )
    allocator_metrics[name] = m
    finite = returns_arr[np.isfinite(returns_arr)]
    annual_vol = float(np.nanstd(finite, ddof=1) * np.sqrt(252)) if finite.size > 1 else 0.0
    metrics_list.append(
        {
            "Method": name,
            "Annual Return": m["annual_return"],
            "Annual Vol": annual_vol,
            "Sharpe Ratio": m["sharpe"],
            "Max Drawdown": m["max_drawdown"],
            "Calmar Ratio": m["calmar"],
            "Avg Turnover": m["avg_turnover"],
        }
    )

# %%
metrics_df = pd.DataFrame(metrics_list)
metrics_df = metrics_df[
    [
        "Method",
        "Annual Return",
        "Annual Vol",
        "Sharpe Ratio",
        "Max Drawdown",
        "Calmar Ratio",
        "Avg Turnover",
    ]
]
metrics_df.round(4)

# %% [markdown]
# <a id="scheduled-weight-strategy"></a>
#
# ### 按计划提交权重的策略
#
# 此适配器将笔记本的目标权重时间表转换为 `ml4t-backtest` 所要求的事件驱动策略接口。


# %%
class ScheduledWeightStrategy(Strategy):
    def __init__(self, weights_long: pl.DataFrame, allow_short: bool):
        self.executor = TargetWeightExecutor(
            config=RebalanceConfig(
                min_trade_value=100.0,
                min_weight_change=0.001,
                allow_fractional=True,
                allow_short=allow_short,
            )
        )
        self._targets_by_ts: dict[pd.Timestamp, dict[str, float]] = {}
        for row in weights_long.iter_rows(named=True):
            ts = pd.Timestamp(row["timestamp"]).tz_localize(None)
            self._targets_by_ts.setdefault(ts, {})
            self._targets_by_ts[ts][str(row["symbol"])] = float(row["weight"])

    def on_data(self, timestamp, data, context, broker):
        ts = pd.Timestamp(timestamp).tz_localize(None)
        targets = self._targets_by_ts.get(ts)
        if not targets:
            return
        targets = {asset: weight for asset, weight in targets.items() if asset in data}
        if targets:
            self.executor.execute(targets, data, broker)


# %% [markdown]
# <a id="restating-the-schedule-in-the-form-the-engine-reads"></a>
#
# ### 将目标时间表整理成引擎可读取的形式
#
# 将宽表形式的月度目标配置转换为执行引擎所需的长表价格与目标数据。保留零目标，显式表示清仓。

# %%
bridge_method = "HRP" if "HRP" in weights_all else next(iter(weights_all))
weights_long = _weights_wide_to_long(weights_all[bridge_method]).with_columns(
    pl.col("timestamp").cast(pl.Datetime("us"))
)
allow_short_engine = (
    weights_long.filter(pl.col("weight") < 0).height > 0 if not weights_long.is_empty() else False
)

prices_panel = pl.from_pandas(close_prices.reset_index())
ts_col = prices_panel.columns[0]
if ts_col != "timestamp":
    prices_panel = prices_panel.rename({ts_col: "timestamp"})
prices_long = (
    prices_panel.unpivot(index="timestamp", variable_name="symbol", value_name="close")
    .with_columns(
        [
            pl.col("timestamp").cast(pl.Datetime("us")),
            pl.col("close").alias("open"),
            pl.col("close").alias("high"),
            pl.col("close").alias("low"),
            pl.lit(1_000_000).alias("volume"),
        ]
    )
    .sort(["timestamp", "symbol"])
)

# %% [markdown]
# <a id="run-the-execution-aware-backtest"></a>
#
# ### 运行考虑执行过程的回测
#
# 按相同目标权重重放，计入佣金和滑点，订单在下一根 K 线成交。合成的开高低收价格均等于日收盘价，因此该对照用于核对账务与时序，无法模拟日内成交质量。

# %%
engine = Engine(
    feed=DataFeed(prices_df=prices_long),
    strategy=ScheduledWeightStrategy(weights_long, allow_short=allow_short_engine),
    config=BacktestConfig(
        initial_cash=100_000.0,
        execution_mode=ExecutionMode.NEXT_BAR,
        commission_type=CommissionType.PERCENTAGE,
        commission_rate=0.0005,
        slippage_type=SlippageType.PERCENTAGE,
        slippage_rate=0.0005,
        allow_short_selling=allow_short_engine,
    ),
)

# %% [markdown]
# <a id="compare-engine-and-vectorized-returns"></a>
#
# ### 比较引擎收益与向量化收益
#
# 对照检验事件驱动回测能否保留向量化前推回测所呈现的相对排名和风险特征。

# %%
engine_daily = (
    engine.run()
    .to_daily_pnl()
    .select(
        pl.col("date").cast(pl.Datetime("us")).alias("date"),
        pl.col("return_pct").alias("engine_return"),
    )
)
vectorized_daily = pl.DataFrame(
    {
        "date": pl.Series(portfolio_returns.index.to_list()).cast(pl.Datetime("us")),
        "vectorized_return": portfolio_returns[bridge_method].to_numpy(),
    }
)

bridge = (
    vectorized_daily.join(engine_daily, on="date", how="inner")
    .drop_nulls(["vectorized_return", "engine_return"])
    .sort("date")
)

vec_summary = PortfolioAnalysis(returns=bridge["vectorized_return"], periods_per_year=252)
eng_summary = PortfolioAnalysis(returns=bridge["engine_return"], periods_per_year=252)
vec_stats = vec_summary.compute_summary_stats()
eng_stats = eng_summary.compute_summary_stats()

# 显示文字：执行对照（`{bridge_method}` 前推回测）：
print(f"\nExecution bridge ({bridge_method} walk-forward):")
# 显示文字：向量化夏普比率=`{vec_stats.sharpe_ratio:.3f}`，引擎夏普比率=`{eng_stats.sharpe_ratio:.3f}`
print(
    f"  Vectorized Sharpe={vec_stats.sharpe_ratio:.3f}, Engine Sharpe={eng_stats.sharpe_ratio:.3f}"
)
# 显示文字：向量化最大回撤=`{vec_stats.max_drawdown:.2%}`，引擎最大回撤=`{eng_stats.max_drawdown:.2%}`
print(f"  Vectorized MaxDD={vec_stats.max_drawdown:.2%}, Engine MaxDD={eng_stats.max_drawdown:.2%}")

# %%
# 净值曲线
cumulative = (1 + portfolio_returns).cumprod()

fig = go.Figure()

for col, color in zip(cumulative.columns, ALLOCATOR_COLORS, strict=True):
    fig.add_trace(
        go.Scatter(
            x=cumulative.index,
            y=cumulative[col],
            mode="lines",
            name=col,
            line=dict(color=color, width=2 if col == "HRP" else 1.5),
        )
    )

fig.add_hline(y=1.0, line_dash="dot", line_color=COLORS["neutral"])

# 显示文字：同一月度入选名单下四种配置方法的扣费前表现
# 显示文字：日期
# 显示文字：初始 1 美元的净值
fig.update_layout(
    title="Four allocators over the same monthly selection, gross of costs",
    xaxis_title="Date",
    yaxis_title="Growth of $1",
    height=500,
)
# 显示文字：前推回测中四条初始一美元的净值路径，每种方法一条。约在 2018 年前走势相近，之后分成两组：等权与波动率倒数在上，收缩最小方差与 HRP 在下，均于 2020 年初大幅下跌。
show_plotly_with_alt(
    fig,
    "Four growth-of-one-dollar paths from the walk-forward backtest, one per allocation "
    "method. They track each other until about 2018 and then separate into two pairs, equal "
    "weight and inverse volatility above, shrinkage minimum variance and HRP below, each "
    "falling sharply in early 2020.",
)

# %% [markdown]
# <a id="10-the-hrp-series-on-its-own-terms"></a>
#
# ## 10. 单独考察 HRP 收益序列
#
# 上表横向比较配置方法，下方仪表板则从投资者角度单独考察 HRP：与 SPY 对照的累计净值、水下曲线、滚动夏普比率和月度收益网格。指标基于与上表相同的收益序列，因此二者仅有舍入差异；这里补充的是汇总统计量背后的实际路径。

# %%
hrp_returns_series = portfolio_returns["HRP"].dropna()
spy_returns_series = returns["SPY"].reindex(hrp_returns_series.index).dropna()
common_idx = hrp_returns_series.index.intersection(spy_returns_series.index)

hrp_analysis = PortfolioAnalysis(
    returns=hrp_returns_series.loc[common_idx].to_numpy(),
    benchmark=spy_returns_series.loc[common_idx].to_numpy(),
    dates=common_idx,
    risk_free=0.0,
    periods_per_year=252,
)

hrp_tear_sheet = create_portfolio_dashboard(hrp_analysis)

for dashboard_figure in hrp_tear_sheet.figures.values():
    dashboard_figure.update_layout(
        paper_bgcolor=COLORS["bg_light"],
        plot_bgcolor=COLORS["bg_light"],
        font_color=COLORS["neutral"],
    )

rolling_beta_figure = hrp_tear_sheet.figures["Rolling Beta"]
rolling_beta_figure.update_layout(margin=dict(l=60, r=90, t=40, b=40))
_ = rolling_beta_figure.update_annotations(x=0.995, xanchor="right")

# %% [markdown]
# `hrp_tear_sheet.show()` 会先呈现指标区块，再对九幅图逐一调用 `fig.show()`，这样发布的 PNG 均无替代文字，使用屏幕阅读器的人无法获知图中内容。改为逐幅显示相同内容，即可为每张图附上具体的图像说明。

# %%
DASHBOARD_ALT = {
    "Cumulative Returns": (
        "Cumulative return of the HRP portfolio and of the SPY benchmark against date, the "
        "benchmark drawn dashed and finishing well above the portfolio."
    ),
    "Drawdown": (
        "The HRP portfolio's underwater curve against date, filled to zero, showing the "
        "percentage below its own running peak, with the deepest point marked in March 2020."
    ),
    "Rolling Sharpe Ratio": (
        "Two lines of rolling Sharpe ratio against date, over sixty-three and two hundred and "
        "fifty-two sessions, the shorter window swinging more widely than the longer one."
    ),
    "Rolling Volatility": (
        "Three lines of annualized rolling volatility against date, over twenty-one, "
        "sixty-three and two hundred and fifty-two sessions."
    ),
    "Rolling Beta": (
        "Rolling beta of the HRP portfolio against SPY, plotted against date and shaded down "
        "to zero, with a dashed reference line at the market's own beta."
    ),
    "Annual Returns": (
        "Bars of the HRP portfolio's annual return by calendar year, with the benchmark's "
        "annual return marked as points and a line at zero."
    ),
    "Monthly Returns Heatmap": (
        "Heatmap of monthly return, years down the vertical axis and calendar months across "
        "with a compounded annual column at the right, each cell labelled with its return and "
        "coloured from red for losses to green for gains."
    ),
    "Returns Distribution": (
        "Histogram of the HRP portfolio's daily returns with a fitted normal density drawn "
        "over it and vertical reference lines in the left tail."
    ),
    "Top Drawdowns": (
        "Horizontal bars of drawdown depth for the five deepest episodes, one bar per episode, "
        "ordered deepest at the top and annotated with the depth reached."
    ),
}

display(HTML(f"<pre>{hrp_tear_sheet.metrics.summary()}</pre>"))
for figure_name, dashboard_figure in hrp_tear_sheet.figures.items():
    show_plotly_with_alt(dashboard_figure, DASHBOARD_ALT[figure_name])

# %%
# HTML 交付：将相同内容写入单个独立文件。
output_dir = get_output_dir(17, "hrp")
output_dir.mkdir(parents=True, exist_ok=True)
hrp_tear_sheet_path = output_dir / "hrp_tear_sheet.html"
hrp_tear_sheet.save_html(hrp_tear_sheet_path, include_plotlyjs="cdn")
# 显示文字：HRP 业绩分析报告已保存至：`{output_dir.name}`/`{hrp_tear_sheet_path.name}`
print(f"HRP tear sheet saved: {output_dir.name}/{hrp_tear_sheet_path.name}")
# 显示文字：已嵌入的图形：`{list(hrp_tear_sheet.figures.keys())}`
print(f"  Figures embedded: {list(hrp_tear_sheet.figures.keys())}")

# %% [markdown]
# <a id="11-weight-evolution-in-strategy-context"></a>
#
# ## 11. 策略运行过程中权重的变化
#
# 分析前推回测期间提交的 HRP 目标如何变化。组合持续持有每次配置，直至下一次月末决策，因此实际权重会在两个目标之间漂移。

# %%
# 绘制实际回测中的 HRP 权重变化
hrp_weights_hist = weights_all.get("HRP", pd.DataFrame())

if not hrp_weights_hist.empty:
    # 获取权重列
    weight_cols = [c for c in hrp_weights_hist.columns if c.startswith("w_")]

    fig = go.Figure()

    # 显示平均权重最大的资产
    avg_weights = hrp_weights_hist[weight_cols].mean().sort_values(ascending=False)
    top_cols = avg_weights.head(6).index.tolist()

    for col in top_cols:
        symbol = col.replace("w_", "")
        fig.add_trace(
            go.Scatter(
                x=hrp_weights_hist.index,
                y=hrp_weights_hist[col],
                mode="lines",
                name=ETF_UNIVERSE.get(symbol, symbol),
                line_shape="hv",
            )
        )

    # 显示文字：平均持仓权重前六名资产的月度 HRP 目标权重
    # 显示文字：日期
    # 显示文字：权重
    fig.update_layout(
        title="Monthly HRP target weight for the six largest average holdings",
        xaxis_title="Date",
        yaxis_title="Weight",
        height=450,
    )
    # 显示文字：平均 HRP 目标权重最大的六只资产随日期变化的阶梯线。月末决策之间目标保持不变，入选集合改变时出现跳变。
    show_plotly_with_alt(
        fig,
        "Step lines of the six largest average HRP target weights against date, each holding flat between month-end decisions and jumping when the selected set changes.",
    )
else:
    # 显示文字：没有可用的 HRP 权重
    print("No HRP weights available")

# %% [markdown]
# 阶梯线仅展示提交的目标。两次月末决策之间，实际投资组合权重随资产收益漂移。向量化路径与执行引擎都不会在月内重置权重。

# %% [markdown]
# <a id="12-reading-the-result"></a>
#
# ## 12. 解读结果
#
# 上面的比较是本笔记本给出的证据。下面解读实际结果，而非复述对 HRP 的理论预期。解读要看两列：决定配置器排名的夏普比率，以及每种方法取得该表现所需的换手率。

# %%
ranked = metrics_df.sort_values("Sharpe Ratio", ascending=False).reset_index(drop=True)
ranked.index = pd.RangeIndex(1, len(ranked) + 1, name="Rank by Sharpe")

# 显示文字：教学投资范围内的资产数：`{n_assets}`
print(f"Assets in the teaching universe: {n_assets}")
# 显示文字：各配置器据以确定仓位的估计窗口：`{LOOKBACK}` 个交易日
print(f"Estimation window each allocator sizes from: {LOOKBACK} sessions")
# 显示文字：每月入选资产数：`{TOP_N}`
print(f"Assets selected each month: {TOP_N}")
ranked[["Method", "Sharpe Ratio", "Annual Vol", "Avg Turnover"]].round(4)

# %% [markdown] tags=["results"]
# 解读排名时，要联系各配置器所需估计的对象，这是四种方法的核心区别。等权无须估计任何参数，波动率倒数需要为每项资产估计一个方差。HRP 先根据相关性建树并排序，再于每次二分时比较两半各自的簇方差。`cluster_variance` 在相应子矩阵上按 $w^\top \Sigma w$ 计算簇方差，因而非对角元素也会影响权重。Ledoit-Wolf 收缩最小方差则使用整个矩阵并求逆。
#
# 估计更多参数是否值得，取决于估计质量。本例中的资产数与观测数之比并不利于显示复杂方法的优势。HRP 的理由是：对噪声较大的协方差矩阵求逆会放大估计误差，尤其是在估计严重欠定、资产数接近或超过观测数时。这里恰好相反，五只入选资产有 252 个日频观测，样本协方差矩阵条件良好，求逆结果未被噪声主导。HRP 的设计情形未在本例中检验，所以无论 HRP 排名如何，都无法从这张表推断它在该情形中的表现。
#
# HRP 从不对矩阵求逆，这正是人们选择它的性质：无论矩阵条件如何它都能给出权重；当资产数超过观测数时，求逆已经没有唯一解。
#
# 换手率列还提供了另一种解读，而且换一段样本时这一区分依然成立。人们常说聚类能让配置更稳定，原则上可用这一列检验，但它同时衡量了两件事。每种方法都要为每月从十五只资产中重新挑选五只付出换手；对于继续入选的资产，其自行调整仓位的规则又会产生换手。等权一行展示了完全不作主动仓位取舍的配置器执行该选股时间表所需的换手。它是参照值，并非其他三种方法的下限：替换成本取决于被替换持仓的权重，所以集中配置的重新选股成本有其自身的数值，并不等于等权成本再加一个差额。
#
# <a id="what-is-true-regardless-of-the-ranking"></a>
#
# ### 不论排名如何都成立的性质
#
# 以下性质由算法本身决定，在任何给定样本中的排名下都成立：
#
# - 它从不对协方差矩阵求逆，因此对于任意 $N$ 和 $T$ 都能给出权重，包括最小方差优化没有唯一解的 $N > T$ 情形。
# - 它无须预测预期收益率。所有输入都是二阶矩信息。
# - 权重由相关层次结构与方差决定，因此可以追溯至具体的一次切分，第 7 节已经作了演示。
#
# <a id="what-this-notebook-cannot-tell-you"></a>
#
# ### 本笔记本无法回答什么
#
# 本例仅考察一个投资范围、一段样本和一个估计窗口，并在验证数据上评估资产选择步骤。这些条件下的排名只说明本次运行的情况。HRP 旨在发挥作用的情形，即资产数相对观测数很多，并未在此检验；本例同样不能充当反对它在该情形下适用的证据。


# %% [markdown]
# <a id="how-often-an-allocator-had-to-fall-back"></a>
#
# ### 各配置方法回退了多少次
#
# 当配置函数抛出异常（例如协方差矩阵奇异），前推回测退回等权并将计数器加一。

# %%
# 显示文字：投资范围内的资产数：`{n_assets}`
print(f"Assets in universe: {n_assets}")
# 显示文字：回测中实际持有投资的期间：`{portfolio_returns.index[0].date()}` 至 `{portfolio_returns.index[-1].date()}`
print(
    f"Invested backtest period: {portfolio_returns.index[0].date()} "
    f"to {portfolio_returns.index[-1].date()}"
)
# 显示文字：资产选择：ETF 的 GBM 前推预测（哈希 `{ETF_GBM_PRED_HASH}`）
print(f"Asset selection: ETF GBM walk-forward predictions (hash {ETF_GBM_PRED_HASH})")
if fallback_count:
    # 显示文字：配置器回退次数（协方差奇异或无效）：
    print("Allocator fallbacks (singular/invalid covariance):")
    for method_name, count in sorted(fallback_count.items()):
        print(f"  {method_name}: {count}")
else:
    # 显示文字：配置器回退：未触发
    print("Allocator fallbacks: none triggered")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **HRP 以排序和递归切分替代矩阵求逆。** 它仍依赖估计的相关性与方差，因此只能减轻估计误差带来的影响，无法消除它。
# 2. **当估计问题欠定时，避免求逆才真正显示优势。** 五只资产有 252 个观测，本例不属于该情形，因此这次比较并未实际检验选择 HRP 的那项特性。资产数接近或超过样本长度时，使用它的理由最强，本例未测试这种情形。
# 3. **HRP 同样会集中配置，尤其是低方差资产。** 第 7 节将单只债券基金占过半权重追溯到连续两次方差倒数切分。按风险配置并不能保证充分分散。
# 4. **换手率合并计量换股与仓位调整，表中没有任何一列将两者拆开。** 每种配置器都要替换月度信号剔除的资产，并为继续入选的资产按自身规则调仓。等权展示了不主动调整相对仓位的配置器执行这一时间表的代价，可充当参照，却并非其他方法的下限，因为替换成本取决于被替换的权重。因此，HRP 与等权的换手率差异能提供有关稳定性的线索，无法直接度量稳定性。
# 5. **比较结果受三项条件限制。** 事后固定选出的 15 只 ETF、向量化路径未扣费，以及用验证数据排名确定的选择信号。结果描述配置行为，不能当作样本外估计。
# 6. **交易时序和成本需要单独的证据。** 目标使用截至各决策日的收益数据，于下一根 K 线生效；执行对照展示了佣金和滑点对向量化结果的影响。
#
# **下一篇**：[`07_conformal_position_sizing`](07_conformal_position_sizing.ipynb) 将根据预测区间的宽度
# 来确定仓位大小，而无需协方差矩阵。
