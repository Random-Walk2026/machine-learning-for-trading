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
# <a id="mean-variance-optimization-and-why-its-answer-is-so-unstable"></a>
#
# # 均值－方差优化，以及它的解为何如此不稳定
#
# **运行环境**：从仓库根目录执行 `uv run`
#
# <a id="purpose"></a>
#
# ## 目的
# 马科维茨的结论是，对于任一风险水平，都有一个预期收益率最高的组合。给定各资产的预期收益率及资产之间的协方差，就可以求出这个组合。解是精确的，数学本身没有争议。争议在于我们能否把这两项输入估计得足够准确，使计算结果真正有意义。
#
# 本笔记本从零构建整个框架，包括可行域、有效前沿、最大夏普比率解与最小方差解，然后执行决定这些方法是否有用的检验：用一个时期估计输入，固定所得权重，再将它们应用于后续时期。同时运行三种完全不需要预期收益估计的启发式方法，形成真正有意义的对照。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 在仅做多、全额投资的约束下，分别求出风险调整后收益最高和风险最低的投资组合。
# - 绘出可实现的风险－收益组合，以及界定该区域的边界曲线。
# - 衡量协方差矩阵对其输入微小变化的敏感性，将这个数字理解为对优化器输出可靠性的警示，而不只是矩阵本身的一项性质。
# - 在一个窗口估计全部输入、固定权重，再用后续窗口评分，与所需估计量更少的基准方法比较。
#
# <a id="book-reference"></a>
#
# ## 教材对应内容
# 第 17 章第 17.5 节（均值－方差优化与马科维茨诅咒）。
#
# <a id="prerequisites"></a>
#
# ## 先修知识
#
# - 标准数据集中的 ETF 日频价格。

# %% [markdown]
# <a id="the-mean-variance-framework"></a>
#
# ## 均值－方差框架
#
# **现代投资组合理论**求解使给定预期收益下波动率最低的权重，等价地，也可以求给定波动率下预期收益最高的权重。需要三类输入：每项资产的预期收益率和波动率，以及每对资产之间的协方差。
#
# 分散化之所以奏效，是因为组合收益方差取决于各资产间的协方差。加入相关性不完全为一的资产，可使组合方差低于各资产方差的加权平均。给定组合权重向量 $\omega$ 和协方差矩阵 $\Sigma$，组合方差 $\sigma_{\text{PF}}^2$ 为：
#
# $$\sigma_{\text{PF}}^2=\omega^T\Sigma\omega$$
#
# 马科维茨证明，在目标风险的约束下最大化预期组合收益，等价于求解其对偶形式，即在给定目标预期收益水平 $\mu_{PF}$ 下最小化组合风险：
#
# $$
# \begin{align}
# \min_\omega & \quad\quad\sigma^2_{\text{PF}}= \omega^T\Sigma\omega\\
# \text{s.t.} &\quad\quad \mu_{\text{PF}}= \omega^T\mu\\
# &\quad\quad \mathbf{1}^\top \omega =1
# \end{align}
# $$
#
# 我们使用 `scipy.optimize.minimize` 以及历史估计的资产收益率、标准差和协方差矩阵来计算有效前沿。

# %%
# 中文说明
# 构建有效前沿，测试由历史收益率估计得到的投资组合。
"""Construct efficient frontiers and test portfolios estimated from historical returns."""

import contextlib
import io

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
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
from ml4t.diagnostic.evaluation import (
    PortfolioAnalysis,
)
from ml4t.diagnostic.evaluation.factor import FactorAnalysis, load_fama_french_5factor
from numpy.random import dirichlet
from scipy.optimize import minimize

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_diverging, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
# 正式运行使用这些默认值，持续集成测试时由 Papermill 覆盖这些值
N_PORTFOLIOS = 10000  # 随机投资组合，用于有效前沿的可视化
SEED = 42
TRAIN_END = "2019-12-31"
RISK_FREE_RATE = 0.04
COMMISSION_RATE = 0.0005
SLIPPAGE_RATE = 0.0005

# %%
set_global_seeds(SEED)

ML4T_CATEGORICAL = ml4t_palette(4, categorical=True) + [COLORS["positive"]]
ML4T_SEQUENTIAL = [COLORS["silver_muted"], COLORS["slate"], COLORS["blue"]]

# %% [markdown]
# <a id="load-data"></a>
#
# ## 加载数据
#
# ETF 很适合作为这里的投资范围：每只基金本身已持有一篮子分散化证券，因此在三十只 ETF 之间配置资金，体现的是资产配置决策，避免了个股选择的干扰。本笔记本关注的估计问题也因此显得更清楚。下面的面板涵盖不同地区、行业的股票，不同期限的政府债与公司信用债，以及实物资产。

# %%
START = "2015-01-01"
END = "2023-12-31"

# %% [markdown]
# <a id="etf-universe-by-asset-class"></a>
#
# ### 按资产类别列出 ETF 投资范围

# %%
# 跨资产类别选取多样化的 ETF
SYMBOLS = [
    # 美国股票
    "SPY",
    "QQQ",
    "IWM",
    "VTV",
    "VUG",
    # 国际资产
    "EFA",
    "EEM",
    "VEA",
    # 固定收益
    "AGG",
    "TLT",
    "LQD",
    "HYG",
    "TIP",
    "SHY",
    # 另类投资
    "GLD",
    "SLV",
    "VNQ",
    "DBC",
    # 行业
    "XLF",
    "XLE",
    "XLK",
    "XLV",
    "XLI",
    "XLU",
    "XLP",
    "XLY",
    "XLB",
    # 其他固定收益
    "BND",
    "IEF",
    "EMB",
]

# %% [markdown]
# <a id="load-daily-prices-from-canonical-data"></a>
#
# ### 从标准数据源加载日频价格

# %%
# 从标准 ETF 数据中加载固定的教学投资范围。
# 显示文字：正从标准数据中加载 `{len(SYMBOLS)}` 只 ETF……
print(f"Loading {len(SYMBOLS)} ETFs from canonical data...")
etf_data = load_etfs(symbols=SYMBOLS, start_date=START, end_date=END)

# 将数据透视为 Polars 宽面板，只用较早的观测填补缺失。
prices = (
    etf_data.select(["timestamp", "symbol", "close"])
    .pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
    .fill_null(strategy="forward")
    .drop_nulls()
)
# 显示文字：价格数据：`{prices.height}` 天，`{prices.width - 1}` 只 ETF
print(f"Price data: {prices.height} days, {prices.width - 1} ETFs")
selected_symbols = [c for c in prices.columns if c != "timestamp"]
# 显示文字：选定的 ETF：`{selected_symbols[:5]}`……
print(f"Selected ETFs: {selected_symbols[:5]}...")

# %% [markdown]
# 这个固定的投资范围特意混合了股票、利率久期敞口、信用敞口和实物资产。它是用当前版本数据整理的可控教学面板，并未按历史各时点重建当时可供投资的 ETF 范围。

# %% [markdown]
# <a id="the-hurdle-rate"></a>
#
# ### 门槛收益率
#
# 最大夏普比率组合在每单位风险下获得的超额收益最高，因此需要一个基准利率来界定“超额”。下面的数值是一项情景假设，并非对样本期实际现金收益率的估计。将它设为参数，便于读者调整并观察影响。
#
# 这个参数只影响两种解中的一种。最小方差组合的定义完全不需要预期收益率，所以门槛改变时它不会移动。这已经提示了为什么它在样本外会表现得很不一样。

# %%
# 显示文字：情景假设的年化门槛收益率：`{RISK_FREE_RATE:.1%}`
print(f"Scenario hurdle: {RISK_FREE_RATE:.1%} a year")

# %% [markdown]
# <a id="compute-returns--covariance"></a>
#
# ## 计算收益率与协方差

# %%
# 使用 Polars 计算日收益率
daily_returns = prices.select(
    pl.col("timestamp"), *[pl.col(c).pct_change().alias(c) for c in selected_symbols]
).drop_nulls()

# 显示文字：日收益率：`{daily_returns.shape[0]}` 个观测值
print(f"Daily returns: {daily_returns.shape[0]} observations")
daily_returns.head()

# %%
# 全样本收益仅用于描述下文的几何关系。
geometry_returns_matrix = daily_returns.select(selected_symbols).to_numpy()
periods_per_year = 252

# %% [markdown]
# <a id="the-two-inputs-and-how-unequally-they-are-estimated"></a>
#
# ### 两项输入及其悬殊的估计精度
#
# 优化器需要每项资产的预期收益率和每对资产之间的协方差。两者能够达到的估计精度极不对称，这是本笔记本的核心。
#
# 下文以两个价格（期初价和期末价）计算复合增长率，作为预期收益率。中间的观测只通过它们最终把价格带到的终点影响结果。这是有意使用的简约估计器，也并非罕见做法，延长窗口后取均值未必显然更好。但它意味着收益率向量中每项资产的估计都取决于两个数字。
#
# 协方差则使用每对资产的全部日频观测，数量多达数千个。它的估计精度高得多，但优化器对它的敏感度反而*较低*。两点都指向相同结论：均值－方差优化的输出主要由估计得最不准确的那项输入决定。


# %%
def annualize_returns_from_prices(prices_df: pl.DataFrame, symbols: list[str]) -> np.ndarray:
    # 中文说明
    # 根据首末价格之间实际经过的日历时间计算复合年增长率。
    """Compute CAGR from elapsed calendar time between endpoint prices."""
    first_prices = prices_df.select(symbols).row(0)
    last_prices = prices_df.select(symbols).row(-1)
    first_timestamp = prices_df["timestamp"][0]
    last_timestamp = prices_df["timestamp"][-1]
    elapsed_years = (last_timestamp - first_timestamp).days / 365.2425
    if elapsed_years <= 0:
        raise ValueError("CAGR requires a positive elapsed time")

    return np.array(
        [
            (last / first) ** (1 / elapsed_years) - 1
            for first, last in zip(first_prices, last_prices, strict=True)
        ]
    )


geometry_returns = annualize_returns_from_prices(prices, selected_symbols)
# 显示文字：年化收益率范围：[`{geometry_returns.min():.2%}`, `{geometry_returns.max():.2%}`]
print(f"Annualized returns range: [{geometry_returns.min():.2%}, {geometry_returns.max():.2%}]")

# %%
# 协方差矩阵（年化）
geometry_daily_cov = np.cov(geometry_returns_matrix.T)
geometry_cov = geometry_daily_cov * periods_per_year

# 显示文字：协方差矩阵形状：`{geometry_cov.shape}`
print(f"Covariance matrix shape: {geometry_cov.shape}")

# %% [markdown]
# <a id="how-much-independent-movement-is-there-to-diversify-across"></a>
#
# ### 有多少独立变动可供分散风险？

# %%
# 计算相关矩阵
corr_matrix = np.corrcoef(geometry_returns_matrix.T)

# 交互式相关系数热力图
fig = px.imshow(
    corr_matrix,
    x=selected_symbols,
    y=selected_symbols,
    color_continuous_scale=ml4t_diverging(),
    zmin=-1,
    zmax=1,
    title="Diversification comes from distinct equity and duration blocks",
)
fig.update_layout(height=600, width=700)
# 显示文字：三十条 ETF 收益序列的相关热力图。股票基金之间构成一大片暖色块，债券基金之间呈现色调较冷的块状区域。
show_plotly_with_alt(
    fig,
    "Correlation heatmap of thirty ETF return series, showing a large warm block among the equity funds and a cooler block among the bond funds.",
)

# %%
# 相关系数分布（矩阵下三角）
lower_tri = corr_matrix[np.tril_indices(len(corr_matrix), -1)]

fig = px.histogram(
    x=lower_tri,
    nbins=30,
    color_discrete_sequence=[COLORS["blue"]],
    title="Pairwise correlations span hedges to near-lockstep exposures",
    labels={"x": "Correlation", "y": "Count"},
)
fig.add_vline(
    x=lower_tri.mean(),
    line_dash="dash",
    line_color=COLORS["amber"],
    annotation_text=f"Mean: {lower_tri.mean():.2f}",
    annotation_position="top right",
)
fig.update_layout(showlegend=False)
# 显示文字：435 个两两相关系数的直方图，分布从负值一直延伸到接近一，竖直虚线标出均值。
show_plotly_with_alt(
    fig,
    "Histogram of the 435 pairwise correlations, spread from negative values through to values near one, with the mean marked by a dashed vertical line.",
)

# 显示文字：相关系数统计量：均值=`{lower_tri.mean():.3f}`，标准差=`{lower_tri.std():.3f}`
print(f"Correlation stats: Mean={lower_tri.mean():.3f}, Std={lower_tri.std():.3f}")

# %% [markdown]
# **解读**：平均两两相关系数明显小于一，这是
# 分散化得以实现的基本条件。但分布的离散程度也很重要：如果压力期间各相关系数同步跃升，均值－方差模型就可能高估横截面分散实际提供的保护。

# %% [markdown]
# <a id="how-much-a-small-change-in-the-inputs-moves-the-answer"></a>
#
# ### 输入的微小变化会使解改变多少
#
# 求解最优权重涉及对协方差矩阵求逆，而求逆会放大误差。条件数衡量可能的放大程度：它等于最大特征值与最小特征值之比，给出了输入中的相对误差在输出中可能放大的倍数上界。
#
# $$\kappa(\Sigma) = \frac{\sigma_{\text{max}}}{\sigma_{\text{min}}}$$
#
# 条件数接近一，说明该矩阵接近单位矩阵的某个常数倍，求逆不会明显放大误差。条件数很大，则说明在样本中，资产空间的某个方向几乎没有方差。求逆时要除以这个接近零的数，优化器因而会沿该方向配置极大的仓位。
#
# 这里的条件数大，并非因为资产本身风险高，而是因为资产之间存在*冗余*。两只基金若同步变动，就会留下一个几乎没有独立变动的方向。本投资范围同时包含九只美国行业基金和涵盖这些行业的宽基基金，这种构成本身就带来了许多这样的基金配对。从下方的特征值谱中可以看出这一点。

# %%
condition_number = np.linalg.cond(geometry_cov)
# 显示文字：条件数：`{condition_number:,.0f}`
print(f"Condition number: {condition_number:,.0f}")
# 显示文字：在一阶近似下，这个数表示协方差的相对误差在其逆矩阵中最多可能被放大多少倍。
print(
    "To first order this is the factor by which a relative error in the covariance can be "
    "amplified in its inverse."
)
# 显示文字：如此高的上界不等于预测误差一定放大这么多；它仅表示矩阵本身无法排除这种可能。
print(
    "A bound this large is not a prediction that the error grows that much; it is a statement "
    "that nothing in the matrix stops it."
)

# %%
# 协方差的特征值谱展示了求逆为何可能不稳定。
cov_eigenvalues = np.linalg.eigvalsh(geometry_cov)
eigenvalue_rank = np.arange(1, len(cov_eigenvalues) + 1)

fig = px.line(
    x=eigenvalue_rank,
    y=np.sort(cov_eigenvalues),
    markers=True,
    log_y=True,
    labels={"x": "Ordered Eigenvalue", "y": "Annualized Covariance Eigenvalue"},
    color_discrete_sequence=[COLORS["blue"]],
    title="A wide eigenvalue spread makes covariance inversion fragile",
)
fig.update_layout(height=450)
# 显示文字：将年化协方差矩阵的三十个特征值按顺序绘在对数纵轴上，从最大到最小横跨多个数量级。
show_plotly_with_alt(
    fig,
    "The thirty ordered eigenvalues of the annualized covariance matrix on a logarithmic vertical axis, falling by several orders of magnitude from the largest to the smallest.",
)

# %% [markdown]
# 在对数刻度图上，最小与最大特征值之间的跨度反映条件数。最后几个点对应投资范围中几乎不独立变动的方向，求逆时正是要除以这些很小的数值。
#
# 这个问题有补救方法，留待另一篇讨论。将样本协方差向较简单的目标收缩，可抬高较小的特征值，进而降低条件数，代价是让估计对一个并非数据本身给出的目标产生偏倚。`03_robust_optimization` 将实施这种做法并衡量所得收益。

# %% [markdown]
# <a id="simulate-random-portfolios"></a>
#
# ## 模拟随机投资组合
#
# 求最优组合前，先看看有哪些组合在约束下可行。随机抽取仅做多的权重向量，绘出各组合风险与收益，可逐步填出该集合。其独特形状被称为*马科维茨子弹形*。
#
# **狄利克雷分布**天然适合抽取这些向量：生成的数值均非负且总和为一，恰好满足仅做多、全额投资的约束。集中参数决定各次抽样的分散程度。较大的参数使几乎所有组合接近等权，只填充区域中央；下文使用较小的值，经常抽到将大部分权重押在少数资产上的组合，从而能触及有效前沿所在的区域边缘。


# %%
def simulate_portfolios(
    returns: np.ndarray,
    cov: np.ndarray,
    n_portfolios: int,
    rf_rate: float = 0.0,
) -> tuple[pl.DataFrame, np.ndarray]:
    # 中文说明
    # 用狄利克雷分布模拟仅做多的随机投资组合。
    """Simulate random long-only portfolios using a Dirichlet distribution."""
    n_assets = len(returns)

    # 集中参数 0.05 远小于 1，使每个抽样组合的大部分权重集中于少数资产，从而覆盖可行域的角落。若设为 1.0，抽样将在单纯形上均匀分布，并多聚集在等权附近。
    alpha = np.full(n_assets, 0.05)
    weights = dirichlet(alpha=alpha, size=n_portfolios)

    # 投资组合指标
    pf_returns = weights @ returns
    pf_std = np.sqrt((weights @ cov * weights).sum(axis=1))
    pf_sharpe = (pf_returns - rf_rate) / pf_std

    results = pl.DataFrame(
        {
            "std": pf_std,
            "return": pf_returns,
            "sharpe": pf_sharpe,
        }
    )

    return results, weights


# %%
simulated, sim_weights = simulate_portfolios(
    geometry_returns,
    geometry_cov,
    N_PORTFOLIOS,
    rf_rate=RISK_FREE_RATE,
)

simulated.describe()

# %% [markdown]
# <a id="the-feasible-region-and-where-the-extremes-of-it-sit"></a>
#
# ### 可行域及其极值点的位置

# %%
# 转为 pandas，以便使用 Plotly Express
sim_pd = simulated.to_pandas()

# 显示文字：随机投资组合显示出一条狭窄的高收益前沿
fig = px.scatter(
    sim_pd.sample(n=min(N_PORTFOLIOS, len(sim_pd)), random_state=SEED),
    x="std",
    y="return",
    color="sharpe",
    color_continuous_scale=ML4T_SEQUENTIAL,
    opacity=0.5,
    title="Random portfolios reveal a narrow high-return frontier",
    labels={
        "std": "Annualized Volatility",
        "return": "Annualized Return",
        "sharpe": "Sharpe Ratio",
    },
)

# %%
# 标记模拟中最佳的投资组合
max_sharpe_idx = simulated["sharpe"].arg_max()
min_vol_idx = simulated["std"].arg_min()

max_sr = simulated.row(max_sharpe_idx)
min_vol = simulated.row(min_vol_idx)

_ = fig.add_scatter(
    x=[max_sr[0]],
    y=[max_sr[1]],
    mode="markers",
    marker=dict(size=15, color=COLORS["amber"], symbol="star"),
    name=f"Max Sharpe (SR={max_sr[2]:.2f})",
)
fig.add_scatter(
    x=[min_vol[0]],
    y=[min_vol[1]],
    mode="markers",
    marker=dict(size=12, color=COLORS["positive"], symbol="circle"),
    name=f"Min Vol (Vol={min_vol[0]:.2%})",
)

fig.update_layout(
    xaxis_tickformat=".0%",
    yaxis_tickformat=".0%",
    height=600,
    margin=dict(r=130),
    legend=dict(
        yanchor="top",
        y=0.98,
        xanchor="left",
        x=0.02,
        bgcolor=COLORS["bg_light"],
    ),
)
fig.data[0].marker.colorbar.update(title="Sharpe", x=1.04)
# 显示文字：一万个仅做多的随机组合散点图，横轴为年化波动率，纵轴为年化收益率，按夏普比率着色，并标记样本中夏普比率最高和波动率最低的两个组合。
show_plotly_with_alt(
    fig,
    "Scatter of ten thousand random long-only portfolios, annualized volatility against annualized return, coloured by Sharpe ratio, with the maximum-Sharpe and minimum-volatility draws marked.",
)

# 显示文字：模拟最大夏普比率组合：收益率=`{max_sr[1]:.2%}`，波动率=`{max_sr[0]:.2%}`，夏普比率=`{max_sr[2]:.2f}`
print(f"Simulated Max Sharpe: Return={max_sr[1]:.2%}, Vol={max_sr[0]:.2%}, SR={max_sr[2]:.2f}")
# 显示文字：模拟最小波动率组合：收益率=`{min_vol[1]:.2%}`，波动率=`{min_vol[0]:.2%}`，夏普比率=`{min_vol[2]:.2f}`
print(f"Simulated Min Vol:    Return={min_vol[1]:.2%}, Vol={min_vol[0]:.2%}, SR={min_vol[2]:.2f}")

# %% [markdown]
# **解读**：随机组合的点云提供了直观的合理性检查。如果优化器
# 相对广泛抽取的随机组合只略有改善，那么均值－方差优化所提供的额外精度并未换来多少实际优势。

# %% [markdown]
# <a id="portfolio-optimization"></a>
#
# ## 投资组合优化
#
# 随机点云通过抽样找到较好的组合，直接求解则找出精确最优解。下文两种解都在同一个权重向量上进行约束优化：仅做多意味着权重不低于零，全额投资意味着权重之和为一。`scipy.optimize.minimize` 的 SLSQP 方法可直接处理这两个约束，因此这里使用它，而未采用闭式解；马科维茨的闭式解允许空头，此处不允许。


# %%
def portfolio_return(weights: np.ndarray, returns: np.ndarray) -> float:
    # 中文说明
    # 投资组合预期收益率。
    """Portfolio expected return."""
    return weights @ returns


# %% [markdown]
# 加权组合的波动率，协方差在此进入计算。


# %%
def portfolio_volatility(weights: np.ndarray, cov: np.ndarray) -> float:
    # 中文说明
    # 投资组合波动率（标准差）。
    """Portfolio volatility (standard deviation)."""
    return np.sqrt(weights @ cov @ weights)


# %% [markdown]
# 在上面设定的门槛收益率下，每单位波动率对应的超额收益。


# %%
def portfolio_sharpe(weights: np.ndarray, returns: np.ndarray, cov: np.ndarray, rf: float) -> float:
    # 中文说明
    # 投资组合夏普比率。
    """Portfolio Sharpe ratio."""
    ret = portfolio_return(weights, returns)
    vol = portfolio_volatility(weights, cov)
    return (ret - rf) / vol


# %% [markdown]
# `scipy.optimize.minimize` 只能执行最小化，所以最大化夏普比率时，要将夏普比率的相反数最小化。


# %%
def neg_sharpe(weights: np.ndarray, returns: np.ndarray, cov: np.ndarray, rf: float) -> float:
    # 中文说明
    # 夏普比率的相反数（供最小化使用）。
    """Negative Sharpe (for minimization)."""
    return -portfolio_sharpe(weights, returns, cov, rf)


# %%
# 下面展示全样本投资组合所用的资产数。
n_assets = len(selected_symbols)


def validate_optimization_result(
    result,
    *,
    label: str,
    lower_bound: float = 0.0,
    upper_bound: float = 1.0,
    target_return: float | None = None,
    expected_returns: np.ndarray | None = None,
    erc_cov: np.ndarray | None = None,
    tolerance: float = 1e-6,
) -> np.ndarray:
    # 中文说明
    # 在将权重传给后续分析前，拒绝无效的求解器输出。
    """Reject invalid solver output before weights reach downstream analysis."""
    if not result.success:
        raise ValueError(f"{label} optimization failed: {result.message}")

    weights = np.asarray(result.x, dtype=float)
    if not np.isfinite(weights).all() or not np.isfinite(result.fun):
        raise ValueError(f"{label} optimization returned non-finite output")

    budget_residual = abs(weights.sum() - 1.0)
    lower_violation = max(0.0, lower_bound - float(weights.min()))
    upper_violation = max(0.0, float(weights.max()) - upper_bound)
    if max(budget_residual, lower_violation, upper_violation) > tolerance:
        raise ValueError(
            f"{label} constraint residuals exceed tolerance: "
            f"budget={budget_residual:.2e}, lower={lower_violation:.2e}, "
            f"upper={upper_violation:.2e}"
        )

    if target_return is not None:
        if expected_returns is None:
            raise ValueError("expected_returns is required for target-return validation")
        return_residual = abs(portfolio_return(weights, expected_returns) - target_return)
        if return_residual > tolerance:
            raise ValueError(
                f"{label} target-return residual {return_residual:.2e} exceeds tolerance"
            )

    if erc_cov is not None:
        portfolio_variance = weights @ erc_cov @ weights
        risk_contributions = weights * (erc_cov @ weights) / portfolio_variance
        erc_residual = float(np.max(np.abs(risk_contributions - 1 / len(weights))))
        if erc_residual > 5e-3:
            raise ValueError(f"{label} risk-contribution residual {erc_residual:.2e} is too large")
        # 显示文字：`{label}` 最大风险贡献残差：`{erc_residual:.2e}`
        print(f"{label} max risk-contribution residual: {erc_residual:.2e}")

    return weights


# %% [markdown]
# <a id="maximum-sharpe-ratio-portfolio"></a>
#
# ### 最大夏普比率组合


# %%
def optimize_max_sharpe(returns: np.ndarray, cov: np.ndarray, rf: float) -> np.ndarray:
    # 中文说明
    # 求使夏普比率最大化的仅做多组合。
    """Find long-only portfolio that maximizes Sharpe ratio."""
    n_inputs = len(returns)
    if cov.shape != (n_inputs, n_inputs):
        raise ValueError("Covariance shape must match the expected-return vector")
    initial_weights = np.full(n_inputs, 1 / n_inputs)
    bounds = ((0, 1),) * n_inputs
    budget_constraint = {"type": "eq", "fun": lambda w: np.sum(w) - 1}

    result = minimize(
        neg_sharpe,
        x0=initial_weights,
        args=(returns, cov, rf),
        method="SLSQP",
        bounds=bounds,
        constraints=budget_constraint,
        options={"ftol": 1e-10, "maxiter": 10000},
    )
    return validate_optimization_result(result, label="Max Sharpe")


geometry_max_sharpe_weights = optimize_max_sharpe(geometry_returns, geometry_cov, RISK_FREE_RATE)

# 显示文字：最大夏普比率组合收益率：`{portfolio_return(geometry_max_sharpe_weights, geometry_returns):.2%}`
print(f"Max Sharpe Return: {portfolio_return(geometry_max_sharpe_weights, geometry_returns):.2%}")
# 显示文字：最大夏普比率组合波动率：`{portfolio_volatility(geometry_max_sharpe_weights, geometry_cov):.2%}`
print(f"Max Sharpe Vol:    {portfolio_volatility(geometry_max_sharpe_weights, geometry_cov):.2%}")
# 显示文字：最大夏普比率组合的夏普比率：`{portfolio_sharpe(geometry_max_sharpe_weights, geometry_returns, geometry_cov, RISK_FREE_RATE):.3f}`
print(
    "Max Sharpe SR:     "
    f"{portfolio_sharpe(geometry_max_sharpe_weights, geometry_returns, geometry_cov, RISK_FREE_RATE):.3f}"
)

# %% [markdown]
# <a id="minimum-volatility-portfolio"></a>
#
# ### 最小波动率组合


# %%
def optimize_min_vol(returns: np.ndarray, cov: np.ndarray) -> np.ndarray:
    # 中文说明
    # 求最小波动率的仅做多组合。
    """Find long-only minimum volatility portfolio."""
    n_inputs = len(returns)
    if cov.shape != (n_inputs, n_inputs):
        raise ValueError("Covariance shape must match the expected-return vector")
    initial_weights = np.full(n_inputs, 1 / n_inputs)
    bounds = ((0, 1),) * n_inputs
    budget_constraint = {"type": "eq", "fun": lambda w: np.sum(w) - 1}

    result = minimize(
        portfolio_volatility,
        x0=initial_weights,
        args=(cov,),
        method="SLSQP",
        bounds=bounds,
        constraints=budget_constraint,
        options={"ftol": 1e-10, "maxiter": 10000},
    )
    return validate_optimization_result(result, label="Minimum Volatility")


geometry_min_vol_weights = optimize_min_vol(geometry_returns, geometry_cov)

# 显示文字：最小波动率组合收益率：`{portfolio_return(geometry_min_vol_weights, geometry_returns):.2%}`
print(f"Min Vol Return: {portfolio_return(geometry_min_vol_weights, geometry_returns):.2%}")
# 显示文字：最小波动率组合波动率：`{portfolio_volatility(geometry_min_vol_weights, geometry_cov):.2%}`
print(f"Min Vol Vol:    {portfolio_volatility(geometry_min_vol_weights, geometry_cov):.2%}")
# 显示文字：最小波动率组合夏普比率：`{portfolio_sharpe(geometry_min_vol_weights, geometry_returns, geometry_cov, RISK_FREE_RATE):.3f}`
print(
    "Min Vol SR:     "
    f"{portfolio_sharpe(geometry_min_vol_weights, geometry_returns, geometry_cov, RISK_FREE_RATE):.3f}"
)

# %% [markdown]
# <a id="alternative-portfolio-strategies"></a>
#
# ### 其他投资组合策略

# %%
# 等权组合
equal_weights = np.full(n_assets, 1 / n_assets)

# 波动率倒数组合
geometry_asset_vols = np.sqrt(np.diag(geometry_cov))
geometry_inv_vol_weights = (1 / geometry_asset_vols) / (1 / geometry_asset_vols).sum()

# %% [markdown]
# <a id="equal-risk-contribution-erc"></a>
#
# #### 等风险贡献（ERC）
#
# ERC 组合使每项资产对组合总方差的贡献比例相等。资产 $i$ 的方差贡献比例为 $$RC_i = \frac{w_i\,(\Sigma w)_i}{w^\top \Sigma w}.$$ 这些贡献在所有资产间合计为一。这里最小化未归一化贡献 $w_i (\Sigma w)_i$ 与目标 $\sigma_P^2 / N$ 之间的偏差平方和，等价于以 $RC_i = 1/N$ 为目标。


# %%
def equal_risk_contribution(cov: np.ndarray) -> np.ndarray:
    # 中文说明
    # 通过优化计算等风险贡献权重。
    #
    # 求解使每项资产对组合总方差贡献相同的权重，即对所有 i 有 w_i * (Sigma @ w)_i = sigma_P^2 / N。
    """Compute Equal Risk Contribution weights via optimization.

    Solves for weights where each asset contributes equally to total
    portfolio variance: w_i * (Sigma @ w)_i = sigma_P^2 / N for all i.
    """
    n = len(cov)

    def risk_contrib_objective(w):
        port_var = w @ cov @ w
        marginal_contrib = cov @ w
        risk_contrib_pct = w * marginal_contrib / port_var
        return np.sum((risk_contrib_pct - 1 / n) ** 2)

    w0 = np.ones(n) / n
    result = minimize(
        risk_contrib_objective,
        w0,
        method="SLSQP",
        bounds=[(1e-6, 1)] * n,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        options={"ftol": 1e-12, "maxiter": 10000},
    )
    return validate_optimization_result(
        result,
        label="Equal Risk Contribution",
        lower_bound=1e-6,
        erc_cov=cov,
    )


geometry_erc_weights = equal_risk_contribution(geometry_cov)

# %%
# 保存全部组合策略
geometry_portfolios = {
    "Max Sharpe": geometry_max_sharpe_weights,
    "Min Volatility": geometry_min_vol_weights,
    "Equal Weight": equal_weights,
    "Inverse Vol": geometry_inv_vol_weights,
    "ERC": geometry_erc_weights,
}

# %%
# 计算所有组合的指标
portfolio_metrics = []

for name, weights in geometry_portfolios.items():
    ret = portfolio_return(weights, geometry_returns)
    vol = portfolio_volatility(weights, geometry_cov)
    sr = portfolio_sharpe(weights, geometry_returns, geometry_cov, RISK_FREE_RATE)
    n_positions = (np.abs(weights) > 0.001).sum()

    portfolio_metrics.append(
        {
            "Portfolio": name,
            "Return": ret,
            "Volatility": vol,
            "Sharpe": sr,
            "Positions": n_positions,
        }
    )

metrics_df = pl.DataFrame(portfolio_metrics)
metrics_df

# %% [markdown]
# **解读**：此表初步展示不同策略的收益－风险
# 取舍。最小波动率组合的收益若低于门槛，夏普比率便为负，这不代表求解器失败：其目标仅最小化方差，完全未规定收益必须跨过某项利率。等风险贡献与波动率倒数有差异，因为前者考虑资产间相关性，后者只使用各资产自身的波动率。

# %% [markdown]
# <a id="efficient-frontier"></a>
#
# ## 有效前沿


# %%
def compute_efficient_frontier(
    returns: np.ndarray,
    cov: np.ndarray,
    min_vol_weights: np.ndarray,
    n_points: int = 50,
) -> pl.DataFrame:
    # 中文说明
    # 从全局最小方差点向上，计算仅做多的有效前沿。
    """Compute the long-only upper frontier from global minimum variance upward."""
    n_inputs = len(returns)
    if cov.shape != (n_inputs, n_inputs):
        raise ValueError("Covariance shape must match the expected-return vector")
    if len(min_vol_weights) != n_inputs:
        raise ValueError("Minimum-volatility weights must match the expected-return vector")
    initial_weights = np.full(n_inputs, 1 / n_inputs)
    ret_min = portfolio_return(min_vol_weights, returns)
    ret_max = float(returns.max())
    target_returns = np.linspace(ret_min, ret_max, n_points)

    bounds = ((0, 1),) * n_inputs
    frontier_points = []

    for target in target_returns:
        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1},
            {"type": "eq", "fun": lambda w, t=target: portfolio_return(w, returns) - t},
        ]

        result = minimize(
            portfolio_volatility,
            x0=initial_weights,
            args=(cov,),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-10, "maxiter": 10000},
        )

        try:
            weights = validate_optimization_result(
                result,
                label=f"Frontier target {target:.4f}",
                target_return=target,
                expected_returns=returns,
            )
        except ValueError as exc:
            # 显示文字：已拒绝的前沿点：`{exc}`
            print(f"Rejected frontier point: {exc}")
        else:
            frontier_points.append(
                {
                    "target_return": target,
                    "volatility": portfolio_volatility(weights, cov),
                }
            )

    return pl.DataFrame(frontier_points)


# %%
frontier = compute_efficient_frontier(
    geometry_returns,
    geometry_cov,
    geometry_min_vol_weights,
    n_points=40,
)
frontier.head()

# %% [markdown]
# <a id="the-frontier-the-cloud-it-bounds-and-the-five-portfolios-against-it"></a>
#
# ### 前沿、受其约束的点云，以及五种组合的相对位置
#
# 一张图叠加三类信息：仅做多的随机组合点云、限定其上缘的前沿曲线，以及五个具名组合。重点看具名组合相对曲线的位置。在当前估计下，落在曲线上的点对于其风险水平而言有效，曲线内部的点则不具这种最优性。

# %% [markdown]
# 只画出五千个随机组合，无须全部绘制；远在达到全部点数以前，可行域的形状就已清楚显现。

# %%
fig = go.Figure()

# 模拟组合（为绘图性能抽取子样本）
sample_idx = np.random.choice(len(simulated), min(5000, len(simulated)), replace=False)
_ = fig.add_scatter(
    x=simulated["std"].to_numpy()[sample_idx],
    y=simulated["return"].to_numpy()[sample_idx],
    mode="markers",
    marker=dict(
        size=4,
        color=simulated["sharpe"].to_numpy()[sample_idx],
        colorscale=ML4T_SEQUENTIAL,
        opacity=0.3,
        colorbar=dict(title="Sharpe", x=1.04),
    ),
    name="Simulated Portfolios",
)

# %% [markdown]
# 前沿是该区域的上边界：对每个波动率水平，表示按这些估计、用这些资产组成的仅做多组合所能达到的最高收益。

# %%
# 有效前沿
_ = fig.add_scatter(
    x=frontier["volatility"].to_list(),
    y=frontier["target_return"].to_list(),
    mode="lines",
    line=dict(color=COLORS["neutral"], width=2, dash="dash"),
    name="Efficient Frontier",
)

# %% [markdown]
# 三种启发式方法比两种优化解所需估计的量更少，且均不以均值－方差效率为目标，因此其构造不能保证落在前沿上。当然，这并不意味着绝无可能：如果各资产估计出的预期收益率相同，协方差矩阵正比于单位阵，则等权、波动率倒数和等风险贡献均与最小方差解重合，恰好在前沿上。所以下图中的偏离距离只体现本例的具体估计，不能推广到所有情形。

# %%
# 投资组合标记
markers = {
    "Max Sharpe": ("star", COLORS["amber"], 18),
    "Min Volatility": ("circle", COLORS["positive"], 14),
    "Equal Weight": ("pentagon", COLORS["slate"], 12),
    "Inverse Vol": ("x", COLORS["negative"], 12),
    "ERC": ("triangle-down", COLORS["copper"], 12),
}

for name, weights in geometry_portfolios.items():
    ret = portfolio_return(weights, geometry_returns)
    vol = portfolio_volatility(weights, geometry_cov)
    symbol, color, size = markers[name]

    fig.add_scatter(
        x=[vol],
        y=[ret],
        mode="markers",
        marker=dict(
            symbol=symbol,
            color=color,
            size=size,
            line=dict(width=1, color=COLORS["blue"]),
        ),
        name=name,
    )

# %%
# 显示文字：样本内优化使配置集中在前沿两端
# 显示文字：年化波动率
# 显示文字：年化收益率
fig.update_layout(
    title="In-sample optimization concentrates at the frontier extremes",
    xaxis_title="Annualized Volatility",
    yaxis_title="Annualized Return",
    xaxis_tickformat=".0%",
    yaxis_tickformat=".0%",
    height=600,
    margin=dict(r=130),
    legend=dict(
        yanchor="top",
        y=0.98,
        xanchor="left",
        x=0.02,
        bgcolor=COLORS["bg_light"],
    ),
)
# 显示文字：随机组合点云的上边缘绘有有效前沿，五个具名组合均已标记。两个优化解位处曲线相对两端，三种启发式方法落在其内部。
show_plotly_with_alt(
    fig,
    "The random portfolio cloud with the efficient frontier drawn along its upper edge and the five named portfolios marked, the two optimized solutions sitting at opposite ends of the curve and the three heuristics inside it.",
)

# %% [markdown]
# **解读**：有效前沿勾勒出可行域的上边界。
# 曲线上的投资组合在各自波动率水平下提供最高收益。值得关注的模式包括：
#
# - **最大夏普比率**组合位于从无风险利率点出发、通往有效前沿的最陡射线上，但权重高度集中在少数资产，使它对估计误差十分敏感。
# - **最小波动率**组合位于子弹形区域的最左端，以牺牲预期收益为代价，获得较低的样本内方差。
# - **等权**、**波动率倒数**和 **ERC** 落在前沿以内，因为这幅图描述样本内的几何结构。下方测试部分将评估在训练期确定后固定的权重。
#
# 这种集中正是**马科维茨诅咒**背后的机制：优化器能将估计上的细微差别放大成显著的权重差异。第 17.5 节讨论收缩估计与施加约束等补救措施。

# %% [markdown]
# <a id="portfolio-weights-comparison"></a>
#
# ### 比较投资组合权重

# %%
# 创建权重 DataFrame
weights_df = pl.DataFrame({"symbol": selected_symbols, **geometry_portfolios})

# 转成长表以便绘图
weights_long = weights_df.unpivot(index="symbol", variable_name="Portfolio", value_name="Weight")

# 显示文字：两种优化器都集中持仓，三种启发式方法则持有所有资产
fig = px.bar(
    weights_long.to_pandas(),
    x="symbol",
    y="Weight",
    color="Portfolio",
    barmode="group",
    color_discrete_sequence=ML4T_CATEGORICAL,
    title="Both optimizers concentrate; the three heuristics hold everything",
)

# 添加等权参考线
fig.add_hline(
    y=1 / n_assets,
    line_dash="dash",
    line_color=COLORS["neutral"],
    annotation_text=f"Equal Weight: {1 / n_assets:.1%}",
)

fig.update_layout(
    yaxis_tickformat=".0%",
    height=500,
    width=900,
    xaxis_tickangle=-45,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
)
# 显示文字：五种配置下各 ETF 权重的分组条形图，虚线表示等权水平。两个优化组合把几乎全部资金集中于一两只基金；三种启发式方法均持有每只基金，但波动率倒数和 ERC 的最大权重都落在短期美国国债基金上。
show_plotly_with_alt(
    fig,
    "Grouped bars of portfolio weight per ETF for the five allocations, with a dashed line at the equal-weight level. The two optimized allocations put nearly all their weight on one or two funds; the three heuristics hold a position in every fund, though inverse volatility and ERC place their largest weights on the short-Treasury fund.",
)

# %%
# 显著持仓数（权重 >0.1%）
for name, weights in geometry_portfolios.items():
    n_pos = (np.abs(weights) > 0.001).sum()
    top_weight = np.max(weights)
    # 显示文字：`{name:15s}`：`{n_pos:2d}` 个持仓，最大权重为 `{top_weight:.1%}`
    print(f"{name:15s}: {n_pos:2d} positions, max weight: {top_weight:.1%}")

# %% [markdown]
# **解读**：马科维茨诅咒在这里变得具体可见。最大夏普比率解
# 通过集中于少数资产来取得其样本内夏普比率，因为其优化所依据的预期收益率向量显示，这些资产正是收益来源。波动率倒数与等权则按构造持有所有资产，两者都没有可以指引集中配置的收益估计。

# %%
geometry_max_order = np.argsort(geometry_max_sharpe_weights)[::-1]
# 显示文字：样本内最大夏普比率解的最大几项持仓：
print("Largest holdings in the in-sample max-Sharpe solution:")
for rank in geometry_max_order[:3]:
    print(f"  {selected_symbols[rank]:<5} {geometry_max_sharpe_weights[rank]:.1%}")
# 显示文字：实际持有资产数：共 `{len(selected_symbols)}` 项，持有 `{int((geometry_max_sharpe_weights > 0.0001).sum())}` 项
print(
    f"Assets it holds at all: {int((geometry_max_sharpe_weights > 1e-4).sum())}"
    f" of {len(selected_symbols)}"
)
geometry_min_top = int(np.argmax(geometry_min_vol_weights))
# 显示文字：最小波动率解中的最大持仓：
print("Largest holding in the minimum-volatility solution:")
print(f"  {selected_symbols[geometry_min_top]:<5} {geometry_min_vol_weights[geometry_min_top]:.1%}")
# 显示文字：实际持有资产数：共 `{len(selected_symbols)}` 项，持有 `{int((geometry_min_vol_weights > 0.0001).sum())}` 项
print(
    f"Assets it holds at all: {int((geometry_min_vol_weights > 1e-4).sum())}"
    f" of {len(selected_symbols)}"
)

# %% [markdown]
# <a id="traintest-portfolio-evaluation"></a>
#
# ## 训练期与测试期的组合评估
#
# 前述有效前沿仅描述样本内几何结构。评估业绩时，每个估计输入和组合权重均只使用截至 `TRAIN_END` 的观测。此后固定权重，应用于后续收益，不依据测试结果选择配置器，也不修改任何参数。

# %%
train_prices = prices.filter(pl.col("timestamp") <= pl.lit(TRAIN_END).str.to_datetime())
train_daily_returns = daily_returns.filter(
    pl.col("timestamp") <= pl.lit(TRAIN_END).str.to_datetime()
)
test_daily_returns = daily_returns.filter(pl.col("timestamp") > pl.lit(TRAIN_END).str.to_datetime())

if train_daily_returns.is_empty() or test_daily_returns.is_empty():
    raise ValueError("Both train and test windows must contain returns")
if train_daily_returns["timestamp"].max() >= test_daily_returns["timestamp"].min():
    raise ValueError("Train and test windows overlap")

train_returns_matrix = train_daily_returns.select(selected_symbols).to_numpy()
test_returns_matrix = test_daily_returns.select(selected_symbols).to_numpy()
test_dates = test_daily_returns["timestamp"].to_list()

train_returns = annualize_returns_from_prices(train_prices, selected_symbols)
train_cov = np.cov(train_returns_matrix.T) * periods_per_year

train_max_sharpe_weights = optimize_max_sharpe(train_returns, train_cov, RISK_FREE_RATE)
train_min_vol_weights = optimize_min_vol(train_returns, train_cov)
train_asset_vols = np.sqrt(np.diag(train_cov))
train_inv_vol_weights = (1 / train_asset_vols) / (1 / train_asset_vols).sum()
train_erc_weights = equal_risk_contribution(train_cov)

test_portfolios = {
    "Max Sharpe": train_max_sharpe_weights,
    "Min Volatility": train_min_vol_weights,
    "Equal Weight": equal_weights,
    "Inverse Vol": train_inv_vol_weights,
    "ERC": train_erc_weights,
}

# 显示文字：训练窗口：`{train_daily_returns['timestamp'].min()}` 至 `{train_daily_returns['timestamp'].max()}`（`{train_daily_returns.height}` 个收益观测值）
print(
    f"Training window: {train_daily_returns['timestamp'].min()} to "
    f"{train_daily_returns['timestamp'].max()} ({train_daily_returns.height} returns)"
)
# 显示文字：测试窗口：`{test_daily_returns['timestamp'].min()}` 至 `{test_daily_returns['timestamp'].max()}`（`{test_daily_returns.height}` 个收益观测值）
print(
    f"Test window: {test_daily_returns['timestamp'].min()} to "
    f"{test_daily_returns['timestamp'].max()} ({test_daily_returns.height} returns)"
)

# 向量化回测明确规定每天再平衡至固定目标权重。
test_portfolio_returns = {
    name: test_returns_matrix @ weights for name, weights in test_portfolios.items()
}

# 创建投资组合收益率 DataFrame
pf_returns_df = pl.DataFrame(
    {
        "timestamp": test_dates,
        **test_portfolio_returns,
    }
)

pf_returns_df.head()

# %% [markdown]
# <a id="cumulative-returns-comparison"></a>
#
# ### 累计收益比较

# %%
# 计算累计收益
fig = go.Figure()

for i, name in enumerate(test_portfolios):
    cum_ret = (1 + np.array(test_portfolio_returns[name])).cumprod()
    fig.add_scatter(
        x=test_dates,
        y=cum_ret,
        mode="lines",
        name=name,
        line=dict(color=ML4T_CATEGORICAL[i % len(ML4T_CATEGORICAL)]),
    )

# 显示文字：估计窗口结束后，固定权重组合的走势开始分化
# 显示文字：日期
# 显示文字：累计收益（初始 1 美元的净值）
fig.update_layout(
    title="Frozen weights diverge once the estimation window ends",
    xaxis_title="Date",
    yaxis_title="Cumulative Return (Growth of $1)",
    height=500,
    legend=dict(
        yanchor="top",
        y=0.98,
        xanchor="left",
        x=0.02,
        bgcolor=COLORS["bg_light"],
    ),
)
# 显示文字：测试窗口内的五条累计收益路径，起始值均为一，固定权重应用于后续收益时走势逐渐分化。
show_plotly_with_alt(
    fig,
    "Five cumulative return paths over the test window, all starting at one and diverging as the frozen weights meet later returns.",
)

# %% [markdown]
# <a id="the-frozen-max-sharpe-portfolio-in-detail"></a>
#
# ### 详看固定后的最大夏普比率组合

# %%
# 详细分析最大夏普比率组合
max_sharpe_test_returns = pl.Series("returns", test_portfolio_returns["Max Sharpe"])

analysis = PortfolioAnalysis(
    returns=max_sharpe_test_returns,
    dates=pl.Series("timestamp", test_dates),
    risk_free=RISK_FREE_RATE,
    periods_per_year=252,
)

# 获取综合指标
metrics = analysis.compute_summary_stats()
print(metrics.summary())

# %% [markdown]
# <a id="what-the-test-period-returns-co-moved-with"></a>
#
# ### 测试期收益与哪些因素共同波动
#
# `PortfolioAnalysis` 为该测试组合提供标准汇总统计量。同一库中的 `FactorAnalysis` 回答另一个问题：“**是什么在驱动**这个组合的收益？”我们将最大夏普比率组合的日收益对 Fama-French 五因子（Mkt-RF、SMB、HML、RMW、CMA）回归，并采用 HAC 标准误差。截距是经因子调整的阿尔法，载荷反映测试期内该组合与市场、规模、价值、盈利能力及投资因子的联动情况，无法证明这些敞口在测试窗口之后持续存在。

# %%
factor_load_log = io.StringIO()
with contextlib.redirect_stdout(factor_load_log), contextlib.redirect_stderr(factor_load_log):
    ff_data = load_fama_french_5factor(frequency="daily")
# 显示文字：已从配置的数据提供方加载 Fama-French 日频五因子数据。
print("Loaded daily Fama-French five-factor data from the configured provider.")

if ff_data.rf_rate is None:
    raise ValueError("Fama-French data must include the aligned risk-free series")

ff_returns_with_rf = ff_data.returns.with_columns(ff_data.rf_rate.rename("RF"))
test_mvo_returns = pl.DataFrame(
    {
        "timestamp": pl.Series(test_dates),
        "ret": np.asarray(test_portfolio_returns["Max Sharpe"]),
    }
)
joined = test_mvo_returns.with_columns(pl.col("timestamp").cast(pl.Date)).join(
    ff_returns_with_rf.with_columns(pl.col("timestamp").cast(pl.Date)),
    on="timestamp",
    how="inner",
)
# 显示文字：已将 `{joined.height}` 个日频观测与 FF5 因子对齐（`{joined['timestamp'].min()}` 至 `{joined['timestamp'].max()}`）
print(
    f"Aligned {joined.height} daily observations with FF5 factors "
    f"({joined['timestamp'].min()} to {joined['timestamp'].max()})"
)

aligned_factor_data = ff_data.__class__(
    returns=joined.select(["timestamp"] + ff_data.factor_names),
    rf_rate=joined["RF"],
    factor_names=ff_data.factor_names,
    source="fama_french",
    frequency="daily",
)
fa = FactorAnalysis(
    returns=joined["ret"].to_numpy(),
    factor_data=aligned_factor_data,
    periods_per_year=252,
)
factor_model = fa.static_model(hac=True)
print(factor_model.summary())

# %% [markdown]
# 从上向下读表：**alpha** 行是剔除因子敞口后余下的日收益，并报告 HAC t 统计量。**因子载荷**表示测试期组合捕捉到各因子收益的比例。调整后 $R^2$ 较高，说明这个窗口内观测收益与所选因子的联动较强。

# %%
# 使用 PortfolioAnalysis 比较所有组合策略
comparison_metrics = []

for name in test_portfolios:
    returns_series = pl.Series("returns", test_portfolio_returns[name])

    pa = PortfolioAnalysis(
        returns=returns_series,
        dates=pl.Series("timestamp", test_dates),
        risk_free=RISK_FREE_RATE,
        periods_per_year=252,
    )

    metrics = pa.compute_summary_stats()

    comparison_metrics.append(
        {
            "Portfolio": name,
            "Annual Return": metrics.annual_return,
            "Annual Vol": metrics.annual_volatility,
            "Sharpe": metrics.sharpe_ratio,
            "Sortino": metrics.sortino_ratio,
            "Calmar": metrics.calmar_ratio,
            "Max DD": metrics.max_drawdown,
            "Win Rate": metrics.win_rate,
            "VaR 95%": metrics.var_95,
        }
    )

comparison_df = pl.DataFrame(comparison_metrics)
comparison_df

# %% [markdown]
# **解读**：有几点值得注意：
#
# - **最小波动率**组合以训练期方差最小为目标，不考虑其预期收益或测试期收益能否超过情景设定的门槛。
# - **最大夏普比率**组合追求最高的单位风险超额收益，但训练所得的持仓高度集中，因此固定权重后的测试结果对估计误差敏感。
# - **ERC** 和**波动率倒数**在分散化方面提供了折中方案。ERC 将资产间的相关性纳入计算，使各资产的风险*贡献*相等；波动率倒数法则按各资产自身波动率的倒数配置权重。因此，两种策略得到的权重和指标不同。

# %% [markdown]
# <a id="separating-what-timing-costs-from-what-trading-costs"></a>
#
# ### 分开衡量执行时序与交易成本的影响
#
# 向量化路径按收盘至收盘收益计算，每天再平衡至固定的最大夏普比率目标。两条引擎路径使用相同的日度目标时间表，按下一根 K 线成交，使用测试期真实 OHLCV 数据。零成本引擎隔离时序和引擎机制的影响，计入成本的引擎再加入佣金与滑点。

# %% [markdown]
# 在测试期的每根 K 线上提交相同的固定目标权重。


# %%
class DailyTargetWeightStrategy(Strategy):
    def __init__(self, target_weights: dict[str, float], allow_short: bool):
        self.target_weights = target_weights
        self.executor = TargetWeightExecutor(
            config=RebalanceConfig(
                min_trade_value=0.0,
                min_weight_change=0.0,
                allow_fractional=True,
                allow_short=allow_short,
            )
        )

    def on_data(self, timestamp, data, context, broker):
        targets = {asset: weight for asset, weight in self.target_weights.items() if asset in data}
        if targets:
            self.executor.execute(targets, data, broker)


# %%
# 用训练期确定的权重和测试期真实 OHLCV 构建引擎输入。
engine_target_weights = {
    asset: float(weight)
    for asset, weight in zip(selected_symbols, test_portfolios["Max Sharpe"], strict=False)
    if abs(float(weight)) > 1e-8
}
allow_short_engine = any(weight < 0 for weight in engine_target_weights.values())

test_prices_long = (
    etf_data.filter(pl.col("timestamp") > pl.lit(TRAIN_END).str.to_date())
    .select(["timestamp", "symbol", "open", "high", "low", "close", "volume"])
    .with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
    .sort(["timestamp", "symbol"])
)


# %%
def run_daily_target_engine(*, cost_aware: bool, return_column: str) -> pl.DataFrame:
    # 中文说明
    # 运行每日目标权重再平衡，可选择是否计入显式交易成本。
    """Run daily target rebalancing with or without explicit trading costs."""
    engine = Engine(
        feed=DataFeed(prices_df=test_prices_long),
        strategy=DailyTargetWeightStrategy(
            engine_target_weights,
            allow_short=allow_short_engine,
        ),
        config=BacktestConfig(
            initial_cash=100_000.0,
            execution_mode=ExecutionMode.NEXT_BAR,
            commission_type=(CommissionType.PERCENTAGE if cost_aware else CommissionType.NONE),
            commission_rate=COMMISSION_RATE if cost_aware else 0.0,
            slippage_type=SlippageType.PERCENTAGE if cost_aware else SlippageType.NONE,
            slippage_rate=SLIPPAGE_RATE if cost_aware else 0.0,
            allow_short_selling=allow_short_engine,
        ),
    )
    return (
        engine.run()
        .to_daily_pnl()
        .select(
            pl.col("date").cast(pl.Datetime("us")).alias("timestamp"),
            pl.col("return_pct").alias(return_column),
        )
    )


zero_cost_daily = run_daily_target_engine(
    cost_aware=False,
    return_column="zero_cost_return",
)
cost_aware_daily = run_daily_target_engine(
    cost_aware=True,
    return_column="cost_aware_return",
)

vectorized_daily = pl.DataFrame(
    {
        "timestamp": pl.Series(test_dates).cast(pl.Datetime("us")),
        "vectorized_return": np.asarray(test_portfolio_returns["Max Sharpe"]),
    }
)

# %%
# 仅在三条路径共有的测试日期上比较。
bridge = (
    vectorized_daily.join(zero_cost_daily, on="timestamp", how="inner")
    .join(cost_aware_daily, on="timestamp", how="inner")
    .drop_nulls(["vectorized_return", "zero_cost_return", "cost_aware_return"])
    .sort("timestamp")
)

bridge_stats = {}
for label, column in {
    "Vectorized": "vectorized_return",
    "Zero-cost engine": "zero_cost_return",
    "Cost-aware engine": "cost_aware_return",
}.items():
    portfolio_analysis = PortfolioAnalysis(
        returns=bridge[column],
        dates=bridge["timestamp"],
        risk_free=RISK_FREE_RATE,
        periods_per_year=252,
    )
    bridge_stats[label] = portfolio_analysis.compute_summary_stats()

# %%
# 显示文字：执行对照（仅用训练期拟合的最大夏普比率组合，每日再平衡至目标）：
print("Execution bridge (train-only Max Sharpe, daily target rebalancing):")
for label, stats in bridge_stats.items():
    # 显示文字：`{label}`：夏普比率=`{stats.sharpe_ratio:.3f}`，最大回撤=`{stats.max_drawdown:.2%}`，年化收益率=`{stats.annual_return:.2%}`
    print(
        f"  {label}: Sharpe={stats.sharpe_ratio:.3f}, "
        f"MaxDD={stats.max_drawdown:.2%}, Annual Return={stats.annual_return:.2%}"
    )

# %%
bridge_table = pl.DataFrame(
    [
        {
            "Mode": label,
            "Annual Return": stats.annual_return,
            "Sharpe": stats.sharpe_ratio,
            "Max Drawdown": stats.max_drawdown,
        }
        for label, stats in bridge_stats.items()
    ]
)
bridge_table

# %% [markdown]
# 三行结果，构成两项对照。向量化与零成本引擎之间只差执行时序与引擎机制：权重相同、价格相同，两者都不收费。零成本引擎和计入成本引擎之间只差设置区块声明的佣金与滑点。若直接对照向量化和计入成本两项结果，就会混淆两种影响，把全部差异都归入成本。

# %%
fig = go.Figure()
bridge_colors = {
    "Vectorized": COLORS["blue"],
    "Zero-cost engine": COLORS["amber"],
    "Cost-aware engine": COLORS["copper"],
}
for label, column in {
    "Vectorized": "vectorized_return",
    "Zero-cost engine": "zero_cost_return",
    "Cost-aware engine": "cost_aware_return",
}.items():
    fig.add_scatter(
        x=bridge["timestamp"],
        y=(1 + bridge[column]).cum_prod(),
        mode="lines",
        name=label,
        line=dict(color=bridge_colors[label]),
    )
# 显示文字：固定目标的交易量少，本例中时序影响超过成本
# 显示文字：日期
# 显示文字：初始 1 美元的净值
fig.update_layout(
    title="Frozen targets trade little, so timing outweighs cost here",
    xaxis_title="Date",
    yaxis_title="Growth of $1",
    height=420,
    legend=dict(
        yanchor="top",
        y=0.98,
        xanchor="left",
        x=0.02,
        bgcolor=COLORS["bg_light"],
    ),
)
# 显示文字：同一固定配置下三条一美元净值路径：向量化计算、零成本引擎和计入成本的引擎。三者始终接近，但存在微小且持续的差距。
show_plotly_with_alt(
    fig,
    "Three growth-of-one-dollar paths for the same frozen allocation: the vectorized calculation, the zero-cost engine, and the cost-aware engine, close together throughout with a small persistent gap.",
)

# %% [markdown]
# <a id="drawdown-analysis"></a>
#
# ### 回撤分析

# %%
# 最大夏普比率组合的回撤
cum_returns = (1 + np.array(test_portfolio_returns["Max Sharpe"])).cumprod()
running_max = np.maximum.accumulate(cum_returns)
drawdown = (cum_returns - running_max) / running_max

fig = go.Figure()

fig.add_scatter(
    x=test_dates,
    y=drawdown,
    mode="lines",
    fill="tozeroy",
    fillcolor="rgba(239, 68, 68, 0.25)",
    line=dict(color=COLORS["negative"], width=1),
    name="Drawdown",
)

# 标记最大回撤
max_dd_idx = np.argmin(drawdown)
fig.add_scatter(
    x=[test_dates[max_dd_idx]],
    y=[drawdown[max_dd_idx]],
    mode="markers",
    marker=dict(size=10, color=COLORS["blue"]),
    name=f"Max DD: {drawdown[max_dd_idx]:.1%}",
)

# 显示文字：损失集中在少数几次深而持久的下跌中
# 显示文字：日期
# 显示文字：回撤
fig.update_layout(
    title="Losses cluster into a few deep and persistent falls",
    xaxis_title="Date",
    yaxis_title="Drawdown",
    yaxis_tickformat=".0%",
    height=400,
)
# 显示文字：固定的最大夏普比率组合在测试窗口内的水下曲线。零线下方区域填色，最深处有标记。
show_plotly_with_alt(
    fig,
    "The underwater curve of the frozen maximum-Sharpe portfolio over the test window, filled below zero, with the deepest point marked.",
)

# %% [markdown]
# **解读**：水下曲线从投资者持有体验的角度展示均值－方差优化的结果。
# 即便平均夏普比率颇高，若损失集中在少数几次幅度深、持续久的回撤中，这个组合仍可能很难坚持持有。

# %% [markdown]
# <a id="where-each-strategy-landed-on-the-test-window"></a>
#
# ### 各策略在测试窗口内的落点

# %%
# 按夏普比率着色的风险－收益散点图
metrics_for_plot = []
for name in test_portfolios:
    row = comparison_df.filter(pl.col("Portfolio") == name).row(0, named=True)
    metrics_for_plot.append(
        {
            "Portfolio": name,
            "Return": row["Annual Return"],
            "Volatility": row["Annual Vol"],
            "Sharpe": row["Sharpe"],
            "MaxDD": row["Max DD"],
        }
    )

plot_df = pl.DataFrame(metrics_for_plot).to_pandas()

# 显示文字：测试期较高的收益伴随集中的股票风险
fig = px.scatter(
    plot_df,
    x="Volatility",
    y="Return",
    color="Sharpe",
    text="Portfolio",
    size_max=30,
    color_continuous_scale=ml4t_diverging(),
    title="Higher test return comes with concentrated equity risk",
)

fig.update_traces(textposition="top center", marker=dict(size=16), cliponaxis=False)
fig.update_layout(
    xaxis_tickformat=".0%",
    yaxis_tickformat=".0%",
    height=500,
    margin=dict(l=90, r=100, t=90),
)
# 显示文字：五种配置的散点图，横轴为测试期年化波动率，纵轴为年化收益率，各点有名称标记，并按夏普比率着色。
show_plotly_with_alt(
    fig,
    "Scatter of the five allocations, test-period annualized volatility against annualized return, each point labelled and coloured by Sharpe ratio.",
)

# %% [markdown] tags=["results"]
# <a id="what-this-run-produced"></a>
#
# ### 本次运行得出了什么
#
# 结果见两张表。前沿图之后的全样本表描述了样本内的几何关系，展示了用全部观测数据估计参数时，五个组合在风险与收益图上的位置。仅凭这些位置，无法判断组合今后的表现。划分训练期和测试期后得到的比较表衡量了样本外表现。五组权重均在训练截止时固定，所用数据截至训练截止日（含当日），随后用固定权重评估各组合在此后数年的表现。整个过程没有依据测试结果选择配置方法。
#
# 两张表应当作为两项独立分析来读。它们使用的权重不同：前沿图中各组合的权重基于全样本数据确定，测试表中的权重则在训练截止时就已固定。将两表中的指标相减，得到的是不同配置之间的差异，无法据此衡量同一组固定权重在样本外的表现下降了多少。要衡量固定组合的估计误差，需要比较训练期估计对这组权重所预测的表现与同一组权重随后取得的实际表现。两张表都没有作这项比较。同理，上面输出的持仓数量描述的是全样本组合，只能反映各方法在这组估计值下的持仓集中程度，无法据此确定测试结果的成因。优化器只持有三十只基金中的少数几只，而三种无须估计预期收益率的启发式方法都持有全部三十只基金。
#
# 执行对照表应单独解读。三行结果的差别仅在于回测模拟了哪些因素。向量化计算与零成本引擎之间的差距反映成交时序和引擎执行机制的影响，零成本引擎与计入成本的引擎之间的差距则反映佣金和滑点的影响。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **前沿描绘的是样本，而非一份现成的投资菜单。** 每个点都表示*给定*从已展示数据估计出的参数时，优化器会为投资者选择的位置。在全样本绘制前沿只具描述性。要了解它对未来能说明什么，需要在一个窗口估计、另一个窗口评分，本篇后半段便如此操作。
# 2. **优化器对估计最不准确的输入最为敏感。** 每项资产的预期收益取自两个价格，但每对资产的协方差取自数千个观测。前者变动时，解的变化大得多，这正是最大夏普比率权重往往集中在几只资产、又很少能稳定维持该配置的原因。
# 3. **高条件数反映的是冗余，不能直接解读为风险高。** 资产同步变动时，某些方向几乎不再独立波动，而求逆时恰要除以这些方向的微小特征值，因而条件数上升。在信赖优化器输出前就应检查该数值。
# 4. **少估计一些参数，本身就是一种策略。** 等权无须估计参数，波动率倒数只估计方差，等风险贡献估计协方差但无须估计收益率。各方法舍弃表达某些市场判断的能力，也避免必须作出那些判断。在测试窗口中可以观察这项取舍的代价。
# 5. **将配置与回测相比时，分开衡量时序和成本。** 向量化计算与零成本引擎之间的差异在于交易何时发生；零成本引擎与计入成本的引擎之间的差异才对应交易花费。将二者合并会把成交机制的影响误算成费用。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 在一个固定投资范围内仅设一个训练窗口和一个测试窗口。改变分割日期会产生不同权重，排名也可能不同；本例没有估计这种变化的幅度。
# - 预期收益率向量采用首末价格计算的增长率。这是有根据但噪声很大的选择，本笔记本采用它，部分原因正是要研究这种噪声。
# - 整个测试窗口使用固定权重，每天再平衡回目标。真实配置通常会定期重估，由此产生额外换手和新一轮估计误差。
# - 全程仅做多且全额投资。允许卖空会拓宽前沿，也会使持仓集中问题严重得多。
#
# **下一篇：** [`03_robust_optimization`](03_robust_optimization.ipynb) 用收缩与稳健协方差估计器直接处理估计难题，并衡量它们是否有帮助。
