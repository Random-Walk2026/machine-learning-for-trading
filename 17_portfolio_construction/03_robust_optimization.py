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
# <a id="allocations-that-estimate-less"></a>
#
# # 减少估计需求的组合配置方法
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# `02_mean_variance_optimization` 最后留下一个问题：误差最大的输入左右了优化器的答案，几乎全部资金都集中在两只资产上。应对方法有两类，本篇分别实现。
#
# 一类改进估计。Ledoit–Wolf 收缩将样本协方差拉向有结构的目标，以已知方向的偏差换取更小的样本间波动。另一类改变目标，使其少依赖估计：风险平价、最小方差和最小条件回撤均舍弃预期收益向量，单以风险为目标；等权配置则完全无需优化。
#
# 所有配置都先在训练窗口拟合、冻结，再用之后的窗口评分。另用实际执行模拟量化实施其中一项配置的成本。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 拟合收缩协方差估计量，说明收缩的收益与代价。
# - 构建等风险贡献、最小方差及最小尾部损失的配置，辨明各自需要的输入。
# - 用数值衡量集中度，并据此比较估计需求不同的方法。
# - 检验按训练期回撤拟合的配置，此后是否真的有较浅的回撤。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
# 第 17 章第 17.5 节“均值–方差优化与马科维茨诅咒”。
#
# <a id="prerequisites"></a>
#
# ## 先修知识
#
# - `02_mean_variance_optimization` 提出了本篇各方法要回答的问题。
# - 来自标准数据集的 ETF 日频价格。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备工作

# %%
# 中文说明
# 使用 Ledoit–Wolf 收缩、风险贡献、滚动夏普及执行模拟比较 Riskfolio-Lib 的组合配置器。
"""Compare Riskfolio-Lib allocators with Ledoit-Wolf shrinkage, risk contributions, rolling Sharpe, and an execution bridge."""

import cvxpy.reductions.matrix_stuffing as cvxpy_matrix_stuffing
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
import riskfolio as rp
from cvxpy.problems.problem import Problem as _CvxpyProblem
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

# 评估
from ml4t.diagnostic.evaluation import (
    PortfolioAnalysis,
)

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_diverging, ml4t_palette, show_plotly_with_alt

# %% [markdown]
# Riskfolio-Lib 用于调用 CVXPY 的接口在不同 CVXPY 版本间有变化。下面的检查会将版本不匹配报告为环境问题，避免其后来表现为原因不明的求解器故障。


# %%
missing_cvxpy_symbols = [
    name
    for name in ("extract_lower_bounds", "extract_upper_bounds")
    if not hasattr(cvxpy_matrix_stuffing, name)
]
if not hasattr(_CvxpyProblem, "_supports_cpp"):
    missing_cvxpy_symbols.append("Problem._supports_cpp")
if missing_cvxpy_symbols:
    raise RuntimeError(
        "Incompatible cvxpy runtime for Riskfolio-Lib. Install the supported CVXPY stack. "
        f"Missing symbols: {missing_cvxpy_symbols}"
    )

# %% tags=["parameters"]
# 生产默认值；在持续集成测试中由 Papermill 覆盖
SEED = 42
TRAIN_END = "2019-12-31"
COMMISSION_RATE = 0.0005
SLIPPAGE_RATE = 0.0005

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="1-data-acquisition"></a>
#
# ## 1. 获取数据
#
# 下方的 `ETF_UNIVERSE` 列出了十一只交易所交易基金，每只对应一种大类敞口：美国股票包括标普 500、纳斯达克 100 和罗素 2000；美国以外的股票包括发达市场和新兴市场；固定收益包括美国综合债券指数、长期美国国债和高收益公司债；此外还有黄金、房地产和大宗商品。每只基金本身都是分散化的资产篮子，因此在这些基金间分配资金属于资产配置决策，可以单独考察估计问题，无须同时处理个别证券的选择问题。这里有意缩小了资产池：十一只资产需要估计 55 个资产间协方差，而上一篇笔记本中的三十只资产需要估计 435 个。

# %%
# 多资产 ETF 池
ETF_UNIVERSE = {
    # 美国股票
    "SPY": "S&P 500",
    "QQQ": "NASDAQ 100",
    "IWM": "Russell 2000",
    # 国际股票
    "EFA": "EAFE (Developed)",
    "EEM": "Emerging Markets",
    # 固定收益
    "AGG": "US Aggregate Bond",
    "TLT": "Long Treasury",
    "HYG": "High Yield Corporate",
    # 另类资产
    "GLD": "Gold",
    "VNQ": "Real Estate",
    "DBC": "Commodities",
}

SYMBOLS = list(ETF_UNIVERSE.keys())
START_DATE = "2015-01-01"
END_DATE = "2023-12-31"

# %%
# 从标准 ETF 数据读取本教学示例固定的资产池。
etf_data = load_etfs(symbols=SYMBOLS, start_date=START_DATE, end_date=END_DATE)
prices = (
    etf_data.select(["timestamp", "symbol", "close"])
    .pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
    .fill_null(strategy="forward")
    .drop_nulls()
    .select(["timestamp", *SYMBOLS])
)
close_prices = prices.to_pandas().set_index("timestamp")
# 显示文字：载入 `{close_prices.shape[1]}` 只 ETF 的 `{len(close_prices):,}` 天数据
print(f"Loaded {len(close_prices):,} days for {close_prices.shape[1]} ETFs")

# %%
# 在切分前一次性计算收益，使测试期首日收益仍以上一个训练日的收盘价为分母。
returns = close_prices.pct_change().dropna()
train_returns = returns.loc[:TRAIN_END]
test_returns = returns.loc[returns.index > TRAIN_END]

if train_returns.empty or test_returns.empty:
    raise ValueError("Both train and test windows must contain returns")
if train_returns.index.max() >= test_returns.index.min():
    raise ValueError("Train and test windows overlap")

# 显示文字：训练期收益：`{train_returns.index.min().date()}` 至 `{train_returns.index.max().date()}`（`{len(train_returns):,}` 条观测）
print(
    f"Training returns: {train_returns.index.min().date()} to "
    f"{train_returns.index.max().date()} ({len(train_returns):,} observations)"
)
# 显示文字：测试期收益：`{test_returns.index.min().date()}` 至 `{test_returns.index.max().date()}`（`{len(test_returns):,}` 条观测）
print(
    f"Test returns: {test_returns.index.min().date()} to "
    f"{test_returns.index.max().date()} ({len(test_returns):,} observations)"
)

# %% [markdown]
# 这个固定资产池有意混合股票、久期、信用与实物资产敞口。所用数据是当前版本的 ETF 历史，并非每个历史时点的成分记录，因此适于说明配置机制，不能作为无幸存者偏差的策略检验。

# %% [markdown]
# <a id="2-correlation-analysis"></a>
#
# ## 2. 相关性分析
#
# 相关性图和以下所有配置器拟合都只使用训练期观测。

# %%
# 训练期相关矩阵，隐藏重复的上三角部分。
corr_matrix = train_returns.corr()
corr_values = corr_matrix.to_numpy()
mask = np.triu(np.ones_like(corr_values, dtype=bool), k=1)
heatmap_values = np.where(mask, np.nan, corr_values)
heatmap_text = np.where(mask, "", np.round(corr_values, 2).astype(str))
off_diagonal = corr_matrix.where(~np.eye(len(corr_matrix), dtype=bool)).stack()
strongest_pair = off_diagonal.idxmax()
# 显示文字：相关性最高的一对：`{ETF_UNIVERSE[strongest_pair[0]]}` 与 `{ETF_UNIVERSE[strongest_pair[1]]}`，相关系数 `{float(off_diagonal.max()):.2f}`
print(
    f"Most correlated pair: {ETF_UNIVERSE[strongest_pair[0]]} and "
    f"{ETF_UNIVERSE[strongest_pair[1]]}, at {float(off_diagonal.max()):.2f}"
)

fig = go.Figure(
    data=go.Heatmap(
        z=heatmap_values,
        x=[ETF_UNIVERSE[s] for s in corr_matrix.columns],
        y=[ETF_UNIVERSE[s] for s in corr_matrix.index],
        colorscale=ml4t_diverging(),
        zmid=0,
        zmin=-1,
        zmax=1,
        text=heatmap_text,
        texttemplate="%{text}",
        textfont={"size": 10},
        hoverongaps=False,
        colorbar=dict(title="Correlation"),
    )
)

# 显示文字：相关性按资产类别成簇，收缩估计可以利用这种结构
fig.update_layout(
    title="Correlation clusters by asset class, which is what shrinkage exploits",
    height=550,
    margin=dict(l=135, b=125, r=40),
)
# 显示文字：十一只 ETF 在训练窗口中的下三角相关性热图，各格标注数值。股票基金内部形成暖色块，股票与长期国债之间则颜色较冷。
show_plotly_with_alt(
    fig,
    "Lower-triangle correlation heatmap of eleven ETFs over the training window, each cell labelled, with warm blocks within the equity funds and cooler values between equities and long Treasuries.",
)

# %% [markdown]
# <a id="3-six-allocations-and-what-each-one-has-to-estimate"></a>
#
# ## 3. 六种配置及各自需要估计的量
#
# 六种方法都只在训练窗口拟合，不接触测试观测。需要预期收益时使用训练窗口的样本均值；需要协方差时使用 Ledoit–Wolf 收缩估计，避免直接使用原始样本矩阵。全篇的无风险门槛为零，所以下文夏普比率均为原始收益与风险之比。
#
# 风险平价的目标是尽量减小各资产风险贡献之间的离散程度：
#
# $$\min_w \sum_{i=1}^{N} \left( w_i \cdot (\Sigma w)_i - \frac{w^\top \Sigma w}{N} \right)^2$$
#
# 其中 $(\Sigma w)_i$ 为资产 $i$ 的边际风险贡献。在最优解处，各资产对组合方差的贡献相等。
#
# 1. **均值–方差（最大夏普）**同时需要预期收益向量和协方差两项输入。
# 2. **最小方差**只需要协方差。
# 3. **风险平价**也称等风险贡献，只需要协方差。
# 4. **层次风险平价（HRP）**也只需要协方差，但会将其解读为相关性分组树，不对矩阵求逆。`06_hierarchical_risk_parity` 逐步构建它；本篇将其作为被比较的方法之一。
# 5. **最小 CDaR** 不需要上述两类输入。**条件风险回撤（CDaR）**指收益路径经历过的最严重回撤的平均值，所取的是回撤分布而不是收益分布的尾部。最小化它直接使用已实现的路径，无需协方差估计。
# 6. **等权**无需估计任何输入，是其他五种方法要超越的基准。
#
# Riskfolio-Lib 用一对字符串描述目标：一个指定风险度量，另一个指定对其执行什么优化。下表把六种方法中的四种映射为具体调用。层次风险平价走不同入口，等权则无需求解，因此在后面的函数中分开处理。


# %%
OPTIMIZATION_SPECS = {
    "max_sharpe": {
        "name": "Max Sharpe (MVO)",
        "call": lambda port: port.optimization(
            model="Classic", rm="MV", obj="Sharpe", rf=0, hist=True
        ),
    },
    "min_variance": {
        "name": "Minimum Variance",
        "call": lambda port: port.optimization(
            model="Classic", rm="MV", obj="MinRisk", rf=0, hist=True
        ),
    },
    "risk_parity": {
        "name": "Risk Parity",
        "call": lambda port: port.rp_optimization(model="Classic", rm="MV", rf=0, hist=True),
    },
    "min_cdar": {
        "name": "Min CDaR",
        "call": lambda port: port.optimization(
            model="Classic", rm="CDaR", obj="MinRisk", rf=0, hist=True
        ),
    },
}


# %%
def optimize_portfolio(method: str, fit_returns: pd.DataFrame) -> dict:
    # 中文说明
    # 在给定的收益窗口上拟合一种稳健资产配置方法。
    """Fit one robust allocation method on the supplied return window."""
    if method == "equal_weight":
        weights = {symbol: 1 / len(SYMBOLS) for symbol in SYMBOLS}
        return {"name": "Equal Weight", "weights": weights, "covariance": None}

    if method == "hrp":
        w = rp.HCPortfolio(returns=fit_returns).optimization(
            model="HRP",
            codependence="pearson",
            rm="MV",
            rf=0,
            linkage="ward",
            max_k=10,
            leaf_order=True,
            method_cov="ledoit",
        )
        weights = w["weights"].to_dict() if w is not None else None
        return {"name": "HRP", "weights": weights, "covariance": None}

    if method not in OPTIMIZATION_SPECS:
        raise ValueError(f"Unknown method: {method}")

    port = rp.Portfolio(returns=fit_returns)
    port.assets_stats(method_mu="hist", method_cov="ledoit")
    spec = OPTIMIZATION_SPECS[method]
    w = spec["call"](port)

    return {
        "name": spec["name"],
        "weights": w["weights"].to_dict() if w is not None else None,
        "covariance": port.cov.copy(),
    }


# %% [markdown]
# 在求解结果进入图表或绩效计算之前，拒绝不完整或无效的输出。


# %%
def validate_weights(method: str, weights: dict[str, float]) -> None:
    # 中文说明
    # 检查标的覆盖、数值有限性、只做多的边界和预算约束。
    """Validate symbol coverage, finiteness, long-only bounds, and the budget."""
    if set(weights) != set(SYMBOLS):
        missing = sorted(set(SYMBOLS) - set(weights))
        extra = sorted(set(weights) - set(SYMBOLS))
        raise ValueError(f"{method} returned incomplete symbols: missing={missing}, extra={extra}")

    ordered = np.array([weights[symbol] for symbol in SYMBOLS], dtype=float)
    if not np.isfinite(ordered).all():
        raise ValueError(f"{method} returned non-finite weights")
    if ordered.min() < -1e-8:
        raise ValueError(f"{method} violated the long-only boundary")
    if not np.isclose(ordered.sum(), 1.0, atol=1e-6):
        raise ValueError(f"{method} weights sum to {ordered.sum():.8f}, not one")


# %%
# 各种数据驱动方法均仅使用训练观测拟合，随后固定权重。
METHODS = [
    "max_sharpe",
    "min_variance",
    "risk_parity",
    "hrp",
    "min_cdar",
    "equal_weight",
]

results = {}
for method in METHODS:
    result = optimize_portfolio(method, train_returns)
    if result["weights"] is None:
        raise RuntimeError(f"{method} optimization returned no weights.")
    validate_weights(method, result["weights"])
    results[method] = result
    # 显示文字：`{result['name']}`：使用 `{len(train_returns):,}` 条训练收益拟合
    print(f"  {result['name']}: fitted on {len(train_returns):,} training returns")

# %% [markdown]
# <a id="5-weight-comparison"></a>
#
# ## 5. 权重比较

# %%
# 所有权重数组均按标的键构造，不依赖字典的插入顺序。
weight_matrix = np.array(
    [[results[method]["weights"].get(symbol, 0.0) for symbol in SYMBOLS] for method in METHODS]
)
method_names = [results[method]["name"] for method in METHODS]
effective_n = {
    results[method]["name"]: 1 / np.square(weight_matrix[position]).sum()
    for position, method in enumerate(METHODS)
}
top_weights = {
    results[method]["name"]: float(weight_matrix[position].max())
    for position, method in enumerate(METHODS)
}

# %% [markdown]
# 热图展示各方法将资金投向何处。坐标轴与数值均使用相同的标的顺序，优化器内部字典的次序无法把资产标签配错。

# %%
fig = go.Figure(
    data=go.Heatmap(
        z=weight_matrix,
        x=[ETF_UNIVERSE[symbol] for symbol in SYMBOLS],
        y=method_names,
        colorscale=ml4t_palette(5)[::-1],
        zmin=0,
        zmax=float(weight_matrix.max()),
        text=np.round(weight_matrix, 2),
        texttemplate="%{text:.2f}",
        colorbar=dict(title="Weight"),
    )
)
# 显示文字：即使仅使用相同训练数据，不同优化器的资金配置也显著不同
# 显示文字：资产
# 显示文字：配置方法
fig.update_layout(
    title="Training-only optimizers allocate capital in markedly different ways",
    xaxis_title="Asset",
    yaxis_title="Allocation method",
    height=470,
    margin=dict(l=130, b=120, r=40),
)
# 显示文字：组合权重热图，每行一种配置，每列一只 ETF，各格标明权重。
show_plotly_with_alt(
    fig,
    "Heatmap of portfolio weight, one row per allocation method and one column per ETF, each cell labelled with its weight.",
)

# %%
concentration_order = sorted(effective_n, key=effective_n.get)
fig = go.Figure(
    go.Bar(
        x=[effective_n[name] for name in concentration_order],
        y=concentration_order,
        orientation="h",
        marker_color=[
            COLORS["amber"] if name == "Equal Weight" else COLORS["blue"]
            for name in concentration_order
        ],
        text=[f"{effective_n[name]:.1f}" for name in concentration_order],
        textposition="outside",
    )
)
# 显示文字：目标函数不含分散化项时，持仓会集中
# 显示文字：有效持仓数，$N_{eff}=1/\sum_i w_i^2$
# 显示文字：配置方法
fig.update_layout(
    title="An objective without a diversification term concentrates",
    xaxis_title=r"Effective positions, $N_{eff}=1/\sum_i w_i^2$",
    yaxis_title="Allocation method",
    height=420,
    showlegend=False,
    margin=dict(l=135, r=40),
)
# 显示文字：按从最集中到最分散的顺序，以水平条形图显示各配置方法的有效持仓数。等权位于取值范围顶部，以醒目颜色标出。
show_plotly_with_alt(
    fig,
    "Horizontal bars of effective positions per allocation method, sorted from the most concentrated to the least, with equal weight highlighted at the top of the range.",
)

# %%
for name, positions in sorted(effective_n.items(), key=lambda item: item[1]):
    # 显示文字：`{name:<20}`：有效持仓数 `{positions:5.2f}`，最大权重 `{top_weights[name]:.1%}`
    print(
        f"{name:<20} {positions:5.2f} effective positions, largest weight {top_weights[name]:.1%}"
    )

# %% [markdown]
# 有效持仓数是权重平方和的倒数。将资金均分给五只资产，有效持仓数就是五；将资金全部投到一只资产上，有效持仓数就是一。
#
# 这一排序与上一个笔记本给人的预期不同。去掉预期收益向量并不能解决持仓集中的问题：最小方差和最小条件回撤组合的有效持仓数都*少于*最大夏普组合。原因在于，最小化单一风险指标的目标会把资金集中到风险最低的那只资产上，其集中程度与最大化收益风险比时把资金集中到收益最高的那只资产上一样。两者都是角点解，因为各自的目标函数中都没有抵消这种集中倾向的项。
#
# 这些方法在榜单上分居两端，区别在于目标本身是否包含分散化要求。风险平价要求每只资产对组合风险的贡献相等，因此不能把大部分资金投到单一标的上。层次风险平价沿相关性聚类树逐层分配预算，资金分布得没有那么均匀，但仍然有所分散。等权配置则直接把均分资金设为答案。减少需要估计的量有助于提高稳定性，而持仓是否分散是另一个问题。

# %% [markdown]
# <a id="6-backtest-each-portfolio"></a>
#
# ## 6. 回测各个组合


# %%
def backtest_portfolio(weights: dict[str, float], evaluation_returns: pd.DataFrame) -> pd.Series:
    # 中文说明
    # 将冻结的目标权重按标的键应用到评估期每一期收益。
    """Apply frozen symbol-keyed target weights to each evaluation-period return."""
    weight_series = pd.Series(
        {symbol: float(weights[symbol]) for symbol in evaluation_returns.columns},
        dtype=float,
    )
    return evaluation_returns @ weight_series


# 对以后测试期的收益应用所有未再调整的配置，不根据测试表现选方法。
portfolio_returns = {}
for method, result in results.items():
    port_ret = backtest_portfolio(result["weights"], test_returns)
    portfolio_returns[result["name"]] = port_ret

returns_df = pd.DataFrame(portfolio_returns)
# 显示文字：固定权重测试：`{returns_df.index[0].date()}` 至 `{returns_df.index[-1].date()}`
print(f"Frozen-weight test: {returns_df.index[0].date()} to {returns_df.index[-1].date()}")

# %%
cumulative = (1 + returns_df).cumprod()
fig = go.Figure()
method_colors = {
    "Max Sharpe (MVO)": COLORS["neutral"],
    "Minimum Variance": COLORS["slate"],
    "Risk Parity": COLORS["blue"],
    "HRP": COLORS["copper"],
    "Min CDaR": COLORS["positive"],
    "Equal Weight": COLORS["amber"],
}
for col in cumulative.columns:
    fig.add_trace(
        go.Scatter(
            x=cumulative.index,
            y=cumulative[col],
            name=col,
            line=dict(
                color=method_colors[col],
                width=3 if col in {"Risk Parity", "Equal Weight"} else 1.5,
            ),
        )
    )

# 显示文字：此处全部权重都在相应评分窗口开始前固定
# 显示文字：日期
# 显示文字：初始 $1 的增长
fig.update_layout(
    title="Every weight here was fixed before the window it is scored on",
    xaxis_title="Date",
    yaxis_title="Growth of $1",
    height=500,
    legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01, bgcolor=COLORS["bg_light"]),
)
# 显示文字：测试窗口内六条一美元净值路径，每种固定配置一条，风险平价和等权的线条加粗。
show_plotly_with_alt(
    fig,
    "Six growth-of-one-dollar paths over the test window, one per frozen allocation, with risk parity and equal weight drawn thicker than the rest.",
)

# %% [markdown]
# <a id="7-performance-comparison"></a>
#
# ## 7. 绩效比较

# %%
# 为每个权重已固定的组合计算测试期绩效数值。
metrics_data = []

for name, ret in portfolio_returns.items():
    analysis = PortfolioAnalysis(
        returns=ret.values,
        risk_free=0.0,
        periods_per_year=252,
    )
    metrics = analysis.compute_summary_stats()

    metrics_data.append(
        {
            "portfolio": name,
            "annual_return": metrics.annual_return,
            "annual_volatility": metrics.annual_volatility,
            "sharpe": metrics.sharpe_ratio,
            "sortino": metrics.sortino_ratio,
            "max_drawdown": metrics.max_drawdown,
            "calmar": metrics.calmar_ratio,
        }
    )

metrics_df = pl.DataFrame(metrics_data).sort("sharpe", descending=True)
metrics_df

# %% [markdown]
# 此处所有数字皆基于测试期、以零为无风险门槛，权重在期前拟合，此后不再更改。各方法因而可公平比较，但结果只描述某一段历史。领跑者并不是因为在表中领先才入选，这里也没有估计换一个时间窗口会如何排名。

# %% [markdown]
# 向量化路径按相邻收盘价计算收益，每天将权重调回已固定的风险平价目标。两条引擎路径都使用测试期的实际 OHLCV 数据，每天提交相同的目标权重。零成本路径用于单独考察下一根价格柱成交的时序和引擎机制所产生的合计影响；第二条引擎路径再加入交易成本。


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
# 准备实际训练期后 OHLCV，以及只在训练期拟合的风险平价配置目标。
bridge_name = "Risk Parity"
engine_target_weights = {
    symbol: float(results["risk_parity"]["weights"][symbol]) for symbol in SYMBOLS
}
allow_short_engine = any(weight < 0 for weight in engine_target_weights.values())
test_prices_long = (
    etf_data.filter(pl.col("timestamp") > pl.lit(TRAIN_END).str.to_date())
    .select(["timestamp", "symbol", "open", "high", "low", "close", "volume"])
    .drop_nulls()
    .with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
    .sort(["timestamp", "symbol"])
)

# %% [markdown]
# 分别在零成本、以及明确设置 5 个基点佣金加 5 个基点滑点的假设下运行每日目标权重执行引擎。


# %%
def run_daily_target_engine(*, cost_aware: bool, return_column: str) -> pl.DataFrame:
    # 中文说明
    # 运行每日目标权重再平衡，可选是否显式计入交易成本。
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
            commission_type=CommissionType.PERCENTAGE if cost_aware else CommissionType.NONE,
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


# %% [markdown]
# 两次引擎运行的唯一区别是是否扣费，两者之间的差额即为所设成本。


# %%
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
        "timestamp": pl.Series(returns_df.index.to_list()).cast(pl.Datetime("us")),
        "vectorized_return": portfolio_returns[bridge_name].to_numpy(),
    }
)

# %%
# 只在三条路径共有的测试日期进行比较。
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
    analysis = PortfolioAnalysis(
        returns=bridge[column],
        dates=bridge["timestamp"],
        risk_free=0.0,
        periods_per_year=252,
    )
    bridge_stats[label] = analysis.compute_summary_stats()

# 显示文字：执行对照（仅用训练期估计的风险平价，每日再平衡到目标）：
print("Execution bridge (train-only risk parity, daily target rebalancing):")
for label, stats in bridge_stats.items():
    # 显示文字：`{label}`：夏普=`{stats.sharpe_ratio:.3f}`，最大回撤=`{stats.max_drawdown:.2%}`，年化收益=`{stats.annual_return:.2%}`
    print(
        f"  {label}: Sharpe={stats.sharpe_ratio:.3f}, "
        f"MaxDD={stats.max_drawdown:.2%}, Annual Return={stats.annual_return:.2%}"
    )

# %%
fig = go.Figure()
bridge_columns = {
    "Vectorized": "vectorized_return",
    "Zero-cost engine": "zero_cost_return",
    "Cost-aware engine": "cost_aware_return",
}
bridge_colors = {
    "Vectorized": COLORS["blue"],
    "Zero-cost engine": COLORS["amber"],
    "Cost-aware engine": COLORS["copper"],
}
for label, column in bridge_columns.items():
    fig.add_scatter(
        x=bridge["timestamp"],
        y=(1 + bridge[column]).cum_prod(),
        mode="lines",
        name=label,
        line=dict(color=bridge_colors[label]),
    )

annual_cost_gap = (
    bridge_stats["Zero-cost engine"].annual_return - bridge_stats["Cost-aware engine"].annual_return
)
# 显示文字：佣金与滑点消耗的年化收益：`{annual_cost_gap:.2%}`
print(f"Annualized return given up to commission and slippage: {annual_cost_gap:.2%}")

# 显示文字：在同一配置上，所设交易成本实际扣除了多少收益
# 显示文字：日期
# 显示文字：初始 $1 的增长
fig.update_layout(
    title="What the declared trading costs take out of the same allocation",
    xaxis_title="Date",
    yaxis_title="Growth of $1",
    height=440,
    legend=dict(bgcolor=COLORS["bg_light"]),
)
# 显示文字：固定风险平价配置的三条一美元净值路径：向量化、零成本引擎、扣费引擎。
show_plotly_with_alt(
    fig,
    "Three growth-of-one-dollar paths for the frozen risk-parity allocation: vectorized, zero-cost engine and cost-aware engine.",
)

# %% [markdown]
# 向量化与零成本引擎的差异体现下一价格柱成交的时序和引擎机制；零成本与扣费引擎的差异则反映相同配置目标下所设的交易成本。

# %%
# 在绘制类似有效前沿的比较图之前，先准备风险与收益输入。
risk_return_data = []
for name, ret in portfolio_returns.items():
    ret_arr = ret.to_numpy(dtype=float)
    ann_ret = float(np.mean(ret_arr) * 252)
    ann_vol = float(np.std(ret_arr, ddof=1) * np.sqrt(252)) if len(ret_arr) > 1 else 0.0
    risk_return_data.append(
        {
            "name": name,
            "return": ann_ret * 100,
            "volatility": ann_vol * 100,
        }
    )

rr_df = pl.DataFrame(risk_return_data)

# %%
fig = go.Figure()
text_positions = {
    "Max Sharpe (MVO)": "top left",
    "Minimum Variance": "bottom left",
    "Risk Parity": "top center",
    "HRP": "top right",
    "Min CDaR": "bottom center",
    "Equal Weight": "top center",
}
for row in rr_df.iter_rows(named=True):
    name = row["name"]
    fig.add_scatter(
        x=[row["volatility"]],
        y=[row["return"]],
        text=[name],
        mode="markers+text",
        textposition=text_positions[name],
        cliponaxis=False,
        marker=dict(size=14, color=method_colors[name]),
        name=name,
        showlegend=False,
    )

x_min, x_max = rr_df["volatility"].min(), rr_df["volatility"].max()
y_min, y_max = rr_df["return"].min(), rr_df["return"].max()
# 显示文字：测试期收益与波动率体现各优化器的取舍
# 显示文字：年化波动率（%）
# 显示文字：年化收益率（%）
fig.update_layout(
    title="Test-period return and volatility expose the optimizer trade-offs",
    xaxis_title="Annualized Volatility (%)",
    yaxis_title="Annualized Return (%)",
    height=500,
    xaxis_range=[x_min - 1.2, x_max + 2.2],
    yaxis_range=[y_min - 1.2, y_max + 2.0],
    margin=dict(l=75, r=85, t=80, b=65),
)

# 显示文字：六种配置在测试期的年化波动率与年化收益率散点图，每个点标注方法名称。
show_plotly_with_alt(
    fig,
    "Scatter of the six allocations, test-period annualized volatility against annualized return, each point labelled with its method name.",
)

# %% [markdown]
# 各方法在训练窗口拟合后，用此测试区间评分。排序只描述此次切分，未用于重新调参。

# %% [markdown]
# <a id="8-drawdown-comparison"></a>
#
# ## 8. 回撤比较


# %%
# 计算回撤
def compute_drawdown(returns: pd.Series) -> pd.Series:
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.expanding().max()
    return (cumulative - running_max) / running_max


drawdowns = pd.DataFrame({name: compute_drawdown(ret) for name, ret in portfolio_returns.items()})

fig = go.Figure()

for col in drawdowns.columns:
    fig.add_trace(
        go.Scatter(
            x=drawdowns.index,
            y=drawdowns[col] * 100,
            name=col,
            opacity=1.0 if col in {"Risk Parity", "Equal Weight"} else 0.55,
            line=dict(
                color=method_colors[col],
                width=3 if col in {"Risk Parity", "Equal Weight"} else 1.5,
            ),
        )
    )

max_drawdowns = drawdowns.min()
shallowest_name = str(max_drawdowns.idxmax())
deepest_name = str(max_drawdowns.idxmin())
returns_by_name = {
    row["portfolio"]: row["annual_return"] for row in metrics_df.iter_rows(named=True)
}
# 显示文字：最浅回撤：`{shallowest_name}`，回撤 `{max_drawdowns[shallowest_name]:.1%}`，年化收益 `{returns_by_name[shallowest_name]:.2%}`
print(
    f"Shallowest fall: {shallowest_name} at {max_drawdowns[shallowest_name]:.1%}, "
    f"annualized return {returns_by_name[shallowest_name]:.2%}"
)
# 显示文字：最深回撤：`{deepest_name}`，回撤 `{max_drawdowns[deepest_name]:.1%}`，年化收益 `{returns_by_name[deepest_name]:.2%}`
print(
    f"Deepest fall:    {deepest_name} at {max_drawdowns[deepest_name]:.1%}, "
    f"annualized return {returns_by_name[deepest_name]:.2%}"
)

# 显示文字：较浅的回撤要付出收益上的代价
# 显示文字：日期
# 显示文字：回撤（%）
fig.update_layout(
    title="Shallower drawdowns are bought with return, not gained for free",
    xaxis_title="Date",
    yaxis_title="Drawdown (%)",
    height=450,
    legend=dict(bgcolor=COLORS["bg_light"]),
)
# 显示文字：测试期内六条水下净值曲线，每种配置一条，均在零线或以下。风险平价与等权以重点线型显示。
show_plotly_with_alt(
    fig,
    "Six underwater curves over the test window, one per allocation, all at or below zero, with risk parity and equal weight emphasized.",
)

# %% [markdown]
# 零代表各配置自身当时已达到的历史高点，因此曲线不会高于零。图上打印的两行将回撤最浅、最深的配置各自对应到其收益，这才是应做的比较。如果某个组合只是因为较少持有波动中的资产而跌幅较小，不能单凭此就说它更好。持有人偏好取舍的哪一端，并非数据能回答。

# %% [markdown]
# <a id="9-risk-contribution-analysis"></a>
#
# ## 9. 风险贡献分析
#
# 一只资产的**风险贡献占比**为 $w_i(\Sigma w)_i / (w^\top \Sigma w)$，即资产权重乘以它与组合的协方差，再除以组合方差。这样各份额相加为一，才能解释为占比。若笼统地说成“权重乘方差的导数再除以方差”，占比会因导数中的二倍因子而合计为二。风险平价的定义是使这些占比相等，下图便是对定义的检验。其他配置没有此约束，资本集中的地方，风险往往更集中。究竟放大几倍没有定数：提高某一权重，会同时改变该资产与组合的协方差以及组合总方差，两者对其贡献占比的作用方向相反。


# %%
def compute_risk_contribution(weights: dict[str, float], covariance: pd.DataFrame) -> pd.Series:
    # 中文说明
    # 在给定协方差模型下计算各资产对方差的百分比贡献。
    """Compute percentage variance contributions under a supplied covariance model."""
    symbols = list(covariance.columns)
    w = pd.Series({symbol: float(weights[symbol]) for symbol in symbols}, dtype=float)
    cov = covariance.loc[symbols, symbols]
    port_var = float(w @ cov @ w)
    if port_var <= 0:
        return pd.Series(0.0, index=w.index)
    marginal = cov @ w
    return w * marginal / port_var


# %%
# 使用各个 Riskfolio 优化器保留的、实际拟合时所用的 Ledoit–Wolf 协方差。
rc_methods = ["max_sharpe", "risk_parity", "min_variance"]
rc_table = pd.DataFrame(
    {
        results[m]["name"]: compute_risk_contribution(
            results[m]["weights"], results[m]["covariance"]
        )
        * 100
        for m in rc_methods
        if m in results
    }
)
rc_table = rc_table.reindex(SYMBOLS)
if not np.allclose(rc_table["Risk Parity"].sum(), 100.0, atol=1e-6):
    raise ValueError("Risk-parity contribution shares do not sum to 100%")

# %%
rc_values = rc_table.to_numpy().T
target_contribution = 100 / len(SYMBOLS)
rp_max_deviation = float(np.abs(rc_table["Risk Parity"].to_numpy() - target_contribution).max())
# 显示文字：风险平价的目标是每只资产占 `{target_contribution:.2f}`%。样本内实际占比与目标的最大偏差为 `{rp_max_deviation:.1e}` 个百分点，来自求解器容差，而非仍有风险失衡。
print(
    f"Risk parity's target share is {target_contribution:.2f}% per asset. Its largest deviation "
    f"from that target in sample is {rp_max_deviation:.1e} percentage points, which is the "
    "solver's tolerance rather than a residual imbalance."
)

fig = go.Figure(
    data=go.Heatmap(
        z=rc_values,
        x=[ETF_UNIVERSE[symbol] for symbol in SYMBOLS],
        y=list(rc_table.columns),
        colorscale=ml4t_palette(5)[::-1],
        zmin=0,
        zmax=float(np.nanmax(rc_values)),
        text=np.round(rc_values, 1),
        texttemplate="%{text:.1f}%",
        colorbar=dict(title="Variance contribution (%)"),
    )
)
# 显示文字：这些配置中只有一种令各资产的风险贡献相等
# 显示文字：资产
# 显示文字：配置方法
fig.update_layout(
    title="Only one of these allocations equalizes risk rather than capital",
    xaxis_title="Asset",
    yaxis_title="Allocation method",
    height=390,
    margin=dict(l=135, b=120, r=40),
)
# 显示文字：方差贡献百分比热图，每行为一种配置，每列为一只 ETF。风险平价行在资产间近乎均匀，其余两行则较集中。
show_plotly_with_alt(
    fig,
    "Heatmap of percentage variance contribution, one row per allocation method and one column per ETF, with the risk-parity row nearly uniform across the assets and the other two rows concentrated.",
)

# %% [markdown]
# 用生成风险平价权重时的同一份 Ledoit–Wolf 协方差检验其风险贡献，最大夏普和最小方差两行则显示，资金配置的集中如何在方差贡献上进一步放大。

# %% [markdown]
# 用一个对角协方差小算例独立检验等风险贡献：按波动率倒数配置后，三只资产应各承担恰好三分之一的风险。


# %%
oracle_covariance = pd.DataFrame(
    np.diag([0.04, 0.09, 0.16]),
    index=["A", "B", "C"],
    columns=["A", "B", "C"],
)
oracle_raw_weights = 1 / np.sqrt(np.diag(oracle_covariance))
oracle_raw_weights /= oracle_raw_weights.sum()
oracle_weights = dict(zip(oracle_covariance.columns, oracle_raw_weights, strict=True))
oracle_contributions = compute_risk_contribution(oracle_weights, oracle_covariance)
np.testing.assert_allclose(oracle_contributions.to_numpy(), np.repeat(1 / 3, 3), atol=1e-12)
# 显示文字：对角协方差下等风险贡献（ERC）的基准检验：最大误差=`{abs(oracle_contributions - 1 / 3).max():.2e}`
print(f"Diagonal-covariance ERC oracle: max error={abs(oracle_contributions - 1 / 3).max():.2e}")

# %% [markdown]
# <a id="10-rolling-performance"></a>
#
# ## 10. 滚动表现

# %%
# 在 252 日窗口计算滚动夏普比率，最少要求 126 条观测。
window = 252
rolling_sharpe = pd.DataFrame()

for name, ret in portfolio_returns.items():
    rolling_mean = ret.rolling(window, min_periods=126).mean()
    rolling_std = ret.rolling(window, min_periods=126).std()
    rolling_sharpe[name] = (rolling_mean / rolling_std) * np.sqrt(252)

# 绘图
fig = go.Figure()

for col in rolling_sharpe.columns:
    fig.add_trace(
        go.Scatter(
            x=rolling_sharpe.index,
            y=rolling_sharpe[col],
            name=col,
            opacity=1.0 if col in {"Risk Parity", "Equal Weight"} else 0.5,
            line=dict(
                color=method_colors[col],
                width=3 if col in {"Risk Parity", "Equal Weight"} else 1.5,
            ),
        )
    )

fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], opacity=0.5)
fig.add_hline(y=1, line_dash="dot", line_color=COLORS["amber"], opacity=0.6)

# 显示文字：没有哪种配置在整个测试窗口一直领先
# 显示文字：日期
# 显示文字：滚动夏普比率（252 日窗口）
fig.update_layout(
    title="No allocation stays ahead across the whole test window",
    xaxis_title="Date",
    yaxis_title="Rolling Sharpe ratio (252-day window)",
    height=450,
    legend=dict(bgcolor=COLORS["bg_light"]),
)
# 显示文字：六种配置的滚动 252 日夏普比率随日期变化，多次相交，在零和一处绘制参照线。
show_plotly_with_alt(
    fig,
    "Six rolling 252-day Sharpe ratios against date, crossing each other repeatedly, with reference lines at zero and one.",
)

# %% [markdown]
# 滚动估计使用日收益率，窗口为 252 个交易日，至少需要 126 个观测值，并按 252 的平方根进行年化。这些估计用于诊断配置的稳定性，不作为选择配置的额外标准。

# %%
test_sharpes = {row["portfolio"]: row["sharpe"] for row in metrics_df.iter_rows(named=True)}
test_drawdowns = {row["portfolio"]: row["max_drawdown"] for row in metrics_df.iter_rows(named=True)}
for name, sharpe in sorted(test_sharpes.items(), key=lambda item: -item[1]):
    # 显示文字：`{name:<22}` 夏普 `{sharpe:6.3f}`，最大回撤 `{test_drawdowns[name]:7.1%}`
    print(f"{name:<22} Sharpe {sharpe:6.3f}   max drawdown {test_drawdowns[name]:7.1%}")
# 显示文字：`{'Risk parity, with costs':<22}` 夏普 `{bridge_stats['Cost-aware engine'].sharpe_ratio:6.3f}`
print(
    f"{'Risk parity, with costs':<22} Sharpe {bridge_stats['Cost-aware engine'].sharpe_ratio:6.3f}"
)

# %% [markdown]
# 将最后一行与第一行对读。它是同一风险平价配置经引擎并按声明收取佣金和滑点的结果，两者差距体现实际执行的代价。在它之前得出的排名都只是纸面组合的排名。

# %% [markdown] tags=["results"]
# <a id="what-this-run-produced"></a>
#
# ### 本次运行的结果
#
# 三张表分别回答不同问题。权重比较表显示各方法将资金投向何处，旁边的有效持仓数将集中程度量化。绩效表在测试窗口对六种冻结的配置评分。最后的执行对照把其中的风险平价交给收取指定佣金和滑点的回测引擎重跑。末行与上面纸面结果的差距体现实施成本。
#
# 绩效表的排序只描述此次切分。没有根据它重新拟合权重，这里也未估计同样六种配置若改换训练与测试分割点会如何排名。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **舍弃预期收益估计有助于稳定，不能自动实现分散。** 最小方差与最小条件回撤不使用收益预测，持仓仍比最大夏普更集中，因为最小化一种风险指标也可能像最大化一个比率那样给出角点解。使配置保持分散的是目标中的分散要求，风险平价具备这类条件，而两个最小化方法没有。
# 2. **对协方差做收缩，是有意用偏差换取较低方差。** Ledoit–Wolf 将样本矩阵拉向具有结构的目标，带来已知方向的偏差，但降低不同样本之间的估计波动。之所以接受这个代价，是因为优化器会对矩阵求逆，而求逆对方差的放大往往远甚于对偏差的放大。
# 3. **风险平价在拟合所用的协方差下令风险贡献相等。** 它不要求分配相同资金。风险贡献图显示样本内的偏差仅为很小的容差；样本外能否保持风险贡献相等，取决于相关性是否延续。
# 4. **训练期针对回撤优化，测试期不保证取得同样的保护。** 最小 CDaR 针对它已见过的尾部优化，应与其他方法的测试期回撤对照，再判断保护是否延续。
# 5. **有效持仓数以数值衡量集中度。** 它比目测柱形图更适合用来讨论集中程度，也是此处少数完全无须收益估计的指标之一。
# 6. **同时报告扣费与纸面结果。** 成交时序与费用属于不同机制，应分别明确；忽略两者的排名只对应无法按该假设持有的纸面组合。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 只有一个训练窗口、一个测试窗口和由十一只基金组成的资产池。换一个切分日期，各配置须重新拟合，排名也可能改变。
# - 测试窗口中目标权重不变，每日再平衡到目标。实际运作往往会定期重新估计，每次都可能带来额外换手和新的估计误差。
# - 全程只做多并保持满仓，因此最大夏普配置的集中程度看起来还算温和。
# - 无风险门槛为零，因此这里的夏普都是原始收益除以风险，并未扣除无风险收益。
#
# **下一篇：** [`04_kelly_criterion`](04_kelly_criterion.ipynb) 从“持有哪些资产”转向“应当让组合中多少资金承担风险”。第 17.5 节介绍马科维茨诅咒及本篇采用的稳健估计方法。
