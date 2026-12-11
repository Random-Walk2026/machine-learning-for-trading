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
# <a id="portfolio-optimization-library-comparison"></a>
#
# # 投资组合优化库对比
#
# **Docker 镜像**：`ml4t`
#
# 本笔记本用同一份训练面板比较 PyPortfolioOpt、Riskfolio-Lib 和 skfolio，然后固定各自的配置权重，用后续观测值评估表现。
#
# **学习目标**：
# - 通过三个库的 API 拟合可直接比较的均值－风险配置模型
# - 仅在训练窗口内进行前推式模型评估
# - 比较固定权重组合在测试期的风险、收益和集中度
# - 对照向量化配置结果与考虑执行机制的每日目标配置
#
# **教材对应内容**：第 17 章第 17.7 节（比较配置方法的表现）
#
# **先修内容**：`02_mean_variance_optimization`、`03_robust_optimization`

# %% [markdown]
# <a id="library-overview"></a>
#
# ## 库概览
#
# | 库 | 本笔记本中的用途 | 所用接口 |
# |---------|-----------------------|----------------|
# | **PyPortfolioOpt** | 经典配置、尾部风险、HRP 和带惩罚项的配置 | 优化器对象 |
# | **Riskfolio-Lib** | 多种风险度量和风险平价 | 投资组合对象 |
# | **skfolio** | 均值－风险配置、HRP 和前推评估 | sklearn 风格的估计器 |
#
# 本文比较的是 `ml4t` 镜像锁定的版本。各软件包的功能范围和发布节奏可能变化，这与本文演示的方法是两回事。

# %% [markdown]
# <a id="imports--settings"></a>
#
# ## 导入与设置

# %% [markdown]
# <a id="cvxpy-compatibility-check"></a>
#
# ### 检查 cvxpy 兼容性
#
# Riskfolio-Lib 依赖 cvxpy 的少量内部接口。如果已安装的 cvxpy 不兼容，尽早给出明确错误，避免执行到优化器深处才失败。

# %%
# 中文说明
# 比较三个投资组合库，均仅在训练期拟合，再用后续数据评估。
"""Compare three portfolio libraries with train-only fitting and later evaluation."""

import warnings
from contextlib import contextmanager
from unittest.mock import patch

import cvxpy as cp
import cvxpy.reductions.matrix_stuffing as cvxpy_matrix_stuffing
from cvxpy.problems.problem import Problem as _CvxpyProblem

missing_cvxpy_symbols = [
    name
    for name in ("extract_lower_bounds", "extract_upper_bounds")
    if not hasattr(cvxpy_matrix_stuffing, name)
]
if not hasattr(_CvxpyProblem, "_supports_cpp"):
    missing_cvxpy_symbols.append("Problem._supports_cpp")
if missing_cvxpy_symbols:
    raise RuntimeError(
        "Incompatible cvxpy runtime for the Riskfolio-Lib comparison notebook. "
        "Install the supported cvxpy stack instead of patching site-packages at runtime. "
        f"Missing symbols: {missing_cvxpy_symbols}"
    )

# %% [markdown]
# <a id="third-party-imports"></a>
#
# ### 导入第三方库

# %%
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
import riskfolio as rp
from IPython.display import Markdown, display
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
from plotly.subplots import make_subplots
from pypfopt import (
    EfficientCVaR,
    EfficientFrontier,
    HRPOpt,
    objective_functions,
    risk_models,
)
from scipy.optimize import linprog, minimize
from skfolio import RiskMeasure
from skfolio.cluster import HierarchicalClustering, LinkageMethod
from skfolio.distance import PearsonDistance
from skfolio.model_selection import WalkForward
from skfolio.moments import EmpiricalCovariance, EmpiricalMu
from skfolio.optimization import HierarchicalRiskParity, MeanRisk, ObjectiveFunction
from skfolio.prior import EmpiricalPrior
from sklearn.base import clone

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
# 正式运行的默认值；持续集成测试由 Papermill 覆盖
MAX_SYMBOLS = 0  # 0 = all
SEED = 42
TRAIN_END = "2021-12-31"
TRADING_DAYS = 252
RISK_FREE_RATE = 0.04
CVAR_CONFIDENCE = 0.95
FRONTIER_POINTS = 50
COMMISSION_RATE = 0.0005
SLIPPAGE_RATE = 0.0005
TRANSACTION_COST_PENALTY = 0.01
L2_GAMMA = 0.5
ACTIVE_WEIGHT_THRESHOLD = 0.001
WEIGHT_TOLERANCE = 1e-5
COMMON_WEIGHT_TOLERANCE = 5e-4
COMMON_OBJECTIVE_TOLERANCE = 1e-7
MAX_SHARPE_EXCESS_TOLERANCE = 1e-12
INFEASIBLE_MAX_SHARPE_POLICY = "cash"

# 共同使用的矩估计均基于日频算术收益。将年化门槛收益率除以年化因子，得到的线性超额收益目标与原目标完全一致。
RISK_FREE_RATE_DAILY = RISK_FREE_RATE / TRADING_DAYS

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="load-data"></a>
#
# ## 加载数据
#
# 三个库使用相同的训练行拟合，也使用相同的后续样本评分。因此，结果差异来自方法或默认设置，而非数据。

# %% [markdown]
# <a id="the-universe-and-where-the-training-window-ends"></a>
#
# ### 固定投资范围与训练窗口结束位置

# %%
# 固定的教学投资范围，覆盖多个资产类别
_FULL_UNIVERSE = [
    "SPY",
    "QQQ",
    "IWM",
    "EFA",
    "EEM",  # 股票
    "AGG",
    "TLT",
    "LQD",  # 固定收益
    "GLD",
    "VNQ",
    "DBC",  # 另类投资
]
# 配置
SYMBOLS = _FULL_UNIVERSE[:MAX_SYMBOLS] if MAX_SYMBOLS else _FULL_UNIVERSE
START_DATE = "2018-01-01"
END_DATE = "2024-12-01"

# %% [markdown]
# <a id="reading-the-panel"></a>
#
# ### 读取数据面板

# %%
etf_data = load_etfs(symbols=SYMBOLS, start_date=START_DATE, end_date=END_DATE).sort(
    ["timestamp", "symbol"]
)
# 显示文字：已加载 `{len(SYMBOLS)}` 只固定教学 ETF 的 `{etf_data.height:,}` 行数据
print(f"Loaded {etf_data.height:,} rows for {len(SYMBOLS)} fixed teaching ETFs")

# %% [markdown]
# <a id="one-column-per-fund-one-row-per-session"></a>
#
# ### 每只基金一列，每个交易日一行
#
# 每个库都接收这种结构的输入，即带有资产和时间两个维度的收益矩阵，再据此估计各阶矩。这是三者工作流程中的最后一个共同步骤。

# %%
# 先在 Polars 中整理好统一的数据面板，再转交原生使用 pandas 的优化器 API。
prices_wide = (
    etf_data.select(["timestamp", "symbol", "close"])
    .pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
    .fill_null(strategy="forward")
    .drop_nulls()
)
prices = prices_wide.to_pandas().set_index("timestamp")

returns = prices.pct_change().dropna()
tickers = prices.columns.tolist()
num_stocks = len(tickers)
train_prices = prices.loc[:TRAIN_END]
train_returns = returns.loc[:TRAIN_END]
test_returns = returns.loc[returns.index > TRAIN_END]

if train_returns.empty or test_returns.empty:
    raise RuntimeError("The declared training and test windows must both contain returns.")

# 显示文字：训练期：`{train_returns.index.min().date()}` 至 `{train_returns.index.max().date()}`（`{len(train_returns):,}` 个收益观测值）
print(
    f"Training: {train_returns.index.min().date()} to {train_returns.index.max().date()} "
    f"({len(train_returns):,} returns)"
)
# 显示文字：测试期：`{test_returns.index.min().date()}` 至 `{test_returns.index.max().date()}`（`{len(test_returns):,}` 个收益观测值）
print(
    f"Test: {test_returns.index.min().date()} to {test_returns.index.max().date()} "
    f"({len(test_returns):,} returns)"
)

# %% [markdown]
# 固定名单用于教学，没有按历史各时点重建指数成分。每种配置方法使用相同的训练行、算术样本矩和经济意义上的门槛收益率。

# %%
# 显示文字：所有最大夏普比率优化器的年化无风险门槛收益率均为 **`{RISK_FREE_RATE:.1%}`**。采用同一算术年化口径，传给日频 API 的值为 **`{RISK_FREE_RATE_DAILY:.6%}`**。
display(
    Markdown(
        f"All Max-Sharpe optimizers use an annual risk-free hurdle of "
        f"**{RISK_FREE_RATE:.1%}**. The daily APIs receive "
        f"**{RISK_FREE_RATE_DAILY:.6%}** under the same arithmetic annualization contract."
    )
)

# %% [markdown]
# <a id="part-1-pyportfolioopt"></a>
#
# ## 第一部分：PyPortfolioOpt
#
# PyPortfolioOpt 最容易上手，默认设置也很实用。

# %% [markdown]
# 各库返回权重时使用的容器不同。评估前按证券代码对齐权重，可避免列顺序错位却没有报错，并明确规定权重与资产的对应关系。


# %%
def align_weights(weights, name: str) -> pd.Series:
    # 中文说明
    # 将库输出的权重按统一的证券代码顺序排列并验证。
    """Align a library weight result to the canonical symbol order and validate it."""
    if isinstance(weights, pd.Series):
        aligned = weights.reindex(tickers).fillna(0.0).astype(float)
    elif isinstance(weights, dict):
        aligned = pd.Series(weights, dtype=float).reindex(tickers).fillna(0.0)
    else:
        aligned = pd.Series(np.asarray(weights, dtype=float), index=tickers)

    if not np.isfinite(aligned).all():
        raise RuntimeError(f"{name} returned non-finite weights.")
    if (aligned < -WEIGHT_TOLERANCE).any():
        raise RuntimeError(f"{name} violates the declared long-only bounds.")
    if not np.isclose(aligned.sum(), 1.0, atol=WEIGHT_TOLERANCE):
        raise RuntimeError(f"{name} weights sum to {aligned.sum():.8f}, not one.")
    return aligned


# %% [markdown]
# 求解器封装会保留诊断信息。只有下文指明的、与锁定版本有关的两种警告会在各自对应的调用中受到过滤。只要能访问底层优化问题，就要求其状态明确显示为最优。


# %%
def assert_optimal_status(problem: cp.Problem, name: str) -> None:
    # 中文说明
    # 对暴露出来的 cvxpy 问题，要求求解状态严格等于最优。
    """Require an exact optimal status from an exposed cvxpy problem."""
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(f"{name} solver status is {problem.status!r}, not {cp.OPTIMAL!r}.")


CVXPY_STAR_WARNING_PATTERN = (
    r"(?s)\A\s*This use of ``\*`` has resulted in matrix multiplication\.\n"
    r"Using ``\*`` for matrix multiplication has been deprecated since CVXPY 1\.1\.\n"
    r"    Use ``\*`` for matrix-scalar and vector-scalar multiplication\.\n"
    r"    Use ``@`` for matrix-matrix and matrix-vector multiplication\.\n"
    r"    Use ``multiply`` for elementwise multiplication\.\n"
    r"This code path has been hit [0-9]+ times so far\.\s*\Z"
)
PPO_MAX_SHARPE_WARNING = (
    "max_sharpe transforms the optimization problem so additional objectives may not work "
    "as expected."
)
PPO_MAX_SHARPE_WARNING_PATTERN = (
    r"\Amax_sharpe transforms the optimization problem so additional objectives may not work "
    r"as expected\.\Z"
)


# %%
@contextmanager
def suppress_riskfolio_cvxpy_star_warning():
    # 中文说明
    # 只抑制当前固定版本中 Riskfolio 触发的 cvxpy 星号乘法警告。
    """Suppress only Riskfolio's pinned cvxpy star-multiplication warning."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=CVXPY_STAR_WARNING_PATTERN,
            category=UserWarning,
            module=r"\Acvxpy\.expressions\.expression\Z",
        )
        yield


@contextmanager
def suppress_ppo_max_sharpe_objective_warning():
    # 中文说明
    # 只抑制 PyPortfolioOpt（PPO）针对有意加入正则项的最大夏普比率调用发出的警告。
    """Suppress only PPO's warning for the intentional regularized Max-Sharpe call."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=PPO_MAX_SHARPE_WARNING_PATTERN,
            category=UserWarning,
            module=r"\Apypfopt\.efficient_frontier\.efficient_frontier\Z",
        )
        yield


# %%
def run_riskfolio(operation, name: str):
    # 中文说明
    # 运行 Riskfolio，将警告过滤范围限定在相应调用中，同时保留可检查的 cvxpy 求解状态。
    """Run Riskfolio with scoped warnings and observable cvxpy statuses."""
    solver_statuses = []
    original_solve = cp.Problem.solve

    def solve_and_capture(problem, *args, **kwargs):
        value = original_solve(problem, *args, **kwargs)
        solver_statuses.append(problem.status)
        return value

    with (
        suppress_riskfolio_cvxpy_star_warning(),
        patch.object(cp.Problem, "solve", solve_and_capture),
    ):
        result = operation()
    if not solver_statuses:
        raise RuntimeError(f"Riskfolio exposed no solver status for {name}.")
    if any(status != cp.OPTIMAL for status in solver_statuses):
        raise RuntimeError(f"Riskfolio solver statuses for {name}: {solver_statuses}.")
    if result is None or result.empty:
        raise RuntimeError(f"Riskfolio returned no solution for {name}.")
    return result


# %% [markdown]
# 每个过滤器都指定消息、警告类别和发出警告的模块，以免无意中屏蔽其他警告。来自其他位置的收敛失败或数值警告仍会显示在页面上，因此这里精确限定过滤范围，没有在整个调用期间关闭警告。

# %% [markdown]
# 给 skfolio 显式传入经验估计器，让矩估计口径独立于默认设置。


# %%
def common_empirical_prior() -> EmpiricalPrior:
    # 中文说明
    # 返回 skfolio 显式使用的算术样本矩估计器。
    """Return skfolio's explicit arithmetic sample-moment estimators."""
    return EmpiricalPrior(
        mu_estimator=EmpiricalMu(),
        covariance_estimator=EmpiricalCovariance(ddof=1, nearest=False),
    )


# %% [markdown]
# <a id="expected-returns--covariance"></a>
#
# ### 预期收益率与协方差

# %% [markdown]
# 三个库的单位口径并不一致。PyPortfolioOpt 接收年化后的矩，Riskfolio-Lib 和 skfolio 则接收日频矩与日频门槛收益率，并按日频单位优化。下文另在笔记本中对前沿统计量和评估指标年化，这一步在库外执行。先按日频口径估计一次，再在各接口处换算，这样才能确保求解的是同一个问题。否则，结果差异可能仅仅来自估计对象不同。

# %%
common_mean_daily = train_returns.mean()
common_cov_daily = train_returns.cov(ddof=1)
mu = common_mean_daily * TRADING_DAYS
S = common_cov_daily * TRADING_DAYS

# 显示文字：预期收益率范围：[`{mu.min():.2%}`, `{mu.max():.2%}`]
print(f"Expected returns range: [{mu.min():.2%}, {mu.max():.2%}]")
# 显示文字：协方差矩阵形状：`{S.shape}`
print(f"Covariance matrix shape: {S.shape}")

# %% [markdown]
# 仅做多的最大夏普比率风险资产组合至少需要一项资产的预期超额收益为正。如果这一前提不成立，则在进入各库的 API 前一律作出相同决策：以声明的门槛收益率将全组合配置为现金，并报告 `cash_precheck`，不调用比率优化器。这是一项经济决策，没有改用另一种风险资产优化目标。


# %%
def max_sharpe_regime(expected_returns: pd.Series, risk_free_rate: float) -> str:
    # 中文说明
    # 选择预先规定的风险资产优化方案或现金方案。
    """Choose the predeclared risky-optimization or cash regime."""
    best_excess_return = float((expected_returns - risk_free_rate).max())
    if best_excess_return <= MAX_SHARPE_EXCESS_TOLERANCE:
        return INFEASIBLE_MAX_SHARPE_POLICY
    return "optimize"


# %%
full_training_regime = max_sharpe_regime(common_mean_daily, RISK_FREE_RATE_DAILY)
if full_training_regime != "optimize":
    raise RuntimeError("The full training window requires the predeclared all-cash policy.")
# 显示文字：完整训练期的最大夏普比率配置方案：`{full_training_regime}`
print(f"Full-training Max-Sharpe regime: {full_training_regime}")

# %% [markdown]
# PyPortfolioOpt 直接展示经典均值－方差优化的输入，因此最易读。这种简洁性有利于教学，也要求使用者明确选择是否采取协方差收缩、正则化等稳健化措施。

# %% [markdown]
# <a id="max-sharpe-portfolio"></a>
#
# ### 最大夏普比率组合

# %%
ef = EfficientFrontier(mu, S)
weights_sharpe = ef.max_sharpe(risk_free_rate=RISK_FREE_RATE)
assert_optimal_status(ef._opt, "PPO Max Sharpe")
weights_pypfopt_sharpe = align_weights(weights_sharpe, "PPO: Max Sharpe")

# %% [markdown]
# <a id="min-volatility-portfolio"></a>
#
# ### 最小波动率组合

# %%
ef = EfficientFrontier(mu, S)
weights_minvol = ef.min_volatility()
assert_optimal_status(ef._opt, "PPO minimum volatility")
weights_pypfopt_minvol = align_weights(weights_minvol, "PPO: Min Vol")

# %% [markdown]
# <a id="cvar-optimization"></a>
#
# ### CVaR 优化

# %%
cvar = EfficientCVaR(
    mu,
    train_returns,
    beta=CVAR_CONFIDENCE,
    weight_bounds=(0.0, 1.0),
)
weights_cvar = cvar.min_cvar()
assert_optimal_status(cvar._opt, "PPO minimum CVaR")
weights_pypfopt_cvar = align_weights(weights_cvar, "PPO: Min CVaR")

# %% [markdown]
# <a id="hierarchical-risk-parity-hrp"></a>
#
# ### 层次风险平价（HRP）

# %%
hrp = HRPOpt(train_returns)
hrp.optimize(linkage_method="ward")
weights_pypfopt_hrp = align_weights(hrp.clean_weights(), "PPO: HRP")

# %% [markdown]
# <a id="covariance-shrinkage-ledoit-wolf"></a>
#
# ### 协方差收缩（Ledoit-Wolf）

# %%
# 用收缩估计器获得更稳健的协方差估计
S_shrunk = risk_models.CovarianceShrinkage(train_prices).ledoit_wolf()

ef_shrunk = EfficientFrontier(mu, S_shrunk)
weights_shrunk = ef_shrunk.max_sharpe(risk_free_rate=RISK_FREE_RATE)
assert_optimal_status(ef_shrunk._opt, "PPO shrinkage Max Sharpe")
weights_pypfopt_shrunk = align_weights(weights_shrunk, "PPO: Shrinkage")

# %% [markdown]
# <a id="part-2-riskfolio-lib"></a>
#
# ## 第二部分：Riskfolio-Lib
#
# Riskfolio-Lib 通过同一个投资组合对象提供多类风险度量。

# %%
# 创建投资组合对象，并显式传入前面定义的样本矩。
port = rp.Portfolio(returns=train_returns)
port.mu = common_mean_daily.to_frame().T
port.cov = common_cov_daily
port.alpha = 1 - CVAR_CONFIDENCE
port.sht = False
port.budget = 1.0
port.solvers = ["CLARABEL"]

if not np.allclose(port.mu.to_numpy().ravel(), common_mean_daily.to_numpy()):
    raise RuntimeError("Riskfolio expected returns drifted from the common daily estimator.")
if not np.allclose(port.cov.to_numpy(), common_cov_daily.to_numpy()):
    raise RuntimeError("Riskfolio covariance drifted from the common daily estimator.")

# %% [markdown]
# <a id="available-risk-measures"></a>
#
# ### 可用的风险度量
#
# 本文锁定的 Riskfolio 运行版本提供多类风险度量。在此使用以下类别：
# - **基于离差**：MV、MAD、MSV、GMD、KT、SKT
# - **基于分位数**：CVaR、EVaR、RLVaR、WR
# - **基于回撤**：MDD、ADD、CDaR、EDaR、RLDaR、UCI
#
# 标准差、最大回撤和 CDaR 分别用作收益风险比目标中的分母。CVaR 单独处理，求解的最小风险问题与另外两个库一致。

# %% [markdown]
# <a id="max-sharpe-with-different-risk-measures"></a>
#
# ### 最大化超额收益与不同风险度量之比

# %%
risk_measures = {
    "MV": "Standard Deviation",
    "MDD": "Max Drawdown",
    "CDaR": "Conditional DaR",
}

riskfolio_weights = {}
for rm, name in risk_measures.items():
    result = run_riskfolio(
        lambda rm=rm: port.optimization(
            model="Classic",
            rm=rm,
            obj="Sharpe",
            rf=RISK_FREE_RATE_DAILY,
            hist=True,
        ),
        f"Max Sharpe with {name}",
    )
    weights = align_weights(result["weights"], f"RF: {name}")
    riskfolio_weights[name] = weights
    n_pos = int((weights > ACTIVE_WEIGHT_THRESHOLD).sum())
    print(f"{name}: {n_pos} positions")

# 与 PyPortfolioOpt 和 skfolio 对齐：仅做多、全额投资，最小化经验 CVaR。
result_cvar = run_riskfolio(
    lambda: port.optimization(
        model="Classic",
        rm="CVaR",
        obj="MinRisk",
        rf=RISK_FREE_RATE_DAILY,
        hist=True,
    ),
    "minimum CVaR",
)
riskfolio_weights["Minimum CVaR"] = align_weights(result_cvar["weights"], "RF: Min CVaR")
# 显示文字：最小 CVaR：`{int((riskfolio_weights['Minimum CVaR'] > ACTIVE_WEIGHT_THRESHOLD).sum())}` 个持仓
print(
    "Minimum CVaR: "
    f"{int((riskfolio_weights['Minimum CVaR'] > ACTIVE_WEIGHT_THRESHOLD).sum())} positions"
)

# %% [markdown]
# <a id="risk-parity"></a>
#
# ### 风险平价

# %%
# 风险平价：每项资产的风险贡献相同
weights_rp = run_riskfolio(
    lambda: port.rp_optimization(
        model="Classic",
        rm="MV",
        rf=RISK_FREE_RATE_DAILY,
        b=None,  # 等风险贡献
        hist=True,
    ),
    "risk parity",
)
riskfolio_weights["Risk Parity"] = align_weights(weights_rp["weights"], "RF: Risk Parity")
n_pos = int((riskfolio_weights["Risk Parity"] > ACTIVE_WEIGHT_THRESHOLD).sum())
# 显示文字：风险平价：`{n_pos}` 个持仓
print(f"Risk Parity: {n_pos} positions")

# %% [markdown]
# <a id="efficient-frontier-comparison"></a>
#
# ### 比较有效前沿

# %%
# 计算不同风险度量下的有效前沿
frontier_mv = run_riskfolio(
    lambda: port.efficient_frontier(
        model="Classic",
        rm="MV",
        points=FRONTIER_POINTS,
        rf=RISK_FREE_RATE_DAILY,
        hist=True,
    ),
    "mean-variance frontier",
)
frontier_cvar = run_riskfolio(
    lambda: port.efficient_frontier(
        model="Classic",
        rm="CVaR",
        points=FRONTIER_POINTS,
        rf=RISK_FREE_RATE_DAILY,
        hist=True,
    ),
    "CVaR frontier",
)


# 转为适合绘图的格式
def frontier_to_df(frontier, mean_returns, covariance, name):
    # 中文说明
    # 将 Riskfolio 前沿转为包含风险和收益的 DataFrame。
    """Convert riskfolio frontier to DataFrame with risk-return."""
    results = []
    mean_flat = mean_returns.values.flatten()
    for col in frontier.columns:
        w = frontier[col].values
        ret = (w @ mean_flat) * TRADING_DAYS
        vol = np.sqrt(w @ covariance @ w) * np.sqrt(TRADING_DAYS)
        results.append({"return": ret, "volatility": vol, "frontier": name})
    return pd.DataFrame(results)


cov_np = port.cov.values
ef_mv = frontier_to_df(frontier_mv, port.mu, cov_np, "Mean-Variance")
ef_cvar = frontier_to_df(frontier_cvar, port.mu, cov_np, "CVaR")

# %%
# 绘制两条有效前沿
fig = go.Figure()

fig.add_scatter(
    x=ef_mv["volatility"],
    y=ef_mv["return"],
    mode="lines",
    name="Mean-Variance",
    line=dict(color=COLORS["blue"], width=3),
)

fig.add_scatter(
    x=ef_cvar["volatility"],
    y=ef_cvar["return"],
    mode="lines",
    name="CVaR",
    line=dict(color=COLORS["amber"], width=2, dash="dash"),
)

# 显示文字：训练窗口内的均值－方差有效前沿与 CVaR 有效前沿
# 显示文字：年化波动率
# 显示文字：年化预期收益率
fig.update_layout(
    title="Mean-variance and CVaR efficient frontiers on the training window",
    xaxis_title="Annualized volatility",
    yaxis_title="Annualized expected return",
    xaxis_tickformat=".0%",
    yaxis_tickformat=".0%",
    height=500,
)
# 显示文字：训练窗口内，均值－方差与 CVaR 两条有效前沿以年化波动率为横轴、年化预期收益率为纵轴。曲线走势相近，但并不完全重合。
show_plotly_with_alt(
    fig,
    "Two efficient frontiers over the training window, mean-variance and CVaR, annualized volatility against annualized expected return, tracing similar but not identical curves.",
)

# %% [markdown]
# 这两条曲线用于训练期诊断，不能据此判断测试期表现。它们展示了在观察到后续收益之前，各种风险定义会将哪些资产配置视为有效。

# %% [markdown]
# <a id="part-3-skfolio"></a>
#
# ## 第三部分：skfolio
#
# skfolio 是本节考察的三个库中最晚出现的一个。它提供 sklearn 风格的 fit/predict API，并内置交叉验证和超参数调优。

# %% [markdown]
# <a id="mean-risk-optimization"></a>
#
# ### 均值－风险优化
#
# skfolio 使用与 sklearn 兼容的估计器，可直接纳入流水线。

# %%
# 使用 skfolio 构建最大夏普比率组合
model_sharpe = MeanRisk(
    objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
    risk_measure=RiskMeasure.VARIANCE,
    prior_estimator=common_empirical_prior(),
    min_weights=0.0,
    max_weights=1.0,
    budget=1.0,
    risk_free_rate=RISK_FREE_RATE_DAILY,
    solver="CLARABEL",
    save_problem=True,
    raise_on_failure=True,
)
model_sharpe.fit(train_returns)
assert_optimal_status(model_sharpe.problem_, "skfolio Max Sharpe")

skfolio_distribution = model_sharpe.prior_estimator_.return_distribution_
if not np.allclose(skfolio_distribution.mu, common_mean_daily.to_numpy()):
    raise RuntimeError("skfolio expected returns drifted from the common daily estimator.")
if not np.allclose(skfolio_distribution.covariance, common_cov_daily.to_numpy()):
    raise RuntimeError("skfolio covariance drifted from the common daily estimator.")

# 显示文字：skfolio 最大夏普比率组合：已拟合 `{len(model_sharpe.weights_)}` 项资产
print(f"skfolio Max Sharpe - Fitted {len(model_sharpe.weights_)} assets")
weights_skfolio_sharpe = align_weights(model_sharpe.weights_, "SKF: Max Sharpe")

# %%
# 使用 skfolio 构建最小方差组合
model_minvar = MeanRisk(
    objective_function=ObjectiveFunction.MINIMIZE_RISK,
    risk_measure=RiskMeasure.VARIANCE,
    prior_estimator=common_empirical_prior(),
    min_weights=0.0,
    max_weights=1.0,
    budget=1.0,
    solver="CLARABEL",
    save_problem=True,
    raise_on_failure=True,
)
model_minvar.fit(train_returns)
assert_optimal_status(model_minvar.problem_, "skfolio minimum variance")

weights_skfolio_minvar = align_weights(model_minvar.weights_, "SKF: Min Var")

# %%
# CVaR 优化
model_cvar = MeanRisk(
    objective_function=ObjectiveFunction.MINIMIZE_RISK,
    risk_measure=RiskMeasure.CVAR,
    prior_estimator=common_empirical_prior(),
    min_weights=0.0,
    max_weights=1.0,
    budget=1.0,
    cvar_beta=CVAR_CONFIDENCE,
    solver="CLARABEL",
    save_problem=True,
    raise_on_failure=True,
)
model_cvar.fit(train_returns)
assert_optimal_status(model_cvar.problem_, "skfolio minimum CVaR")

weights_skfolio_cvar = align_weights(model_cvar.weights_, "SKF: Min CVaR")

# %% [markdown]
# <a id="independent-common-objective-checks"></a>
#
# ### 独立检验共同目标
#
# 各库使用不同的参数单位和求解器封装。下面分别独立求解优化问题，核实接口转换后仍代表同一个经济问题。


# %%
def negative_common_sharpe(weights: np.ndarray) -> float:
    # 中文说明
    # 评估共同目标，即日频算术超额收益与波动率之比。
    """Evaluate the shared daily arithmetic excess-return-to-volatility objective."""
    excess_return = weights @ common_mean_daily.to_numpy() - RISK_FREE_RATE_DAILY
    volatility = np.sqrt(weights @ common_cov_daily.to_numpy() @ weights)
    return -float(excess_return / volatility)


common_sharpe_oracle = minimize(
    negative_common_sharpe,
    np.full(num_stocks, 1 / num_stocks),
    method="SLSQP",
    bounds=[(0.0, 1.0)] * num_stocks,
    constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1.0},
    options={"ftol": 1e-13, "maxiter": 2_000},
)
if not common_sharpe_oracle.success:
    raise RuntimeError(f"Independent Max-Sharpe oracle failed: {common_sharpe_oracle.message}")

common_sharpe_weights = {
    "PPO": weights_pypfopt_sharpe,
    "Riskfolio": riskfolio_weights["Standard Deviation"],
    "skfolio": weights_skfolio_sharpe,
}
for library, weights in common_sharpe_weights.items():
    weight_difference = float(np.max(np.abs(weights.to_numpy() - common_sharpe_oracle.x)))
    if weight_difference > COMMON_WEIGHT_TOLERANCE:
        raise RuntimeError(
            f"{library} Max-Sharpe weights differ from the common oracle by "
            f"{weight_difference:.8f}."
        )
    # 显示文字：`{library}` 的最大夏普比率组合与独立基准解之间的权重差异：`{weight_difference:.2e}`
    print(f"{library} Max-Sharpe vs independent oracle: {weight_difference:.2e}")

# %% [markdown]
# 为确保可比，各库在指定置信水平（设置单元中的 `CVAR_CONFIDENCE`）下最小化历史损失的尾部均值，权重非负且总和为一，不设收益目标，也不优化比率。

# %%
# 最小化经验 CVaR 是一个线性规划问题，其变量包括权重、VaR 阈值和尾部损失的松弛变量。
training_scenarios = train_returns.to_numpy()
n_scenarios = len(training_scenarios)
tail_coefficient = 1 / ((1 - CVAR_CONFIDENCE) * n_scenarios)
cvar_objective = np.r_[
    np.zeros(num_stocks),
    1.0,
    np.full(n_scenarios, tail_coefficient),
]
cvar_inequality = np.hstack(
    [
        -training_scenarios,
        -np.ones((n_scenarios, 1)),
        -np.eye(n_scenarios),
    ]
)
cvar_oracle = linprog(
    cvar_objective,
    A_ub=cvar_inequality,
    b_ub=np.zeros(n_scenarios),
    A_eq=np.r_[np.ones(num_stocks), np.zeros(1 + n_scenarios)][None, :],
    b_eq=np.array([1.0]),
    bounds=[(0.0, 1.0)] * num_stocks + [(None, None)] + [(0.0, None)] * n_scenarios,
    method="highs",
)
if not cvar_oracle.success:
    raise RuntimeError(f"Independent minimum-CVaR oracle failed: {cvar_oracle.message}")


# %%
def empirical_cvar(weights: pd.Series) -> float:
    # 中文说明
    # 计算与独立线性规划求解器所最小化的目标相同的历史损失 CVaR。
    """Evaluate the same historical-loss CVaR minimized by the independent LP."""
    losses = -(training_scenarios @ weights.to_numpy())
    threshold = np.quantile(losses, CVAR_CONFIDENCE, method="lower")
    return float(threshold + tail_coefficient * np.maximum(losses - threshold, 0).sum())


common_cvar_weights = {
    "PPO": weights_pypfopt_cvar,
    "Riskfolio": riskfolio_weights["Minimum CVaR"],
    "skfolio": weights_skfolio_cvar,
}
for library, weights in common_cvar_weights.items():
    objective_gap = empirical_cvar(weights) - cvar_oracle.fun
    if objective_gap > COMMON_OBJECTIVE_TOLERANCE:
        raise RuntimeError(
            f"{library} minimum-CVaR objective exceeds the common oracle by {objective_gap:.8e}."
        )
    # 显示文字：`{library}` 最小 CVaR 目标值差距：`{objective_gap:.2e}`
    print(f"{library} minimum-CVaR objective gap: {objective_gap:.2e}")

# %% [markdown]
# <a id="hierarchical-risk-parity"></a>
#
# ### 层次风险平价

# %%
# 使用 skfolio 实现 HRP
model_hrp = HierarchicalRiskParity(
    risk_measure=RiskMeasure.VARIANCE,
    distance_estimator=PearsonDistance(),
    hierarchical_clustering_estimator=HierarchicalClustering(linkage_method=LinkageMethod.WARD),
)
model_hrp.fit(train_returns)

weights_skfolio_hrp = align_weights(model_hrp.weights_, "SKF: HRP")

# %% [markdown]
# <a id="sklearn-integration-walk-forward-cross-validation"></a>
#
# ### 与 sklearn 集成：前推交叉验证
#
# skfolio 的主要优势之一是原生兼容 sklearn，内置前推交叉验证与组合净化交叉验证。这里在拟合每一折之前，都应用相同的最大夏普比率可行性规则。

# %%
# 前推交叉验证：用一个交易年的数据拟合，随后用一个季度验证。
CV_TRAIN_SIZE = 252
CV_TEST_SIZE = 63
cv = WalkForward(train_size=CV_TRAIN_SIZE, test_size=CV_TEST_SIZE)
n_splits = cv.get_n_splits(train_returns)
# 显示文字：仅用训练期进行前推交叉验证：`{n_splits}` 次划分（拟合 `{CV_TRAIN_SIZE}` 天，验证 `{CV_TEST_SIZE}` 天）
print(
    f"Training-only walk-forward CV: {n_splits} splits "
    f"({CV_TRAIN_SIZE}d fit / {CV_TEST_SIZE}d validation)"
)
fold_records = []

# %% [markdown]
# 对于可行的折，调用原样保留的最大夏普比率估计器，并要求求解器状态严格为最优。不可行的折按设置区块显示的门槛收益率持有现金，不调用比率求解器。

# %%
for fold, (train_indices, test_indices) in enumerate(cv.split(train_returns)):
    fold_train = train_returns.iloc[train_indices]
    fold_test = train_returns.iloc[test_indices]
    regime = max_sharpe_regime(fold_train.mean(), RISK_FREE_RATE_DAILY)

    if regime == "cash":
        fold_returns = np.full(len(fold_test), RISK_FREE_RATE_DAILY)
        solver_status = "cash_precheck"
        active_positions = 0
    else:
        fold_model = clone(model_sharpe).fit(fold_train)
        assert_optimal_status(fold_model.problem_, f"skfolio fold {fold} Max Sharpe")
        fold_returns = fold_test.to_numpy() @ fold_model.weights_
        solver_status = fold_model.problem_.status
        active_positions = int((np.abs(fold_model.weights_) > ACTIVE_WEIGHT_THRESHOLD).sum())

    fold_volatility = float(np.std(fold_returns, ddof=1))
    fold_sharpe = (
        None
        if fold_volatility <= np.finfo(float).eps
        else float(
            np.mean(fold_returns - RISK_FREE_RATE_DAILY) / fold_volatility * np.sqrt(TRADING_DAYS)
        )
    )
    fold_records.append(
        {
            "fold": fold,
            "regime": regime,
            "solver_status": solver_status,
            "active_positions": active_positions,
            "annual_return": float(np.mean(fold_returns) * TRADING_DAYS),
            "annual_sharpe": fold_sharpe,
        }
    )

# %%
fold_summary = pl.DataFrame(fold_records)
cash_folds = fold_summary.filter(pl.col("regime") == "cash").height
if cash_folds == 0:
    raise RuntimeError("The walk-forward oracle did not exercise the predeclared cash policy.")
# 显示文字：前推配置方案：`{n_splits - cash_folds}` 折执行优化，`{cash_folds}` 折持有现金
print(f"\nWalk-forward regimes: {n_splits - cash_folds} optimized, {cash_folds} cash")
fold_summary

# %% [markdown]
# 此演示全程位于训练窗口内。持有现金的行显式记录了依据门槛收益率作出的可行性决策；执行优化的行则给出求解器状态和持仓覆盖范围。

# %%
portfolios_skf = {
    "Max Sharpe": weights_skfolio_sharpe,
    "Min Variance": weights_skfolio_minvar,
    "Min CVaR": weights_skfolio_cvar,
    "HRP": weights_skfolio_hrp,
}

skfolio_summary = pl.DataFrame(
    [
        {
            "portfolio": name,
            "positions": int((weights.abs() > ACTIVE_WEIGHT_THRESHOLD).sum()),
            "max_weight": float(weights.max()),
        }
        for name, weights in portfolios_skf.items()
    ]
)
skfolio_summary

# %% [markdown]
# 这些摘要行可以快速检查实现。如果某个模型反复生成极其集中的组合，即使与其他模型使用相同目标，实际配置行为也可能大相径庭。

# %% [markdown]
# <a id="part-4-the-fourteen-allocations-and-the-equal-weight-benchmark-on-the-test-window"></a>
#
# ## 第四部分：测试窗口内的十四种配置与等权基准
#
# 上述每种配置都已在训练期面板数据上拟合，现已固定。用同一组后续收益率评估所有配置，才能区分哪些差异来自优化目标，哪些来自 API。两个库求解同一个问题时，应当得到相同的结果。如果结果有差异，原因在于默认设置不同，而非求解方法不同。

# %%
# 汇总所有投资组合的权重
all_portfolios = {
    # PyPortfolioOpt
    "PPO: Max Sharpe": weights_pypfopt_sharpe,
    "PPO: Min Vol": weights_pypfopt_minvol,
    "PPO: Min CVaR": weights_pypfopt_cvar,
    "PPO: HRP": weights_pypfopt_hrp,
    "PPO: Shrinkage": weights_pypfopt_shrunk,
    # Riskfolio-Lib
    "RF: Std Dev": riskfolio_weights["Standard Deviation"],
    "RF: Min CVaR": riskfolio_weights["Minimum CVaR"],
    "RF: Max DD": riskfolio_weights["Max Drawdown"],
    "RF: Conditional DaR": riskfolio_weights["Conditional DaR"],
    "RF: Risk Parity": riskfolio_weights["Risk Parity"],
    # skfolio
    "SKF: Max Sharpe": weights_skfolio_sharpe,
    "SKF: Min Var": weights_skfolio_minvar,
    "SKF: Min CVaR": weights_skfolio_cvar,
    "SKF: HRP": weights_skfolio_hrp,
    # 基准
    "Equal Weight": pd.Series(1 / num_stocks, index=tickers),
}

# %%
# 计算各策略的投资组合收益率
test_returns_np = test_returns.values
test_dates = test_returns.index.tolist()

portfolio_returns = {}
for name, weights in all_portfolios.items():
    portfolio_returns[name] = test_returns_np @ weights.reindex(tickers).values

# %% [markdown]
# <a id="risk-and-return-over-the-test-window"></a>
#
# ### 测试窗口内的风险与收益

# %%
# 使用 PortfolioAnalysis 进行综合评估
evaluation_results = []

for name, pf_returns in portfolio_returns.items():
    pa = PortfolioAnalysis(
        returns=pl.Series("returns", pf_returns),
        dates=pl.Series("timestamp", test_dates),
        risk_free=RISK_FREE_RATE,
        periods_per_year=TRADING_DAYS,
    )

    metrics = pa.compute_summary_stats()

    evaluation_results.append(
        {
            "portfolio": name,
            "library": name.split(":", maxsplit=1)[0] if ":" in name else "Benchmark",
            "annual_return": metrics.annual_return,
            "annual_volatility": metrics.annual_volatility,
            "sharpe": metrics.sharpe_ratio,
            "sortino": metrics.sortino_ratio,
            "calmar": metrics.calmar_ratio,
            "max_drawdown": metrics.max_drawdown,
            "var_95": metrics.var_95,
            "cvar_95": metrics.cvar_95,
            "win_rate": metrics.win_rate,
        }
    )

eval_df = pl.DataFrame(evaluation_results).sort("sharpe", descending=True)
eval_df

# %% [markdown]
# 这些指标描述固定配置在后续收益上的表现，可用于对照不同实现。仅凭一次历史测试不足以永久选定一种实现。

# %% [markdown]
# <a id="what-one-of-them-costs-to-hold"></a>
#
# ### 持有其中一种配置要付出多少成本
#
# 在相同假设下比较优化器时，可使用向量化矩阵乘法。为了考察实际部署的执行过程，选取一个优化组合，在 Engine 中重放。

# %% [markdown]
# 该衔接策略每天恢复同一组固定目标权重。在维持配置规则的基础上，引擎另行模拟下一根 K 线成交的时序、滑点和佣金。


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
# 根据所选库的组合及价格面板构建引擎输入。
bridge_name = "PPO: Max Sharpe"
engine_target_weights = {
    ticker: float(weight)
    for ticker, weight in all_portfolios[bridge_name].items()
    if abs(float(weight)) > 1e-8
}
allow_short_engine = any(weight < 0 for weight in engine_target_weights.values())

test_prices_long = (
    etf_data.filter(pl.col("timestamp") > pl.lit(TRAIN_END).str.to_date())
    .select(["timestamp", "symbol", "open", "high", "low", "close", "volume"])
    .drop_nulls()
    .with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
    .sort(["timestamp", "symbol"])
)

# %%
# 运行考虑交易执行的模拟，并收集日收益率。
engine = Engine(
    feed=DataFeed(prices_df=test_prices_long),
    strategy=DailyTargetWeightStrategy(engine_target_weights, allow_short=allow_short_engine),
    config=BacktestConfig(
        initial_cash=100_000.0,
        execution_mode=ExecutionMode.NEXT_BAR,
        commission_type=CommissionType.PERCENTAGE,
        commission_rate=COMMISSION_RATE,
        slippage_type=SlippageType.PERCENTAGE,
        slippage_rate=SLIPPAGE_RATE,
        allow_short_selling=allow_short_engine,
    ),
)

engine_daily = (
    engine.run()
    .to_daily_pnl()
    .select(
        pl.col("date").cast(pl.Datetime("us")).alias("timestamp"),
        pl.col("return_pct").alias("engine_return"),
    )
)
# 在测试期第一个收益区间内，NEXT_BAR 尚无法持有目标仓位。两条路径均排除这条预热观测，然后要求计分日期严格一一对应。
warmup_timestamp = pl.Series("timestamp", [test_dates[0]]).cast(pl.Datetime("us")).item()
vectorized_daily = pl.DataFrame(
    {
        "timestamp": pl.Series(test_dates[1:]).cast(pl.Datetime("us")),
        "vectorized_return": portfolio_returns[bridge_name][1:],
    }
)
engine_scored = engine_daily.filter(pl.col("timestamp") > warmup_timestamp).sort("timestamp")

if engine_scored["timestamp"].to_list() != vectorized_daily["timestamp"].to_list():
    raise RuntimeError("Engine and vectorized bridge do not contain identical scored bars.")

# %%
# 在已经断言一致的日期集合上比较向量化结果与引擎结果。
bridge = (
    vectorized_daily.join(engine_scored, on="timestamp", how="inner", validate="1:1")
    .drop_nulls(["vectorized_return", "engine_return"])
    .sort("timestamp")
)
if bridge.height != len(test_dates) - 1:
    raise RuntimeError("Execution bridge lost rows after the matched-bar assertion.")

vec_pa = PortfolioAnalysis(
    returns=bridge["vectorized_return"],
    dates=bridge["timestamp"],
    risk_free=RISK_FREE_RATE,
    periods_per_year=TRADING_DAYS,
)
eng_pa = PortfolioAnalysis(
    returns=bridge["engine_return"],
    dates=bridge["timestamp"],
    risk_free=RISK_FREE_RATE,
    periods_per_year=TRADING_DAYS,
)
vec_stats = vec_pa.compute_summary_stats()
eng_stats = eng_pa.compute_summary_stats()

# 显示文字：执行对照（`{bridge_name}`）：
print(f"Execution bridge ({bridge_name}):")
# 显示文字：对齐的 K 线数=`{bridge.height}`，窗口=`{bridge['timestamp'].min().date()}` 至 `{bridge['timestamp'].max().date()}`
print(
    f"  Matched bars={bridge.height}, "
    f"window={bridge['timestamp'].min().date()} to {bridge['timestamp'].max().date()}"
)
# 显示文字：向量化夏普比率=`{vec_stats.sharpe_ratio:.3f}`，引擎夏普比率=`{eng_stats.sharpe_ratio:.3f}`
print(
    f"  Vectorized Sharpe={vec_stats.sharpe_ratio:.3f}, Engine Sharpe={eng_stats.sharpe_ratio:.3f}"
)
# 显示文字：向量化最大回撤=`{vec_stats.max_drawdown:.2%}`，引擎最大回撤=`{eng_stats.max_drawdown:.2%}`
print(f"  Vectorized MaxDD={vec_stats.max_drawdown:.2%}, Engine MaxDD={eng_stats.max_drawdown:.2%}")

# %% [markdown]
# 测试期首条收益是明确标出的 NEXT_BAR 预热观测，两条计分路径都将其排除。因此，对照报告中的每条观测，两条路径在此前均已建立目标敞口。对齐 K 线后，剩余差距反映成交情况和声明的成本。

# %% [markdown]
# <a id="growth-paths-of-the-comparable-implementations"></a>
#
# ### 可比实现的净值增长路径
#
# 增长曲线只呈现可直接比较的三种最大夏普比率实现和等权基准。四条曲线足以看清跨库对比，避免十五项图例遮挡结果。

# %%
growth_methods = ["PPO: Max Sharpe", "RF: Std Dev", "SKF: Max Sharpe", "Equal Weight"]
growth_colors = {
    "PPO: Max Sharpe": COLORS["blue"],
    "RF: Std Dev": COLORS["amber"],
    "SKF: Max Sharpe": COLORS["copper"],
    "Equal Weight": COLORS["neutral"],
}
cumulative_growth = {name: np.cumprod(1 + portfolio_returns[name]) for name in growth_methods}

fig = go.Figure()
for name in growth_methods:
    fig.add_scatter(
        # 使用 datetime64 代替索引中的 pandas Timestamp。用于同时生成这幅交互图静态版本的图像写入器无法序列化 Timestamp。
        x=np.asarray(test_dates, dtype="datetime64[ns]"),
        y=cumulative_growth[name],
        mode="lines",
        name=name,
        line=dict(
            color=growth_colors[name],
            # 等权基准作为参照，采用中性色虚线。三个优化组合的线条视觉权重相同，没有特别突出其中一种。
            width=2,
            dash="dash" if name == "Equal Weight" else "solid",
        ),
    )

# 显示文字：三个库求解同一问题，与等权基准对照
# 显示文字：测试期时间戳
# 显示文字：初始 1 美元的净值（倍数）
fig.update_layout(
    title="Three libraries solving one problem, against equal weight",
    xaxis_title="Test timestamp",
    yaxis_title="Growth of $1 (multiple)",
    height=500,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
)
# 显示文字：测试期间一美元初始资金的四条增长路径：三个库的最大夏普比率组合几乎完全重合，只能看到最后绘制的一条。等权基准以虚线表示，在窗口内的大多数时候位居其上。
show_plotly_with_alt(
    fig,
    "Four growth-of-one-dollar paths over the test window: the three libraries' "
    "maximum-Sharpe allocations lie on top of one another so only the last drawn is "
    "visible, and the dashed equal-weight benchmark runs above them for most of the window.",
)

# %% [markdown]
# 风险－收益图保留所有配置，颜色只用来区分库。将鼠标悬停即可查看优化器名称，避免图例出现十五种颜色。

# %%
eval_pd = eval_df.to_pandas()
library_order = ["PPO", "RF", "SKF", "Benchmark"]
library_colors = dict(zip(library_order, ml4t_palette(4, categorical=True), strict=True))
top_row = eval_df.row(0, named=True)
# 显示文字：测试期最高夏普比率：`{top_row['portfolio']}` 为 `{top_row['sharpe']:.3f}`，年化收益率 `{top_row['annual_return']:.1%}`，波动率 `{top_row['annual_volatility']:.1%}`
print(
    f"Highest test Sharpe: {top_row['portfolio']} at {top_row['sharpe']:.3f}, "
    f"annualized return {top_row['annual_return']:.1%} at {top_row['annual_volatility']:.1%} "
    "volatility"
)

fig = go.Figure()
for library in library_order:
    subset = eval_pd.loc[eval_pd["library"] == library]
    fig.add_scatter(
        x=subset["annual_volatility"],
        y=subset["annual_return"],
        mode="markers",
        name=library,
        text=subset["portfolio"],
        customdata=subset[["sharpe", "max_drawdown"]],
        marker=dict(color=library_colors[library], size=11, line=dict(width=1)),
        hovertemplate=(
            "%{text}<br>Annual return=%{y:.1%}<br>Annual volatility=%{x:.1%}"
            "<br>Sharpe=%{customdata[0]:.2f}<br>Max drawdown=%{customdata[1]:.1%}<extra></extra>"
        ),
    )

# 显示文字：按库比较十四种配置及基准的风险与收益
# 显示文字：年化波动率
# 显示文字：年化收益率
fig.update_layout(
    title="Risk and return by library, fourteen allocations and the benchmark",
    xaxis_title="Annualized volatility",
    yaxis_title="Annualized return",
    xaxis_tickformat=".0%",
    yaxis_tickformat=".0%",
    height=500,
)
# 显示文字：十四种固定配置与等权基准的散点图，横轴为年化波动率，纵轴为年化收益率，按库着色。不同库的若干点彼此重合。
show_plotly_with_alt(
    fig,
    "Scatter of fourteen frozen allocations plus the equal-weight benchmark, annualized volatility against annualized return, coloured by library, with several points from different libraries falling on top of each other.",
)

# %% [markdown]
# 重叠的点说明，在这些情形下，选哪一种目标比选哪一个 API 更重要。图中报告一次历史测试的结果，训练期内的前推验证则有助于判断其稳定性。

# %% [markdown]
# 排名热力图可比较量纲各异的指标，无须假定原始尺度相同。每列排名值越高，表现越好；对负值损失指标，数值越接近零，排名也越高。

# %%
metrics_cols = ["sharpe", "sortino", "calmar", "max_drawdown", "var_95"]
metric_labels = ["Sharpe", "Sortino", "Calmar", "Max drawdown", "VaR 95%"]
heatmap_data = eval_pd.set_index("portfolio")[metrics_cols]
ranked = heatmap_data.rank(axis=0)
mean_rank = ranked.mean(axis=1).sort_values(ascending=False)
# 显示文字：五项指标的平均排名最高与最低者：
print("Highest and lowest mean rank across the five metrics:")
print(f"  {mean_rank.index[0]}: {mean_rank.iloc[0]:.1f}")
print(f"  {mean_rank.index[-1]}: {mean_rank.iloc[-1]:.1f}")

fig = go.Figure(
    data=go.Heatmap(
        z=ranked.values,
        x=metric_labels,
        y=ranked.index,
        text=np.rint(ranked.values).astype(int),
        texttemplate="%{text}",
        colorscale=[
            [0, COLORS["bg_light"]],
            [0.5, COLORS["blue_light"]],
            [1, COLORS["blue"]],
        ],
        zmin=1,
        zmax=len(ranked),
        colorbar=dict(title="Rank<br>(higher is better)"),
        hovertemplate="%{y}<br>%{x}: rank %{z:.0f}<extra></extra>",
    )
)
# 显示文字：五项测试指标的排名，每行对应一种配置
# 显示文字：测试指标
fig.update_layout(
    title="Ranks across five test metrics, one row per allocation",
    xaxis_title="Test metric",
    height=620,
    margin=dict(l=150, r=80, t=90, b=60),
)
# 显示文字：五项测试指标的排名热力图，每种配置占一行，每项指标占一列。每个单元格标示排名值，颜色越深，排名值越高。
show_plotly_with_alt(
    fig,
    "Heatmap of rank across five test metrics, one row per allocation and one column per metric, each cell labelled with its rank and shaded so higher ranks are darker.",
)

# %% [markdown]
# 一个组合各列都排在中游，与另一个组合在某列第一、其他列却垫底，表现特征截然不同。热力图展示这一点，仍属于对该测试期的诊断，没有将其用于第二轮筛选。

# %% [markdown]
# <a id="weight-distribution-comparison"></a>
#
# ### 比较权重分布

# %%
concentration_stats = []

for name, weights in all_portfolios.items():
    values = weights.reindex(tickers).to_numpy()
    n_positions = int((np.abs(values) > ACTIVE_WEIGHT_THRESHOLD).sum())
    max_weight = float(np.max(values))
    top5_weight = float(np.sort(values)[-5:].sum())
    hhi = float((values**2).sum())

    concentration_stats.append(
        {
            "portfolio": name,
            "positions": n_positions,
            "max_weight": max_weight,
            "top5_weight": top5_weight,
            "hhi": hhi,
        }
    )

conc_df = pl.DataFrame(concentration_stats).sort("hhi", descending=True)
conc_df

# %% [markdown]
# 赫芬达尔－赫希曼指数（HHI）将直观的集中度转化为可比统计量。越接近等权参照值，说明配置越分散；数值越大，对个别资产的依赖越强。

# %% [markdown]
# <a id="how-much-each-allocation-depends-on-one-name"></a>
#
# ### 各种配置在多大程度上依赖个别资产

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    shared_yaxes=True,
    horizontal_spacing=0.08,
    subplot_titles=["Active positions", "Herfindahl-Hirschman index"],
)
portfolios = conc_df["portfolio"].to_list()
equal_weight_hhi = 1 / num_stocks
least_concentrated = (
    conc_df.filter(pl.col("portfolio") != "Equal Weight").sort("hhi").row(0, named=True)
)
# 显示文字：在 `{num_stocks}` 只基金中，仅做多且全额投资的组合，其 HHI 不可能低于等权组合的 `{equal_weight_hhi:.3f}`。集中度最低的优化配置是 `{least_concentrated['portfolio']}`，HHI 为 `{least_concentrated['hhi']:.3f}`，共持有 `{least_concentrated['positions']}` 个仓位。
print(
    f"Across {num_stocks} funds, no long-only fully-invested portfolio can have an HHI below "
    f"equal weight's {equal_weight_hhi:.3f}. The least concentrated optimized allocation is "
    f"{least_concentrated['portfolio']} at {least_concentrated['hhi']:.3f}, holding "
    f"{least_concentrated['positions']} positions."
)

# %% [markdown]
# 水平条形图便于读清所有组合名称。第二个面板将等权 HHI 作为参考线，与各优化方法区分开来。

# %%
fig.add_bar(
    x=conc_df["positions"].to_list(),
    y=portfolios,
    orientation="h",
    name="Positions",
    marker_color=COLORS["blue"],
    row=1,
    col=1,
)

fig.add_bar(
    x=conc_df["hhi"].to_list(),
    y=portfolios,
    orientation="h",
    name="HHI",
    marker_color=COLORS["amber"],
    row=1,
    col=2,
)

fig.add_vline(
    x=equal_weight_hhi,
    line_dash="dash",
    line_color=COLORS["neutral"],
    annotation_text=f"EW reference {equal_weight_hhi:.3f}",
    annotation_position="bottom right",
    row=1,
    col=2,
)

# 显示文字：相对等权参照的持仓数与集中度
fig.update_layout(
    title="Position count and concentration, against the equal-weight reference",
    height=600,
    showlegend=False,
    margin=dict(l=150, r=40, t=100, b=60),
)
fig.update_xaxes(title_text="Count", row=1, col=1, rangemode="tozero")
# 显示文字：HHI（0 至 1）
fig.update_xaxes(title_text="HHI (0 to 1)", row=1, col=2, rangemode="tozero")
# 显示文字：两个水平条形图面板，每种配置占一行。左侧为有效持仓数，右侧为赫芬达尔－赫希曼指数，虚线标出等权组合的指数值。
show_plotly_with_alt(
    fig,
    "Two horizontal-bar panels, one row per allocation: active position count on the left and the Herfindahl-Hirschman index on the right, with a dashed line marking the equal-weight index.",
)

# %% [markdown]
# <a id="part-5-practical-considerations"></a>
#
# ## 第五部分：实际应用中的考虑
#
# PyPortfolioOpt 可直接设置目标函数的惩罚项。对照两组分别配对的解，可以看出换手惩罚如何改变交易幅度，以及 L2 正则化如何改变最大夏普比率组合的持仓范围。该库会提醒，这种有意组合的目标使用了经过变换的问题形式。下文仅在正则化调用中屏蔽这一条具体警告。

# %%
ef = EfficientFrontier(mu, S)
initial_weights = np.full(num_stocks, 1 / num_stocks)
ef.add_objective(
    objective_functions.transaction_cost,
    w_prev=initial_weights,
    k=TRANSACTION_COST_PENALTY,
)
weights_with_cost = align_weights(ef.min_volatility(), "PPO: Min Vol with turnover penalty")
assert_optimal_status(ef._opt, "PPO minimum volatility with turnover penalty")

ef_no_cost = EfficientFrontier(mu, S)
weights_no_cost = align_weights(ef_no_cost.min_volatility(), "PPO: Min Vol without penalty")
assert_optimal_status(ef_no_cost._opt, "PPO minimum volatility without penalty")

turnover_with = np.abs(weights_with_cost.values - initial_weights).sum()
turnover_without = np.abs(weights_no_cost.values - initial_weights).sum()
turnover_reduction = 1 - turnover_with / turnover_without

ef_sharpe_unregularized = EfficientFrontier(mu, S)
weights_sharpe_unregularized = align_weights(
    ef_sharpe_unregularized.max_sharpe(risk_free_rate=RISK_FREE_RATE),
    "PPO: Unregularized Max Sharpe",
)
assert_optimal_status(ef_sharpe_unregularized._opt, "PPO unregularized Max Sharpe")

ef_reg = EfficientFrontier(mu, S)
ef_reg.add_objective(objective_functions.L2_reg, gamma=L2_GAMMA)
with suppress_ppo_max_sharpe_objective_warning():
    weights_regularized = align_weights(
        ef_reg.max_sharpe(risk_free_rate=RISK_FREE_RATE),
        "PPO: Regularized Max Sharpe",
    )
assert_optimal_status(ef_reg._opt, "PPO regularized Max Sharpe")
unregularized_positions = int((weights_sharpe_unregularized > ACTIVE_WEIGHT_THRESHOLD).sum())
regularized_positions = int((weights_regularized > ACTIVE_WEIGHT_THRESHOLD).sum())

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["Turnover from equal weight", "Active Max-Sharpe positions"],
)
fig.add_bar(
    x=["No penalty", "Turnover penalty"],
    y=[turnover_without, turnover_with],
    marker_color=[COLORS["neutral"], COLORS["blue"]],
    showlegend=False,
    row=1,
    col=1,
)
fig.add_bar(
    x=["Unregularized", "L2 regularized"],
    y=[unregularized_positions, regularized_positions],
    marker_color=[COLORS["neutral"], COLORS["amber"]],
    showlegend=False,
    row=1,
    col=2,
)
# 显示文字：换手惩罚与 L2 惩罚各改变了什么
fig.update_layout(
    title="What the turnover penalty and the L2 penalty each change",
    height=430,
)
# 显示文字：单边换手率
fig.update_yaxes(title_text="One-way turnover", tickformat=".0%", rangemode="tozero", row=1, col=1)
# 显示文字：权重超过 `{ACTIVE_WEIGHT_THRESHOLD:.1%}` 的持仓数
fig.update_yaxes(
    title_text=f"Positions above {ACTIVE_WEIGHT_THRESHOLD:.1%}",
    rangemode="tozero",
    row=1,
    col=2,
)
# 显示文字：两个条形图面板分别对比引入换手惩罚前后相对等权组合的单边换手率，以及加入 L2 正则化前后最大夏普比率组合的有效持仓数。
show_plotly_with_alt(
    fig,
    "Two bar panels: one-way turnover from equal weight with and without the turnover penalty, and the active position count of the maximum-Sharpe solution with and without L2 regularization.",
)

# %% [markdown]
# <a id="api-ergonomics-comparison"></a>
#
# ## API 易用性对比
#
# 在相同的训练窗口和测试窗口中使用三个库，可以看出各自工作流程的优势。单一时期的排名不能视为永久结论。
#
# **PyPortfolioOpt** 在处理标准任务时提供了最直观的 API。创建 `EfficientFrontier`、调用 `max_sharpe()` 并查看 `portfolio_performance()`，只需极少的样板代码。借助内置的目标函数惩罚项，可以在实验中显式设置换手惩罚和正则化项。
#
# **Riskfolio-Lib** 通过同一个 `Portfolio` 对象提供多类风险度量。`optimization()` 方法接受表示风险度量的字符串代码（`"MV"`、`"CVaR"`、`"MDD"`），便于用程序遍历不同的优化目标，并比较训练期的有效前沿。
#
# **skfolio** 在机器学习集成方面尤其突出。模型是采用 `fit()` / `predict()` 接口的 sklearn 估计器，可以直接用于 `Pipeline`、`GridSearchCV` 和前推交叉验证，无须适配器。当投资组合构建是更大机器学习流程中的一个环节时，这是决定性的优势。
#
# | 比较维度 | PyPortfolioOpt | Riskfolio-Lib | skfolio |
# |-----------|----------------|---------------|---------|
# | 基于优化器对象的流程 | 原生支持 | 投资组合对象 | 估计器对象 |
# | 多类风险度量 | 部分类支持 | 统一接口 | 部分估计器支持 |
# | 与机器学习流水线集成 | 手动 | 手动 | 原生 sklearn 风格 |
# | 交叉验证 | 手动 | 手动 | 内置（WalkForward、CPCV） |
# | 目标函数惩罚项 | 原生支持 | 通过模型设置 | 通过约束或设置 |

# %% [markdown]
# <a id="what-the-four-comparisons-produced"></a>
#
# ## 四项比较得出了什么结果
#
# 笔记本最后给出四个数字，各自回答了前文提出的一个问题。

# %%
ppo_test_sharpe = float(eval_df.filter(pl.col("portfolio") == "PPO: Max Sharpe")["sharpe"].item())
skfolio_test_sharpe = float(
    eval_df.filter(pl.col("portfolio") == "SKF: Max Sharpe")["sharpe"].item()
)
max_sharpe_test_gap = abs(ppo_test_sharpe - skfolio_test_sharpe)
# 显示文字：两个库求解同一个最大夏普比率问题，各自所得组合在同一固定测试窗口中的表现：
print("Two libraries, one Max-Sharpe problem, frozen test window:")
# 显示文字：测试期夏普比率：PyPortfolioOpt `{ppo_test_sharpe:.6f}`   skfolio `{skfolio_test_sharpe:.6f}`
print(f"  PyPortfolioOpt {ppo_test_sharpe:.6f}   skfolio {skfolio_test_sharpe:.6f}")
# 显示文字：绝对差值   `{max_sharpe_test_gap:.6f}`
print(f"  absolute gap   {max_sharpe_test_gap:.6f}")
# 显示文字：同一配置的向量化结果与引擎结果：
print("\nThe same allocation, vectorized and through the engine:")
# 显示文字：夏普比率从 `{vec_stats.sharpe_ratio:.3f}` 变为 `{eng_stats.sharpe_ratio:.3f}`，佣金 `{COMMISSION_RATE * 10000.0:.0f}` 个基点，滑点 `{SLIPPAGE_RATE * 10000.0:.0f}` 个基点
print(
    f"  Sharpe {vec_stats.sharpe_ratio:.3f} -> {eng_stats.sharpe_ratio:.3f} at "
    f"{COMMISSION_RATE * 1e4:.0f} bp commission and {SLIPPAGE_RATE * 1e4:.0f} bp slippage"
)
# 显示文字：两种预先声明的惩罚项产生的变化：
print("\nWhat the two declared penalties change:")
# 显示文字：换手惩罚：单边交易幅度从 `{turnover_without:.1%}` 变为 `{turnover_with:.1%}`
print(f"  turnover penalty: one-way trading distance {turnover_without:.1%} -> {turnover_with:.1%}")
# 显示文字：强度为 `{L2_GAMMA:.1f}` 的 L2 惩罚：有效持仓数从 `{unregularized_positions}` 变为 `{regularized_positions}`
print(
    f"  L2 penalty of {L2_GAMMA:.1f}: active positions "
    f"{unregularized_positions} -> {regularized_positions}"
)

# %%
# 显示文字：给定相同的矩估计、门槛收益率、仅做多限制和预算约束，PyPortfolioOpt 与 skfolio 的测试期夏普比率之差的绝对值不超过 **`{max_sharpe_test_gap:.6f}`**。
display(
    Markdown(
        "PyPortfolioOpt and skfolio, given the same moments, the same hurdle and the same "
        "long-only budget constraint, land within "
        f"**{max_sharpe_test_gap:.6f}** of each other on the test Sharpe ratio."
    )
)

# %% [markdown] tags=["results"]
# 第一个对照正是本笔记本的核心。两个库的结果在求解器容差内一致，并非每一个数位都相同。API 只是实现方法的接口。如果这些库在同一问题上出现实质性分歧，原因应在不同的默认设置中寻找，底层数学并未改变。
#
# 其余三项展示上述比较遗漏的因素。经执行引擎运行后，配置的夏普比率发生变化，包含执行时序、成交和成本的共同作用。引擎下一根 K 线才成交，即使评分日期一致，敞口也不会与向量化计算完全相同。要单独识别已声明的佣金和滑点，须运行两次其他条件完全相同的引擎模拟，其中一次设为零成本。换手惩罚缩短交易距离，L2 惩罚增加持仓数量。两者都属于目标函数，是读者对问题的取舍，并非库本身固有的属性。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **三个 API 求解同一目标，实质上只有一个问题，检验方法是核对数值。** 只估计一次矩，在各库接口处做单位换算，目标相同时解应在求解器容差内一致。差距若超出这个范围，值得追查默认设置的差异。
# 2. **这些库各有侧重之处在工作流程上。** 优化器对象、覆盖多类风险度量的统一投资组合对象，以及可直接接入流水线的 sklearn 估计器，分别适用于不同的研究流程。选择取决于配置步骤前后还需要做什么。
# 3. **惩罚项属于目标函数，会改变解。** 换手惩罚和 L2 正则化都会改变结果。直接提供这些参数的库，让原本可能隐含的选择可以显式作出。
# 4. **集中度需要用数字衡量。** 赫芬达尔指数能量化直观上的集中程度，从而横向对比十四种配置，也能与等权基准对照。
# 5. **一个测试窗口的排名只能描述该窗口。** 这里所有配置固定后只评分一次，没有根据结果重新调参，也没有估计改变数据划分后排名将如何变化。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 本例只有一个训练窗口、一个测试窗口，以及由如今仍存在的基金组成的固定投资范围。若改变分割日期，就要重新拟合全部十四种配置。
# - 此处各库版本由 `ml4t` 镜像锁定。版本更迭会改变功能覆盖和默认设置，工作流程之间的比较相对更经得起时间检验。
# - 十四种配置中只有一种进入执行引擎，其他配置均按扣费前表现比较，因此表中的排名针对纸面组合。
# - 前推交叉验证仅在训练窗口内运行，用于演示稳定性。每折的验证观测都未参与该折拟合，但它们都属于训练窗口，因此不构成额外的独立测试集。下方的测试窗口自始至终没有参与这项交叉验证。
#
# **下一篇**：[`09_allocator_comparison`](09_allocator_comparison.ipynb) 继续比较这些方法，
# 并显式控制估计风险。
#
# **教材**：第 17.7 节阐述如何在控制其他条件的情况下比较配置方法。
