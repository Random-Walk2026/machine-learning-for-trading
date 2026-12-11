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
# <a id="portfolio-performance-analysis"></a>
#
# # 投资组合业绩分析
#
# **Docker 镜像**：`ml4t`
#
# `ml4t-diagnostic` 用来计算组合报告所需的风险收益指标、各段回撤及相对基准的统计量，取代无人维护的 pyfolio。分析对象是 `case_studies/etfs/run_log/registry.db` 中登记的、验证期夏普比率最高的 ETF 配置回测。运行时通过 `resolve_best_backtest_runs(...)` 定位，因此指标始终反映当前在验证期内夏普比率最佳的配置器，无须固定某一哈希值。日度组合收益取自案例的运行日志，所以下文每项指标都可追溯至基于真实 ETF 数据、已登记且考虑成本的引擎回测。验证排名用于挑选分析对象；展示的收益序列供诊断策略，不能作为一次新的无偏选模估计。
#
# **学习目标**：
# - 计算汇总指标（夏普比率、索提诺比率、卡玛比率、最大回撤）
# - 在可配置的窗口上分析滚动业绩指标
# - 分析各次回撤，并跟踪恢复所需时间
# - 将策略与基准比较（阿尔法、贝塔、信息比率）
# - 针对市场压力期开展事件分析
#
# **教材对应内容**：第 17 章第 17.3 节（投资组合评估指标）
#
# **先修内容**：必须先运行 ETF 案例研究（`case_studies/etfs/`），
# 以生成 `run_log/backtest/<hash>/daily_returns.parquet`。

# %%
# 中文说明
# 计算 ETF 组合的风险收益指标与回撤，分析市场压力期表现。
"""Compute risk-return metrics, drawdowns, and stress-period analysis for ETF portfolios."""

import hashlib
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import polars as pl

# 导入 ml4t-diagnostic
from ml4t.diagnostic.evaluation import PortfolioAnalysis
from ml4t.diagnostic.evaluation.portfolio_analysis import (
    alpha_beta,
    annual_return,
    annual_volatility,
    calmar_ratio,
    conditional_var,
    information_ratio,
    max_drawdown,
    omega_ratio,
    stability_of_timeseries,
    value_at_risk,
)
from ml4t.diagnostic.metrics import sharpe_ratio, sortino_ratio
from ml4t.diagnostic.visualization import (
    combine_figures_to_html,
    create_portfolio_dashboard,
)

from case_studies.utils.registry.queries import resolve_best_backtest_runs
from data import load_etfs
from utils.paths import get_case_study_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 本篇分析内容由五项设置决定。若不设置 `BACKTEST_HASH`，笔记本就从案例注册表自动选择策略：对 21 个交易日前瞻收益目标，取配置阶段验证夏普比率最高的回测。这样分析会随当前案例产出更新，不会把哈希写死，以致下次重建案例时失效。若希望固定某个回测，可传入十二位哈希。
#
# `BENCHMARK_SYMBOL` 指定阿尔法、贝塔和捕获率所用基准。它应是投资者切实可以用来替代策略的配置；对于在美国上市 ETF 之间配置的策略，这里使用美国宽基股票基金 SPY。`ETF_LABEL` 标明案例模型预测的目标；若案例涉及多个目标，它能使注册表查询的含义保持明确。

# %% tags=["parameters"]
BACKTEST_HASH = None
BENCHMARK_SYMBOL = "SPY"
ETF_CASE_STUDY = "etfs"
ETF_LABEL = "fwd_ret_21d"
SEED = 42

# %%
set_global_seeds(SEED)

OUTPUT_DIR = get_output_dir(17, "portfolio_metrics")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# <a id="1-strategy-and-benchmark-returns"></a>
#
# ## 1. 策略收益与基准收益
#
# 从一个已登记的 ETF 案例配置回测加载日度组合收益，并以 SPY 为基准。本笔记本不写死 `prediction_hash` 或 `backtest_hash`，而是通过 `resolve_best_backtest_runs()` 查询 `registry.db`，选择配置阶段验证期夏普比率最高的运行。因此，策略取自当前案例流水线在真实样本外数据上排在首位的 ETF 配置器，完整规格见 `case_studies/etfs/run_log/backtest/<hash>/spec.json`。回测结果已包含登记的佣金、滑点及下一根 K 线执行假设，本笔记本不再重复扣费。

# %%
# 选择已登记的结果前，先记录注册表的不可变校验值。
registry_path = get_case_study_dir(ETF_CASE_STUDY) / "run_log" / "registry.db"
registry_sha256 = hashlib.sha256(registry_path.read_bytes()).hexdigest()
# 显示文字：ETF 注册表 SHA-256：`{registry_sha256}`
print(f"ETF registry SHA-256: {registry_sha256}")

# 除非 Papermill 已传入回测哈希，否则从注册表解析。
if BACKTEST_HASH is None:
    best_runs = resolve_best_backtest_runs(
        case_study=ETF_CASE_STUDY,
        label=ETF_LABEL,
        split="validation",
        stage="allocation",
        top_n=1,
    )
    if best_runs.is_empty():
        raise RuntimeError(
            f"No allocation-stage backtests found for {ETF_CASE_STUDY}/{ETF_LABEL} on "
            "validation. Run the ETF case study (Ch16/17 stages) before this notebook."
        )
    best_row = best_runs.row(0, named=True)
    BACKTEST_HASH = best_row["backtest_hash"]
    backtest_spec = json.loads(best_row["spec_json"])
    execution = backtest_spec["backtest_config"]["execution"]
    commission = backtest_spec["backtest_config"]["commission"]
    slippage = backtest_spec["backtest_config"]["slippage"]
    allocator = backtest_spec["strategy"]["allocation"]
    if execution["execution_mode"] != "next_bar":
        raise RuntimeError("Selected backtest is not a causal next-bar execution artifact")
    # 显示文字：已定位验证期夏普比率最高的配置回测：`{BACKTEST_HASH}`（预测=`{best_row['prediction_hash']}`，夏普比率=`{best_row['sharpe']:.3f}`）
    print(
        f"Resolved highest-validation-Sharpe allocation backtest: {BACKTEST_HASH} "
        f"(prediction={best_row['prediction_hash']}, Sharpe={best_row['sharpe']:.3f})"
    )
    # 显示文字：登记的假设：配置器=`{allocator['method']}`，top_k=`{allocator['top_k']}`，执行=`{execution['execution_mode']}`/`{execution['execution_price']}`，佣金=`{commission['model']}`，滑点=`{slippage['model']}`
    print(
        f"Registered assumptions: allocator={allocator['method']}, top_k={allocator['top_k']}, "
        f"execution={execution['execution_mode']}/{execution['execution_price']}, "
        f"commission={commission['model']}, slippage={slippage['model']}"
    )
else:
    # 显示文字：使用用户固定的 BACKTEST_HASH=`{BACKTEST_HASH}`
    print(f"Using user-pinned BACKTEST_HASH={BACKTEST_HASH}")

# %%
# 从登记的回测中加载策略日收益
backtest_dir = get_case_study_dir(ETF_CASE_STUDY) / "run_log" / "backtest" / BACKTEST_HASH
returns_path = backtest_dir / "daily_returns.parquet"
if not returns_path.exists():
    raise FileNotFoundError(
        f"Backtest daily returns not found at {returns_path}. Re-run the ETF case "
        "study (see case_studies/etfs/) before this notebook."
    )

strategy_df = (
    pl.read_parquet(returns_path)
    .rename({"daily_return": "strategy"})
    .with_columns(pl.col("timestamp").cast(pl.Date))
    .sort("timestamp")
)
# 剔除开头尚未交易的窗口，其中 daily_return == 0（首次再平衡之前）
first_active = strategy_df.filter(pl.col("strategy") != 0)["timestamp"].min()
if first_active is None:
    raise RuntimeError(f"Registered backtest {BACKTEST_HASH} contains no active strategy returns")
strategy_df = strategy_df.filter(pl.col("timestamp") >= first_active)

strategy_returns = strategy_df.to_pandas().set_index("timestamp")["strategy"].astype(float)
strategy_returns.index = pd.to_datetime(strategy_returns.index)

# %%
# 加载同一窗口的 SPY 基准
spy_lo, spy_hi = strategy_returns.index.min(), strategy_returns.index.max()
spy_data = (
    load_etfs()
    .filter(
        (pl.col("symbol") == BENCHMARK_SYMBOL)
        & (pl.col("timestamp") >= pl.lit(str(spy_lo.date())).str.to_datetime())
        & (pl.col("timestamp") <= pl.lit(str(spy_hi.date())).str.to_datetime())
    )
    .sort("timestamp")
)
spy_prices = spy_data.select(["timestamp", "close"]).to_pandas().set_index("timestamp")["close"]
spy_returns = spy_prices.pct_change().dropna()

# 在两条序列的日期交集上对齐
common = strategy_returns.index.intersection(spy_returns.index)
strategy_returns = strategy_returns.loc[common].rename("Strategy")
spy_returns = spy_returns.loc[common]

# 显示文字：策略：`{len(strategy_returns):,}` 天（`{strategy_returns.index[0].date()}` → `{strategy_returns.index[-1].date()}`）
print(
    f"Strategy: {len(strategy_returns):,} days  ({strategy_returns.index[0].date()} → {strategy_returns.index[-1].date()})"
)
# 显示文字：基准：`{BENCHMARK_SYMBOL}`，`{len(spy_returns):,}` 天
print(f"Benchmark: {BENCHMARK_SYMBOL}, {len(spy_returns):,} days")

# %% [markdown]
# <a id="2-setting-up-the-analysis"></a>
#
# ## 2. 设置分析
#
# 下文所有指标均从同样的三个输入计算：策略日收益、基准日收益及对应日期。因此在此将三者统一绑定，无须对每个函数分别传入。另外两个参数属于分析上的选择。
#
# **无风险利率**是在计算有关比率前，从收益中扣除的利率。本例设为零，因此只有当现金不产生收益时，下文的夏普比率和索提诺比率才真正反映超过现金的回报。2022-23 年在本窗口内，而当时现金有收益，所以这些比率略显乐观。对基准使用相同利率**仍可能改变**相对排名。夏普比率为 $(\mu - r_f)/\sigma$，因此将利率提高 $\Delta$，每条序列的比率都会降低 $\Delta/\sigma$；对波动率较低的序列，降幅*更大*。两者中更平稳的序列损失更多比率，这就可能改变排名：在 $r_f = 0$ 时领先的低波动序列，从双方收益中都扣除合理的现金利率后，可能落后于波动较大的序列。索提诺比率同样会变，但并非简单地除一下：`periodic_sortino_ratio` 使用*扣除利率后*的收益衡量下行偏差，所以提高利率会同时减小分子、增大分母。这仍只会让比率下降；即便策略收益低于现金、分子为负，看似两种效应可能相互抵消，结论也不变。但其降幅无法写成 $\Delta$ 除以某个数，因此两种比率的敏感性本质不同，不能照搬夏普比率的算术。采用同一利率确实不会改变信息比率，因为后者基于主动收益，即两条序列之差，在求比率之前，相同的利率已相互抵消。
#
# **每年期数**决定年化时使用的乘数。日频股票收益通常以 252 个交易日为一年。改用 365 并不会让每个年化数字以相同比例变化，因为采用了两种不同的缩放方式。波动率及以它为分母的比率，按期数平方根缩放，因此会上升至原值的两种期数之比的平方根倍，约增加五分之一。复合年收益则将一加每期收益提高到期数次幂，所以变化幅度取决于基础增长率，没有固定倍数。

# %%
# 创建分析对象
RISK_FREE_RATE = 0.0  # 年利率；设为现金利率即可衡量相对现金收益的超额回报
PERIODS_PER_YEAR = 252  # 一年的交易日数，与本收益序列的采样频率一致

analysis = PortfolioAnalysis(
    returns=strategy_returns.values,
    benchmark=spy_returns.values,
    dates=strategy_returns.index,
    risk_free=RISK_FREE_RATE,
    periods_per_year=PERIODS_PER_YEAR,
)

# 显示文字：纳入分析的日收益：`{len(strategy_returns):,}` 个交易日
print(f"Daily returns analysed: {len(strategy_returns):,} sessions")
# 显示文字：比较基准：`{BENCHMARK_SYMBOL}`
print(f"Measured against: {BENCHMARK_SYMBOL}")
# 显示文字：计算相应比率前扣除的年化无风险利率：`{RISK_FREE_RATE:.2%}`
print(f"Annual risk-free rate subtracted before every ratio: {RISK_FREE_RATE:.2%}")
# 显示文字：年化使用的每年期数：`{PERIODS_PER_YEAR}`
print(f"Periods a year used to annualize: {PERIODS_PER_YEAR}")

# %% [markdown]
# <a id="3-summary-statistics"></a>
#
# ## 3. 汇总统计量
#
# 核心指标表在尽可能精简的同时避免误导：列出收益、取得该收益时的波动率、两种风险调整比率、沿途最严重的损失，以及三项相对基准的指标。只报收益看不出为此承担的风险，只报夏普比率则掩盖了恢复之前净值曾跌多深。

# %%
# 计算全部指标。
metrics = analysis.compute_summary_stats()

headline_metrics = pd.DataFrame(
    {
        "Total Return": [f"{metrics.total_return:.2%}"],
        "Annual Return": [f"{metrics.annual_return:.2%}"],
        "Annual Volatility": [f"{metrics.annual_volatility:.2%}"],
        "Sharpe": [f"{metrics.sharpe_ratio:.3f}"],
        "Sortino": [f"{metrics.sortino_ratio:.3f}"],
        "Max Drawdown": [f"{metrics.max_drawdown:.2%}"],
        "Alpha": [f"{metrics.alpha:.2%}" if metrics.alpha is not None else "N/A"],
        "Beta": [f"{metrics.beta:.3f}" if metrics.beta is not None else "N/A"],
        "Information Ratio": [
            f"{metrics.information_ratio:.3f}" if metrics.information_ratio is not None else "N/A"
        ],
    },
    index=[BACKTEST_HASH],
)
headline_metrics

# %% [markdown]
# <a id="what-each-metric-is-sensitive-to"></a>
#
# ### 各指标对什么敏感
#
# 上述九项回答不同问题，每项都有盲区，可由其他指标补足。区分它们的关键是分母：把收益除以什么，决定了哪些不利结果能在指标中体现。
#
# | 指标 | 用什么作分母或参照 | 无法反映什么 |
# |--------|---------------------------|--------------------|
# | **夏普比率** | 总波动率 | 波动来自哪一侧：意外上涨与亏损受到同等惩罚 |
# | **索提诺比率** | 仅考虑损失的下行波动率 | 损失持续多久，路径跌得多深 |
# | **卡玛比率** | 最大的峰谷损失 | 最大回撤事件之外的一切 |
# | **欧米伽比率** | 按概率加权的损失总量 | 收益出现的顺序：打乱相同的一组收益，数值不变 |
# | **尾部比率** | 将最大盈利的幅度与最严重亏损的幅度相比 | 分布中部，而那里包含大多数观测 |
# | **阿尔法** | 无分母，是扣除基准波动所解释部分后的收益 | 产生剩余收益的偏离幅度是大是小 |
# | **信息比率** | 相对基准的主动收益波动率 | 这些偏离发生时的市场方向 |
# | **上涨捕获率** | 基准在上涨期间的收益率 | 基准下跌期的任何表现 |
# | **下跌捕获率** | 基准在下跌期间的收益率 | 基准上涨期的任何表现 |
#
# 这些指标没有普适的“好”阈值。对日频交易策略，夏普比率 1 并不突出，对一季才调整持仓的策略却不易达到。即便数字相同，以三年和三十年数据估计时意义也有别，因为估计本身的标准误随样本长度的平方根反比缩小。这张表需要合起来读：各项都表现好的策略，与仅夏普比率表现好的策略，特征不同。

# %% [markdown]
# <a id="4-rolling-metrics"></a>
#
# ## 4. 滚动指标
#
# 用整个回测计算的单一夏普比率，是策略历经各种市场环境的平均。改用移动窗口反复计算，可以看出这个平均数描述的是平稳过程，还是两个不同市场状态及其中途转折。对投资期限有限的投资者，这才是真正关心的问题。
#
# 三种窗口各自权衡了时间分辨率和噪声。二十一个交易日约为一个月，几周内就能响应变化，但夏普比率会剧烈摆动，因为用二十一个观测估计比率时，其标准误可能接近比率本身。六十三个交易日为一个季度，二百五十二个交易日为一年。一年窗口会平滑掉大多数单次事件，对市场状态改变常要几个月才有反应。把三者放在一起，才能分辨策略变化和短暂运气。

# %%
# 计算滚动指标
ROLLING_WINDOWS = [21, 63, 252]  # 大致对应一个月、一个季度和一年的交易日

rolling = analysis.compute_rolling_metrics(
    windows=ROLLING_WINDOWS,
    metrics=["sharpe", "volatility", "returns"],
)

# 显示文字：在 `{rolling.windows}` 个交易日的窗口内重新计算夏普比率、波动率和收益率。
print(f"Sharpe, volatility and return recomputed over windows of {rolling.windows} sessions.")

# %%
# 绘制滚动夏普比率
fig = go.Figure()

for window in ROLLING_WINDOWS:
    if window in rolling.sharpe:
        sharpe_series = rolling.sharpe[window]
        fig.add_trace(
            go.Scatter(
                x=strategy_returns.index,
                y=sharpe_series.to_numpy(),
                name=f"{window}d Rolling",
                opacity=0.8,
            )
        )

fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], opacity=0.3)
fig.add_hline(
    y=1, line_dash="dot", line_color=COLORS["amber"], opacity=0.3, annotation_text="Sharpe = 1"
)
fig.add_hline(
    y=2, line_dash="dot", line_color=COLORS["positive"], opacity=0.3, annotation_text="Sharpe = 2"
)

# 显示文字：21、63 和 252 个交易日窗口上的滚动夏普比率
# 显示文字：日期
# 显示文字：夏普比率
fig.update_layout(
    title="Rolling Sharpe ratio over 21-, 63- and 252-session windows",
    xaxis_title="Date",
    yaxis_title="Sharpe Ratio",
    height=450,
    legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99),
)
# 显示文字：三条随日期变化的滚动夏普比率曲线，窗口为 21、63 和 252 个交易日。21 日线在整个纵轴范围内摆动，252 日线则留在较窄的区间内。
show_plotly_with_alt(
    fig,
    "Three lines of rolling Sharpe ratio against date, over 21, 63 and 252 sessions. The 21-session line swings across the whole vertical range while the 252-session line stays within a narrow band.",
)

# %%
# 绘制滚动波动率（年化）
fig = go.Figure()

for window in ROLLING_WINDOWS:
    if window in rolling.volatility:
        vol_series = rolling.volatility[window]
        fig.add_trace(
            go.Scatter(
                x=strategy_returns.index,
                y=vol_series.to_numpy() * 100,
                name=f"{window}d Rolling",
                opacity=0.8,
            )
        )

# 显示文字：21、63 和 252 个交易日窗口上的年化滚动波动率
# 显示文字：日期
# 显示文字：波动率（%）
fig.update_layout(
    title="Annualized rolling volatility over 21-, 63- and 252-session windows",
    xaxis_title="Date",
    yaxis_title="Volatility (%)",
    height=400,
)
# 显示文字：分别用 21、63 和 252 个交易日估计的年化滚动波动率曲线。市场承压时，最短窗口曲线的尖峰远高于另外两条。
show_plotly_with_alt(
    fig,
    "Three lines of annualized rolling volatility against date, over 21, 63 and 252 sessions, with the shortest window spiking far above the other two during market stress.",
)

# %% [markdown]
# <a id="5-drawdown-analysis"></a>
#
# ## 5. 回撤分析
#
# **回撤**是累计净值从峰值跌到重新收复该峰值之前最低点的损失，以峰值的比例衡量。它表示在最差时机买入的投资者实际经历的亏损，也解释了为什么回撤比波动率更容易左右投资者是否放弃策略：波动率对称地看待涨跌，而回撤只看下跌。
#
# 一次回撤可用三个数字描述：跌幅有多深、花了多久跌到谷底，以及又花了多久收复原峰。最后一项最常被忽略，却往往决定策略能否坚持持有。同样的损失，两个月收复与四年才收复，幅度相同，体验却迥异。下面两种时长均以交易日计，与收益序列的频率一致。

# %%
# 计算回撤分析结果
drawdown = analysis.compute_drawdown_analysis(top_n=5)

deepest = pd.DataFrame(
    [
        {
            "Depth": f"{dd.depth * 100:.2f}%",
            "Peak": dd.peak_date.date(),
            "Valley": dd.valley_date.date(),
            "Recovered": dd.recovery_date.date() if dd.recovery_date else "not yet",
            "Peak to valley (sessions)": dd.duration_days,
            "Valley to peak (sessions)": dd.recovery_days
            if dd.recovery_days is not None
            else "still under",
        }
        for dd in drawdown.top_drawdowns
    ],
    index=pd.RangeIndex(1, len(drawdown.top_drawdowns) + 1, name="Rank"),
)
deepest


# %% [markdown]
# 上面的 `compute_drawdown_analysis` 返回各次回撤事件，下图则需要每个日期处的回撤值，相当于连续跟踪同一指标。`DrawdownResult` 已通过 `underwater_curve` 保存了该曲线。本篇仍演示计算过程，因为只需三行：将收益复合成净值、跟踪历史最高净值、计算相对该峰值的跌幅。理解一次定义，便能读懂本章各幅回撤图。基准也需要同样的曲线，但我们没有为它构建分析对象，因此该函数还有第二个用途。
#
# 通过两种方法计算，也是验证上述定义与库实现一致的最简单办法。因此代码会断言两者相等，而非假定它们一致。


# %%
def compute_drawdown_series(returns: pd.Series) -> pd.Series:
    # 中文说明
    # 计算回撤时间序列。
    """Compute drawdown time series."""
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    return drawdown


dd_series = compute_drawdown_series(strategy_returns)
dd_benchmark = compute_drawdown_series(spy_returns)

np.testing.assert_allclose(
    dd_series.to_numpy(), drawdown.underwater_curve.to_numpy(), rtol=0, atol=1e-12
)
# 显示文字：手工推导的水下曲线与 DrawdownResult.underwater_curve 一致。
print("Hand-derived underwater curve matches DrawdownResult.underwater_curve.")

# %%
# 绘制水下曲线
fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=dd_series.index,
        y=dd_series * 100,
        name="Strategy",
        fill="tozeroy",
        line=dict(color=COLORS["negative"], width=1),
    )
)

fig.add_trace(
    go.Scatter(
        x=dd_benchmark.index,
        y=dd_benchmark * 100,
        name="Benchmark (SPY)",
        line=dict(color=COLORS["neutral"], width=1, dash="dash"),
    )
)

# 显示文字：策略和 SPY 基准的水下曲线
# 显示文字：日期
# 显示文字：回撤（%）
fig.update_layout(
    title="Underwater curves for the strategy and the SPY benchmark",
    xaxis_title="Date",
    yaxis_title="Drawdown (%)",
    height=400,
)
# 显示文字：两条随日期变化的水下曲线，各自表示相对自身历史峰值的百分比跌幅。策略曲线填充至零线，基准使用虚线。
show_plotly_with_alt(
    fig,
    "Two underwater curves against date, the strategy filled to zero and the benchmark dashed, each showing the percentage below its own running peak.",
)

# %%
# 回撤分布
fig = px.histogram(
    dd_series * 100,
    nbins=50,
    title="Distribution of the strategy's daily drawdown",
    labels={"value": "Drawdown (%)", "count": "Frequency"},
)
fig.add_vline(
    x=metrics.max_drawdown * 100,
    line_dash="dash",
    line_color=COLORS["negative"],
    annotation_text=f"Max DD: {metrics.max_drawdown * 100:.1f}%",
)
fig.update_layout(height=350, showlegend=False)
# 显示文字：策略每日回撤的直方图，主要集中在零附近，细尾延伸至竖线标出的最大回撤。
show_plotly_with_alt(
    fig,
    "Histogram of the strategy's daily drawdown, concentrated near zero with a thin tail reaching the maximum drawdown marked by a vertical line.",
)

# %% [markdown]
# <a id="6-monthly-and-annual-returns"></a>
#
# ## 6. 月度和年度收益
#
# 将日收益复合至月末和年末，可以回答汇总数字无法说明的问题：总收益中有多大部分来自多么少的几段时期？若某策略整年收益靠两个月贡献，与另一策略稳定取得相同全年收益，两者投资意义有别，但全样本夏普比率可能无从区分。

# %%
# 计算月度收益
monthly = analysis.compute_monthly_returns()
monthly_df = monthly.to_pandas()  # 将 Polars 转为 pandas

# 显示文字：月收益率统计量：
print("Monthly Return Statistics:")
# 显示文字：均值：`{monthly_df['monthly_return'].mean() * 100:.2f}`%
print(f"  Mean:   {monthly_df['monthly_return'].mean() * 100:.2f}%")
print(f"  Std:    {monthly_df['monthly_return'].std() * 100:.2f}%")
print(f"  Best:   {monthly_df['monthly_return'].max() * 100:.2f}%")
print(f"  Worst:  {monthly_df['monthly_return'].min() * 100:.2f}%")

# %% [markdown]
# 下方热力图以年份为行、月份为列，展示同一组月收益率。沿一列向下看，可以观察某个日历月份的收益率是否有一贯偏高或偏低的倾向。横看一行，可以看出全年收益中有多大一部分集中在少数几个月。

# %%
monthly_df["year"] = monthly_df["year"].astype(int)
monthly_df["month"] = monthly_df["month"].astype(int)

heatmap_data = (
    monthly_df.pivot(index="year", columns="month", values="monthly_return") * 100
)  # 转换为百分比

# 月份名称
month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

fig = go.Figure(
    data=go.Heatmap(
        z=heatmap_data.values,
        x=month_names,
        y=heatmap_data.index,
        colorscale=[
            [0.0, COLORS["negative"]],
            [0.5, COLORS["silver"]],
            [1.0, COLORS["positive"]],
        ],
        zmid=0,
        text=np.round(heatmap_data.values, 1),
        texttemplate="%{text:.1f}%",
        textfont={"size": 10},
        colorbar=dict(title="Return %"),
    )
)

# 显示文字：按年份与月份展示月收益率
# 显示文字：月份
# 显示文字：年份
fig.update_layout(
    title="Monthly return by year and calendar month",
    xaxis_title="Month",
    yaxis_title="Year",
    height=400,
)
# 显示文字：月收益率热力图。纵轴为年份，横轴为日历月份，每格标明收益率，红色表示亏损，绿色表示盈利。
show_plotly_with_alt(
    fig,
    "Heatmap of monthly returns, years down the vertical axis and calendar months across, red for losses and green for gains, with each cell labelled.",
)

# %%
# 年度收益率比较
annual = analysis.compute_annual_returns()
annual_df = annual.to_pandas()  # 将 Polars 转为 pandas

# 同时计算基准的年度收益率
spy_annual = spy_returns.groupby(spy_returns.index.year).apply(lambda x: (1 + x).prod() - 1)

# 创建对照数据
fig = go.Figure()

fig.add_trace(
    go.Bar(
        x=annual_df["year"],
        y=annual_df["annual_return"] * 100,
        name="Strategy",
        marker_color=COLORS["blue"],
    )
)

fig.add_trace(
    go.Bar(
        x=spy_annual.index,
        y=spy_annual.values * 100,
        name="Benchmark (SPY)",
        marker_color=COLORS["silver_muted"],
    )
)

# 显示文字：策略与 SPY 基准的年度收益率
# 显示文字：年份
# 显示文字：收益率（%）
fig.update_layout(
    title="Annual return, strategy against the SPY benchmark",
    xaxis_title="Year",
    yaxis_title="Return (%)",
    barmode="group",
    height=400,
)
# 显示文字：策略与 SPY 年度收益率的分组条形图，每个日历年一对条形。
show_plotly_with_alt(
    fig,
    "Grouped bars of annual return for the strategy and for SPY, one pair per calendar year.",
)

# %% [markdown]
# <a id="7-benchmark-relative-analysis"></a>
#
# ## 7. 相对基准分析
#
# 将策略日收益对基准日收益作回归，可把策略收益拆成两部分。**贝塔**是斜率，表示市场每变动一单位时，策略平均变动多少。**阿尔法**是年化截距，代表市场波动所不能解释的收益部分。
#
# 贝塔影响阿尔法应当如何解读。贝塔为一、阿尔法为零的策略复制了指数；贝塔为二分之一且阿尔法为零，则相当于用半数资金复制指数，另一半闲置。下文使用的两个分界值分别在一的上下各偏离五分之一，是“市场敞口显著较低”与“市场敞口显著较高”的惯用标签；除表示在两个方向相差市场变动的五分之一外，这些阈值并无特殊意义。

# %%
alpha, beta = alpha_beta(
    strategy_returns.values, spy_returns.values, periods_per_year=PERIODS_PER_YEAR
)

# 显示文字：阿尔法：`{alpha * 100:.2f}`%（年化）
print(f"Alpha: {alpha * 100:.2f}% (annualized)")
print(f"Beta:  {beta:.3f}")

# 解读
if beta < 0.8:
    beta_interp = "Defensive (low market exposure)"
elif beta > 1.2:
    beta_interp = "Aggressive (high market exposure)"
else:
    beta_interp = "Neutral (market-like exposure)"
print(f"       {beta_interp}")

# %% [markdown]
# **跟踪误差**是两条收益序列之差的波动率，**信息比率**则以该差值的均值除以其波动率。二者合看，可以判断偏离基准是否值得。即便策略大幅跑赢基准，其主动收益也可能过于波动，以至于无法将超额表现与运气区分开来。
#
# 可以像读 t 统计量那样读信息比率：在 $T$ 年中，将信息比率乘以 $\sqrt{T}$，就约等于平均主动收益的 t 统计量。信息比率若为二分之一，维持四年，相当于平均主动收益距离零约一个标准误。因此，讨论信息比率须附上期限才有意义。

# %%
active_returns = strategy_returns.values - spy_returns.values
tracking_error = active_returns.std(ddof=1) * np.sqrt(PERIODS_PER_YEAR)
ir = information_ratio(
    strategy_returns.values, spy_returns.values, periods_per_year=PERIODS_PER_YEAR
)

years = len(strategy_returns) / PERIODS_PER_YEAR
# 显示文字：跟踪误差：`{tracking_error * 100:.2f}`%（年化）
print(f"Tracking Error:    {tracking_error * 100:.2f}% (annualized)")
# 显示文字：信息比率：`{ir:.3f}`，覆盖 `{years:.1f}` 年
print(f"Information Ratio: {ir:.3f}  over {years:.1f} years")
# 显示文字：平均主动收益的隐含 t 统计量：`{ir * np.sqrt(years):.2f}`
print(f"Implied t-statistic on the average active return: {ir * np.sqrt(years):.2f}")

# %% [markdown]
# **捕获率**按基准上涨或下跌拆分比较。上涨捕获率衡量基准上涨各期里，策略收益相当于同期基准收益的多少；下跌捕获率同理，用于基准下跌各期。一个策略若捕获五分之四的上涨、只承受一半的下跌，这种不对称性无法用单一阿尔法表达。
#
# 按惯例使用月度而非日度期间，因此两条序列都先复合至月末才计算比率。频率属于定义的一部分，同一策略在日频与月频下可有不同结果。例如，基准某月虽连续跌了三周，月末却整体收涨；按月计为上涨期，按日则包含涨跌两类。
#
# 应取这些期间内两组*平均*收益的比值。`ml4t.diagnostic` 提供的 `up_down_capture` 则将两个复合财富因子相除，下跌期会使解读颠倒。例如，在基准每个下跌月里，某策略都只跌它的一半，理应是捕获一半下跌。采用复合财富比值却会报告超过全部下跌，因为两个乘积都小于一，而分子较大，使比率大于一。下跌捕获率大于一，原意应当是策略跌得比市场更多。因此这里使用均值之比。

# %%
strat_monthly = strategy_returns.resample("ME").apply(lambda x: (1 + x).prod() - 1)
bench_monthly = spy_returns.resample("ME").apply(lambda x: (1 + x).prod() - 1)
up_months, down_months = bench_monthly > 0, bench_monthly < 0
up_capture = strat_monthly[up_months].mean() / bench_monthly[up_months].mean()
down_capture = strat_monthly[down_months].mean() / bench_monthly[down_months].mean()

# 显示文字：按月计算的捕获率：
print("Capture ratios, on monthly periods:")
# 显示文字：上涨捕获率：`{up_capture * 100:.1f}`%
print(f"  Up Capture:   {up_capture * 100:.1f}%")
# 显示文字：下跌捕获率：`{down_capture * 100:.1f}`%
print(f"  Down Capture: {down_capture * 100:.1f}%")

# 两者的差值体现不对称性：若为正，说明策略对基准上涨月份的收益捕获程度，高于它对下跌月份损失的承受程度。
capture_spread = up_capture - down_capture
# 显示文字：差值（上涨捕获率 - 下跌捕获率）：`{capture_spread * 100:.1f}` 个百分点
print(f"  Spread (up - down): {capture_spread * 100:.1f}pp")

# %%
# 滚动贝塔
rolling_beta = pd.Series(index=strategy_returns.index, dtype=float)

window = PERIODS_PER_YEAR  # 一年的交易日
for i in range(window, len(strategy_returns)):
    strat_window = strategy_returns.iloc[i - window : i].values
    bench_window = spy_returns.iloc[i - window : i].values
    _, beta_i = alpha_beta(strat_window, bench_window)
    rolling_beta.iloc[i] = beta_i

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=rolling_beta.index,
        y=rolling_beta,
        name="Rolling 1Y Beta",
        line=dict(color=COLORS["copper"], width=2),
    )
)

fig.add_hline(
    y=1, line_dash="dash", line_color=COLORS["neutral"], annotation_text="Beta = 1 (Market)"
)
fig.add_hline(y=0, line_dash="dot", line_color=COLORS["neutral"], opacity=0.3)

# 显示文字：相对 SPY 基准的一年滚动贝塔
# 显示文字：日期
fig.update_layout(
    title="Rolling one-year beta against the SPY benchmark",
    xaxis_title="Date",
    yaxis_title="Beta",
    height=400,
)
# 显示文字：相对 SPY 的一年滚动贝塔随日期变化，图中于一和零处分别绘有参考线。
show_plotly_with_alt(
    fig,
    "Rolling one-year beta against SPY plotted against date, with reference lines at one and zero.",
)

# %% [markdown]
# <a id="8-risk-metrics-var-cvar"></a>
#
# ## 8. 风险指标（VaR、CVaR）
#
# 给定置信水平的**风险价值（VaR）**，是历史中有特定比例的期间损失超过的门槛。例如二十天中一天的口径，是约每二十个交易日有一天会超过的日损失；一百天中一天的口径，是百日中最差的那一天会超过的损失。下列两个水平都直接取自收益序列的经验分位数：排序后取相应分位数，无须假设特定分布。

# %%
# 风险价值（VaR）
var_95 = value_at_risk(strategy_returns.values, confidence=0.95)
var_99 = value_at_risk(strategy_returns.values, confidence=0.99)

# 显示文字：根据样本本身的收益分布得到的风险价值：
print("Value at Risk, from the sample's own return distribution:")
# 显示文字：95% VaR：`{var_95 * 100:.2f}`%（日频）
print(f"  95% VaR: {var_95 * 100:.2f}% (daily)")
# 显示文字：99% VaR：`{var_99 * 100:.2f}`%（日频）
print(f"  99% VaR: {var_99 * 100:.2f}% (daily)")
breaches = int((strategy_returns.values < var_95).sum())
# 显示文字：损失超过 VaR 的天数：`{len(strategy_returns):,}` 天中有 `{breaches:,}` 天
print(f"  Days worse than the VaR: {breaches:,} of {len(strategy_returns):,}")

# %% [markdown]
# VaR 指出尾部从何处开始，却没有说明尾部里面有些什么。一种策略最糟的一天损失几个百分点，另一种可能损失十倍，两者仍可有相同 VaR。**条件风险价值（CVaR）**又称预期损失（expected shortfall），取真正越过门槛的损失均值，因此可以区分两者。风险报告同时列出二者，原因正在于此。
#
# 两种指标都直接读取本样本历史，均非预测。几千个观测中，百日一遇的尾部分位数实际上仅由几十个观测支撑。

# %%
cvar_95 = conditional_var(strategy_returns.values, confidence=0.95)
cvar_99 = conditional_var(strategy_returns.values, confidence=0.99)

# 显示文字：条件风险价值：损失越过 VaR 的那些日子的平均损失：
print("Conditional VaR, the average loss on the days that breached VaR:")
# 显示文字：95% CVaR：`{cvar_95 * 100:.2f}`%（日频）
print(f"  95% CVaR: {cvar_95 * 100:.2f}% (daily)")
# 显示文字：99% CVaR：`{cvar_99 * 100:.2f}`%（日频）
print(f"  99% CVaR: {cvar_99 * 100:.2f}% (daily)")

# %%
# 在收益分布图中标示 VaR
fig = go.Figure()

# 收益率直方图
fig.add_trace(go.Histogram(x=strategy_returns * 100, nbinsx=100, name="Daily Returns", opacity=0.7))

# VaR 标线：错开标注的纵坐标，避免顶部文字重叠
fig.add_vline(
    x=var_95 * 100,
    line_dash="dash",
    line_color=COLORS["amber"],
    annotation_text="95% VaR",
    annotation_position="top right",
)
fig.add_vline(
    x=var_99 * 100,
    line_dash="dash",
    line_color=COLORS["negative"],
    annotation_text="99% VaR",
    annotation_position="bottom right",
)
fig.add_vline(
    x=cvar_95 * 100,
    line_dash="dot",
    line_color=COLORS["copper"],
    annotation_text="95% CVaR",
    annotation_position="top left",
)

# 显示文字：日收益率分布、风险价值和条件风险价值
# 显示文字：日收益率（%）
# 显示文字：频数
fig.update_layout(
    title="Daily return distribution with value at risk and conditional VaR",
    xaxis_title="Daily Return (%)",
    yaxis_title="Frequency",
    height=400,
    showlegend=False,
)
# 显示文字：策略日收益率直方图。竖线标出两个置信水平的风险价值，以及更深入左尾的条件风险价值。
show_plotly_with_alt(
    fig,
    "Histogram of daily strategy returns with vertical lines marking the value at risk at two "
    "confidence levels and the conditional value at risk further into the left tail.",
)

# %% [markdown]
# <a id="9-event-analysis"></a>
#
# ## 9. 事件分析
#
# 汇总统计量平均了策略经历的各种市场环境，无法描述投资者记忆最深的事件。以下对五个具名窗口分别累计策略和基准的收益，包括两次暴跌、两次复苏和一次信用事件，以观察贝塔与捕获率所暗示的防御特性，在承受压力时是否真的出现。
#
# 五个窗口均为事后选取，因此这里只能作描述。各窗口界限采用通常为相关事件标定的起止日期。策略在这些日期之外的行为，由其他各节衡量。

# %%
# 定义市场压力期
STRESS_PERIODS = {
    "COVID Crash (2020)": ("2020-02-19", "2020-03-23"),
    "COVID Recovery": ("2020-03-23", "2020-08-31"),
    "2022 Bear Market": ("2022-01-03", "2022-10-12"),
    "2023 Banking Crisis": ("2023-03-01", "2023-03-31"),
    "2023 Rally": ("2023-10-27", "2023-12-29"),
}


def analyze_period(returns: pd.Series, benchmark: pd.Series, start: str, end: str):
    # 中文说明
    # 分析指定期间的收益率。
    """Analyze returns over a specific period."""
    period_ret = returns.loc[start:end]
    period_bench = benchmark.loc[start:end]

    if len(period_ret) == 0:
        return None

    cum_ret = (1 + period_ret).prod() - 1
    cum_bench = (1 + period_bench).prod() - 1
    excess = cum_ret - cum_bench

    return {
        "strategy_return": cum_ret,
        "benchmark_return": cum_bench,
        "excess_return": excess,
        "days": len(period_ret),
    }


# %%
period_results = []
for name, (start, end) in STRESS_PERIODS.items():
    result = analyze_period(strategy_returns, spy_returns, start, end)
    if result:
        result["period"] = name
        period_results.append(result)
        print(f"\n{name}:")
        # 显示文字：策略：`{result['strategy_return'] * 100:+.2f}`%
        print(f"  Strategy:  {result['strategy_return'] * 100:+.2f}%")
        # 显示文字：基准：`{result['benchmark_return'] * 100:+.2f}`%
        print(f"  Benchmark: {result['benchmark_return'] * 100:+.2f}%")
        print(f"  Excess:    {result['excess_return'] * 100:+.2f}%")

# %%
# 可视化压力期表现
if period_results:
    period_df = pd.DataFrame(period_results)

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=period_df["period"],
            y=period_df["strategy_return"] * 100,
            name="Strategy",
            marker_color=COLORS["blue"],
        )
    )

    fig.add_trace(
        go.Bar(
            x=period_df["period"],
            y=period_df["benchmark_return"] * 100,
            name="Benchmark",
            marker_color=COLORS["silver_muted"],
        )
    )

    # 显示文字：五个压力与复苏窗口内的累计收益率
    # 显示文字：收益率（%）
    fig.update_layout(
        title="Cumulative return over five stress and recovery windows",
        yaxis_title="Return (%)",
        barmode="group",
        height=450,
    )
    # 显示文字：策略与基准在五个具名压力及复苏窗口内累计收益率的分组条形图。
    show_plotly_with_alt(
        fig,
        "Grouped bars of cumulative return for the strategy and the benchmark over five named stress and recovery windows.",
    )

# %% [markdown]
# <a id="10-stability-analysis"></a>
#
# ## 10. 稳定性分析
#
# 此处的**稳定性**是将累计净值对时间作直线拟合所得到的决定系数。数值接近一，说明曲线看起来接近直线，这是策略以较稳定速度复合增长时呈现的形状；数值较低，则可能表示同样的总收益集中在少数时段出现。它描述的是路径。一个策略若在一个月内翻倍，随后四年走平，稳定性得分会很差，但本金仍然翻了一倍。
#
# 决定系数高，并不表示持有过程舒适。对八年的复利路径拟合直线时，即使存在持续数月的回撤，拟合优度也未必下降多少。因此应将该值与第 5 节回撤表结合阅读。

# %%
# 收益路径的稳定性（累计收益对时间回归的 R²）
stability = stability_of_timeseries(strategy_returns.values)
print(f"Stability (R²): {stability:.3f}")

# %%
# 含趋势线的累计收益
cumulative = (1 + strategy_returns).cumprod()

# 拟合趋势线
x = np.arange(len(cumulative))
coeffs = np.polyfit(x, cumulative, 1)
trend = np.polyval(coeffs, x)

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=cumulative.index,
        y=cumulative,
        name="Cumulative Return",
        line=dict(color=COLORS["blue"], width=2),
    )
)

fig.add_trace(
    go.Scatter(
        x=cumulative.index,
        y=trend,
        name=f"Trend (R² = {stability:.3f})",
        line=dict(color=COLORS["negative"], dash="dash"),
    )
)

# 显示文字：累计收益与拟合的线性趋势
# 显示文字：日期
# 显示文字：累计收益
fig.update_layout(
    title="Cumulative return with a fitted linear trend",
    xaxis_title="Date",
    yaxis_title="Cumulative Return",
    height=400,
)
# 显示文字：按日期绘制累计收益并叠加拟合直线。实际路径偏离平稳复利的位置，两条线便会分开。
show_plotly_with_alt(
    fig,
    "Cumulative return against date with a fitted straight trend line overlaid, the two diverging where the path deviates from steady compounding.",
)

# %% [markdown]
# <a id="11-full-performance-report"></a>
#
# ## 11. 完整业绩报告
#
# 前文将各类统计量的计算与使用理由放在一起讲解。向没有跟随推导过程的读者提交报告时，更合适的形式是将它们汇总在一张表内，按衡量对象分组：收益、风险、风险调整后的收益，以及相对基准的比较。

# %%
# 构建汇总表
summary_data = {"Category": [], "Metric": [], "Value": []}


def add_metric(category: str, name: str, value: str) -> None:
    summary_data["Category"].append(category)
    summary_data["Metric"].append(name)
    summary_data["Value"].append(value)


# %%
returns_metrics = [
    ("Total Return", f"{metrics.total_return * 100:.2f}%"),
    ("Annual Return (CAGR)", f"{metrics.annual_return * 100:.2f}%"),
    ("Best Month", f"{monthly_df['monthly_return'].max() * 100:.2f}%"),
    ("Worst Month", f"{monthly_df['monthly_return'].min() * 100:.2f}%"),
]
risk_metrics = [
    ("Annual Volatility", f"{metrics.annual_volatility * 100:.2f}%"),
    ("Max Drawdown", f"{metrics.max_drawdown * 100:.2f}%"),
    ("95% VaR (Daily)", f"{var_95 * 100:.2f}%"),
    ("95% CVaR (Daily)", f"{cvar_95 * 100:.2f}%"),
]
risk_adjusted_metrics = [
    ("Sharpe Ratio", f"{metrics.sharpe_ratio:.3f}"),
    ("Sortino Ratio", f"{metrics.sortino_ratio:.3f}"),
    ("Calmar Ratio", f"{metrics.calmar_ratio:.3f}"),
    ("Omega Ratio", f"{metrics.omega_ratio:.3f}"),
]
benchmark_metrics = []
if metrics.alpha is not None:
    benchmark_metrics = [
        ("Alpha", f"{metrics.alpha * 100:.2f}%"),
        ("Beta", f"{metrics.beta:.3f}"),
        ("Tracking Error", f"{tracking_error * 100:.2f}%"),
        ("Information Ratio", f"{metrics.information_ratio:.3f}"),
        ("Up Capture (monthly)", f"{up_capture * 100:.1f}%"),
        ("Down Capture (monthly)", f"{down_capture * 100:.1f}%"),
    ]
other_metrics = [
    ("Stability (R²)", f"{stability:.3f}"),
    ("Win Rate", f"{metrics.win_rate * 100:.1f}%"),
    ("Profit Factor", f"{metrics.profit_factor:.2f}"),
]

# %%
for name, value in returns_metrics:
    add_metric("Returns", name, value)
for name, value in risk_metrics:
    add_metric("Risk", name, value)
for name, value in risk_adjusted_metrics:
    add_metric("Risk-Adjusted", name, value)
for name, value in benchmark_metrics:
    add_metric("Benchmark", name, value)
for name, value in other_metrics:
    add_metric("Other", name, value)

# %%
summary_df = pd.DataFrame(summary_data)
summary_df

# %% [markdown]
# 四个分组分别回答四个问题，不能相互替代。阿尔法应与贝塔、跟踪误差及信息比率一起解读：若主动偏离自身的波动足以淹没其取得的正阿尔法，就尚未证明主动配置值得。再通过两种捕获率判断剩余特征来自何处，是上涨时跟上了，还是下跌时少亏了。

# %% [markdown]
# <a id="12-the-same-metrics-one-at-a-time"></a>
#
# ## 12. 逐项独立计算相同指标
#
# 上述类只需绑定一次输入即可计算全部指标。每项指标也提供接受收益数组的独立函数。若在别处只需核查一个数字，无须创建分析对象，就可使用这些函数。下面换一种方式计算与表中相同的数值。

# %%
# 示例：不使用 PortfolioAnalysis 类计算指标
returns_arr = strategy_returns.values
benchmark_arr = spy_returns.values

# 显示文字：独立指标函数：
print("Standalone Metric Functions:")
print(f"  sharpe_ratio():       {sharpe_ratio(returns_arr):.3f}")
print(f"  sortino_ratio():      {sortino_ratio(returns_arr):.3f}")
print(f"  calmar_ratio():       {calmar_ratio(returns_arr):.3f}")
print(f"  omega_ratio():        {omega_ratio(returns_arr):.3f}")
print(f"  max_drawdown():       {max_drawdown(returns_arr) * 100:.2f}%")
print(f"  annual_return():      {annual_return(returns_arr) * 100:.2f}%")
print(f"  annual_volatility():  {annual_volatility(returns_arr) * 100:.2f}%")

# %% [markdown]
# <a id="13-portfolio-dashboard-pyfolio-replacement"></a>
#
# ## 13. 投资组合仪表板（替代 Pyfolio）
#
# 该库通过 `create_portfolio_dashboard()` 一次调用即可生成完整的业绩分析报告，可在正式应用中替代 pyfolio 的 `create_full_tear_sheet()`。

# %%
tear_sheet = create_portfolio_dashboard(
    analysis,
    theme="default",
    include_benchmark=True,
    height_per_row=350,
)

# 显示文字：业绩分析报告已生成。
print("Tear sheet generated.")
# 显示文字：报告包含的图形：`{list(tear_sheet.figures.keys())}`
print(f"  Figures included: {list(tear_sheet.figures.keys())}")

# %% [markdown]
# <a id="reading-what-the-dashboard-computed"></a>
#
# ### 解读仪表板的计算结果
#
# 仪表板自带一个指标对象，下方列出的数值均取自该对象。先打印这些数值，就能看出仪表板与第 3 节分析的是同一条收益序列：这些指标值在第 3 节已经算过，这里通过另一种途径得到了相同的结果。

# %%
ts = tear_sheet.metrics
# 显示文字：夏普比率：`{ts.sharpe_ratio:.3f}`  |  索提诺比率：`{ts.sortino_ratio:.3f}`  |  卡玛比率：`{ts.calmar_ratio:.3f}`
print(
    f"Sharpe: {ts.sharpe_ratio:.3f}  |  Sortino: {ts.sortino_ratio:.3f}  |  Calmar: {ts.calmar_ratio:.3f}"
)
# 显示文字：年化收益率：`{ts.annual_return * 100:.2f}`%  |  最大回撤：`{ts.max_drawdown * 100:.2f}`%
print(f"Annual Return: {ts.annual_return * 100:.2f}%  |  Max DD: {ts.max_drawdown * 100:.2f}%")
# 显示文字：阿尔法：`{ts.alpha * 100:.2f}`%  |  贝塔：`{ts.beta:.3f}`  |  信息比率：`{ts.information_ratio:.3f}`
print(f"Alpha: {ts.alpha * 100:.2f}%  |  Beta: {ts.beta:.3f}  |  IR: {ts.information_ratio:.3f}")

# %% [markdown]
# `tear_sheet.show()` 会依次呈现每一幅图。若报告只需精选几幅，就可像这里一样按名称提取三幅，同时为每幅图设置标题和供屏幕阅读器使用的替代文本。这些信息不是仪表板仅凭收益序列就能得出的。

# %%
dashboard_titles = {
    "Cumulative Returns": "Cumulative return, strategy against the SPY benchmark",
    "Drawdown": "Strategy underwater curve",
    "Monthly Returns Heatmap": "Monthly return by year and calendar month",
}
dashboard_alt = {
    "Cumulative Returns": (
        "Two cumulative return paths against date, the strategy and the SPY benchmark, "
        "both compounding upward and separating over the sample."
    ),
    "Drawdown": (
        "The strategy's underwater curve against date, plotted as the percentage below the "
        "running peak, with its deepest fall during the 2020 crash."
    ),
    "Monthly Returns Heatmap": (
        "Heatmap of monthly return, years down the vertical axis and calendar months "
        "across, coloured red for losses and green for gains."
    ),
}
for name, title in dashboard_titles.items():
    fig = tear_sheet.figures[name]
    fig.update_layout(
        title=title,
        paper_bgcolor=COLORS["bg_light"],
        plot_bgcolor=COLORS["bg_light"],
    )
    show_plotly_with_alt(fig, dashboard_alt[name])

# %% [markdown]
# <a id="saving-the-dashboard-as-a-file"></a>
#
# ### 将仪表板保存成文件
#
# `save_html` 将全部图形及其指标写入一个文件，无须安装 Python 即可在浏览器中打开。`include_plotlyjs="cdn"` 在打开时从网络加载绘图库，以缩小文件体积。除非要求完全离线打开，否则这种取舍合适。

# %%
# 导出为 HTML（独立、可分享的文件）
html_path = OUTPUT_DIR / "portfolio_dashboard.html"
tear_sheet.save_html(html_path, include_plotlyjs="cdn")
# 显示文字：仪表板已保存至：`{html_path.name}`
print(f"Dashboard saved to: {html_path.name}")

# %% [markdown]
# <a id="14-assembling-a-custom-report"></a>
#
# ## 14. 组装自定义报告
#
# 上述仪表板的结构固定，图形选择和展示顺序均已确定。写给不读笔记本的人时，通常要另行挑选图形，并在各图旁加一句话指出应关注什么。`combine_figures_to_html` 接收这里已绘制的图形及相应叙述，写出一份独立文件。

# %%
# 收集此前已创建的图形，用于自定义报告
custom_figures = []
custom_sections = []

# %% [markdown]
# 自定义报告第一节重点对照策略与基准的累计增长。

# %%
# 加入累计收益图
fig_cum = go.Figure()
fig_cum.add_trace(
    go.Scatter(
        x=strategy_returns.index,
        y=(1 + strategy_returns).cumprod(),
        name="Strategy",
        line=dict(color=COLORS["blue"], width=2),
    )
)
fig_cum.add_trace(
    go.Scatter(
        x=spy_returns.index,
        y=(1 + spy_returns).cumprod(),
        name="Benchmark (SPY)",
        line=dict(color=COLORS["neutral"], width=1, dash="dash"),
    )
)
# 显示文字：策略与 SPY 基准的累计收益
# 显示文字：日期
# 显示文字：累计收益
fig_cum.update_layout(
    title="Cumulative return, strategy against the SPY benchmark",
    xaxis_title="Date",
    yaxis_title="Cumulative Return",
    height=400,
)
custom_figures.append(fig_cum)
custom_sections.append(
    {
        "title": "Strategy Performance",
        "text": f"The strategy achieved a total return of {metrics.total_return * 100:.1f}% "
        f"vs benchmark return of {((1 + spy_returns).prod() - 1) * 100:.1f}%. "
        f"Sharpe ratio: {metrics.sharpe_ratio:.2f}.",
        "figure_index": 0,
    }
)

# %% [markdown]
# 第二节汇总回撤严重程度与恢复情况。

# %%
# 加入回撤图
fig_dd = go.Figure()
fig_dd.add_trace(
    go.Scatter(
        x=dd_series.index,
        y=dd_series * 100,
        fill="tozeroy",
        line=dict(color=COLORS["negative"], width=1),
        name="Drawdown",
    )
)
# 显示文字：策略水下曲线
# 显示文字：日期
# 显示文字：回撤（%）
fig_dd.update_layout(
    title="Strategy underwater curve",
    xaxis_title="Date",
    yaxis_title="Drawdown (%)",
    height=350,
)
custom_figures.append(fig_dd)
custom_sections.append(
    {
        "title": "Risk Analysis",
        "text": f"Maximum drawdown reached {metrics.max_drawdown * 100:.1f}%. "
        f"The strategy has a Calmar ratio of {metrics.calmar_ratio:.2f}.",
        "figure_index": 1,
    }
)

# %% [markdown]
# 将组合后的图形和叙述导出为独立的 HTML 报告。

# %%
# 生成自定义报告
report_path = OUTPUT_DIR / "custom_strategy_report.html"
combine_figures_to_html(
    figures=custom_figures,
    title="Strategy Performance Report",
    sections=custom_sections,
    output_file=report_path,
    theme="default",
    include_toc=True,
)
# 显示文字：自定义报告已保存至：`{report_path.name}`
print(f"Custom report saved to: {report_path.name}")

# %% [markdown] tags=["results"]
# <a id="what-this-run-produced"></a>
#
# ### 本次运行得出了什么
#
# 本笔记本分析的是 ETF 案例中当前按验证期夏普比率排名第一的资产配置回测。第 1 节列出其哈希值、配置器、成本模型和执行约定。本笔记本的每个数值都根据这一份回测结果计算。第 11 节的汇总表列出了全部指标，其中有三组值得对照阅读：将年化收益率与取得该收益时的年化波动率对照；将最大回撤与用年化收益率除以最大回撤所得的卡玛比率对照；将阿尔法与贝塔、跟踪误差对照，后两者分别说明策略在取得这一阿尔法时承担了多大的市场敞口、主动偏离基准的程度有多大。
#
# 第 4 节的滚动图展示了汇总指标掩盖的变化。如果按 252 个交易日和 21 个交易日计算的滚动夏普比率长时间出现分歧，汇总值就是对两种不同市场状态取平均，无法用来描述单一过程。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **单个比率无法描述收益路径。** 夏普比率用收益率除以总波动率，既不反映跌幅有多深，也不反映回撤持续了多久，还会把意外上涨也计作代价。应同时报告最大回撤和索提诺比率，因为这些指标各有盲区。
# 2. **滚动指标揭示业绩对市场状态的依赖。** 即使总体夏普比率为正，滚动夏普比率仍可能长时间为负。对于投资期限有限的投资者，这是一个重要警示。
# 3. **与基准比较有助于区分阿尔法与贝塔。** 应结合起来解读阿尔法、贝塔、跟踪误差和信息比率。上涨捕获率与下跌捕获率能揭示总体阿尔法未能体现的非对称敞口。
# 4. **压力期分析检验稳健性。** 最大回撤和事件分析图将总体业绩评分落实到投资者关心的问题上：损失发生在什么时候，之后又是如何恢复的？
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - **一个策略、一个基准、一段样本。** 这里的每个数值都来自同一段历史上的一次回测，且均未附置信区间。尤其是夏普比率，其估计标准误接近 1/sqrt(years)。如果两个策略在短短几年间的夏普比率只相差零点几，这些证据还不足以区分二者的表现。
# - **策略是按验证期夏普比率选出的。** 给一组候选策略排序，再报告第一名的统计表现，会高估其表现，因为排序过程本身也利用了这类统计量中的噪声。本笔记本诊断的是已选中的回测结果，无法无偏地估计该策略今后的收益。
# - **压力期由人工指定。** 第 9 节的五个窗口之所以入选，是因为它们对应已知事件，因此选择带有回顾性。这些窗口展示了策略在相应事件中的表现，无法据此确定策略在压力环境下的一般表现。
# - **VaR 和 CVaR 都是经验分位数。**（译注：原文将二者统称为经验分位数。严格来说，VaR 是损失的分位数，CVaR 衡量相应尾部的平均损失。）两项指标都直接取自样本自身的分布，因此，每百个交易日约出现一次的尾部损失水平仅有几十个观测值作为依据，两者都无法外推至超过历史最差单日损失的情形。
# - **无风险利率设为零。** 因此，需要扣除无风险利率的比率以零收益为参照。凡是持有现金能获得正收益的时期，这样算出的比率都会偏高。
#
# **后续内容**：第 17 至 19 章将使用这些指标评估资产配置方法、交易成本的影响和风险控制措施。
#
# **教材**：第 17.3 节讨论完整的评估框架。
