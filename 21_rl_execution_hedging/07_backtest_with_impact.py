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
# <a id="market-impact-and-liquidity-in-backtests"></a>
#
# # 回测中的市场冲击与流动性
#
# **第 21 章：用强化学习执行交易与对冲风险**
#
# <a id="purpose"></a>
#
# ## 目的
#
# 每笔交易只扣固定几个基点的回测，实际上是按价差收费，却把它当作全部交易成本。真实订单的更大一部分成本来自订单本身推动价格。关键不在于订单有多少美元，而在于它相对于可以消化它的市场成交量有多大。同一笔订单对于某只股票只是个零头，对于另一只却相当于一整天的成交量。
#
# 本笔记本通过实验衡量这一差异。资金规模和动量策略保持相同，从不同流动性档位选择五只股票，在它们的真实日行情上采用四种不同强度的平方根冲击模型。随后将同一实验扩展到从整个标的池抽取的两组股票，观察有多少原本盈利的回测会因计入冲击而变为亏损。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
#
# - 计算个股的订单参与率，即订单规模占日成交量的比例，并解释为何决定订单成本的是这一比例，而非单看美元金额。
# - 在回测中应用平方根冲击规律，指出为避免使用未来信息，哪些输入必须在评估期之前估计。
# - 仅以形成期内已有的证据选取实验标的，如实报告哪些标的后来因数据不足而不能使用，同时避免这一事后结果反过来影响选样。
# - 分别对高流动性和交投清淡两组股票，测量在施加贴近实际的冲击成本后，策略纸面收益还能剩下多少。
#
# <a id="book-reference"></a>
#
# ## 书中位置
#
# 第 21.4 节，*应用一：最优交易执行*；第 21.8 节，*从模拟到现实的差距*。
#
# <a id="prerequisites"></a>
#
# ## 预备条件
#
# - `02_optimal_execution_ppo` 介绍实施差额及执行计划试图控制的冲击模型。
# - 美国股票日线行情，通过 `data.load_us_equities` 读取。
# - `ml4t.backtest` 提供回测引擎、经纪模块和冲击模型。

# %%
# 中文说明
# 回测中的市场冲击与流动性：同一笔订单如何在不同流动性水平下以不同程度侵蚀收益。
"""Market Impact and Liquidity in Backtests - how the same order erodes returns differently across the liquidity spectrum."""

import warnings
from datetime import datetime
from typing import Any

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display
from ml4t.backtest import BacktestConfig, DataFeed, Engine, ExecutionMode, Strategy
from ml4t.backtest.broker import Broker
from ml4t.backtest.execution.impact import NoImpact, SquareRootImpact
from plotly.subplots import make_subplots

import utils  # noqa: F401  - sets the Plotly renderer so figures carry a static PNG
from data import load_us_equities
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# polars 自己的弃用机制在这里重复发出 FutureWarning，与本次运行无关。收敛、溢出和无效值警告仍会显示，因为它们指出可能影响结果的情况。
warnings.filterwarnings("ignore", category=FutureWarning, module="polars")

# %% tags=["parameters"]
START_DATE = "2010-01-01"
END_DATE = "2016-12-31"
FORMATION_END_DATE = "2012-12-31"  # 选样或校准允许读取数据的最后一天
EVALUATION_START_DATE = "2013-01-01"  # 所有报告回测的第一天
LOOKBACK = 21  # 动量信号使用的交易时段数，约为一个交易月
BOOK_USD = 5_000_000  # 所有标的共用的固定订单美元金额
IMPACT_COEFFICIENTS = [0.0, 0.1, 0.3, 0.6]  # 平方根冲击模型的强度档位
GROSS_MIN = 0.3  # 股票进入标的池必须超过的形成期毛收益门槛
COHORT_SAMPLE = 60  # 每个流动性组抽取的股票数
MIN_FORMATION_OBS = 700  # 每只股票在形成窗口内至少应具有的交易时段数
LIQUID_MAX_PARTICIPATION = 0.10  # 订单低于日成交量的这一比例时归入高流动性组
THIN_MIN_PARTICIPATION = 1.0  # 订单高于日成交量的这一比例时归入交投清淡组
SEED = 42

# %%
set_global_seeds(SEED)
rng = np.random.default_rng(SEED)

# %% [markdown]
# <a id="what-the-settings-decide"></a>
#
# ### 这些设置决定什么
#
# 刻意固定 `BOOK_USD`。如果根据不同股票分别调整订单规模，就消除了所要测量的效应：本例恰恰要说明，同一笔订单在规模不变时，发往不同标的意味着不同的交易难度。
#
# 两个日期完成另一半工作。决定哪些标的进入实验的全部信息，以及冲击模型校准所需的一切，都取自截至 `FORMATION_END_DATE` 的行情。全部报告结果都来自 `EVALUATION_START_DATE` 当日及之后的行情。若不这样分开，某只股票能入选，便可能部分取决于即将用于给它评分的收益。

# %%
display(
    Markdown(f"""
- **Order**: {BOOK_USD:,.0f} USD, the same in every name.
- **Strategy**: long while {LOOKBACK}-session momentum is positive, flat otherwise.
- **Formation window**: {START_DATE} to {FORMATION_END_DATE}, used for selection and for
  each name's liquidity and volatility. A name needs {MIN_FORMATION_OBS} sessions in it.
- **Evaluation window**: {EVALUATION_START_DATE} to {END_DATE}. Every reported return comes
  from here.
- **Impact strengths**: coefficients {", ".join(f"{c:g}" for c in IMPACT_COEFFICIENTS)}, where
  zero switches the impact model off and each larger value is a stronger square-root
  charge. Commission and slippage are charged at every level, including zero, so the
  zero-impact run is a backtest with ordinary trading costs and no impact rather than a
  costless one.
- **Cohorts**: {COHORT_SAMPLE} names drawn from those whose order is under
  {LIQUID_MAX_PARTICIPATION:.0%} of daily volume, and {COHORT_SAMPLE} from those whose order
  is over {THIN_MIN_PARTICIPATION:.0%} of it.
""")
)

# %% [markdown]
# <a id="load-real-us-equity-data"></a>
#
# ## 加载真实美国股票数据
#
# 加载广泛美国股票池的日行情，使用经过拆股和股息**复权**的 OHLCV（开、高、低、收和成交量）序列，以免公司行动在动量信号中制造人为跳变。美元成交额（价格 $\times$ 成交量）不因拆股改变，全文以它作为流动性指标。


# %%
def load_adjusted_equities(start: str, end: str) -> pl.DataFrame:
    # 中文说明
    # 加载美国股票日线，并以标准列名返回复权 OHLCV。
    """Load daily US equities and return adjusted OHLCV under canonical column names."""
    raw = load_us_equities(start_date=start, end_date=end).sort(["symbol", "timestamp"])
    return raw.select(
        "symbol",
        "timestamp",
        pl.col("adj_open").alias("open"),
        pl.col("adj_high").alias("high"),
        pl.col("adj_low").alias("low"),
        pl.col("adj_close").alias("close"),
        pl.col("adj_volume").alias("volume"),
    ).drop_nulls()


# %%
prices = load_adjusted_equities(START_DATE, END_DATE)
formation_prices = prices.filter(pl.col("timestamp") <= pl.lit(FORMATION_END_DATE).str.to_date())
evaluation_prices = prices.filter(
    pl.col("timestamp") >= pl.lit(EVALUATION_START_DATE).str.to_date()
)
assert formation_prices["timestamp"].max() < evaluation_prices["timestamp"].min()
# 显示文字：已加载 `{prices['symbol'].n_unique():,}` 个标的的 `{prices.height:,}` 根日行情柱（`{prices['timestamp'].min()}` 至 `{prices['timestamp'].max()}`）
print(
    f"Loaded {prices.height:,} daily bars for {prices['symbol'].n_unique():,} symbols "
    f"({prices['timestamp'].min()} to {prices['timestamp'].max()})"
)

# %% [markdown]
# <a id="measure-liquidity-ex-ante"></a>
#
# ## 事前测量流动性
#
# 为避免选股与冲击校准中的前视偏差，仅使用截至 `FORMATION_END_DATE` 的数据估计每只股票的流动性和波动率。纳入报告的回测从 `EVALUATION_START_DATE` 开始。


# %%
def formation_statistics(prices: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 仅用形成窗口估计流动性和波动率。
    """Liquidity and volatility estimated only from the formation window."""
    return (
        prices.with_columns(
            (pl.col("close") * pl.col("volume")).alias("dollar_volume"),
            pl.col("close").pct_change().over("symbol").alias("daily_return"),
        )
        .group_by("symbol")
        .agg(
            pl.col("dollar_volume").median().alias("adv_usd"),
            pl.col("daily_return").std().alias("ex_ante_volatility"),
            pl.len().alias("formation_obs"),
        )
        .filter(pl.col("formation_obs") >= MIN_FORMATION_OBS)
    )


# %%
formation_stats = formation_statistics(formation_prices)
liquidity = formation_stats
traded = liquidity.filter(pl.col("adv_usd") > 0)
# 显示文字：形成窗口覆盖完整的标的数：`{liquidity.height:,}`
print(f"Symbols with a full formation window: {liquidity.height:,}")
# 显示文字：各标的日成交额中位数的范围为 `{traded['adv_usd'].min():,.0f}` 至 `{traded['adv_usd'].max():,.0f}` 美元
print(
    f"Median daily dollar volume runs from ${traded['adv_usd'].min():,.0f} to "
    f"${traded['adv_usd'].max():,.0f}"
)
# 显示文字：其中有 `{liquidity.height - traded.height}` 个标的在形成期内实际有成交的天数不足一半，因此日成交额中位数为零
print(
    f"{liquidity.height - traded.height} of them trade on fewer than half their formation "
    "days, so their median dollar volume is zero"
)

# %% [markdown]
# <a id="scope-to-a-strategy-that-works-on-paper"></a>
#
# ## 将样本限定为纸面上有效的策略标的
#
# 这个示例要观察冲击会怎样影响在评估期开始前看起来盈利的策略。因此先用形成期数据筛选，再仅用后续观测衡量收益侵蚀。候选筛选不会使用任何评估期结果。


# %%
def gross_momentum_return(prices: pl.DataFrame, lookback: int) -> pl.DataFrame:
    # 中文说明
    # 向量化计算各标的“动量为正时做多”信号的毛收益。
    """Vectorized gross return of a long-when-positive-momentum signal, per symbol."""
    scored = prices.with_columns(
        pl.col("close").pct_change().over("symbol").alias("ret"),
        (pl.col("close") / pl.col("close").shift(lookback).over("symbol") - 1).alias("momentum"),
    ).with_columns(
        (
            pl.when(pl.col("momentum") > 0).then(1.0).otherwise(0.0).shift(1).over("symbol")
            * pl.col("ret")
        ).alias("strategy_ret")
    )
    return scored.group_by("symbol").agg(
        ((1 + pl.col("strategy_ret").fill_null(0)).product() - 1).alias("gross_return"),
        pl.col("ret").count().alias("n_obs"),
    )


# %%
formation_gross = gross_momentum_return(formation_prices, LOOKBACK).filter(
    pl.col("n_obs") >= MIN_FORMATION_OBS
)
evaluation_coverage = evaluation_prices.group_by("symbol").agg(pl.len().alias("evaluation_obs"))
pool = (
    formation_gross.filter(pl.col("gross_return") > GROSS_MIN)
    .join(formation_stats, on="symbol")
    .sort("adv_usd")
)
coverage_audit = (
    pool.select("symbol")
    .join(evaluation_coverage, on="symbol", how="left")
    .with_columns(pl.col("evaluation_obs").fill_null(0))
)
evaluable_names = coverage_audit.filter(pl.col("evaluation_obs") >= LOOKBACK + 2).height
# 显示文字：依据形成期数据选出的毛收益为正的标的数：`{pool.height:,}`
print(f"Gross-profitable names selected from formation data: {pool.height:,}")
# 显示文字：后续评估数据的可用性：`{evaluable_names:,}`/`{pool.height:,}` 个标的至少有 `{LOOKBACK + 2}` 个观测，该条件不改变选样
print(
    f"Later evaluation availability: {evaluable_names:,}/{pool.height:,} have at least "
    f"{LOOKBACK + 2} observations; availability does not alter selection"
)

# %% [markdown]
# <a id="select-a-representative-liquidity-spectrum"></a>
#
# ## 选取覆盖不同流动性水平的代表性标的
#
# 从毛收益为正的标的池中，按事前美元成交额的百分位数分为五个流动性档，每档选一只代表股票。档内选择毛收益处于**中位数**的股票，从而让典型成员代表该档，避免只挑最好看的个例。


# %%
def select_spectrum(pool: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 在按事前流动性百分位分成的五个组中，各选取毛收益位于中位数的标的。
    """Pick the median-gross name in each of five ex-ante liquidity percentile buckets."""
    tiers = [("mega", 0.99), ("large", 0.90), ("mid", 0.65), ("small", 0.30), ("micro", 0.08)]
    adv = pool["adv_usd"]
    rows = []
    for label, q in tiers:
        lo, hi = adv.quantile(max(0.0, q - 0.04)), adv.quantile(min(1.0, q + 0.04))
        bucket = pool.filter((pl.col("adv_usd") >= lo) & (pl.col("adv_usd") <= hi)).sort(
            "gross_return"
        )
        if bucket.height:
            pick = bucket[bucket.height // 2]
            rows.append(
                {
                    "tier": label,
                    "symbol": pick["symbol"][0],
                    "adv_usd": pick["adv_usd"][0],
                    "ex_ante_volatility": pick["ex_ante_volatility"][0],
                }
            )
    return pl.DataFrame(rows)


# %%
spectrum = select_spectrum(pool)
assert spectrum.height == 5, (
    f"select_spectrum produced {spectrum.height} tiers; expected 5 "
    "(mega/large/mid/small/micro) - a degenerate pool would silently drop a row."
)
spectrum = (
    spectrum.join(evaluation_coverage, on="symbol", how="left")
    .with_columns(
        pl.col("evaluation_obs").fill_null(0),
        (BOOK_USD / pl.col("adv_usd")).alias("order_participation"),
    )
    .sort("order_participation")
)
assert (spectrum["evaluation_obs"] >= LOOKBACK + 2).all(), (
    "A formation-selected spectrum name lacks enough later observations for evaluation"
)
spectrum

# %% [markdown]
# <a id="the-square-root-impact-model"></a>
#
# ## 平方根市场冲击模型
#
# 订单的暂时性价格冲击服从 Almgren–Chriss 平方根规律，与参与率的平方根成正比。这里的参与率是订单数量相对于日均成交量的比例：
#
# $$\text{impact} = c \cdot \sigma \cdot \sqrt{\frac{q}{\text{ADV}}} \cdot p$$
#
# 其中 $c$ 为冲击系数，$\sigma$ 为日波动率，$q$ 为订单数量，$\text{ADV}$ 为该行情柱采用的市场成交量，$p$ 为价格。冲击随参与率增加而变大，因此同一美元金额的订单，在交投清淡股票上的成本远高于在流动性强的股票上。

# %% [markdown]
# <a id="define-the-momentum-strategy"></a>
#
# ## 定义动量策略
#
# 这是一个纯多头动量策略：当过去 `LOOKBACK` 个交易日的动量为正时全仓持有该股，否则持有现金。每只股票都应用同一策略和同样的资金规模。不同档位的差异在于股票的流动性以及形成期波动率，冲击模型既使用各股事前的 $\sigma$，也使用其日均成交量。


# %%
class MomentumStrategy(Strategy):
    # 中文说明
    # 纯多头动量：LOOKBACK 日动量为正时全仓持有，否则空仓。
    """Long-only momentum: fully invested when LOOKBACK-day momentum is positive, else flat."""

    def __init__(self, symbol: str, lookback: int = 21, min_trade_notional: float = 1_000.0):
        self.symbol = symbol
        self.lookback = lookback
        self.min_trade_notional = min_trade_notional
        self.price_history: list[float] = []

    def on_start(self, broker: Any) -> None:
        self.price_history = []

    def on_data(self, timestamp: datetime, data: dict, context: dict, broker: Any) -> None:
        if self.symbol not in data:
            return

        price = data[self.symbol]["close"]
        self.price_history.append(price)
        if len(self.price_history) < self.lookback + 1:
            return

        momentum = (self.price_history[-1] / self.price_history[-self.lookback - 1]) - 1

        current_pos = broker.get_position(self.symbol)
        current_qty = current_pos.quantity if current_pos else 0
        account_value = broker.get_account_value()
        target_qty = (account_value / price) if (price > 0 and momentum > 0) else 0

        order_qty = target_qty - current_qty
        if abs(order_qty) * price > self.min_trade_notional:
            broker.submit_order(self.symbol, order_qty)


# %% [markdown]
# <a id="single-stock-backtest-runner"></a>
#
# ## 单只股票的回测运行函数
#
# 针对给定冲击模型，在一只股票上运行该动量策略。平方根模型采用在评估期开始前已固定的波动率。


# %%
def run_backtest(
    stock_data: pl.DataFrame,
    symbol: str,
    impact_coef: float,
    book_usd: float,
    ex_ante_volatility: float,
) -> float:
    # 中文说明
    # 在一只股票上按指定平方根冲击系数运行该动量策略的回测。
    """Run the momentum backtest on one stock under a square-root impact coefficient."""
    impact_model = (
        NoImpact()
        if impact_coef == 0
        else SquareRootImpact(coefficient=impact_coef, volatility=ex_ante_volatility)
    )

    feed = DataFeed(prices_df=stock_data)
    engine_config = BacktestConfig(
        initial_cash=book_usd,
        commission_rate=0.001,  # 10 个基点
        slippage_rate=0.0005,  # 5 个基点
        execution_mode=ExecutionMode.NEXT_BAR,
    )
    engine = Engine(feed=feed, strategy=MomentumStrategy(symbol, LOOKBACK), config=engine_config)
    engine.broker = Broker.from_config(engine_config, market_impact_model=impact_model)
    return float(engine.run().equity.total_return)


# %% [markdown]
# <a id="run-the-spectrum-under-each-impact-level"></a>
#
# ## 在各冲击强度下运行全部流动性档位
#
# 对每个流动性档位所选的股票，分别在无冲击、低、中和高冲击下运行策略。如果发生异常，先收集再重新抛出，避免悄悄将失败当作零收益。


# %%
def run_spectrum(prices: pl.DataFrame, spectrum: pl.DataFrame, book_usd: float) -> pl.DataFrame:
    # 中文说明
    # 对不同流动性档位的每一组（股票、冲击系数）组合进行回测。
    """Backtest every (stock, impact-coefficient) pair in the liquidity spectrum."""
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    for tier_row in spectrum.iter_rows(named=True):
        symbol = tier_row["symbol"]
        stock_data = prices.filter(pl.col("symbol") == symbol).sort("timestamp")
        for impact_coef in IMPACT_COEFFICIENTS:
            try:
                ret = run_backtest(
                    stock_data,
                    symbol,
                    impact_coef,
                    book_usd,
                    tier_row["ex_ante_volatility"],
                )
            except Exception as exc:  # noqa: BLE001 - collected and re-raised below
                errors.append(f"{symbol} (coef {impact_coef}): {exc}")
                continue
            rows.append(
                {
                    "tier": tier_row["tier"],
                    "symbol": symbol,
                    "adv_usd": tier_row["adv_usd"],
                    "order_participation": book_usd / tier_row["adv_usd"],
                    "ex_ante_volatility": tier_row["ex_ante_volatility"],
                    "impact_coef": impact_coef,
                    "total_return": ret,
                }
            )
    if errors:
        raise RuntimeError("Spectrum backtest failed:\n" + "\n".join(errors))
    return pl.DataFrame(rows)


# %%
spectrum_results = run_spectrum(evaluation_prices, spectrum, BOOK_USD)
spectrum_results

# %% [markdown]
# <a id="returns-and-erosion-across-the-spectrum"></a>
#
# ## 不同流动性档位的收益与侵蚀程度
#
# 将各档结果透视为按档位和冲击强度排列的净收益，并计算最强冲击假设下的收益侵蚀，即无冲击收益减去高冲击收益。两次运行间只改变冲击模型，因此侵蚀部分完全来自市场冲击成本。


# %%
def spectrum_summary(spectrum_results: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 按流动性档位和冲击水平列示净收益，以及相对无冲击基准的高冲击收益侵蚀。
    """Net return by tier and impact level, plus high-impact erosion vs the no-impact baseline."""
    max_coef = max(IMPACT_COEFFICIENTS)
    wide = spectrum_results.pivot(
        values="total_return", index=["tier", "symbol", "order_participation"], on="impact_coef"
    ).sort("order_participation")
    return wide.with_columns((pl.col("0.0") - pl.col(str(max_coef))).alias("erosion_high"))


# %%
summary = spectrum_summary(spectrum_results)
summary

# %% [markdown]
# <a id="how-often-is-impact-the-difference-between-a-profit-and-a-loss"></a>
#
# ## 有多少时候，计入冲击就足以使盈利变为亏损？
#
# 五只股票只是示例，它们意在说明的问题涉及整个标的池。因此从形成期标的池中再抽取两组执行同一实验：一组中订单仅占日成交量很小一部分，另一组中订单超过整天的成交量。每只股票运行两次，一次关闭冲击，一次使用最大冲击系数。逐只检查：未计冲击时盈利，计入冲击后还能否盈利？两次运行支付相同的佣金和滑点。


# %%
def flip_rate(
    prices: pl.DataFrame, candidates: pl.DataFrame, book_usd: float, n_sample: int
) -> dict:
    # 中文说明
    # 仅按形成期数据抽样后，统计盈利转亏的情况，并报告后续数据流失。
    """Winner flips after formation-only sampling, with later data attrition reported."""
    take = min(n_sample, candidates.height)
    idx = sorted(rng.choice(candidates.height, size=take, replace=False).tolist())
    sample = candidates[idx]
    flips, n_valid, n_evaluable = 0, 0, 0
    returns: list[dict[str, Any]] = []
    high_coef = max(IMPACT_COEFFICIENTS)
    for row in sample.iter_rows(named=True):
        stock_data = prices.filter(pl.col("symbol") == row["symbol"]).sort("timestamp")
        if stock_data.height < LOOKBACK + 2:
            continue
        n_evaluable += 1
        no_impact = run_backtest(
            stock_data,
            row["symbol"],
            0.0,
            book_usd,
            row["ex_ante_volatility"],
        )
        high_impact = run_backtest(
            stock_data,
            row["symbol"],
            high_coef,
            book_usd,
            row["ex_ante_volatility"],
        )
        returns.append(
            {"symbol": row["symbol"], "no_impact": no_impact, "high_impact": high_impact}
        )
        if no_impact > 0:
            n_valid += 1
            flips += int(high_impact < 0)
    return {
        "sampled": take,
        "evaluable": n_evaluable,
        "attrition": take - n_evaluable,
        "n": n_valid,
        "flips": flips,
        "flip_rate": flips / n_valid if n_valid else float("nan"),
        "returns": pl.DataFrame(returns),
    }


# %%
pool_part = pool.with_columns((BOOK_USD / pl.col("adv_usd")).alias("order_participation"))
liquid_group = pool_part.filter(pl.col("order_participation") < LIQUID_MAX_PARTICIPATION)
thin_group = pool_part.filter(pl.col("order_participation") > THIN_MIN_PARTICIPATION)
assert not liquid_group.is_empty(), "liquid_group is empty after participation filter"
assert not thin_group.is_empty(), "thin_group is empty after participation filter"

liquid_flip = flip_rate(evaluation_prices, liquid_group, BOOK_USD, COHORT_SAMPLE)
thin_flip = flip_rate(evaluation_prices, thin_group, BOOK_USD, COHORT_SAMPLE)
# 显示文字：| 分组 | 抽样数 | 未计冲击时盈利 | 计入冲击后转负 | 转负占比 |
# |---|---|---|---|---|
# | 订单小于日成交量的 `{LIQUID_MAX_PARTICIPATION:.0%}` | `{liquid_flip['sampled']}` | `{liquid_flip['n']}` | `{liquid_flip['flips']}` | `{liquid_flip['flip_rate']:.0%}` |
# | 订单大于日成交量的 `{THIN_MIN_PARTICIPATION:.0%}` | `{thin_flip['sampled']}` | `{thin_flip['n']}` | `{thin_flip['flips']}` | `{thin_flip['flip_rate']:.0%}` |
#
# `{EVALUATION_START_DATE}` 之后因数据不足被剔除的股票：高流动性组 `{liquid_flip['sampled']}` 只中有 `{liquid_flip['attrition']}` 只，交投清淡组 `{thin_flip['sampled']}` 只中有 `{thin_flip['attrition']}` 只。样本流失在选样后单独报告，不反过来改变选样。
display(
    Markdown(f"""
| Cohort | Sampled | Profitable without impact | Turned negative under impact | Share |
|---|---|---|---|---|
| Order under {LIQUID_MAX_PARTICIPATION:.0%} of daily volume | {liquid_flip["sampled"]} | {liquid_flip["n"]} | {liquid_flip["flips"]} | {liquid_flip["flip_rate"]:.0%} |
| Order over {THIN_MIN_PARTICIPATION:.0%} of daily volume | {thin_flip["sampled"]} | {thin_flip["n"]} | {thin_flip["flips"]} | {thin_flip["flip_rate"]:.0%} |

Names dropped for having too little data after {EVALUATION_START_DATE}:
{liquid_flip["attrition"]} of {liquid_flip["sampled"]} in the liquid cohort and
{thin_flip["attrition"]} of {thin_flip["sampled"]} in the thin one. That attrition is reported
after selection and does not feed back into it.
""")
)

# %% [markdown]
# <a id="the-whole-shift-not-only-the-sign-changes"></a>
#
# ### 观察整个变化，而不只统计正负号翻转
#
# 只统计正负号的变化，会丢掉冲击成本造成的大部分影响。下图每个点代表一只抽中股票，横轴为关闭冲击模型时的收益，纵轴为采用最强冲击时的收益。两个轴都已包含佣金与滑点，因此点低于对角线的纵向距离纯粹来自市场冲击。落在对角线上的股票未受冲击收费影响；右下象限则是从盈利变成亏损的股票。

# %%
fig = go.Figure()
for label, result, color in [
    (f"Order under {LIQUID_MAX_PARTICIPATION:.0%} of daily volume", liquid_flip, COLORS["blue"]),
    (f"Order over {THIN_MIN_PARTICIPATION:.0%} of daily volume", thin_flip, COLORS["copper"]),
]:
    fig.add_trace(
        go.Scatter(
            x=(result["returns"]["no_impact"] * 100).to_list(),
            y=(result["returns"]["high_impact"] * 100).to_list(),
            mode="markers",
            name=label,
            marker=dict(color=color, size=7, opacity=0.75),
        )
    )
axis_span = [-100, 200]
fig.add_trace(
    go.Scatter(
        x=axis_span,
        y=axis_span,
        mode="lines",
        line=dict(color=COLORS["neutral"], width=1, dash="dash"),
        name="no cost",
        hoverinfo="skip",
    )
)
fig.add_hline(y=0, line=dict(color=COLORS["neutral"], width=1, dash="dot"))
fig.add_vline(x=0, line=dict(color=COLORS["neutral"], width=1, dash="dot"))
# 显示文字：计入与未计冲击成本的收益，每个点代表一只抽中股票
# 显示文字：无冲击时的总收益率（%）
# 显示文字：最强冲击收费时的总收益率（%）
fig.update_layout(
    title="Return with and without the impact charge, one point per sampled name",
    xaxis_title="Total return without impact (%)",
    yaxis_title="Total return under the strongest impact charge (%)",
    height=520,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
# 显示文字：散点图中每个点代表一只抽中股票，横轴为关闭冲击模型时的总收益，纵轴为最强冲击收费下的总收益，颜色区分流动性组别。对角虚线对应零冲击成本，两条点线分别标出两个坐标轴的零点。
show_plotly_with_alt(
    fig,
    "A scatter of one point per sampled name, its total return with the impact model switched off on the horizontal axis against its return under the strongest impact charge on the vertical, coloured by liquidity cohort. A dashed diagonal marks a charge of zero, and dotted lines mark zero on each axis.",
)

# %% [markdown]
# <a id="visualize-impact-across-the-liquidity-spectrum"></a>
#
# ## 图示不同流动性档位的市场冲击

# %% [markdown]
# <a id="net-return-vs-liquidity"></a>
#
# ### 净收益与流动性
#
# 左图用对数刻度的订单参与率作横轴，展示各股净收益，每条线代表一种冲击强度。右图对照参与率显示高冲击造成的收益侵蚀。横截面结果不必单调，因为即使共用同一冲击模型，每只股票的交易路径和换手也不同。


# %%
IMPACT_STYLES = {
    0.0: dict(color=COLORS["blue"], dash="solid", symbol="circle", name="No Impact"),
    0.1: dict(color=COLORS["slate"], dash="dash", symbol="square", name="Low Impact"),
    0.3: dict(color=COLORS["amber"], dash="dot", symbol="diamond", name="Medium Impact"),
    0.6: dict(color=COLORS["negative"], dash="dashdot", symbol="x", name="High Impact"),
}


# %%
def add_impact_return_traces(fig: go.Figure, spectrum_results: pl.DataFrame) -> None:
    # 中文说明
    # 按参与率排序，添加净收益曲线。
    """Add net-return traces ordered by participation rate."""
    for impact_coef in sorted(spectrum_results["impact_coef"].unique().to_list()):
        subset = spectrum_results.filter(pl.col("impact_coef") == impact_coef).sort(
            "order_participation"
        )
        style = IMPACT_STYLES[impact_coef]
        fig.add_trace(
            go.Scatter(
                x=(subset["order_participation"] * 100).to_list(),
                y=(subset["total_return"] * 100).to_list(),
                mode="lines+markers",
                name=style["name"],
                line=dict(color=style["color"], dash=style["dash"], width=2),
                marker=dict(color=style["color"], symbol=style["symbol"], size=8),
                hovertemplate="Order: %{x:.1f}% of ADV<br>Net return: %{y:.1f}%",
            ),
            row=1,
            col=1,
        )


# %%
def add_erosion_trace(fig: go.Figure, summary: pl.DataFrame) -> None:
    # 中文说明
    # 在右图添加高冲击导致的收益侵蚀曲线。
    """Add the high-impact erosion trace to the right panel."""
    fig.add_trace(
        go.Scatter(
            x=(summary["order_participation"] * 100).to_list(),
            y=(summary["erosion_high"] * 100).to_list(),
            mode="lines+markers",
            line=dict(color=COLORS["negative"], width=2),
            marker=dict(color=COLORS["negative"], symbol="circle", size=8),
            showlegend=False,
            hovertemplate="Order: %{x:.1f}% of ADV<br>Erosion: %{y:.1f} pp",
        ),
        row=1,
        col=2,
    )


# %% [markdown]
# 两个横轴均采用对数刻度。五只股票依据日成交量的百分位选择，参与率相差几个数量级，使用线性横轴会让流动性强的一端挤在原点附近。


# %%
def plot_impact_spectrum(spectrum_results: pl.DataFrame, summary: pl.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Net Return vs Order Participation",
            "Impact Erosion vs Order Participation",
        ),
        horizontal_spacing=0.13,
    )
    add_impact_return_traces(fig, spectrum_results)
    add_erosion_trace(fig, summary)
    # 显示文字：订单占日成交量的比例（%，对数刻度）
    fig.update_xaxes(title_text="Order as % of Daily Volume (log)", type="log", row=1, col=1)
    fig.update_xaxes(title_text="Order as % of Daily Volume (log)", type="log", row=1, col=2)
    # 显示文字：净总收益率（%）
    fig.update_yaxes(title_text="Net Total Return (%)", row=1, col=1)
    # 显示文字：高冲击造成的收益侵蚀（个百分点）
    fig.update_yaxes(title_text="High-Impact Erosion (pp)", row=1, col=2)
    fig.add_hline(
        y=0,
        line=dict(color=COLORS["neutral"], width=1, dash="dot"),
        row=1,
        col=1,
    )
    # 显示文字：净收益与冲击侵蚀如何随订单参与率变化
    fig.update_layout(
        title="Net return and impact erosion against order participation",
        height=420,
        width=1000,
    )
    return fig


# %%
fig = plot_impact_spectrum(spectrum_results, summary)
# 显示文字：两幅图均以对数刻度的订单参与率为横轴。左图展示所选五只股票的净总收益率，每条线对应一个冲击系数，点线标出零收益。右图展示相同五只股票在最高冲击系数下的收益侵蚀。
show_plotly_with_alt(
    fig,
    "Two panels against order participation on a logarithmic axis. Left: net total return for each of the five selected names, one line per impact coefficient, with a dotted line at zero return. Right: the return erosion at the strongest impact coefficient for the same five names.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾

# %%
most_liquid = summary.sort("order_participation").row(0, named=True)
thinnest = summary.sort("order_participation").row(-1, named=True)
high_coefficient = str(max(IMPACT_COEFFICIENTS))

display(
    Markdown(f"""
**A dollar order has no size until you say what it is trading.** The same
{BOOK_USD:,.0f} USD order is {most_liquid["order_participation"]:.1%} of a day's volume in
`{most_liquid["symbol"]}` and {thinnest["order_participation"]:.0%} of it in
`{thinnest["symbol"]}`. Run through the same strategy over the same period, the strongest
impact charge takes {most_liquid["erosion_high"] * 100:.1f} percentage points off the first
name's total return and {thinnest["erosion_high"] * 100:.1f} off the second. The strategy and
the order are identical; what differs is the volume available to absorb the order, along with
each name's own volatility and price path, which the impact model also reads.

**The charge decides the sign, not only the magnitude.** Of the {liquid_flip["n"]}
liquid-cohort names profitable with the impact model switched off, {liquid_flip["flips"]} are
unprofitable with it on ({liquid_flip["flip_rate"]:.0%}); of the {thin_flip["n"]} thin-cohort
names, {thin_flip["flips"]} are ({thin_flip["flip_rate"]:.0%}). A backtest that omits impact is
therefore not uniformly optimistic: how much it overstates depends on where the order is sent.
The two cohorts differ in more than participation - volatility, turnover and realised path vary
with them - so this measures the gap between the cohorts as constructed rather than isolating
liquidity as its cause.

**Calibrate the cost model before the period it is applied to.** Each name's liquidity and
volatility, and the screen that put it in the pool at all, come from bars ending
{FORMATION_END_DATE}; every return reported comes from bars starting
{EVALUATION_START_DATE}. Calibrating the impact model on the evaluation window would make the
charge depend on the volume that turned out to be there, which is the one thing a trader
placing the order does not know.

**This is what motivates an execution policy rather than a schedule.** The charge here is
applied to a strategy that trades a whole book in one order because its signal changed. A
policy that spreads the order over the session, and adjusts as the day's volume arrives, is
paying a smaller participation rate for the same position - which is the problem
`02_optimal_execution_ppo` and `04_crypto_execution_rl` take up.

### Known limitations

- The impact model is a square-root law with a coefficient set by hand at four levels, not
  estimated from executions. The comparison across those levels is a sensitivity analysis, and
  none of the four is a claim about what this order would actually have cost.
- The strategy holds one name at a time with the whole book, which is what makes the
  participation rate large enough to see. A diversified book of the same size would spread the
  same dollars over many names and face a different problem.
- Volatility in the impact model is a single formation-window number per name, so the charge
  does not rise in the periods when the market was actually harder to trade.
- The cohorts are drawn once at a fixed seed from names that cleared a formation screen. They
  describe those two groups of {COHORT_SAMPLE} names, not the universe.

**Next**: chapter 22 leaves market microstructure for the text side of the research process,
and builds a retrieval pipeline over filings.
""")
)
