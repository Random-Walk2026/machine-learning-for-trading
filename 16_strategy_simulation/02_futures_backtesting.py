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
# <a id="futures-backtesting-with-contract-specifications"></a>
#
# # 使用合约规格进行期货回测
#
# **Docker 镜像**：`ml4t`
#
# 本笔记本使用 **ml4t-backtest** 引擎介绍期货特有的回测机制。报告涵盖的所有日期都参与了交易规则的制定，因此这里没有样本外估计。换月处理仅作演示，不能直接用于实盘。
#
# | 比较项目 | 股票 | 期货 |
# |--------|----------|---------|
# | **盈亏公式** | (平仓价 - 开仓价) × 数量 | (平仓价 - 开仓价) × 数量 × **乘数** |
# | **成本** | 成交金额的百分比 | **每份合约的美元费用**（固定） |
# | **交易时段** | 常规交易时间（9:30-4 ET） | **隔夜交易时段**（例如 5 PM CT 开始） |
# | **多空交易** | 卖空需要借入股票 | 无需借券，多空双方均需缴纳保证金 |
# | **头寸规模** | 股数 × 价格 | 合约数 × 价格 × **乘数** |
#
# **学习目标：**
# 1. 定义 `ContractSpec`，理解乘数如何将点数换算为美元金额
# 2. 使用名义价值（价格 × 乘数）正确确定头寸规模
# 3. 实现适合期货的多空动量策略
# 4. 比较按合约计费与按比例计费的成本
# 5. 对涵盖多类资产的组合进行板块归因分析
#
# **本书对应内容：** 第 16 章第 16.2-16.3 节，交易协议与事件驱动验证。
#
# **预备知识：**
# - 第 2 章笔记本 04（[`04_cme_futures_eda`](../02_financial_data_universe/04_cme_futures_eda.ipynb)）：CME 数据结构
# - 第 2 章笔记本 05（[`05_futures_session_aggregation`](../02_financial_data_universe/05_futures_session_aggregation.ipynb)）：交易时段边界（4 PM CT）
# - 第 2 章笔记本 06（[`06_futures_continuous`](../02_financial_data_universe/06_futures_continuous.ipynb)）：连续合约的构建
# - 第 16 章笔记本 01-03：回测基本原理与 ml4t-backtest 基础

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
# 中文说明
# 使用 ml4t-backtest 进行计入合约乘数的期货回测。
"""Futures backtesting with multiplier-aware simulation in ml4t-backtest."""

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl
import yaml
from IPython.display import Markdown, display

# 加载数据
# 从 ml4t-backtest 导入所需组件
from ml4t.backtest import (
    AssetClass,
    BacktestConfig,
    ContractSpec,
    DataFeed,
    Engine,
    ExecutionMode,
    OrderSide,
    Strategy,
)
from ml4t.backtest.config import CommissionType, SlippageType

from data import load_cme_futures
from utils.paths import REPO_ROOT
from utils.style import COLOR_CYCLER, COLORS, show_plotly_with_alt

# %% tags=["parameters"]
# 生产环境默认值；Papermill 在此单元格之后注入覆盖值
START_DATE = "2018-01-01"
END_DATE = "2024-01-01"
INITIAL_CASH = 10_000_000
LOOKBACK = 63  # 动量回看期约为 3 个月
REBALANCE_EVERY = 21  # 约每月调仓一次（按交易日计）
LONG_N = 2  # 做多动量排名前 2 的品种
SHORT_N = 2  # 做空动量排名后 2 的品种
RUN_FULL_UNIVERSE = True


# %%
def format_usd(value: float) -> str:
    # 中文说明
    # 格式化带符号的美元金额，将符号放在货币符号之前。
    """Format signed dollar values with the sign before the currency symbol."""
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.0f}"


# %%
# 六个演示品种，每个板块一个
PRODUCTS = ["ES", "CL", "GC", "ZN", "6E", "ZC"]

# %% [markdown]
# 合约规格采用当前的静态元数据。YAML 中的保证金比例依据 2025-12-31 的价格和 2026-05-16 的 CME 保证金标准快照确定。模拟在整个 2018-2023 年期间沿用这些比例，未对历史上的合约规格或保证金变动作建模。

# %%
SPECS_PATH = REPO_ROOT / "data" / "futures" / "market" / "futures_specs.yaml"


def load_contract_specs_from_yaml(yaml_path: Path) -> dict[str, ContractSpec]:
    # 中文说明
    # 从期货合约规格中加载点值乘数和保证金比例。
    """Load point-value multipliers and margin percentages from the futures specification."""
    with yaml_path.open() as file:
        raw = yaml.safe_load(file)

    specs = {}
    for symbol, info in raw["products"].items():
        initial_margin = info.get("initial_margin_pct")
        maintenance_margin = info.get("maintenance_margin_pct")
        assert (initial_margin is None) == (maintenance_margin is None)
        margin_pct = (initial_margin, maintenance_margin) if initial_margin is not None else None
        specs[symbol] = ContractSpec(
            symbol=symbol,
            asset_class=AssetClass.FUTURE,
            multiplier=info["tick_value"] / info["tick_size"],
            tick_size=info["tick_size"],
            margin_pct=margin_pct,
        )
    return specs


FULL_SPECS = load_contract_specs_from_yaml(SPECS_PATH)
DEMO_SPECS = {product: FULL_SPECS[product] for product in PRODUCTS}

# %% [markdown]
# <a id="1-load-cme-futures-data"></a>
#
# ## 1. 加载 CME 期货数据
#
# 我们通过 `load_cme_futures()` 加载按交易时段对齐的日线。这些日线**以美国中部时间下午 4 点为交易时段边界**，而非以 UTC 午夜为界。将 Databento 小时线按交易时段聚合为日线的方法见第 2 章笔记本 05。

# %%
cme_data = load_cme_futures(products=PRODUCTS, tenors=[0], start_date=START_DATE, end_date=END_DATE)

available_products = sorted(cme_data["product"].unique().to_list())
missing_products = [product for product in PRODUCTS if product not in available_products]
if missing_products:
    # 显示文字：当前数据切片中缺少的品种：`{missing_products}`
    print(f"Unavailable in current data slice: {missing_products}")
PRODUCTS = [product for product in PRODUCTS if product in available_products]
if len(PRODUCTS) < LONG_N + SHORT_N:
    raise ValueError(
        "Need at least LONG_N + SHORT_N products after filtering for available futures data."
    )

# 显示文字：已加载 `{len(cme_data):,}` 条日线，涵盖 `{cme_data['product'].n_unique()}` 个品种
print(f"Loaded {len(cme_data):,} daily bars for {cme_data['product'].n_unique()} products")
# 显示文字：日期范围：`{cme_data['session_date'].min()}` 至 `{cme_data['session_date'].max()}`
print(f"Date range: {cme_data['session_date'].min()} to {cme_data['session_date'].max()}")
print(f"Products: {sorted(cme_data['product'].unique().to_list())}")

# %% [markdown]
# 已加载的交易时段日线示例（前六行）：

# %%
cme_data.head(6)

# %% [markdown]
# <a id="2-contract-specifications---why-multipliers-matter"></a>
#
# ## 2. 合约规格：乘数为何重要
#
# 每份期货合约都有一个**乘数**（点值），用于将价格变动换算为美元盈亏：
#
# $$\text{P\&L} = (\text{exit} - \text{entry}) \times \text{qty} \times \textbf{multiplier}$$
#
# 只要点值不等于一，忽略乘数就会低估或高估美元盈亏。下表根据当前合约规格计算这一影响。

# %%
spec_rows = []
for product in PRODUCTS:
    spec = DEMO_SPECS[product]
    spec_rows.append(
        {
            "product": product,
            "point_value_usd": float(spec.multiplier),
            "tick_size": float(spec.tick_size),
            "initial_margin_pct": float(spec.margin_pct[0]),
            "maintenance_margin_pct": float(spec.margin_pct[1]),
        }
    )
pl.DataFrame(spec_rows)

# %% [markdown]
# 乘数的取值范围及每份合约的大致名义价值：

# %%
notional_rows = []
for product in PRODUCTS:
    spec = DEMO_SPECS[product]
    # 名义价值按当时的实际交易价格计算，不使用经过比例调整的历史价格。
    last_price = cme_data.filter(pl.col("product") == product)["raw_close"][-1]
    notional_rows.append(
        {
            "product": product,
            "multiplier": float(spec.multiplier),
            "last_price": float(last_price),
            "notional_usd": float(last_price * spec.multiplier),
        }
    )
pl.DataFrame(notional_rows)

# %% [markdown]
# **忽略合约乘数造成的盈亏误差。** 假设所有合约的乘数 = 1，重新计算各品种典型价格变动所对应的盈亏。“correct”列给出每份合约的实际美元盈亏。乘数越大，误差越大。

# %%
examples = [
    ("ES", 10.0),  # 标普指数变动 10 点
    ("CL", 0.50),  # 每桶 50 美分
    ("GC", 5.0),  # 每盎司 $5
    ("ZN", 0.5),  # 半个点
    ("6E", 0.0010),  # 10 个外汇点（pip）
    ("ZC", 2.0),  # 每蒲式耳 2 美分
]
error_rows = []
for product, move in examples:
    mult = DEMO_SPECS[product].multiplier
    error_rows.append(
        {
            "product": product,
            "move": move,
            "wrong_pnl_usd": move * 1.0,
            "correct_pnl_usd": move * mult,
            "multiplier": mult,
        }
    )
pl.DataFrame(error_rows)

# %%
# 绘制各品种的乘数，比较其取值范围
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=[DEMO_SPECS[p].symbol for p in PRODUCTS],
        y=[DEMO_SPECS[p].multiplier for p in PRODUCTS],
        text=[f"${DEMO_SPECS[p].multiplier:,.0f}" for p in PRODUCTS],
        textposition="outside",
        marker_color=COLORS["blue"],
    )
)
# 显示文字：各品种的合约乘数（美元/点）
fig.update_layout(
    title="Contract multiplier by product, US dollars per point",
    xaxis_title="Product",
    yaxis_title="Multiplier ($)",
    yaxis_type="log",
    height=400,
)
# 显示文字：柱状图展示各品种的合约乘数，每个品种对应一根柱，柱上标有乘数，美元金额轴采用对数刻度。各合约的乘数由各自的规格决定，品种之间没有统一的设定标准。若使用线性刻度，大部分柱都会贴近基线。图中给出了将任一品种的点数变动换算为美元金额时必须使用的乘数。
show_plotly_with_alt(
    fig,
    (
        "Bar chart of contract multiplier by product, one bar per product, on a logarithmic "
        "dollar axis with each bar labelled by its own multiplier. The axis is logarithmic "
        "because the multipliers are set by each contract's specification rather than by "
        "anything comparable across products, and a linear axis would put most of them on the "
        "baseline. Drawn to establish what has to be applied before a point move in any of "
        "these products can be read as a dollar move."
    ),
)

# %% [markdown]
# <a id="3-prepare-data-for-datafeed"></a>
#
# ## 3. 为 DataFeed 准备数据
#
# ml4t-backtest 的 `DataFeed` 需要以下字段：`timestamp`（Datetime）、`symbol`、
# `open`、`high`、`low`、`close`、`volume`。CME 数据保留标准标识符 `product`，在接入数据馈送时按通用引擎的要求为其设置别名 `symbol`。时间戳标记的是美国中部时间下午 4 点收盘的交易时段，并非午夜的观测时刻。
#
# 本例使用经比例调整的连续开高低收价生成信号并供引擎盯市，用近月合约未经调整的收盘价确定合约数量。这样可以避免合约拼接在动量中造成跳变，但没有显式模拟换月。报告的美元盈亏是根据连续序列得到的研究用近似值，不包含换月订单、换月成本或各具体合约的历史成交记录。

# %%
feed_source = cme_data.with_columns(
    pl.col("session_date").cast(pl.Datetime).alias("timestamp"),
    pl.col("product").alias("symbol"),
)

prices_df = feed_source.select(
    "timestamp",
    "symbol",
    pl.col("adj_open").alias("open"),
    pl.col("adj_high").alias("high"),
    pl.col("adj_low").alias("low"),
    pl.col("adj_close").alias("close"),
    "volume",
).sort(["timestamp", "symbol"])

roll_transitions = (
    cme_data.sort(["product", "session_date"])
    .with_columns(
        (pl.col("cum_ratio") != pl.col("cum_ratio").shift(1).over("product"))
        .fill_null(False)
        .alias("roll_transition")
    )["roll_transition"]
    .sum()
)

# 显示文字：DataFeed 价格数据的形状：`{prices_df.shape}`
print(f"DataFeed prices: {prices_df.shape}")
print(f"Schema: {dict(prices_df.schema)}")
# 显示文字：在演示面板数据中检测到的调整比例变动次数：`{roll_transitions:,}`
print(f"Detected ratio-adjustment transitions in the demo panel: {roll_transitions:,}")

# %% [markdown]
# DataFeed 行情柱示例（首个时间戳，所有资产）：

# %%
first_ts = prices_df["timestamp"][0]
prices_df.filter(pl.col("timestamp") == first_ts)

# %% [markdown]
# <a id="4-momentum-signal"></a>
#
# ## 4. 动量信号
#
# 我们计算每个品种过去 63 个交易时段的收益率。策略按这个信号对各品种进行横截面排名。

# %%
# 计算各品种在回看期内的动量
momentum_df = feed_source.sort(["symbol", "timestamp"]).with_columns(
    (pl.col("adj_close") / pl.col("adj_close").shift(LOOKBACK).over("symbol") - 1).alias("momentum")
)

# 未经调整的收盘价仅用于按名义金额计算当期合约数时的分母。
signals_df = momentum_df.select(["timestamp", "symbol", "raw_close", "momentum"])

valid_count = signals_df.filter(pl.col("momentum").is_not_null()).shape[0]
# 显示文字：信号行数：`{len(signals_df):,}`（其中 `{valid_count:,}` 行具有有效动量值）
print(f"Signal rows: {len(signals_df):,} ({valid_count:,} with valid momentum)")

# %%
# 绘制各品种动量随时间变化的曲线
fig = go.Figure()
for product in PRODUCTS:
    prod_data = momentum_df.filter((pl.col("symbol") == product) & pl.col("momentum").is_not_null())
    fig.add_trace(
        go.Scatter(
            x=prod_data["timestamp"].to_list(),
            y=prod_data["momentum"].to_list(),
            name=product,
            mode="lines",
            line={"color": COLOR_CYCLER[PRODUCTS.index(product)]},
        )
    )

# 显示文字：各品种过去 `{LOOKBACK}` 个交易时段的收益率
# 显示文字：日期
# 显示文字：回看期收益率
fig.update_layout(
    title=f"Trailing {LOOKBACK}-session return by product",
    xaxis_title="Date",
    yaxis_title="Trailing return",
    yaxis_tickformat=".0%",
    height=450,
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
)
# 收益率变动范围最大的品种由数据确定，不预先指定。START_DATE 是 Papermill 参数，因此较短的窗口可能完全不包含 2020 年的原油行情。
_ranges = {
    product: (
        momentum_df.filter((pl.col("symbol") == product) & pl.col("momentum").is_not_null())[
            "momentum"
        ].min(),
        momentum_df.filter((pl.col("symbol") == product) & pl.col("momentum").is_not_null())[
            "momentum"
        ].max(),
    )
    for product in PRODUCTS
}
_widest = max(_ranges, key=lambda k: (_ranges[k][1] or 0) - (_ranges[k][0] or 0))
_lo, _hi = _ranges[_widest]
# 显示文字：折线图展示样本期内各品种过去 `{LOOKBACK}` 个交易时段的收益率，每个品种一条线，共用日期轴。使用收益率而非价格，价格水平相差多个数量级的品种才能共用同一纵轴。绘制这一指标是因为它正是横截面排名的依据：策略每月比较这些曲线在同一日期的取值。
show_plotly_with_alt(
    fig,
    (
        f"Line chart of each product's trailing {LOOKBACK}-session return over the sample, one "
        "line per product on a shared date axis. Returns rather than prices, so products "
        "whose price levels differ by orders of magnitude can share an axis at all. Drawn "
        "because this is the quantity a cross-sectional ranking sorts on: what the rule "
        "compares each month is these lines' values on one date."
    ),
)

# %% [markdown]
# <a id="5-futures-momentum-strategy"></a>
#
# ## 5. 期货动量策略
#
# 横截面动量策略按近期表现对品种排名。我们**做多**表现最好的品种，**做空**表现最差的品种。这种多空结构很适合期货：
#
# - **无需借券**：做空期货需要缴纳保证金，无需借入股票
# - **多空盈亏对称**：多头与空头的成本结构相同
# - **总敞口明确**：可对正、负名义敞口统一分配预算
#
# <a id="position-sizing-for-futures"></a>
#
# ### 确定期货头寸规模
#
# 每个头寸的目标名义敞口相同：
#
# $$\text{contracts} = \left\lfloor \frac{\text{allocation}}{\text{price} \times \text{multiplier}} \right\rfloor$$
#
# 向下取整可确保每个入选品种的名义敞口不超过其分配金额。如果一份合约的名义价值就超过该金额，则跳过该目标，不强行建立超额头寸。


# %%
def compute_target_contracts(
    data,
    specs: dict[str, ContractSpec],
    long_n: int,
    short_n: int,
    capital_base: float,
) -> tuple[dict[str, int], int] | None:
    # 中文说明
    # 对当前信号排名，将等额的名义敞口换算为带正负号的整数合约数。
    """Rank current signals and convert equal notionals to signed integer contracts."""
    momentum = {
        asset: value
        for asset, bar in data.items()
        if (value := bar.get("signals", {}).get("momentum")) is not None and np.isfinite(value)
    }
    if len(momentum) < long_n + short_n:
        return None

    ranked = sorted(momentum, key=momentum.get, reverse=True)
    directions = {asset: 1 for asset in ranked[:long_n]}
    directions.update({asset: -1 for asset in ranked[-short_n:]})
    allocation = capital_base / (long_n + short_n)
    targets = {}
    skipped = 0
    for asset, direction in directions.items():
        raw_close = data[asset].get("signals", {}).get("raw_close")
        if raw_close is None or not np.isfinite(raw_close) or raw_close <= 0:
            continue
        quantity = int(allocation / (raw_close * specs[asset].multiplier))
        if quantity == 0:
            skipped += 1
        else:
            targets[asset] = direction * quantity
    return targets, skipped


# %%
def submit_contract_deltas(target_quantities: dict[str, int], broker) -> None:
    # 中文说明
    # 按目标合约数与当前合约数之差提交订单，差值的正负决定买卖方向。
    """Submit signed order deltas from current to target contract quantities."""
    for asset in sorted(set(broker.positions) | set(target_quantities)):
        position = broker.get_position(asset)
        current_quantity = position.quantity if position is not None else 0.0
        delta = target_quantities.get(asset, 0.0) - current_quantity
        if abs(delta) < 1e-12:
            continue
        side = OrderSide.BUY if delta > 0 else OrderSide.SELL
        broker.submit_order(asset, abs(delta), side)


# %%
class FuturesMomentumStrategy(Strategy):
    # 中文说明
    # 按合约规格确定头寸规模的期货横截面动量策略。
    #
    # 每 N 根行情柱调仓一次：做多表现最好的品种，做空表现最差的品种。
    # 按名义价值（价格 x 乘数）确定头寸规模，确保合约规模不同的品种具有相同的美元敞口。
    """Cross-sectional momentum on futures with proper contract sizing.

    Rebalances every N bars: long top performers, short bottom performers.
    Position sizing uses notional value (price x multiplier) to ensure
    equal dollar exposure across products with different contract sizes.
    """

    def __init__(
        self,
        contract_specs: dict[str, ContractSpec],
        long_n: int = 2,
        short_n: int = 2,
        rebalance_every: int = 21,
    ):
        self.specs = contract_specs
        self.long_n = long_n
        self.short_n = short_n
        self.rebalance_every = rebalance_every
        self.bar_count = 0
        self.target_history = []
        self.zero_contract_targets = 0

    def on_data(self, timestamp, data, context, broker):
        self.bar_count += 1
        if self.bar_count % self.rebalance_every != 0:
            return
        current_equity = broker.get_account_value()
        if current_equity <= 0:
            return
        target_result = compute_target_contracts(
            data, self.specs, self.long_n, self.short_n, current_equity
        )
        if target_result is None:
            return
        target_quantities, skipped = target_result
        self.zero_contract_targets += skipped
        self.target_history.append((timestamp, dict(sorted(target_quantities.items()))))
        submit_contract_deltas(target_quantities, broker)


# %% [markdown]
# <a id="6-configure-and-run-backtest"></a>
#
# ## 6. 配置并运行回测
#
# `BacktestConfig` 控制所有行为设置。期货回测的设置如下：
#
# - `CommissionType.PER_CONTRACT` 按**每份合约单边成交两美元**收取佣金。这个整数仅供教学演示，并非经纪商报价
# - `allow_short_selling=True` 允许建立空头头寸
# - `allow_leverage=True` 启用 `ContractSpec` 中各品种的保证金比例
# - 统一按价格的 5 个基点计算滑点是一项简化假设。实盘用期货模拟器会考虑各品种的最小价格变动单位、买卖价差、流动性和换月成本
#
# 动量和用于计算头寸规模的未调整价格均在交易时段收盘时观测。`ExecutionMode.NEXT_BAR` 保持已提交的整数合约数不变，按下一交易时段经调整的开盘价成交，因此信号不会获得从生成到成交这段时间的收益。
#
# `ContractSpec` 是**品种元数据**（对每种工具而言均为静态），并非控制行为的参数。将 `contract_specs=` 传给 `Engine` 构造函数，引擎会自动将其传递给 `Broker`。

# %%
config = BacktestConfig(
    initial_cash=INITIAL_CASH,
    execution_mode=ExecutionMode.NEXT_BAR,
    # 按合约收取的示例佣金
    commission_type=CommissionType.PER_CONTRACT,
    commission_per_share=2.00,
    commission_minimum=2.00,
    # 滑点：价格的 5 个基点
    slippage_type=SlippageType.PERCENTAGE,
    slippage_rate=0.0005,
    # 期货交易需要启用卖空和杠杆
    allow_short_selling=True,
    allow_leverage=True,
)

# 使用价格和动量信号创建 DataFeed
feed = DataFeed(prices_df=prices_df, signals_df=signals_df)

# 创建策略
strategy = FuturesMomentumStrategy(
    contract_specs=DEMO_SPECS,
    long_n=LONG_N,
    short_n=SHORT_N,
    rebalance_every=REBALANCE_EVERY,
)

# 使用合约规格创建引擎，由 Engine 将规格传递给 Broker
engine = Engine(feed=feed, strategy=strategy, config=config, contract_specs=DEMO_SPECS)

# 运行回测
result = engine.run()

# 显示文字：已完成的目标调仓次数：`{len(strategy.target_history):,}`
print(f"Completed target rebalances: {len(strategy.target_history):,}")
# 显示文字：不足一份合约的目标头寸数：`{strategy.zero_contract_targets:,}`
print(f"Targets below one-contract granularity: {strategy.zero_contract_targets:,}")

# %% [markdown]
# **使用合约规格的期货动量策略回测。**

# %%
pl.DataFrame(
    {
        "metric": [
            "Initial capital ($)",
            "Final value ($)",
            "Total return (%)",
            "Sharpe ratio",
            "Max drawdown (%)",
            "Total trades",
            "Win rate (%)",
        ],
        "value": [
            float(INITIAL_CASH),
            float(result.metrics["final_value"]),
            float(result.metrics["total_return_pct"]),
            float(result.metrics["sharpe"]),
            float(result.metrics["max_drawdown_pct"]),
            float(result.metrics["num_trades"]),
            float(result.metrics["win_rate"] * 100),
        ],
    }
)

# %% [markdown]
#
# %%
# 显示文字：六个品种的教学回测收益率为 **`{result.metrics['total_return_pct']:.2f}`%**，**夏普比率为 `{result.metrics['sharpe']:.2f}`**，**最大回撤为 `{result.metrics['max_drawdown_pct']:.2f}`%**。这一结果仅描述样本内表现。它提示我们考虑波动率目标管理和组合层面的风险限额，但不足以支持策略业绩主张。
display(
    Markdown(
        f"The six-product teaching run returns **{result.metrics['total_return_pct']:.2f}%** with "
        f"a **{result.metrics['sharpe']:.2f} Sharpe** and "
        f"**{result.metrics['max_drawdown_pct']:.2f}% maximum drawdown**. The result is descriptive "
        "and in-sample. It motivates volatility targeting and portfolio-level risk limits rather "
        "than supporting a performance claim."
    )
)

# %% [markdown]
# <a id="7-analyze-trades"></a>
#
# ## 7. 分析交易
#
# 核验经纪商是否对每个品种使用了正确的乘数。
# 每笔交易的盈亏都应体现其合约乘数。

# %%
trades_df = result.to_trades_dataframe()
closed_trades = trades_df.filter(pl.col("status") == "closed")

# 显示文字：交易总数：`{len(trades_df)}`（已平仓 `{len(closed_trades)}` 笔）
print(f"Total trades: {len(trades_df)} ({len(closed_trades)} closed)")

# %% [markdown]
# 已平仓交易示例，列出按正确乘数计算的盈亏及成本分解：

# %%
closed_trades.select(
    [
        "symbol",
        "direction",
        "quantity",
        "entry_price",
        "exit_price",
        "pnl",
        "pnl_percent",
        "gross_pnl",
        "cost_drag",
        "bars_held",
    ]
).head(10)

# %% [markdown]
# 各品种的交易汇总（盈亏、胜率）：

# %%
trade_summary = (
    closed_trades.group_by("symbol")
    .agg(
        pl.len().alias("trades"),
        pl.col("pnl").sum().alias("total_pnl"),
        pl.col("pnl").mean().alias("avg_pnl"),
        (pl.col("pnl") > 0).mean().alias("win_rate"),
    )
    .sort("total_pnl", descending=True)
)
trade_summary

# %%
best_product = trade_summary.row(0, named=True)
worst_product = trade_summary.row(-1, named=True)
# 显示文字：盈亏集中在少数品种：**`{best_product['symbol']}`** 的盈亏贡献为 **`{format_usd(best_product['total_pnl'])}`**，**`{worst_product['symbol']}`** 的贡献为 **`{format_usd(worst_product['total_pnl'])}`**。这一小规模品种池的结果提示我们有必要与更大的品种池比较，但不能证明组合已实现分散化。
display(
    Markdown(
        f"P&L is concentrated: **{best_product['symbol']}** contributes "
        f"**{format_usd(best_product['total_pnl'])}**, while "
        f"**{worst_product['symbol']}** contributes "
        f"**{format_usd(worst_product['total_pnl'])}**. This small-universe result motivates the broader "
        "universe comparison, but does not establish diversification."
    )
)

# %% [markdown]
# <a id="8-without-multipliers---the-error"></a>
#
# ## 8. 忽略乘数造成的误差
#
# 在受控反事实回测中，我们将经纪商使用的所有合约乘数设为一，同时严格重放计入实际乘数的回测所生成的目标合约数时间表。这样，反事实回测中不同的账户权益路径就不会反过来影响头寸规模。反事实设定改变的是引擎的持仓估值、保证金计算基准，以及将点数变动换算为美元盈亏的方式，计划提交的订单不变。

# %%
UNIT_MULTIPLIER_SPECS = {
    product: ContractSpec(
        symbol=product,
        asset_class=AssetClass.FUTURE,
        multiplier=1.0,
        tick_size=spec.tick_size,
        margin_pct=spec.margin_pct,
    )
    for product, spec in DEMO_SPECS.items()
}


class TargetScheduleStrategy(Strategy):
    # 中文说明
    # 重放预先计算好的目标合约数时间表，以正负号区分多空，不重新计算头寸规模。
    """Replay a precomputed signed-contract schedule without recalculating size."""

    def __init__(self, schedule):
        self.schedule = schedule
        self.target_history = []

    def on_data(self, timestamp, data, context, broker):
        if timestamp not in self.schedule:
            return
        target_quantities = self.schedule[timestamp]
        self.target_history.append((timestamp, target_quantities))
        submit_contract_deltas(target_quantities, broker)


# %%
target_schedule = dict(strategy.target_history)
feed_nomult = DataFeed(prices_df=prices_df, signals_df=signals_df)
strategy_nomult = TargetScheduleStrategy(target_schedule)
engine_nomult = Engine(
    feed=feed_nomult,
    strategy=strategy_nomult,
    config=config,
    contract_specs=UNIT_MULTIPLIER_SPECS,
)
result_nomult = engine_nomult.run()

assert strategy.target_history == strategy_nomult.target_history

# %%
pl.DataFrame(
    {
        "metric": ["Final value ($)", "Total return (%)", "Max drawdown (%)"],
        "with_specs": [
            result.metrics["final_value"],
            result.metrics["total_return_pct"],
            result.metrics["max_drawdown_pct"],
        ],
        "without_multipliers": [
            result_nomult.metrics["final_value"],
            result_nomult.metrics["total_return_pct"],
            result_nomult.metrics["max_drawdown_pct"],
        ],
    }
)

# %%
# 叠加绘制账户权益曲线
fig = go.Figure()
ec_with = result.equity
ec_without = result_nomult.equity

fig.add_trace(
    go.Scatter(
        x=ec_with.timestamps,
        y=ec_with.values,
        name="Multiplier-aware",
        line=dict(color=COLORS["blue"], width=2),
    )
)
fig.add_trace(
    go.Scatter(
        x=ec_without.timestamps,
        y=ec_without.values,
        name="Unit-multiplier counterfactual",
        line=dict(color=COLORS["neutral"], width=2, dash="dash"),
    )
)
fig.add_hline(y=INITIAL_CASH, line_dash="dot", line_color=COLORS["neutral"])

# 显示文字：使用经纪商合约乘数与使用单位乘数时的账户权益
# 显示文字：日期
# 显示文字：组合价值（$）
fig.update_layout(
    title="Equity under broker multipliers and under unit multipliers",
    xaxis_title="Date",
    yaxis_title="Portfolio Value ($)",
    yaxis_tickformat="$,.0f",
    height=450,
    legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
)
# 图表说明直接从绘图序列读取数值，不写死本次回测得到的数字。INITIAL_CASH 是 Papermill 参数，测试模式绘图时使用的初始资金不同，此处写死的数字就会与图中数据矛盾。
# 显示文字：折线图以美元展示同一策略使用相同信号进行两次回测的组合价值。深蓝色实线使用各合约的实际乘数。灰色虚线表示反事实回测，将所有乘数设为一，其他条件不变。两条曲线从相同的初始资金出发，共用坐标轴。将它们绘在一起，是因为两次回测只有乘数不同，据此可以单独观察该字段对期货回测的影响。
show_plotly_with_alt(
    fig,
    (
        "Line chart of portfolio value in dollars for two runs of the same strategy on the "
        "same signals. The solid navy line applies each contract's real multiplier; the "
        "dashed grey line is a counterfactual in which every multiplier is replaced by one "
        "and nothing else is changed. Both start from the same capital and share an axis. "
        "Drawn as a pair because the multiplier is the only difference between them, so the "
        "panel isolates what that one field does to a futures backtest."
    ),
)

# %% [markdown]
#
# %%
# 显示文字：在目标合约数相同的情况下，使用实际乘数的回测收益率为 **`{result.metrics['total_return_pct']:.2f}`%**，使用单位乘数时为 **`{result_nomult.metrics['total_return_pct']:.2f}`%**。这一差距说明点值必须纳入核算规则。两条曲线都不能用来估计实盘执行期货换月的策略业绩。
display(
    Markdown(
        f"With the same intended contract targets, the multiplier-aware run returns "
        f"**{result.metrics['total_return_pct']:.2f}%**, versus "
        f"**{result_nomult.metrics['total_return_pct']:.2f}%** under unit multipliers. The gap "
        "shows why point values are part of the accounting contract; neither curve should be read "
        "as a deployable rolled-futures performance estimate."
    )
)

# %% [markdown]
# <a id="9-sector-attribution"></a>
#
# ## 9. 板块归因
#
# 期货涵盖多个资产类别。我们将每个品种归入相应板块，并在板块内汇总已实现盈亏。在这个包含六个品种的示例中，每个板块恰好只有一个品种，因此下图只是给各品种的盈亏换上板块标签，并未汇总同一板块内多个品种的盈亏。只有品种池足够大、一个板块能包含多个品种时，这种分组才有实际作用。这里没有假设各板块互不相关。

# %%
SECTOR_MAP = {
    "ES": "Equity Index",
    "CL": "Energy",
    "GC": "Metals",
    "ZN": "Rates",
    "6E": "FX",
    "ZC": "Agriculture",
}

sector_pnl = (
    closed_trades.with_columns(
        pl.col("symbol").replace_strict(SECTOR_MAP, default="Other").alias("sector")
    )
    .group_by("sector")
    .agg(
        pl.col("pnl").sum().alias("total_pnl"),
        pl.len().alias("trades"),
        (pl.col("pnl") > 0).mean().alias("win_rate"),
    )
    .sort("total_pnl", descending=True)
)
sector_pnl

# %%
# 绘制各板块的盈亏
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=sector_pnl["sector"].to_list(),
        y=sector_pnl["total_pnl"].to_list(),
        marker_color=[
            COLORS["positive"] if pnl > 0 else COLORS["negative"]
            for pnl in sector_pnl["total_pnl"].to_list()
        ],
        text=[format_usd(p) for p in sector_pnl["total_pnl"].to_list()],
        textposition="outside",
    )
)
# 显示文字：各板块的已实现盈亏
# 显示文字：板块
# 显示文字：总盈亏（$）
fig.update_layout(
    title="Realized P&L by sector",
    xaxis_title="Sector",
    yaxis_title="Total P&L ($)",
    yaxis_tickformat="$,.0f",
    height=400,
)
# 显示文字：柱状图展示各板块的已实现盈亏。每个板块对应一根柱，柱上标有美元金额，正值为绿色，负值为红色。板块按盈亏金额排序，不按字母顺序排列。本例中每个板块只有一个品种，因此图中用所属板块的名称标示每个品种的盈亏，并未汇总同一板块内多个品种的盈亏。
show_plotly_with_alt(
    fig,
    (
        "Bar chart of realized profit and loss by sector, one bar per sector, each labelled "
        "with its dollar value and coloured green above zero and red below. Sectors are "
        "ordered by their value rather than alphabetically. Each sector holds a single "
        "product in this demonstration, so the chart relabels per-product profit and loss by "
        "the sector its product belongs to rather than aggregating several products within a "
        "sector."
    ),
)

# %% [markdown]
#
# %%
best_sector = sector_pnl.row(0, named=True)
worst_sector = sector_pnl.row(-1, named=True)
# 显示文字：每个板块只有一个品种，因此按板块和按品种归因的结果完全相同。**`{best_sector['sector']}`** 的盈亏贡献最高（**`{format_usd(best_sector['total_pnl'])}`**），**`{worst_sector['sector']}`** 的贡献最低（**`{format_usd(worst_sector['total_pnl'])}`**）。扩大品种池可以检验增加可选品种是否会改变这种集中状况。
display(
    Markdown(
        f"With one product per sector, sector and product attribution are identical. "
        f"**{best_sector['sector']}** contributes the most P&L "
        f"(**{format_usd(best_sector['total_pnl'])}**), while "
        f"**{worst_sector['sector']}** contributes the least "
        f"(**{format_usd(worst_sector['total_pnl'])}**). The wider universe tests whether "
        "adding eligible products changes this concentration."
    )
)

# %% [markdown]
# <a id="10-full-available-universe"></a>
#
# ## 10. 完整可用品种池
#
# 将回测范围从六个演示品种扩展到当前 CME 数据快照和当前合约规格文件共同涵盖的所有品种。这是根据当前资料确定的固定教学品种池，既不反映历史上的品种构成，也不是对无幸存者偏差品种池的估计。在每根行情柱上，品种能否入选仍取决于该时间戳是否有可用数据。

# %%
# 显示文字：已从 YAML 加载 `{len(FULL_SPECS)}` 个品种的合约规格
print(f"Loaded {len(FULL_SPECS)} product specifications from YAML")

# %% [markdown]
# 根据原始 YAML 中最小价格变动的金额与幅度之间的恒等关系，独立核对实例化后的点值：点值等于每跳金额除以最小价格变动单位。

# %%
with SPECS_PATH.open() as file:
    raw_specification = yaml.safe_load(file)["products"]

verify_rows = []
for product in PRODUCTS:
    engine_multiplier = DEMO_SPECS[product].multiplier
    tick_identity = (
        raw_specification[product]["tick_value"] / raw_specification[product]["tick_size"]
    )
    verify_rows.append(
        {
            "product": product,
            "engine_multiplier": float(engine_multiplier),
            "tick_value_over_tick_size": float(tick_identity),
            "match": abs(engine_multiplier - tick_identity) < 1e-12,
        }
    )
multiplier_check = pl.DataFrame(verify_rows)
assert multiplier_check["match"].all()
multiplier_check

# %%
if RUN_FULL_UNIVERSE:
    cme_all = load_cme_futures(tenors=[0], start_date=START_DATE, end_date=END_DATE)
    available_products = set(cme_all["product"].unique().to_list())
    universe = sorted(available_products & set(FULL_SPECS.keys()))

    # 显示文字：数据中可用：`{len(available_products)}` 个品种
    print(f"\nAvailable in data: {len(available_products)} products")
    # 显示文字：有合约规格：    `{len(FULL_SPECS)}` 个品种
    print(f"Have specs for:    {len(FULL_SPECS)} products")
    # 显示文字：品种池：          `{len(universe)}` 个品种
    print(f"Universe:          {len(universe)} products")
    print(f"Products: {universe}")

    cme_all = cme_all.filter(pl.col("product").is_in(universe))

# %%
if RUN_FULL_UNIVERSE:
    feed_full_source = cme_all.with_columns(
        pl.col("session_date").cast(pl.Datetime).alias("timestamp"),
        pl.col("product").alias("symbol"),
    )

    prices_full = feed_full_source.select(
        "timestamp",
        "symbol",
        pl.col("adj_open").alias("open"),
        pl.col("adj_high").alias("high"),
        pl.col("adj_low").alias("low"),
        pl.col("adj_close").alias("close"),
        "volume",
    ).sort(["timestamp", "symbol"])

    signals_full = (
        feed_full_source.sort(["symbol", "timestamp"])
        .with_columns(
            (pl.col("adj_close") / pl.col("adj_close").shift(LOOKBACK).over("symbol") - 1).alias(
                "momentum"
            )
        )
        .select(["timestamp", "symbol", "raw_close", "momentum"])
    )

# %%
if RUN_FULL_UNIVERSE:
    universe_specs = {p: FULL_SPECS[p] for p in universe}

    feed_full = DataFeed(prices_df=prices_full, signals_df=signals_full)
    strategy_full = FuturesMomentumStrategy(
        contract_specs=universe_specs,
        long_n=6,
        short_n=6,
        rebalance_every=REBALANCE_EVERY,
    )
    engine_full = Engine(
        feed=feed_full, strategy=strategy_full, config=config, contract_specs=universe_specs
    )

    result_full = engine_full.run()
    # 显示文字：完整品种池的目标调仓次数：`{len(strategy_full.target_history):,}`
    print(f"Full-universe target rebalances: {len(strategy_full.target_history):,}")
    # 显示文字：完整品种池中不足一份合约的目标头寸数：`{strategy_full.zero_contract_targets:,}`
    print(f"Full-universe targets below one contract: {strategy_full.zero_contract_targets:,}")

# %% [markdown]
# 比较六品种基准与完整 CME 品种池，使用相同的动量规则和成本设置：

# %%
if RUN_FULL_UNIVERSE:
    comparison = pl.DataFrame(
        {
            "metric": [
                "Products",
                "Final value ($)",
                "Sharpe ratio",
                "Max drawdown (%)",
                "Total trades",
            ],
            "six_products": [
                float(len(PRODUCTS)),
                float(result.metrics["final_value"]),
                float(result.metrics["sharpe"]),
                float(result.metrics["max_drawdown_pct"]),
                float(result.metrics["num_trades"]),
            ],
            "full_universe": [
                float(len(universe)),
                float(result_full.metrics["final_value"]),
                float(result_full.metrics["sharpe"]),
                float(result_full.metrics["max_drawdown_pct"]),
                float(result_full.metrics["num_trades"]),
            ],
        }
    )
else:
    comparison = pl.DataFrame({"note": ["Skipped full-universe scaling (RUN_FULL_UNIVERSE=False)"]})
comparison

# %% [markdown]
#
# %%
if RUN_FULL_UNIVERSE:
    sharpe_relation = (
        "higher" if result_full.metrics["sharpe"] > result.metrics["sharpe"] else "lower"
    )
    drawdown_relation = (
        "higher"
        if result_full.metrics["max_drawdown_pct"] > result.metrics["max_drawdown_pct"]
        else "lower"
    )
    # 显示文字：品种数**从 `{len(PRODUCTS)}` 个扩大到 `{len(universe)}` 个**后，已平仓交易数**从 `{result.metrics['num_trades']:.0f}` 笔变为 `{result_full.metrics['num_trades']:.0f}` 笔**。扩大品种池后，**夏普比率`{sharpe_relation}`**（**`{result_full.metrics['sharpe']:.2f}`** 对比 **`{result.metrics['sharpe']:.2f}`**），**最大回撤`{drawdown_relation}`**（**`{result_full.metrics['max_drawdown_pct']:.2f}`%** 对比 **`{result.metrics['max_drawdown_pct']:.2f}`%**）。仅凭品种池的广度不能证明组合已实现分散化。第 17-19 章将引入按风险目标确定头寸规模的方法和板块约束。
    display(
        Markdown(
            f"Expanding from **{len(PRODUCTS)} to {len(universe)} products** changes closed trades "
            f"from **{result.metrics['num_trades']:.0f} to {result_full.metrics['num_trades']:.0f}**. "
            f"The broader run has a **{sharpe_relation} Sharpe** "
            f"(**{result_full.metrics['sharpe']:.2f}** versus **{result.metrics['sharpe']:.2f}**) "
            f"and **{drawdown_relation} maximum drawdown** "
            f"(**{result_full.metrics['max_drawdown_pct']:.2f}%** versus "
            f"**{result.metrics['max_drawdown_pct']:.2f}%**). Universe breadth alone does not "
            "establish diversification; Ch17-19 add risk-targeted sizing and sector constraints."
        )
    )

# %% [markdown]
# <a id="11-cost-analysis---per-contract-vs-percentage"></a>
#
# ## 11. 成本分析：按合约计费与按比例计费
#
# 各品种每份合约的名义价值不同，因此按名义价值的统一比例收取佣金，无法在所有品种上复现固定的每份合约费用。我们将示例中设定的每份合约单边 $2 费用与当前名义价值进行比较。该费率并非经纪商报价。

# %% [markdown]
# 下表列出各品种每份合约的名义价值，以及固定佣金 \$2 占名义价值的百分比。由于各品种的乘数和价格不同，成本占比也有显著差异。下方输出的最小值和最大值量化了六种演示合约之间的差距。

# %%
cost_rows = []
for product in PRODUCTS:
    spec = DEMO_SPECS[product]
    price = float(cme_data.filter(pl.col("product") == product)["raw_close"][-1])
    notional = price * spec.multiplier
    cost_rows.append(
        {
            "product": product,
            "price": price,
            "multiplier": float(spec.multiplier),
            "notional_usd": notional,
            "two_dollar_pct_of_notional": 2.0 / notional * 100,
        }
    )
cost_table = pl.DataFrame(cost_rows)
_cost_min = cost_table["two_dollar_pct_of_notional"].min()
_cost_max = cost_table["two_dollar_pct_of_notional"].max()
# 显示文字：每份合约 $2 的成本占名义价值的百分比：最低 `{_cost_min:.4f}`%，最高 `{_cost_max:.4f}`%（比值 `{_cost_max / _cost_min:.1f}`×）
print(
    f"$2/contract cost as % of notional: min {_cost_min:.4f}%, "
    f"max {_cost_max:.4f}% (ratio {_cost_max / _cost_min:.1f}×)"
)
cost_table

# %%
smallest_notional = cost_table.sort("notional_usd").row(0, named=True)
largest_notional = cost_table.sort("notional_usd").row(-1, named=True)
# 显示文字：当前演示品种每份合约的名义价值从 **$`{smallest_notional['notional_usd']:,.0f}`**（`{smallest_notional['product']}`）到 **$`{largest_notional['notional_usd']:,.0f}`**（`{largest_notional['product']}`），最高值与最低值之比为 **`{largest_notional['notional_usd'] / smallest_notional['notional_usd']:.1f}`x**。因此，$2 固定费用占名义价值的比例从 **`{_cost_min:.4f}`%** 到 **`{_cost_max:.4f}`%**。按合约计费与按比例计费的成本模型采用不同的假设，不能仅通过换算单位相互替代。
display(
    Markdown(
        f"The current demo notionals range from **${smallest_notional['notional_usd']:,.0f}** "
        f"({smallest_notional['product']}) to **${largest_notional['notional_usd']:,.0f}** "
        f"({largest_notional['product']}), a **{largest_notional['notional_usd'] / smallest_notional['notional_usd']:.1f}x** "
        f"spread. A flat $2 fee therefore ranges from **{_cost_min:.4f}%** to "
        f"**{_cost_max:.4f}%** of notional. Per-contract and percentage cost models encode "
        "different assumptions rather than interchangeable units."
    )
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **合约元数据是核算的一部分。** 点值乘数将价格变动换算为美元金额，最小价格变动单位和保证金字段则规定订单如何执行以及能否接受。
#
# 2. **按名义价值确定头寸规模**：$q = \lfloor \text{alloc} / (\text{price} \times \text{multiplier}) \rfloor$。
#    这样可以确保乘数不同的品种具有相同的美元敞口。
#
# 3. **期货多空交易无需借券**，但多头和空头头寸都需要保证金。本笔记本未模拟融资、组合保证金抵扣或随时间变化的保证金标准。
#
# 4. **成本单位必须与交易协议一致。** 本例按每份合约单边 $2 收费，滑点设为 5 个基点，两者均为演示设定。实盘成本估计应区分品种和时期。
#
# 5. **板块归因可以揭示盈亏的集中程度**，但仅凭归因不能证明组合已实现分散化。第 10 节根据本次回测结果比较扩大品种池前后的表现。第 17-19 章将检验按风险目标确定头寸规模的方法和板块约束。
#
# 6. **连续序列给出的是近似结果。** 经比例调整的价格有助于保持信号稳定，但本笔记本没有逐份合约执行换月，也没有计入换月特有的成本。
#
# <a id="next-steps"></a>
#
# ## 后续步骤
#
# - **CME 案例研究**：`case_studies/cme_futures/strategy/backtest.py`
# - **第 17 章**：通过基于保证金的头寸规模设定构建投资组合
# - **第 18 章**：期货交易成本分解
#
# <a id="cross-references"></a>
#
# ## 交叉参考
#
# - **第 2 章笔记本 05**：按交易时段边界聚合（4 PM CT → 日线）
# - **第 2 章笔记本 06**：连续合约的构建（巴拿马调整法/比例调整法）
# - `ml4t.backtest.types.ContractSpec`：完整 API 参考文档
