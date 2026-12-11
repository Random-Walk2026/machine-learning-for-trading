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
# <a id="commission--slippage-model-comparison"></a>
#
# # 佣金与滑点模型比较
#
# **Docker 镜像**：`ml4t`
#
# 本笔记本逐一比较 `ml4t.backtest.models` 中的佣金与滑点模型。示例将股票股数和期货合约张数分开处理，为不同资产类别定义示例成本组合，同时衡量佣金模型的选择如何与固定动量规则的调仓频率相互作用。
#
# **学习目标**
#
# - 实例化各类型的佣金和滑点模型，逐一比较。
# - 为股票、ETF、期货和加密资产设计适合其单位的成本配置。
# - 衡量不同交易风格下，模型选择对净夏普比率的影响大小。
# - 理解交易频率与成本之间的相互作用（每日、每周与每月调仓）。
#
# **书中位置：**第 18 章第 18.2 节（面向实务的成本分类）。
#
# **预备知识：**冲击模型接口见 [`06_ml4t_execution_demo`](06_ml4t_execution_demo.ipynb)，组合层面从毛表现逐项扣减至净表现的过程见 [`10_gross_vs_net_performance`](10_gross_vs_net_performance.ipynb)。

# %%
# 中文说明
# 佣金与滑点模型比较。
"""Commission & Slippage Model Comparison."""

import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display
from ml4t.backtest import (
    BacktestConfig,
    DataFeed,
    Engine,
    ExecutionMode,
    Strategy,
)
from ml4t.backtest.execution.rebalancer import RebalanceConfig, TargetWeightExecutor
from ml4t.backtest.models import (
    CombinedCommission,
    FixedSlippage,
    FuturesCommission,
    FuturesSlippage,
    NoCommission,
    NoSlippage,
    PercentageCommission,
    PercentageSlippage,
    PerShareCommission,
    SpreadSlippage,
    TieredCommission,
    VolumeShareSlippage,
)
from plotly.subplots import make_subplots

# 导入该模块会配置默认的 Plotly 渲染器，使其在交互组件旁嵌入 PNG。这样即使浏览 GitHub 上已渲染的 .ipynb 时没有运行中的 Plotly 环境，也能看到图形。
import utils  # noqa: F401
from data import load_etfs
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
N_BARS = 1260  # 5 年的日频数据
INITIAL_CASH = 100_000
ETF_SYMBOLS = ["SPY", "QQQ", "IWM", "XLF", "EEM"]  # 流动性好、覆盖不同板块或地区
START_DATE = "2019-01-02"
END_DATE = "2023-12-29"
MOMENTUM_LOOKBACK = 63  # 计算调仓信号所用的交易日数（约一个季度）

# %% [markdown]
# <a id="1-commission-model-taxonomy"></a>
#
# ## 1. 佣金模型分类
#
# 股票类佣金模型接收股数和价格，期货模型则接收合约张数、价格及合约乘数。区分两套单位，就能避免把合约张数误标为股数。

# %%
equity_commission_models = {
    "NoCommission": NoCommission(),
    "Percentage (10bp)": PercentageCommission(rate=0.001),
    "PerShare ($0.005)": PerShareCommission(per_share=0.005, minimum=1.0),
    "Combined (5bp + $1)": CombinedCommission(percentage=0.0005, fixed=1.0),
    "Tiered": TieredCommission(tiers=[(10_000, 0.001), (50_000, 0.0008), (float("inf"), 0.0005)]),
}
futures_commission_model = FuturesCommission(per_block=2.25)
commission_models = {**equity_commission_models, "FuturesCommission": futures_commission_model}

SHARE_PRICE = 100.0
SHARE_QUANTITIES = [10, 50, 100, 500, 1000, 5000, 10000]

commission_rows = []
for name, model in equity_commission_models.items():
    for quantity in SHARE_QUANTITIES:
        notional = quantity * SHARE_PRICE
        cost = model.calculate("TEST", quantity, SHARE_PRICE)
        commission_rows.append(
            {
                "model": name,
                "quantity": quantity,
                "notional": notional,
                "cost": cost,
                "cost_bps": cost / notional * 10_000,
            }
        )
commission_df = pl.DataFrame(commission_rows)

# %% [markdown]
# <a id="compare-equity-style-cost-profiles"></a>
#
# ### 比较股票类佣金的成本曲线

# %%
profile_colors = ml4t_palette(5, categorical=True)
profile_dashes = ["dot", "solid", "dash", "dashdot", "longdash"]
fig = go.Figure()
for (name, _model), color, dash in zip(
    equity_commission_models.items(), profile_colors, profile_dashes, strict=True
):
    subset = commission_df.filter(pl.col("model") == name)
    fig.add_trace(
        go.Scatter(
            x=subset["notional"].to_list(),
            y=subset["cost_bps"].to_list(),
            name=name,
            mode="lines+markers",
            line=dict(color=color, dash=dash),
            customdata=subset["quantity"].to_list(),
            hovertemplate="Notional: $%{x:,.0f}<br>Quantity: %{customdata:,.0f} shares"
            "<br>Commission: %{y:.2f} bps<extra>%{fullData.name}</extra>",
        )
    )
# 显示文字：不同佣金模型下，单向佣金随交易名义金额的变化
# 显示文字：每股 `{SHARE_PRICE:,.0f}` 美元时的交易名义金额（对数刻度）
# 显示文字：单向佣金（占名义金额的基点数）
fig.update_layout(
    title="One-way commission against trade notional, by commission model",
    xaxis_title=f"Trade notional at ${SHARE_PRICE:,.0f} per share (log scale)",
    yaxis_title="One-way commission (bps of notional)",
    xaxis_type="log",
    height=430,
)
# 显示文字：五条线分别表示不同佣金模型。横轴为对数刻度的交易名义金额，纵轴为以基点计的单向佣金。零佣金线沿底部水平延伸，按百分比收费的线也在整个区间保持水平。其余三种包含最低收费或按股计费的模型均下降至某一下限：按股收费的曲线从最小交易金额起即下降，阶梯费率曲线则先保持水平，随后阶梯式下调。因此各模型在左侧的小额订单处差距最大，向右逐渐靠拢。
show_plotly_with_alt(
    fig,
    "Five lines of one-way commission in basis points against trade notional on a logarithmic "
    "horizontal axis, one per commission model. The no-commission line runs flat along the "
    "bottom and the percentage line runs flat across the whole range. The three models carrying "
    "a minimum or a per-share element each descend to a floor, the per-share one falling from "
    "the smallest ticket and the tiered one holding level before it steps down, so the models "
    "are furthest apart on the small tickets at the left and converge towards the right.",
)

# %% [markdown]
# **观察结果**：按百分比收取的佣金，换算为基点后保持不变。最低收费和固定费用在小额订单中占比更大；随着名义金额增加，按股收费和阶梯门槛又会形成不同的成本曲线。

# %% [markdown]
# <a id="normalize-a-futures-contract-example"></a>
#
# ### 统一一个期货合约示例的成本口径

# %%
FUTURES_QUANTITY = 10
FUTURES_PRICE = 4_000.0
FUTURES_MULTIPLIER = 50.0
futures_notional = FUTURES_QUANTITY * FUTURES_PRICE * FUTURES_MULTIPLIER
futures_commission = futures_commission_model.calculate(
    "ES", FUTURES_QUANTITY, FUTURES_PRICE, multiplier=FUTURES_MULTIPLIER
)
futures_commission_bps = futures_commission / futures_notional * 10_000
# 显示文字：**期货示例**：`{FUTURES_QUANTITY}` 张合约，价格 `{FUTURES_PRICE:,.0f}` 美元，乘数 `{FUTURES_MULTIPLIER:,.0f}` 美元，代表的名义金额为 **`{futures_notional:,.0f}` 美元**。按合约张数收费时，佣金为 **`{futures_commission:,.2f}` 美元**，即**单向 `{futures_commission_bps:.2f}` 个基点**。
display(
    Markdown(
        f"**Futures example**: {FUTURES_QUANTITY} contracts at "
        f"${FUTURES_PRICE:,.0f} with a ${FUTURES_MULTIPLIER:,.0f} multiplier "
        f"represent **${futures_notional:,.0f}** of notional. The per-contract "
        f"schedule charges **${futures_commission:,.2f}**, or "
        f"**{futures_commission_bps:.2f} bps one way**."
    )
)

# %% [markdown]
# <a id="2-slippage-model-taxonomy"></a>
#
# ## 2. 滑点模型分类
#
# 多数滑点模型返回每单位价格的调整量。`SpreadSlippage` 默认将输入视作完整报价价差，每一侧计收半个价差。`FuturesSlippage` 返回美元总额，因此与按参与率展示的每单位滑点曲线分开处理。

# %%
per_unit_slippage_models = {
    "NoSlippage": NoSlippage(),
    "Fixed ($0.01)": FixedSlippage(amount=0.01),
    "Spread ($0.04 full)": SpreadSlippage(spread=0.04),
    "Percentage (10bp)": PercentageSlippage(rate=0.001),
    "VolumeShare (0.1)": VolumeShareSlippage(impact_factor=0.1),
}
futures_slippage_model = FuturesSlippage(slippage_points=0.25)
slippage_models = {**per_unit_slippage_models, "FuturesSlippage": futures_slippage_model}

SLIPPAGE_PRICE = 100.0
BAR_VOLUME = 1_000_000
PARTICIPATION_RATES = [0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20]

slippage_rows = []
for name, model in per_unit_slippage_models.items():
    for participation in PARTICIPATION_RATES:
        quantity = BAR_VOLUME * participation
        adjustment = model.calculate("TEST", quantity, SLIPPAGE_PRICE, BAR_VOLUME)
        slippage_rows.append(
            {
                "model": name,
                "participation": participation,
                "adjustment": adjustment,
                "cost_bps": adjustment / SLIPPAGE_PRICE * 10_000,
            }
        )
slippage_df = pl.DataFrame(slippage_rows)

# %% [markdown]
# <a id="compare-per-unit-slippage-profiles"></a>
#
# ### 比较每单位滑点曲线

# %%
slippage_styles = {
    name: (color, dash)
    for (name, _model), color, dash in zip(
        per_unit_slippage_models.items(), profile_colors, profile_dashes, strict=True
    )
}
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["Participation-invariant assumptions", "Volume-share response"],
    horizontal_spacing=0.15,
)
for name in ["NoSlippage", "Fixed ($0.01)", "Spread ($0.04 full)", "Percentage (10bp)"]:
    subset = slippage_df.filter(pl.col("model") == name)
    color, dash = slippage_styles[name]
    fig.add_trace(
        go.Scatter(
            x=subset["participation"].to_list(),
            y=subset["cost_bps"].to_list(),
            name=name,
            mode="lines+markers",
            line=dict(color=color, dash=dash),
            hovertemplate="Participation: %{x:.1%}<br>Slippage: %{y:.2f} bps"
            "<extra>%{fullData.name}</extra>",
        ),
        row=1,
        col=1,
    )

# %% [markdown]
# <a id="add-the-participation-sensitive-panel"></a>
#
# ### 添加对参与率敏感的分图
#
# 按百分比计算的水平线提供固定 10 个基点的参考，与按成交量份额变化的曲线并列，便于看清二者计算所得的交点。

# %%
for name in ["Percentage (10bp)", "VolumeShare (0.1)"]:
    subset = slippage_df.filter(pl.col("model") == name)
    color, dash = slippage_styles[name]
    fig.add_trace(
        go.Scatter(
            x=subset["participation"].to_list(),
            y=subset["cost_bps"].to_list(),
            name=name,
            mode="lines+markers",
            line=dict(color=color, dash=dash),
            showlegend=name == "VolumeShare (0.1)",
            hovertemplate="Participation: %{x:.1%}<br>Slippage: %{y:.2f} bps"
            "<extra>%{fullData.name}</extra>",
        ),
        row=1,
        col=2,
    )
# 显示文字：订单参与率
fig.update_xaxes(title_text="Order participation", tickformat=".0%", row=1, col=1)
fig.update_xaxes(title_text="Order participation", tickformat=".0%", row=1, col=2)
# 显示文字：单向滑点（基点）
fig.update_yaxes(title_text="One-way slippage (bps)", range=[-0.5, 11.5], row=1, col=1)
fig.update_yaxes(title_text="One-way slippage (bps)", row=1, col=2)
# 显示文字：不同滑点模型下，单向滑点随订单参与率的变化
fig.update_layout(
    title="One-way slippage against order participation, by slippage model",
    height=450,
    legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
    margin=dict(b=95),
)
# 显示文字：两幅分图共用图例，都以订单参与率为横轴、单向滑点为纵轴。左图中四种模型在整个参与率范围内各形成一条水平线，高度各不相同，其中最低一条沿零轴延伸。右图中成交量占比模型随参与率陡峭上升，近乎线性，最终比旁边用作参照的固定百分比线高出一个数量级。
show_plotly_with_alt(
    fig,
    "Two panels of one-way slippage against order participation, sharing a legend. In the left "
    "panel four models each draw a flat horizontal line across the whole participation range, at "
    "four different levels, the lowest of them lying along the zero axis. In the right panel the "
    "volume-share model rises steeply and almost linearly with participation, reaching an order "
    "of magnitude above the flat percentage line drawn beside it for reference.",
)

# %% [markdown]
# **观察结果**：固定滑点、按价差和按百分比估算的滑点都不随行情柱参与率变化。成交量占比模型会响应参与率，因此在价格和市场成交量相同而订单变大时，图中只有这一条曲线发生变化。

# %%
# `FuturesSlippage` 返回美元总额，而非每单位价格调整量。
futures_slippage = futures_slippage_model.calculate(
    "ES", FUTURES_QUANTITY, FUTURES_PRICE, multiplier=FUTURES_MULTIPLIER
)
futures_slippage_bps = futures_slippage / futures_notional * 10_000
volume_share_crossover = (
    per_unit_slippage_models["Percentage (10bp)"].rate
    / per_unit_slippage_models["VolumeShare (0.1)"].impact_factor
)
# 显示文字：**期货示例**：`{FUTURES_QUANTITY}` 张合约每张滑点为 `{futures_slippage_model.slippage_points:.2f}` 点，对应成本 **`{futures_slippage:,.2f}` 美元**，即**单向 `{futures_slippage_bps:.2f}` 个基点**。在每单位滑点图中，当**参与率为 `{volume_share_crossover:.1%}`** 时，成交量占比模型的滑点与固定百分比假设的 10 个基点相等。
display(
    Markdown(
        f"**Futures example**: {FUTURES_QUANTITY} contracts with "
        f"{futures_slippage_model.slippage_points:.2f} points of slippage cost "
        f"**${futures_slippage:,.2f}**, or **{futures_slippage_bps:.2f} bps one way**. "
        f"In the per-unit profile, volume-share slippage meets the 10 bps "
        f"percentage assumption at **{volume_share_crossover:.1%} participation**."
    )
)

# %% [markdown]
# **观察结果**：合约乘数可将很小的价格点数变动换算为美元总额。要比较期货成本与按基点计收的费率，必须先明确合约张数、价格点数和乘数的单位。

# %% [markdown]
# <a id="3-asset-class-cost-configurations"></a>
#
# ## 3. 各资产类别的成本配置
#
# 这里定义四套单向示例成本。每行都是按该类别实际计量单位设定的独立情景。不能因此认为各市场使用相同的订单规模，也不能将这些假设当作对某个经纪商或交易场所的估计。

# %%
asset_class_configs = {
    "US Equities (retail)": {
        "commission": PerShareCommission(per_share=0.005, minimum=1.0),
        "slippage": PercentageSlippage(rate=0.0005),
        "trade_qty": 200,
        "trade_price": 150.0,
        "trade_volume": 2_000_000,
        "description": "Illustrative per-share fee with percentage slippage",
    },
    "ETFs (institutional)": {
        "commission": PercentageCommission(rate=0.0003),
        "slippage": VolumeShareSlippage(impact_factor=0.05),
        "trade_qty": 1000,
        "trade_price": 300.0,
        "trade_volume": 10_000_000,
        "description": "Low percentage fee, volume-dependent impact",
    },
    "CME Futures (ES)": {
        "commission": FuturesCommission(per_block=2.25),
        "slippage": FuturesSlippage(slippage_points=0.25),
        "multiplier": 50.0,  # ES 合约乘数（每点 50 美元）
        "trade_qty": 5,
        "trade_price": 5000.0,
        "trade_volume": 50_000,
        "description": "Illustrative per-contract fee and one-tick slippage",
    },
    "Crypto (spot)": {
        "commission": PercentageCommission(rate=0.001),
        "slippage": PercentageSlippage(rate=0.002),
        "trade_qty": 0.5,
        "trade_price": 40_000.0,
        "trade_volume": 500,
        "description": "Illustrative percentage fee and slippage",
    },
}

# %% [markdown]
# <a id="compute-one-way-costs-for-each-asset-class"></a>
#
# ### 计算各资产类别的单向成本


# %%
def asset_class_cost_row(asset_class: str, cfg: dict) -> dict:
    # 中文说明
    # 依照相应计量单位，用单向成本组合评估一笔有代表性的交易。
    """Evaluate one representative trade under a unit-aware one-way cost stack."""
    qty = cfg["trade_qty"]
    price = cfg["trade_price"]
    vol = cfg["trade_volume"]
    multiplier = cfg.get("multiplier", 1.0)
    trade_value = abs(qty * price * multiplier)
    if trade_value <= 0:
        raise ValueError("trade notional must be positive")

    commission_model = cfg["commission"]
    if isinstance(commission_model, FuturesCommission):
        commission = commission_model.calculate("TEST", qty, price, multiplier=multiplier)
    else:
        commission = commission_model.calculate("TEST", qty, price)

    slippage_model = cfg["slippage"]
    if isinstance(slippage_model, FuturesSlippage):
        slippage = slippage_model.calculate("TEST", qty, price, vol, multiplier=multiplier)
    else:
        slippage = slippage_model.calculate("TEST", qty, price, vol) * abs(qty)

    total = commission + slippage
    total_bps = total / trade_value * 10_000
    return {
        "asset_class": asset_class,
        "trade_value": trade_value,
        "commission": commission,
        "slippage": slippage,
        "commission_bps": commission / trade_value * 10_000,
        "slippage_bps": slippage / trade_value * 10_000,
        "total": total,
        "total_bps": total_bps,
        "description": cfg["description"],
    }


# %% [markdown]
# <a id="evaluate-the-four-illustrative-tickets"></a>
#
# ### 评估四笔示例订单
#
# 对每笔交易的佣金模型和滑点模型各调用一次，因此输出是该笔交易的单向成本，没有计入往返的另一侧。

# %%
rows = [asset_class_cost_row(asset_class, cfg) for asset_class, cfg in asset_class_configs.items()]

# %% [markdown]
# **解读**：四行结果将抽象模型转换成按各自原生单位计量的情景。按各分项的占比比较，可以避免总基点数最大的成本组合遮蔽其他较小组合的内部构成。

# %%
slippage_dominant = sum(row["slippage_bps"] > row["commission_bps"] for row in rows)
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=[r["asset_class"] for r in rows],
        y=[r["commission_bps"] / r["total_bps"] * 100 for r in rows],
        name="Commission share",
        marker_color=COLORS["blue"],
        marker_pattern_shape="/",
        customdata=[[r["commission_bps"], r["total_bps"]] for r in rows],
        hovertemplate="Commission: %{customdata[0]:.2f} bps"
        "<br>One-way total: %{customdata[1]:.2f} bps<extra></extra>",
    )
)
_ = fig.add_trace(
    go.Bar(
        x=[r["asset_class"] for r in rows],
        y=[r["slippage_bps"] / r["total_bps"] * 100 for r in rows],
        name="Slippage share",
        marker_color=COLORS["amber"],
        marker_pattern_shape="x",
        customdata=[[r["slippage_bps"], r["total_bps"]] for r in rows],
        hovertemplate="Slippage: %{customdata[0]:.2f} bps"
        "<br>One-way total: %{customdata[1]:.2f} bps<extra></extra>",
    )
)

# %% [markdown]
# <a id="label-native-unit-totals"></a>
#
# ### 标注各情景对应的成本总量
#
# 柱高比较成本构成，直接标注则保留各情景的单向总基点数，避免成本最大的市场压缩其他情景的显示空间。

# %%
for row in rows:
    # 显示文字：合计 `{row['total_bps']:.2f}` 个基点
    fig.add_annotation(
        x=row["asset_class"],
        y=103,
        text=f"{row['total_bps']:.2f} bps total",
        showarrow=False,
        font=dict(color=COLORS["neutral"], size=10),
    )
# 显示文字：各资产类别单向成本中滑点与佣金所占的比例
# 显示文字：各资产类别的示例成本组合
# 显示文字：占单向总成本的比例（%）
fig.update_layout(
    title="Slippage and commission shares of one-way cost, by asset class",
    xaxis_title="Illustrative asset-class stack",
    yaxis_title="Share of one-way total cost (%)",
    yaxis_range=[0, 112],
    barmode="stack",
    height=430,
)
# 显示文字：四个资产类别各对应一根堆叠柱，每根都占满纵轴高度，分为滑点份额与佣金份额。柱顶上方标注单向总成本的基点数。四组中有三组的滑点占比更大，其中一组几乎整根柱都是滑点；机构 ETF 情景恰好相反，佣金占据几乎整根柱，顶部仅有很薄一层滑点。
show_plotly_with_alt(
    fig,
    "Four stacked bars, one per asset-class stack, each running the full height of the axis and "
    "split between a slippage share and a commission share, with the one-way total in basis "
    "points annotated above each bar. Slippage is the larger share in three of the four stacks "
    "and is nearly the whole bar in one of them; the institutional ETF stack reverses that, with "
    "commission taking nearly the whole bar and only a sliver of slippage capping it.",
)

# %%
# 显示文字：**成本构成**：在这 **`{len(rows)}`** 套示例成本中，有 **`{slippage_dominant}`** 套的滑点占比较高。
display(
    Markdown(
        f"**Composition**: slippage is the larger share in **{slippage_dominant} of "
        f"{len(rows)}** of these illustrative stacks."
    )
)

# %% [markdown]
# **观察结果**：确定应先排查哪一项，要看各自的成本构成，而非跨市场比较总量。滑点占主导时应检查执行过程；费用占主导时应检查经纪商或交易场所的收费方案。

# %% [markdown]
# <a id="4-pl-sensitivity-does-model-choice-matter"></a>
#
# ## 4. 盈亏敏感性：模型选择是否重要？
#
# 在一项对流动性较好 ETF 按月调仓的动量策略中，对每种适用股票的佣金模型运行同一套动量规则。价格面板来自人工选定的 ETF 标的池，包含真实的日频 OHLCV（开、高、低、收和成交量）。固定标的池没有按历史时点重建成分，因此受幸存者偏差和选择偏差限制。这里没有留出集，也未做模型选择，因此结果用于展示成本机制，不能视为无偏的策略表现估计。

# %% [markdown]
# <a id="load-the-real-etf-price-panel"></a>
#
# ### 加载真实 ETF 价格面板

# %%
loaded_prices_df = (
    load_etfs(symbols=ETF_SYMBOLS, start_date=START_DATE, end_date=END_DATE)
    .select("timestamp", "symbol", "open", "high", "low", "close", "volume")
    .sort("symbol", "timestamp")
)
dates = loaded_prices_df["timestamp"].unique().sort()[:N_BARS]
test_prices_df = loaded_prices_df.filter(pl.col("timestamp").is_in(dates.implode()))

# %% [markdown]
# <a id="validate-the-canonical-panel"></a>
#
# ### 检查标准面板

# %%
SYMBOLS = sorted(test_prices_df["symbol"].unique().to_list())
assert set(SYMBOLS) == set(ETF_SYMBOLS), (
    f"loaded universe {SYMBOLS} does not match requested {ETF_SYMBOLS}; "
    "a missing symbol would silently change the experiment"
)
assert test_prices_df.height > 0, "the ETF panel is empty"
assert test_prices_df.unique(subset=["symbol", "timestamp"]).height == test_prices_df.height
assert test_prices_df.null_count().select(pl.sum_horizontal(pl.all())).item() == 0
for price_column in ["open", "high", "low", "close"]:
    assert test_prices_df.select((pl.col(price_column) > 0).all()).item()
assert test_prices_df.select(
    (pl.col("high") >= pl.max_horizontal("open", "low", "close")).all()
).item()
assert test_prices_df.select(
    (pl.col("low") <= pl.min_horizontal("open", "high", "close")).all()
).item()
assert test_prices_df.select((pl.col("volume") >= 0).all()).item()
coverage = test_prices_df.group_by("symbol").agg(n_sessions=pl.col("timestamp").n_unique())
assert coverage["n_sessions"].n_unique() == 1
assert coverage["n_sessions"][0] == len(dates)
assert test_prices_df.height == len(SYMBOLS) * len(dates)
# 显示文字：已加载平衡面板，共 **`{test_prices_df.height:,}` 行**、**`{len(SYMBOLS)}` 只固定 ETF**、**`{len(dates):,}` 个交易时段**，日期从 **`{dates.min()}`** 至 **`{dates.max()}`**。标准键唯一，OHLCV 字段完整，价格均为正，成交量均非负。
display(
    Markdown(
        f"Loaded a balanced panel of **{test_prices_df.height:,} rows**, "
        f"**{len(SYMBOLS)} fixed ETFs**, and **{len(dates):,} sessions** from "
        f"**{dates.min()}** through **{dates.max()}**. Canonical keys are unique, "
        "OHLCV values are complete, prices are positive, and volume is nonnegative."
    )
)

# %% [markdown]
# <a id="momentum-based-rebalance-targets"></a>
#
# ### 基于动量的调仓目标
#
# 信号使用实际的历史动量规则：每个调仓日，按过去 `MOMENTUM_LOOKBACK` 个交易日的收益率对 ETF 排名，等权持有前三只。收盘时点 $t$ 的信号只用到不晚于 $t$ 的收盘价。`NEXT_BAR` 在该日收盘后将目标排队，在 $t+1$ 开盘时成交。提前计算确定性的目标不会改变事件的先后顺序。


# %%
momentum = test_prices_df.with_columns(
    mom=pl.col("close").pct_change(MOMENTUM_LOOKBACK).over("symbol")
)

# %% [markdown]
# <a id="convert-the-trailing-rule-into-cadence-specific-targets"></a>
#
# ### 将历史动量规则转换成各调仓节奏的目标
#
# 每种节奏取不同的决策日，因此产生不同持仓和交易路径。各组共用同一规则，但实际实现的信号路径不同。


# %%
def make_weight_dict(step: int) -> dict:
    # 中文说明
    # 按指定调仓节奏，生成历史动量前三只 ETF 的等权目标。
    """Equal-weight top-3-by-trailing-momentum targets at the requested cadence."""
    weights = {}
    for ts in dates.gather_every(step):
        ranked = (
            momentum.filter((pl.col("timestamp") == ts) & pl.col("mom").is_not_null())
            .sort("mom", descending=True)
            .head(3)
        )
        if ranked.height == 3:
            weights[ts] = {symbol: 1.0 / 3 for symbol in ranked["symbol"].to_list()}
    return weights


# %% [markdown]
# <a id="monthly-targets-for-the-base-sensitivity-test"></a>
#
# ### 基础敏感性测试的每月调仓目标

# %%
weight_dict = make_weight_dict(21)


# %% [markdown]
# <a id="5-monthly-rebalance-sensitivity-harness"></a>
#
# ## 5. 每月调仓的敏感性测试框架
#
# 将成本模型接入一个最简回测，使比较从逐笔交易的成本计算延伸到实际模拟出的组合结果。


# %%
class SimpleStrategy(Strategy):
    # 中文说明
    # 由预先计算的权重字典驱动的调仓策略。
    """Rebalance strategy driven by a pre-computed weight dict."""

    def __init__(self, weight_dict):
        self.executor = TargetWeightExecutor(
            config=RebalanceConfig(
                min_trade_value=100.0,
                min_weight_change=0.005,
                allow_fractional=True,
            )
        )
        self._weights = weight_dict

    def on_data(self, timestamp, data, context, broker):
        if timestamp not in self._weights:
            return
        # 将目标限制为本根行情柱数据中实际出现的标的。其他意外异常应当显式抛出，以免被掩盖。
        targets = {a: w for a, w in self._weights[timestamp].items() if a in data}
        if targets:
            self.executor.execute(targets, data, broker)


# %% [markdown]
# <a id="define-the-equity-compatible-commission-variants"></a>
#
# ### 定义适用股票交易的佣金方案
#
# 由于这些交易的单位是 ETF 股数，因此不纳入按期货合约计费的模型。各方案保持滑点和所有策略输入一致。

# %%
commission_tests = dict(equity_commission_models)

# %% [markdown]
# <a id="configure-next-open-execution"></a>
#
# ### 设置在下一次开盘时执行

# %%
base_config = BacktestConfig(
    initial_cash=INITIAL_CASH,
    slippage_rate=0.0005,
    execution_mode=ExecutionMode.NEXT_BAR,
)

# %% [markdown]
# <a id="execute-one-cost-model-variant"></a>
#
# ### 运行一套成本模型
#
# 基于 $t$ 日收盘价确定的目标在 `on_data()` 中提交，并在 $t+1$ 日开盘成交。无论采用何种收费方案，该函数都返回同样的四个诊断指标。


# %%
def run_backtest_variant(weight_dict: dict, commission_model, config: BacktestConfig) -> dict:
    # 中文说明
    # 使用一种佣金模型执行这一简单策略。
    """Execute the simple strategy under one commission model."""
    feed = DataFeed(prices_df=test_prices_df)
    strategy = SimpleStrategy(weight_dict)
    engine = Engine(feed=feed, strategy=strategy, config=config)
    engine.broker.commission_model = commission_model
    result = engine.run()
    return {
        "sharpe": float(result.metrics.get("sharpe", 0.0)),
        "total_return": float(result.equity.total_return),
        "total_commission": float(sum(t.fees for t in result.trades)),
        "n_trades": len(result.trades),
    }


# %% [markdown]
# <a id="run-the-monthly-rebalance-cost-comparison"></a>
#
# ### 运行按月调仓的成本比较

# %%
pnl_results = {}
for name, comm_model in commission_tests.items():
    pnl_results[name] = run_backtest_variant(weight_dict, comm_model, base_config)

# %% [markdown]
# **观察结果**：在固定月度规则内，这一比较单独考察了佣金计算。将鼠标悬停即可查看收益、费用和交易笔数，不必在终端表格里重复列出相同结果。

# %%
sharpe_vals = [v["sharpe"] for v in pnl_results.values()]
names = list(pnl_results.keys())
sharpe_range = max(sharpe_vals) - min(sharpe_vals)
x_padding = max(sharpe_range * 0.4, 0.01)
monthly_customdata = [
    [metrics["total_return"], metrics["total_commission"], metrics["n_trades"]]
    for metrics in pnl_results.values()
]

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        y=names,
        mode="markers+text",
        x=sharpe_vals,
        marker=dict(
            color=profile_colors,
            size=11,
            symbol=["circle", "square", "diamond", "x", "triangle-up"],
        ),
        text=[f"{value:.4f}" for value in sharpe_vals],
        textposition="middle right",
        customdata=monthly_customdata,
        hovertemplate="Sharpe: %{x:.4f}<br>Return: %{customdata[0]:.2%}"
        "<br>Commission: $%{customdata[1]:,.0f}<br>Trades: %{customdata[2]:,.0f}<extra></extra>",
    )
)
# 显示文字：每月调仓时各佣金模型的净夏普比率
# 显示文字：净夏普比率
# 显示文字：佣金模型
fig.update_layout(
    title="Net Sharpe by commission model, monthly rebalancing",
    xaxis_title="Net Sharpe ratio",
    yaxis_title="Commission model",
    xaxis_range=[min(sharpe_vals) - x_padding, max(sharpe_vals) + x_padding],
    height=420,
    showlegend=False,
    margin=dict(l=175),
)
# 显示文字：点图每行对应一种佣金模型，用不同形状和颜色的标记表示净夏普比率，并直接标注数值。所有模型在夏普比率轴上只占很窄的一段：零佣金与按股收费两行位于最右端，几乎无法区分；按百分比收费的行最靠左；阶梯和组合收费位于中间。
show_plotly_with_alt(
    fig,
    "A dot plot of net Sharpe by commission model, one row per model, each marker a different "
    "shape and colour and labelled with its value. The whole set spans a narrow range of the "
    "Sharpe axis: the no-commission and per-share rows sit at the right-hand end and are almost "
    "indistinguishable from one another, the percentage row sits furthest left, and the tiered "
    "and combined rows fall between them.",
)

# %% [markdown]
# <a id="read-the-monthly-sensitivity"></a>
#
# ### 解读月度调仓的敏感性

# %%
# 显示文字：在这个包含 **`{len(SYMBOLS)}` 只 ETF**、覆盖 **`{len(dates):,}` 个交易时段**的示例中，按月调仓时，`{len(commission_tests)}` 套适用于股票交易的佣金方案所得净夏普比率的最高值与最低值相差 **`{sharpe_range:.4f}`**。该差值仅描述这一固定面板和调仓规则下的结果，不能用来估计样本外表现。
display(
    Markdown(
        f"Across the {len(commission_tests)} equity-compatible schedules, "
        f"monthly net Sharpe spans "
        f"**{sharpe_range:.4f}** on this **{len(SYMBOLS)}-ETF**, "
        f"**{len(dates):,}-session** demonstration. This magnitude describes the "
        "fixed panel and rule; it is not an out-of-sample performance estimate."
    )
)

# %% [markdown]
# **机制**：用夏普比率的极差将月度比较浓缩为一个数值。其大小只适用于这个固定的动量面板，不代表佣金模型敏感度的一般规律。本节的重点在于计算机制：按百分比及阶梯收费的结构按交易名义金额累积费用，按股收费则随股数增加。两者的差距取决于价格水平和交易规模，而非只取决于调仓频率。更换标的池或订单规模结构后，相对排名也会变化，因此这个极差说明的是机制，不能把数值直接移植到其他场景。

# %% [markdown]
# <a id="6-cadence-sensitivity"></a>
#
# ## 6. 调仓节奏敏感性
#
# 按每日、每周和每 21 个交易时段三种节奏应用同一历史动量规则。不同节奏对应不同的取样日期、目标和交易。因此，这里比较给定规则结合各调仓节奏所产生的路径，没有将毛收益序列固定。

# %%
cadences = {"daily": 1, "weekly": 5, "monthly": 21}
cadence_weights = {label: make_weight_dict(days) for label, days in cadences.items()}

# %% [markdown]
# <a id="select-the-fee-contrast"></a>
#
# ### 选择用于对照的费率
#
# 零佣金提供基准，另设按百分比收取 10 个基点佣金的方案，单独观察同一收费规则沿不同调仓节奏的交易路径如何累积。

# %%
test_models = {
    "NoCommission": NoCommission(),
    "Percentage (10bp)": PercentageCommission(rate=0.001),
}

# %% [markdown]
# <a id="run-the-frequency-sensitivity-grid"></a>
#
# ### 运行调仓频率敏感性网格

# %%
freq_results = {}
freq_config = BacktestConfig(
    initial_cash=INITIAL_CASH,
    slippage_rate=0.0005,
    execution_mode=ExecutionMode.NEXT_BAR,
)

for cadence_name in cadences:
    for model_name, comm_model in test_models.items():
        key = f"{cadence_name}/{model_name}"
        result = run_backtest_variant(cadence_weights[cadence_name], comm_model, freq_config)
        freq_results[key] = {
            "cadence": cadence_name,
            "model": model_name,
            "sharpe": result["sharpe"],
            "total_commission": result["total_commission"],
            "n_trades": result["n_trades"],
        }

# %% [markdown]
# **解读**：网格中固定动量公式和执行约定，只改变决策日期。如果较快节奏下，计费与免费之间的夏普比率差距更大，这反映了该路径产生的额外交易。

# %% [markdown]
# **观察结果**：本例中，每日调仓是高换手情景。结论只适用于测试过的三种节奏，本笔记本未将结果外推至日内或季度策略。

# %%
daily_spread = abs(
    freq_results["daily/Percentage (10bp)"]["sharpe"] - freq_results["daily/NoCommission"]["sharpe"]
)
monthly_spread = abs(
    freq_results["monthly/Percentage (10bp)"]["sharpe"]
    - freq_results["monthly/NoCommission"]["sharpe"]
)
amplification = daily_spread / monthly_spread if monthly_spread > 0 else float("inf")
cadence_labels = list(cadences)
frequency_styles = [
    ("NoCommission", COLORS["blue"], "circle", "solid"),
    ("Percentage (10bp)", COLORS["amber"], "square", "dash"),
]
frequency_series = {
    model_name: {
        "sharpe": [freq_results[f"{cadence}/{model_name}"]["sharpe"] for cadence in cadences],
        "commission": [
            freq_results[f"{cadence}/{model_name}"]["total_commission"] for cadence in cadences
        ],
    }
    for model_name in test_models
}

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["Net Sharpe", "Total Commission"],
    horizontal_spacing=0.18,
)

# %% [markdown]
# <a id="plot-the-sharpe-paths"></a>
#
# ### 绘制夏普比率路径

# %%
for model_name, color, symbol, dash in frequency_styles:
    sharpes = frequency_series[model_name]["sharpe"]
    fig.add_trace(
        go.Scatter(
            x=cadence_labels,
            y=sharpes,
            name=model_name,
            mode="lines+markers+text",
            line=dict(color=color, dash=dash),
            marker=dict(symbol=symbol, size=8),
            text=[f"{value:.3f}" for value in sharpes],
            textposition="top center",
        ),
        row=1,
        col=1,
    )

# %% [markdown]
# <a id="add-dollar-fees-and-complete-the-layout"></a>
#
# ### 添加美元费用，完成布局
#
# 第二幅图使用独立的美元刻度。两图使用同样的调仓节奏标签对齐路径，这不表示夏普比率和费用在数值大小上可以直接比较。

# %%
for model_name, color, symbol, dash in frequency_styles:
    commissions = frequency_series[model_name]["commission"]
    fig.add_trace(
        go.Scatter(
            x=cadence_labels,
            y=commissions,
            name=model_name,
            mode="lines+markers+text",
            line=dict(color=color, dash=dash),
            marker=dict(symbol=symbol, size=8),
            text=[f"${value:,.0f}" for value in commissions],
            textposition="top center",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
# 显示文字：夏普比率
fig.update_yaxes(title_text="Sharpe Ratio", row=1, col=1)
# 显示文字：佣金总额（美元）
fig.update_yaxes(title_text="Total commission ($)", title_standoff=12, row=1, col=2)
# 显示文字：调仓节奏
fig.update_xaxes(title_text="Rebalance cadence", row=1, col=1)
fig.update_xaxes(title_text="Rebalance cadence", row=1, col=2)
# 显示文字：各调仓节奏的净夏普比率和佣金总额
fig.update_layout(
    height=480,
    title="Net Sharpe and total commission by rebalance cadence",
    legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="center", x=0.5),
    margin=dict(b=100, t=100),
)
# 显示文字：两张分图都以从每日到每月的调仓节奏为横轴，对照零佣金与百分比佣金两条路径，并标注每个点。夏普比率图中，两条路径向月度调仓方向一同上升，彼此间距逐渐收窄。佣金图中，零佣金路径始终位于零线上，收费路径则从每日调仓时的高位陡降。因此两图所示变化彼此呼应。
show_plotly_with_alt(
    fig,
    "Two panels against rebalance cadence, from daily to monthly, comparing a no-commission "
    "path with a percentage-fee path, every point labelled. In the Sharpe panel both paths rise "
    "towards monthly cadence and the gap between them closes as they go. In the commission "
    "panel the no-commission path is flat on zero while the fee path falls steeply from its "
    "daily value, so the two panels move in step.",
)

# %% [markdown]
# **观察结果**：在每日交易路径上，美元费用与夏普比率差距同步扩大。这张图并不表示，在这一固定样本比较之外，每节省一个基点的费用都会线性地转化为夏普比率的提升。

# %%
# 显示文字：在这些节奏各异的交易路径上，10 个基点的佣金方案使每日调仓的夏普比率变化 **`{daily_spread:.4f}`**，使每 21 个交易时段调仓的夏普比率变化 **`{monthly_spread:.4f}`**，前者为后者的 **`{amplification:.1f}` 倍**。
display(
    Markdown(
        f"The 10 bps commission schedule changes Sharpe by **{daily_spread:.4f}** "
        f"at daily cadence and **{monthly_spread:.4f}** at 21-session cadence, "
        f"a **{amplification:.1f}x** ratio on these cadence-specific paths."
    )
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾

# %%
model_count = len(commission_models) + len(slippage_models)
# 显示文字：- **完整分类**：配置字典共覆盖 **`{len(commission_models)}` 种佣金模型**与 **`{len(slippage_models)}` 种滑点模型**，**合计 `{model_count}` 种**。
# - **先区分单位**：股数、合约张数、完整价差、半价差、每单位调整量以及美元总额不能混用。
# - **月度敏感度取决于样本**：在固定 ETF 面板上，佣金模型选择造成的夏普比率差为 **`{sharpe_range:.4f}`**。
# - **调仓节奏改变交易路径**：本例中，每日调仓因佣金造成的夏普比率差距是每 21 个交易时段调仓的 **`{amplification:.1f}` 倍**。这一结果不足以外推到日内或季度调仓。
# - **部署前需实测**：将每个示例费用、价差和冲击输入替换为策略在交易场所实际可获得的执行条件。
#
# **书中位置**：第 18 章第 18.2–18.4 节讨论成本分类、市场冲击与交易节奏。
#
# **下一步**：面向执行的接口见 [`06_ml4t_execution_demo`](06_ml4t_execution_demo.ipynb)。
display(
    Markdown(
        f"- **Complete taxonomy**: the configured dictionaries cover "
        f"**{len(commission_models)} commission** and "
        f"**{len(slippage_models)} slippage** models, **{model_count} total**.\n"
        "- **Units come first**: shares, contracts, full spread, half-spread, "
        "per-unit adjustments, and total dollars are not interchangeable.\n"
        f"- **Monthly sensitivity is sample-specific**: commission choice moves "
        f"Sharpe by **{sharpe_range:.4f}** on the fixed ETF panel.\n"
        f"- **Cadence changes the trade path**: the daily fee-induced Sharpe gap "
        f"is **{amplification:.1f}x** the 21-session gap here, without supporting "
        "an intraday or quarterly extrapolation.\n"
        "- **Deployment requires measurement**: replace every illustrative fee, "
        "spread, and impact input with the strategy's executable venue terms.\n\n"
        "**Book**: Chapter 18, Sections 18.2-18.4 cover cost taxonomy, impact, "
        "and cadence.\n\n"
        "**Next**: See [`06_ml4t_execution_demo`](06_ml4t_execution_demo.ipynb) "
        "for the execution-facing API."
    )
)
