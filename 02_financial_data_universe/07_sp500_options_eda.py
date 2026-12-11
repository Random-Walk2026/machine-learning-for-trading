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
# <a id="sp-500-options-analytics"></a>
#
# # 标普 500 期权分析
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 选取 AlgoSeek 标普 500 期权分析数据集中 2020 年的 8 只标的股票做探索性数据分析（EDA），考察期权链结构、隐含波动率曲面和数据质量，并初步探究期权数据包含哪些预测信息，从而引出后续的期权案例研究。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 阅读期权链，找到行权价、到期日以及配对的看涨和看跌期权。
# - 构建并绘制隐含波动率微笑、期限结构和曲面。
# - 按隐含波动率（IV）求解是否收敛、希腊字母指标是否有效来筛选和清洗期权数据。
# - 在横截面上初步量化 IV 变化 → 未来收益率的关系。
#
# <a id="book-reference"></a>
#
# ## 对应书中章节
#
# §2.2「各资产类别的市场数据概览」中的衍生品部分。
#
# <a id="prerequisites"></a>
#
# ## 前提条件
#
# - 熟悉股票日频 OHLC 数据（`01_us_equities_eda`）。
# - 备有 `$ML4T_DATA_PATH/sp500_options/` 下用于 EDA 的 AlgoSeek 标普 500 期权 Parquet 文件
#   （8 只代表性标的股票：AAPL、AMZN、BA、GOOGL、JPM、KO、MSFT、XOM）。
# - 备有覆盖 2020 年同一时段的标普 500 成分股日线 Parquet 文件。
#
# 使用的数据加载函数：
#
# | 数据集 | 加载函数 | 覆盖范围 |
# |---------|--------|----------|
# | 标普 500 期权（EDA 子集） | `load_sp500_options_eda()` | 2020 年，8 只标的股票 |
# | 标普 500 成分股日线价格 | `load_sp500_daily_bars()` | 2020 年，相同的 8 只标的股票 |

# %%
# 中文说明
# 标普 500 期权分析——期权链结构、波动率曲面与数据质量。
"""S&P 500 Options Analytics — options chain structure, volatility surfaces, and data quality."""

from datetime import date

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_sp500_daily_bars, load_sp500_options_eda
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 参数声明
#
# 界定分析范围的参数都在这里声明，后文无需反复写出具体取值。读者通过一个单元格就能看清整个笔记本的分析范围，Papermill 也可以在持续集成（CI）时覆盖其中任一参数。
#
# 两个价内外程度区间的取值尤其值得说明。`ATM_BAND` 刻意设得很窄：平值隐含波动率本应取自单一行权价，放宽区间就会混入波动率微笑的影响。`CHAIN_BAND` 则足够宽，既能展示微笑的形状，又能避免由两翼远端的报价决定色阶范围，因为那些报价更新不及时，买卖价差也极大。

# %% tags=["parameters"]
START_DATE = "2020-01-01"
END_DATE = "2020-12-31"
DAILY_START_DATE = "2020-01-01"

# 价内外程度（行权价 / 现货价）的区间。
ATM_BAND = (0.98, 1.02)
CHAIN_BAND = (0.7, 1.3)

# 预测信息一节计算未来收益率的期限，以交易日计。
FORWARD_DAYS = 5

# 超过这一期限的到期日另行绘图，不与包含更多行权价的近期到期期权链并列展示。
SURFACE_MAX_DAYS = 180

# 价差一节刻意将范围扩展到 CHAIN_BAND 之外，因为该节研究的正是两翼的情况。
SPREAD_BAND = (0.5, 1.5)

# 价差汇总时将此区间定义为“接近平值”，超出区间的两侧均为“远离平值”。
WING_BAND = (0.9, 1.1)

# 价格低于此值的期权按最小报价单位逐档报价，价差主要受这一单位制约，因此据此算出的百分比价差更多反映最小报价单位的大小，而非流动性。
MIN_MID_PRICE = 0.10

# 标普 500 指数在 2020 年回撤期间的收盘低点日期。该日期来自外部记录，不是本笔记本的计算结果，因此直接声明。同图标出的 IV 峰值日期则*是计算得出的*，同时标出两者正是为了显示它们不在同一天。
SPX_TROUGH_DATE = "2020-03-23"

# %% [markdown]
# <a id="1-options-primer-for-ml-practitioners"></a>
#
# ## 1. 面向机器学习实践者的期权入门
#
# 在深入分析数据之前，先了解几个关键概念，看看期权数据与现货市场数据有何区别，又如何互为补充。
#
# <a id="what-is-an-option"></a>
#
# ### 什么是期权？
#
# 期权是一种**衍生品合约**，赋予持有人在指定日期（到期日）或之前按约定价格（行权价）买入或卖出标的资产的权利，但不要求持有人行权。
#
# | 类型 | 权利 | 获利条件 |
# |------|-------|-----------------|
# | **看涨期权** | 按行权价买入 | 标的价格升至行权价以上 |
# | **看跌期权** | 按行权价卖出 | 标的价格跌至行权价以下 |
#
# <a id="why-options-data-matters-for-ml"></a>
#
# ### 期权数据为何对机器学习重要
#
# 期权价格包含现货价格所不具备的**前瞻性信息**：
#
# 1. **隐含波动率（IV）** - 市场对未来波动率的预期
# 2. **IV 偏斜** - 市场对下行保护与上行保护的相对需求
# 3. **期限结构** - 市场预期如何随期限而变化
# 4. **希腊字母指标** - 量化风险敞口的敏感度指标
#
# 这些信息可用于预测：
# - 未来的已实现波动率
# - 标的价格走势（通过订单流或持仓情况）
# - 尾部风险事件（通过波动率偏斜）
#
# <a id="moneyness-in-at-and-out-of-the-money"></a>
#
# ### 价内外程度：实值、平值与虚值
#
# 价内外程度描述期权行权价与当前现货价的关系：
#
# | 价内外程度 | 看涨期权（行权价与现货价） | 看跌期权（行权价与现货价） | 特征 |
# |-----------|----------------------|---------------------|-----------------|
# | **ITM**（实值） | 行权价 < 现货价 | 行权价 > 现货价 | 具有内在价值 |
# | **ATM**（平值） | 行权价 ≈ 现货价 | 行权价 ≈ 现货价 | 时间价值最高 |
# | **OTM**（虚值） | 行权价 > 现货价 | 行权价 < 现货价 | 仅有时间价值 |
#
# 本笔记本用**行权价除以现货价**衡量价内外程度。比值等于一时为平值；小于一时，看涨期权为实值，看跌期权为虚值；大于一时则相反。
#
# <a id="option-value-components"></a>
#
# ### 期权价值的构成
#
# 期权价格可分解为内在价值（立即行权的收益）和时间价值（剩余部分，体现选择权的价值）：
#
# $$\text{Price} = \text{Intrinsic} + \text{Time}$$
#
# $$\text{Intrinsic}_{\text{call}} = \max(0,\; S - K), \qquad \text{Intrinsic}_{\text{put}} = \max(0,\; K - S)$$
#
# $$\text{Time} = \text{Price} - \text{Intrinsic}$$
#
# 时间价值反映以下因素：
# - 距离到期的剩余时间
# - 预期波动率（IV）
# - 利率和股息

# %% [markdown]
# <a id="2-dataset-overview"></a>
#
# ## 2. 数据集概览
#
# <a id="data-schema"></a>
#
# ### 数据字段
#
# | 字段 | 类型 | 说明 |
# |-------|------|-------------|
# | **标识字段** | | |
# | `timestamp` | Date | 交易日期（观测日期，日终快照） |
# | `symbol` | String | 标的股票代码（如“AAPL”、“MSFT”） |
# | `expiration` | Date | 期权到期日 |
# | `strike` | Float64 | 行权价，单位为美元 |
# | `call_put` | String | “C”表示看涨，“P”表示看跌 |
# | **价格** | | |
# | `bid` | Float64 | 收盘时的最优买价 |
# | `ask` | Float64 | 收盘时的最优卖价 |
# | `mid_price` | Float64 | 买卖中间价：(bid + ask) / 2 |
# | `underlying_price` | Float64 | 标的股票收盘价 |
# | **时间** | | |
# | `days_to_maturity` | Int32 | 距到期日的自然日数 |
# | **希腊字母指标** | | |
# | `delta` | Float64 | ∂V/∂S - 期权价格对标的价格的敏感度 |
# | `gamma` | Float64 | ∂²V/∂S² - Delta 对标的价格的敏感度 |
# | `theta` | Float64 | ∂V/∂t - 时间衰减（美元/天，通常为负） |
# | `vega` | Float64 | ∂V/∂σ - 对波动率的敏感度 |
# | `rho` | Float64 | ∂V/∂r - 对利率的敏感度 |
# | **波动率** | | |
# | `implied_vol` | Float64 | Black-Scholes 隐含波动率 |
# | `iv_convergence` | String | IV 求解器状态（质量指标） |
#
# <a id="iv-convergence-codes"></a>
#
# ### IV 收敛状态码
#
# `iv_convergence` 记录数据供应商的求解器如何得到每个隐含波动率，由这一字段决定哪些行可用。状态码由两部分组成：第一部分描述求解器面对的情况（`Converged` 表示报价正常，`SmallBid` 表示买价接近零，`IntrVal` 表示价格等于内在价值，`Failed` 表示完全无法求解）；如果直接求解失败，第二部分说明改用何种方式得到数值（`FlatExtrapol`、`LinInterp`，或依据看跌–看涨平价关系得到的 `PutCallPair`）。
#
# 下文直接从数据中读取实际出现的全部状态码，不在此逐一列出。只要供应商新增一个状态码，人工编写的状态码表就会过时，依赖它的读者便会按一套与文件不再相符的状态码筛选数据。
#
# 本笔记本仅使用 `Converged` 状态的记录进行分析。其余记录的数值来自外推、插值或配对期权的另一方，都不是直接根据本合约报价求出的隐含波动率。

# %%
options = load_sp500_options_eda(
    start_date=START_DATE,
    end_date=END_DATE,
    include_greeks=True,
)

# 显示文字：=== 标普 500 期权数据集 ===
print("=== S&P 500 Options Dataset ===")
# 显示文字：总行数：`{len(options):,}`
print(f"Total rows: {len(options):,}")
print(f"Columns: {len(options.columns)}")
# 显示文字：日期范围：`{options['timestamp'].min()}` 至 `{options['timestamp'].max()}`
print(f"Date range: {options['timestamp'].min()} to {options['timestamp'].max()}")
print(f"Underlyings: {sorted(options['symbol'].unique().to_list())}")

# %%
daily = load_sp500_daily_bars(
    symbols=sorted(options["symbol"].unique().to_list()),
    start_date=DAILY_START_DATE,
    end_date=END_DATE,
)

# 显示文字：=== 标普 500 成分股日线价格 ===
print("\n=== S&P 500 Daily Prices ===")
# 显示文字：总行数：`{len(daily):,}`
print(f"Total rows: {len(daily):,}")
print(f"Symbols: {daily['symbol'].n_unique()}")
# 显示文字：日期范围：`{daily['timestamp'].min()}` 至 `{daily['timestamp'].max()}`
print(f"Date range: {daily['timestamp'].min()} to {daily['timestamp'].max()}")

# %% [markdown]
# <a id="what-the-solver-actually-returned"></a>
#
# ### 求解器实际返回了哪些状态码

# %%
convergence_inventory = (
    options.group_by("iv_convergence")
    .len()
    .with_columns((100 * pl.col("len") / pl.sum("len")).alias("pct"))
    .sort("len", descending=True)
)
# 显示文字：此文件中不同 iv_convergence 状态码的数量：`{convergence_inventory.height}`
print(f"Distinct iv_convergence codes in this file: {convergence_inventory.height}")
# 显示文字：直接根据报价求解的行数占比：`{convergence_inventory.filter(pl.col('iv_convergence') == 'Converged')['pct'][0]:.2f}`%
print(
    f"Rows solved directly from the quote: "
    f"{convergence_inventory.filter(pl.col('iv_convergence') == 'Converged')['pct'][0]:.2f}%"
)
convergence_inventory

# %% [markdown]
# <a id="schema-preview"></a>
#
# ### 数据字段预览

# %%
options.head(3)

# %% [markdown]
# <a id="3-option-chain-structure"></a>
#
# ## 3. 期权链结构
#
# **期权链**是某一标的在某一天可交易的全部期权的集合。
# 它涵盖多个维度：
# - **行权价**：当前现货价上下的多个价格档位
# - **到期日**：从数天后到数年后的多个日期
# - **类型**：每个行权价与到期日组合下的看涨期权和看跌期权
#
# 由此形成一个 3D 网格：`(strike × expiration × call_put)`

# %%
# 每只标的股票每天有多少期权合约？期权链有多密集？
options_per_symbol = options.group_by(["timestamp", "symbol"]).agg(
    [
        pl.len().alias("n_options"),
        (pl.col("call_put") == "C").sum().alias("n_calls"),
        (pl.col("call_put") == "P").sum().alias("n_puts"),
        pl.col("strike").n_unique().alias("n_strikes"),
        pl.col("expiration").n_unique().alias("n_expirations"),
    ]
)

# 显示文字：=== 期权链密度（按标的股票、按日统计） ===
print("=== Option Chain Density (per symbol per day) ===")
options_per_symbol.select(["n_options", "n_strikes", "n_expirations"]).describe()

# %%
# 绘制期权链规模的分布图
fig = px.histogram(
    options_per_symbol.to_pandas(),
    x="n_options",
    nbins=50,
    title="Options per symbol per day",
    labels={"n_options": "Number of Options per Symbol/Day", "count": "Frequency"},
)
median_options = float(options_per_symbol["n_options"].median())
fig.add_vline(x=median_options, line_dash="dash", line_color=COLORS["negative"])
# 显示文字：中位数
fig.add_annotation(x=median_options, y=0.95, yref="paper", text="Median", showarrow=False)
fig.update_layout(showlegend=False)
# 显示文字：直方图展示每只标的股票在每个交易日的期权合约数量，竖直虚线标出中位数。大部分观测集中在一个宽峰内，右侧拖着长尾。
show_plotly_with_alt(
    fig,
    "A histogram of how many option contracts each underlying carries on each trading day, with a dashed vertical line marking the median. The bulk of the mass sits in a broad hump with a long tail to the right.",
)

# %% [markdown]
# <a id="one-chain-in-full-aapl"></a>
#
# ### 一条完整的期权链：AAPL
#
# 下面通过一条完整的期权链来了解其结构。

# %%
# 指定日期的 AAPL 期权
sample_date = options["timestamp"].max()
aapl_day = options.filter((pl.col("symbol") == "AAPL") & (pl.col("timestamp") == sample_date))

spot = aapl_day["underlying_price"][0]

# 显示文字：=== AAPL 期权链（`{sample_date}`） ===
print(f"=== AAPL Option Chain ({sample_date}) ===")
# 显示文字：标的价格：$`{spot:.2f}`
print(f"Underlying price: ${spot:.2f}")
# 显示文字：期权合约总数：`{len(aapl_day):,}`
print(f"Total options: {len(aapl_day):,}")
print(f"  Calls: {aapl_day.filter(pl.col('call_put') == 'C').height:,}")
print(f"  Puts: {aapl_day.filter(pl.col('call_put') == 'P').height:,}")
print(f"Expirations: {aapl_day['expiration'].n_unique()}")
print(f"Strikes: {aapl_day['strike'].n_unique()}")
# 显示文字：行权价范围：$`{aapl_day['strike'].min():.2f}` - $`{aapl_day['strike'].max():.2f}`
print(f"Strike range: ${aapl_day['strike'].min():.2f} - ${aapl_day['strike'].max():.2f}")

# %%
# 按到期日统计
exp_breakdown = (
    aapl_day.group_by("expiration")
    .agg([pl.len().alias("n_options"), pl.col("strike").n_unique().alias("n_strikes")])
    .sort("expiration")
)
# 显示文字：=== AAPL 期权到期日 ===
print("\n=== AAPL Expirations ===")
exp_breakdown.head(10)

# %% [markdown]
# <a id="the-chain-as-a-heatmap"></a>
#
# ### 用热力图展示期权链
#
# 纵轴为行权价，横轴为到期日，颜色深浅表示隐含波动率，一张图就能展示整个曲面。
#
# 图中只绘制期权链中较近到期的部分。完整期权链最远延伸至两年以后，而那些远期到期日各自只有少数几个行权价。如果将到期日画在分类轴上，远期到期日会占去大部分宽度，几乎涵盖所有行权价的近期到期日却会挤在左侧的一条窄带里。这样一来，图中大部分空间都会留给信息最少、几乎空白的区域。

# %%
# 准备热力图数据：仅保留 IV 求解收敛且价内外程度在合理范围内的看涨期权
aapl_calls = (
    aapl_day.filter(
        (pl.col("call_put") == "C")
        & (pl.col("iv_convergence") == "Converged")
        & (pl.col("implied_vol") > 0)
        & (pl.col("implied_vol") < 2.0)  # 滤除异常值
    )
    .with_columns((pl.col("strike") / pl.col("underlying_price")).alias("moneyness"))
    .filter(pl.col("moneyness").is_between(*CHAIN_BAND))
)

heatmap_source = aapl_calls.filter(pl.col("days_to_maturity") <= SURFACE_MAX_DAYS)
heatmap_data = (
    heatmap_source.select(["strike", "expiration", "implied_vol"])
    .sort(["expiration", "strike"])
    .to_pandas()
    .pivot(index="strike", columns="expiration", values="implied_vol")
)
# 显示文字：热力图覆盖 `{SURFACE_MAX_DAYS}` 天内的 `{heatmap_data.shape[1]}` 个到期日和 `{heatmap_data.shape[0]}` 个行权价
print(
    f"Heatmap covers {heatmap_data.shape[1]} expirations within {SURFACE_MAX_DAYS} days and "
    f"{heatmap_data.shape[0]} strikes"
)

# %%
fig = go.Figure(
    data=go.Heatmap(
        z=heatmap_data.values,
        x=[str(c) for c in heatmap_data.columns],
        y=heatmap_data.index,
        colorscale=[[0, COLORS["silver"]], [1, COLORS["blue"]]],
        colorbar=dict(title="IV"),
    )
)

spot_float = float(spot)
fig.add_hline(y=spot_float, line_dash="dash", line_color=COLORS["negative"])
fig.add_annotation(
    y=spot_float,
    x=0.02,
    xref="paper",
    yshift=12,
    text="Spot",
    showarrow=False,
    font=dict(color=COLORS["negative"]),
)

# 显示文字：AAPL 期权链：不同行权价和到期日的隐含波动率
fig.update_layout(
    title="AAPL option chain: implied volatility by strike and expiration",
    xaxis_title="Expiration",
    yaxis_title="Strike ($)",
    height=600,
)
# 显示文字：热力图横轴为到期日，纵轴为行权价，隐含波动率由低到高对应的颜色由浅变深，水平虚线标出现货价。颜色最深的格子位于左下角，对应最低的行权价和最近的到期日。沿行权价轴向上看，颜色逐渐变浅，在现货价线附近的一条带状区域内几乎变白，随后又逐渐加深，在最高的几个行权价处呈均匀的中灰色。沿到期日轴向右看，色差逐渐减小。许多格子是空白的，因为同一行权价只在部分到期日挂牌。
show_plotly_with_alt(
    fig,
    "A heatmap with expiration dates along the horizontal axis and strike prices up the vertical axis, shaded from pale for low implied volatility to dark for high, with a dashed horizontal line marking the spot price. The darkest cells sit in the bottom-left corner, at the lowest strikes and nearest expirations. Moving up the strike axis the shading fades to almost nothing in a band around the spot line, then darkens again to a uniform mid grey across the highest strikes. Moving right along the expiration axis the shading flattens out. Many cells are blank, because a strike is listed for some expirations and not others.",
)

# %% [markdown]
# **热力图的读法。** 固定行权价，水平截面就是期限结构，展示该行权价下波动率的定价如何随到期日推远而变化。固定到期日，垂直截面就是波动率微笑，展示波动率的定价如何随着行权价偏离现货价而变化。颜色越深，隐含波动率越高。
#
# 颜色最深的格子位于左下角，对应最低的行权价和最近的到期日。这是期权链中提供暴跌保护的区域，也是整条链上波动率定价最高的地方。
#
# 从下往上读一列，就能从色阶中看出微笑形状：低行权价处颜色深，现货价线附近几乎为白色，到高行权价处颜色再次加深。两端的颜色深浅不同，这就是偏斜。下文讨论波动率微笑时会详述一点：图中都是看涨期权，所以低行权价一端是实值看涨期权，而通常解释偏斜时说的是虚值看跌期权。
# 从左往右读一行，到期日越远，变化越平缓，这表明期限结构正趋向长期水平。
#
# 空白格并不意味着数据存在缺失缺陷。同一行权价只在部分到期日挂牌，因此网格本身就是稀疏的。任何拟合该网格的曲面模型都必须对这些空档做插值，不能假设那里已有数据。

# %% [markdown]
# <a id="4-volatility-surface-analysis"></a>
#
# ## 4. 波动率曲面分析
#
# **隐含波动率曲面**是期权分析的核心表示方式。
# 它刻画了 IV 如何沿两个维度变化：
# 1. **价内外程度**（行权价相对于现货价）→ IV 微笑/偏斜
# 2. **剩余到期时间** → IV 期限结构
#
# <a id="the-smile-and-the-skew"></a>
#
# ### 波动率微笑与偏斜

# %%
# 最近到期日的 IV 微笑
nearest_exp = aapl_calls["expiration"].min()
aapl_smile = aapl_calls.filter(pl.col("expiration") == nearest_exp).sort("strike")

# 显示文字：AAPL 最近到期期权的隐含波动率随价内外程度的变化
fig = px.scatter(
    aapl_smile.to_pandas(),
    x="moneyness",
    y="implied_vol",
    title="AAPL implied volatility by moneyness, nearest expiration",
    labels={"moneyness": "Moneyness (Strike/Spot)", "implied_vol": "Implied Volatility"},
    trendline="lowess",
)
fig.add_vline(x=1.0, line_dash="dash", line_color=COLORS["neutral"])
fig.add_annotation(x=1.0, y=0.95, yref="paper", text="ATM", showarrow=False)
# 显示文字：散点图展示最近到期期权的隐含波动率与价内外程度的关系，图中绘有平滑趋势线，并在价内外程度等于一处以竖直虚线标记。散点勾勒出清晰的 U 形：从左端开始下降，在价内外程度略大于一处形成平坦的谷底，随后在整个右半段稳步上升，终点明显高于起点。
show_plotly_with_alt(
    fig,
    "A scatter of implied volatility against moneyness for the nearest expiration, with a smoothed trend line through it and a dashed vertical line at moneyness one. The points trace a clear U: falling from the left edge to a flat minimum just above moneyness one, then rising steadily across the whole right half to finish well above where they started.",
)

# %% [markdown]
# 这条曲线呈微笑形：隐含波动率在接近平值处最低，向两侧上升。无论往哪个方向偏离，行权价远离现货价的期权，其波动率定价都高于行权价接近现货价的期权。
#
# 微笑曲线也不对称，这种不对称就是偏斜。需要谨慎对待的是人们通常赋予它的解释。偏斜通常被解释为市场愿意为下行保护支付比上行保护更高的价格，这种解释比较的是虚值**看跌期权**和虚值看涨期权。而这条曲线上的每个点都是看涨期权，所以左半段对应实值看涨期权，并非虚值看跌期权。
#
# 两者是不同的合约，要借一种合约来解读另一种，必须有依据，不能直接假定。依据在于看跌–看涨平价关系：它将行权价和到期日相同的看涨期权与看跌期权紧密联系起来，因此两者的隐含波动率应该非常接近。本文件中的数据是否如此，可以直接用数据回答，所以下一个单元格就来检验这一点。

# %%
_exp = nearest_exp
_pair = (
    aapl_day.filter(
        (pl.col("expiration") == _exp)
        & (pl.col("iv_convergence") == "Converged")
        & (pl.col("implied_vol") > 0)
    )
    .select("strike", "call_put", "implied_vol")
    .pivot(on="call_put", index="strike", values="implied_vol")
    .drop_nulls()
    .with_columns((pl.col("C") - pl.col("P")).abs().alias("iv_gap"))
    .sort("strike")
)
# 显示文字：最近到期日中看涨和看跌期权 IV 均求解收敛的行权价数量：`{_pair.height}`
print(f"Strikes with a converged IV on both sides at the nearest expiration: {_pair.height}")
if _pair.height:
    # 显示文字：看涨与看跌期权 IV 差值绝对值的中位数：`{_pair['iv_gap'].median():.4f}`
    print(f"  median absolute call-put IV difference: {_pair['iv_gap'].median():.4f}")
    print(f"  90th percentile: {_pair['iv_gap'].quantile(0.9):.4f}")
    print(f"  largest: {_pair['iv_gap'].max():.4f}")

# %%
# 比较多个到期日的波动率微笑
expirations = sorted(aapl_calls["expiration"].unique().to_list())[:4]  # 最早的 4 个到期日

smile_data = aapl_calls.filter(pl.col("expiration").is_in(expirations))

# 显示文字：AAPL 四个到期日的隐含波动率随价内外程度的变化
fig = px.scatter(
    smile_data.to_pandas(),
    x="moneyness",
    y="implied_vol",
    color="expiration",
    title="AAPL implied volatility by moneyness, four expirations",
    labels={"moneyness": "Moneyness", "implied_vol": "Implied Volatility"},
)
fig.add_vline(x=1.0, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：散点图展示隐含波动率与价内外程度的关系，按到期日着色，竖直虚线标出价内外程度等于一的位置。每个到期日的散点各自形成一条曲线，各条曲线上下分层，并未重合。
show_plotly_with_alt(
    fig,
    "A scatter of implied volatility against moneyness, coloured by expiration date, with a dashed vertical line at moneyness one. Each expiration forms its own curve; the curves are stacked rather than overlapping.",
)

# %% [markdown]
# <a id="the-term-structure"></a>
#
# ### 期限结构
#
# 平值 IV 如何随到期日变化？

# %%
# 平值 IV 的期限结构（价内外程度为 0.98-1.02）
atm_term = (
    aapl_calls.filter(pl.col("moneyness").is_between(*ATM_BAND))
    .group_by("expiration")
    .agg(
        [
            pl.col("implied_vol").mean().alias("iv_atm"),
            pl.col("days_to_maturity").first().alias("days"),
        ]
    )
    .sort("expiration")
)

fig = px.line(
    atm_term.to_pandas(),
    x="days",
    y="iv_atm",
    markers=True,
    title="AAPL at-the-money implied volatility by days to expiration",
    labels={"days": "Days to Expiration", "iv_atm": "ATM Implied Volatility"},
)
# 显示文字：带标记的折线展示平值隐含波动率与距到期日天数的关系，最长期限超过两年。最短期限处的起点较低，曲线在最初约一个月的期限范围内陡升至峰值，在随后一百天的期限范围内回落，之后直到最远到期日都几乎保持平坦，略低于峰值。
show_plotly_with_alt(
    fig,
    "A line with markers showing at-the-money implied volatility against days to expiration, running out beyond two years. The line begins low at the shortest expiry, jumps sharply to its highest point within the first month or so, falls back over the next hundred days, and then runs almost flat and slightly below that peak across the entire remaining range.",
)

# %% [markdown]
# **期限结构的形态：**
# - **正向结构**（向上倾斜）：近期平静，远期不确定性较大
# - **倒挂结构**（向下倾斜）：预期近期将面临压力或发生事件
# - **平坦结构**：不同期限的预期一致

# %% [markdown]
# <a id="both-dimensions-at-once"></a>
#
# ### 同时展示两个维度
#
# 将价内外程度和时间这两个维度合并在一张曲面图中。

# %%
# 准备曲面数据
surface_data = (
    aapl_calls.filter(pl.col("days_to_maturity") <= SURFACE_MAX_DAYS)
    .select(["moneyness", "days_to_maturity", "implied_vol"])
    .to_pandas()
)

# 绘制 3D 曲面
fig = go.Figure(
    data=[
        go.Mesh3d(
            x=surface_data["moneyness"],
            y=surface_data["days_to_maturity"],
            z=surface_data["implied_vol"],
            intensity=surface_data["implied_vol"],
            colorscale=[[0, COLORS["silver"]], [1, COLORS["blue"]]],
            opacity=0.7,
        )
    ]
)

# 显示文字：AAPL 隐含波动率随价内外程度和剩余到期天数的变化
fig.update_layout(
    title="AAPL implied volatility by moneyness and days to expiration",
    scene=dict(
        xaxis_title="Moneyness",
        yaxis_title="Days to Expiration",
        zaxis_title="Implied Volatility",
    ),
    height=600,
)
# 显示文字：三维网格曲面的两个水平轴分别表示价内外程度和距到期日的天数，高度表示隐含波动率，颜色深浅也随高度变化。曲面沿两个轴向都有坡度，并不平坦。
show_plotly_with_alt(
    fig,
    "A three-dimensional mesh surface with moneyness on one horizontal axis, days to expiration on the other, and implied volatility as height, shaded by the same height. The surface slopes across both axes rather than being flat.",
)

# %% [markdown]
# <a id="5-cross-sectional-analysis"></a>
#
# ## 5. 横截面分析
#
# 在同一天，八只标的股票的平值 IV 有何差异？同一分析方法也适用于全部标普 500 成分股。这里仅比较 EDA 子集，以便逐一考察。

# %%
# 计算样本日所有标的股票的平值 IV
converged = options.filter(pl.col("iv_convergence") == "Converged")

cross_section = (
    converged.filter(pl.col("timestamp") == sample_date)
    .with_columns((pl.col("strike") / pl.col("underlying_price")).alias("moneyness"))
    .filter(pl.col("moneyness").is_between(*ATM_BAND))
    .filter(pl.col("call_put") == "C")
    .group_by("symbol")
    .agg(
        [
            pl.col("implied_vol").mean().alias("iv_atm"),
            pl.col("underlying_price").first().alias("price"),
        ]
    )
    .sort("iv_atm", descending=True)
)

# 显示文字：=== 平值 IV 横截面（`{sample_date}`） ===
print(f"=== Cross-Sectional ATM IV ({sample_date}) ===")
print(f"Symbols: {len(cross_section)}")
# 显示文字：IV 范围：`{cross_section['iv_atm'].min():.1%}` - `{cross_section['iv_atm'].max():.1%}`
print(f"IV range: {cross_section['iv_atm'].min():.1%} - {cross_section['iv_atm'].max():.1%}")
# 显示文字：IV 中位数：`{cross_section['iv_atm'].median():.1%}`
print(f"IV median: {cross_section['iv_atm'].median():.1%}")

# %%
# IV 最高的标的股票
# 显示文字：=== IV 最高的标的股票 ===
print("\n=== Highest IV Names ===")
cross_section.head(10)

# %%
# IV 最低的标的股票
# 显示文字：=== IV 最低的标的股票 ===
print("\n=== Lowest IV Names ===")
cross_section.tail(10)

# %%
# 样本股票的 IV 分布
fig = px.histogram(
    cross_section.to_pandas(),
    x="iv_atm",
    nbins=40,
    title="At-the-money implied volatility across the eight underlyings",
    labels={"iv_atm": "ATM Implied Volatility", "count": "Number of Symbols"},
)
median_iv = float(cross_section["iv_atm"].median())
fig.add_vline(x=median_iv, line_dash="dash", line_color=COLORS["negative"])
# 显示文字：中位数
fig.add_annotation(x=median_iv, y=0.95, yref="paper", text="Median", showarrow=False)
# 显示文字：直方图展示八只标的股票在同一天的平值隐含波动率分布，竖直虚线标出中位数。由于只有八个观测值，柱子分布稀疏。
show_plotly_with_alt(
    fig,
    "A histogram of at-the-money implied volatility across the eight underlyings on a single day, with a dashed vertical line at the median. With only eight values the bars are sparse.",
)

# %% [markdown]
# <a id="6-time-series-analysis"></a>
#
# ## 6. 时间序列分析
#
# IV 如何随时间演变？2020 年三月新冠疫情引发的市场暴跌，为研究这一年的 IV 走势提供了一个很好的案例。

# %%
# 按日汇总 IV 统计量
daily_iv = (
    converged.with_columns((pl.col("strike") / pl.col("underlying_price")).alias("moneyness"))
    .filter(pl.col("moneyness").is_between(*ATM_BAND))
    .filter(pl.col("call_put") == "C")
    .group_by("timestamp")
    .agg(
        [
            pl.col("implied_vol").mean().alias("iv_mean"),
            pl.col("implied_vol").median().alias("iv_median"),
            pl.col("implied_vol").quantile(0.1).alias("iv_p10"),
            pl.col("implied_vol").quantile(0.9).alias("iv_p90"),
            pl.col("symbol").n_unique().alias("n_symbols"),
        ]
    )
    .sort("timestamp")
)

# %% [markdown]
# 阴影带和折线在同一个单元格中绘制。如果将一张 Plotly 图拆到两个单元格中绘制，未完成的版本也会被渲染出来，最终笔记本就会在成图上方多出一张没有标题和坐标轴标签的图。

# %%
fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=daily_iv["timestamp"].to_list(),
        y=daily_iv["iv_p90"].to_list(),
        fill=None,
        mode="lines",
        line_color=COLORS["slate"],
        name="P90",
    )
)
fig.add_trace(
    go.Scatter(
        x=daily_iv["timestamp"].to_list(),
        y=daily_iv["iv_p10"].to_list(),
        fill="tonexty",
        mode="lines",
        line_color=COLORS["slate"],
        name="P10-P90 Range",
    )
)
fig.add_trace(
    go.Scatter(
        x=daily_iv["timestamp"].to_list(),
        y=daily_iv["iv_median"].to_list(),
        mode="lines",
        line_color=COLORS["blue"],
        line_width=2,
        name="Median IV",
    )
)

_iv_peak_date = daily_iv.sort("iv_p90", descending=True)[0, "timestamp"]
fig.add_vline(x=_iv_peak_date, line_dash="dash", line_color=COLORS["negative"])
fig.add_vline(x=SPX_TROUGH_DATE, line_dash="dash", line_color=COLORS["positive"])
# 显示文字：IV 峰值
fig.add_annotation(x=_iv_peak_date, y=0.95, yref="paper", text="IV peak", showarrow=False)
# 显示文字：标普 500 指数低点
fig.add_annotation(x=SPX_TROUGH_DATE, y=0.90, yref="paper", text="S&P 500 trough", showarrow=False)

# 显示文字：2020 年平值隐含波动率走势
# 显示文字：日期
# 显示文字：隐含波动率
fig.update_layout(
    title="At-the-money implied volatility over 2020",
    xaxis_title="Date",
    yaxis_title="Implied Volatility",
    height=500,
)
# 显示文字：时间序列图展示八只标的股票在 2020 年的平值隐含波动率中位数走势。折线表示中位数，周围的阴影带覆盖第十至第九十百分位数。一月和二月，阴影带位置低、宽度窄；三月，其高度和宽度骤增至此前的数倍。此后直到年底，阴影带逐渐收窄并回落，但始终未回到年初水平。两条竖直虚线标出了三月的两个日期。
show_plotly_with_alt(
    fig,
    "A time series across 2020 of the median at-the-money implied volatility across the eight underlyings, drawn as a line inside a shaded band running from the tenth to the ninetieth percentile. The band is narrow and low through January and February, jumps to several times its previous width and height in March, and narrows and falls gradually through the rest of the year without returning to where it started. Two dashed vertical lines mark dates in March.",
)

# %% [markdown]
# %%
_peak = daily_iv.sort("iv_p90", descending=True)[0]
_jan = daily_iv.filter(pl.col("timestamp").dt.month() == 1)
_dec = daily_iv.filter(pl.col("timestamp").dt.month() == 12)
# 显示文字：平值 IV 第 90 百分位数的最高值：`{_peak['iv_p90'][0]:.1%}`，日期为 `{_peak['timestamp'][0]}`
print(f"Highest 90th-percentile ATM IV: {_peak['iv_p90'][0]:.1%} on {_peak['timestamp'][0]}")
# 显示文字：当日横截面中位数：`{_peak['iv_median'][0]:.1%}`
print(f"  cross-sectional median that day: {_peak['iv_median'][0]:.1%}")
# 显示文字：第 90 百分位数超过 100% 的天数：`{daily_iv.filter(pl.col('iv_p90') > 1.0).height}`
print(
    f"  days on which the 90th percentile exceeded 100%: {daily_iv.filter(pl.col('iv_p90') > 1.0).height}"
)
# 显示文字：一月平值 IV 中位数：`{_jan['iv_median'].mean():.1%}`
print(f"January median ATM IV: {_jan['iv_median'].mean():.1%}")
# 显示文字：十二月平值 IV 中位数：`{_dec['iv_median'].mean():.1%}`
print(f"December median ATM IV: {_dec['iv_median'].mean():.1%}")

# %% [markdown]
# 隐含波动率急升，回落却很缓慢。三月短短几周内，隐含波动率就升至原来的数倍。到年底，指数本身已经恢复数月，隐含波动率却仍高于年初。这种不对称性使隐含波动率值得用作特征：它与价格恢复的节奏不同，因此包含的信息并非价格走势的简单重复。
#
# 两条虚线从另一个角度说明了这一点。市场对未来波动率定价最高的那天，并非市场触底的那天：预期波动率先见顶，价格后见底。如果给两条线都冠以“疫情低点”之类的名称，恰好会掩盖这张图想要展示的时间差。

# %% [markdown]
# <a id="7-execution-cost-proxy-bid-ask-spreads"></a>
#
# ## 7. 执行成本的代理指标：买卖价差
#
# 由于没有成交量或未平仓合约量数据，这里用买卖价差作为衡量流动性和执行成本的主要指标。

# %%
# 计算价差指标
spread_analysis = converged.with_columns(
    [
        (pl.col("ask") - pl.col("bid")).alias("spread_abs"),
        ((pl.col("ask") - pl.col("bid")) / pl.col("mid_price")).alias("spread_pct"),
        (pl.col("strike") / pl.col("underlying_price")).alias("moneyness"),
    ]
).filter(pl.col("mid_price") > MIN_MID_PRICE)

# 显示文字：=== 买卖价差统计 ===
print("=== Bid-Ask Spread Statistics ===")
spread_analysis.select(["spread_abs", "spread_pct"]).describe()

# %% [markdown]
# 按价内外程度每隔五个百分点对价差分组，并报告每组的中位数和第九十百分位数。只看中位数会低估问题：某个行权价的合约是否难以交易，关键不在于通常的价差有多大，而在于报价的价差有多频繁地大幅超出通常水平。越远离平值，这两个统计量的差距就越明显。

# %%
spread_by_moneyness = (
    spread_analysis.filter(pl.col("moneyness").is_between(*SPREAD_BAND))
    .with_columns((pl.col("moneyness") * 20).round() / 20)
    .group_by("moneyness")
    .agg(
        pl.col("spread_pct").median().alias("median_spread"),
        pl.col("spread_pct").quantile(0.9).alias("p90_spread"),
        (pl.col("spread_pct") > 0.5).mean().alias("share_over_50pct"),
        pl.len().alias("n"),
    )
    .sort("moneyness")
)

_spread_pd = spread_by_moneyness.to_pandas()
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=_spread_pd["moneyness"],
        y=_spread_pd["median_spread"],
        name="Median",
        marker_color=COLORS["blue"],
    )
)
fig.add_trace(
    go.Scatter(
        x=_spread_pd["moneyness"],
        y=_spread_pd["p90_spread"],
        name="90th percentile",
        mode="lines+markers",
        line=dict(color=COLORS["amber"], width=2),
    )
)
# 显示文字：不同价内外程度下的买卖价差
# 显示文字：价内外程度（行权价 / 现货价）
# 显示文字：价差占中间价的比例
fig.update_layout(
    title="Bid-ask spread by moneyness",
    xaxis_title="Moneyness (strike / spot)",
    yaxis_title="Spread as a share of mid price",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
)
fig.add_vline(x=1.0, line_dash="dash", line_color=COLORS["neutral"])
fig.add_annotation(x=1.0, y=0.95, yref="paper", text="ATM", showarrow=False)
# 显示文字：柱状图按价内外程度分组，展示各组买卖价差占中间价百分比的中位数。竖直虚线标出价内外程度等于一的位置。
show_plotly_with_alt(
    fig,
    "Bars of the median bid-ask spread as a percentage of the mid price, against moneyness buckets, with a dashed vertical line at moneyness one.",
)

# %% [markdown]
# 下文的两组汇总统计直接根据逐条报价计算，不使用图中的分组统计量。各组的报价数量相差悬殊，因此对各组的第九十百分位数取中位数，并不能得到总体的第九十百分位数。同样，若对各组的超限比例取平均，远端翼部报价稀少的组和平值附近报价密集的组就会获得相同权重。
#
# 两个区间都可能为空，具体取决于期权链覆盖的行权价范围：如果所有行权价都落在翼部边界的一侧，另一侧的区间就是空的。空数据框的分位数为 null，按百分比格式输出 null 会引发异常。因此，单元格会提示该区间为空，不会为空集打印统计数值。

# %%
_in_band = spread_analysis.filter(pl.col("moneyness").is_between(*SPREAD_BAND))
_near = _in_band.filter(pl.col("moneyness").is_between(*WING_BAND))
_wings = _in_band.filter(~pl.col("moneyness").is_between(*WING_BAND))

for label, frame in [("Near the money", _near), ("Away from it", _wings)]:
    if not frame.height:
        # 显示文字：`{label:16s}` n=`{0:9,}`  该区间内没有合约，无可汇总的数据
        print(f"{label:16s} n={0:9,}  no contracts in this band, nothing to summarise")
        continue
    # 显示文字：`{label:16s}` n=`{frame.height:9,}`  中位数 `{frame['spread_pct'].median():6.1%}`  第 90 百分位数 `{frame['spread_pct'].quantile(0.9):6.1%}`  价差超过中间价一半的报价占比 `{(frame['spread_pct'] > 0.5).mean():5.1%}`
    print(
        f"{label:16s} n={frame.height:9,}  median {frame['spread_pct'].median():6.1%}  "
        f"90th pct {frame['spread_pct'].quantile(0.9):6.1%}  "
        f"wider than half the mid {(frame['spread_pct'] > 0.5).mean():5.1%}"
    )

# %% [markdown]
# 两组的价差中位数几乎相同。只看中位数，会让人以为价内外程度对策略成本几乎没有影响。第九十百分位数却揭示了实际交易面临的约束：远离平值时，该分位数远超平值附近的两倍，价差超过中间价一半的报价也比平值附近常见数倍。
#
# 在实际交易中，这关系到该依据哪个统计量估算成本。用这一样本的价差中位数校准成本模型，在平值附近的估算会大致准确，在两翼却会严重低估成本，而买入凸性的策略恰恰希望在两翼交易。
#
# 这也是现有数据对这个问题所能说明的极限。文件中既无成交量，也无未平仓合约量，因此价差只是流动性的代理指标，无法直接度量流动性。同样是宽价差，出现在无人交易的合约上，与出现在全天都有成交的合约上，含义并不相同。

# %% [markdown]
# <a id="8-data-quality-assessment"></a>
#
# ## 8. 数据质量评估
#
# <a id="iv-convergence-rates"></a>
#
# ### IV 求解收敛率

# %%
# 收敛情况统计
convergence_stats = (
    options.group_by("iv_convergence")
    .len()
    .with_columns((pl.col("len") / pl.sum("len") * 100).alias("pct"))
    .sort("len", descending=True)
)

# 显示文字：=== IV 求解收敛状态 ===
print("=== IV Convergence Status ===")
for row in convergence_stats.iter_rows(named=True):
    print(f"  {row['iv_convergence']}: {row['len']:,} ({row['pct']:.2f}%)")

# %% [markdown]
# 这里选用水平条形图而非饼图。状态码种类多，占比又极不均衡。如果画成饼图，占比小的类别会变成细缝，标签相互重叠，根本无法辨读。这里值得关注的恰恰是这些小类别，因为读者需要决定是否保留对应的数据行。

# %%
convergence_pd = convergence_stats.to_pandas().sort_values("pct", ascending=True)
fig = go.Figure(
    data=go.Bar(
        x=convergence_pd["pct"],
        y=convergence_pd["iv_convergence"],
        orientation="h",
        text=[f"{v:.2f}%" for v in convergence_pd["pct"]],
        textposition="outside",
        marker_color=COLORS["blue"],
    )
)
# 显示文字：各 IV 收敛状态码对应的数据行占比
# 显示文字：数据行占比（%）
# 显示文字：收敛状态
fig.update_layout(
    title="Share of rows by IV convergence code",
    xaxis_title="Share of rows (%)",
    yaxis_title="Convergence status",
    height=460,
    margin=dict(l=170, r=100),
    xaxis=dict(range=[0, max(convergence_pd["pct"]) * 1.15]),
)
# 显示文字：水平条形图展示各 IV 收敛状态码对应的数据行占比，按占比从上到下递减排列，每根条形末端标有百分比。其中一根条形远长于其余各条。
show_plotly_with_alt(
    fig,
    "A horizontal bar chart of what share of rows each IV convergence code accounts for, sorted with the largest at the top and the percentage written at the end of each bar. One bar is far longer than the rest.",
)

# %% [markdown]
# <a id="coverage-over-time"></a>
#
# ### 覆盖范围随时间的变化

# %%
# 每日标的股票覆盖情况
daily_coverage = (
    converged.group_by("timestamp")
    .agg(
        [
            pl.col("symbol").n_unique().alias("n_symbols"),
            pl.len().alias("n_options"),
        ]
    )
    .sort("timestamp")
)

# 显示文字：=== 每日覆盖情况（IV 求解收敛的期权） ===
print("=== Daily Coverage (Converged Options) ===")
# 显示文字：日均标的股票数：`{daily_coverage['n_symbols'].mean():.0f}`
print(f"Mean symbols/day: {daily_coverage['n_symbols'].mean():.0f}")
# 显示文字：每日标的数最小值：`{daily_coverage['n_symbols'].min()}`
print(f"Min symbols/day: {daily_coverage['n_symbols'].min()}")
# 显示文字：每日标的数最大值：`{daily_coverage['n_symbols'].max()}`
print(f"Max symbols/day: {daily_coverage['n_symbols'].max()}")

# %%
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=("Symbols with Converged Options", "Total Converged Options"),
)

coverage_pd = daily_coverage.to_pandas()

fig.add_trace(
    go.Scatter(x=coverage_pd["timestamp"], y=coverage_pd["n_symbols"], name="Symbols"),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(x=coverage_pd["timestamp"], y=coverage_pd["n_options"], name="Options"),
    row=2,
    col=1,
)

# 显示文字：每日可用的 IV 求解收敛的期权合约数
fig.update_layout(height=500, title="Converged options available per day")
# 显示文字：两幅时间序列图上下排列，共用贯穿 2020 年的日期轴。上图统计每天有多少期权标的至少有一份合约的 IV 求解收敛，下图统计当天 IV 求解收敛的合约数。
show_plotly_with_alt(
    fig,
    "Two stacked time-series panels sharing a date axis across 2020. The upper panel counts the underlyings with converged options each day and the lower counts the converged contracts.",
)

# %% [markdown]
# <a id="greeks-validation"></a>
#
# ### 希腊字母指标验证
#
# 这五项取值约束中，有四项由 Black-Scholes 公式直接决定，对任何数据集都应成立：delta 位于 [-1, 1] 内，期权多头头寸的 gamma 和 vega 均非负，隐含波动率为正。只要违反其中一项，就说明供应商提供的数值有误。
#
# 第五项有所不同。几乎所有期权的 theta 都非正，但也有例外：对于深度实值的欧式看跌期权，持有人行权时将按行权价收款，这笔款项对应的利息效应可能超过时间价值衰减的影响。因此，预计满足 theta 约束的比例会略低于百分之百，重要的是差额是否与这一解释所预期的幅度相符。
#
# 因此，每一行都报告满足约束的确切比例和越界的行数，而不按某个阈值判定通过或失败。在这里设阈值，无非是挑一个能让 theta 通过的数值，反倒会掩盖唯一值得关注的结果。

# %%
checks = converged.select(
    [
        ((pl.col("delta") >= -1.0) & (pl.col("delta") <= 1.0)).mean().alias("delta_within_pm1"),
        (pl.col("gamma") >= 0).mean().alias("gamma_non_negative"),
        (pl.col("vega") >= 0).mean().alias("vega_non_negative"),
        (pl.col("theta") <= 0).mean().alias("theta_non_positive"),
        (pl.col("implied_vol") > 0).mean().alias("iv_positive"),
    ]
)

# 显示文字：`{len(converged):,}` 行 IV 求解收敛记录的希腊字母指标取值约束：
print(f"Greeks bounds over {len(converged):,} converged rows:")
for col in checks.columns:
    share = checks[col][0]
    breaches = round((1 - share) * len(converged))
    verdict = "holds" if breaches == 0 else f"{breaches:,} rows outside"
    print(f"  {col:22s} {100 * share:8.4f}%   {verdict}")

# %%
# 显示文字：=== 希腊字母指标汇总统计 ===
print("\n=== Greeks Summary Statistics ===")
converged.select(["delta", "gamma", "theta", "vega", "implied_vol"]).describe()

# %% [markdown]
# <a id="point-in-time-validation"></a>
#
# ### 时点一致性验证

# %%
# 显示文字：=== 时点一致性检查 ===
print("=== Point-in-Time Checks ===")

# 到期日必须 >= 观测日
exp_check = options.filter(pl.col("expiration") < pl.col("timestamp"))
# 显示文字：到期日 < 观测日的违规记录数：`{len(exp_check):,}`
print(f"Expiration < Date violations: {len(exp_check):,}")

# 距到期日的天数必须非负
dtm_check = options.filter(pl.col("days_to_maturity") < 0)
print(f"Negative days_to_maturity: {len(dtm_check):,}")

if len(exp_check) == 0 and len(dtm_check) == 0:
    # 显示文字：[OK] 通过 - 未检测到前视偏差
    print("[OK] PASSED - No look-ahead bias detected")
else:
    # 显示文字：[FAIL] 失败 - 存在数据完整性问题
    print("[FAIL] FAILED - Data integrity issue")

# %% [markdown]
# <a id="9-information-content-preview"></a>
#
# ## 9. 初探期权数据的信息含量
#
# 为什么期权数据能预测标的资产的收益率？我们来考察隐含波动率（IV）与收益率的关系。

# %%
# 逐日计算每个标的的平值 IV
atm_iv = (
    converged.with_columns((pl.col("strike") / pl.col("underlying_price")).alias("moneyness"))
    .filter(pl.col("moneyness").is_between(*ATM_BAND))
    .filter(pl.col("call_put") == "C")
    .with_columns((pl.col("moneyness") - 1.0).abs().alias("atm_distance"))
    .sort(["timestamp", "symbol", "atm_distance"])
    .group_by(["timestamp", "symbol"])
    .first()
    .select(["timestamp", "symbol", "implied_vol", "underlying_price"])
    .rename({"implied_vol": "iv_atm"})
)

# 与每日价格数据合并并计算收益率
panel = (
    atm_iv.join(
        daily.select(["timestamp", "symbol", "close"]), on=["timestamp", "symbol"], how="inner"
    )
    .sort(["symbol", "timestamp"])
    .with_columns(
        [
            pl.col("iv_atm").shift(FORWARD_DAYS).over("symbol").alias("iv_atm_lag5"),
            pl.col("close").shift(-FORWARD_DAYS).over("symbol").alias("close_fwd5"),
        ]
    )
    .with_columns(
        [
            (pl.col("iv_atm") - pl.col("iv_atm_lag5")).alias("iv_change_5d"),
            ((pl.col("close_fwd5") / pl.col("close")) - 1).alias("ret_fwd5"),
        ]
    )
    .drop_nulls(subset=["iv_change_5d", "ret_fwd5"])
)

correlation = panel.select(pl.corr("iv_change_5d", "ret_fwd5").alias("corr"))[0, 0]
# 显示文字：行数：`{len(panel):,}`，涵盖 `{panel['symbol'].n_unique()}` 个标的
print(f"Rows: {len(panel):,} over {panel['symbol'].n_unique()} symbols")
# 显示文字：过去 `{FORWARD_DAYS}` 日 IV 变化与未来 `{FORWARD_DAYS}` 日收益率的相关系数：`{correlation:+.3f}`
print(
    f"Correlation of {FORWARD_DAYS}-day IV change with {FORWARD_DAYS}-day forward return: "
    f"{correlation:+.3f}"
)

# %% [markdown]
# <a id="what-that-correlation-is-and-what-it-is-not"></a>
#
# ### 这个相关系数能说明什么，又有哪些局限
#
# 这个系数为负，绝对值很小。在解读之前，先要明确哪些因素可能使它不可靠。
#
# **各观测值并不独立。** 参与相关性计算的两个变量都由日频数据的滚动窗口算出，因此相邻两行的五天窗口有四天重叠。有效样本量大约只有总行数的五分之一，任何将这些行视为独立观测的显著性检验，都会把置信程度夸大到实际水平的两倍以上。
#
# **只有八个标的，算不上有代表性的横截面。** 以下分析都只汇总了少数几只大盘股在一年内的数据，因此总体结果可能仅由其中一两只股票驱动。
#
# **样本年份是 2020 年。** 一次市场冲击就让隐含波动率和价格同时剧烈变动，全样本相关性可能完全来自这一次冲击。
#
# 第一项局限必须说明，在这里无法消除。第二项和第三项可以检验，下面就来检验。

# %%
_by_symbol = (
    panel.group_by("symbol")
    .agg(pl.corr("iv_change_5d", "ret_fwd5").alias("corr"), pl.len().alias("n"))
    .sort("corr")
)

_crash = panel.filter(
    pl.col("timestamp").dt.date().is_between(date(2020, 2, 15), date(2020, 4, 30))
)
_calm = panel.filter(
    ~pl.col("timestamp").dt.date().is_between(date(2020, 2, 15), date(2020, 4, 30))
)
_spaced = (
    panel.sort(["symbol", "timestamp"])
    .with_columns(pl.int_range(pl.len()).over("symbol").alias("_i"))
    .filter(pl.col("_i") % FORWARD_DAYS == 0)
)

# 显示文字：全样本：                     n=`{len(panel):5,}`  相关系数 `{correlation:+.3f}`
print(f"Whole sample:                     n={len(panel):5,}  corr {correlation:+.3f}")
# 显示文字：剔除 2020 年 2 月 15 日至 4 月 30 日：  n=`{len(_calm):5,}`  相关系数 `{_calm.select(pl.corr('iv_change_5d', 'ret_fwd5'))[0, 0]:+.3f}`
print(
    f"Excluding 15 Feb to 30 Apr 2020:  n={len(_calm):5,}  corr "
    f"{_calm.select(pl.corr('iv_change_5d', 'ret_fwd5'))[0, 0]:+.3f}"
)
# 显示文字：仅保留该窗口内的数据：          n=`{len(_crash):5,}`  相关系数 `{_crash.select(pl.corr('iv_change_5d', 'ret_fwd5'))[0, 0]:+.3f}`
print(
    f"Inside that window only:          n={len(_crash):5,}  corr "
    f"{_crash.select(pl.corr('iv_change_5d', 'ret_fwd5'))[0, 0]:+.3f}"
)
# 显示文字：仅保留互不重叠的窗口：     n=`{len(_spaced):5,}`  相关系数 `{_spaced.select(pl.corr('iv_change_5d', 'ret_fwd5'))[0, 0]:+.3f}`
print(
    f"Non-overlapping windows only:     n={len(_spaced):5,}  corr "
    f"{_spaced.select(pl.corr('iv_change_5d', 'ret_fwd5'))[0, 0]:+.3f}"
)
# 显示文字：各标的相关系数（`{_by_symbol.filter(pl.col('corr') < 0).height}` 个为负，共 `{_by_symbol.height}` 个）：
print(
    f"\nPer symbol ({_by_symbol.filter(pl.col('corr') < 0).height} of "
    f"{_by_symbol.height} negative):"
)
_by_symbol

# %% [markdown]
# 这层关系并非完全由暴跌造成。剔除暴跌前后共十周的数据后，相关系数仍与原来相近。如果相关性就此消失，原结果就难以令人信服，但实际并未如此。只保留互不重叠的窗口，相关性也没有减弱。
#
# 逐个标的计算所得的结果，说服力较弱。八只股票中，大多数的相关系数与总体同号，但也有例外，而且个股相关系数的差异幅度超过了总体相关系数的绝对值。样本只有八个标的，这种情况并不意外，却也不足以让人放心：时间序列太少，无法判断这是普遍效应，还是这一年里少数几只大型科技股和金融股碰巧表现相似。
#
# 因此，审慎的解读是把它视为值得继续检验的假设，还不能当作研究结论。第 9 章将用有代表性的横截面和更长的历史数据计算信息系数，届时才能确认或否定这一假设。

# %%
# 五分位分组分析
panel_ranked = (
    panel.with_columns(pl.col("iv_change_5d").rank().over("timestamp").alias("iv_rank_raw"))
    .with_columns(
        (pl.col("iv_rank_raw") / pl.col("iv_rank_raw").max().over("timestamp") * 100).alias(
            "iv_pct"
        )
    )
    .with_columns(
        pl.when(pl.col("iv_pct") <= 20)
        .then(1)
        .when(pl.col("iv_pct") <= 40)
        .then(2)
        .when(pl.col("iv_pct") <= 60)
        .then(3)
        .when(pl.col("iv_pct") <= 80)
        .then(4)
        .otherwise(5)
        .alias("iv_quintile")
    )
)

quintile_returns = (
    panel_ranked.group_by("iv_quintile")
    .agg(
        [
            pl.col("ret_fwd5").mean().alias("mean_ret"),
            pl.col("ret_fwd5").std().alias("std_ret"),
            pl.len().alias("n_obs"),
        ]
    )
    .sort("iv_quintile")
)

# 显示文字：按 IV 变化的五分位组统计未来收益率（Q1 = 降幅最大，Q5 = 升幅最大）
print("Forward returns by IV-change quintile (Q1 = largest decrease, Q5 = largest increase)")
# 显示文字：每天将 `{panel['symbol'].n_unique()}` 个标的划分为五组，因此这里的每个“五分位组”只有一两只股票
print(
    f"Each quintile is formed within a day across {panel['symbol'].n_unique()} symbols, so a "
    f"'quintile' here holds one or two names"
)
quintile_returns

# %%
# 显示文字：按 IV 变化的五分位组统计未来平均收益率
fig = px.bar(
    quintile_returns.to_pandas(),
    x="iv_quintile",
    y="mean_ret",
    title="Mean forward return by IV-change quintile",
    labels={
        "iv_quintile": "IV Change Quintile (1=falling, 5=rising)",
        "mean_ret": "Mean 5-Day Return",
    },
)
fig.update_layout(xaxis=dict(tickmode="array", tickvals=[1, 2, 3, 4, 5]))
# 显示文字：柱状图显示按五日隐含波动率变化划分的五个分位组各自的未来平均收益率，从左到右依次由降幅最大排到升幅最大。第一根柱远高于其余各柱，第二根约为第一根的三分之一，第三根接近零，第四根略低于零，第五根则回升至略高于零。
show_plotly_with_alt(
    fig,
    "Bars of the mean forward return for each of five quintiles of five-day implied-volatility change, ordered from the largest decreases on the left to the largest increases on the right. The first bar is much the tallest, the second is about a third of it, the third is near zero, the fourth dips slightly below zero and the fifth returns to just above it.",
)

# %% [markdown]
# 各组柱高并非单调变化。隐含波动率降幅最大的两组，其平均收益率明显为正，其余各组都接近零，最后一组还略有回升，没有继续下降。因此，图中数据支持的是 IV 大幅下降后出现正收益，并不支持这种效应在整个取值范围内逐级变化。相关系数假定两者呈直线关系，不适合概括这样的形态。
#
# 五分位柱状图以另一种形式呈现了上述相关性，也带有它的全部局限，还多了一项分组本身的局限：将八只股票分成五组，每天每组只剩一两只，因此每根柱反映的只是少数观测值的平均水平，谈不上投资组合的平均表现。图形的走势值得看，具体柱高则不值得引用。
#
# 本节确定的是关系的方向，也给出了继续研究的理由。隐含波动率下降与随后出现的正收益相对应，这与恐慌消退时投资者获取波动率风险溢价的解释相符，也与其他几种解释相符，现有数据无法区分这些解释。第 9 章将对这一特征进行严格检验。

# %% [markdown]
# <a id="10-data-quality-summary"></a>
#
# ## 10. 数据质量总结

# %%
total_rows = len(options)
converged_rows = len(converged)
converged_pct = converged_rows / total_rows * 100

print("=" * 70)
print("DATA QUALITY SUMMARY: S&P 500 OPTIONS")
print("=" * 70)

print("\n1. SCALE")
# 显示文字：期权记录总数：`{total_rows:,}`
print(f"   Total options records: {total_rows:,}")
# 显示文字：IV 求解收敛的记录数：`{converged_rows:,}` (`{converged_pct:.1f}`%)
print(f"   Converged IV records: {converged_rows:,} ({converged_pct:.1f}%)")
# 显示文字：不同标的数：`{options['symbol'].n_unique()}`
print(f"   Unique underlyings: {options['symbol'].n_unique()}")
# 显示文字：日期范围：`{options['timestamp'].min()}` 至 `{options['timestamp'].max()}`
print(f"   Date range: {options['timestamp'].min()} to {options['timestamp'].max()}")

print("\n2. COVERAGE")
# 显示文字：交易日数：`{daily_coverage['timestamp'].n_unique()}`
print(f"   Trading days: {daily_coverage['timestamp'].n_unique()}")
# 显示文字：每日平均标的数：`{daily_coverage['n_symbols'].mean():.0f}`
print(f"   Avg symbols/day: {daily_coverage['n_symbols'].mean():.0f}")
# 显示文字：每个标的每日平均期权合约数：`{options_per_symbol['n_options'].mean():.0f}`
print(f"   Avg options/symbol/day: {options_per_symbol['n_options'].mean():.0f}")

print("\n3. DATA QUALITY")
print(f"   Point-in-time: {'PASS' if len(exp_check) == 0 else 'FAIL'}")
# 显示文字：希腊字母指标的有效性：见上文检查结果
print("   Greeks validity: See checks above")
# 显示文字：收敛率：`{converged_pct:.1f}`%
print(f"   Convergence rate: {converged_pct:.1f}%")

print("\n4. EXECUTION PROXY")
# 显示文字：平值期权买卖价差中位数：`{spread_by_moneyness.filter(pl.col('moneyness') == 1.0)['median_spread'][0]:.1%}`
print(
    f"   Median ATM spread: {spread_by_moneyness.filter(pl.col('moneyness') == 1.0)['median_spread'][0]:.1%}"
)

print("\n5. INFORMATION CONTENT")
# 显示文字：IV 变化与未来收益率的相关系数：`{correlation:.4f}`
print(f"   IV-Return Correlation: {correlation:.4f}")

print("\n" + "=" * 70)
print("DATASET SUPPORTS TWO CASE STUDIES:")
# 显示文字：sp500_equity_option_analytics — 使用 IV 特征交易股票
print("  sp500_equity_option_analytics — IV features used to trade equities")
# 显示文字：sp500_options                  — 卖出跨式组合以获取权利金，并每日进行 delta 对冲
print("  sp500_options                  — short-straddle harvest with daily delta hedge")
print("=" * 70)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **收敛代码决定哪些记录可纳入分析。** 文件中约三分之一记录的隐含波动率来自外推、插值，或根据配对的看涨或看跌期权反推，并非直接由该合约的报价求得。上文直接从数据中输出了确切占比和全部代码，这里不再手工列举，因为供应商只要新增一个代码，手工维护的清单就会失准。读者可能只想到要查五种代码，而这份文件里的代码数是这个数的两倍。
#
# 2. **期权链的结构。** 每个标的每天都有数十个到期日和众多行权价，因此，期权链是由行权价、到期日和期权类型（看涨或看跌）构成的三维网格。这里的每一节都考察了这个网格的一个切面。
#
# 3. **五项希腊字母指标检查中，有四项由公式直接决定，一项存在例外。** 在每一行 IV 求解收敛的记录中，delta 都介于负一和正一之间，gamma 和 vega 均非负，隐含波动率为正。theta 并非总是非正，这也符合理论：深度实值的欧式看跌期权在行权时将按行权价收款，这笔款项对应的利息效应可能超过时间价值衰减的影响。未满足约束的比例很小，与这一解释所预期的幅度相符。如果设一个能让 theta“通过”的阈值，就会掩盖唯一值得细看的那一行结果。
#
# 4. **在这个数据子集中就能看到波动率曲面。** 八只股票一年的数据中，波动率微笑、偏斜和期限结构都清晰可见。因此，这个子集适合用来讲解曲面形态，尽管它远不足以支持关于曲面形态的一般性结论。
#
# 5. **隐含波动率急升缓降。** 2020 年三月，隐含波动率在几周内升至原来的数倍，到了十二月仍未回到一月的水平，而指数早已恢复。预期波动率见顶与指数触底并非同一天，图中分别标出了这两个日期，让两者的时间差一目了然。
#
# 6. **两翼的高交易成本体现在价差分布的尾部，中位数反映不出来。** 接近平值与远离平值的合约，其买卖价差中位数几乎相同，但第九十百分位数相差很大。价差超过买卖中间价一半的报价，在两翼出现的频率是平值附近的数倍。按价差中位数拟合的成本模型在平值附近估算得大致准确，却会在两翼严重低估成本，而那里恰恰是买入凸性的策略希望交易的区域。
#
# 7. **IV 与收益率的关系仍是一个假设，尚不能视为结论。** 相关系数为负，绝对值很小。无论剔除暴跌窗口，还是减少样本、只保留不重叠的窗口，系数都基本不变。不过，原始观测窗口按构造就有重叠，八个标的算不上有代表性的横截面，而且各标的相关系数的符号也不完全一致。第 9 章将在适合的条件下检验这一假设。
#
# <a id="data-limitations"></a>
#
# ## 数据局限
#
# - **缺少成交量和未平仓量**：无法直接按流动性筛选。
# - **只有每日快照**：缺少 gamma 剥头皮交易所需的日内变动数据。
# - **以价差作为代理指标**：买卖价差是唯一可用的执行成本指标。
#
# <a id="next-steps"></a>
#
# ## 后续步骤
#
# - `08_options_greeks_computation`：从头计算希腊字母指标，并与这里使用的供应商数值进行核对。
# - 第 8 章：为机器学习构建 IV 曲面特征。
# - 第 9 章：基于模型提取特征（PCA、自编码器）。
# - 第 12 章：针对股票和期权预测目标构建机器学习模型。
# - 第 16 章：使用这些特征进行回测。
