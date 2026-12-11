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
# <a id="structural-and-cross-instrument-features"></a>
#
# # 结构性特征与跨品种特征
#
# **第 8 章：特征工程**
# **对应小节**：8.3，结构性特征与跨品种特征
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本笔记本演示需要**单一资产价格序列以外的数据**才能构建的特征：期限结构、跨品种关系及衍生品隐含指标。这些特征反映的信息无法从任何一条单独的价格历史中看出。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 用期货期限结构计算持有收益（展期收益率）。
# 2. 构建跨资产贝塔及领先－滞后相关特征。
# 3. 提取期权隐含特征：平值隐含波动率、风险逆转、隐含波动率期限结构和波动率风险溢价（VRP）。
# 4. 理解期权特征对波动率曲面构建口径稳定性的要求。
#
# <a id="feature-families-covered"></a>
#
# ## 涵盖的特征族
#
# | 特征族 | 代表特征 | 数据来源 |
# |--------|------------------------|-------------|
# | **持有收益与期限结构** | 展期收益率、曲线斜率与曲率 | CME 期货 |
# | **跨资产结构** | 滚动贝塔、领先滞后、相对价值 | ETF |
# | **期权隐含特征** | 平值隐含波动率、风险逆转、VRP、期限斜率 | 标普 500 期权 |
#
# <a id="data-policy"></a>
#
# ## 数据使用原则
#
# 全部示例均使用**真实数据**，包括 CME 期货、ETF 和标普 500 期权。

# %%
# 中文说明
# 结构性与跨品种特征：持有收益、跨资产及期权隐含特征族。
"""Structural and Cross-Instrument Features: carry, cross-asset, and options-implied families."""

from __future__ import annotations

from datetime import datetime
from typing import cast

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from utils.paths import get_chapter_dir

# 导入 utils.style 会注册并激活 ML4T 的 Plotly 模板，将统一的配色、字体和网格线设为全仓默认。下方所有 Plotly 图都继承书中样式；Matplotlib 样式由 matplotlibrc 控制。
from utils.style import COLORS, show_plotly_with_alt, show_with_alt

# %% tags=["parameters"]
SEED = 42
FUTURES_START_DATE = ""
ETF_START_DATE = ""
OPT_SYMBOLS = ["AAPL", "MSFT", "GOOGL", "AMZN", "JPM", "BA", "XOM", "KO"]
OPTIONS_START_DATE = "2019-01-01"


# %%
def ensure_df(df: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    # 中文说明
    # 将加载器输出统一转换成即时求值的数据表，方便在笔记本中使用。
    """Normalize loader outputs to eager DataFrames for notebook use."""
    return cast(pl.DataFrame, df.collect() if isinstance(df, pl.LazyFrame) else df)


# %% [markdown]
# ---
#
# <a id="part-1-carry-and-term-structure"></a>
#
# # 第 1 部分：持有收益与期限结构
#
# 持有收益特征反映**风险补偿**，即在价格不变时持有头寸所获得的收益。期货的展期收益率是典型例子。
#
# 对已挂牌合约中到期最早的两个合约，核心公式为：
#
# $$\text{carry}_{t,c} = \ln\frac{F_{t,c}^{\text{near}}}{F_{t,c}^{\text{far}}} \times \frac{12}{M_{t,c}}$$
#
# 其中 $M_{t,c}$ 表示两个合约月份之间相隔的月数。
#
# - 正持有收益（近高远低，backwardation）：近月价高于远月，持有人展期有收益。
# - 负持有收益（近低远高，contango）：近月价低于远月，持有人展期须付出成本。

# %% [markdown]
# <a id="load-futures-data"></a>
#
# ## 载入期货数据

# %%
from data import load_cme_futures
from data.futures.contracts import annualized_carry, expiry_ordered_curve

# 选择横跨不同资产类别的 4 个流动期货品种。
PRODUCTS = ["ES", "CL", "GC", "ZN"]

futures = ensure_df(load_cme_futures(products=PRODUCTS, tenors=[0, 1, 2]))

if FUTURES_START_DATE:
    futures = futures.filter(
        pl.col("session_date") >= datetime.strptime(FUTURES_START_DATE, "%Y-%m-%d")
    )

# 显示文字：期货：`{len(futures):,}` 行
print(f"Futures: {len(futures):,} rows")
print(f"Products: {futures['product'].unique().sort().to_list()}")
print(f"Tenors: {futures['tenor'].unique().sort().to_list()}")
# 显示文字：日期范围：`{futures['session_date'].min()}` 至 `{futures['session_date'].max()}`
print(f"Date range: {futures['session_date'].min()} to {futures['session_date'].max()}")

# %% [markdown]
# <a id="roll-yield-manual-implementation"></a>
#
# ## 展期收益率（手工实现）
#
# 展期收益率是近月与远月合约价格之比取对数后年化。面板的 `tenor` 列按各交易日的成交量给合约排名；临近到期，旧合约仍有交易，但主要成交量可能已转到下一合约，因此 tenor 1 可能比 tenor 0 更早到期。要得到真正的期限曲线，须按 `contract_month` 排列合约。


# %%
def compute_roll_yield(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 计算到期最早的两个合约之间的年化展期收益率。
    #
    # 读取 ``raw_close`` 而非调整后的序列。这里的期限结构取同一时点不同合约的*价格水平*之比。按比率调整的序列已将各期限历次展期的累计影响计入价格水平，因此这些调整后的价格水平并不代表当时的期限曲线。
    """Annualized roll yield between the two contracts with the earliest expiries.

    Reads ``raw_close`` rather than the adjusted series. Term structure is a ratio of
    contemporaneous contract *levels*, and the ratio-adjusted series bakes each tenor's
    accumulated roll history into its level, which is not the curve.
    """
    curve = expiry_ordered_curve(df, time_col="session_date", points=2)
    return (
        curve.with_columns(
            annualized_carry(pl.col("f0"), pl.col("f1"), pl.col("m0"), pl.col("m1")).alias(
                "roll_yield_ann"
            )
        )
        .drop_nulls("roll_yield_ann")
        .sort(["product", "session_date"])
    )


carry_df = compute_roll_yield(futures)

# 显示文字：展期收益率（各品种最后几行）：
print("Roll yield (last rows per product):")
for product in PRODUCTS:
    row = carry_df.filter(pl.col("product") == product).tail(1)
    if len(row) > 0:
        ry = row["roll_yield_ann"][0]
        print(f"  {product}: {ry:+.4f} ({'backwardation' if ry > 0 else 'contango'})")

# %% [markdown]
# <a id="term-structure-slope-and-curvature"></a>
#
# ## 期限结构斜率与曲率
#
# 用最近三个到期合约还可提取斜率与曲率：
#
# - **斜率**：$(F_0 - F_2) / F_0$，表示期限结构的总体方向。
# - **曲率**：$F_0 - 2 \cdot F_1 + F_2$，表示三档的蝶式形态。


# %%
def compute_term_structure_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 用最近三个到期合约的 raw_close 价格计算斜率和曲率。
    """Compute slope and curvature from the three nearest expiries (raw_close levels)."""
    ts = expiry_ordered_curve(df, time_col="session_date", points=3).drop_nulls("f2")
    return ts.with_columns(
        [
            # 斜率：标准化的近远月价差。
            ((pl.col("f0") - pl.col("f2")) / pl.col("f0")).alias("ts_slope"),
            # 曲率：蝶式价差，正值表示中部隆起。
            (pl.col("f0") - 2 * pl.col("f1") + pl.col("f2")).alias("ts_curvature"),
        ]
    )


ts_df = compute_term_structure_features(futures)

# 显示文字：期限结构特征：
print("\nTerm structure features:")
ts_df.select(["session_date", "product", "ts_slope", "ts_curvature"]).tail(8)

# %% [markdown]
# <a id="visualize-carry-across-products"></a>
#
# ## 绘图比较各品种的持有收益

# %%
# 用 21 日指数移动平均平滑持有收益以便绘图。
carry_smooth = carry_df.sort(["product", "session_date"]).with_columns(
    pl.col("roll_yield_ann")
    .ewm_mean(span=21, ignore_nulls=True)
    .over("product")
    .alias("carry_ema21")
)

fig = make_subplots(
    rows=2,
    cols=2,
    subplot_titles=[f"{p}: annualized roll yield" for p in PRODUCTS],
    vertical_spacing=0.12,
    horizontal_spacing=0.08,
)

for idx, product in enumerate(PRODUCTS):
    row, col = idx // 2 + 1, idx % 2 + 1
    subset = carry_smooth.filter(pl.col("product") == product)
    fig.add_trace(
        go.Scatter(
            x=subset["session_date"].to_list(),
            y=subset["carry_ema21"].to_list(),
            name=product,
            fill="tozeroy",
        ),
        row=row,
        col=col,
    )
    fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=row, col=col)

# 显示文字：各期货品种的持有收益（展期收益率）
fig.update_layout(height=500, title="Carry (Roll Yield) Across Products", showlegend=False)
# 显示文字：展期收益率（年化）
fig.update_yaxes(title_text="Roll Yield (ann.)", row=1, col=1)
fig.update_yaxes(title_text="Roll Yield (ann.)", row=2, col=1)
# 显示文字：四幅图按两行两列排列，各显示一个品种截至 2020 年代中期约十五年的年化展期收益率，并以虚线标出零值。各图纵轴独立且尺度差异很大，跨图只能比较在零线上方或下方。ES 在约 2017 年之前略高于零，2010 年代后段略低于零，2020 年出现向上尖峰，自 2022 年起持续位于零下区间。CL 大部分时间接近零，2010 年代中期有数次跌入负区间，2020 年有一次远超其他变动的孤立暴跌，单凭它就决定了此图的纵轴范围。GC 整段都在零下，早年接近零，自 2023 年起负值最深。ZN 在 2010 年代的大部分时间为正，最初几年最高，2019 年前后及 2023、2024 年有若干阶段略低于零。
show_plotly_with_alt(
    fig,
    (
        "A two-by-two grid of annualized roll yield, one panel per product, over roughly "
        "fifteen years to the mid-2020s, each drawn against a dashed zero line. Each panel "
        "has its own vertical scale and they differ greatly, so only the position relative "
        "to zero is comparable between panels. ES sits a little above zero until about "
        "2017, just below it through the late 2010s, spikes upward in 2020 and from 2022 "
        "settles into a sustained band below zero. CL is close to zero for most of the "
        "span apart from dips below it in the mid-2010s and one isolated plunge in 2020 "
        "that reaches far beyond anything else in the grid and sets that panel's scale on "
        "its own. GC stays below zero for the whole span, close to it in the early years "
        "and at its deepest from 2023. ZN is above zero for most of the 2010s, highest in "
        "the early years, and spends stretches around 2019 and in 2023 and 2024 just below zero."
    ),
)

# %% [markdown]
# 四幅图的振幅差异很大，因此各有自己的纵轴，跨图可比较的是符号。应统计正负出现的频率，而非比较图形高度。

# %%
backwardation = (
    carry_df.drop_nulls("roll_yield_ann")
    .group_by("product")
    .agg(
        [
            (pl.col("roll_yield_ann") > 0).mean().alias("share_backwardated"),
            pl.col("roll_yield_ann").median().alias("median_roll_yield"),
            pl.len().alias("n_sessions"),
        ]
    )
    .sort("share_backwardated", descending=True)
)
# 显示文字：各品种处于近高远低（展期收益为正）的交易日占比：
print("share of sessions in backwardation (positive roll yield), by product:")
print(backwardation)

# %% [markdown]
# **解读**：请看上方输出的占比。四幅图采用不同的纵轴刻度，不能直接比较图形高度。近高远低时，近月合约价格高于远月合约，持有人展期可赚取差额。近低远高时则相反，持有人展期需要支付差额。表格显示，在本样本中，各品种处于这两种状态的交易日各占多大比例。
#
# 可将常见解释与数据对照，不能用解释代替数据。CL 等能源期货出现近高远低，通常被解读为现货供应紧张，市场愿意为今天就能拿到的一桶油支付溢价。黄金是近低远高的典型例子，因为仓储与融资成本占主导，又没有便利收益来抵消这些成本。对于 ZN 这样的国债期货，要将票息与融资利率相比较，两者之差决定持有收益的正负。ES 的持有收益则取决于股息与融资成本之间的关系。表格可用来核对本样本是否符合上述各项解释，但这么短的样本不足以就任何一项解释下定论。
#
# **加密资产资金费率**的结算周期不同，每 8 小时结算一次，波动也大得多。完整分析见 `crypto_perps_funding` 案例。
#
# **完整流程**：`cme_futures` 案例将这些特征应用于全部 30 个 CME 品种，并妥善处理换月和横截面排名。

# %% [markdown]
# <a id="book-figure-cross-sectional-roll-yield-snapshot"></a>
#
# ### 书中图：横截面展期收益率快照
#
# 载入全部 CME 品种，取同一日期的年化展期收益率，按大小排序绘制快照。这就是本节典型的持有收益信号。

# %%
import matplotlib.pyplot as plt

# 载入全部品种以构建横截面。
all_futures = ensure_df(load_cme_futures(tenors=[0, 1, 2]))

# 计算所有品种的展期收益率。
all_carry = compute_roll_yield(all_futures)

# 选择覆盖充分的代表性日期，即品种数最多的日期中最新的一天。
date_counts = all_carry.group_by("session_date").len().sort("len", descending=True)
len_max = date_counts["len"].max() if len(date_counts) > 0 else 0
max_products = len_max if isinstance(len_max, int) else 0
min_products = min(15, max_products) if max_products > 0 else 1
snapshot_date = date_counts.filter(pl.col("len") >= min_products)["session_date"].max()

snapshot = (
    all_carry.filter(pl.col("session_date") == snapshot_date)
    .select(["product", "roll_yield_ann"])
    .drop_nulls()
    .sort("roll_yield_ann")
)

# 显示文字：快照日期：`{snapshot_date}`
print(f"Snapshot date: {snapshot_date}")
print(f"Products: {len(snapshot)}")

# %%
# 建立行业映射以设置填充图案。
SECTORS = {
    "CL": "Energy",
    "HO": "Energy",
    "NG": "Energy",
    "RB": "Energy",
    "GC": "Gold/Silver",
    "SI": "Gold/Silver",
    "HG": "Metals",
    "PA": "Metals",
    "PL": "Metals",
    "ZC": "Agriculture",
    "ZS": "Agriculture",
    "ZW": "Agriculture",
    "ZM": "Agriculture",
    "ZL": "Agriculture",
    "KC": "Agriculture",
    "CT": "Agriculture",
    "SB": "Agriculture",
    "CC": "Agriculture",
    "LC": "Agriculture",
    "LH": "Agriculture",
    "FC": "Agriculture",
    "LE": "Agriculture",
    "HE": "Agriculture",
    "GF": "Agriculture",
    "ES": "Financials",
    "NQ": "Financials",
    "YM": "Financials",
    "RTY": "Financials",
    "ZN": "Rates",
    "ZB": "Rates",
    "ZF": "Rates",
    "ZT": "Rates",
    "GE": "Rates",
    "6E": "FX",
    "6J": "FX",
    "6B": "FX",
    "6A": "FX",
    "6C": "FX",
    "6S": "FX",
}
SECTOR_GRAYS = {
    "Energy": "0.15",
    "Gold/Silver": "0.30",
    "Metals": "0.40",
    "Agriculture": "0.55",
    "Financials": "0.70",
    "Rates": "0.80",
    "FX": "0.90",
}

# %% [markdown]
# 柱线、状态注释与行业图例在同一单元中绘制。内联后端会在建图单元结束时输出图像，若在后面的单元才添加图例，最先展示的柱图将缺少图例。

# %%
products = snapshot["product"].to_list()
yields = snapshot["roll_yield_ann"].to_list()
colors = [SECTOR_GRAYS.get(SECTORS.get(p, "Other"), "0.50") for p in products]

fig_mpl, ax = plt.subplots(figsize=(12, 5))
ax.bar(range(len(products)), yields, color=colors, edgecolor="black", linewidth=0.5)
ax.set_xticks(range(len(products)))
ax.set_xticklabels(products, fontsize=7, rotation=45, ha="right")
ax.axhline(y=0, color="black", linewidth=0.8)
# 显示文字：年化展期收益率
ax.set_ylabel("Annualized Roll Yield")
# 显示文字：各 CME 品种的年化展期收益率（`{snapshot_date}`）
ax.set_title(f"Annualized Roll Yield Across CME Products ({snapshot_date})")

# 标注期限结构状态。
y_max, y_min = (max(yields), min(yields)) if yields else (0.1, -0.1)
text_kw = dict(ha="center", va="center", fontsize=8, style="italic", color="0.3")
# 显示文字：近高远低（backwardation）
# 持有人取得展期收益
ax.text(len(products) * 0.75, y_max * 0.7, "Backwardation\n(holder earns)", **text_kw)
# 显示文字：近低远高（contango）
# 持有人支付展期成本
ax.text(len(products) * 0.25, y_min * 0.7, "Contango\n(holder pays)", **text_kw)

# 为灰度填充添加紧凑的行业图例。
unique_sectors = sorted(set(SECTORS.get(p, "Other") for p in products))
legend_handles = [
    plt.Rectangle((0, 0), 1, 1, fc=SECTOR_GRAYS.get(s, "0.50"), ec="black", lw=0.5)
    for s in unique_sectors
]
ax.legend(legend_handles, unique_sectors, loc="upper left", fontsize=7, frameon=False, ncol=4)

# 显示文字：柱状图展示单个快照日各 CME 品种的年化展期收益率，左边最负、右边最正，实线标出零。柱体使用不同灰阶，对应上方行业图例。多数品种密集于零上下较窄的区间。左尾有一个农产品合约明显低于其他品种，其后两根也为农产品；右尾由一个能源合约主导，柱高是第二高的数倍。斜体标注解释：零线上方是持有人获益的近高远低，线下则是持有人付费的近低远高。
show_with_alt(
    fig_mpl,
    (
        "A bar chart of annualized roll yield across the CME product set on a single "
        "snapshot date, sorted from most negative on the left to most positive on the "
        "right, with a solid line at zero. Bars are filled in shades of grey keyed to a "
        "sector legend across the top. Most products cluster in a shallow band just "
        "either side of zero. The left tail is led by a single agriculture contract "
        "reaching well below the rest, followed by two more agriculture bars. The right "
        "tail is dominated by one energy contract whose bar towers over everything else "
        "in the chart, several times the height of the next largest. Italic annotations "
        "label the region above zero as backwardation, where the holder earns, and the "
        "region below as contango, where the holder pays."
    ),
)

# %%
# 保存数据，使书稿绘图脚本能以印刷分辨率重新绘制。
_FIG_8_4_ARTIFACT = (
    get_chapter_dir(8) / "output" / "book_figure_artifacts" / "figure_8_4_carry_roll_yield.parquet"
)
_FIG_8_4_ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
snapshot.with_columns(pl.lit(snapshot_date).alias("snapshot_date")).write_parquet(_FIG_8_4_ARTIFACT)

# %% [markdown]
# ---
#
# <a id="part-2-cross-asset-structure-and-relative-value"></a>
#
# # 第 2 部分：跨资产结构与相对价值
#
# 跨资产特征描述品种*之间*的关系：
# - **滚动贝塔**：对共同因子（市场或行业）的敏感度。
# - **领先－滞后**：不同市场间的时间关系。
# - **相对价值**：相对同组均值的偏离，以 z 分数表示。

# %% [markdown]
# <a id="load-etf-data"></a>
#
# ## 载入 ETF 数据

# %%
from data import load_etfs

etfs = load_etfs().sort(["symbol", "timestamp"])

if ETF_START_DATE:
    etfs = etfs.filter(pl.col("timestamp") >= datetime.strptime(ETF_START_DATE, "%Y-%m-%d"))

# 选择市场、行业、债券及黄金 ETF 子集用于跨资产分析。
CA_SYMBOLS = ["SPY", "QQQ", "XLF", "XLE", "XLK", "XLV", "TLT", "GLD"]
ca_etfs = etfs.filter(pl.col("symbol").is_in(CA_SYMBOLS)).sort(["symbol", "timestamp"])

# 显示文字：跨资产标的池：`{ca_etfs['symbol'].n_unique()}` 项资产，`{len(ca_etfs):,}` 行
print(f"Cross-asset universe: {ca_etfs['symbol'].n_unique()} assets, {len(ca_etfs):,} rows")

# %% [markdown]
# <a id="rolling-beta-to-market"></a>
#
# ## 相对市场的滚动贝塔
#
# 滚动贝塔衡量随时间变化的市场因子敏感度：
#
# $$\beta_{t,a} = \frac{\text{Cov}(r_a, r_m)_t}{\text{Var}(r_m)_t}$$
#
# 面板将八只 ETF 堆叠在同一张表中，因此每只 ETF 的滚动窗口都要重新开始。如果直接沿所有行滚动，第二只及之后每只 ETF 的首批窗口就会纳入前一只 ETF 的收益。关联操作不保证保留输入行的次序，所以要先显式排序，再用 `.over("symbol")` 使窗口分组重启。只有收齐全部 63 个交易日才输出贝塔，以保证 `beta_63d` 名副其实。

# %%
from ml4t.engineer.features.cross_asset import beta_to_market

# 计算收益率。
ca_returns = ca_etfs.with_columns(pl.col("close").pct_change().over("symbol").alias("ret"))

# 取 SPY 收益率作为市场因子。
spy_ret = ca_returns.filter(pl.col("symbol") == "SPY").select(
    pl.col("timestamp"), pl.col("ret").alias("market_ret")
)

# 将市场收益率关联至所有 ETF。
ca_with_market = ca_returns.join(spy_ret, on="timestamp", how="inner").sort(["symbol", "timestamp"])

# 各 ETF 各用一个 63 日滚动贝塔窗口。
beta_df = ca_with_market.with_columns(
    beta_to_market("ret", "market_ret", window=63, min_periods=63).over("symbol").alias("beta_63d")
)

# 显示最新的横截面。
latest = beta_df["timestamp"].max()
# 显示文字：相对 SPY 的 63 日滚动贝塔（`{latest}`）：
print(f"Rolling 63-day Beta to SPY ({latest}):")
(
    beta_df.filter(pl.col("timestamp") == latest)
    .select(["symbol", "beta_63d"])
    .sort("beta_63d", descending=True)
)

# %% [markdown]
# <a id="beta-adjusted-residual-momentum"></a>
#
# ## 经贝塔调整的残差动量
#
# 扣除市场贡献，以分离各证券特有的动量：
#
# $$r^{\text{resid}}_{t,a} = r_{t,a} - \beta_{t,a} \cdot r_{t,m}$$

# %%
# 计算残差收益率及残差动量。
resid_mom_df = (
    beta_df.with_columns(
        (pl.col("ret") - pl.col("beta_63d") * pl.col("market_ret")).alias("resid_ret")
    )
    .sort(["symbol", "timestamp"])
    .with_columns(
        [
            pl.col("ret").rolling_sum(21).over("symbol").alias("raw_mom_21d"),
            pl.col("resid_ret").rolling_sum(21).over("symbol").alias("resid_mom_21d"),
        ]
    )
)

# 比较最新日期的原始动量与残差动量。
# 显示文字：21 日原始动量与残差动量（`{latest}`）：
print(f"\nRaw vs Residual 21d Momentum ({latest}):")
(
    resid_mom_df.filter(pl.col("timestamp") == latest)
    .select(["symbol", "raw_mom_21d", "resid_mom_21d", "beta_63d"])
    .sort("resid_mom_21d", descending=True)
)

# %% [markdown]
# **解读**：高贝塔 ETF（XLK、QQQ）的原始动量常常很强，却很大程度上由市场驱动。残差动量分离 ETF 的特有成分，正是轮动策略希望捕捉的部分。

# %% [markdown]
# <a id="lead-lag-correlations"></a>
#
# ## 领先－滞后相关

# %% [markdown]
# SPY 是否领先行业 ETF？下面把 t 时刻 SPY 收益与 t 加滞后期的各行业收益配对。若正滞后处有非零相关，表示 SPY 先动。

# %%
sectors = ["XLF", "XLE", "XLK", "XLV"]

for sector in sectors:
    sector_ret = ca_returns.filter(pl.col("symbol") == sector).select(
        pl.col("timestamp"), pl.col("ret").alias("sector_ret")
    )
    paired = spy_ret.join(sector_ret, on="timestamp", how="inner").drop_nulls()

    if len(paired) > 252:
        # 滞后相关：SPY_t 与 Sector_{t+1}。
        corr_0 = paired.select(pl.corr("market_ret", "sector_ret")).item()
        # 滞后 1 期：移动行业收益率序列。
        paired_lag = paired.with_columns(pl.col("sector_ret").shift(-1).alias("sector_ret_lag1"))
        corr_1 = paired_lag.drop_nulls().select(pl.corr("market_ret", "sector_ret_lag1")).item()
        # 显示文字：SPY → `{sector}`：同期相关=`{corr_0:.3f}`，滞后 1 期相关=`{corr_1:.3f}`
        print(f"  SPY → {sector}: contemporaneous={corr_0:.3f}, lag-1={corr_1:.3f}")

# %% [markdown]
# **解读**：若滞后 1 期的相关（SPY_t 与 Sector_{t+1}）显著为正，SPY 可能领先该行业。如果领先是真实的，而非陈旧报价造成的假象（例如流动性较差的行业 ETF 在 SPY 之前便发生最后一笔交易），它就可能成为可交易信号。必须核实所谓“领先”时刻，领先品种确有成交。

# %% [markdown]
# <a id="deviation-from-peer-mean-relative-value-z-score"></a>
#
# ## 偏离同组均值（相对价值 z 分数）
#
# 对各只 ETF 计算其收益率偏离当期横截面均值有多远：
#
# $$z_{t,a} = \frac{r_{t,a} - \bar{r}_t}{\sigma_t}$$

# %%
# 计算 21 日动量的横截面 z 分数。
cs_mom = ca_returns.sort(["symbol", "timestamp"]).with_columns(
    pl.col("ret").rolling_sum(21).over("symbol").alias("mom_21d")
)

cs_zscore = cs_mom.with_columns(
    (
        (pl.col("mom_21d") - pl.col("mom_21d").mean().over("timestamp"))
        / pl.col("mom_21d").std().over("timestamp")
    ).alias("mom_21d_zscore")
)

# 显示文字：相对价值 z 分数（`{latest}`）：
print(f"\nRelative value z-scores ({latest}):")
(
    cs_zscore.filter(pl.col("timestamp") == latest)
    .select(["symbol", "mom_21d", "mom_21d_zscore"])
    .sort("mom_21d_zscore", descending=True)
)

# %% [markdown]
# **解读**：相对价值 z 分数可识别偏离同组走势的资产。+2 表示该资产 21 日动量比横截面均值高两个标准差；依策略不同，可视为均值回归候选，或用来确认价格突破。

# %% [markdown]
# **完整流程**：`etfs` 案例（`case_studies/etfs/03_financial_features`）对全部 100 只 ETF 应用跨资产特征。`fx_pairs` 案例则为货币对构建类似的相对价值特征。

# %% [markdown]
# ---
#
# <a id="part-3-options-implied-features"></a>
#
# # 第 3 部分：期权隐含特征
#
# 期权价格包含市场对未来结果的概率判断。四种关键特征分别捕捉不同信息：
#
# | 特征 | 衡量什么 | 角色 |
# |---------|-----------------|------|
# | ATM IV（平值隐含波动率） | 未来预期波动率 | 状态 |
# | 风险逆转（25$\delta$ 偏斜） | 有方向的恐惧或贪婪 | 状态 |
# | 隐含波动率期限结构斜率 | 近期相对远期的压力 | 状态 |
# | VRP（IV 减 RV） | 方差风险溢价的代理 | 信号／状态 |

# %% [markdown]
# <a id="load-options-and-equity-data"></a>
#
# ## 载入期权与股票数据

# %%
from data import load_sp500_daily_bars, load_sp500_options_eda

options: pl.DataFrame = ensure_df(
    load_sp500_options_eda(
        symbols=OPT_SYMBOLS,
        start_date=OPTIONS_START_DATE,
        include_greeks=True,
    )
)
# 质量筛选：只保留隐含波动率求解收敛的记录。
options = options.filter(pl.col("iv_convergence") == "Converged")

equities: pl.DataFrame = ensure_df(
    load_sp500_daily_bars(
        symbols=OPT_SYMBOLS,
        start_date=OPTIONS_START_DATE,
    )
)

# 显示文字：期权：`{len(options):,}` 行，`{options['symbol'].n_unique()}` 项资产
print(f"Options: {len(options):,} rows, {options['symbol'].n_unique()} assets")
# 显示文字：日期范围：`{options['timestamp'].min()}` 至 `{options['timestamp'].max()}`
print(f"Date range: {options['timestamp'].min()} to {options['timestamp'].max()}")
# 显示文字：股票：`{len(equities):,}` 行
print(f"Equities: {len(equities):,} rows")

# %% [markdown]
# <a id="atm-implied-volatility"></a>
#
# ## 平值隐含波动率
#
# 平值 IV 表示市场对期权存续期内未来波动率的预期。下方按**价内外程度**筛选合约：`compute_atm_iv` 保留执行价相对于标的价格的价内外程度落在 `moneyness_range` 内、且剩余期限落在 `dte_range` 内的看涨期权，然后逐日选取最接近平值的执行价。当期权接近平值且距到期约一个月时，最接近平值的看涨期权的 Delta 约为二分之一，“50 Delta”这一称呼由此而来。整个筛选过程既不读取 Delta，也不依据 Delta 选择合约。默认参数见下方函数签名。


# %%
def compute_atm_iv(
    df: pl.DataFrame,
    dte_range: tuple[int, int] = (25, 35),
    moneyness_range: tuple[float, float] = (0.98, 1.02),
) -> pl.DataFrame:
    # 中文说明
    # 按证券和日期计算平值隐含波动率。
    #
    # 选择接近平值且距到期约 30 天的看涨期权。
    """
    Compute ATM implied volatility per symbol per day.

    Selects calls near ATM with ~30 days to expiry.
    """
    return (
        df.with_columns((pl.col("strike") / pl.col("underlying_price")).alias("moneyness"))
        .filter(pl.col("moneyness").is_between(*moneyness_range))
        .filter(pl.col("days_to_maturity").is_between(*dte_range))
        .filter(pl.col("call_put") == "C")
        # 按日期和资产选取最接近平值的执行价。
        .with_columns((pl.col("moneyness") - 1.0).abs().alias("atm_dist"))
        .sort(["timestamp", "symbol", "atm_dist"])
        .group_by(["timestamp", "symbol"])
        .first()
        .select(["timestamp", "symbol", "underlying_price", "implied_vol"])
        .rename({"implied_vol": "iv_atm_30"})
        .sort(["symbol", "timestamp"])
    )


atm_iv = compute_atm_iv(options)
# 显示文字：平值 IV：`{len(atm_iv):,}` 行
print(f"ATM IV: {len(atm_iv):,} rows")
atm_iv.head(5)

# %% [markdown]
# <a id="risk-reversal-25-delta-skew"></a>
#
# ## 风险逆转（25 Delta 偏斜）
#
# 风险逆转衡量方向性偏斜，即下行保护相对上行敞口的价格：
#
# $$\mathrm{RR}_{25\delta} = IV_{25\delta,\,\mathrm{put}} - IV_{25\delta,\,\mathrm{call}}$$
#
# 按此约定，正值表示看跌期权更昂贵，市场担忧暴跌。


# %%
def compute_risk_reversal(
    df: pl.DataFrame,
    dte_range: tuple[int, int] = (25, 35),
    otm_put_range: tuple[float, float] = (0.93, 0.97),
    otm_call_range: tuple[float, float] = (1.03, 1.07),
) -> pl.DataFrame:
    # 中文说明
    # 计算 25 Delta 风险逆转（看跌 IV 减看涨 IV）。
    #
    # 正值表示看跌期权较贵，反映看跌偏斜或对暴跌的担忧。
    """
    Compute 25-delta risk reversal (put IV - call IV).

    Positive = puts more expensive (bearish skew / crash fear).
    """
    df = df.with_columns((pl.col("strike") / pl.col("underlying_price")).alias("moneyness")).filter(
        pl.col("days_to_maturity").is_between(*dte_range)
    )

    # 虚值看跌期权。
    otm_puts = (
        df.filter((pl.col("call_put") == "P") & pl.col("moneyness").is_between(*otm_put_range))
        .group_by(["timestamp", "symbol"])
        .agg(pl.col("implied_vol").mean().alias("iv_put_25d"))
    )

    # 虚值看涨期权。
    otm_calls = (
        df.filter((pl.col("call_put") == "C") & pl.col("moneyness").is_between(*otm_call_range))
        .group_by(["timestamp", "symbol"])
        .agg(pl.col("implied_vol").mean().alias("iv_call_25d"))
    )

    return (
        otm_puts.join(otm_calls, on=["timestamp", "symbol"], how="inner")
        .with_columns((pl.col("iv_put_25d") - pl.col("iv_call_25d")).alias("risk_reversal_25d"))
        .sort(["symbol", "timestamp"])
    )


rr_df = compute_risk_reversal(options)
# 显示文字：风险逆转：`{len(rr_df):,}` 行
print(f"Risk reversal: {len(rr_df):,} rows")
rr_df.head(5)

# %% [markdown]
# <a id="iv-term-structure-slope"></a>
#
# ## 隐含波动率期限结构斜率
#
# 短期 IV 与长期 IV 的比值体现近期压力：
#
# $$\text{Term Slope} = \frac{IV_{\text{short}}}{IV_{\text{long}}}$$
#
# - $> 1$：期限结构倒挂，提示近期压力或对临近事件的担忧。
# - $< 1$：正常的近低远高形态，市场较平静。


# %%
def compute_iv_term_slope(
    df: pl.DataFrame,
    short_dte: tuple[int, int] = (8, 30),
    long_dte: tuple[int, int] = (60, 180),
    moneyness_range: tuple[float, float] = (0.98, 1.02),
) -> pl.DataFrame:
    # 中文说明
    # 计算隐含波动率期限斜率，即短期平值 IV / 长期平值 IV。
    """
    Compute IV term structure slope = short-dated ATM IV / long-dated ATM IV.
    """
    atm = (
        df.with_columns((pl.col("strike") / pl.col("underlying_price")).alias("moneyness"))
        .filter(pl.col("moneyness").is_between(*moneyness_range))
        .filter(pl.col("call_put") == "C")
    )

    short_iv = (
        atm.filter(pl.col("days_to_maturity").is_between(*short_dte))
        .group_by(["timestamp", "symbol"])
        .agg(pl.col("implied_vol").mean().alias("iv_short"))
    )

    long_iv = (
        atm.filter(pl.col("days_to_maturity").is_between(*long_dte))
        .group_by(["timestamp", "symbol"])
        .agg(pl.col("implied_vol").mean().alias("iv_long"))
    )

    EPSILON = 1e-10
    return (
        short_iv.join(long_iv, on=["timestamp", "symbol"], how="inner")
        .with_columns(
            (pl.col("iv_short") / pl.col("iv_long").clip(EPSILON, None)).alias("iv_term_slope")
        )
        .sort(["symbol", "timestamp"])
    )


term_df = compute_iv_term_slope(options)
# 显示文字：隐含波动率期限斜率：`{len(term_df):,}` 行
print(f"IV term slope: {len(term_df):,} rows")
term_df.head(5)

# %% [markdown]
# <a id="variance-risk-premium-iv---rv"></a>
#
# ## 方差风险溢价（IV - RV）
#
# 这里计算的 VRP 是前瞻隐含波动率与回溯计算的已实现波动率之差：
#
# $$\text{VRP}_t = IV_{30,\text{atm},t} - RV_{20,t}$$
#
# 其中，$RV_{20,t}$ 回看截至 $t$ 的二十个交易日。已实现波动率由经过拆股调整的收盘价计算，`compute_vrp` 中的注释解释了这样做的原因。
#
# 解读这个量之前，须先明确其含义。它用**前瞻**三十日隐含波动率减去**过去**二十日的已实现波动率，两项度量对应不同且几乎不重叠的窗口。这是同一天取得的两种波动率度量之差，并非投资收益。这里没有买卖期权，也没有持仓至到期。要衡量波动率卖方实际赚取的收益，需将 t 时点报价所隐含的波动率与*随后*三十天的已实现波动率相比较，本特征没有进行这项计算。
#
# 下方单元描述这一差值的分布。应结合中位数和均值来看差值为正的天数占比。如果差值在多数日子为正，而均值低于中位数，则分布呈左偏：多数时候是小幅正值，偶尔出现的负值幅度大到足以单独拉低均值。输出的最大正值和最小负值显示了这种不对称的程度。后面图中的底部面板以一只证券展示了同一现象：序列通常接近零，但纵轴范围由一次大幅下探决定。
#
# 这种偏斜在后续分析中也值得留意，因为它会使单个汇总统计量产生误导。本样本的均值与中位数符号相反，只报其中一个，就会让人对同一序列形成截然不同的印象。这也提示我们，宜将基于该差值构建的特征视为状态变量，不宜直接按其数值解读为交易信号。卖出波动率能否获利是另一个问题，需要上述期限匹配的计算，无法从这张表判断。此外，差值为正的天数占比因证券而异。在依据“差值为正”作判断之前，应核对每只证券的这一占比是否都超过一半。


# %%
def compute_vrp(
    iv_df: pl.DataFrame,
    equity_df: pl.DataFrame,
    rv_window: int = 20,
) -> pl.DataFrame:
    # 中文说明
    # 计算方差风险溢价代理，即平值 IV 减去已实现波动率。
    #
    # iv_df 需要 timestamp、symbol、iv_atm_30 列。
    # equity_df 需要 timestamp、symbol、close、adj_factor 列。
    #
    # 收益率由拆股调整后的收盘价 ``close * adj_factor`` 计算，而非直接使用 ``close``。随附日线把当时实际成交价和累计拆股因子分列存放，除权日的原收盘价会按拆股比例跳降。例如 AAPL 在 2020-08-31 从 499.23 变为 129.04，若直接算收益率，会误读为下跌 74%，并抬高所有包含这一天的滚动窗口波动率。先乘以 ``adj_factor`` 即可还原连续序列，使这一天变回实际上涨 3%。
    """
    Compute variance risk premium = ATM IV - realized vol.

    iv_df must have columns: timestamp, symbol, iv_atm_30
    equity_df must have columns: timestamp, symbol, close, adj_factor

    Returns are taken from ``close * adj_factor``, not from ``close``. The bundled
    daily bars carry the as-traded price and the cumulative split factor in separate
    columns, so a raw close steps down by the split ratio on the ex-date: AAPL goes
    from 499.23 to 129.04 on 2020-08-31, which enters a return series as a 74% fall
    and then inflates every rolling window that contains it. Multiplying by
    ``adj_factor`` first restores the continuous series, and that day becomes the
    3% rise it was.
    """
    if "adj_factor" not in equity_df.columns:
        raise KeyError(
            "equity_df needs adj_factor to build a split-continuous return series; "
            f"got {sorted(equity_df.columns)}"
        )

    rv = (
        equity_df.sort(["symbol", "timestamp"])
        .with_columns((pl.col("close") * pl.col("adj_factor")).alias("adj_close"))
        .with_columns(
            (
                pl.col("adj_close").pct_change().over("symbol").rolling_std(rv_window)
                * np.sqrt(252)
            ).alias("rv_20")
        )
        .select(["timestamp", "symbol", "rv_20"])
    )

    return (
        iv_df.join(rv, on=["timestamp", "symbol"], how="inner")
        .with_columns((pl.col("iv_atm_30") - pl.col("rv_20")).alias("vrp"))
        .sort(["symbol", "timestamp"])
    )


vrp_df = compute_vrp(atm_iv, equities)
# 显示文字：VRP：`{len(vrp_df):,}` 行
print(f"VRP: {len(vrp_df):,} rows")
print(vrp_df.select(["timestamp", "symbol", "iv_atm_30", "rv_20", "vrp"]).tail(5))

# 通常认为这个溢价多数时候为正。用本样本检验，而不直接沿用这一说法。
print()
# 显示文字：各证券的 VRP 符号：
print("VRP sign, by symbol:")
print(
    vrp_df.drop_nulls("vrp")
    .group_by("symbol")
    .agg(
        [
            (pl.col("vrp") > 0).mean().alias("share_positive"),
            pl.col("vrp").median().alias("median_vrp"),
            pl.col("iv_atm_30").median().alias("median_iv"),
            pl.col("rv_20").median().alias("median_rv"),
            pl.len().alias("n"),
        ]
    )
    .sort("share_positive", descending=True)
)
_v = vrp_df.drop_nulls("vrp")["vrp"]
# 显示文字：合并样本中为正的占比：`{(_v > 0).mean():.3f}`
print(f"pooled share positive: {(_v > 0).mean():.3f}")
# 显示文字：合并样本中位数 `{_v.median():+.4f}`，相对均值 `{_v.mean():+.4f}`
print(f"pooled median {_v.median():+.4f} against a mean of {_v.mean():+.4f}")
# 显示文字：最高正值 `{_v.max():+.3f}`，最低负值 `{_v.min():+.3f}`
print(f"most positive {_v.max():+.3f}, most negative {_v.min():+.3f}")

# %% [markdown]
# <a id="visualize-options-features"></a>
#
# ## 绘制期权特征

# %%
# 选择一只证券作示例。
viz_symbol = "AAPL" if "AAPL" in OPT_SYMBOLS else OPT_SYMBOLS[0]

# 合并所选证券的各项特征。
viz_iv = atm_iv.filter(pl.col("symbol") == viz_symbol)
viz_rr = rr_df.filter(pl.col("symbol") == viz_symbol).select(["timestamp", "risk_reversal_25d"])
viz_term = term_df.filter(pl.col("symbol") == viz_symbol).select(["timestamp", "iv_term_slope"])
viz_vrp = vrp_df.filter(pl.col("symbol") == viz_symbol).select(["timestamp", "vrp"])

viz = (
    viz_iv.join(viz_rr, on="timestamp", how="left")
    .join(viz_term, on="timestamp", how="left")
    .join(viz_vrp, on="timestamp", how="left")
)

# %%
fig = make_subplots(
    rows=4,
    cols=1,
    shared_xaxes=True,
    subplot_titles=[
        f"{viz_symbol}: ATM IV (30d)",
        "Risk Reversal (25δ)",
        "IV Term Slope",
        "Variance Risk Premium (IV − RV)",
    ],
    vertical_spacing=0.06,
)

fig.add_trace(
    go.Scatter(x=viz["timestamp"].to_list(), y=viz["iv_atm_30"].to_list(), name="ATM IV"),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=viz["timestamp"].to_list(),
        y=viz["risk_reversal_25d"].to_list(),
        name="RR 25δ",
        fill="tozeroy",
    ),
    row=2,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=2, col=1)

fig.add_trace(
    go.Scatter(
        x=viz["timestamp"].to_list(),
        y=viz["iv_term_slope"].to_list(),
        name="Term Slope",
    ),
    row=3,
    col=1,
)
fig.add_hline(y=1, line_dash="dash", line_color=COLORS["neutral"], row=3, col=1)
fig.add_trace(
    go.Scatter(
        x=viz["timestamp"].to_list(),
        y=viz["vrp"].to_list(),
        name="VRP",
        fill="tozeroy",
    ),
    row=4,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=4, col=1)

# 显示文字：`{viz_symbol}` 的期权隐含特征
fig.update_layout(height=700, title=f"Options-implied features for {viz_symbol}", showlegend=False)
fig.update_yaxes(title_text="IV", row=1, col=1)
fig.update_yaxes(title_text="RR 25d", row=2, col=1)
# 显示文字：短期／长期
fig.update_yaxes(title_text="Short/Long", row=3, col=1)
fig.update_yaxes(title_text="VRP", row=4, col=1)
# 显示文字：四幅上下排列的图显示同一证券的期权隐含特征，共用 2019–2020 年日期轴。上图是平值隐含波动率：2019 年低位平稳，2020 年春季升至样本最高点，回落后在秋季再次出现较低的高峰。第二幅围绕零值虚线填充 25 Delta 风险逆转，2019 年大部分时间和 2020 年初为正，在 IV 达峰时见顶，2020 年夏末起持续为负，最深低谷在样本后段。第三幅显示短期与长期 IV 之比，在窗口内多次穿过一倍参考虚线。末幅显示隐含波动率减过去已实现波动率，围绕零线填色。2019 年大部分时候以及 2020 年秋季以后为正，若干短时段为负；2020 年春季曾深度下探，幅度是该图其他变动的数倍。
show_plotly_with_alt(
    fig,
    (
        "Four stacked panels of options-implied features for one symbol, sharing a date "
        "axis across 2019 and 2020. The top panel plots at-the-money implied volatility, "
        "flat at a low level through 2019, spiking to its highest point of the window in "
        "the spring of 2020, falling back, then rising to a second lower peak in the "
        "autumn. The second fills the twenty-five delta risk reversal around a dashed "
        "zero line: positive for most of 2019 and early 2020, peaking as implied "
        "volatility does, then turning persistently negative from late summer 2020 with "
        "its deepest trough near the end. The third plots the implied volatility term "
        "slope, the ratio of short-dated to long-dated volatility, crossing a dashed "
        "reference line at one repeatedly across the window. The bottom panel fills the "
        "variance risk premium, implied volatility minus trailing realized volatility, "
        "around a dashed zero line: it sits above the line through much of 2019 and "
        "again from the autumn of 2020, dips below it in several short stretches, and "
        "carries one pronounced downward excursion in the spring of 2020 that reaches "
        "several times deeper than any other move in the panel."
    ),
)

# %% [markdown]
# **解读**：
# - 市场承压时，平值 IV 会飙升，新冠疫情引发的暴跌就是一例，因此平值 IV 可作为状态变量。
# - 风险逆转为正表明看跌期权需求偏高，反映市场对暴跌的担忧。
# - 期限结构斜率 > 1 表示期限结构倒挂，反映近期事件风险。
# - VRP > 0 是常态。极端 VRP 预示着有吸引力的卖出波动率机会。
#
# **基于未平仓量（OI）的特征**（如做市商 Gamma、持仓状况）在概念上很有价值，但需要细粒度的未平仓量数据，本数据集未提供这些数据。`22_sp500_equities_option_analytics_features` 中汇总希腊值的方法提供了可行的替代度量。
#
# **曲面稳定性**：若在回测中途改变报价选择规则（Delta 约定、插值方法、到期日映射），所有衍生自期权的特征都会受到污染。应将构建规则与特征一并纳入版本管理。

# %% [markdown]
# ---
#
# <a id="summary"></a>
#
# # 小结
#
# <a id="feature-families"></a>
#
# ## 特征族
#
# | 特征族 | 主要特征 | 所需数据 | 主要作用 |
# |--------|-------------|---------------|-------------|
# | **持有收益** | 展期收益率、资金费率 | 多期限期货、永续合约 | 信号 |
# | **期限结构** | 斜率、曲率 | 3 个或更多期限 | 信号／状态 |
# | **跨资产** | 贝塔、领先滞后、相对价值 | 多资产价格 | 信号 |
# | **期权隐含特征** | 平值 IV、偏斜、VRP、期限结构斜率 | 期权链 | 状态 |
#
# <a id="implementation-rules"></a>
#
# ## 实现规则
#
# 1. **计算持有收益需要配对期限**：缺少远月合约时，持有收益为 NaN。
# 2. **贝塔窗口的选择很重要**：可用 21 日窗口捕捉快速变化的市场状态，用 63 日窗口获得较稳定的估计。
# 3. **领先滞后关系可能是假象**：应核实观察到的领先关系并非由陈旧报价造成。
# 4. **期权特征需要明确的曲面构建规则**：应对构建规则进行版本管理。
# 5. **VRP 通常为正**：负 VRP 属于极端情况，具有信息价值。
#
# <a id="practical-takeaways"></a>
#
# ## 实务要点
#
# 1. **持有收益因资产类别而异**：在上方快照中，CL 比 GC 更接近近高远低状态。本样本是否支持这一说法，应以实际输出的占比为准。这些占比反映的是本样本的表现，不能据此把常见解释当作资产类别的普遍规律。
# 2. **残差动量分离特有收益**：从各 ETF 的收益率中减去 $\beta_{t,a} r_{t,m}$，即可去除市场成分。残差动量的信息系数（IC）是否高于原始动量，由 `etfs` 案例评估。本笔记本仅演示构建方法。
# 3. **期权隐含特征是状态变量，不是信号**：用这些特征为变化更快的信号设定条件。
# 4. **必须保持曲面稳定**：在回测中途改变报价约定，会使所有期权特征失效。
#
# <a id="next-notebooks"></a>
#
# ## 后续笔记本
#
# - `04_fundamentals_macro_calendar`：基本面、宏观和日历编码。
# - `case_studies/cme_futures`：涵盖全部 30 个品种的期货流程。
# - `case_studies/sp500_equity_option_analytics`：完整的股票与期权流程。
# - `case_studies/sp500_options`：期权跨式策略流程。
