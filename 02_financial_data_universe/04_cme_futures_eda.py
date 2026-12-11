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
# <a id="cme-futures--exploratory-data-analysis"></a>
#
# # CME 期货的探索性数据分析
#
# **Docker 镜像**：`ml4t`
#
# **目的**：分析来自 Databento 的 CME 期货数据集（30 个品种，小时频率，2011–2025 年），并梳理后续笔记本所依赖的单个合约与连续序列结构。
#
# **学习目标**：
#
# - 理解期货数据的层级：品种 → 单个合约 → 连续序列。
# - 用 `load_cme_futures` 加载单个合约及换月拼接而成的连续序列，检查以 `timestamp` 和 `product` 为标准字段的结构。
# - 汇总各品种的覆盖范围，并按资产类别分组。
# - 在一个有代表性的连续序列上，核对 OHLC 各价格之间应满足的约束。
#
# **对应书中章节**：§2.2“各资产类别的市场数据概览”中关于期货的部分。
#
# **前置条件**：`data` 包位于 `PYTHONPATH` 中，`ML4T_DATA_PATH/futures/` 下已有 CME 的 Parquet 数据。如果缺少数据，请运行 `python data/futures/market/download.py`（需要 Databento API 密钥）。

# %%
# 中文说明
# CME 期货：对期货品种范围进行探索性数据分析。
"""CME Futures — Exploratory data analysis of the futures universe."""

import plotly.graph_objects as go
import polars as pl

from data import list_cme_products, load_cme_futures
from utils.data_quality import check_ohlc_invariants
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
# 生产环境默认参数；在持续集成（CI）中由 Papermill 注入覆盖值。
MAX_SYMBOLS = 0  # 0 = all

# %% [markdown]
# <a id="1-configuration-and-data-discovery"></a>
#
# ## 1. 配置与数据查找
#
# 期货数据采用 Hive 分区结构，以提高查询效率：
# - `futures/continuous/product={PRODUCT}/`：根据成交量换月的连续合约（小时频率）。
# - `futures/individual/{PRODUCT}/data.parquet`：单个合约的价格数据。
#
# 通过 `load_cme_futures()` 加载数据，可以利用分区裁剪，跳过不需要读取的分区。

# %%
# 通过 CME 加载器查找可用的期货品种
products = list_cme_products()

# 显示文字：=== 期货品种范围 ===
print("=== Futures Universe ===")
# 显示文字：可用品种数：`{len(products)}`
print(f"Available products: {len(products)}")
print(f"\nProducts: {', '.join(products)}")

# %% [markdown]
# 将每个品种映射到一个较宽的资产类别。映射覆盖数据集中的所有品种，后续章节在构建投资范围和编制风险报告时沿用这些类别标签。

# %%
ASSET_CLASS_MAP = {
    "ES": "Equity Index",
    "NQ": "Equity Index",
    "YM": "Equity Index",
    "RTY": "Equity Index",
    "ZN": "Rates",
    "ZB": "Rates",
    "ZF": "Rates",
    "ZT": "Rates",
    "CL": "Energy",
    "NG": "Energy",
    "HO": "Energy",
    "RB": "Energy",
    "GC": "Metals",
    "SI": "Metals",
    "HG": "Metals",
    "PL": "Metals",
    "6E": "FX",
    "6J": "FX",
    "6B": "FX",
    "6A": "FX",
    "6C": "FX",
    "6S": "FX",
    "ZC": "Grains",
    "ZS": "Grains",
    "ZW": "Grains",
    "ZM": "Grains",
    "ZL": "Grains",
    "LE": "Livestock",
    "HE": "Livestock",
    "GF": "Livestock",
}

# 每个资产类别使用一种符合本项目配色的颜色。下方各图沿用同一套颜色，使某一类别在整篇笔记本中保持一致。
ASSET_CLASS_COLORS = {
    "Equity Index": COLORS["blue"],
    "Rates": COLORS["amber"],
    "Energy": COLORS["copper"],
    "Metals": COLORS["slate"],
    "FX": COLORS["neutral"],
    "Grains": COLORS["positive"],
    "Livestock": COLORS["blue_light"],
}

# %%
unmapped = [p for p in products if p not in ASSET_CLASS_MAP]
if unmapped:
    raise ValueError(
        f"{unmapped} have no asset class. The map above is written by hand and the product "
        "list comes from the data, so a newly captured product has to be added here."
    )

# %%
class_counts = (
    pl.DataFrame({"product": products})
    .with_columns(asset_class=pl.col("product").replace(ASSET_CLASS_MAP))
    .group_by("asset_class")
    .len()
    .sort(["len", "asset_class"], descending=[True, False])
)

fig = go.Figure(
    go.Bar(
        x=class_counts["asset_class"].to_list(),
        y=class_counts["len"].to_list(),
        marker_color=[ASSET_CLASS_COLORS[c] for c in class_counts["asset_class"].to_list()],
        text=class_counts["len"].to_list(),
        textposition="outside",
    )
)
# 显示文字：各资产类别的品种数
# 显示文字：资产类别
# 显示文字：品种数量
fig.update_layout(
    title="Products per asset class",
    xaxis_title="Asset class",
    yaxis_title="Number of products",
    height=420,
    showlegend=False,
)
# 显示文字：柱状图按各资产类别所含品种数从多到少排列，每根柱上方写明数量。没有一类占整个品种范围的比例明显超过五分之一。
show_plotly_with_alt(
    fig,
    "A bar chart counting products in each asset-class bucket, sorted from largest to "
    "smallest, with the count written above each bar. No bucket holds more than about a "
    "fifth of the universe.",
)

# %% [markdown]
# 品种分布在多个资产类别，没有集中在单一类别，因此后续可以用它研究跨资产问题。不过，各类别并不均衡，后续分析应保留上面的实际计数，不能假设品种是均分的。

# %% [markdown]
# <a id="2-data-structure-example-e-mini-sp-500-es"></a>
#
# ## 2. 数据结构示例：小型标普 500 指数期货（ES）
#
# <a id="futures-key-hierarchy"></a>
#
# ### 期货标识的层级
#
# | 层级 | 示例 | 说明 |
# |-------|---------|-------------|
# | **品种** | ES | 所指的期货品种（小型标普 500 指数期货） |
# | **合约** | ESH4 | 特定到期月份（2024 年 3 月） |
# | **连续序列** | c0、c1 | 近月、次近月 |

# %%
es_individual = load_cme_futures(products=["ES"], continuous=False, frequency="hourly")

# 显示文字：=== ES 单个合约 ===
print("=== ES Individual Contracts ===")
print(f"Shape: {es_individual.shape}")
print(f"Columns: {es_individual.columns}")
# 显示文字：日期范围：`{es_individual['timestamp'].min()}` 至 `{es_individual['timestamp'].max()}`
print(f"Date range: {es_individual['timestamp'].min()} to {es_individual['timestamp'].max()}")
# 显示文字：不同合约数：`{es_individual['instrument_id'].n_unique()}`
print(f"Unique contracts: {es_individual['instrument_id'].n_unique()}")

# %%
es_continuous = load_cme_futures(products=["ES"], tenors=[0], continuous=True, frequency="hourly")

# 显示文字：=== ES 连续序列（近月）===
print("=== ES Continuous Series (front month) ===")
print(f"Shape: {es_continuous.shape}")
# 显示文字：日期范围：`{es_continuous['timestamp'].min()}` 至 `{es_continuous['timestamp'].max()}`
print(f"Date range: {es_continuous['timestamp'].min()} to {es_continuous['timestamp'].max()}")

# %% [markdown]
# 近月连续序列把依次到来的合约接成一条价格历史。以日频绘制，曲线看起来没有中断，从图上看，换月本就应该呈现这种效果。`06_futures_continuous` 将进一步分析拼接如何影响换月前后的收益率。

# %%
es_daily = (
    es_continuous.sort("timestamp")
    .group_by(pl.col("timestamp").dt.date().alias("date"), maintain_order=True)
    .agg(pl.col("close").last())
)

fig = go.Figure(
    go.Scatter(
        x=es_daily["date"].to_list(),
        y=es_daily["close"].to_list(),
        mode="lines",
        line=dict(color=COLORS["blue"], width=1),
        name="ES front month",
    )
)
# 显示文字：ES 近月收盘价，按成交量确定换月点并拼接
# 显示文字：日期
# 显示文字：价格
fig.update_layout(
    title="ES front-month close, spliced at the volume roll",
    xaxis_title="Date",
    yaxis_title="Price",
    height=420,
)
# 显示文字：日收盘价曲线对应小型标普 500 指数期货的近月连续序列。整段区间内曲线都没有断开，总体向上，可以看见 2020 年和 2022 年的回撤；从一个合约切换到下一个合约时，看不出阶跃或缺口。
show_plotly_with_alt(
    fig,
    "A daily closing price line for the E-mini S&P 500 front-month continuous series. It "
    "runs unbroken across the whole window, rising overall with the drawdowns of 2020 and "
    "2022 visible, and shows no step or gap where one contract hands over to the next.",
)

# %% [markdown]
# 看不见拼接断点，既是设计目的，也是风险所在。无论换月处理是否正确，序列都可能显得连续，因此这张图并不能证明换月处理正确。`06_futures_continuous` 会用单个合约重新构建同一序列，再与供应商的序列核对，这正是单凭此图无法完成的检验。

# %% [markdown]
# 每个合约只能在到期前的有限窗口内交易。按 `instrument_id` 汇总可以看出换月规律：季月合约在换月期会有重叠。

# %%
contract_stats = (
    es_individual.group_by("instrument_id")
    .agg(
        pl.col("timestamp").min().alias("first_trade"),
        pl.col("timestamp").max().alias("last_trade"),
        pl.col("volume").sum().alias("total_volume"),
        pl.len().alias("observations"),
    )
    .sort("first_trade")
)
# 显示文字：ES 合约总数：`{len(contract_stats)}`
print(f"Total ES contracts: {len(contract_stats)}")

# %% [markdown]
# 最近的每个合约用一根横条表示，横条跨越其交易窗口。相邻横条重叠时，即将到期的合约和下一个合约同时有报价；这段重叠就是换月窗口，连续序列必须在其中选定一天进行切换。

# %%
RECENT_CONTRACTS = 24
recent = contract_stats.tail(RECENT_CONTRACTS)

fig = go.Figure()
for row in recent.iter_rows(named=True):
    fig.add_trace(
        go.Scatter(
            x=[row["first_trade"], row["last_trade"]],
            y=[str(row["instrument_id"]), str(row["instrument_id"])],
            mode="lines",
            line=dict(color=COLORS["copper"], width=6),
            showlegend=False,
        )
    )
# 显示文字：各 ES 合约的交易窗口
# 显示文字：日期
fig.update_layout(
    title="Trading window of each ES contract",
    xaxis_title="Date",
    yaxis_title="Contract (instrument_id)",
    yaxis=dict(type="category"),
    height=560,
)
# 显示文字：每个合约用一根水平条表示，按首次交易的顺序上下排列。每根条横跨数月，并在其下方横条结束前已经开始，所以相邻合约在各自存续期内会有一段同时报价的时间。
show_plotly_with_alt(
    fig,
    "One horizontal bar per contract, stacked in order of first trade. Each bar spans "
    "several months and starts before the bar below it ends, so consecutive contracts are "
    "quoted at the same time for part of their lives.",
)

# %% [markdown]
# 每个合约都交易数月，相邻合约在换月前后有一段重叠期。正因为存在重叠，按成交量换月才可行：在那几周，两个合约都具备流动性，而哪一个应被视为近月合约，答案会随交易日而变化。

# %% [markdown]
# <a id="3-coverage-summary"></a>
#
# ## 3. 覆盖情况汇总
#
# 检查所有品种的数据可用范围。


# %% [markdown]
# 为每个品种加载近月连续序列（`tenor=0`），记录行数和日期范围，借此汇总各品种的覆盖情况。


# %%
def get_product_coverage(product_list: list[str]) -> pl.DataFrame:
    # 中文说明
    # 汇总每个品种近月连续序列的数据覆盖范围。
    """Summarize continuous series coverage for each product (front month)."""
    summaries = []
    for product in product_list:
        df = load_cme_futures(products=[product], tenors=[0], continuous=True, frequency="hourly")
        summaries.append(
            {
                "product": product,
                "asset_class": ASSET_CLASS_MAP[product],
                "rows": len(df),
                "start_date": str(df["timestamp"].min())[:10],
                "end_date": str(df["timestamp"].max())[:10],
            }
        )
    return pl.DataFrame(summaries)


# %%
coverage = get_product_coverage(products)
# 显示文字：已加载 `{len(coverage)}` 条连续序列，共有 `{coverage['rows'].sum():,}` 根小时 K 线
print(f"Loaded {len(coverage)} continuous series, {coverage['rows'].sum():,} hourly bars total")
# 显示文字：历史数据最早从 `{coverage['start_date'].min()}` 开始，最晚从 `{coverage['start_date'].max()}` 开始
print(
    f"Earliest history starts {coverage['start_date'].min()}; latest starts {coverage['start_date'].max()}"
)

# %% [markdown]
# 每个品种用一根横条画出近月连续序列的历史范围，按资产类别分组并配色。某根横条起点较晚，说明 Databento 较晚才开始采集该品种，并不意味着合约当时才开始交易。这一点对回测很重要：回测会把面板上初次出现的日期视作开始交易的日期，而数据实际提供的是开始采集的日期。

# %%
cov_timeline = coverage.with_columns(
    pl.col("start_date").str.to_date(),
    pl.col("end_date").str.to_date(),
).sort(["asset_class", "start_date"])

fig = go.Figure()
seen: set[str] = set()
for row in cov_timeline.iter_rows(named=True):
    cls = row["asset_class"]
    fig.add_trace(
        go.Scatter(
            x=[row["start_date"], row["end_date"]],
            y=[row["product"], row["product"]],
            mode="lines",
            line=dict(color=ASSET_CLASS_COLORS[cls], width=7),
            name=cls,
            legendgroup=cls,
            showlegend=cls not in seen,
        )
    )
    seen.add(cls)
# 显示文字：各品种的首个与末个交易日
# 显示文字：日期
# 显示文字：资产类别
fig.update_layout(
    title="First and last session per product",
    xaxis_title="Date",
    yaxis_title="Product",
    height=760,
    legend_title="Asset class",
)
# 显示文字：每个品种对应一根水平条，跨越其连续序列的全部历史，并按资产类别分组着色。多数横条从图的左边延伸到右边，少数在区间开始数年后才出现；没有一根提前终止。
show_plotly_with_alt(
    fig,
    "One horizontal bar per product spanning its continuous history, grouped and coloured "
    "by asset class. Most bars start at the left edge and run to the right edge; a small "
    "number begin several years in, and none stops early.",
)

# %% [markdown]
# 多数品种覆盖整个时间窗口，少数中途才出现。因此，如果要求面板在每个日期都具备每个品种，就会把样本截得比数据实际允许的更短。确定共同样本区间之前，应先检查上面列出的各品种起始日期。

# %% [markdown]
# <a id="4-data-quality"></a>
#
# ## 4. 数据质量

# %%
invariants = check_ohlc_invariants(es_continuous)
# 显示文字：=== OHLC 价格约束（ES 连续序列）===
print("=== OHLC Invariants (ES Continuous) ===")
for row in invariants.iter_rows(named=True):
    status = "[OK]" if row["valid_pct"] >= 99.99 else "[WARN]"
    print(f"  {status} {row['check']}: {row['valid_pct']:.2f}%")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - **一个期货品种并不对应一条天然存在的价格序列。** 品种、合约、连续序列是三个不同概念。每个合约都有自己的实测价格历史，到期即结束；连续序列把一份份合约接起来，形成一段没有任何单一工具实际交易过的长历史。后续处理读取的都是近月连续序列；如果需要知道某个价格来自哪份合约，就要回查 `instrument_id`。
# - **连续序列需要构造，构造方式取决于选择。** 这里的曲线没有断开，是因为在按成交量确定的换月点做了拼接。相同的合约采用不同换月规则会得出不同的历史，这正是下一篇笔记本要明确选择调整方法的原因；调整方法并非数据自带的属性。
# - **合约交易窗口有重叠，换月就发生在重叠区间内。** 两个合约同时有报价不代表记录重复；这是换月规则必须从中选定日期的时期。恰恰是这个窗口具有一定宽度，换月日期的选择才会影响结果。
# - **历史起点较晚，通常反映初次采集的日期，而非上市日期。** 这种差异从面板中看不出来，却可能对回测产生决定性影响。因此，覆盖范围图画出了每个品种的整段历史，而没有只报一个开始日期。
# - **分类是手工编写的，应与实际数据核对。** 资产类别映射是本仓库自己制定的，不是交易所分类。如果加载器返回映射从未包含过的品种，现在笔记本会停止执行，并给出易于理解的错误信息。
#
# **已知局限。** 这里只对一个品种的连续序列检查了 OHLC 约束，并未覆盖整个投资范围；本章也没有其他笔记本逐一检查 CME 面板。`13_data_quality_framework` 在美国股票上演示了验证方法，方法可以移用，但验证覆盖范围不会随之扩大。此处的连续序列未经调整，所以横跨换月点的收益率包含两份合约之间的价差，不能把它当作市场价格的变动。此外，小时 K 线以 UTC 时间标记，与这些品种的实际交易时段划分并不一致；`05_futures_session_aggregation` 才将它们归入正确的交易日。
#
# **下一篇**：`05_futures_session_aggregation` 将小时 K 线与 CME 的交易时段对齐；`06_futures_continuous` 介绍换月检测，以及比例、差额和日历调整。第 8 章将以此为基础构建期限结构和展期收益特征。
