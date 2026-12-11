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
# <a id="etfs--exploratory-data-analysis"></a>
#
# # ETF 的探索性数据分析
#
# **Docker 镜像**：`ml4t`
#
# **目的**：分析从 Yahoo Finance 获取的 100 只 ETF，确认它们覆盖哪些类别、历史有多长、数据质量如何。这些特征构成 ETF 轮动案例的基础。
#
# **学习目标**：
#
# - 通过 `data.load_etfs` 加载 ETF 面板，并检查它的标准字段结构。
# - 量化每个代码的数据覆盖范围，理解为什么这一投资范围内有数据的产品数量会*先增长、后趋于平稳*，而不会先升后降（对照 `01_us_equities_eda`）。
# - 从投资范围字典中引入九组分类，并逐个代码核对面板与字典。
# - 检查 OHLC 各价格之间应满足的约束和空值率，比较九组 ETF 的流动性。
#
# **对应书中章节**：§2.2“各资产类别的市场数据概览”中关于交易所交易产品（ETP）的部分。
#
# **前置条件**：`data` 包位于 `PYTHONPATH` 中，`ML4T_DATA_PATH/etfs/market/` 下已有 ETF 的 Parquet 数据。若缺少数据，请运行 `python data/etfs/market/download.py`。

# %%
# 中文说明
# ETF：对涵盖多种资产类别的 ETF 投资范围进行探索性数据分析。
"""ETFs — Exploratory data analysis of the multi-asset ETF universe."""

import numpy as np
import plotly.graph_objects as go
import polars as pl
from ml4t.data.etfs import ETFDataManager

from data import load_etfs
from utils.data_quality import check_ohlc_invariants
from utils.paths import REPO_ROOT
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
# 生产环境默认参数；在持续集成（CI）中由 Papermill 注入覆盖值。
MAX_SYMBOLS = 0  # 0 = all

# %% [markdown]
# <a id="1-load-and-inspect"></a>
#
# ## 1. 加载并检查数据
#
# 覆盖主要资产类别的 ETF 投资范围存储在一个 Parquet 文件中，记录的是每日 OHLCV（开、高、低、收和成交量）。下面加载数据，并报告总共有多少个代码、多少行记录。

# %%
etfs = load_etfs()

# 显示文字：=== ETF 数据集 ===
print("=== ETF dataset ===")
print(f"Shape: {etfs.shape}")
print(f"Columns: {etfs.columns}")

# %%
# 字段结构概览
print("\nSchema:")
for col, dtype in etfs.schema.items():
    print(f"  {col}: {dtype}")

# %% [markdown]
# <a id="adjusted-prices"></a>
#
# ### 复权价格
#
# Yahoo Finance 返回的 OHLC 价格已经过拆股和股息调整。`close` 列就是复权收盘价，所以可以直接计算收益率，无需另外设置 `adj_close` 列。`01_us_equities_eda` 中的美国股票面板采用相反的约定，*同时*提供原始价格列和复权价格列；在两个面板间切换时，务必分清各列的含义。

# %% [markdown]
# <a id="2-coverage"></a>
#
# ## 2. 数据覆盖情况
#
# 有多少只 ETF，覆盖什么时期，每只 ETF 的记录又覆盖了其中多长一段？

# %%
symbols = etfs["symbol"].unique().sort().to_list()
date_range = etfs.select(
    pl.col("timestamp").min().alias("start"),
    pl.col("timestamp").max().alias("end"),
    pl.col("timestamp").n_unique().alias("unique_dates"),
)
full_start = date_range["start"][0]
full_end = date_range["end"][0]

print("=== Coverage ===")
# 显示文字：ETF 数量：`{len(symbols)}`
print(f"Number of ETFs: {len(symbols)}")
# 显示文字：日期范围：`{full_start}` 至 `{full_end}`
print(f"Date range:     {full_start} to {full_end}")
# 显示文字：交易日数：`{date_range['unique_dates'][0]:,}`
print(f"Trading days:   {date_range['unique_dates'][0]:,}")

# %%
# 各代码的首条观测、末条观测及记录行数
symbol_stats = etfs.group_by("symbol").agg(
    pl.col("timestamp").min().alias("start"),
    pl.col("timestamp").max().alias("end"),
    pl.len().alias("rows"),
)
partial = symbol_stats.filter((pl.col("start") != full_start) | (pl.col("end") != full_end))

# 显示文字：覆盖整个区间的代码数：`{symbol_stats.height - partial.height}`
print(f"Symbols with full coverage:    {symbol_stats.height - partial.height}")
# 显示文字：只覆盖部分区间的代码数：`{partial.height}`
print(f"Symbols with partial coverage: {partial.height}")

# %% [markdown]
# 多数 ETF 在面板于 2006 年开始记录之前已经存在，也有相当一部分产品推出得较晚，因此首条记录晚于 `2006-01-03`。没有任何代码的记录*提前结束*：最后一天所有代码都仍有报价。

# %%
partial.select(["symbol", "start", "end", "rows"]).sort("start")

# %% [markdown]
# <a id="the-universe-grows-and-then-plateaus"></a>
#
# ### 有数据的 ETF 数量先增长，后趋于平稳
#
# 逐年统计年末有数据的 ETF 数量，结果与 `01_us_equities_eda` 的股票面板不同。股票面板中的代码数经历了数十年的上升，之后又下降，这反映出数据收集工作在中途才开始记录退出的股票。ETF 的数量则先上升后持平，因为投资范围一次选定，而且所有成员至今仍有报价：上升是因为相继到了新产品的上市日期，并非投资范围发生过调整。

# %%
years = list(range(full_start.year, full_end.year + 1))
available = [
    symbol_stats.filter((pl.col("start").dt.year() <= y) & (pl.col("end").dt.year() >= y)).height
    for y in years
]

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=years,
        y=available,
        mode="lines+markers",
        name="ETFs available",
        line=dict(color=COLORS["blue"], width=2),
    )
)
# 显示文字：各年末有可用数据的 ETF 数量
# 显示文字：年份
# 显示文字：有数据的 ETF 数量
fig.update_layout(
    title="ETFs with data available at each year-end",
    xaxis_title="Year",
    yaxis_title="ETFs available",
    yaxis_range=[0, 105],
    height=420,
)
# 显示文字：折线表示每个年末有数据的 ETF 数量。最初十年间，随着新产品推出，折线稳步上行；覆盖了投资范围的全部成员后，折线一直水平延伸至面板末期，没有下降。
show_plotly_with_alt(
    fig,
    "A line counting how many ETFs have data available at each year-end. It climbs steadily "
    "through the first decade as new products launch, reaches the full universe, and then "
    "runs flat to the end of the panel with no decline.",
)

# %% [markdown]
# 新产品上市时，数量增加，之后保持不变：没有成员退出。相比之下，`01_us_equities_eda` 的股票面板在样本末期数量减少。这种差别并不意味着两个市场的实际退出情况就有这种区别；ETF 也会清盘。真正不同的是两个面板的构建方法。一个始终不损失任何成员的投资范围，是按幸存情况筛选过的典型迹象。

# %% [markdown]
# <a id="3-the-nine-groups"></a>
#
# ## 3. 九个类别
#
# 下载使用的投资范围配置文件 `data/etfs/market/config.yaml` 通过 `ETFDataManager` 读取，把每个代码归入**九组**之一。直接从生成面板的同一配置中获取分类，而不依赖独立的元数据文件，从设计上就能让两者保持同步；尽管如此，我们仍要逐个代码核对配置中的范围与价格面板是否一致。

# %%
config_path = REPO_ROOT / "data" / "etfs" / "market" / "config.yaml"
etf_mgr = ETFDataManager.from_config(str(config_path))

groups = pl.DataFrame(
    [
        {"symbol": symbol, "group": group, "description": info.get("description", "")}
        for group, info in etf_mgr.config.tickers.items()
        for symbol in info["symbols"]
    ]
)

panel_symbols = set(symbols)
config_symbols = set(groups["symbol"].to_list())
# 显示文字：=== 面板与配置中的投资范围比较 ===
print("=== Panel vs config universe ===")
# 显示文字：面板有而配置中没有的代码：`{sorted(panel_symbols - config_symbols) or 'none'}`
print(f"In panel but not config: {sorted(panel_symbols - config_symbols) or 'none'}")
# 显示文字：配置中有而面板没有的代码：`{sorted(config_symbols - panel_symbols) or 'none'}`
print(f"In config but not panel: {sorted(config_symbols - panel_symbols) or 'none'}")

group_sizes = groups.group_by("group").agg(pl.len().alias("etfs")).sort("etfs", descending=True)
# 显示文字：分组数：`{group_sizes.height}` | 已归类的 ETF 数量：`{group_sizes['etfs'].sum()}`
print(f"\nGroups: {group_sizes.height} | ETFs classified: {group_sizes['etfs'].sum()}")
group_sizes

# %%
fig = go.Figure(
    go.Bar(
        x=group_sizes["etfs"].to_list(),
        y=group_sizes["group"].to_list(),
        orientation="h",
        marker_color=COLORS["slate"],
        text=group_sizes["etfs"].to_list(),
        textposition="outside",
    )
)
# 显示文字：各组 ETF 数量
fig.update_layout(
    title="ETFs per group",
    xaxis_title="ETFs",
    yaxis=dict(autorange="reversed"),
    height=420,
)
# 显示文字：水平条形图按 ETF 数量从多到少排列各组，每根条的末端标出数量。最大组持有的 ETF 数量是最小组的数倍。
show_plotly_with_alt(
    fig,
    "A horizontal bar chart of how many ETFs each group holds, sorted from largest to "
    "smallest, with the count written at the end of each bar. The largest group holds "
    "several times what the smallest does.",
)

# %% [markdown]
# 各组规模不均，最大组的 ETF 数量是最小组的数倍。各组数量相加恰好等于整个投资范围的 ETF 总数，没有代码遗漏或重复计数。这一点会影响后续所有按组汇总的结果：先对各组求等权平均，与直接对每只 ETF 求等权平均，得到的并不是同一种平均值。

# %% [markdown]
# <a id="4-data-quality"></a>
#
# ## 4. 数据质量

# %%
null_counts = etfs.null_count()
total_nulls = null_counts.sum_horizontal()[0]
zero_volume = etfs.filter(pl.col("volume") == 0)

# 显示文字：=== 数据质量 ===
print("=== Data quality ===")
# 显示文字：空值总数：`{total_nulls}`
print(f"Total null values: {total_nulls}")
# 显示文字：成交量为零的行数：`{zero_volume.height}`（`{100 * zero_volume.height / etfs.height:.3f}`%）
print(f"Zero-volume rows:  {zero_volume.height} ({100 * zero_volume.height / etfs.height:.3f}%)")

# %% [markdown]
# 下面用两种方式检查同一条约束，预期它们会给出不同的结果。
#
# `check_ohlc_invariants` 比较时使用按价格水平缩放的容差，而下面的筛选采用严格比较，这也是该检查过去采用的做法。并列运行两种检查，再看第三个数值——越界幅度，就知道哪种结果反映面板的实际情况，哪种只反映检查本身的浮点运算。

# %%
# 在 {open, high, low, close} 中，high 应为最大值，low 应为最小值
invariants = check_ohlc_invariants(etfs)
# 显示文字：OHLC 价格约束：
print("OHLC invariants:")
for row in invariants.iter_rows(named=True):
    status = "[OK]" if row["valid_pct"] >= 99.99 else "[WARN]"
    print(f"  {status} {row['check']}: {row['valid_pct']:.2f}%")

violations = etfs.filter(
    (pl.col("high") < pl.col("low"))
    | (pl.col("high") < pl.col("open"))
    | (pl.col("high") < pl.col("close"))
    | (pl.col("low") > pl.col("open"))
    | (pl.col("low") > pl.col("close"))
)
# 显示文字：违反 OHLC 约束的总行数：`{violations.height}`（`{100 * violations.height / etfs.height:.3f}`%）
print(
    f"\nTotal OHLC violations: {violations.height} ({100 * violations.height / etfs.height:.3f}%)"
)

# 计算越界幅度占该行价格的比例。计数只能说明有检查未通过，幅度才能说明失败的性质。
breach = violations.select(
    (
        pl.max_horizontal(
            pl.col("close") - pl.col("high"),
            pl.col("open") - pl.col("high"),
            pl.col("low") - pl.col("close"),
            pl.col("low") - pl.col("open"),
            pl.col("low") - pl.col("high"),
        )
        / pl.col("close")
    ).alias("relative")
)["relative"]
if breach.len():
    # 显示文字：最大越界幅度占收盘价的 `{breach.max():.2e}`（中位数 `{breach.median():.2e}`）
    print(f"Largest breach: {breach.max():.2e} of the close (median {breach.median():.2e})")
    print(f"Float64 epsilon: {float(np.finfo(np.float64).eps):.2e}")

# %% [markdown]
# 三个数字回答三个不同的问题。逐项检查表说明*哪种*价格排序关系不成立，表中各项检查均通过。严格比较后取并集，统计的是*有多少行*至少违反一项约束，结果有数百行。越界幅度说明*超出了多少*，据此才能判断前两种结果中哪一种反映了数据的实际情况。
#
# 整个面板中的最大越界幅度与旁边打印的 float64 机器精度大致相当，也就是双精度浮点数能表示的最小相对差异。在这些行中，收盘价与最高价原本相等，复权运算使两者在二进制表示上相差一位。构建复权面板时，四个价格字段分别乘以同一个累计调整比例，四次乘法的舍入结果并不总是完全一致。数据本身没有问题，采用容差的检查如实反映了这一点。
#
# 严格比较准确地测出了数值差异，问题在于如何解释这个差异。对两个分别舍入的乘积检查 `high >= close` 时，原本相等的价格也可能通不过，从而被计作违规。这样写的检查会把自身的运算误差报告出来。这一问题适用于任何复权价格面板，包括本章的数据集和读者自己的数据集。
#
# 这里值得细究，因为有个看似合理的解释会让人误判。供应商对各个价格字段分别舍入，也会导致排序检查失败，但那样产生的越界幅度会达到价格上可辨的量级，例如几分之一美分，远大于万亿分之一的零头。仅凭违规行数无法区分这两种成因，只看计数的读者很容易接受听到的那种解释。测量越界幅度就能区分两者，而这只需三行代码。

# %% [markdown]
# <a id="5-liquidity-across-the-groups"></a>
#
# ## 5. 各组的流动性
#
# 各组之间的日均成交量相差超过一个数量级。这种差距决定了后续章节中采用什么交易成本假设：轮动策略交易货币类 ETF 时，不能假设能得到与宽基股票 ETF 相同的成交条件。

# %%
by_group_vol = (
    etfs.join(groups.select(["symbol", "group"]), on="symbol", how="left")
    .group_by("group")
    .agg(pl.col("volume").mean().alias("avg_volume"))
    .sort("avg_volume", descending=True)
)

# 显示文字：=== 各组日均成交量 ===
print("=== Average daily volume by group ===")
for row in by_group_vol.iter_rows(named=True):
    # 显示文字：`{row['group']:<24}` `{row['avg_volume']:>14,.0f}` 股/日
    print(f"  {row['group']:<24} {row['avg_volume']:>14,.0f} shares/day")

# %%
fig = go.Figure(
    go.Bar(
        x=by_group_vol["avg_volume"].to_list(),
        y=by_group_vol["group"].to_list(),
        orientation="h",
        marker_color=COLORS["copper"],
    )
)
# 显示文字：各组日均成交股数
# 显示文字：股/日（对数坐标）
fig.update_layout(
    title="Average daily share volume by group",
    xaxis_title="Shares/day (log scale)",
    xaxis_type="log",
    yaxis=dict(autorange="reversed"),
    height=420,
)
# 显示文字：水平条形图采用对数坐标，显示各组日均成交股数。美国宽基股票组位于最右端，货币组位于最左端，其余各组分布在两者之间。
show_plotly_with_alt(
    fig,
    "A horizontal bar chart of average daily share volume by group on a logarithmic axis. "
    "The broad US equity group sits at the far right and the currency group at the far "
    "left, with the rest spread between them.",
)

# %% [markdown]
# 之所以采用对数轴，是因为差距足够大：从美国宽基股票组到货币组，日均成交量相差超过一个数量级。如果对整个投资范围一律套用相同的成本或容量假设，那么至少有一端会失真。

# %% [markdown]
# <a id="6-price-levels"></a>
#
# ## 6. 价格水平
#
# ETF 的价格跨度很大，从个位数美元到数千美元都有。因此，后续研究在这些 ETF 之间比较的是*收益率*，而非价格水平。

# %%
latest = etfs.filter(pl.col("timestamp") == full_end)
price_dist = latest.select(
    pl.col("close").min().alias("min_price"),
    pl.col("close").max().alias("max_price"),
    pl.col("close").median().alias("median_price"),
    pl.col("close").mean().alias("mean_price"),
)
# 显示文字：=== 价格分布（最近一个日期）===
print("=== Price distribution (latest date) ===")
price_dist

# %% [markdown]
# <a id="7-loading-a-subset-or-using-the-ml4t-data-library"></a>
#
# ## 7. 加载部分代码或使用 ml4t-data 库
#
# `load_etfs(symbols=[...])` 可以从面板中筛选所需的代码。§3 中加载过的 `ETFDataManager` 是由配置驱动的入口，`data/etfs/market/` 里的生产下载和刷新流程都通过它运行。

# %%
spy = load_etfs(symbols=["SPY"])
# 显示文字：通过加载器读取的 SPY 数据形状：`{spy.shape}`
print(f"SPY via loader: {spy.shape}")

# %%
configured = sum(len(group["symbols"]) for group in etf_mgr.config.tickers.values())
# 显示文字：ETFDataManager 已从 `{config_path.relative_to(REPO_ROOT)}` 加载
print(f"ETFDataManager loaded from {config_path.relative_to(REPO_ROOT)}")
print(f"  Provider:           {etf_mgr.config.provider}")
# 显示文字：日期范围：`{etf_mgr.config.start}` 至 `{etf_mgr.config.end}`
print(f"  Date range:         {etf_mgr.config.start} to {etf_mgr.config.end}")
# 显示文字：配置中的代码数：`{configured}`，分属 `{len(etf_mgr.config.tickers)}` 组
print(f"  Configured symbols: {configured} across {len(etf_mgr.config.tickers)} groups")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - **先弄清 `close` 列采用哪种口径，再计算收益率。** 这里的收盘价已同时调整拆股和股息，无需再次复权。`01_us_equities_eda` 的股票面板则用两个不同列名并排提供原始和复权收盘价；因此，两份文件中名为 `close` 的列含义并不相同。
# - **逐渐补齐后维持不变的投资范围是事先选定的；先增后减的范围则反映了逐步收集的过程。** 同样是逐年统计数量，在股票面板中能揭示收集方式造成的现象，在这里则能验证相反的构建方式；区分两者的依据是曲线的形状。
# - **双向核对面板与构建它的字典。** 配置中有代码却没有对应价格，与价格有记录却找不到分组，是成因不同的两类问题。只报匹配总数会把两种问题都隐藏起来。
# - **检查失败时，先测量偏差幅度，再解释原因。** 本例的价格排序违规计数看似暴露了数据质量问题，其实源于用 `>=` 比较浮点数。如果同样数量的违规，其幅度大到足以影响实际价格，那才是实质缺陷。在写下解释之前，先测量越界幅度。
# - **流动性差距会约束策略，不能当成无关紧要的数据附注。** 各组日均成交量相差超过一个数量级。轮动策略在某组能以几乎可以忽略的成本成交，不能据此假设在另一组也能获得相同的成交条件。
#
# **已知局限。** 投资范围固定，所有成员至今仍有报价，因此本面板无法说明 ETF 清盘的情况。现实中的 ETF 投资范围会有成员退出，从这个集合挑选标的做回测，会继承构建样本时排除已退场产品所造成的幸存者偏差。成交量以股数而非成交金额表示；若不先换算，不同价格水平的产品无法直接比较。分组来自下载配置，代表的是本仓库的分类选择，并非标准分类体系。
#
# **下一篇**：`13_data_quality_framework` 对这些数据集执行系统性检查，`15_survivorship_bias_detection` 分析的正是本篇用作对照的股票面板。第 6 章将从本篇的候选池构建交易投资范围。
