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
# <a id="institutional-holdings-from-sec-13f-bulk-data"></a>
#
# # 利用 SEC 13F 批量数据分析机构持仓
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应小节**：第 4.1 节（构建符合历史时点的数据流程）
#
# <a id="purpose"></a>
#
# ## 目的
#
# 笔记本 02 通过现成的库读取一位管理机构的 Form 13F，本篇则读取全部机构。SEC 将每季申报打成一个归档包，包含约七千家管理机构的数百万条持仓。一份免费文件，就能看到美国股票市场整个机构持仓横截面。
#
# 规模扩大后，任务的重心随之改变。一份申报可以靠肉眼核对，七千份却不行。其中会有人填反列、用错单位，或将公司名称写成其他申报人都没用过的形式。本篇的大部分工作，是在全表汇总之前筛查数据：以上错误都能原封不动地进入排名，而且没有一个会主动提醒你。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 学完本笔记本，你将能够：
#
# - 加载 SEC 13F 批量归档的一个季度，并识别能唯一确定一条持仓记录的列。
# - 当归档中同时含有初始申报、修正申报甚至两个报告期时，为每家管理机构每季选一份申报。
# - 用申报记录自身可检验的量发现价值单位可能有误的文件，报告筛除它们造成的影响。
# - 按证券标识符而非名称跨机构汇总持仓。
# - 衡量一只股票被持有的广度，将其解读为拥挤度的代理指标，并说明局限。
# - 构建持仓关系图所需的两类边，说明下游笔记本实际该读取哪个数据产物。
#
# <a id="prerequisites"></a>
#
# ## 先修知识
#
# 一个季度的批量归档约为 80 MB：
#
# ```bash
# python data/equities/positioning/13f_download.py --mode bulk --quarters 2024Q3
# ```
#
# <a id="cross-references"></a>
#
# ## 相关资料
#
# - **上游来源**：`data/equities/positioning/13f_download.py --mode bulk`（SEC 季度数据集）
# - **相关示例**：[`02_sec_filing_explorer`](02_sec_filing_explorer.ipynb)（通过现成的库读取单个机构的 13F）
# - **后续示例**：`22_rag_financial_research/07_institutional_holdings_graph.py` 通过 `load_13f_edges` 读取标准边表，无须在下游重新构建
#
# **数据来源**：https://www.sec.gov/data-research/sec-markets-data/form-13f-data-sets

# %%
# 中文说明
# 使用 SEC 13F 批量数据分析机构持仓，研究大型管理机构及共同持有网络。
"""Institutional Holdings from SEC 13F Bulk Data - analyze top managers and ownership networks."""

import plotly.express as px
import polars as pl

from data import load_13f_bulk_holdings
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 下方的两个筛查界限决定哪些申报可以采信。它们框定了 13F 可申报证券的每股价格范围。股价低于一美元的股票在 13F 组合中不会形成重大持仓。每股价格高于一万美元的证券只有寥寥几只，不足以影响汇总值。如果一份申报的持仓所隐含的每股价格超出这个区间，就说明该申报填报金额时使用的单位与其他申报不同。

# %% tags=["parameters"]
QUARTER = "2024Q3"  # SEC 申报窗口标签；Q3 窗口从 9 月 1 日到 11 月 30 日
TOP_N = 500  # 按申报价值排名后，纳入持仓分析的管理机构数
MIN_IMPLIED_PRICE = 1.0  # 隐含每股价格低于该值的申报将被筛除
MAX_IMPLIED_PRICE = 10_000.0  # 隐含每股价格高于此值的也筛除
MIN_SHARED_MANAGERS = 5  # 两只股票至少要有这么多共同持有的机构，才建立共同持有边
CO_OWNERSHIP_UNIVERSE = 500  # 进入两两共同持有分析的股票数
THRESHOLD_GRID = [5, 50, 100, 150, 200, 250, 300, 350]  # 衡量边密度时试用的阈值

# %% [markdown]
# <a id="1-the-archive"></a>
#
# ## 1. 归档数据
#
# 下载器将 SEC 的季度 zip 解析一次，每季写成一个 parquet 文件。每一行表示一份申报中的一项持仓。
#
# | 列 | 含义 |
# | --- | --- |
# | `cik` | 管理机构的中央索引号，永久标识该申报人 |
# | `accession_no` | 此份申报的唯一编号；同一机构在某个窗口内可能提交多份 |
# | `cusip` | 证券标识符，也是持仓唯一可靠的连接键 |
# | `issuer` | **由该申报人自行输入**的公司名称 |
# | `value_thousands` | 申报中列出的头寸美元价值 |
# | `shares` | 申报股数 |
# | `filing_date` | 文件提交至 EDGAR 的日期 |
# | `company_name` | 封面上列示的管理机构名称 |

# %%
holdings = load_13f_bulk_holdings(QUARTER)

print(f"Positions: {len(holdings):,}")
print(f"Filings: {holdings['accession_no'].n_unique():,}")
# 显示文字：按 CIK 统计的管理机构数：`{holdings['cik'].n_unique():,}`
print(f"Managers by CIK: {holdings['cik'].n_unique():,}")
# 显示文字：按 CUSIP 统计的证券数：`{holdings['cusip'].n_unique():,}`
print(f"Securities by CUSIP: {holdings['cusip'].n_unique():,}")
# 显示文字：申报窗口：`{holdings['filing_date'].min()}` 至 `{holdings['filing_date'].max()}`
print(f"Filing window: {holdings['filing_date'].min()} to {holdings['filing_date'].max()}")

# %% [markdown]
# <a id="a-name-is-not-a-key"></a>
#
# ### 名称不能充当连接键
#
# `issuer` 是每位申报人自行输入的自由文本，同一证券可能有多种拼法。按此字段分组会将同一家公司拆成数家。受影响最重的正是最广泛持有的证券，而持仓分析往往最关心它们。

# %%
spellings = (
    holdings.group_by("cusip")
    .agg(pl.col("issuer").n_unique().alias("distinct_spellings"))
    .sort("distinct_spellings", descending=True)
)
# 显示文字：有多种写法的证券数：`{(spellings['distinct_spellings'] > 1).sum():,}`
print(f"Securities with more than one spelling: {(spellings['distinct_spellings'] > 1).sum():,}")
# 显示文字：单个证券最多有多少种写法：`{spellings['distinct_spellings'].max()}`
print(f"Most spellings of a single security: {spellings['distinct_spellings'].max()}")
holdings.filter(pl.col("cusip") == spellings["cusip"][0]).select("issuer").unique().head(6)

# %% [markdown]
# <a id="2-screening-the-filings"></a>
#
# ## 2. 筛查申报
#
# <a id="one-filing-per-manager"></a>
#
# ### 每家管理机构保留一份申报
#
# 一个申报窗口会同时包含初次申报、修正申报，偶尔还有两个报告期，因此同一机构可能出现多次。保留*申报日期*最近的一份。申报文件编号看似可以排序，实则首段是递交文件的申报代理人标识。按编号排列是在排代理人，不是在排时间。

# %%
filings = (
    holdings.group_by("accession_no", "cik", "company_name", "filing_date")
    .agg(
        pl.col("value_thousands").sum().alias("reported_value"),
        pl.col("cusip").n_unique().alias("positions"),
    )
    .sort(["cik", "filing_date", "accession_no"], descending=[False, True, True])
)
latest_filings = filings.group_by("cik", maintain_order=True).first()

# 显示文字：窗口中的申报数：`{len(filings):,}`
print(f"Filings in the window: {len(filings):,}")
# 显示文字：各机构仅保留最近一份后的申报数：`{len(latest_filings):,}`
print(f"After keeping the latest per manager: {len(latest_filings):,}")
repeat_filers = filings.group_by("cik").len().filter(pl.col("len") > 1)
# 显示文字：提交多份申报的管理机构数：`{len(repeat_filers):,}`
print(f"Managers with more than one filing: {len(repeat_filers):,}")
# 显示文字：上述机构提交的申报数：`{int(repeat_filers['len'].sum()):,}`
print(f"Filings those managers account for: {int(repeat_filers['len'].sum()):,}")

# %% [markdown]
# <a id="filings-whose-numbers-do-not-go-together"></a>
#
# ### 数字之间不自洽的申报
#
# SEC 曾将价值字段的单位从千美元改为美元，归档中的列名却仍沿用旧习惯。不同申报人并未同时完成过渡，股数也可能错报，因此两个数值字段中的任一个都可能出错。
#
# 单凭文件无法判断到底哪一列错了，筛查时也无须先搞清这一点。两列互为约束：金额除以股数应为每股价格，无论本想使用什么单位，股价总有可知的合理范围。若整份申报的持仓隐含价格超出范围，足以说明内部矛盾，可先搁置。使用该份申报所有持仓的中位数，可以避免因一条坏记录误伤整份正常申报。

# %%
implied_prices = (
    holdings.filter(pl.col("shares") > 0)
    .with_columns(implied_price=pl.col("value_thousands") / pl.col("shares"))
    .group_by("accession_no")
    .agg(pl.col("implied_price").median().alias("median_implied_price"))
)
screened = latest_filings.join(implied_prices, on="accession_no", how="left").with_columns(
    believable=pl.col("median_implied_price").is_between(MIN_IMPLIED_PRICE, MAX_IMPLIED_PRICE)
)

total_value = screened["reported_value"].sum()
kept = screened.filter(pl.col("believable"))
too_high = screened.filter(pl.col("median_implied_price") > MAX_IMPLIED_PRICE)
too_low = screened.filter(pl.col("median_implied_price") < MIN_IMPLIED_PRICE)
no_price = screened.filter(pl.col("median_implied_price").is_null())

# 显示文字：通过筛查的申报：共 `{len(screened):,}` 份，保留 `{len(kept):,}` 份
print(f"Filings kept: {len(kept):,} of {len(screened):,}")
# 显示文字：隐含每股价格超过 `{MAX_IMPLIED_PRICE:,.0f}` 美元：`{len(too_high):,}` 份，申报价值 `{too_high['reported_value'].sum() / 1000000000000.0:.2f}` 万亿美元
print(
    f"  implying more than ${MAX_IMPLIED_PRICE:,.0f} a share: {len(too_high):,}, carrying ${too_high['reported_value'].sum() / 1e12:.2f}T"
)
# 显示文字：隐含每股价格低于 `{MIN_IMPLIED_PRICE:,.0f}` 美元：`{len(too_low):,}` 份，申报价值 `{too_low['reported_value'].sum() / 1000000000000.0:.2f}` 万亿美元
print(
    f"  implying less than ${MIN_IMPLIED_PRICE:,.0f} a share: {len(too_low):,}, carrying ${too_low['reported_value'].sum() / 1e12:.2f}T"
)
# 显示文字：完全未申报股数：`{len(no_price):,}` 份，申报价值 `{no_price['reported_value'].sum() / 1000000000000.0:.2f}` 万亿美元
print(
    f"  reporting no shares at all: {len(no_price):,}, carrying ${no_price['reported_value'].sum() / 1e12:.2f}T"
)
# 显示文字：筛查前的申报价值合计：`{total_value / 1000000000000.0:.2f}` 万亿美元
print(f"Total reported value before screening: ${total_value / 1e12:.2f}T")
screened.filter(~pl.col("believable")).sort("reported_value", descending=True).head(5).select(
    "company_name",
    "positions",
    (pl.col("reported_value") / 1e9).round(1).alias("reported_bn"),
    pl.col("median_implied_price").round(2),
)

# %% [markdown]
# 高低两端的错误规模不同，影响的指标也不同。少数申报隐含每股数万美元，申报总值合计数万亿美元，足以在未经筛查的规模榜上让小型信托公司的名次超过 Vanguard。另有数百份隐含每股低于一美元，文件多但总值很小，主要扭曲管理机构家数。分别报告两端，读者才能判断筛选是否恰当；各抽几份查看，可以推测错在哪里，文件本身不会明说。

# %%
top_managers = kept.sort("reported_value", descending=True).head(TOP_N)
# 显示文字：排名前 `{TOP_N}` 家管理机构的 13F 股票申报价值合计：`{top_managers['reported_value'].sum() / 1000000000000.0:.1f}` 万亿美元
print(
    f"Reported 13F equity value across the top {TOP_N} managers: ${top_managers['reported_value'].sum() / 1e12:.1f}T"
)
top_managers.head(15).select(
    "company_name",
    (pl.col("reported_value") / 1e9).round(1).alias("reported_bn"),
    "positions",
)

# %% [markdown]
# 13F 披露的是美国上市股票及其期权的多头持仓。管理机构另有债券、现金、私募持仓、境外挂牌证券及空头，这些均不在表中。因此应称「13F 申报价值」，不能当作管理资产总额。对于排名靠前、非股票业务也很庞大的管理机构，这个区别尤其重要。

# %% [markdown]
# <a id="3-what-the-top-managers-hold"></a>
#
# ## 3. 最大的管理机构持有哪些证券？
#
# 只取通过筛查的申报所对应的持仓行，就得到以下全部汇总所用的面板。按 CUSIP 分组，另带一种名称写法供阅读。

# %%
top_holdings = holdings.join(top_managers.select("accession_no"), on="accession_no", how="semi")
# 显示文字：排名前 `{TOP_N}` 家机构的持仓数：`{len(top_holdings):,}`
print(f"Positions held by the top {TOP_N} managers: {len(top_holdings):,}")

by_security = (
    top_holdings.group_by("cusip")
    .agg(
        pl.col("issuer").mode().first().alias("issuer"),
        pl.col("cik").n_unique().alias("managers_holding"),
        pl.col("value_thousands").sum().alias("aggregate_value"),
        pl.col("shares").sum().alias("aggregate_shares"),
    )
    .sort("managers_holding", descending=True)
)
by_security.head(15).select(
    "issuer",
    "managers_holding",
    (pl.col("aggregate_value") / 1e9).round(1).alias("aggregate_bn"),
)

# %% [markdown]
# <a id="breadth-and-size-are-different-questions"></a>
#
# ### 持仓广度与持仓规模回答不同的问题
#
# 持有一只证券的管理机构数反映其持有面有多广，各家机构持仓价值的合计反映它们合计持有多大金额，两者的关联并不紧密。在下列持有面最广的证券中，有些证券的持有机构数只差几家，合计持仓价值却相差数倍。当所有机构都想同时卖出时，持仓广度衡量交易有多拥挤，持仓规模则决定需要卖出的金额。

# %%
breadth_leaders = by_security.head(15).with_columns(
    pl.col("managers_holding").cast(pl.Int64)  # 无符号整数会被识别为类别，数值刻度随之丢失
)
# 显示文字：持有机构数量相近的证券，其申报市值可相差数倍
fig = px.bar(
    breadth_leaders.to_pandas(),
    x="issuer",
    y="aggregate_value",
    color="managers_holding",
    title="Names held by as many managers differ several-fold in size",
    labels={
        "aggregate_value": "Aggregate reported value (USD)",
        "issuer": "",
        "managers_holding": "Managers holding",
    },
    color_continuous_scale=[COLORS["silver_muted"], COLORS["blue"]],
)
fig.update_layout(xaxis_tickangle=45, margin=dict(b=150, r=120), height=520)
# 显示文字：柱状图展示持有人最广的十五只证券，按持有机构数排序，柱高表示申报总价值。即便持有机构数量接近，柱高仍可相差数倍。
show_plotly_with_alt(
    fig,
    "Bar chart of the fifteen most widely held securities, ordered by the number of managers "
    "holding them and with bar height showing aggregate reported value. The bar heights vary "
    "several-fold across names that are held by similar numbers of managers.",
)

# %% [markdown]
# **广度衡量不到什么？** 持有某只股票一百美元与持有十亿美元的机构，各算一个持有人。指数基金又几乎持有所有成分股，所以广度排名前列部分反映的只是指数成分资格。常见调整有两种：按持仓价值加权，或只看组合较集中的机构。选择哪一种，应根据目的明确决定。

# %% [markdown]
# <a id="4-ownership-as-a-graph"></a>
#
# ## 4. 用图表示持仓关系
#
# 持仓面板可生成两组边，第 23 章的图模型都会使用。**管理机构到证券**是二部图的边，每项持仓一条，按价值加权。**证券到证券**的边则连接被足够多共同机构持有的两只股票，使某只证券上的信号能够传播至与它共同持有的证券。

# %%
manager_edges = top_holdings.group_by("cik", "company_name", "cusip").agg(
    pl.col("issuer").mode().first().alias("issuer"),
    pl.col("value_thousands").sum().alias("position_value"),
)
# 显示文字：从管理机构到证券的边数：`{len(manager_edges):,}`
print(f"Manager-to-security edges: {len(manager_edges):,}")
manager_edges.head(5)


# %%
def co_ownership_edges(positions: pl.DataFrame, min_shared: int, universe_cap: int) -> pl.DataFrame:
    # 中文说明
    # 两两检查证券对，至少有 `min_shared` 家管理机构共同持有才建立边。
    #
    # 这一遍计算量随证券数量呈平方增长，因此仅取持有人最广的前 `universe_cap` 只，不遍历整个横截面。
    """Securities held by at least `min_shared` managers in common, pairwise.

    The pass is quadratic in the number of securities, so it runs over the `universe_cap`
    most widely held rather than over the whole cross-section.
    """
    holders = (
        positions.group_by("cusip")
        .agg(
            pl.col("issuer").mode().first().alias("issuer"),
            pl.col("cik").unique().alias("managers"),
        )
        .with_columns(n_managers=pl.col("managers").list.len())
        .sort("n_managers", descending=True)
        .head(universe_cap)
    )
    cusips = holders["cusip"].to_list()
    issuers = holders["issuer"].to_list()
    manager_sets = [set(m) for m in holders["managers"].to_list()]

    edges = []
    for i in range(len(cusips)):
        for j in range(i + 1, len(cusips)):
            shared = len(manager_sets[i] & manager_sets[j])
            if shared >= min_shared:
                edges.append(
                    {
                        "cusip_a": cusips[i],
                        "issuer_a": issuers[i],
                        "cusip_b": cusips[j],
                        "issuer_b": issuers[j],
                        "shared_managers": shared,
                    }
                )
    return pl.DataFrame(
        edges,
        schema={
            "cusip_a": pl.Utf8,
            "issuer_a": pl.Utf8,
            "cusip_b": pl.Utf8,
            "issuer_b": pl.Utf8,
            "shared_managers": pl.Int64,
        },
    )


# %%
co_owned = co_ownership_edges(top_holdings, MIN_SHARED_MANAGERS, CO_OWNERSHIP_UNIVERSE)
# 证券池大小取上限与实际可用证券数二者中的较小值。若实际数量不足仍按上限计算，会把根本未考虑的证券对计入分母。
universe = min(CO_OWNERSHIP_UNIVERSE, top_holdings["cusip"].n_unique())
possible_pairs = universe * (universe - 1) // 2

# 显示文字：纳入配对分析的证券数：`{universe:,}`
print(f"Securities in the pairwise pass: {universe:,}")
# 显示文字：已考察证券对数：`{possible_pairs:,}`
print(f"Pairs considered: {possible_pairs:,}")
# 显示文字：至少有 `{MIN_SHARED_MANAGERS}` 家共同持有人时的边数：`{len(co_owned):,}`
print(f"Edges at {MIN_SHARED_MANAGERS} or more shared managers: {len(co_owned):,}")
# 显示文字：生成图的密度：`{len(co_owned) / possible_pairs:.1%}`
print(f"Density of the resulting graph: {len(co_owned) / possible_pairs:.1%}")

# %% [markdown]
# <a id="the-density-is-the-first-thing-to-look-at"></a>
#
# ### 首先看图的密度
#
# 如果每一对证券都有边相连，无论这些边叫什么，连接关系都不提供区分证券对的信息。上面的阈值只是随手挑了个凑整的数，并无数据依据。查看各证券对的共同持有机构数分布，就能看出这种选法忽略了什么。

# %%
shared_counts = co_ownership_edges(top_holdings, 0, universe)["shared_managers"]
# 显示文字：两只样本证券的共同持有人数，第十百分位：`{shared_counts.quantile(0.1):.0f}`
print(
    f"Managers two of these securities share, at the tenth percentile: {shared_counts.quantile(0.1):.0f}"
)
# 显示文字：中位数：`{shared_counts.median():.0f}`
print(f"Median: {shared_counts.median():.0f}")
# 显示文字：任意一对证券之间的最小重合数：`{shared_counts.min():,}`
print(f"Smallest overlap between any two: {shared_counts.min():,}")

density = pl.DataFrame(
    {
        "threshold": THRESHOLD_GRID,
        "density": [(shared_counts >= t).mean() for t in THRESHOLD_GRID],
    }
)
density

# %%
fig = px.line(
    density.to_pandas(),
    x="threshold",
    y="density",
    markers=True,
    title="Every threshold below the typical overlap connects the whole graph",
    labels={
        "threshold": "Shared managers required for an edge",
        "density": "Share of pairs connected",
    },
    color_discrete_sequence=[COLORS["blue"]],
)
fig.update_layout(height=380, yaxis_tickformat=".0%")
# 显示文字：折线图展示共同持有人数门槛与获连接证券对占比之间的关系。大部分范围内占比都是百分之百，直到门槛超过两百家共同机构，曲线才陡降。
show_plotly_with_alt(
    fig,
    "Line chart of the share of security pairs that are connected against the number of shared "
    "managers required. The line sits at one hundred percent across most of the range and falls "
    "steeply only above two hundred shared managers.",
)

# %% [markdown]
# <a id="normalizing-does-not-rescue-it"></a>
#
# ### 归一化也无法解决问题
#
# 一个直观修正是用两者中较少的持有人数作分母，以共同持有人数除之，这就是重叠系数。如果它等于一，说明持有较冷门证券的所有机构也持有另一只。它校正了广度差异，但在这里也很快饱和。

# %%
breadth = dict(zip(by_security["cusip"], by_security["managers_holding"], strict=True))
overlap = co_ownership_edges(top_holdings, 0, universe).with_columns(
    overlap_coefficient=pl.struct("cusip_a", "cusip_b", "shared_managers").map_elements(
        lambda row: row["shared_managers"] / min(breadth[row["cusip_a"]], breadth[row["cusip_b"]]),
        return_dtype=pl.Float64,
    )
)
# 显示文字：重叠系数中位数：`{overlap['overlap_coefficient'].median():.2f}`
print(f"Median overlap coefficient: {overlap['overlap_coefficient'].median():.2f}")
# 显示文字：系数超过 0.9 的证券对占比：`{(overlap['overlap_coefficient'] > 0.9).mean():.1%}`
print(f"Share of pairs above 0.9: {(overlap['overlap_coefficient'] > 0.9).mean():.1%}")
overlap.sort("overlap_coefficient", descending=True).head(5).select(
    "issuer_a", "issuer_b", "shared_managers", pl.col("overlap_coefficient").round(3)
)

# %% [markdown]
# 排在榜单前列的每一对证券中，两只证券之间都没有经济上的关联。它们只是普通的指数成分股。连接两者的边只说明同一批大型管理机构同时持有这两只证券，因为这些机构持有该指数的投资组合。
#
# 原因在于两个单元格之前选定的样本范围。我们先取规模最大的五百家管理机构，再从它们的持仓中选出持有机构数最多的五百只证券。按这种方式选样，几乎任意两只证券都有共同持有机构。要使图具有区分力，需要选用不按持仓广度筛选的证券池，或选取持仓集中、不跟踪指数的管理机构。构建边很容易，边能说明什么，取决于用归档中的哪部分数据来构图。
#
# 此处的边仅作演示。`22_rag_financial_research/07_institutional_holdings_graph.py` 通过 `load_13f_edges` 读取标准边数据。下载器使用经过整理的多季度持仓面板构建这份数据，而非仅使用批量归档中一个季度的数据。

# %% [markdown]
# <a id="5-bulk-archive-against-live-filings"></a>
#
# ## 5. 批量归档与实时申报
#
# 两种获取方式回答不同问题，主要差别在信息抵达的时间。
#
# | 模式 | 来源 | 范围 | 回答的问题 |
# | --- | --- | --- | --- |
# | `--mode bulk` | 季度压缩包 | 一个季度的全体申报人 | 整个机构横截面持有哪些证券？ |
# | `--mode per-cik` | Submissions API 与逐份申报的 XML | 指定管理机构的多个季度 | 这家机构的组合如何变化？ |
#
# 季度持仓以季末为准，申报期限为四十五天后，因此按这一披露节奏，公众获悉时最新仓位也已是至少约六周前的情况。批量归档在申报窗口关闭后才整理，又多出几周。若策略需要响应披露，应在个别文件提交 EDGAR 并成为公开信息时立即读取。批量文件适合研究横截面，无法用于模拟即时反应。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. 按标识符分组，切勿按名称分组。发行人名称由各申报人自行填写，归档中有数千只证券各自对应多种拼写，持有面最广的证券写法最多。按名称编制排名，误差最大的恰是读者最关注的榜单前列。
# 2. 批量监管数据即使来自官方，也可能含有错误。少数申报的数字内部不一致，却会排在任何按规模编制的榜单前列。无须先知道哪一列错了，就能用申报本身的数据核查。持仓价值除以股数得到每股价格，而股价有可判断的合理范围。
# 3. 说明筛查剔除了什么。应报告剔除的申报份数，以及被剔除的申报价值占总价值的比例，让读者知道哪些数据因筛查而被删除。
# 4. 申报编号不能充当时间戳。编号首段标识申报代理人，按编号排序排出的是代理人的次序。应使用申报日期排序。
# 5. 持仓广度与持仓规模从不同角度衡量机构对证券的兴趣，所得排名也不同。广度是拥挤度的代理指标，一百美元的持仓和十亿美元的持仓在计数时权重相同。在据此采取行动前，应针对这种等权计数作出调整。
# 6. 解读边的含义之前，先报告图的密度。在大型管理机构持有面最广的这组证券中，每一对都有数百家共同持有机构，因此随手选个凑整的门槛就会把所有证券对都连起来，按持仓广度归一化也会饱和。此时，边集反映的是指数成分股身份。要让图具有区分力，需要改变用于构图的样本范围，单调门槛解决不了问题。
