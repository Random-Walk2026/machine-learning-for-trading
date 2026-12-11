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
# <a id="sec-xbrl-fundamentals"></a>
#
# # SEC XBRL 基本面数据
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
#
# **对应小节**：第 4.1 节（构建符合历史时点的数据流程）
#
# <a id="purpose"></a>
#
# ## 目的
#
# 一项基本面数据有两个日期：它描述的是哪个报告期，以及载有该数值的文件在哪一天提交给 SEC。两个日期之间，市场还不知道这个数字。如果回测按期末日期使用基本面数据，策略就在借助当时无法获得的信息交易。错误不会直接显示出来，只会让策略看上去比实际表现更好。
#
# 本笔记本读取 `data/equities/fundamentals/xbrl_download.py` 通过 SEC XBRL Frames API 整理的季度面板，测量两个日期的实际间隔，并构建遵守这一时差的查询。第 8 章再将面板转化为特征。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 学完本笔记本，你将能够：
#
# - 读取季度基本面面板，区分数据描述的期间，以及同一行所有数值均已公开的日期。
# - 按公司、季度衡量各项披露指标的覆盖度，并说明为什么某些位置缺少某项指标。
# - 计算从财季结束到整行数据公开的时滞，解释为什么直接用 Frames 编制的面板无法保证符合历史信息时点。
# - 编写按指定日期回看已知信息的查询，按申报日期筛选，再按报告期排序。
# - 展示改按报告期筛选时同一查询会返回什么，并统计多少家公司的两种结果不一致。
#
# <a id="why-direct-api-vs-edgartools"></a>
#
# ## 什么时候直接调用 API，什么时候用 edgartools？
#
# `02_sec_filing_explorer.py` 笔记本演示了如何使用 edgartools 开展
# **单家公司分析**：探索申报文件、提取财务报表，
# 并解析 13F 持仓。深入研究特定公司时，edgartools 很适用。
#
# 本笔记本则通过 SEC 的 XBRL Frames API **批量获取数据**。一次请求就能取得跨申报人的汇总数据，用以构建横截面基本面数据集效率更高。
#
# | 使用场景 | 推荐工具 |
# |----------|-----------|
# | 分析单家公司的申报 | `02_sec_filing_explorer.py` |
# | 为 20 只以上股票构建因子数据集 | 本笔记本（XBRL Frames API） |
# | 解析复杂的申报文档 | `02_sec_filing_explorer.py` |
# | 获取全市场季度汇总数据 | 本笔记本（XBRL Frames API） |
#
# <a id="point-in-time-pit-correctness"></a>
#
# ## 历史时点（PIT）的正确性
#
# **关键要求**：回测所用的基本面数据只能包含
# 在相应历史日期已经公开的信息。若用财季末作为可用日期，会引入前视偏差，因为申报通常要到 30–60 天后才公开。
#
# 下载器从 SEC Submissions API 获取**申报日期**，与 XBRL Frames 数据合并，使每行同时带有 `fiscal_quarter_end`（有效时间）和 `announcement_date`（获知时间）：
#
# | 日期类型 | 用途 |
# |-----------|-------|
# | `fiscal_quarter_end` | 数值描述的报告期，例如 2024-03-31 |
# | `announcement_date` | 向 SEC 提交文件的日期，例如 2024-05-02 |
#
# 回测应以 `announcement_date` 作为可以使用这些数据的时点。
#
# 一行数据由多次 Frames 调用拼成，各数值可能来自不同的申报。`announcement_date` 因而取该行中**最晚**一项事实披露时的申报日期，到这一天整行信息才全部公开。再往前标记，就会让回测提前用到尚未出现的数字。
#
# <a id="data-sources"></a>
#
# ## 数据来源
#
# 下载器使用两个免费、公开的 SEC EDGAR 接口，无须订阅数据供应商：
#
# 1. **XBRL Frames API**——汇集所有申报人的财务数据：`https://data.sec.gov/api/xbrl/frames/{taxonomy}/{concept}/{unit}/{period}.json`
#
#    **CY 与 FY 两种口径**：该接口使用**自然年（CY）**季度，而非各公司的财年季度。这样做是为了取得同一自然期间的横截面快照，便于各家公司在相同口径下比较。对于财年不与自然年重合的公司（如 MSFT 于 6 月 30 日结束财年），其数据映射到相应的自然年季度。
#
# 2. **Submissions API**——提供各公司的申报元数据。首次获取时按 CIK 缓存，重复运行便无需再次访问接口：`https://data.sec.gov/submissions/CIK{cik}.json`
#
# <a id="downloader"></a>
#
# ## 下载器
#
# ```bash
# # 20 large-cap US equities × 2022-2024 × 11 standard concepts (~2-3 min)
# uv run python data/equities/fundamentals/xbrl_download.py
#
# # Custom year range or CIK list
# uv run python data/equities/fundamentals/xbrl_download.py --years 2020,2021,2022,2023,2024
# uv run python data/equities/fundamentals/xbrl_download.py --ciks 320193
# ```
#
# <!-- ml4t-zh-fence:fa95fc4f17bd1c69 -->
# **代码注释（中文对照）**
#
# - 第 1 行：20 只美国大盘股 × 2022–2024 年 × 11 个标准概念（约 2–3 分钟）
# - 第 4 行：自定义年份范围或 CIK 列表
# <!-- /ml4t-zh-fence -->
#
# 如果找不到 parquet 文件，加载器会抛出 `DataNotFoundError` 并给出完整的补救命令。笔记本内部不会悄悄发送 HTTP 请求。
#
# <a id="cross-references"></a>
#
# ## 相关资料
#
# - **相关示例**：[`02_sec_filing_explorer`](02_sec_filing_explorer.ipynb)（单家公司的 SEC 申报）
# - **后续示例**：`08_financial_features/04_fundamentals_macro_calendar.py`（因子工程）

# %%
# 中文说明
# SEC XBRL 基本面数据——使用 xbrl_download.py 生成的标准数据文件分析季度基本面。
"""SEC XBRL Fundamentals — analyze quarterly fundamentals from the canonical xbrl_download.py output."""

import plotly.graph_objects as go
import polars as pl

from data import load_sec_xbrl_fundamentals

# 导入 utils.style 会注册并启用 ML4T 的 Plotly 模板
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 第 4 部分的历史时点查询需要指定一个模拟日期。面板范围内任意日期都可以。选在季末刚过的时候，是否遵守申报日期的两种查询结果往往差别最大，因为最新季度已结束，报表却还没有公布。

# %% tags=["parameters"]
AS_OF_DATE = "2023-06-30"  # 第 4 部分执行查询时使用的模拟日期

# %% [markdown]
# <a id="1-load-the-fundamentals-panel"></a>
#
# ## 1. 加载基本面面板
#
# 下载器默认涵盖二十只美国大盘股和十一个标准 us-gaap 概念。每行对应一家公司的一个财季，含期末日期、申报日期、来源文件的申报编号，以及该公司当期披露的各项指标。

# %%
fundamentals = load_sec_xbrl_fundamentals()

print(f"Rows:                 {len(fundamentals):,}")
print(f"Companies:            {fundamentals['cik'].n_unique()}")
# 显示文字：不重复的期末日期数：`{fundamentals['fiscal_quarter_end'].n_unique()}`
print(f"Distinct period ends: {fundamentals['fiscal_quarter_end'].n_unique()}")
# 显示文字：最早的期末日期：`{fundamentals['fiscal_quarter_end'].min()}`
print(f"Earliest period end:  {fundamentals['fiscal_quarter_end'].min()}")
# 显示文字：最晚的期末日期：`{fundamentals['fiscal_quarter_end'].max()}`
print(f"Latest period end:    {fundamentals['fiscal_quarter_end'].max()}")
print(f"Columns:              {fundamentals.columns}")

# %% [markdown]
# <a id="what-the-panel-holds"></a>
#
# ### 面板中有哪些内容？
#
# 下方从两个角度查看同一批记录：一张表展示资产负债项目，另一张展示损益与现金流项目。两张表都将 `announcement_date` 和 `fiscal_quarter_end` 并列，因为本笔记本后续的问题都围绕这两个日期相隔多久。

# %%
balance_cols = [
    c
    for c in [
        "symbol",
        "entity_name",
        "fiscal_quarter_end",
        "announcement_date",
        "assets",
        "liabilities",
        "stockholdersequity",
    ]
    if c in fundamentals.columns
]
fundamentals.select(balance_cols).head(8)

# %% [markdown]
# `revenues` 一列比较稀疏，原因在于分类体系发生变化。对大多数申报人而言，2018 年起生效的《会计准则汇编》第 606 号主题用指明收入来源的概念取代了原先笼统的收入概念。大型公司如今通常将首行收入标为 `RevenueFromContractWithCustomerExcludingAssessedTax`。下载器将其单独存列，不并入 `revenues`。因此空值在这里表示「用其他概念披露」，并不等于没有披露。

# %%
flow_cols = [
    c
    for c in [
        "symbol",
        "fiscal_quarter_end",
        "announcement_date",
        "revenues",
        "netincomeloss",
        "netcashprovidedbyusedinoperatingactivities",
    ]
    if c in fundamentals.columns
]
fundamentals.select(flow_cols).head(8)

# %% [markdown]
# <a id="2-coverage"></a>
#
# ## 2. 覆盖度
#
# 开始计算前，先看哪些单元格确实有数据。一家公司单个季度缺一项指标，是特征计算需要处理的空值；整个行业都缺，往往暗示其标签不同，这种情况再怎么插补也找不回原始披露。下图按公司和自然年季度统计含有 `assets` 的行数。

# %%
coverage_df = (
    fundamentals.with_columns(
        (
            pl.col("fiscal_quarter_end").dt.year().cast(pl.Utf8)
            + "Q"
            + ((pl.col("fiscal_quarter_end").dt.month() - 1) // 3 + 1).cast(pl.Utf8)
        ).alias("quarter")
    )
    .group_by(["symbol", "quarter"])
    .agg(
        pl.col("assets").is_not_null().sum().alias("assets_available"),
    )
)

coverage_pivot = coverage_df.pivot(
    on="quarter", index="symbol", values="assets_available"
).fill_null(0)

quarters = sorted(c for c in coverage_pivot.columns if c != "symbol")
coverage_pivot = coverage_pivot.sort("symbol")
symbols = coverage_pivot["symbol"].to_list()
matrix = coverage_pivot.select(quarters).to_numpy().astype(int)

# %%
fig = go.Figure(
    data=go.Heatmap(
        z=matrix,
        x=quarters,
        y=symbols,
        colorscale=[[0, COLORS["silver"]], [1, COLORS["blue"]]],
        showscale=False,
        text=[[str(v) if v > 0 else "" for v in row] for row in matrix.tolist()],
        texttemplate="%{text}",
        textfont={"size": 10},
    )
)
# 显示文字：几乎每个公司季度都披露了总资产
# 显示文字：自然年季度
fig.update_layout(
    title="Total assets are reported in nearly every company-quarter",
    xaxis_title="Calendar quarter",
    yaxis_title="Symbol",
    height=600,
    width=800,
)
# 显示文字：热力图以公司和自然年季度为两轴，对披露总资产的单元格着色，并标出每格的申报数。几乎所有单元格都有数据，只有零星空格，个别格有两份申报。
show_plotly_with_alt(
    fig,
    "Heatmap of company against calendar quarter, shaded where total assets were reported and annotated with the number of filings in each cell. Almost every cell is filled, with a scattering of blanks and a few cells holding two filings.",
)

# 网格按自然年季度划分。采用 52/53 周会计日历的公司，有时会在同一自然季度结束两个财务期间，例如 AAPL 和 AMD 在 2023Q3 都是如此。所以格中会出现「2」：这是两个不同报告期，表示覆盖较密，并非一个报告期被重复披露。
total_cells = matrix.size
filled_cells = int((matrix > 0).sum())
# 显示文字：公司与季度组合数：`{total_cells}`
print(f"Company-quarter cells: {total_cells}")
# 显示文字：披露总资产的组合数：`{filled_cells}`（`{filled_cells / total_cells:.1%}`）
print(f"Cells reporting total assets: {filled_cells} ({filled_cells / total_cells:.1%})")

# %% [markdown]
# <a id="3-how-stale-a-frames-panel-is"></a>
#
# ## 3. Frames 面板的数据究竟滞后多久？
#
# 从期末到整行数据公开的间隔，决定了回测至少要等待多久才能采用这项基本面数据。若面板由首次申报构建，相应时差通常受法定申报窗口约束，例如大型申报人的 10-Q 须在四十天内提交。本面板所用的并非首次申报，下面实际测量这种差别的代价。

# %%
filing_lag = (
    fundamentals.filter(pl.col("announcement_date").is_not_null())
    .with_columns(
        (pl.col("announcement_date") - pl.col("fiscal_quarter_end"))
        .dt.total_days()
        .alias("lag_days")
    )
    .select(["symbol", "fiscal_quarter_end", "lag_days"])
)

filing_lag.select("lag_days").describe()

# %% [markdown]
# 没有一行落在法定申报窗口内。最短的间隔也超过一年，而大型申报人的 10-Q 须在季末后四十天内提交。
#
# 这并非申报人逾期，而是 Frames API 本身的返回口径。对于给定报告期的每项事实，Frames 返回*最近一次*申报中列示的数值。这里的每个季度至少有一项指标（通常来自利润表）在一年后的比较报表中再次披露。行中包含这个重列数字，只有到提交比较报表时公众才知道，所以应取相关申报中最晚的日期。如果改取最早日期，就会把重列后的数字标上原始申报日期，正是本章图 4.1 所示的前视偏差。
#
# 这具体说明了本章对 Frames 的判断：它适合构建横截面快照和快速验证想法，单靠它无法保证历史时点正确。要回答「当时知道什么」，必须从逐份申报记录重建面板，保留每项事实在首次披露时的数值和申报日期。直方图显示时差集中在一个较晚的区段，并非集中在法定窗口、偶尔出现长尾。

# %%
lags = filing_lag["lag_days"].to_list()
median_lag = filing_lag["lag_days"].median()

fig = go.Figure(
    data=go.Histogram(
        x=lags,
        xbins={"start": 0, "end": 1200, "size": 25},
        marker_color=COLORS["blue"],
    )
)
fig.add_vline(
    x=median_lag,
    line_dash="dash",
    line_color=COLORS["amber"],
    annotation_text=f"median {median_lag:.0f}d",
    annotation_position="top",
    annotation_font_color=COLORS["amber"],
)
# 显示文字：从财季末到整行数据全部公开的天数
# 显示文字：申报滞后（财季末至公告日的天数）
fig.update_layout(
    title="Days from fiscal quarter end to the date the row became public",
    xaxis_title="Filing lag (days between fiscal-quarter end and announcement)",
    yaxis_title="Company-quarters",
    height=420,
    width=800,
)
# 显示文字：直方图展示从财季末到该行所有值均已公开所需的天数，虚线标出中位数。第一年内没有观测，大多数记录集中在略超过一年的位置，较稀疏的尾部延伸至三年以上。
show_plotly_with_alt(
    fig,
    "Histogram of the number of days between a fiscal quarter end and the date every value in its row was public, with a dashed rule at the median. Nothing falls inside the first year; the mass sits in a cluster a little past one year, with a thinner spread running out beyond three.",
)

# %% [markdown]
# <a id="4-querying-two-time-dimensions-at-once"></a>
#
# ## 4. 同时查询两个时间维度
#
# 面板保留两个日期，称为**双时态**数据：每行都包含事实描述哪个期间的*有效时间*，以及事实何时公开的*获知时间*。这里分别是 `fiscal_quarter_end` 和 `announcement_date`。
#
# 两者的用途不同，正确编写历史时点查询须将它们分开。获知时间决定**是否可用**：只有市场在模拟日期已经知道的记录才可入选。有效时间决定**哪期最新**：在合格记录中，应向前沿用所描述报告期最近的一行。
#
# 混用会在两个方向出错。按有效时间筛选会纳入已结束但尚未申报的季度，造成典型的前视偏差。按获知时间排序则会选中最近*公告*的行，未必对应最新*季度*。较晚提交的比较数据会使结果在财务期间上倒退；由第 3 部分可知，这对本面板的每一行都有关。按 `announcement_date` 筛选，按 `fiscal_quarter_end` 排序。


# %%
def query_fundamentals_as_of(df: pl.DataFrame, as_of_date: str) -> pl.DataFrame:
    # 中文说明
    # 返回截至指定日期市场已知的最新基本面数据，符合历史时点要求。
    #
    # `announcement_date` 决定记录是否可用（市场当时已知什么），`fiscal_quarter_end` 决定哪条记录最新（数据描述哪个报告期）。
    """Return latest known fundamentals as of a specific date (PIT-correct).

    Admissibility is set by `announcement_date` (what the market knew); recency is set
    by `fiscal_quarter_end` (which period the fact describes).
    """
    query_date = pl.lit(as_of_date).str.to_date()
    return (
        df.filter(pl.col("announcement_date") <= query_date)
        # 面板每个公司季度仅一行，因而这样排序是为了使选择确定，并非在多个版本之间打破平局。Frames 对一个报告期仅保留最后申报的值，无法呈现重述前的版本。如需重建早期数值，可用 companyfacts API 获取每项事实历次申报的记录。
        .sort(["symbol", "fiscal_quarter_end", "announcement_date"])
        .group_by("symbol", maintain_order=True)
        .last()
    )


# %% [markdown]
# 缺少 `announcement_date` 的行没有获知时间，无法证实其在某历史日期已经可用，因此会被筛除。这样处理合理，但默认没有提示。使用面板前应明确报告由此损失的覆盖范围。

# %%
n_null = fundamentals["announcement_date"].is_null().sum()
# 显示文字：缺少 announcement_date 的行：共 `{fundamentals.height}` 行，其中 `{n_null}` 行缺失
print(f"Rows with no announcement_date: {n_null} of {fundamentals.height}")
# 显示文字：面板中始终无法纳入历史时点查询的比例：`{n_null / fundamentals.height:.1%}`
print(f"Share of the panel never admissible to an as-of query: {n_null / fundamentals.height:.1%}")


# %% [markdown]
# <a id="demonstration-correct-vs-incorrect-queries"></a>
#
# ### 演示：比较正确查询与错误查询
#
# 下方两种查询都在具有获知时间的记录上运行。用相同样本才能单独衡量前视偏差。若正确查询舍弃 `announcement_date` 为空的行，而有前视偏差的查询保留这些行，结果的差异还会混入覆盖面不同带来的影响。

# %%
pit_panel = fundamentals.filter(pl.col("announcement_date").is_not_null())
# 显示文字：截至 `{AS_OF_DATE}`，市场对各股票已知的最近季度：
print(f"As of {AS_OF_DATE}, the latest quarter known to the market for each symbol:")

# %% [markdown]
# **正确做法**——按 `announcement_date <= as_of` 筛选：

# %%
known_correct = query_fundamentals_as_of(pit_panel, AS_OF_DATE)
cols = [
    c
    for c in ["symbol", "fiscal_quarter_end", "announcement_date", "netincomeloss"]
    if c in known_correct.columns
]
known_correct.select(cols).head(5)

# %% [markdown]
# **含前视偏差**——按 `fiscal_quarter_end <= as_of` 筛选。这样会包括在查询日尚未递交申报的季度：

# %%
query_date = pl.lit(AS_OF_DATE).str.to_date()
known_wrong = (
    pit_panel.filter(pl.col("fiscal_quarter_end") <= query_date)
    .sort(["symbol", "fiscal_quarter_end", "announcement_date"])
    .group_by("symbol", maintain_order=True)
    .last()
)
known_wrong.select(cols).head(5)

# %% [markdown]
# 对比两组结果。下方每一行都对应一只股票，有前视偏差的查询为它选中了比当时实际已知季度更新的季度。
#
# 连接要从含偏差的一侧出发。某只股票在指定日期可能根本没有合格记录，若从正确结果做内连接，恰恰会丢失偏差最严重的这些股票：有偏差的查询为其选中的季度，当时市场连部分信息都看不到。把正确季度缺失也计为不一致，才能将它们纳入总数。

# %%
correct_dates = known_correct.select(["symbol", "fiscal_quarter_end"]).rename(
    {"fiscal_quarter_end": "correct_qtr"}
)
wrong_dates = known_wrong.select(["symbol", "fiscal_quarter_end"]).rename(
    {"fiscal_quarter_end": "wrong_qtr"}
)
mismatches = wrong_dates.join(correct_dates, on="symbol", how="left").filter(
    pl.col("correct_qtr").is_null() | (pl.col("correct_qtr") != pl.col("wrong_qtr"))
)
n_nothing_known = mismatches.filter(pl.col("correct_qtr").is_null()).height
# 显示文字：共 `{wrong_dates.height}` 只股票，其中 `{len(mismatches)}` 只会因前视偏差而改变所选季度
print(
    f"{len(mismatches)} of {wrong_dates.height} symbols where lookahead bias would change "
    f"the chosen quarter"
)
# 显示文字：其中有 `{n_nothing_known}` 只在该日期根本没有可用记录
print(f"  of those, {n_nothing_known} had nothing admissible on this date at all")
mismatches

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. 不订阅商业数据，仅用 SEC 的 XBRL Frames API 就能组装横截面基本面面板。相应的取舍是须使用 SEC 的数据口径，包括自然年季度、us-gaap 概念名，以及按申报事实逐条记录。
# 2. 概念缺失通常源于标签差异。若公司用 ASC-606 生效后的概念披露收入，`revenues` 就会为空。应逐项衡量覆盖度，再判断空值是否真是缺口；任何插补前都先查看缺失的分布规律。
# 3. 从实测可知，由 Frames 构建的面板不能直接用于严格的历史时点分析。这里没有一行落在法定申报窗口内，因为 Frames 返回每项事实最后一次申报的值，且每一季至少有一项在一年后被再次披露。Frames 适合横截面快照和原型验证。若要还原某日的已知信息，须从逐份申报记录重建，并保留每项事实首次申报时的数值和日期。
# 4. 历史时点查询按获知时间筛选，再按有效时间排序。若按有效时间筛选，就会引入尚未申报的季度，造成前视偏差。若按获知时间排序，就会选中最近公告的记录，而未必是最近的季度，每次出现重述都可能让财务时间倒退。上面的比较统计了在指定日期两种查询得出不同季度的公司数。
# 5. 获知时间也可能缺失。没有申报日期就无法证明一行数据何时已公开，因此历史时点查询会悄然舍弃它，除非主动统计并报告受影响行数。应事先量化缺口，以免日后难以解释覆盖度为何下降。
# 6. 下载器和加载器是正式使用的接口。本笔记本用于验证面板是否可靠，并提供查询范例。特征构建见 `08_financial_features/04_fundamentals_macro_calendar.py`。
