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
# <a id="futures-positioning-cftc-commitment-of-traders-analysis"></a>
#
# # 期货持仓：分析 CFTC《交易者持仓报告》
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应小节**：第 4.3 节（不同资产类别的基本面）
#
# <a id="purpose"></a>
#
# ## 目的
#
# 期货市场里，每一手多头都对应另一方的一手空头，合计净额始终为零，本身提供不了信息。真正值得问的是多空两边*分别是谁*。美国商品期货交易委员会（CFTC）要求持仓超过申报门槛的交易者每周上报仓位，按机构类型分类，并通过免费的《交易者持仓报告》（COT）公布分类汇总。
#
# 由此，每周都能了解各类市场参与者的持仓方向。例如对冲基金偏向哪边，实物商品生产商的套保是否多于平常，以及交易商在哪里承接了对手盘。本笔记本加载报告，将合约手数转换为可比较的持仓异常程度指标，补上报告公开日期，再按该日期将数据连接到期货价格，避免按持仓所属日期提前使用。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 学完本笔记本，你将能够：
#
# - 列出两种报告格式分别有哪些交易者类别，以及各类包含什么机构。
# - 加载某产品的历史报告，当多个 CFTC 合约市场共用同一产品代码时，识别承载主要持仓的市场。
# - 将净持仓手数转换为滚动 z 分数，并明确参照窗口。
# - 推算报告何时可用，按该日期连接到日频价格，使各交易日只能读到已经公布的报告。
# - 根据极端持仓构建逆向信号，并用每周持仓变动构建变化信号，仅以此前各周衡量大幅变动的阈值。
# - 比较各资产类别的极端持仓，判断它们是否同时出现。
#
# <a id="prerequisites"></a>
#
# ## 先修知识
#
# 两项下载均免费，无须密钥或订阅。一项是 COT 历史档案，另一项是标普 500 ETF 的行情，第 4 部分会将报告连接到这个 ETF 的交易日。
#
# ```bash
# python data/futures/positioning/cot_download.py --products ES,CL,GC   # this notebook's subset
# python data/etfs/market/download.py --symbol SPY                      # the price series
# ```
#
# <!-- ml4t-zh-fence:488e3e4639ed3584 -->
# **代码注释（中文对照）**
#
# - 第 1 行：本笔记本使用的品种子集
# - 第 2 行：配套的价格序列
# <!-- /ml4t-zh-fence -->
#
# <a id="cross-references"></a>
#
# ## 相关资料
#
# - **上游来源**：`data/futures/positioning/cot_download.py`（CFTC 每周免费公布的 COT 报告）
# - **后续示例**：`08_financial_features/03_structural_cross_instrument_features.py`（情绪特征）
# - **相关示例**：[`07_macro_data_alignment`](07_macro_data_alignment.ipynb)（对宏观序列作同类发布日期校正）

# %%
# 中文说明
# 期货持仓：分析 CFTC《交易者持仓报告》，跟踪机构仓位并构建逆向信号。
"""Futures Positioning: CFTC Commitment of Traders Analysis - track institutional positioning for contrarian signals."""

import plotly.graph_objects as go
import polars as pl
from ml4t.data.cot import PRODUCT_MAPPINGS
from plotly.subplots import make_subplots

from data import load_etfs
from data.futures.loader import load_cot
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 四个设置决定度量范围，其中会影响答案的是 z 分数的窗口。选取五十二份周报时，问题是当前仓位相对过去一年有多反常。这一时间跨度足以让指标随市场状态变化而调整，又能避免仅一个季度就大幅拉动均值。

# %% tags=["parameters"]
EQUITY_PRODUCT = "ES"  # E-mini 标普 500 指数期货，贯穿全文的示例
COMPARISON_PRODUCTS = ["ES", "CL", "GC"]  # 股票指数、能源、贵金属
PRICE_PROXY = "SPY"  # 随书提供，按 E-mini 所参照的美国股票交易日历交易
START_DATE = "2020-01-01"
ZSCORE_WEEKS = 52  # 一年内的周报数量
EXTREME_Z = 2.0  # 离均值多少个标准差视为极端持仓
CHANGE_WINDOW_WEEKS = 26  # 衡量每周变化阈值的窗口
RELEASE_LAG_DAYS = 7  # 周二持仓，周五公布，从下周二起使用

# %% [markdown]
# <a id="1-what-is-in-a-cot-report"></a>
#
# ## 1. COT 报告包含什么？
#
# 持仓以**周二**收盘时为准，于**周五下午**公布。报告列出每类交易者持有的多头合约手数和空头合约手数。多头手数减去空头手数就是该类交易者的**净持仓**，正值表示该类交易者整体持有净多头仓位。
#
# CFTC 发布两种格式的报告，产品类型决定适用哪一种。
#
# | 格式 | 产品 | 类别 |
# |--------|----------|------------|
# | 金融期货交易者报告（Traders in Financial Futures） | 股指、利率、外汇 | 交易商、资产管理机构、杠杆资金、其他应申报者、非应申报者 |
# | 分类持仓报告（Disaggregated） | 实物商品 | 生产商及贸易商、互换交易商、管理资金、其他应申报者 |
#
# 两种报告的类别名称不同，但各类参与者的职能可以对应起来。**交易商**和**互换交易商**是中介，承接客户的对手盘，再对冲剩余风险。**资产管理机构**是只做多的机构，其持仓随资产配置决策调整，而非取决于对未来几周行情的判断。**杠杆资金**和**管理资金**指对冲基金和商品交易顾问，这些参与者主动承担方向性风险，也会迅速平仓。**生产商及贸易商**为实物库存套期保值，因此在解读某种商品的持仓时，通常认为这类商业交易者熟悉该商品的情况。
#
# 由此可见，投机类交易者的极端持仓值得关注：当对冲基金的仓位都挤在同一侧时，它们想再买入也找不到卖方，而这些仓位最终还得平掉。

# %%
covered = {
    "Equity index": ["ES", "NQ", "RTY", "YM"],
    "Currency": ["6E", "6J", "6B", "6C", "6A"],
    "Interest rate": ["ZN", "ZB", "ZF", "ZT"],
    "Energy": ["CL", "NG", "RB", "HO"],
    "Metals": ["GC", "SI", "HG", "PL"],
    "Agricultural": ["ZC", "ZW", "ZS", "ZM", "ZL"],
    "Crypto": ["BTC", "ETH"],
    "Volatility": ["VX"],
}
catalogue = pl.DataFrame(
    [
        {
            "asset_class": asset_class,
            "product": product,
            "description": PRODUCT_MAPPINGS[product].description
            if product in PRODUCT_MAPPINGS
            else None,
            "report_format": PRODUCT_MAPPINGS[product].report_type
            if product in PRODUCT_MAPPINGS
            else None,
        }
        for asset_class, products in covered.items()
        for product in products
    ]
)
# 显示文字：下载器已映射的产品：`{len(PRODUCT_MAPPINGS)}`
print(f"Products the downloader maps: {len(PRODUCT_MAPPINGS)}")
# 显示文字：此处列出但尚无映射的产品：`{catalogue['description'].is_null().sum()}`
print(f"Of the ones listed here, unmapped: {catalogue['description'].is_null().sum()}")
catalogue

# %% [markdown]
# <a id="2-loading-a-product-and-the-duplicate-rows"></a>
#
# ## 2. 加载产品数据并处理重复行
#
# CFTC 按**合约市场**编制报告，而非按交易者习惯使用的代码。数个不同合约市场可能映射到同一产品代码，例如 E-mini 标普 500 与一个规格更小的相关合约共用代码，原油亦涉及不止一种交割规格。下载器会全部保存，因此同一产品在许多报告日会有多行。
#
# 若不处理便会重复计入持仓，导致序列统计失去意义。本例每个日期只保留未平仓量最大的行，因为该市场承载了主要持仓。这个选择必须*稳定*才能成立。如果每周领先的市场不同，拼出来的序列就会在合约间跳转，所谓周度变化只是切换产生的假象。
#
# 加载器没有保留合约市场标识，不能直接查验稳定性。可测量的是领先幅度，即保留市场的未平仓量是次一市场的多少倍。如果这个比值从未接近一，排名互换的可能性较低。这能提供支持，但不能证明从未切换。


# %%
def keep_deepest_market(reports: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 每个报告日只保留一行，即未平仓量最大的合约市场。
    """One row per report date: the contract market carrying the most open interest."""
    return (
        reports.sort(["product", "report_date", "open_interest"], descending=[False, False, True])
        .unique(subset=["product", "report_date"], keep="first")
        .sort("report_date")
    )


# %%
raw_equity = load_cot(products=[EQUITY_PRODUCT], start_date=START_DATE)
equity = keep_deepest_market(raw_equity)

# 显示文字：原始下载行数：`{len(raw_equity):,}`
print(f"Rows as downloaded: {len(raw_equity):,}")
# 显示文字：报告日期数：`{raw_equity['report_date'].n_unique():,}`
print(f"Report dates: {raw_equity['report_date'].n_unique():,}")
# 显示文字：只保留未平仓量最大市场后的行数：`{len(equity):,}`
print(f"Rows after keeping the deepest market: {len(equity):,}")
# 显示文字：报告覆盖期：`{equity['report_date'].min()}` 至 `{equity['report_date'].max()}`
print(f"Reports covering: {equity['report_date'].min()} to {equity['report_date'].max()}")

# %%
margins = (
    raw_equity.group_by("report_date")
    .agg(
        pl.len().alias("markets"),
        pl.col("open_interest").max().alias("deepest"),
        pl.col("open_interest").min().alias("shallowest"),
    )
    .filter(pl.col("markets") > 1)
    .with_columns(margin=pl.col("deepest") / pl.col("shallowest"))
)
# 显示文字：有多个市场的报告日期数：`{len(margins):,}`
print(f"Report dates carrying more than one market: {len(margins):,}")
# 显示文字：保留市场与次一市场未平仓量之比的最小值：`{margins['margin'].min():.1f}` 倍
print(f"Narrowest margin between the kept market and the next: {margins['margin'].min():.1f}x")
# 显示文字：该倍数的中位数：`{margins['margin'].median():.1f}` 倍
print(f"Median margin: {margins['margin'].median():.1f}x")
margins.sort("margin").head(3)

# %% [markdown]
# <a id="the-columns"></a>
#
# ### 数据列
#
# 加载器为每一类计算一列净持仓，多数分析只用这列即可。
#
# | 列 | 内容 |
# |--------|---------------|
# | `open_interest` | 全部交易者合计未平仓合约数 |
# | `lev_money_long`、`lev_money_short` | 对冲基金多头及空头的总持仓 |
# | `lev_money_net` | 对冲基金多头减空头 |
# | `asset_mgr_net` | 资产管理机构多头减空头 |
# | `dealer_net` | 交易商多头减空头 |
#
# 商品报告中投机者类别的字段名用 `managed_money_net`，金融期货报告用 `lev_money_net`，度量的概念相同。因此第 6 部分会先统一列名再比较。

# %%
equity.select("report_date", "open_interest", "dealer_net", "asset_mgr_net", "lev_money_net").tail(
    5
)

# %% [markdown]
# <a id="3-from-contracts-to-something-comparable"></a>
#
# ## 3. 让合约手数可以比较
#
# 单看二十万手净持仓，很难判断是大是小，必须与这一类别平常的仓位相比。未平仓量又随年月增长，相同手数在相隔十年时可能意义大不相同。常见做法是计算滚动 z 分数，衡量当前净持仓偏离自身过去一年均值多少个标准差。
#
# 两个细节决定分数的含义。第一，窗口按**报告份数**计，周报五十二份约为一年。第二，窗口包含当前这份报告，计算时它已经可知，因而不会造成前视偏差，只是极端读数会把参照均值略微拉向自己。


# %%
def add_positioning_zscore(reports: pl.DataFrame, net_column: str, window: int) -> pl.DataFrame:
    # 中文说明
    # 在最近 `window` 份报告上，为 `net_column` 添加滚动 z 分数。
    """Add the rolling z-score of `net_column` over the trailing `window` reports."""
    mean = pl.col(net_column).rolling_mean(window)
    std = pl.col(net_column).rolling_std(window)
    return reports.with_columns(
        # 若整个窗口内持仓没变，就没有可用于标准化的尺度。分数应记为未定义；填零会被误读为「正好处于平均水平」。
        pl.when(std > 0)
        .then((pl.col(net_column) - mean) / std)
        .otherwise(None)
        .alias(f"{net_column}_zscore")
    )


# %%
equity = add_positioning_zscore(equity, "lev_money_net", ZSCORE_WEEKS)
scored = equity.drop_nulls("lev_money_net_zscore")

# 显示文字：窗口填满后可计算 z 分数的报告：共 `{len(equity):,}` 份，其中 `{len(scored):,}` 份有效
print(f"Reports with a z-score, once the window has filled: {len(scored):,} of {len(equity):,}")
# 显示文字：高于 +`{EXTREME_Z}` 的报告数：`{(scored['lev_money_net_zscore'] > EXTREME_Z).sum()}`
print(f"Reports above +{EXTREME_Z}: {(scored['lev_money_net_zscore'] > EXTREME_Z).sum()}")
# 显示文字：低于 −`{EXTREME_Z}` 的报告数：`{(scored['lev_money_net_zscore'] < -EXTREME_Z).sum()}`
print(f"Reports below -{EXTREME_Z}: {(scored['lev_money_net_zscore'] < -EXTREME_Z).sum()}")
equity.select("report_date", "lev_money_net", "lev_money_net_zscore").tail(5)

# %%
equity_pd = equity.to_pandas()

fig = make_subplots(
    rows=2,
    cols=1,
    subplot_titles=(
        "Leveraged money net position, in contracts",
        f"The same position as a z-score against the trailing {ZSCORE_WEEKS} reports",
    ),
    row_heights=[0.6, 0.4],
    vertical_spacing=0.12,
    shared_xaxes=True,
)
fig.add_trace(
    go.Scatter(
        x=equity_pd["report_date"],
        y=equity_pd["lev_money_net"],
        mode="lines",
        line=dict(color=COLORS["blue"], width=1.5),
        fill="tozeroy",
        fillcolor="rgba(10, 22, 40, 0.15)",  # COLORS["blue"] 的半透明色
    ),
    row=1,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=1, col=1)
fig.add_trace(
    go.Scatter(
        x=equity_pd["report_date"],
        y=equity_pd["lev_money_net_zscore"],
        mode="lines",
        line=dict(color=COLORS["slate"], width=2),
    ),
    row=2,
    col=1,
)
fig.add_hrect(y0=EXTREME_Z, y1=4, fillcolor=COLORS["negative"], opacity=0.1, row=2, col=1)
fig.add_hrect(y0=-4, y1=-EXTREME_Z, fillcolor=COLORS["positive"], opacity=0.1, row=2, col=1)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=2, col=1)
# 显示文字：净持仓手数
fig.update_yaxes(title_text="Net contracts", row=1, col=1)
# 显示文字：标准差倍数
fig.update_yaxes(title_text="Standard deviations", row=2, col=1)
# 显示文字：杠杆资金几乎每周都在 E-mini 上持有净空头头寸
fig.update_layout(
    height=600,
    title="Leveraged money is net short the E-mini in almost every week",
    showlegend=False,
)
# 显示文字：上下两幅图共用时间轴。上图绘出杠杆资金净持仓手数，以零线为基准填充，整个图示期均处于零线之下；下图将相同持仓换算为相对过去一年的 z 分数，并对正负两个标准差以外的区域着色。
show_plotly_with_alt(
    fig,
    "Two stacked panels sharing a time axis: leveraged money's net position in contracts, filled to a zero line and below it throughout, and the same position as a z-score against the trailing year with shaded bands beyond plus and minus two.",
)

# %% [markdown]
# 两幅图用的是同一批数据，回答的问题却不同。上图告诉你净空方向及大致空了多少，下图说明其空头程度是否反常。每周净空本身提供不了信号，z 分数才使仓位水平具有辨识力。

# %% [markdown]
# <a id="4-when-the-report-becomes-usable"></a>
#
# ## 4. 报告从什么时候起可用？
#
# 报告反映周二持仓，周五下午发布，此时按美国市场时段运行的策略所交易的多数市场已经收盘。按周二日期读取相当于提前三天使用尚未公开的数字，这样的回测是在依据未披露仓位交易。
#
# 校正方法与上一本笔记本的宏观数据相同：先给每份报告赋予可用日期，再按它连接。这里采用七天滞后，从周二移到下周二，留出的两个交易日是缓冲。其一，周五发布可能晚于收盘，因此不能假设当天能读完并交易。其二，依 CFTC 的节假日安排，若报告周内有联邦假日，发布会延至下一个工作日，因此有些原定周五发布的报告要到周一才出现。
#
# **这里采用发布日程的保守边界，而非记录在案的实际发布日期。** 下载的数据不含发布时间戳，所以对何时已公开只能作偏晚的假设。有真实时间戳的来源应直接用时间戳连接；没有时，保守一两天只是损失少许信号，提前则会破坏整份回测的有效性。

# %%
equity = equity.with_columns(
    available_from=pl.col("report_date").dt.offset_by(f"{RELEASE_LAG_DAYS}d")
)
equity.select("report_date", "available_from", "lev_money_net", "lev_money_net_zscore").tail(5)

# %% [markdown]
# 与价格连接时，这个日期才发挥作用。本例用标普 500 ETF 代替 E-mini 本身，两者跟踪同一指数，且 ETF 的交易日对应 E-mini 策略采用的美国股票交易日历。ETF 数据可免费下载，CME 期货面板则需要付费订阅。对 `available_from` 做向后查找的历史时点连接，每个交易日只得到当时已经可用的最新报告。因此周内较晚的交易日仍可能沿用上周报告，直至新报告跨过使用时滞。

# %%
prices = (
    load_etfs(symbols=[PRICE_PROXY], start_date=START_DATE)
    .select(session_date="timestamp", close="close")
    .sort("session_date")
)
sessions = prices.join_asof(
    equity.select("available_from", "report_date", "lev_money_net", "lev_money_net_zscore").sort(
        "available_from"
    ),
    left_on="session_date",
    right_on="available_from",
    strategy="backward",
)

# 显示文字：交易日数：`{len(sessions):,}`
print(f"Trading sessions: {len(sessions):,}")
# 显示文字：尚无报告可用的交易日数：`{sessions['report_date'].is_null().sum()}`
print(f"Sessions with no report yet published: {sessions['report_date'].is_null().sum()}")
# 显示文字：已连接报告的中位年龄（天）：`{int((sessions['session_date'] - sessions['report_date']).dt.total_days().median())}`
print(
    "Median age of the attached report, in days: "
    f"{int((sessions['session_date'] - sessions['report_date']).dt.total_days().median())}"
)
sessions.tail(8)

# %% [markdown]
# 报告年龄的中位数表明这项对齐的代价。任一交易日能看到的最新持仓通常已是一周前的仓位。这是数据本身的特性，无法靠改进处理流程消除。

# %% [markdown]
# <a id="5-two-signals-and-one-threshold-that-has-to-be-measured-carefully"></a>
#
# ## 5. 两种信号，以及一个须谨慎测量的阈值
#
# **逆向**信号反向交易极端仓位：投机者扎堆做多时给出空头信号，扎堆做空时给出多头信号。**变化**信号关注每周持仓调整幅度，依据是无论原有仓位如何，大幅重新布局都值得留意。
#
# 变化信号需要定义多大才算大，常用近期周度变化的标准差作为阈值。这个标准差必须只用待判断当周*之前*的周度数据。如果窗口截止于当周，就把被评判的变化也算入了标准差，阈值会被拉向正在比较的值，真正的大变动越大，反而越会抬高自己的门槛。


# %%
def add_signals(reports: pl.DataFrame, net_column: str) -> pl.DataFrame:
    # 中文说明
    # 用 z 分数添加逆向信号，用周度变动添加变化信号。
    """Add a contrarian signal from the z-score and a change signal from the weekly move."""
    weekly_change = pl.col(net_column).diff()
    # 滞后一份报告，使阈值严格依据当周之前的数据。
    prior_change_std = weekly_change.rolling_std(CHANGE_WINDOW_WEEKS).shift(1)
    return reports.with_columns(
        weekly_change=weekly_change,
        change_threshold=prior_change_std,
        contrarian_signal=pl.when(pl.col(f"{net_column}_zscore") > EXTREME_Z)
        .then(pl.lit(-1))
        .when(pl.col(f"{net_column}_zscore") < -EXTREME_Z)
        .then(pl.lit(1))
        .otherwise(pl.lit(0)),
    ).with_columns(
        change_signal=pl.when(pl.col("weekly_change") > pl.col("change_threshold"))
        .then(pl.lit(1))
        .when(pl.col("weekly_change") < -pl.col("change_threshold"))
        .then(pl.lit(-1))
        .otherwise(pl.lit(0))
    )


# %%
signalled = add_signals(equity, "lev_money_net")
signalled.group_by("contrarian_signal").len().sort("contrarian_signal")

# %%
signalled.select(
    "report_date",
    "available_from",
    "lev_money_net",
    "lev_money_net_zscore",
    "weekly_change",
    "change_threshold",
    "contrarian_signal",
    "change_signal",
).tail(8)

# %% [markdown]
# <a id="6-do-positioning-extremes-arrive-together"></a>
#
# ## 6. 不同品种会同时出现极端持仓吗？
#
# 将同一逆向规则用于多个产品，仅当各品种进入极端的时间不同才有分散效果。若股指、能源和金属的投机仓位都在同几周拥挤起来，看似三笔，实则押的是同一注。

# %%
SPECULATIVE_COLUMN = {"ES": "lev_money_net", "CL": "managed_money_net", "GC": "managed_money_net"}

scored_products = {}
for product in COMPARISON_PRODUCTS:
    reports = keep_deepest_market(load_cot(products=[product], start_date=START_DATE))
    column = SPECULATIVE_COLUMN[product]
    scored_products[product] = add_positioning_zscore(
        reports.with_columns(speculative_net=pl.col(column)), "speculative_net", ZSCORE_WEEKS
    )
    # 显示文字：`{product}`：`{len(reports):,}` 份报告，投机类别取自 `{column!r}`
    print(f"{product}: {len(reports):,} reports, speculative category read from {column!r}")

# %%
fig = make_subplots(
    rows=len(COMPARISON_PRODUCTS),
    cols=1,
    subplot_titles=[
        f"{p} - {PRODUCT_MAPPINGS[p].description}" if p in PRODUCT_MAPPINGS else p
        for p in COMPARISON_PRODUCTS
    ],
    vertical_spacing=0.08,
    shared_xaxes=True,
)
for row, (product, color) in enumerate(
    zip(COMPARISON_PRODUCTS, [COLORS["blue"], COLORS["amber"], COLORS["slate"]], strict=True), 1
):
    frame = scored_products[product].to_pandas()
    fig.add_trace(
        go.Scatter(
            x=frame["report_date"],
            y=frame["speculative_net_zscore"],
            mode="lines",
            line=dict(color=color, width=1.5),
        ),
        row=row,
        col=1,
    )
    fig.add_hrect(y0=EXTREME_Z, y1=4, fillcolor=COLORS["negative"], opacity=0.1, row=row, col=1)
    fig.add_hrect(y0=-4, y1=-EXTREME_Z, fillcolor=COLORS["positive"], opacity=0.1, row=row, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], opacity=0.5, row=row, col=1)
# 显示文字：标准差倍数
fig.update_yaxes(title_text="Standard deviations", range=[-4, 4])
# 显示文字：各资产类别的极端持仓很少同时发生
fig.update_layout(
    height=700,
    title="Positioning extremes rarely line up across asset classes",
    showlegend=False,
)
# 显示文字：三幅图上下排列共用时间轴，每幅对应一个产品，绘出投机类别的持仓 z 分数，并对正负两个标准差以外的区域着色。三图进入这些区域的时间落在不同的星期。
show_plotly_with_alt(
    fig,
    "Three stacked panels sharing a time axis, one per product, each showing the speculative category's positioning z-score with shaded bands beyond plus and minus two. The shaded excursions in the three panels fall in different weeks.",
)

# %% [markdown]
# 判断三幅图是否重合，量化比目测更可靠。取三个品种共同的报告日期，计算各自 z 分数序列的相关性，可判断同时交易三者在多大程度上只是同一押注。

# %%
aligned = None
for product in COMPARISON_PRODUCTS:
    column = scored_products[product].select(
        "report_date", pl.col("speculative_net_zscore").alias(product)
    )
    aligned = column if aligned is None else aligned.join(column, on="report_date", how="inner")
aligned = aligned.drop_nulls()

# 显示文字：三个产品共有的报告日期数：`{len(aligned):,}`
print(f"Report dates all three products share: {len(aligned):,}")
# `corr` 返回无行标签的方阵，这里补回产品名。
aligned.select(COMPARISON_PRODUCTS).corr().insert_column(
    0, pl.Series("product", COMPARISON_PRODUCTS)
)

# %% [markdown]
# <a id="7-who-takes-the-other-side"></a>
#
# ## 7. 谁在承接另一边？
#
# 一个交易者持有的每手多头，都有另一个交易者的空头对应，所以报告中各类交易者的净持仓相加为零。金融期货报告有五类，除下面绘出的三类外，还有其他应申报者和非应申报者。后两类规模不小，仅画出的三类并不能相互抵消。应直接测量这个恒等关系。

# %%
five_category_imbalance = equity.select(
    (
        pl.col("dealer_net")
        + pl.col("asset_mgr_net")
        + pl.col("lev_money_net")
        + (pl.col("other_rept_long") - pl.col("other_rept_short"))
        + pl.col("nonrept_net")
    )
    .abs()
    .alias("imbalance")
)
three_category_residual = equity.select(
    (pl.col("dealer_net") + pl.col("asset_mgr_net") + pl.col("lev_money_net"))
    .abs()
    .alias("residual")
)
# 显示文字：五类合计的最大不平衡手数：`{five_category_imbalance['imbalance'].max():,}`
print(
    f"Largest imbalance across all five categories: {five_category_imbalance['imbalance'].max():,}"
)
# 显示文字：仅用图示三类时剩余净额规模的中位数：`{three_category_residual['residual'].median():,.0f}`
print(
    "Median size of what the three plotted categories leave over: "
    f"{three_category_residual['residual'].median():,.0f}"
)

# %%
categories_pd = equity.to_pandas()

fig = go.Figure()
for column, label, color in [
    ("lev_money_net", "Leveraged money (hedge funds)", COLORS["blue"]),
    ("asset_mgr_net", "Asset managers (institutions)", COLORS["copper"]),
    ("dealer_net", "Dealers (intermediaries)", COLORS["amber"]),
]:
    fig.add_trace(
        go.Scatter(
            x=categories_pd["report_date"],
            y=categories_pd[column],
            mode="lines",
            name=label,
            line=dict(color=color, width=2),
        )
    )
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：资产管理机构每周都是净多头，另两类通常为净空头
# 显示文字：报告日期
# 显示文字：净持仓手数
fig.update_layout(
    height=450,
    title="Asset managers are long every week; the other two are usually short",
    xaxis_title="Report date",
    yaxis_title="Net contracts",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
# 显示文字：折线图展示三类交易者的净持仓变化。资产管理机构整段时期均在零线上方，杠杆资金和交易商几乎始终位于零线下方。
show_plotly_with_alt(
    fig,
    "Line chart of the net position of three trader categories over time. The asset manager line stays above zero throughout, while the leveraged money and dealer lines spend nearly all of it below zero.",
)

# %%
category_profile = pl.DataFrame(
    [
        {
            "category": label,
            "share_of_weeks_net_long": (equity[column] > 0).mean(),
            "median_net_position": int(equity[column].median()),
            "weekly_change_std": int(equity[column].diff().std()),
        }
        for column, label in [
            ("lev_money_net", "Leveraged money"),
            ("asset_mgr_net", "Asset managers"),
            ("dealer_net", "Dealers"),
        ]
    ]
).sort("weekly_change_std", descending=True)
category_profile

# %% [markdown]
# 下表可以澄清图上不易断定的两点。资产管理机构在样本每一周都为净多头，所以只有仓位大小有信息，方向符号没有。其次，周度变化最大的类别是承接各方需求的交易商，而非投机者。因此仅以「投机者调了多少仓」构建特征，衡量到的市场变动比该名称暗示的更少；图外的两类也承担了其余仓位。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. COT 是免费周报，也是关于期货市场未平仓量由谁持有的唯一公开记录。总净头寸按构造等于零，信息来自类别之间的分布。
# 2. 一个产品代码可能覆盖多个 CFTC 合约市场，下载历史中会有重复报告日。应明确选择规则并验证它随时间稳定；若序列在市场之间来回切换，周度变化就失去含义。
# 3. 原始净持仓不能直接跨时段或产品比较。用明确报告份数的滚动 z 分数才能比较，窗口应以报告而非天数表述，因为数据本来就按报告发布。
# 4. 仓位反映周二收盘，周五才公布。应附上可用日期并据此连接，否则回测就会交易尚未披露的信息。
# 5. 若阈值的参照窗口含有正被评判的观测，就形成自我参照：变动越大，越会抬高自己的门槛。应将窗口向过去移动一期。
# 6. 中介机构类别的周度变化最大。交易商承接其他参与者的交易，仅用投机仓位会低估市场调整的范围。五类净持仓合计为零，单取其中三类则并不平衡。
