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
# <a id="edgartools-interactive-sec-filing-analysis"></a>
#
# # 用 EdgarTools 交互式分析 SEC 申报文件
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应小节**：第 4.1 节（构建符合历史时点的数据流程）
#
# <a id="purpose"></a>
#
# ## 目的
#
# 美国上市公司须向美国证券交易委员会（SEC）申报财务报表、内部人交易和机构持股。SEC 通过免费系统 EDGAR 公开这些资料。原始接口返回 XML 和 HTML 文档。Python 库 EdgarTools 封装了该接口，可直接返回公司对象、该公司的申报清单，乃至从文件 XBRL 标签中解析好的利润表。
#
# 本笔记本带你走一遍这些操作，后续示例便可直接使用所需功能。我们将查找公司、筛选申报、提取三张财务报表，阅读 Form 4 内部人交易申报和 Form 13F 持仓报告，最后按表格类型检索整个申报索引。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 学完本笔记本，你将能够：
#
# - 用股票代码或 SEC 分配的中央索引号（CIK）查找公司。
# - 按表格类型筛选一家公司的申报，并阅读最新一份。
# - 以数据表形式从 10-K 提取利润表、资产负债表和现金流量表。
# - 阅读披露公司高管或董事交易的 Form 4，辨认其中记录的交易。
# - 阅读披露大型投资管理机构季度股票持仓的 Form 13F，衡量所披露投资组合的集中度。
# - 按日期范围和表格类型检索整个 EDGAR 索引。
#
# <a id="cross-references"></a>
#
# ## 相关资料
#
# - **相关示例**：[`03_sec_form4_insider_transactions`](03_sec_form4_insider_transactions.ipynb)（解析 Form 4 的 XML）
# - **后续示例**：[`04_sec_xbrl_fundamentals`](04_sec_xbrl_fundamentals.ipynb)（通过 API 获取横截面 XBRL 数据）
#
# <a id="prerequisites"></a>
#
# ## 先修知识
#
# SEC 要求每个请求的 `User-Agent` 请求头包含发送者的姓名和邮箱，并会拒绝占位地址。这是身份声明，无须申请 API 密钥或注册。启动 Jupyter 前，在仓库根目录的 `.env` 文件中将自己的姓名和邮箱填到 `EDGAR_IDENTITY` 那一行。
#
# ```
# EDGAR_IDENTITY=Jane Doe jane@example.org
# ```
#
# <a id="when-to-use-edgartools"></a>
#
# ## 哪些场景适合 EdgarTools
#
# | 使用场景 | EdgarTools 的适用性 |
# |----------|----------------|
# | 探索单家公司 | 非常适合 |
# | 提取财务报表 | 非常适合 |
# | 获取 Form 4/13F 结构化数据 | 非常适合 |
# | 批量下载数千份申报文件 | 使用 SEC 批量归档 |
# | 获取横截面基本面数据 | 使用 XBRL Frames API |
#
# <a id="two-timestamps-and-which-one-a-backtest-may-use"></a>
#
# ## 一份申报的两个日期，回测该用哪一个？
#
# 每份申报都有两个日期。**报告期末**是报表所覆盖期间的截止日，**申报日**是 EDGAR 收到并公开文件的日期。公司通常在报告期结束后一至三个月才提交 10-K。若模型把基本面数值记在报告期末，就相当于提前看到了当时尚未公布的数字。用于回测的数据应以申报日标记何时可知。本笔记本旨在探索数据，因此同时展示这两个日期。

# %%
# 中文说明
# 用 EdgarTools 交互式分析 SEC 申报文件，探索财务报表和内部人交易。
"""EdgarTools: Interactive SEC Filing Analysis - explore SEC filings, financial statements, and insider transactions."""

import os
import warnings
from datetime import date, timedelta

# EdgarTools 5.x 的三个内部模块在导入时各发出一条 DeprecationWarning，分别对应它仍在重新导出的三个旧版 HTML 辅助工具。每次导入都会出现同样的三条警告，它们与数据本身无关，因此这里按警告类别和来源模块过滤。
warnings.filterwarnings("ignore", category=DeprecationWarning, module="edgar")

import plotly.graph_objects as go
import polars as pl
from edgar import Company, find, get_filings, set_identity

# 导入 utils.style 会注册并启用 ML4T 的 Plotly 模板，图表自动沿用全书的配色、字体和网格线样式。
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# <a id="the-filers-this-notebook-reads-and-why-each-was-chosen"></a>
#
# ### 本笔记本选了哪些申报主体，为什么选它们？
#
# 四家公司各用来说明一种检索或申报情形。苹果从 1980 年代起便提交年报，标签规范，适合用它的 10-K 演示第 3 部分的 XBRL 报表。特斯拉内部人提交 Form 4 十分频繁，最近十份往往只跨几天，而非数年，因此即使只取十份，也能看到实际交易。伯克希尔·哈撒韦的 13F 持仓集中度在大型机构中名列前茅，图上可以直观看出差距。微软则用于演示按名称搜索。
#
# 接下来的三个数字只控制规模，分别是扫描多少份 Form 4、绘制多少家发行人，以及向前检索多久。更换股票代码会改变示例内容。若选一家申报不频繁的公司，应扩大 Form 4 窗口，才容易看到真正的买卖，而不只是股份授予。

# %% tags=["parameters"]
# 常规运行使用的默认值，持续集成时由 Papermill 注入替代参数。
DEMO_TICKER = "AAPL"  # 该公司的 10-K 提供第 3 部分读取的 XBRL 报表
INSIDER_TICKER = "TSLA"  # Form 4 申报频繁，较短窗口内也能找到交易
MANAGER_TICKER = "BRK-A"  # 13F 持仓足够集中，图表能清楚展示其集中程度
SEARCH_NAME = "Microsoft"  # 传给申报人索引搜索的名称
N_RECENT_FORM4 = 10  # 为查找已申报的出售交易而扫描的 Form 4 份数
N_TOP_HOLDINGS = 10  # 从报告中约九十家发行人里选出绘图的家数
RECENT_FILING_DAYS = 7  # 索引搜索窗口；EDGAR 仅在工作日发布

# %%
edgar_identity = os.environ.get("EDGAR_IDENTITY")
if not edgar_identity:
    raise RuntimeError(
        "EDGAR_IDENTITY is not set. The SEC requires a real User-Agent - your "
        "name and email - on every EDGAR request, and blocks placeholder "
        "addresses. It is not an API key and there is nothing to sign up for.\n"
        "Put your own name and email on the EDGAR_IDENTITY line of the .env "
        "file in the repository root:\n"
        "    EDGAR_IDENTITY=Jane Doe jane@example.org\n"
        ".env is read once, when the process starts, so then restart this "
        "notebook's kernel (Kernel -> Restart Kernel). On the Docker path, stop "
        "Jupyter Lab and run `docker compose up ml4t` again - `docker compose "
        "restart` keeps the environment the container was created with."
    )
set_identity(edgar_identity)

# %% [markdown]
# ---
# <a id="part-1-finding-a-company"></a>
#
# ## 第 1 部分：查找公司
#
# EDGAR 用中央索引号标识申报人，这个号码由 SEC 在公司首次注册时分配。股票代码和公司名称都可能改变，CIK 保持稳定，所以本章的映射最终都以 CIK 为键。`Company` 可接受股票代码或 CIK。输入 CIK 时，可以保留或省去 EDGAR 在网址中补齐的前导零。

# %%
company = Company(DEMO_TICKER)

print(f"Name: {company.name}")
print(f"CIK: {company.cik}")
print(f"Tickers: {company.tickers}")
# 显示文字：SIC 行业代码：`{company.sic}`
print(f"SIC code: {company.sic}")

# %% [markdown]
# 上面显示的标准行业分类（SIC）代码是 SEC 记录的申报人行业标签。分类较粗，而且由公司自行填报，但它是每份申报都免费附带的唯一行业字段。没有授权的行业分类数据时，可将其作为备选。

# %%
tesla_by_cik = Company("1318605")
tesla_padded = Company("0001318605")

# 显示文字：CIK 1318605 对应的公司：`{tesla_by_cik.name}`
print(f"CIK 1318605 resolves to: {tesla_by_cik.name}")
# 显示文字：补齐前导零后对应的公司：`{tesla_padded.name}`
print(f"Zero-padded form resolves to: {tesla_padded.name}")

# %% [markdown]
# 尚不清楚 CIK 时，`find` 可按名称搜索索引，返回候选申报人和匹配得分。这适合初步探索。若要构建可依赖的名称映射，请参阅本章稍后专门处理实体匹配的笔记本。

# %%
find(SEARCH_NAME)

# %% [markdown]
# ---
# <a id="part-2-retrieving-filings"></a>
#
# ## 第 2 部分：获取申报文件
#
# 可以把某申报人的全部申报历史作为一个集合读取，再按表格类型缩小范围。年报、季报、重大事件披露和内部人交易分别对应不同的表格类型。

# %%
all_filings = company.get_filings()
annual_reports = company.get_filings(form="10-K")
quarterly_reports = company.get_filings(form="10-Q")
current_reports = company.get_filings(form="8-K")

# 显示文字：全部申报：`{len(all_filings)}`
print(f"All filings: {len(all_filings)}")
# 显示文字：10-K 年度报告：`{len(annual_reports)}`
print(f"10-K, the annual report: {len(annual_reports)}")
# 显示文字：10-Q 季度报告：`{len(quarterly_reports)}`
print(f"10-Q, the quarterly report: {len(quarterly_reports)}")
# 显示文字：8-K 重大事件披露：`{len(current_reports)}`
print(f"8-K, disclosure of a material event: {len(current_reports)}")

# %% [markdown]
# `latest()` 取集合中的最新申报。`is_xbrl` 标志说明文件是否含有机器可读的财务标签，决定了报表可以直接以表格读取，还是需要从文档文本中解析。SEC 自 2009 年起要求大型申报人使用 XBRL，自 2011 年起将该要求推广至全部申报人。

# %%
latest_10k = annual_reports.latest()

# 显示文字：申报日期：`{latest_10k.filing_date}`
print(f"Filing date: {latest_10k.filing_date}")
# 显示文字：申报文件编号：`{latest_10k.accession_no}`
print(f"Accession number: {latest_10k.accession_no}")
# 显示文字：含 XBRL 标签：`{bool(latest_10k.is_xbrl)}`
print(f"Carries XBRL tags: {bool(latest_10k.is_xbrl)}")

# %% [markdown]
# 传入表格类型列表可一次选取多种申报。Form 3、4 和 5 均用于内部人报告。就任高管、董事或成为大股东时提交 Form 3；此后每笔交易通常须在两个工作日内提交 Form 4；获豁免、无须遵守 Form 4 时限的交易则在年末以 Form 5 申报。

# %%
insider_forms = company.get_filings(form=["3", "4", "5"])
# 显示文字：Form 3、4 和 5 内部人申报合计：`{len(insider_forms)}`
print(f"Insider filings across forms 3, 4 and 5: {len(insider_forms)}")

# %% [markdown]
# ---
# <a id="part-3-financial-statements-from-xbrl"></a>
#
# ## 第 3 部分：从 XBRL 读取财务报表
#
# 10-K 中的财务报表使用 XBRL，为每个披露值附上机器可读的名称。EdgarTools 据此组装三张报表，你可以按项目名称读取，而无须判断它在表中的位置。这正是它比单纯下载文档的程序多做的一步。

# %%
financials = company.get_financials()
income = financials.income_statement()
income

# %% [markdown]
# <a id="from-the-rendered-statement-to-a-table"></a>
#
# ### 将展示用的报表转换为数据表
#
# 上面是这个库在终端或笔记本中呈现的报表。`to_dataframe` 将相同内容转换成每个报告期一列的数据表，供后续计算。10-K 包含三年利润表和两年资产负债表，所以各列对应会计年度的期末。

# %%
income_df = income.to_dataframe()
period_cols = [c for c in income_df.columns if c[0].isdigit()]

print(f"Rows: {len(income_df)}")
# 显示文字：报告期：`{period_cols}`
print(f"Reporting periods: {period_cols}")
income_df[["label", *period_cols]].head(15)

# %% [markdown]
# <a id="the-balance-sheet-and-the-cash-flow-statement"></a>
#
# ### 资产负债表与现金流量表
#
# 两者的读取方式与输出结构相同，但行数会与利润表有所不同。资产负债表列出公司披露的各项资产及负债，而 EdgarTools 也会保留公司报表原有的小计行。

# %%
balance_df = financials.balance_sheet().to_dataframe()
cashflow_df = financials.cashflow_statement().to_dataframe()

# 显示文字：资产负债表行数：`{len(balance_df)}`
print(f"Balance sheet rows: {len(balance_df)}")
# 显示文字：现金流量表行数：`{len(cashflow_df)}`
print(f"Cash flow statement rows: {len(cashflow_df)}")
balance_df[["label", *[c for c in balance_df.columns if c[0].isdigit()]]].head(10)

# %% [markdown]
# <a id="selecting-line-items-by-label"></a>
#
# ### 按标签选取报表项目
#
# 读取指定项目时，必须匹配申报人使用的标签，而各家公司的叫法并不一致。这里第一行是 “Net sales”（净销售额），其他公司可能写 “Revenue”“Total revenues” 或 “Net revenues”。因此，横截面基本面数据处理通常以 XBRL 标记为键。[`04_sec_xbrl_fundamentals`](04_sec_xbrl_fundamentals.ipynb) 中的 Frames API 用的就是这种方法。

# %%
TOP_AND_BOTTOM_LINE = r"^(net sales|net revenues?|total (net )?revenues?|revenues?|net income)$"
income_df[income_df["label"].str.strip().str.match(TOP_AND_BOTTOM_LINE, case=False, na=False)][
    ["label", *period_cols]
]

# %% [markdown]
# ---
# <a id="part-4-form-4-insider-transactions"></a>
#
# ## 第 4 部分：Form 4 内部人交易
#
# Form 4 记录高管、董事或持有公司超过百分之十股份者的交易，须在交易发生后的两个工作日内提交。披露时间离交易足够近，使这种申报成为少数可能及时传递事件信息的来源之一。EdgarTools 将 XML 解析成对象，交易保存在其中的 `common_stock_purchases` 和 `common_stock_sales` 中。

# %%
insider_company = Company(INSIDER_TICKER)
form4_filings = insider_company.get_filings(form="4")
# 显示文字：`{insider_company.name}` 的 Form 4 申报数：`{len(form4_filings)}`
print(f"Form 4 filings for {insider_company.name}: {len(form4_filings)}")

# %% [markdown]
# 部分 Form 4 的源 XML 格式有误。遇到无法解析的申报，应记录故障并继续扫描。下面的汇总用专列记录失败情况，让你能判断窗口内究竟有多少文件可读。

# %%
recent_form4s = form4_filings.head(N_RECENT_FORM4)

records = []
for filing in recent_form4s:
    try:
        form4 = filing.obj()
        records.append(
            {
                "filing_date": str(filing.filing_date),
                "insider": form4.insider_name or "Unknown",
                "n_purchases": len(form4.common_stock_purchases),
                "n_sales": len(form4.common_stock_sales),
                "parse_error": None,
            }
        )
    except Exception as exc:  # noqa: BLE001 - a source-malformed filing must not stop the scan
        records.append(
            {
                "filing_date": str(filing.filing_date),
                "insider": None,
                "n_purchases": None,
                "n_sales": None,
                "parse_error": str(exc)[:80],
            }
        )

insider_summary = pl.DataFrame(records)
insider_summary

# %% [markdown]
# 查看一份申报便可了解交易行的字段，包括证券、交易日期、股数、交易后剩余持仓、价格和交易代码。下面选取窗口内第一份报告出售交易的申报。


# %%
def first_filing_with_sales(filings):
    # 中文说明
    # 在 `filings` 中找到的第一份经解析后显示普通股出售交易的 Form 4。
    """The first filing in `filings` whose parsed Form 4 reports a common stock sale."""
    for candidate in filings:
        try:
            if len(candidate.obj().common_stock_sales) > 0:
                return candidate
        except Exception:  # noqa: BLE001 - malformed XML is skipped, not raised
            continue
    return None


sale_filing = first_filing_with_sales(recent_form4s)
if sale_filing is None:
    # 显示文字：最近 `{N_RECENT_FORM4}` 份 Form 4 均未披露出售交易。
    print(f"No sale reported in the {N_RECENT_FORM4} most recent Form 4 filings.")
    sales = None
else:
    form4 = sale_filing.obj()
    print(f"Insider: {form4.insider_name}")
    print(f"Filed: {sale_filing.filing_date}")
    print(f"Issuer: {form4.issuer.name}")
    sales = form4.common_stock_sales
sales

# %% [markdown]
# <a id="reading-the-transaction-code"></a>
#
# ### 如何解读交易代码
#
# `Code` 列是 SEC 对交易性质的分类，也是判断一份 Form 4 是否含有信号的关键。公开市场买入是内部人拿自己的钱作出的决定；股份授予、行使期权或代扣股份缴税则是薪酬机制的一部分，时间安排可能早在几个月前就已确定。
#
# | 代码 | 含义 |
# |------|-------------|
# | P | 在公开市场买入 |
# | S | 在公开市场卖出 |
# | A | 授予或奖励 |
# | M | 行使期权 |
# | G | 赠与 |
# | D | 向发行人处置证券 |
# | F | 扣留股份以缴税 |

# %% [markdown]
# ---
# <a id="part-5-form-13f-institutional-holdings"></a>
#
# ## 第 5 部分：Form 13F 机构持仓
#
# 持有超过一亿美元符合条件的美国股票的投资管理机构，必须按季通过 Form 13F 披露持仓。解读时有三项限制。首先，它仅报告多头，空头组合不可见。其次，范围仅限 SEC 指定的应申报证券，即美国上市股票及其交易所交易期权，不含境外上市证券、现金和大多数债务工具。最后，报告可在季末后长达四十五天才披露，列出的头寸可能已平仓。在这些限制内，它是了解大型机构持仓的唯一公开记录。
#
# 最容易误读的是期权。申报行有一个 `PutCall` 字段，股票行为空，期权行则为 `PUT` 或 `CALL`。期权行填列的是其对应标的资产的价值，并非实际持有的股票市值。若将两者相加，会得出一个并不存在的组合，所以从数据表计算任何指标前，应先看下面的分类计数。

# %%
manager = Company(MANAGER_TICKER)
thirteenf_filings = manager.get_filings(form="13F-HR")
latest_13f = thirteenf_filings.latest()
holdings = latest_13f.obj()

reported = pl.from_pandas(holdings.holdings).with_columns(
    pl.col("PutCall").cast(pl.Utf8).fill_null("").str.strip_chars().alias("put_call")
)

# 显示文字：`{manager.name}` 的 13F-HR 申报数：`{len(thirteenf_filings)}`
print(f"13F-HR filings for {manager.name}: {len(thirteenf_filings)}")
# 显示文字：报告期：`{holdings.report_period}`
print(f"Report period: {holdings.report_period}")
# 显示文字：申报价值：$`{holdings.total_value:,.0f}`
print(f"Reported value: ${holdings.total_value:,.0f}")
# 显示文字：申报头寸数：`{holdings.total_holdings}`
print(f"Positions reported: {holdings.total_holdings}")
# 显示文字：其中期权头寸数：`{(reported['put_call'] != '').sum()}`
print(f"Of which option positions: {(reported['put_call'] != '').sum()}")

# %% [markdown]
# <a id="portfolio-concentration"></a>
#
# ### 投资组合集中度
#
# 将每项头寸表示为申报股票市值的占比，就能看出最大几项持仓在组合中有多大分量，这是了解管理机构持仓首先要看的指标。计算前排除期权行，因此分母是所报股票持仓的市值。若机构还披露了期权，它便与整份申报的总值不同。持仓按发行人汇总，同一公司的两类股票只算一家。

# %%
concentration = (
    reported.filter(pl.col("put_call") == "")
    .group_by("Issuer")
    .agg(pl.col("Value").sum())
    .with_columns((pl.col("Value") / pl.col("Value").sum() * 100).alias("pct_portfolio"))
    .sort("pct_portfolio", descending=True)
    .head(N_TOP_HOLDINGS)
)
concentration

# %%
pct = concentration["pct_portfolio"].to_list()
issuers = [name.title() for name in concentration["Issuer"].to_list()]

# 最大的三项用琥珀色突出显示，其余用蓝色供比较。
bar_colors = [COLORS["amber"] if i < 3 else COLORS["blue"] for i in range(len(issuers))]

fig = go.Figure(
    go.Bar(
        x=pct,
        y=issuers,
        orientation="h",
        marker_color=bar_colors,
        text=[f"{p:.1f}%" for p in pct],
        textposition="outside",
        cliponaxis=False,  # 为最长柱外侧的标签留空间，避免裁切
    )
)
# 显示文字：占 13F 所报股票总市值的比例，已排除期权（%）
fig.update_layout(
    title=dict(
        text="A few issuers account for most of the reported stock value"
        f"<br><sup>{manager.name}, as reported for {holdings.report_period}; "
        f"{N_TOP_HOLDINGS} largest issuers, option positions excluded</sup>",
    ),
    xaxis_title="Share of reported 13F stock value, options excluded (%)",
    xaxis=dict(range=[0, max(pct) * 1.12]),  # 为柱外的数据标签留白
    yaxis_title="",
    yaxis=dict(autorange="reversed"),  # 最大持仓排在最上方
    margin=dict(l=160, r=40, t=70, b=55),  # 为较长的发行人名称留出空间
    height=430,
)
# 显示文字：水平条形图展示所申报的 13F 股票组合中持仓市值最高的十家发行人，以及各自持仓占该股票组合总市值的比例。持仓最大的一家排在最上方，前三家以琥珀色标出。前三根条形的长度之和超过其余七根的长度之和。
show_plotly_with_alt(
    fig,
    "Horizontal bar chart of the ten largest issuers in the reported 13F stock portfolio as a share of its total value, sorted with the largest at the top and the three biggest picked out in amber. The first three bars together take up more of the axis than the remaining seven.",
)

# %% [markdown]
# ---
# <a id="part-6-searching-the-whole-filing-index"></a>
#
# ## 第 6 部分：搜索全部申报索引
#
# 前面的查询从公司出发。`get_filings` 则直接查询索引，返回各申报人提交的指定类型表格，这是筛查新披露的起点。在日期末尾加冒号，表示「从该日期起」。

# %%
recent_10ks = get_filings(form="10-K")
window_start = date.today() - timedelta(days=RECENT_FILING_DAYS)
recent = get_filings(form="10-K", filing_date=f"{window_start}:")

# 显示文字：当前索引中的 10-K 申报：`{len(recent_10ks)}`
print(f"10-K filings in the current index: {len(recent_10ks)}")
# 显示文字：从 `{window_start}` 起的 10-K 申报：`{len(recent)}`
print(f"10-K filings since {window_start}: {len(recent)}")
for filing in recent.head(5):
    print(f"  {filing.filing_date} | {filing.company[:40]}")

# %% [markdown]
# ---
# <a id="part-7-the-filing-document-itself"></a>
#
# ## 第 7 部分：读取申报原文
#
# 解析后的对象背后是一组原始文档。本书后面的自然语言处理笔记本会使用其文本。每份申报提供四种访问方式：
#
# | 调用 | 返回内容 |
# |------|---------|
# | `filing.text()` | 纯文本格式的申报 |
# | `filing.html()` | HTML 格式的申报 |
# | `filing.open()` | 在浏览器中打开申报 |
# | `filing.attachments` | 附件、XBRL 实例与模式文件 |
#
# 一份 10-K 常有数十万字符，其中大部分是标准化措辞。因此 [`14_text_data_extraction`](14_text_data_extraction.ipynb) 会按名称提取特定章节。

# %%
text_content = latest_10k.text()
# 显示文字：申报文本字符数：`{len(text_content):,}`
print(f"Characters in the filing text: {len(text_content):,}")
print(text_content[:600])

# %%
for i, attachment in enumerate(latest_10k.attachments):
    if i >= 10:
        break
    print(f"{i + 1}. {attachment.document}")

# %% [markdown]
# ---
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. EDGAR 免费提供完整申报记录，并以 CIK 为键。以股票代码为键的数据流程在公司第一次改名时就可能失效；以 CIK 为键则能接续。
# 2. EdgarTools 返回解析好的对象，一次调用即可得到利润表、Form 4 交易表或 13F 持仓数据表，因此探索单家公司很快。若要批量处理多家公司的横截面数据，则适合使用 Frames API 或 SEC 批量归档。
# 3. 报表项目的显示标签由申报人选择，各公司未必一致。要跨公司比较，应以 XBRL 标记为键。
# 4. Form 4 的信息价值取决于交易代码。申报中的大量记录源于薪酬安排，只有部分代表内部人主动买卖。
# 5. 13F 披露应申报美国证券的多头头寸，最长滞后四十五天。空头和境外上市证券不在其中；交易所交易期权则按其对应标的资产价值列报，所以计算集中度时要与股票分开。解读时应明确，看到的是申报所披露的持仓，无法据此还原管理机构的实际全部持仓。
# 6. 两个日期均可取得，但在回测中，只有申报日能用作信息可知的时点。
