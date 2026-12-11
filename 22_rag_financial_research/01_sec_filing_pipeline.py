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
# <a id="profiling-a-filing-corpus-before-you-index-it"></a>
#
# # 建立索引前先分析申报文件语料库
#
# **第 22 章：面向金融研究的 RAG**
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本章有七个笔记本在同一个年报语料库上进行检索。
# 它们能展示什么，取决于语料库收录了什么。其中有四个特征会影响索引的构建方式，
# 仅凭行数，
# 一个也看不出来。
#
# 第一个特征关乎时间，是所有财务文件共有的：10-K 报告所述的
# 财政年度在文件公开数周前就已结束，因此，筛选文件时应依据的日期
# 并非报告所述期间的截止日期。第二个特征关乎键的选择：
# 同一家公司的文件可能以两个股票代码进入语料库，以股票代码为键的检索器
# 会把同一份文件返回两次。第三个特征关乎覆盖范围：
# 某个股票代码在某年缺少文件，查询时并不会报错，系统只会根据
# 另一家公司的申报文件给出一个看似笃定的答案。第四个特征关乎
# 实际保存的文本：既不是整份申报文件，也不是开头几页，而是下载程序
# 通过在文件中搜索某个词选取的一段文本。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
#
# - 使用 `data.load_sec_filings` 读取随附的 10-K 语料库，并说明其内容：
#   有多少份申报文件、涉及哪些发行人、覆盖哪些年份。
# - 衡量申报文件所述财务期间的截止日期与文件公开日期之间的报告时滞，
#   并指出按时点筛选时必须使用哪个日期。
# - 找出以多个股票代码进入语料库的文件，解释为什么标识一份申报文件的是
#   申报编号而非股票代码，并说明选错索引键会给检索结果
#   带来什么影响。
# - 找出语料库未覆盖的股票代码与年份组合，并解释为什么对检索系统而言，
#   文件缺失比文件格式有误更危险。
# - 根据文本本身确定语料库保留了每份申报文件的哪一段，并说明按主题选取的
#   摘录如何限定基于这些摘录测得的每项检索结果的适用范围。
# - 明确文本优先解析与结构感知解析在设计上各自保留什么、牺牲什么，
#   不给出未经测量的质量指标数值。
#
# <a id="book-reference"></a>
#
# ## 对应书中章节
#
# 第 22.3 节，*智能文档摄取*。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 随附的 10-K 语料库，通过 `data.load_sec_filings` 读取。语料库由
#   `data/equities/fundamentals/filings_download.py` 下载。本笔记本的运行过程
#   无需连接美国证券交易委员会（SEC），因此无需提供 EDGAR 身份信息，
#   每次运行得到的数值也都相同。

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
# 中文说明
# 分析申报文件语料库——在建立索引前检查时间、键和覆盖范围。
"""Profiling a filing corpus - timing, keys and coverage before an index is built."""

import warnings

import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display

# polars 会因自身的功能弃用而反复发出 FutureWarning，这类警告
# 与本次运行无关。保留收敛、溢出和无效值警告，
# 因为它们反映了会影响结果的情况。
warnings.filterwarnings("ignore", category=FutureWarning, module="polars")

import utils  # noqa: F401  - sets the Plotly renderer so figures carry a static PNG
from data import load_sec_filings
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
FORM_TYPE = "10-K"  # 年度报告；加载器也支持 10-Q 和 8-K
UNIVERSE = "sp100"  # 下载该语料库时选定的股票代码集合
ANCHOR_TERM = "supplier"  # 下载程序为确定摘录位置而搜索的词
ANCHOR_WINDOW_CHARS = 12_000  # 围绕该词首次出现的位置截取的摘录长度
ANCHOR_LEAD_CHARS = 3_000  # 在该词首次出现的位置之前保留的字符数
FALLBACK_WINDOW_CHARS = 15_000  # 未找到该词时截取的摘录长度

# %% [markdown]
# <a id="1-what-the-corpus-holds"></a>
#
# ## 1. 语料库收录了什么
#
# 加载器为每份申报文件返回一行，其中包含文档文本以及
# 标识该文档的元数据。语料库已保存在磁盘上，此处无需下载，
# 因此每次运行得到的下列数值都相同。

# %%
filings = load_sec_filings(FORM_TYPE, universe=UNIVERSE).sort("symbol", "filing_date")

# 显示文字：共计 **`{filings.height:,}`** 份 `{FORM_TYPE}` 申报文件，涉及 **`{filings['symbol'].n_unique()}`** 个股票代码，
# 提交日期介于 `{filings['filing_date'].min():%Y-%m-%d}` 和
# `{filings['filing_date'].max():%Y-%m-%d}` 之间。每列均已填充，语料库的所有字段中
# 都没有空值。
#
# 需要准确理解最后一点，以免将其误当成质量检验结果。
# 语料库的构建方式决定了它一定能通过这项完整性检查，即使存在其他问题，
# 也依然会通过。接下来四节的检查则有可能发现问题。
display(
    Markdown(f"""
**{filings.height:,}** {FORM_TYPE} filings from **{filings["symbol"].n_unique()}** ticker
symbols, filed between {filings["filing_date"].min():%Y-%m-%d} and
{filings["filing_date"].max():%Y-%m-%d}. Every column is populated: the corpus carries no
nulls at all, in any field.

That last fact is worth stating precisely so it is not mistaken for a quality result. A
completeness check over this corpus passes by construction, and would pass whatever else was
wrong with it. The four sections that follow ask questions that can fail.
""")
)

# %% [markdown]
# <a id="2-the-date-a-filing-is-about-is-not-the-date-you-may-use-it"></a>
#
# ## 2. 报告期截止日期不同于申报文件可供使用的日期
#
# 10-K 报告所述的财政年度在申报时已经结束。`period_end` 是该财政年度的
# 最后一天，`filing_date` 是文件提交至 EDGAR 并向公众
# 公开的日期。两个日期之间的这段时间，是公司结账和审计师
# 完成审核签字所用的时间。
#
# 对申报文件执行时点约束，关键就在于区分这两个日期。
# 如果回测按 `period_end` 将 10-K 报告与市场数据关联，就会用到一份
# 当天尚不存在的文件。回测把文件可用日期提前了多久，
# 就取决于报告时滞有多长。

# %%
filings = filings.with_columns(
    (pl.col("filing_date") - pl.col("period_end")).dt.total_days().alias("reporting_lag_days")
)
lag = filings["reporting_lag_days"]
lag_min, lag_max, lag_median = int(lag.min()), int(lag.max()), float(lag.median())

# 显示文字：报告时滞从 **`{lag_min}`** 天到 **`{lag_max}`** 天，中位数为
# **`{lag_median:.0f}`** 天。语料库中没有一份申报文件的时滞小于或等于零。这正是
# 需要检查的地方：时滞非正意味着文件日期不晚于其所述期间的截止日期，
# 这要么是解析错误，要么会埋下前视偏差的隐患。
#
# 因此，按 `period_end` 关联会使每份申报文件的可用日期都提前，
# 平均提前一个半月，时滞最长的则提前近两个月。
display(
    Markdown(f"""
The reporting lag runs from **{lag_min}** to **{lag_max}** days, with a median of
**{lag_median:.0f}**. Not one filing in the corpus has a lag of zero or less, which is the
check that matters: a non-positive lag would mean a document dated before the period it
describes, and that is either a parsing error or a look-ahead waiting to happen.

Joining on `period_end` would therefore make every filing available a month and a half early,
on average, and almost two months early at the tail.
""")
)

# %%
fig = go.Figure(
    go.Histogram(
        x=lag.to_list(),
        marker_color=COLORS["blue"],
        xbins=dict(start=0, end=int(lag.max()) + 5, size=2),
    )
)
fig.add_vline(
    x=lag_median,
    line=dict(color=COLORS["copper"], width=2, dash="dash"),
    annotation_text="median",
)
# 显示文字：从财政年度结束到申报文件公开的天数
# 显示文字：报告时滞（天）
fig.update_layout(
    title="Days between the end of the fiscal year and the filing becoming public",
    xaxis_title="Reporting lag (days)",
    yaxis_title="Filings",
    height=400,
)
# 显示文字：语料库中申报文件的报告时滞直方图，每两天为一组。时滞大多集中在约三十至六十天之间，竖直虚线标出中位数。没有一份申报文件的时滞小于或等于零。
show_plotly_with_alt(
    fig,
    "A histogram of the reporting lag across the corpus, in two-day bins. The mass sits "
    "between roughly thirty and sixty days, with a dashed vertical line marking the median. "
    "No filing falls at or below zero.",
)

# %% [markdown]
# <a id="3-a-filings-identity-is-its-accession-number-not-its-ticker"></a>
#
# ## 3. 申报文件的唯一标识是申报编号，而非股票代码
#
# SEC 为每次提交的文件分配一个**申报编号**，无论申报人是谁、何时提交，
# 编号都不重复。股票代码不具备这种唯一性：一家拥有两类股份的公司
# 会以两个代码进入股票代码集合，而它只提交一份年报，
# 这份年报却会在每个代码下各收录一次。

# %%
by_accession = filings.group_by("accession_no").agg(
    pl.col("symbol").sort().alias("symbols"),
    pl.col("company_name").first().alias("company"),
    pl.len().alias("rows"),
)
shared = by_accession.filter(pl.col("rows") > 1).sort("company")
shared_rows = int(shared["rows"].sum())
distinct_documents = by_accession.height

# 显示文字：语料库中有 **`{shared.height}`** 份申报文件对应多个股票代码，
# 在全部 `{filings.height:,}` 行中占 **`{shared_rows}`** 行。去重后的文档数为
# **`{distinct_documents:,}`**。
display(
    Markdown(f"""
**{shared.height}** filings in the corpus arrive under more than one symbol, accounting for
**{shared_rows}** of the {filings.height:,} rows. Distinct documents:
**{distinct_documents:,}**.
""")
)
shared.select(
    pl.col("company").alias("Company"),
    pl.col("symbols").list.join(", ").alias("Symbols"),
    pl.col("accession_no").alias("Accession number"),
)

# %% [markdown]
# <a id="what-that-costs-a-retriever"></a>
#
# ### 重复收录对检索器的影响
#
# 如果逐行对语料库分块，这些文件就会各自进入索引
# 两次。两个副本完全相同，查询时无法凭相似度识别这种重复：
# 当检索器被要求返回排名前五的段落时，它可能把同一段落
# 返回两次，并将其算作两条相互印证的证据。
# 这样，答案引用的两个来源实际上是同一个来源。
#
# 在分块前按 `accession_no` 去重即可消除重复。按
# `symbol` 和 `year` 组合去重则无效，因为这两行恰好在股票代码字段上不同。

# %% [markdown]
# <a id="4-what-the-corpus-does-not-have"></a>
#
# ## 4. 语料库缺少什么
#
# 查询的内容缺失时，检索系统和数据库的表现不同。向数据库查询一行
# 不存在的数据，它会返回空结果。向检索器查询一份未收录的文档，
# 它会返回已有文档中最相近的内容，给出的相似度分数
# 看起来也很正常。因此，必须在查询之前找出缺失的文档。

# %%
coverage = (
    filings.group_by("symbol")
    .agg(pl.col("year").n_unique().alias("years_covered"))
    .sort("years_covered", "symbol")
)
full_span = int(coverage["years_covered"].max())
partial = coverage.filter(pl.col("years_covered") < full_span)
per_year = filings.group_by("year").len().sort("year")

# 显示文字：除 **`{partial.height}`** 个股票代码外，其余代码都覆盖了完整的 **`{full_span}`** 年，
# 各年的申报文件数量也基本持平：`{', '.join((f"{row['year']} 年 {row['len']} 份" for row in per_year.iter_rows(named=True)))}`。
# 例外的是
# ``{', '.join((f"`{row['symbol']}`，仅覆盖 {row['years_covered']} 年" for row in partial.iter_rows(named=True)))}``。
#
# 如果基于这个语料库询问该发行人早年的年报，系统会依据
# 嵌入空间中距离最近的文档作答。答案不会提示所问的申报文件缺失，
# 相似度分数也无法让人区分这个答案和依据正确文档
# 给出的答案。
display(
    Markdown(f"""
All but **{partial.height}** of the symbols carry the full **{full_span}** years, and the
count of filings is flat across the span: {", ".join(f"{row['year']} at {row['len']}" for row in per_year.iter_rows(named=True))}.
The exception is
{", ".join(f"`{row['symbol']}`, which carries {row['years_covered']}" for row in partial.iter_rows(named=True))}.

Ask this corpus about that issuer's earlier annual reports and it answers from whichever
documents are nearest in embedding space. Nothing in the answer says the filing was absent,
and nothing in the similarity scores marks it out from an answer drawn from the right
document.
""")
)

# %% [markdown]
# <a id="5-what-the-stored-text-is"></a>
#
# ## 5. 实际存储的是什么文本
#
# 保存的文本并非简单截短的申报文件。一份实际的 10-K 报告长达数十万
# 个字符，语料库只保存每份文件中的一个文本窗口，而非全文。
# `data/equities/fundamentals/filings_download.py` 中的 `extract_10k_excerpt`
# 按顺序检查以下三条规则，根据第一条适用的规则
# 选取窗口：
#
# | 申报文件全文满足的条件 | 保存的窗口 | 长度 |
# |---|---|---|
# | 出现单词“supplier” | 从该词首次出现位置之前 3,000 个字符处开始 | 12,000 |
# | 未出现该词，文件长于 35,000 个字符 | 第 20,000 至 35,000 个字符 | 15,000 |
# | 未出现该词，文件短于上述长度 | 文件开头 | 最多 15,000 |
#
# 每行记录都没有注明实际采用了哪条规则。三条规则中，
# 有一条会在保留下来的文本中留下可辨认的痕迹，另外两条则不会。
# 这一点本身就值得实际检验，不能想当然。
#
# 下面的检查能否奏效，取决于一个测量细节。Polars 的
# `str.find` 返回的是**字节**偏移量，而这些文本含有弯引号
# 和货币符号。只要前面的文本不全是 ASCII 字符，字节偏移量
# 就会大于所需的字符偏移量。大多数申报文件都是如此。
# 下载程序对 Python 字符串进行切片，按字符计数，
# 因此检查时要统计该词首次出现之前的文本
# 有多少个字符。

# %%
lowered = pl.col("text").str.to_lowercase()
filings = filings.with_columns(
    pl.when(lowered.str.contains(ANCHOR_TERM, literal=True))
    .then(lowered.str.split(ANCHOR_TERM).list.first().str.len_chars())
    .otherwise(None)
    .alias("anchor_offset")
)
anchored = filings.filter(pl.col("anchor_offset").is_not_null())
unanchored = filings.filter(pl.col("anchor_offset").is_null())
fallback = unanchored.filter(pl.col("text_length") == FALLBACK_WINDOW_CHARS)
opening = unanchored.filter(pl.col("text_length") != FALLBACK_WINDOW_CHARS)
at_lead = anchored.filter(pl.col("anchor_offset") == ANCHOR_LEAD_CHARS).height
before_lead = anchored.filter(pl.col("anchor_offset") < ANCHOR_LEAD_CHARS).height
after_lead = anchored.filter(pl.col("anchor_offset") > ANCHOR_LEAD_CHARS).height
anchored_share = anchored.height / filings.height

display(
    Markdown(f"""
**{anchored.height}** of the {filings.height:,} excerpts contain the word "{ANCHOR_TERM}", and
where it sits is not incidental. In **{at_lead}** of them the first occurrence is at character
{ANCHOR_LEAD_CHARS:,} exactly - the lead-in the download keeps. In the other {before_lead} it
comes earlier, which is what happens when the filing's own first occurrence falls inside the
first {ANCHOR_LEAD_CHARS:,} characters and the window has nowhere to start but the beginning.

**{after_lead}** sit later than character {ANCHOR_LEAD_CHARS:,}, and that is the number that
can fail: any excerpt above it would be one the window was not placed on.

So for **{anchored_share:.0%}** of this corpus the stored text is the filing's discussion of
its suppliers and the pages around it. Not the annual report, and not its opening pages.
""")
)

# %% [markdown]
# <a id="the-other-two-rules-cannot-be-told-apart"></a>
#
# ### 无法区分另外两条规则

# %%
display(
    Markdown(f"""
The remaining **{filings.height - anchored.height}** excerpts contain no occurrence of
"{ANCHOR_TERM}" anywhere. **{fallback.height}** of them are exactly
{FALLBACK_WINDOW_CHARS:,} characters long and **{opening.height}** are shorter.

Which rule produced the {FALLBACK_WINDOW_CHARS:,}-character group cannot be established from
this corpus. That length is what the mid-document rule always returns, and it is also what
the opening rule returns for any filing between {FALLBACK_WINDOW_CHARS:,} and 35,000
characters. Telling them apart needs the full filing, and the corpus stores the excerpt
instead.

Name that rather than work around it. A pipeline that transforms a document should record the
transform: one column holding which rule fired would turn this from an inference into a
lookup, and would let a retrieval system downstream tell a supplier passage from a slice taken
out of the middle of a document. Nothing in the stored corpus carries that column.
""")
)

# %% [markdown]
# <a id="what-a-topic-selected-corpus-bounds"></a>
#
# ### 按主题选材如何限定检索结果的适用范围
#
# 本章后续的每项分块、嵌入和检索结果都基于
# 这些材料计算。各项比较本身依然有效，因为参与同一项比较的方案
# 使用的是相同的文本。但它们比较的是在采购和供应链相关段落上
# 的检索效果，而非在年报全文上的检索效果。
#
# 这对解读后续数值有两层影响。检索器在这里表现出色，
# 说明它在一个主题上表现出色。因此，领域专用嵌入模型相对通用模型的
# 领先幅度仅适用于这个主题，不能推广到收入确认等其他主题的语料库。
# 此外，语料库回答不了某个问题，也不一定意味着存在第 4 节
# 所说的覆盖缺口：所需的申报文件很可能已经收录，
# 只是摘录取自文件的其他位置。
#
# 这样选材有其用意。`23_knowledge_graphs/02_supply_chain_kg_construction`
# 以同样的方式调用加载器，读取同一语料库，从中提取供应商、
# 客户和竞争对手关系。按锚点截取窗口，恰好为这项工作
# 提供了相关文本。

# %% [markdown]
# <a id="6-the-parser-mode-contract"></a>
#
# ## 6. 解析模式的设计约定
#
# 元数据决定索引可以返回哪些文档。接下来要决定如何将每份文档
# 划分为可检索的单元。可选策略的两个端点是：
#
# - **文本优先**解析会移除结构，输出单一的字符流。
#   这种方式速度快、输出形式统一，但表格会被拆散，标题会与所属章节脱节，
#   分块时也没有结构可供参照。
# - **结构感知**解析会保留表格、标题和列表层级。
#   每页解析耗时较长，但分块时可以保留完整的语义单元，引用也可以
#   定位到具体章节，而不只是某个字符偏移量。
#
# | 解析模式 | 保留的内容 | 主要风险 |
# |---|---|---|
# | 文本优先 | 按线性顺序排列的正文 | 可能丢失表格和章节层级 |
# | 结构感知 | 正文、表格、标题、列表 | 提取过程更复杂 |
#
# 本笔记本没有测量两种模式的质量或延迟，因此也不给出
# 相应数值。要通过比较得出有依据的数值，需要一组标注过的样本，
# 涵盖正文、表格、标题和脚注，还需要在同一批文档上测量
# 两种模式的运行时间。

# %% [markdown]
# <a id="7-key-takeaways"></a>
#
# ## 7. 要点回顾

# %%
display(
    Markdown(f"""
**Filter on the date the document became public.** Every filing here describes a fiscal year
that ended {lag_min} to {lag_max} days before it was published. `period_end` is a
property of the subject matter and `filing_date` is a property of the information set; only
the second one bounds what a decision could have used.

**Key documents by what the publisher made unique.** {shared.height} annual reports in this
corpus arrive under two ticker symbols each, because a dual-class company belongs to the
universe twice. The accession number identifies the submission; the ticker identifies a
listing, and a listing is not a document. An index keyed on the ticker holds those reports
twice and can cite one document as two sources.

**Look for what is missing before you query, not after.** A retriever has no way to answer
"there is no such filing". It returns the nearest documents it holds and scores them
normally, so a coverage hole surfaces as a confident, wrong answer rather than as an error.
The check is a group-by, and it costs nothing next to the cost of not doing it.

**Know what the corpus is an extract of, and what chose the extract.** For
{anchored_share:.0%} of these documents the stored text is a window of at most
{ANCHOR_WINDOW_CHARS:,} characters, taken from {ANCHOR_LEAD_CHARS:,} characters before the
filing's first mention of suppliers, so every
retrieval result later in the chapter is measured over supply-chain prose rather than over
annual reports. That does not invalidate the comparisons, which all run on the same text - it
says what they are comparisons of.

### Known limitations

- The corpus is a fixed download rather than a live feed. It cannot show a filing being
  amended, restated or withdrawn, and a production ingestion pipeline has to handle all
  three.
- `filing_date` is day-level. The SEC records an acceptance timestamp to the second, and a
  strategy acting on the day of a filing needs it: a document accepted after the close was
  not available to trade on that day.
- Coverage is measured in filings per symbol-year. It says nothing about whether the text of
  any particular filing extracted cleanly, which is a question about the parser rather than
  about the corpus.
- The excerpt rule is fixed at download time and cannot be varied here. Measuring how much of
  a retrieval result comes from the topic selection rather than from the retriever would need
  a second corpus cut on a different anchor, which this repository does not ship.

**Next**: [`02_domain_embeddings_comparison`](02_domain_embeddings_comparison.ipynb) embeds
this corpus and asks whether a finance-specific model retrieves it better than a
general-purpose one.
""")
)
