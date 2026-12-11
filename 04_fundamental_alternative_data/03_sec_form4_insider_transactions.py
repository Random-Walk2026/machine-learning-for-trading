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
# <a id="sec-form-4-insider-transaction-analysis"></a>
#
# # SEC Form 4：内部人交易分析
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应小节**：第 4.1 节（构建符合历史时点的数据流程）
#
# <a id="purpose"></a>
#
# ## 目的
#
# 公司高管、董事或持股达百分之十的股东交易本公司股票时，须在交易后两个工作日内提交 Form 4。由于期限很短，申报抵达时信息往往仍具时效性，这也正是值得解析它的原因。上一本笔记本通过现成的解析库读取 Form 4。本篇从 SEC 发布的原始 XML 入手：内部人活动特征是否可信，取决于数据读取过程，而许多失误就发生在解析环节。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 学完本笔记本，你将能够：
#
# - 阅读 Form 4 的 XML 文档，找出记录发行人、申报内部人和每笔交易的元素。
# - 按每笔交易提取一行，包含代码、日期、股数、价格和方向，使每个字段始终对应其所属交易。
# - 用原文件所含的交易核对提取行，并解释每一笔未保留交易的去向。
# - 根据交易代码，区分主动买卖与占交易量大头的薪酬相关事件。
# - 按内部人汇总有成交价的交易金额，明确排除缺少价格的记录。
#
# <a id="prerequisites"></a>
#
# ## 先修知识
#
# 本笔记本读取由以下程序下载的 Form 4 申报：
# ```bash
# uv run python data/equities/positioning/form4_download.py --ticker TSLA --count 20
# ```
#
# <a id="cross-references"></a>
#
# ## 相关资料
#
# - **下载脚本**：`data/equities/positioning/form4_download.py`
# - **相关示例**：[`02_sec_filing_explorer`](02_sec_filing_explorer.ipynb)（用 edgartools 交互式探索）

# %%
# 中文说明
# SEC Form 4 内部人交易分析：解析并研究内部人提交的交易申报。
"""SEC Form 4: Insider Transaction Analysis - parse and analyze insider trading filings."""

import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from utils import DATA_DIR
from utils.style import (  # 导入 utils.style 即可启用 ml4t 的 Plotly 模板
    COLORS,
    show_plotly_with_alt,
)

# %% tags=["parameters"]
# 每个股票代码对应一个子目录，由 data/equities/positioning/form4_download.py 写入。
FORM4_DIR = DATA_DIR / "equities" / "positioning" / "form4"

# %% [markdown]
# ---
# <a id="part-1-what-is-on-disk"></a>
#
# ## 第 1 部分：查看本地文件
#
# 下载脚本为每份申报写入一个 XML 文件，放在以发行人股票代码命名的目录下。值得先用两行代码看一下文件数和大小。Form 4 虽是小文件，但只有几百字节的文件通常是错误页面。

# %%
if not FORM4_DIR.exists() or not any(FORM4_DIR.iterdir()):
    raise FileNotFoundError(
        f"No Form 4 filings under {FORM4_DIR}. "
        "Run: uv run python data/equities/positioning/form4_download.py --ticker TSLA --count 20"
    )

tickers = sorted(d.name for d in FORM4_DIR.iterdir() if d.is_dir())
downloaded = sorted(f for t in tickers for f in (FORM4_DIR / t).rglob("*.xml"))

for ticker in tickers:
    files = list((FORM4_DIR / ticker).rglob("*.xml"))
    if not files:
        # 下载器会先创建目录，再发送请求。如果目录为空，说明没有查到申报，或下载失败。此时应明确报告，避免从空列表中读取文件大小。
        # 显示文字：`{ticker.upper()}`：未下载到申报文件
        print(f"{ticker.upper()}: no filings downloaded")
        continue
    sizes = sorted(f.stat().st_size / 1024 for f in files)
    # 显示文字：`{ticker.upper()}`：共 `{len(files)}` 份申报，每份 `{sizes[0]:.1f}` 至 `{sizes[-1]:.1f}` KB
    print(f"{ticker.upper()}: {len(files)} filings, {sizes[0]:.1f}-{sizes[-1]:.1f} KB each")

if not downloaded:
    raise FileNotFoundError(
        f"Ticker directories exist under {FORM4_DIR} but hold no XML filings. "
        "Re-run data/equities/positioning/form4_download.py."
    )

# %% [markdown]
# ---
# <a id="part-2-reading-the-xml"></a>
#
# ## 第 2 部分：读取 XML
#
# 每份申报用 `<nonDerivativeTable>` 记录普通股交易，用 `<derivativeTable>` 记录期权及其他衍生品交易，每张表中的每笔交易各占一个交易块。这些交易块正是应使用 XML 解析器的原因。在文档文本上使用正则表达式时，由于无法识别交易块的结束位置，可能把一笔交易的代码与下一笔交易的价格配在一起，还可能跨过普通股与期权之间的边界。沿 XML 树遍历，就能让每个字段都对应其所属交易。
#
# <a id="the-elements-this-notebook-reads"></a>
#
# ### 本笔记本读取的元素
#
# | 元素 | 含义 |
# |---------|-------------|
# | `<issuerName>` | 所交易股票的发行公司 |
# | `<reportingOwner>` | 提交这份申报的每位内部人各占一个块 |
# | `<rptOwnerName>` | 内部人姓名 |
# | `<officerTitle>` | 内部人担任的职务，如有 |
# | `<nonDerivativeTransaction>` | 一笔普通股交易 |
# | `<transactionCode>` | 交易类型 |
# | `<transactionShares>` | 股数 |
# | `<transactionPricePerShare>` | 每股价格，部分交易类型没有这一字段 |
# | `<transactionAcquiredDisposedCode>` | A 表示取得，D 表示处置 |
#
# 下文单独读取衍生品交易，仅统计笔数，以便将保留的交易行数连同排除的交易笔数一起，与原文件中的交易总数核对。


# %%
def find_text(element: ET.Element, path: str) -> str | None:
    # 中文说明
    # 取 `element` 下 `path` 对应的文本并去除首尾空白。若元素缺失或内容为空则返回 None。
    """Return the stripped text at `path` below `element`, or None if absent or empty."""
    found = element.find(path)
    if found is None or found.text is None:
        return None
    return found.text.strip() or None


# %% [markdown]
# <a id="one-filing-one-function"></a>
#
# ### 用一个函数解析一份申报
#
# 多名内部人可以联名提交 Form 4。此时文档含有多个 `<reportingOwner>` 块，并代表所有申报人报告交易。若只取文档里找到的第一个姓名，便会把共同申报的交易全部挂在排在首位的人名下。因此要收集完整的申报人列表，并在每个交易行记录申报人数。
#
# 函数有意排除两类交易：属于不同工具的衍生品交易，以及缺失代码、日期或股数、因而无法解读的交易块。两类排除项均单独计数，以便在第 3 部分核对。


# %%
def parse_form4(file_path: Path) -> dict:
    # 中文说明
    # 对一份申报返回表头信息、普通股交易以及排除项。
    """Return the header, the common-stock trades, and what was left out, for one filing."""
    root = ET.parse(file_path).getroot()

    owners = [find_text(block, ".//rptOwnerName") for block in root.findall(".//reportingOwner")]
    owners = [name for name in owners if name]
    header = {
        "issuer": find_text(root, ".//issuerName"),
        "owner": "; ".join(owners) if owners else None,
        "n_owners": len(owners),
        "title": find_text(root, ".//officerTitle"),
    }

    trades, incomplete = [], 0
    for tx in root.findall(".//nonDerivativeTransaction"):
        code = find_text(tx, "transactionCoding/transactionCode")
        traded_on = find_text(tx, "transactionDate/value")
        shares = find_text(tx, "transactionAmounts/transactionShares/value")
        price = find_text(tx, "transactionAmounts/transactionPricePerShare/value")
        direction = find_text(tx, "transactionAmounts/transactionAcquiredDisposedCode/value")

        if not (code and traded_on and shares):
            incomplete += 1
            continue
        try:
            trades.append(
                {
                    "code": code,
                    "timestamp": datetime.strptime(traded_on, "%Y-%m-%d").date(),
                    "shares": float(shares),
                    # 股份授予、赠与和向发行人处置证券这三类交易在申报时均不附价格。用 None 表示缺失价格，可确保这些记录自动排除在所有美元金额汇总之外。若填入零，股数与价格相乘后便会得到零，这些记录也就会以零金额悄然计入汇总。
                    "price": float(price) if price else None,
                    "direction": direction,
                }
            )
        except ValueError:
            incomplete += 1

    return {
        "header": header,
        "trades": trades,
        "n_derivative": len(root.findall(".//derivativeTransaction")),
        "n_incomplete": incomplete,
    }


# %% [markdown]
# 先在一份申报上试跑，是检查元素路径是否正确的低成本方法。路径写错时返回 `None` 而不会抛出异常，因此什么都读不到的解析器，很容易被误认为只是读到了一份空申报。

# %%
sample = parse_form4(downloaded[0])
print(f"Issuer: {sample['header']['issuer']}")
# 显示文字：申报人：`{sample['header']['owner']}`（`{sample['header']['n_owners']}`）
print(f"Reporting owners: {sample['header']['owner']} ({sample['header']['n_owners']})")
print(f"Title: {sample['header']['title']}")
# 显示文字：普通股交易：`{len(sample['trades'])}`
print(f"Common-stock trades: {len(sample['trades'])}")
# 显示文字：同份申报中的衍生品交易：`{sample['n_derivative']}`
print(f"Derivative transactions in the same filing: {sample['n_derivative']}")
if sample["trades"]:
    # 显示文字：首笔交易：`{sample['trades'][0]}`
    print(f"First trade: {sample['trades'][0]}")

# %% [markdown]
# <a id="what-the-transaction-codes-mean"></a>
#
# ### 各交易代码的含义
#
# 交易代码决定一行记录是否含有可用于判断内部人看法的信息。公开市场买入或卖出是内部人用自己的钱作出的决定。授予、期权行权、扣留股份以缴税或赠与，都是薪酬机制按数月前定下的日程执行的事项，无法据此判断内部人认为股票值多少钱。
#
# | 代码 | 含义 |
# |------|-------------|
# | P | 在公开市场买入 |
# | S | 在公开市场卖出 |
# | A | 授予或奖励 |
# | M | 行使衍生证券权利 |
# | X | 行使价内期权 |
# | G | 赠与 |
# | D | 向发行人处置证券 |
# | F | 扣留股份以缴税 |
# | C | 转换衍生证券 |
# | I | 酌情交易 |

# %%
CODE_MAP = {
    "P": "Purchase",
    "S": "Sale",
    "A": "Grant",
    "D": "Disposition to issuer",
    "M": "Derivative exercise",
    "C": "Conversion",
    "F": "Tax withholding",
    "I": "Discretionary",
    "X": "Option exercise",
    "G": "Gift",
}
# 只有这两种代码表示按市场价格自主买卖。
DECISION_CODES = ["P", "S"]

# %% [markdown]
# ---
# <a id="part-3-every-filing-and-an-account-of-every-trade"></a>
#
# ## 第 3 部分：解析全部申报并核对每笔交易
#
# 解析整批文件后，每笔普通股交易对应一行。比总行数更重要的是能解释这个数字的来由。如果解析器无声地漏掉十分之一的输入，结果看似完整，实际上已经缺行。

# %%
rows, per_file = [], []
for file_path in downloaded:
    parsed = parse_form4(file_path)
    for trade in parsed["trades"]:
        rows.append({**trade, **parsed["header"]})
    per_file.append(
        {
            "file": file_path.name,
            "n_owners": parsed["header"]["n_owners"],
            "n_trades": len(parsed["trades"]),
            "n_derivative": parsed["n_derivative"],
            "n_incomplete": parsed["n_incomplete"],
        }
    )

# 明确声明每一列的类型。Polars 会根据最先读到的几行推断数据类型。如果开头几份申报全是赠与，它会把 `price` 推断为 null，随后遇到首笔有价格的交易就会报错。这种错误取决于下载了哪些文件，并非数据本身损坏。
TRADE_SCHEMA = {
    "code": pl.Utf8,
    "timestamp": pl.Date,
    "shares": pl.Float64,
    "price": pl.Float64,
    "direction": pl.Utf8,
    "issuer": pl.Utf8,
    "owner": pl.Utf8,
    "n_owners": pl.Int64,
    "title": pl.Utf8,
}

df = pl.DataFrame(rows, schema=TRADE_SCHEMA).with_columns(
    pl.col("code").replace_strict(CODE_MAP, default="Unknown").alias("transaction_type")
)
accounting = pl.DataFrame(per_file)
# 显示文字：已解析申报数：`{len(per_file)}`
print(f"Filings parsed: {len(per_file)}")
# 显示文字：已提取普通股交易数：`{len(df)}`
print(f"Common-stock trades extracted: {len(df)}")

# %% [markdown]
# <a id="reconciling-against-the-raw-files"></a>
#
# ### 与原始文件核对
#
# 检验解析器完整性时，应独立于解析器进行。直接统计文件文本中的起始标签，不调用上文代码，不依赖元素路径、数据结构或跳过了哪些块。因此两边计数一致才构成独立证据。原文件中的每笔交易都应恰好归入三类之一：已提取、因属于衍生品而排除，或因字段不全而排除。

# %%
raw_text = [f.read_text(errors="replace") for f in downloaded]
raw_common = sum(text.count("<nonDerivativeTransaction>") for text in raw_text)
raw_derivative = sum(text.count("<derivativeTransaction>") for text in raw_text)

extracted = len(df)
excluded_derivative = int(accounting["n_derivative"].sum())
excluded_incomplete = int(accounting["n_incomplete"].sum())

# 显示文字：原始 XML 中的交易块：`{raw_common + raw_derivative}`
print(f"Transaction blocks in the raw XML: {raw_common + raw_derivative}")
# 显示文字：其中普通股：`{raw_common}`
print(f"  common stock: {raw_common}")
print(f"  derivative:   {raw_derivative}")
# 显示文字：已提取行数：`{extracted}`
print(f"Rows extracted: {extracted}")
# 显示文字：因属于衍生品而排除：`{excluded_derivative}`
print(f"Excluded as derivative: {excluded_derivative}")
# 显示文字：因字段不全而排除：`{excluded_incomplete}`
print(f"Excluded as incomplete: {excluded_incomplete}")
assert extracted + excluded_incomplete == raw_common, "common-stock blocks are unaccounted for"
assert excluded_derivative == raw_derivative, "derivative blocks are unaccounted for"

# %% [markdown]
# <a id="the-panel"></a>
#
# ### 交易面板
#
# 计算指标前，先直接查看面板：覆盖哪些发行人、涉及哪些内部人、交易日期范围如何，以及是否有多人共同申报的文件。

# %%
print(f"Issuers: {df['issuer'].unique().to_list()}")
print(f"Insiders: {df['owner'].n_unique()}")
# 显示文字：交易日期：从 `{df['timestamp'].min()}` 至 `{df['timestamp'].max()}`
print(f"Trade dates: {df['timestamp'].min()} to {df['timestamp'].max()}")
# 显示文字：有多名共同申报人的文件数：`{int((accounting['n_owners'] > 1).sum())}`
print(f"Filings with more than one reporting owner: {int((accounting['n_owners'] > 1).sum())}")
df.head(10)

# %% [markdown]
# <a id="frequency-against-volume"></a>
#
# ### 交易频次与交易股数
#
# 统计交易笔数和加总交易股数回答的是不同的问题。下方两图给出的结果不同，因为按股数计，内部人交易中的大部分股数都不涉及主动买卖决策。两图都按交易股数排列类别，以便逐行横向比较：涉及股数最多的交易代码并非出现最频繁的代码。若只凭笔数或股数构造特征，单看该指标造成的误判就会带入特征。

# %%
summary = (
    df.group_by("transaction_type")
    .agg(pl.len().alias("n_trades"), pl.col("shares").sum().alias("total_shares"))
    .sort("total_shares", descending=True)
)
summary

# %%
types = summary["transaction_type"].to_list()
# 涉及股数最多的类别以琥珀色突出，其余为石板灰。两图可以按位置和颜色对照。
bar_colors = [COLORS["amber"] if i == 0 else COLORS["slate"] for i in range(len(types))]

fig = make_subplots(
    rows=1,
    cols=2,
    shared_yaxes=True,
    subplot_titles=("Trades reported", "Shares traded"),
    horizontal_spacing=0.08,
)
fig.add_trace(
    go.Bar(y=types, x=summary["n_trades"], orientation="h", marker_color=bar_colors),
    row=1,
    col=1,
)
fig.add_trace(
    go.Bar(y=types, x=summary["total_shares"], orientation="h", marker_color=bar_colors),
    row=1,
    col=2,
)
fig.update_yaxes(autorange="reversed")
# 显示文字：交易笔数
fig.update_xaxes(title_text="Trades", row=1, col=1)
fig.update_xaxes(title_text="Shares", row=1, col=2)
# 显示文字：出现最频繁的交易代码与涉及股数最多的代码并不相同
fig.update_layout(
    title="The most frequent transaction code is not the one that moves the most stock",
    showlegend=False,
    height=340,
)
# 显示文字：两幅水平柱状图共用按交易股数排序的类别轴。左图统计交易笔数，右图统计股数。右图排名第一的类别在左图靠后。
show_plotly_with_alt(
    fig,
    "Two horizontal bar panels sharing a category axis of transaction types, ordered by share volume. The left panel counts trades and the right counts shares, and the type leading the right panel is far down the left one.",
)

# %% [markdown]
# ---
# <a id="part-4-who-traded-and-for-how-much"></a>
#
# ## 第 4 部分：谁进行了交易，金额是多少？
#
# 只保留表示主动决策的两种代码，按内部人汇总，即可观察按美元金额衡量的交易分布。金额计算需要价格，但 Form 4 并不总会给出。赠与没有价格，向发行人处置证券的价格也可能另行披露。这里要避免的错误就是用股数乘以缺失价格，所以无价格的交易另列计数，不纳入金额汇总。

# %%
priced = pl.col("price").is_not_null()
by_insider = (
    df.filter(pl.col("code").is_in(DECISION_CODES))
    .group_by(["owner", "transaction_type"])
    .agg(
        pl.len().alias("trades"),
        pl.col("shares").sum().alias("total_shares"),
        pl.when(priced)
        .then(pl.col("shares") * pl.col("price"))
        .otherwise(0.0)
        .sum()
        .alias("value"),
        (~priced).sum().alias("unpriced_trades"),
        pl.when(~priced).then(pl.col("shares")).otherwise(0.0).sum().alias("unpriced_shares"),
    )
    .sort("value", descending=True)
)
by_insider

# %% [markdown]
# 按内部人和买卖方向各绘一根柱，就能看出为何要分人汇总。内部人常通过多笔小额卖出来兑现股权薪酬，卖出分散在多人之间；买入较少，一旦发生，往往集中于一个人的一次决定。若只将两个方向的笔数相抵而不考虑金额，就可能误判为买卖均衡。

# %%
labels = [f"{o} ({t})" for o, t in zip(by_insider["owner"], by_insider["transaction_type"])]
value_colors = [
    COLORS["amber"] if t == "Purchase" else COLORS["slate"] for t in by_insider["transaction_type"]
]

fig = go.Figure(
    go.Bar(
        y=labels,
        x=by_insider["value"] / 1e6,
        orientation="h",
        marker_color=value_colors,
    )
)
fig.update_yaxes(autorange="reversed")
# 显示文字：内部人买入集中在少数人，而卖出分散在多名申报人之间
# 显示文字：已披露价格的公开市场交易金额（百万美元）
fig.update_layout(
    title="Insider buying concentrates where selling is spread across many reporters",
    xaxis_title="Value of priced open-market trades (USD millions)",
    height=360,
    margin=dict(l=210),
)
# 显示文字：水平柱状图按内部人和买卖方向绘出有价格的公开市场交易金额。琥珀色为买入，石板灰为卖出。一根买入柱比全部卖出柱的合计还长。
show_plotly_with_alt(
    fig,
    "Horizontal bar chart of the value of priced open-market trades for each insider and direction, with purchases in amber and sales in slate. A single purchase bar is longer than all the sale bars together.",
)

# %% [markdown]
# ---
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. Form 4 使用规模较小、结构稳定的 XML 模式。交易块将同一笔交易的代码、日期、股数和价格放在一起，应使用 XML 解析器读取。在整篇文本上用正则匹配没有块边界，容易混用不同交易的字段，甚至将普通股表与衍生品表串在一起。
# 2. 能将输出与输入独立核对，才算完成解析器。用另一套不调用解析器的方法统计原文件中的交易块，逐块解释哪些已经提取、哪些因何排除。在解析循环中悄然执行 `continue`，面板缺行就可能无人察觉。
# 3. 交易代码决定一行记录是否值得解读。公开市场买卖是主动决策，股份授予、行权、代扣税款及赠与则多属薪酬相关事件，却占了股数的大头。基于本面板构造任何特征时，都要先按代码筛选。
# 4. 缺价是这类申报的常见情况，应明确将其排除在金额合计之外。以零填补，合计看似完整，实际会低估所有无价格交易对应的金额。
# 5. Form 4 可以联名提交，故申报人是一个列表。若只取首个姓名，多人申报时就会把交易错归到个别内部人名下。
# 6. 若要交互式探索单家公司，可通过 [`02_sec_filing_explorer`](02_sec_filing_explorer.ipynb) 的库读取相同数据。这里从原始文件入手，既便于扩展到多家发行人，又能进行前述独立核对。
