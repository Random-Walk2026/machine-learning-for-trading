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
# <a id="text-data-extraction-structuring-unstructured-financial-documents"></a>
#
# # 金融文本提取：把非结构化文档整理为数据
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应小节**：第 4.5 节（利用文本构建自然语言处理特征）
#
# <a id="purpose"></a>
#
# ## 目的
#
# 一份年报有约二十五万字符，模型真正需要的或许只有二十分之一。美国证券交易委员会规定了 10-K 的必备内容和项目编号，因此文件有清晰的逻辑结构。难点在于解析器无法依赖统一标记：同一编号会先后出现在目录、正文的交叉引用以及真正的小节标题中，而排版则由申报人自行决定。
#
# 本篇解决的就是如何在数千份申报中可靠地从文件定位到目标章节。书中后续的情绪评分、主题模型与嵌入都默认这一步已正确完成。若提取器把目录项误认作整节，返回的短字符串看似合理，很可能不会报错。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 学完本笔记本，你将能够：
#
# - 列出研究流程通常关心的 10-K 项目，并指出对应内容在 10-Q 中位于何处。
# - 从申报文件去除 HTML，同时保留下游所需的段落边界。
# - 在项目编号多次重复的文档中定位章节边界，解释为何首个匹配通常不正确。
# - 检查提取结果是否为空、是否越过章节末尾，并报告通过率。
# - 衡量连续两份申报中某一章节有多大变化，为第 10 章的变更检测信号提供输入。
#
# <a id="prerequisites"></a>
#
# ## 先修知识
#
# 本笔记本从 EDGAR 实时读取申报文件，请求必须带有可识别身份的 `User-Agent`。无须申请 API 密钥或注册；启动 Jupyter 前，在仓库根目录 `.env` 文件的 `EDGAR_IDENTITY` 一行填入自己的姓名与邮箱。
#
# ```
# EDGAR_IDENTITY=Jane Doe jane@example.org
# ```
#
# <a id="cross-references"></a>
#
# ## 相关资料
#
# - **相关示例**：[`02_sec_filing_explorer`](02_sec_filing_explorer.ipynb)（通过现成的库访问申报文件）
# - **后续示例**：`10_text_feature_engineering/09_filing_text_signals.py`（基于申报文本构建信号）
#
# <a id="key-concepts"></a>
#
# ## 基本概念
#
# - **10-K**：每年提交一次的年报，提供最完整的叙述性披露。
# - **10-Q**：篇幅较短的季报，相同主题可能出现在不同的项目编号下。
# - **Item 1A，风险因素**：管理层依规必须披露的风险。这通常是现代申报文件中最长、也最常被用于文本挖掘的叙述板块。
# - **Item 7，管理层讨论与分析**：管理层用自己的话回顾本报告期的业绩。
# - **申报文件编号（accession number）**：SEC 分配给一份申报的唯一永久编号，适合作为文本数据集的主键。

# %%
# 中文说明
# 金融文本提取：从 SEC 申报中提取有研究价值的文本块并结构化，供自然语言处理使用。
"""Text Data Extraction - extract and structure high-value text blocks from SEC filings for NLP analysis."""

import os
import re
import warnings

# EdgarTools 重新导出三个旧版 HTML 辅助工具，每个在导入时都会触发 DeprecationWarning。每次都是同样三条，与文件内容无关。
warnings.filterwarnings("ignore", category=DeprecationWarning, module="edgar")

import plotly.express as px
import polars as pl
from bs4 import BeautifulSoup
from edgar import Company, set_identity

from utils.paths import get_output_dir
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 公司与表格类型共同决定本篇读取哪些文件。这里取同一表格连续两期的申报，第二份用于第 6 部分的变化测量。仅有一份也能提取内容，却无法作跨期比较。

# %% tags=["parameters"]
TICKER = "AAPL"  # 任一家拥有较长 10-K 申报历史的公司都可以
FORM = "10-K"  # 改为 “10-Q” 可测试季报的项目编号
N_FILINGS = 2  # 要读取的连续申报份数，按由新到旧排序
MIN_SECTION_WORDS = 100  # 短于此长度的提取结果判为失败
MAX_SECTION_WORDS = 50_000  # 长于此长度则视为越过章节边界

# %%
OUTPUT_DIR = get_output_dir(4, "sec_text")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# <a id="1-what-a-filing-is-made-of"></a>
#
# ## 1. 一份申报文件由哪些部分组成？
#
# 10-K 由一系列编号项目组成，每个项目的含义由监管规定确定。研究流程所需的叙述性内容几乎全部集中在其中三项。
#
# | 项目 | 章节 | 内容 |
# |------|---------|---------------|
# | 1 | 业务 | 公司的经营业务、业务分部及所服务的市场 |
# | 1A | 风险因素 | 管理层按规定必须披露的风险 |
# | 7 | 管理层讨论与分析 | 管理层对本报告期业绩的说明 |
# | 7A | 定量与定性披露 | 市场风险敞口 |
# | 8 | 财务报表 | 经审计的财务报表 |
#
# 项目编号**取决于申报表格类型**。忽略这一点，是提取结果为空却没有报错的最常见原因。在 10-Q 中，管理层讨论列在第一部分的 Item 2，而非 Item 7。风险因素如有更新，则列在第二部分的 Item 1A。将 10-K 编号写死的提取器用于 10-Q 时会返回空结果，也不会说明原因。

# %%
SECTIONS = {
    "10-K": {
        "business": {
            "starts": [r"^\s*ITEM\s*1\.?\s*[-–—]?\s*BUSINESS"],
            "ends": [r"^\s*ITEM\s*1A\b", r"^\s*ITEM\s*2\b"],
        },
        "risk_factors": {
            "starts": [r"^\s*ITEM\s*1A\.?\s*[-–—]?\s*RISK\s*FACTORS"],
            "ends": [r"^\s*ITEM\s*1B\b", r"^\s*ITEM\s*2\b"],
        },
        "mda": {
            # 申报人在 “Management's” 中可能使用直撇号，也可能使用弯撇号。
            "starts": [r"^\s*ITEM\s*7\.?\s*[-–—]?\s*MANAGEMENT(?:'|’)?S?\s*DISCUSSION"],
            "ends": [r"^\s*ITEM\s*7A\b", r"^\s*ITEM\s*8\b"],
        },
    },
    "10-Q": {
        "risk_factors": {
            "starts": [r"^\s*ITEM\s*1A\.?\s*[-–—]?\s*RISK\s*FACTORS"],
            "ends": [r"^\s*ITEM\s*1B\b", r"^\s*ITEM\s*2\b"],
            "after": r"PART\s*II",
        },
        "mda": {
            "starts": [r"^\s*ITEM\s*2\.?\s*[-–—]?\s*MANAGEMENT(?:'|’)?S?\s*DISCUSSION"],
            "ends": [r"^\s*ITEM\s*3\b"],
        },
    },
}
FLAGS = re.IGNORECASE | re.MULTILINE | re.DOTALL

# %% [markdown]
# <a id="2-the-filings"></a>
#
# ## 2. 获取申报文件
#
# EDGAR 要求每次请求都标明发送者身份，并拒绝占位地址。读取操作不改动源数据，访问速率由库控制。

# %%
identity = os.environ.get("EDGAR_IDENTITY")
if not identity:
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
set_identity(identity)

# `amendments=False` 将 10-K/A 排除在名单之外。修正申报覆盖的是原文件所述的同一期间，而且经常完全省去叙述性项目。若不筛除，就可能把同一个报告期的一对原始与修正申报误当成连续两期。
filings = Company(TICKER).get_filings(form=FORM, amendments=False)[:N_FILINGS]
documents = [
    {
        "cik": filing.cik,
        "company_name": filing.company,
        "accession_no": filing.accession_no,
        "form": filing.form,
        "filing_date": filing.filing_date,
        "accepted_at": filing.acceptance_datetime,
        "period_end": filing.period_of_report,
        "text": filing.text(),
    }
    for filing in filings
]

pl.DataFrame(
    [
        {
            "accession_no": d["accession_no"],
            "filing_date": d["filing_date"],
            "period_end": d["period_end"],
            "characters": len(d["text"]),
        }
        for d in documents
    ]
)

# %% [markdown]
# 在申报日期之外，值得另存受理时间戳。若文件是在收盘后获受理，公众当晚即可阅读，但交易最早要到次晨。策略若只按申报日期行动，就会对每份盘后申报提前数小时。

# %% [markdown]
# <a id="3-cleaning"></a>
#
# ## 3. 清洗文本
#
# `filing.text()` 已返回纯文本，但直接抓文档的流程拿到的是 HTML，所以这里提供转换方法。必须保留的是段落边界；若全部用空格连接，第 6 部分作变更检测所比较的基本单位就被破坏了。


# %%
def html_to_text(html: str, drop_tables: bool = False) -> str:
    # 中文说明
    # 将申报文件的 HTML 转换为文本，每个块级元素保留一个换行。
    """Convert filing HTML to text, keeping one newline per block element."""
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    for element in soup(["script", "style"]):
        element.decompose()
    if drop_tables:
        # 叙述章节内部的财务表格主要是数字。做情绪分析时删除合理，但若要读取其中数值就不应删除。
        for table in soup.find_all("table"):
            table.decompose()
    return soup.get_text(separator="\n")


def clean_text(text: str) -> str:
    # 中文说明
    # 移除页眉页脚等版面元素并规范空白字符，同时保留段落。
    """Remove filing furniture and normalize whitespace without flattening paragraphs."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # 只匹配独占一行的版面文字，避免误删句子内部的相同词语。
    text = re.sub(r"(?im)^\s*table of contents\s*$", "", text)
    text = re.sub(r"(?im)^\s*page\s+\d+\s*$", "", text)
    text = re.sub(r"(?im)^\s*\d+\s*of\s*\d+\s*$", "", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[_=\-]{3,}", " ", text)
    text = re.sub(r"[•●◦▪]", " ", text)
    text = "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# %% [markdown]
# <a id="4-finding-a-section"></a>
#
# ## 4. 定位章节
#
# 一个简单办法是搜索项目标题，截取到下一个标题为止。但它一开始就可能出错，因为章节标题会先出现在目录中，正文引用其他项目时也会再次出现。
#
# 在真实文件中先数一数有几处标题匹配，最能直观说明问题的规模。

# %%
first = documents[0]
for section, config in SECTIONS[FORM].items():
    matches = [
        m.start()
        for pattern in config["starts"]
        for m in re.finditer(pattern, first["text"], FLAGS)
    ]
    # 显示文字：`{section}`：共有 `{len(matches)}` 处符合标题模式
    print(f"{section}: {len(matches)} places match the heading pattern")

# %% [markdown]
# 每个章节都能匹配到多个位置，真正的章节起点却只有一个。区别在于**跨度**：目录项之后一两行就是下一条目录，而真正标题之后要经过整节内容才到下一项目。对每个候选位置找到它对应的结束模式，选取跨度最长者，就能在不知道目录何处结束的前提下定位正文。即使另一家公司的目录排版不同，这项原则仍然适用。


# %%
def extract_section(text: str, section: str, form: str) -> str | None:
    # 中文说明
    # 在该章节标题与其后继项目之间，取最长跨度。
    """The longest span between this section's heading and the item that follows it."""
    config = SECTIONS[form][section]

    # 10-Q 的风险因素在第二部分（Part II）；第一部分（Part I）也可能出现另有所指的 Item 1A。若章节定义了部分标记，应从该标记之后开始搜索。
    offset, haystack = 0, text
    if marker := config.get("after"):
        if found := re.search(marker, text, FLAGS):
            offset, haystack = found.start(), text[found.start() :]

    starts = sorted(
        {
            offset + m.end()
            for pattern in config["starts"]
            for m in re.finditer(pattern, haystack, FLAGS)
        }
    )
    if not starts:
        return None

    best = None
    for start in starts:
        end = len(text)
        for pattern in config["ends"]:
            if found := re.search(pattern, text[start:], FLAGS):
                end = start + found.start()
                break
        if best is None or (end - start) > (best[1] - best[0]):
            best = (start, end)
    return clean_text(text[best[0] : best[1]])


# %% [markdown]
# <a id="5-the-dataset-and-whether-the-extraction-worked"></a>
#
# ## 5. 生成数据集并检查提取结果
#
# 每一行对应一份申报中的一个章节，按申报文件编号关联。质量检查要看词数：提取可能完全为空，可能只得到一个片段（如跨度规则选错时得到目录项），也可能越过结尾吞入下一项目。

# %%
records = [
    {
        "cik": document["cik"],
        "company_name": document["company_name"],
        "accession_no": document["accession_no"],
        "form": document["form"],
        "filing_date": document["filing_date"],
        "accepted_at": document["accepted_at"],
        "period_end": document["period_end"],
        "section": section,
        "text": extracted or "",
        "word_count": len(extracted.split()) if extracted else 0,
    }
    for document in documents
    for section in SECTIONS[FORM]
    for extracted in [extract_section(document["text"], section, FORM)]
]
dataset = pl.DataFrame(records).with_columns(
    quality=pl.when(pl.col("word_count") == 0)
    .then(pl.lit("nothing extracted"))
    .when(pl.col("word_count") < MIN_SECTION_WORDS)
    .then(pl.lit("too short"))
    .when(pl.col("word_count") > MAX_SECTION_WORDS)
    .then(pl.lit("ran past the boundary"))
    .otherwise(pl.lit("ok")),
    # 若将下一项目一并吞入，提取结果中就会含有下一项目的标题。
    boundary_leak=pl.when(pl.col("section") == "mda")
    .then(pl.col("text").str.contains(r"(?im)^\s*ITEM\s*8\b"))
    .when(pl.col("section") == "risk_factors")
    .then(pl.col("text").str.contains(r"(?im)^\s*ITEM\s*1B\b"))
    .otherwise(False),
)

# 显示文字：尝试提取次数：`{len(dataset)}`
print(f"Extractions attempted: {len(dataset)}")
# 显示文字：通过质量检查的次数：`{(dataset['quality'] == 'ok').sum()}`
print(f"Extractions the quality check passed: {(dataset['quality'] == 'ok').sum()}")
# 显示文字：含有下一项目标题的次数：`{int(dataset['boundary_leak'].sum())}`
print(f"Extractions carrying the next item's heading: {int(dataset['boundary_leak'].sum())}")
dataset.select("accession_no", "filing_date", "section", "word_count", "quality", "boundary_leak")

# %% [markdown]
# 关键是报告总体通过率，而非只凭肉眼看一个成功案例。在两份文件上这看似例行步骤；当语料库扩展到数千份，它却是发现某家申报人改版导致整列悄然为空的唯一办法。上面三列指标可以原样沿用。

# %%
latest_sections = dataset.filter(pl.col("accession_no") == documents[0]["accession_no"]).sort(
    "word_count", descending=True
)
labels = {"business": "Business", "risk_factors": "Risk Factors", "mda": "MD&A"}
# 显示文字：风险因素章节的篇幅是其他叙述性章节的数倍
fig = px.bar(
    latest_sections.with_columns(label=pl.col("section").replace(labels)).to_pandas(),
    x="word_count",
    y="label",
    orientation="h",
    title="Risk factors are several times longer than any other narrative section",
    labels={"word_count": "Words extracted", "label": ""},
    color_discrete_sequence=[COLORS["blue"]],
    text="word_count",
)
fig.update_traces(textposition="outside", cliponaxis=False)
fig.update_layout(
    height=320,
    yaxis=dict(autorange="reversed"),
    xaxis_range=[0, float(latest_sections["word_count"].max()) * 1.18],
    margin=dict(l=120, r=60),
)
# 显示文字：水平柱状图展示从最近一份申报各叙述性章节提取的词数。风险因素柱长是其余两项的数倍，后两项彼此长度接近。
show_plotly_with_alt(
    fig,
    "Horizontal bar chart of the words extracted from each narrative section of the most recent "
    "filing. The risk factors bar is several times longer than the other two, which are of "
    "similar length to each other.",
)

# %% [markdown]
# 篇幅占比解释了风险因素为何是语料库中最常被挖掘的章节，也解释了它为何难用。如此长的文本每年都会因与业务无关的原因略作调整，所以信号更可能来自「哪里改了」。

# %% [markdown]
# <a id="6-what-changed-between-the-two-filings"></a>
#
# ## 6. 连续两份申报之间，哪些内容发生变化？
#
# 可直接比较连续两份申报的同一章节。两项指标回答不同问题。对词汇集合计算 **Jaccard 相似度**，可看出语言的重合程度及整体漂移。**只在新申报中出现、旧申报中没有的段落**则反映新增表述，其中可能列出了管理层开始决定披露的风险。


# %%
def vocabulary_overlap(old: str, new: str) -> dict:
    # 中文说明
    # 比较两份文档共有的词汇，以及各自独有的词汇。
    """Shared vocabulary between two documents, and what each has that the other does not."""
    old_words, new_words = set(old.lower().split()), set(new.lower().split())
    union = old_words | new_words
    return {
        "jaccard_similarity": len(old_words & new_words) / len(union) if union else 0.0,
        "words_only_in_new": len(new_words - old_words),
        "words_only_in_old": len(old_words - new_words),
    }


def added_paragraphs(old: str, new: str, min_characters: int = 200) -> list[str]:
    # 中文说明
    # 找出新文档中未在旧文档逐字出现的段落。
    """Paragraphs of the new document that do not appear verbatim in the old one."""
    old_paragraphs = {p.strip().lower() for p in old.split("\n\n")}
    return [
        paragraph.strip()
        for paragraph in new.split("\n\n")
        if len(paragraph.strip()) >= min_characters
        and paragraph.strip().lower() not in old_paragraphs
    ]


# %%
CHANGE_SECTION = "risk_factors"
newer, older = documents[0]["accession_no"], documents[1]["accession_no"]
comparable = dataset.filter(
    (pl.col("section") == CHANGE_SECTION)
    & (pl.col("quality") == "ok")
    & ~pl.col("boundary_leak")
    & pl.col("accession_no").is_in([older, newer])
)

# 未通过质量检查的结果不能参与比较。若旧章节为空，相似度会变成零，新章节中的所有段落都会被标成新增，看似公司重写了全部风险因素，实际只是提取失败。
if comparable.height < 2:
    additions = []
    # 显示文字：两份申报的 `{CHANGE_SECTION}` 未能同时通过质量检查，跳过比较。
    print(f"Both filings' {CHANGE_SECTION} did not pass the quality check; no comparison made.")
else:
    texts = {row["accession_no"]: row["text"] for row in comparable.iter_rows(named=True)}
    overlap = vocabulary_overlap(texts[older], texts[newer])
    additions = added_paragraphs(texts[older], texts[newer])
    # 显示文字：比较 `{older}` 与 `{newer}` 两份申报中的 `{CHANGE_SECTION}`
    print(f"Comparing {CHANGE_SECTION} between {older} and {newer}")
    for name, value in overlap.items():
        print(f"  {name}: {value:.3f}" if isinstance(value, float) else f"  {name}: {value}")
    # 显示文字：新申报中未在旧申报逐字出现的段落数：`{len(additions)}`
    print(f"  paragraphs in the newer filing that are not verbatim in the older: {len(additions)}")

# %% [markdown]
# 词汇大量重叠，同时许多段落发生改动，是常见结果。这说明仅用词汇重合程度并不善于侦测变化：申报人可以将整段文字完全重写，却不引入一个新词。
#
# 段落比较使用精确相等，只要改写一个分句，整段就会计为新增。对变更信号而言，这会多报轻微修改，但能避免漏报，适合作为人工复核的初筛。在正式流程中，应衡量段落间的相似度，而非只判断是否完全相等。

# %%
for i, paragraph in enumerate(additions[:3], 1):
    # 显示文字：--- 发生变化的段落 `{i}` ---
    print(f"--- changed paragraph {i} ---")
    print(paragraph[:400] + ("..." if len(paragraph) > 400 else ""))
    print()

# %% [markdown]
# <a id="7-saving-the-dataset"></a>
#
# ## 7. 保存数据集
#
# 输出采用 parquet，以申报文件编号为键，文本旁保留时间戳与章节名。不另存原始申报全文，因为可凭编号重新获得，而且原文约占二十倍空间。

# %%
output_file = OUTPUT_DIR / "sec_filing_sections.parquet"
dataset.write_parquet(output_file)
# 显示文字：已将 `{len(dataset)}` 行写入 `{output_file}`
print(f"Wrote {len(dataset)} rows to {output_file}")
pl.read_parquet(output_file).select("accession_no", "section", "word_count", "quality")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. 项目编号取决于表格类型。管理层讨论在 10-K 中是 Item 7，在 10-Q 中却是第一部分 Item 2。只为前者编写的提取器可能对后者悄然返回空值。因此应按表格类型选取匹配模式。
# 2. 同一标题会在目录、正文交叉引用和真正的章节起点出现多次。首次匹配几乎从来不是目标；到下一项目的跨度有助于区分，目录项可能只有一行，真正章节可能长达数千行。
# 3. 清洗全过程都要保留段落边界，因为变更检测按段落比较。若用空格连接所有块，原边界就无法恢复。
# 4. 报告提取通过率。即使失败也可能只返回一段形似正常的短字符串；在大规模语料库中，要分别统计空结果、过短结果及包含下一项目标题的结果，才能发现这种错误。
# 5. 用申报文件编号作为数据集的键，保留受理时间戳。有修正申报时，仅凭公司和日期不足以唯一标识文件。盘后受理的申报，最早到下个交易时段才可用于交易。
# 6. 词汇重合与段落变更衡量不同方面。申报人完全可以不增加新词就重写段落，因此仅靠词汇构造的信号，会漏掉恰恰值得关注的改写。
