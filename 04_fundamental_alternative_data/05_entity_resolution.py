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
# <a id="entity-resolution-matching-company-names-to-identifiers"></a>
#
# # 实体匹配：将公司名称映射到标识符
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应小节**：第 4.2 节（实体匹配与映射）
#
# <a id="purpose"></a>
#
# ## 目的
#
# 除行情数据外，各数据集都以人工录入的公司名称为键。招聘数据供应商写作“Microsoft Corporation - Redmond”，新闻源写作“Microsoft Corp.”，SEC 则写作“MICROSOFT CORP”。要将这些数据中的任何一种与价格序列连接，都得判断这些名称指向同一家公司。两个方向的判断错误都代价高昂：漏配会丢掉记录，使样本偏向名称规整的公司；错配会把一家公司的数据与另一家公司的收益联系起来，得到一个顶着公司名称、实为纯噪声的信号。
#
# 本笔记本实现生产环境中实体映射的三个阶段，并在同一组带标签的样本上分别评估各阶段，从而实测每一阶段能解决哪些前一阶段未能解决的问题。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 学完本笔记本，你将能够：
#
# - 列出证券主数据表关联的标准标识符，并说明各自的覆盖范围。
# - 有共同标识符时据此连接两个数据源，缺少时按明确的顺序尝试后备匹配方法。
# - 规范化公司名称，避免表示法律组织形式的后缀和标点主导字符串比较结果。
# - 用模糊字符串相似度为一个名称与参考名单中的候选名称打分，并根据实测精确率和召回率选择接受阈值，避免仅凭经验设定。
# - 用句子嵌入对同一批名称打分，并指出此前匹配失败的情形中，哪些能得到补救、哪些仍无法解决。
# - 解释为什么只有经整理维护的别名表才能解决公司更名或子公司名称的映射问题，并建立这样一张表。
#
# <a id="cross-references"></a>
#
# ## 相关资料
#
# - **相关示例**：[`02_sec_filing_explorer`](02_sec_filing_explorer.ipynb)（在实时申报中查找 CIK）
# - **后续示例**：`08_financial_features/04_fundamentals_macro_calendar.py`（将基本面数据连接到价格面板）
#
# <a id="key-concepts"></a>
#
# ## 基本概念
#
# - **确定性匹配**：按标识符连接，只判断是否相等，无须打分。
# - **概率匹配**：为两个名称的相似度打分，超过阈值即接受匹配。
# - **证券主数据表**：每个实体保留一条规范记录，其中列出指向该实体的所有标识符及其历来使用的所有名称。
# - **精确率与召回率**：精确率是已作出的匹配中正确匹配所占的比例，召回率是实际存在的匹配中被成功找回的比例。提高阈值以牺牲召回率为代价换取更高的精确率。

# %%
# 中文说明
# 实体匹配：分阶段通过标识符、模糊匹配和向量嵌入，将公司名对应到标识符。
"""Entity Resolution - match company names to identifiers using deterministic, fuzzy and embedding stages."""

import os
import warnings

# sentence-transformers 的依赖 `multiprocess` 在一个 `finally` 块内使用了 `return`，Python 3.14 编译模块时会提示。导入时只发出一次警告，所指代码在本笔记本中不会调用。
warnings.filterwarnings("ignore", category=SyntaxWarning, module="multiprocess")

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from rapidfuzz import fuzz as rfuzz
from rapidfuzz import process as rprocess

# 导入 utils.style 后，会为整个仓库注册并启用 ML4T 的 Plotly 模板（含配色、网格线、字体），下图沿用其中的颜色。
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 接受阈值是本笔记本中直接决定匹配结果的设置。第 5 部分会测量各个阈值的代价，下面的数值取自测量结果。扫描网格则规定在哪些取值上进行测量。

# %% tags=["parameters"]
FUZZY_THRESHOLD = 70  # 模糊匹配得分达到或超过这个值即接受
THRESHOLD_GRID = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]  # 阈值扫描所用的取值
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # 模型足够小，在 CPU 上一秒左右即可运行

# %% [markdown]
# <a id="1-why-names-do-not-join"></a>
#
# ## 1. 公司名称为什么不能直接连接
#
# 同一家公司在五张表里可能有五种写法。下面各项差异都源自各数据源自身的命名规范，不能简单当作源数据有错。

# %%
messy_company_names = pl.DataFrame(
    {
        "source": ["SEC filing", "News feed", "Alt data", "Price feed", "Research note"],
        "company_name": [
            "MICROSOFT CORPORATION",
            "Microsoft Corp.",
            "microsoft corp",
            "MSFT",
            "Microsoft (NASDAQ: MSFT)",
        ],
        "ticker_if_available": [None, None, None, "MSFT", "MSFT"],
    }
)
messy_company_names

# %% [markdown]
# 这些差异背后有四类难度不同的问题。大小写、标点及法定后缀只是格式差异，可用规范化处理去除。用股票代码代替名称时，两者可能没有任何相同字符。公司更名后，昨天与今天的名称可能都指向同一实体。子公司的名称也可能完全正确，但它指的是一家法律实体，在市场上交易的却是母公司的股票。
#
# | 来源 A | 来源 B | 是否对应同一上市实体？ | 难点 |
# |----------|----------|---------------------|----------------|
# | “Apple Inc.” | “APPLE INC” | 是 | 大小写和标点不同 |
# | “Microsoft Corporation” | “MSFT” | 是 | 股票代码与公司名称不同 |
# | “Meta Platforms Inc.” | “Facebook Inc.” | 是 | 公司已更名 |
# | “Alphabet Inc.” | “Google LLC” | 是 | 后者是上市母公司的子公司 |
# | “Zoom Video Communications” | “Zoom Technologies Inc” | 否 | 两家不同公司的名称相似 |
#
# 最后一行是会造成真金白银损失的情形。2020 年，ZOOM 代码属于无关的小公司 Zoom Technologies，视频会议公司的代码则是 ZM。追错代码的散户将前者股价推高数倍，随后股票停牌。只比较拼写的匹配器却会认为这两个名称几乎完全一致。

# %% [markdown]
# <a id="2-the-identifiers-a-security-master-links"></a>
#
# ## 2. 证券主数据表关联哪些标识符
#
# 有标识符时，问题就从衡量相似度变成按键连接。各类标识符指代的层次和覆盖范围不同，所以主数据表通常保留好几种。
#
# | 标识符 | 指代对象 | 覆盖范围 | 示例 |
# |------------|-------|--------|---------|
# | **CIK** | 作为实体的申报人 | 向 SEC 申报的公司 | 0000789019 |
# | **LEI** | 法律实体 | 全球金融交易参与方 | INR2EJN1ERAN0W5ZP974 |
# | **FIGI** | 在某交易所交易的金融工具 | 全球证券，开放许可 | BBG000BPH459 |
# | **CUSIP** | 证券 | 美国和加拿大，需授权 | 594918104 |
# | **ISIN** | 证券 | 全球，以国家或地区的证券编号为基础 | US5949181045 |
# | **股票代码** | 挂牌交易的证券 | 在某一交易所和日期有效，日后可能重用 | MSFT |
#
# 使用顺序很重要。CIK 和 LEI 指向公司，CUSIP、ISIN 和 FIGI 指向证券，而一家公司可以发行多种证券。股票代码无法永久代表前两者中的任何一个：它只在特定交易所、特定日期唯一，退市以后可能重新分配。前面 ZOOM 的案例就涉及这个问题。

# %%
reference_securities = pl.DataFrame(
    {
        "company_name": [
            "Microsoft Corporation",
            "Apple Inc.",
            "Alphabet Inc.",
            "Amazon.com Inc.",
            "Meta Platforms Inc.",
            "NVIDIA Corporation",
            "Tesla Inc.",
            "Berkshire Hathaway Inc.",
            "JPMorgan Chase & Co.",
            "Johnson & Johnson",
        ],
        "ticker": ["MSFT", "AAPL", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "BRK.B", "JPM", "JNJ"],
        "cik": [
            "0000789019",
            "0000320193",
            "0001652044",
            "0001018724",
            "0001326801",
            "0001045810",
            "0001318605",
            "0001067983",
            "0000019617",
            "0000200406",
        ],
        "exchange": ["NASDAQ"] * 7 + ["NYSE"] * 3,
    }
)
reference_securities

# %% [markdown]
# <a id="3-stage-1-join-on-an-identifier"></a>
#
# ## 3. 第一阶段：按标识符连接
#
# 第一阶段依次尝试不同标识符，首次匹配成功即停止。顺序体现对各标识符的信任程度，代码在调用时显式给出。例如 CIK 只分配一次且不重用，所以排在可能重用的股票代码之前。
#
# 为确保这是连接而不会使行数膨胀，参考表的键必须唯一，匹配失败的源记录也必须保留下来，标为未匹配。下面用断言检查这两个条件。


# %%
def deterministic_match(
    source: pl.DataFrame, reference: pl.DataFrame, identifiers: list[str]
) -> pl.DataFrame:
    # 中文说明
    # 按 `identifiers` 的顺序尝试匹配，附上所得 `ticker` 及命中的标识符。
    """Attach `ticker` and the identifier that found it, trying `identifiers` in order."""
    result = source.with_columns(
        matched_ticker=pl.lit(None, dtype=pl.Utf8),
        match_method=pl.lit(None, dtype=pl.Utf8),
    )
    for identifier in identifiers:
        if identifier not in source.columns or identifier not in reference.columns:
            continue
        lookup = reference.select(identifier, pl.col("ticker").alias("_found"))
        if lookup[identifier].n_unique() != len(lookup):
            raise ValueError(f"{identifier!r} is not unique in the reference table")

        before = len(result)
        result = result.join(lookup, on=identifier, how="left")
        assert len(result) == before, f"the join on {identifier!r} changed the row count"

        result = result.with_columns(
            # coalesce 会保留前面更受信任的标识符已经找到的结果。
            matched_ticker=pl.coalesce("matched_ticker", "_found"),
            match_method=pl.coalesce(
                "match_method",
                pl.when(pl.col("_found").is_not_null()).then(pl.lit(identifier)),
            ),
        ).drop("_found")
    return result


# %% [markdown]
# 这里有三份申报，两份的 CIK 存在于参考表，另一份的 CIK 不存在。上面的断言正是为了保护第三行：它应标为未匹配返回，不能消失。

# %%
filings = pl.DataFrame(
    {
        "filing_id": [1, 2, 3],
        "company_name": ["MSFT INC", "APPLE COMPUTER", "UNKNOWN CORP"],
        "cik": ["0000789019", "0000320193", "9999999999"],
    }
)
deterministic_match(filings, reference_securities, identifiers=["cik", "ticker"])

# %% [markdown]
# <a id="4-stage-2-score-the-names"></a>
#
# ## 4. 第二阶段：为名称打分
#
# 大多数另类数据完全不含标识符，手头只有名称。要比较名称，先进行规范化，去除没有区分意义的差异，再用剩余字符串计算相似度。
#
# <a id="normalizing"></a>
#
# ### 规范化
#
# 为匹配名称，表示法律组织形式的后缀并无区分身份的作用。“Inc.”、“Corp.” 和 “plc” 说明公司如何设立，而参考名单上的公司普遍带有某种后缀。保留这些字符会普遍抬高对各候选的评分。这里先转换为大写，再反复去除后缀直至没有可去除的后缀，并删除标点。


# %%
LEGAL_SUFFIXES = (
    " INCORPORATED",
    " INC.",
    " INC",
    " CORPORATION",
    " CORP.",
    " CORP",
    " COMPANY",
    " CO.",
    " CO",
    " LLC",
    " LLP",
    " LP",
    " LIMITED",
    " LTD",
    " PLC",
    " SA",
    " AG",
    " NV",
    " SE",
    " GROUP",
    " HOLDINGS",
)


def normalize_company_name(name: str) -> str:
    # 中文说明
    # 将公司名称转为大写，去除法定后缀和标点。
    """Upper-case a company name and strip legal suffixes and punctuation from it."""
    if not name:
        return ""
    normalized = name.upper().strip()
    # 反复处理直至没有可去除的后缀。“ACME HOLDINGS LTD” 有两层后缀，只遍历后缀元组一次可能仅去掉最后遇到的那一项。
    stripped = True
    while stripped:
        stripped = False
        for suffix in LEGAL_SUFFIXES:
            if normalized.endswith(suffix):
                normalized = normalized[: -len(suffix)]
                stripped = True
    normalized = normalized.replace(",", "").replace(".", "").replace("&", "AND")
    return " ".join(normalized.split())


# %% [markdown]
# 先对参考名单运行规范化，即可看到后续匹配实际比较的内容，这有助于正确解读分数。

# %%
reference_names = reference_securities["company_name"].to_list()
reference_norm = [normalize_company_name(name) for name in reference_names]
pl.DataFrame({"company_name": reference_names, "normalized": reference_norm})

# %% [markdown]
# <a id="scoring"></a>
#
# ### 相似度评分
#
# `rapidfuzz` 实现了多种字符串度量，各自能容忍的差异如下：
#
# | 评分函数 | 比较对象 | 能容忍的差异 |
# |--------|----------|----------|
# | `ratio` | 两个字符串的字符序列 | 小的拼写错误 |
# | `partial_ratio` | 较短字符串与较长字符串中最相似的片段 | 一个名称包含另一个名称 |
# | `token_sort_ratio` | 按字母顺序排列后的各个词 | 词序不同 |
# | `token_set_ratio` | 词的集合，忽略任一侧多出的词 | 词序不同及多余的词 |
#
# 本例默认使用 `token_set_ratio`，因为规范化后剩余的差异通常就是多出来的词，如供应商附加的地名、股票类别或业务部门。满分为一百分。


# %%
def fuzzy_match(
    query: str,
    candidates: list[str],
    candidates_norm: list[str],
    scorer=rfuzz.token_set_ratio,
) -> tuple[str | None, float]:
    # 中文说明
    # 返回与 `query` 得分最高的候选及其分数，不设截断阈值。
    """Return the best-scoring candidate for `query` and its score, without any cutoff."""
    result = rprocess.extractOne(normalize_company_name(query), candidates_norm, scorer=scorer)
    if result is None:
        return None, 0.0
    return candidates[result[2]], float(result[1])


# %% [markdown]
# <a id="the-labelled-set-everything-is-scored-on"></a>
#
# ### 各种方法共同使用的标注集
#
# 三个阶段均在同一组名称上评估，每个名称旁都记录了标准答案。十二行之中，十个名称对应参考名单中的公司，另两个指向名单之外的公司。
#
# 两类样本均不可少，衡量的是不同错误。在前十个里只要配错公司，就算一个假阳性，会降低精确率。另两个无对应项的样本，则是检验匹配器能否拒绝作答的唯一办法：对任意输入，所有评分器都会返回最近的候选，即便正确答案并不存在。只有带标注的无匹配样本才能显示阈值应比这种分数高出多少。
#
# `job_postings` 列代表另类数据源真正提供的内容，也是我们试图将两张表连接起来的原因。

# %%
labelled = pl.DataFrame(
    {
        "raw_company_name": [
            "Microsoft Corporation - Redmond",
            "APPLE INC",
            "GOOGLE",
            "amazon.com",
            "Facebook, Inc.",
            "NVIDIA Corp",
            "Tesla Motors Inc",
            "Berkshire Hathaway",
            "JP Morgan Chase",
            "J&J",
            "Zoom Technologies Inc",
            "Palantir Technologies",
        ],
        "true_company_name": [
            "Microsoft Corporation",
            "Apple Inc.",
            "Alphabet Inc.",
            "Amazon.com Inc.",
            "Meta Platforms Inc.",
            "NVIDIA Corporation",
            "Tesla Inc.",
            "Berkshire Hathaway Inc.",
            "JPMorgan Chase & Co.",
            "Johnson & Johnson",
            None,
            None,
        ],
        "difficulty": [
            "extra words",
            "casing",
            "brand name of a subsidiary",
            "punctuation",
            "former name",
            "suffix",
            "former name",
            "suffix",
            "spacing",
            "abbreviation",
            "not in the reference list",
            "not in the reference list",
        ],
        "job_postings": [150, 200, 180, 300, 120, 80, 90, 50, 160, 70, 40, 110],
    }
)
labelled

# %%
fuzzy_scored = labelled.with_columns(
    pl.Series(
        "fuzzy_name",
        [fuzzy_match(q, reference_names, reference_norm)[0] for q in labelled["raw_company_name"]],
    ),
    pl.Series(
        "fuzzy_score",
        [fuzzy_match(q, reference_names, reference_norm)[1] for q in labelled["raw_company_name"]],
    ),
).with_columns(
    accepted=pl.col("fuzzy_score") >= FUZZY_THRESHOLD,
    correct=pl.col("fuzzy_name") == pl.col("true_company_name"),
)
fuzzy_scored.select(
    "raw_company_name", "difficulty", "true_company_name", "fuzzy_name", "fuzzy_score", "accepted"
)

# %% [markdown]
# <a id="5-choosing-the-threshold-by-measuring-it"></a>
#
# ## 5. 用实测结果选择阈值
#
# 阈值决定哪些得分足以获配，涉及两类错误的取舍。**精确率**是接受的匹配中正确的比例；降低阈值会纳入更多错配，使精确率下降。**召回率**是实际存在的匹配中找回的比例；提高阈值会拒绝分数靠近界线的正确匹配，使召回率下降。**F1** 是两者的调和平均数，适合在两类错误均重要时比较各个设置。
#
# 对根本没有匹配项的名称，只要接受候选就会损害精确率，但它并不会影响召回率。标注集中那两个无匹配样本正用于此。


# %%
def score_at_threshold(scored: pl.DataFrame, name_col: str, score_col: str, threshold: float):
    # 中文说明
    # 将 `score_col >= threshold` 判为匹配时的精确率、召回率和 F1。
    """Precision, recall and F1 for accepting `score_col >= threshold` as a match."""
    accepted = scored.filter(pl.col(score_col) >= threshold)
    true_positives = int((accepted[name_col] == accepted["true_company_name"]).sum())
    false_positives = len(accepted) - true_positives
    resolvable = int(scored["true_company_name"].is_not_null().sum())

    precision = true_positives / (true_positives + false_positives) if len(accepted) else 1.0
    recall = true_positives / resolvable
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": threshold,
        "accepted": len(accepted),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# %%
sweep = pl.DataFrame(
    [
        score_at_threshold(fuzzy_scored, "fuzzy_name", "fuzzy_score", threshold)
        for threshold in THRESHOLD_GRID
    ]
)
sweep

# %%
fig = go.Figure()
for metric, color in [
    ("precision", COLORS["blue"]),
    ("recall", COLORS["copper"]),
    ("f1", COLORS["amber"]),
]:
    fig.add_trace(
        go.Scatter(
            x=sweep["threshold"],
            y=sweep[metric],
            mode="lines+markers",
            name=metric,
            line=dict(color=color),
        )
    )
fig.add_vline(
    x=FUZZY_THRESHOLD,
    line_dash="dash",
    line_color=COLORS["neutral"],
    annotation_text="threshold in use",
)
# 显示文字：降低阈值能提高召回率，直到错误匹配也开始入选
# 显示文字：接受阈值（模糊匹配得分）
fig.update_layout(
    title="Lowering the cutoff buys recall only until wrong matches arrive",
    xaxis_title="Acceptance threshold (fuzzy score)",
    yaxis_title="Share",
    yaxis_range=[0, 1.05],
    height=420,
)
# 显示文字：折线图展示精确率、召回率和 F1 随模糊匹配阈值的变化。精确率在大部分区间保持为一，在低阈值端急降；召回率则随阈值上升呈阶梯状下降。
show_plotly_with_alt(
    fig,
    "Line chart of precision, recall and F1 against the fuzzy acceptance threshold. Precision holds at one across most of the range and falls sharply at the low end; recall is a descending staircase as the threshold rises.",
)

# %% [markdown]
# 这条曲线有两处值得细看，它们说明阈值调整能解决哪些问题。大部分区间里，精确率不变，召回率逐级变动。每一级对应一个正确答案恰好低于原阈值的名称，降低阈值就能找回。越过精确率开始下降的临界点后，接受集合会混入一些名称，其所谓最近候选只不过是十个候选中相对更像的一个。单凭阈值无法将它们与分数偏低的正确匹配区分开。
#
# 更值得关注的是无论阈值怎样设都找不回正确匹配的名称，因为它们的问题根本不在阈值。

# %%
fuzzy_scored.filter(~pl.col("correct") & pl.col("true_company_name").is_not_null()).select(
    "raw_company_name", "difficulty", "true_company_name", "fuzzy_name", "fuzzy_score"
)

# %% [markdown]
# <a id="6-stage-3-score-the-meaning-instead-of-the-spelling"></a>
#
# ## 6. 第三阶段：按语义而非拼写评分
#
# 模糊评分器比较名称的表面形式。从字符本身看不出代码属于哪个公司、品牌属于哪家上市母公司，或某家公司是否曾更名。
#
# 句子嵌入将字符串映射为向量，位置取决于模型在训练中见过这些词怎样使用。因此即使没有相同字符，表示同一对象的字符串也可能彼此接近。这里用向量之间的余弦相似度打分。模型很小，这批数据在 CPU 上约一秒即可处理。模型从本地 Hugging Face 缓存加载，`HF_HUB_OFFLINE` 会阻止联网。若未缓存则跳过此阶段，前两个阶段仍可单独运行。

# %%
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

embedding_model = None
try:
    from sentence_transformers import SentenceTransformer

    embedding_model = SentenceTransformer(EMBED_MODEL)
    print(f"Loaded {EMBED_MODEL}")
except Exception as exc:  # noqa: BLE001 - offline and uncached, or the optional dep is absent
    # 显示文字：跳过第三阶段：`{EMBED_MODEL}` 不可用（`{type(exc).__name__}`）。
    print(f"Stage 3 skipped: {EMBED_MODEL} is unavailable ({type(exc).__name__}).")

# %% [markdown]
# 先规范化名称再计算嵌入，理由与前面的评分相同：参考名单普遍带有后缀，无助于区分身份。嵌入均已归一化为单位长度，所以两个向量的点积就是它们夹角的余弦值。

# %%
if embedding_model is not None:
    reference_embeddings = embedding_model.encode(reference_norm, normalize_embeddings=True)
    query_embeddings = embedding_model.encode(
        [normalize_company_name(q) for q in labelled["raw_company_name"]],
        normalize_embeddings=True,
    )
    similarity = query_embeddings @ reference_embeddings.T
    nearest = similarity.argmax(axis=1)

    embedding_scored = fuzzy_scored.with_columns(
        embedding_name=pl.Series([reference_names[i] for i in nearest]),
        embedding_score=pl.Series(similarity[np.arange(len(nearest)), nearest].astype(float)),
    ).with_columns(
        embedding_correct=pl.col("embedding_name") == pl.col("true_company_name"),
    )
    display_cols = [
        "raw_company_name",
        "difficulty",
        "true_company_name",
        "fuzzy_name",
        "embedding_name",
        "embedding_score",
    ]

# %%
if embedding_model is not None:
    display(embedding_scored.select(display_cols))

# %% [markdown]
# <a id="where-the-embedding-helps-and-why-its-score-cannot-be-thresholded"></a>
#
# ### 嵌入在哪些情况下有帮助，为什么无法用得分阈值判定匹配
#
# 上面的比较结果分为三组。对于模糊评分器已经匹配的名称，嵌入给出了相同答案。这是最平常的结果，但只有先确认这一点，其余结果才值得解读。对于缩写和同义改写，嵌入找回了模糊评分器无从识别的匹配，因为名称之间的联系体现在语义上，而非拼写上。对于公司更名和子公司，嵌入给出的答案则有对有错。
#
# 到了最后一组，就不能再单凭这种方法判断匹配是否正确。原因从实际得分中就能看出来。下图按每个查询所得匹配是否正确，展示其对应的余弦相似度。

# %%
if embedding_model is not None:
    outcome = (
        pl.when(pl.col("true_company_name").is_null())
        .then(pl.lit("No true match exists"))
        .when(pl.col("embedding_correct"))
        .then(pl.lit("Matched correctly"))
        .otherwise(pl.lit("Matched the wrong company"))
    )
    fig = px.strip(
        embedding_scored.with_columns(outcome=outcome).to_pandas(),
        x="embedding_score",
        y="outcome",
        hover_name="raw_company_name",
        color="outcome",
        color_discrete_map={
            "Matched correctly": COLORS["blue"],
            "Matched the wrong company": COLORS["negative"],
            "No true match exists": COLORS["neutral"],
        },
        stripmode="overlay",
    )
    fig.update_traces(marker=dict(size=11, opacity=0.85))
    # 显示文字：正确与错误的嵌入匹配处于相同的分数区间
    # 显示文字：与最近参考名称的余弦相似度
    fig.update_layout(
        title="Right and wrong embedding matches occupy the same range of scores",
        xaxis_title="Cosine similarity to the nearest reference name",
        yaxis_title="",
        showlegend=False,
        height=340,
        margin=dict(l=200),
    )
    # 显示文字：条带图按匹配正确、匹配错误、根本没有正确答案分成三行，展示每个查询的余弦相似度。正确与错误的点在横轴上重叠。
    show_plotly_with_alt(
        fig,
        "Strip plot of cosine similarity for every query, split into three rows by whether the match was correct, wrong, or had no correct answer. The correct and wrong points overlap along the horizontal axis.",
    )

# %% [markdown]
# 正确与错误的匹配在横轴上混在一起。任何能接受那些低分正确匹配的阈值，也至少会放进一个错配。任何能排除错配的阈值，又会拒绝一部分本来想通过嵌入找回的正确匹配。错配比缺行后果更重：它会将一家公司的另类数据接到另一家公司的收益上，后续算出的每项统计量都会受污染，且下游不会自动提示异常。
#
# 因此，嵌入扩展了概率匹配的能力，仍无法给出最终判断。公司何时更名、哪家子公司属于谁，是公司沿革中的事实。字符串不包含这些事实，模型也无法仅凭名称推断，需要有人明确记录。

# %% [markdown]
# <a id="7-the-security-master-and-the-alias-table"></a>
#
# ## 7. 证券主数据表与别名表
#
# 证券主数据表保存这些经核实的事实。每个实体有一条规范记录，列出指向它的标识符、用过的各个名称以及名称的有效期间。这样一来，匹配流程变为先查标识符，再查别名，最后才回退到相似度评分。
#
# 日期与名称同等重要。“Facebook Inc.” 在 2021 年 10 月更名前是正确名称，此后就不再适用。没有有效期的别名可能把 2023 年的文档解析为当时已经停用的名称，也会悄然把更名前的文档当成更名后的材料接受。


# %%
class SecurityMaster:
    # 中文说明
    # 每个实体一条规范记录，并附上申报时用过的全部名称。
    """One canonical record per entity, plus every name it has been filed under."""

    def __init__(self) -> None:
        self._entities: list[dict] = []
        self._aliases: list[dict] = []

    def add(
        self,
        canonical_name: str,
        ticker: str,
        cik: str,
        aliases: list[str] | None = None,
        parent_ticker: str | None = None,
    ) -> None:
        # 中文说明
        # 登记一个实体及其其他名称。
        """Register an entity and the names it is also known by."""
        self._entities.append(
            {
                "canonical_name": canonical_name,
                "ticker": ticker,
                "cik": cik,
                "parent_ticker": parent_ticker,
            }
        )
        for alias in [canonical_name, *(aliases or [])]:
            self._aliases.append({"ticker": ticker, "alias": alias})

    @property
    def entities(self) -> pl.DataFrame:
        return pl.DataFrame(self._entities)

    @property
    def aliases(self) -> pl.DataFrame:
        return pl.DataFrame(self._aliases)

    def resolve(self, query: str, cik: str | None = None) -> dict:
        # 中文说明
        # 将名称或 CIK 解析为股票代码，并报告由哪个阶段得出结果。
        """Resolve a name or CIK to a ticker, reporting which stage answered."""
        if cik is not None:
            hit = self.entities.filter(pl.col("cik") == cik)
            if len(hit):
                return {"ticker": hit["ticker"][0], "stage": "identifier", "score": 100.0}

        normalized = normalize_company_name(query)
        alias_hit = self.aliases.filter(
            pl.col("alias").map_elements(normalize_company_name, return_dtype=pl.Utf8) == normalized
        )
        if len(alias_hit):
            return {"ticker": alias_hit["ticker"][0], "stage": "alias", "score": 100.0}

        alias_names = self.aliases["alias"].to_list()
        alias_norm = [normalize_company_name(a) for a in alias_names]
        match, score = fuzzy_match(query, alias_names, alias_norm)
        if match is not None and score >= FUZZY_THRESHOLD:
            ticker = self.aliases.filter(pl.col("alias") == match)["ticker"][0]
            return {"ticker": ticker, "stage": "fuzzy", "score": score}

        return {"ticker": None, "stage": "unresolved", "score": 0.0}


# %% [markdown]
# 以下实体所列别名正是前两阶段无法可靠识别的旧名、子公司品牌和股票代码。每一条都来自有人作出并记录的判断，因此可以追溯核查，结果也有事实依据。
#
# Alphabet 在表中有两条，因为它有两类上市股票：A 类用 `GOOGL` 交易，C 类用 `GOOG` 交易。两者发行人及 CIK 相同，但属于不同证券，各有自己的价格和股数，所以要分别登记。若将 `GOOG` 列作 `GOOGL` 的别名，会错误合并；若将其遗漏也一样，模糊阶段对 “goog” 与 “googl” 给出 89 分，远超阈值，会返回 `GOOGL`。认对发行人不等于认对证券。

# %%
master = SecurityMaster()
master.add("Microsoft Corporation", "MSFT", "0000789019", aliases=["Microsoft Corp", "MSFT"])
master.add("Apple Inc.", "AAPL", "0000320193", aliases=["Apple Computer", "AAPL"])
master.add(
    "Meta Platforms Inc.", "META", "0001326801", aliases=["Facebook Inc", "Facebook", "META"]
)
master.add(
    "Alphabet Inc.",
    "GOOGL",
    "0001652044",
    aliases=["Google Inc", "Google LLC", "Google", "GOOGL"],
)
master.add("Alphabet Inc. Class C", "GOOG", "0001652044", aliases=["GOOG"])

master.entities

# %%
queries = [
    ("Microsoft Corporation", "0000789019"),
    ("Facebook", None),
    ("Google LLC", None),
    ("MSFT", None),
    ("GOOG", None),
    ("Palantir Technologies", None),
]
pl.DataFrame(
    [{"query": query, "cik": cik, **master.resolve(query, cik=cik)} for query, cik in queries]
)

# %% [markdown]
# 无论字符串相似度还是嵌入都无法可靠解决的两个名称（一个旧名和一个子公司品牌），现在可通过别名查表确定匹配。主表中没有对应实体的名称则明确返回未解决，不会被挂到最近的候选名下。这就是别名表的意义：它把三类失败中的两类从打分变成查表，也让第三类暴露出来。`GOOG` 在别名阶段即对应到自己的 C 类记录，不会误配到仅差一个字母的 A 类代码。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. 尽量按标识符匹配，并明确其优先顺序。CIK 或 LEI 长期标识同一实体；股票代码仅在某时点标识某项挂牌证券，且可能被重新分配。始终只用股票代码连接，迟早会把两家公司混在一起。
# 2. 先规范化，再打分。各候选名称普遍含有法定后缀与标点。保留这些部分会抬高与各候选的分数，压缩本应由评分衡量的差别。
# 3. 应用带标注的样本实测接受阈值，且纳入根本没有正确答案的样本。对于任何输入，评分器都会返回最近的候选。只有无正确答案的样本才能检验阈值是否足够高，能否拒绝参考名单之外的名称。
# 4. 模糊评分比较拼写，嵌入比较语义，因此嵌入能够找回模糊匹配难以处理的缩写和改写。对于更名和子公司关系，它无法可靠还原；这些情形的得分与明显误配重叠，任何阈值都分不开。
# 5. 更名和母子公司关系是公司沿革的事实，不能从字符串中读出。要正确反映这些关系，就应将其连同有效日期记录在别名表。前述各阶段的目的只是减少必须人工记录的工作量，无法取代这项记录。
# 6. 错配比漏配更糟。未匹配的行是看得见的缺口；错配却将一家公司的数据接到另一家公司的收益上，污染所有后续统计量且没有提示。
