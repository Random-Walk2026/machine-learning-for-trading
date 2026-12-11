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
# <a id="vector-rag-vs-graph-rag-real-holdings-benchmark"></a>
#
# # 向量 RAG 与图 RAG：真实持仓检索基准
#
# **第 23 章：金融人工智能中的知识图谱**
#
# **Docker 镜像**：`ml4t-gpu`
#
# 本篇使用第 23 章贯穿全章的真实 13F 持仓语料，对比图检索与基于嵌入的检索。
#
# **学习目标**：
# - 根据真实机构持仓构建基准，避免使用虚构的提示词
# - 在直接查询和多实体问题上比较图检索与向量检索
# - 使用同一语料衡量支持证据召回率与检索上下文的 token 预算
#
# **教材对应内容**：第 23 章第 23.3 节（通过图 RAG 实现确定性关系推理）
#
# **先修内容**：需要以下笔记本写出的 13F 结果文件：
# `data/equities/positioning/13f_download.py`（文件缺失时请先运行它）。向量基准需要 `sentence-transformers`，所有结果均从实际检索取得。

# %%
# 中文说明
# 在真实 13F 持仓数据上比较结构化检索与嵌入检索。
"""Compare structured and embedding retrieval on real 13F holdings."""

from __future__ import annotations

import hashlib
import json
import logging
import warnings
from dataclasses import dataclass
from enum import Enum
from math import ceil

warnings.filterwarnings(
    "ignore",
    category=SyntaxWarning,
    message=r"'return' in a 'finally' block",
)

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
from sentence_transformers import SentenceTransformer

from data import load_institutional_holdings_13f
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# %% tags=["parameters"]
MAX_STOCKS = 250
TOP_K_VECTOR = 10
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BENCHMARK_CUTOFF = "2026-02-17"

# %% [markdown]
# <a id="1-load-real-holdings-data"></a>
#
# ## 1. 加载真实持仓数据

# %%
holdings_df = load_institutional_holdings_13f()
required_columns = {
    "cik",
    "company_name",
    "issuer",
    "cusip",
    "filing_date",
    "value_thousands",
    "shares",
}
assert required_columns <= set(holdings_df.columns)
assert holdings_df.filter(pl.any_horizontal(pl.col(list(required_columns)).is_null())).is_empty()
# 显示文字：从 13F 加载器读取 `{len(holdings_df)}` 行原始持仓数据
print(f"Loaded {len(holdings_df)} raw holdings rows from the 13F loader")
holdings_df = holdings_df.with_columns(
    pl.col(["company_name", "issuer"]).str.replace_all(r"\s+", " ").str.strip_chars()
)

# %% [markdown]
# <a id="point-in-time-position-snapshot"></a>
#
# ### 指定时点的持仓快照
#
# 按固定的基准截止时间筛选合资格申报，对每个机构与证券组合仅保留最新披露的记录。
#
# 数据源保留了旧字段名 `value_thousands`，但 2022 年之后的 SEC 申报以美元报告这些持仓市值。因此文档文本保留原数值，缩放因子为 1，并标明单位为美元。

# %%
documents_df = (
    holdings_df.filter(pl.col("filing_date") <= pl.lit(BENCHMARK_CUTOFF).str.to_date())
    .group_by("cik", "company_name", "issuer", "cusip", "filing_date")
    .agg(
        pl.sum("value_thousands").alias("value_thousands"),
        pl.sum("shares").alias("shares"),
    )
    .sort("filing_date", descending=True)
    .unique(subset=["cik", "cusip"], keep="first", maintain_order=True)
    .with_columns(
        pl.concat_str(["cik", "cusip", "filing_date"], separator="|").alias("doc_id"),
        pl.format(
            "Institution {} reported holding {} shares of {} (CUSIP {}) "
            "with a reported value of ${} on {}.",
            pl.col("company_name"),
            pl.col("shares"),
            pl.col("issuer"),
            pl.col("cusip"),
            pl.col("value_thousands"),
            pl.col("filing_date"),
        ).alias("document_text"),
    )
)
assert documents_df.select(pl.struct(["cik", "cusip"]).is_duplicated().sum()).item() == 0
assert documents_df["filing_date"].max().isoformat() <= BENCHMARK_CUTOFF
snapshot_row_count = len(documents_df)

# %% [markdown]
# <a id="benchmark-universe"></a>
#
# ### 基准评测的证券范围
#
# 先将语料整理为每个机构－股票组合一条持仓记录，再对股票排名。


# %%
top_stocks = (
    documents_df.group_by("issuer")
    .agg(pl.sum("value_thousands").alias("total_value"))
    .sort("total_value", descending=True)
    .head(MAX_STOCKS)
)
documents_df = documents_df.filter(pl.col("issuer").is_in(top_stocks["issuer"].implode()))

top_institutions = (
    documents_df.group_by("company_name")
    .agg(pl.sum("value_thousands").alias("total_value"))
    .sort("total_value", descending=True)
)

# 显示文字：基准截止时间：`{BENCHMARK_CUTOFF}`
print(f"Benchmark cutoff: {BENCHMARK_CUTOFF}")
# 显示文字：基准语料行数：`{len(documents_df)}` 条最新机构－股票持仓
print(f"Benchmark corpus rows: {len(documents_df)} latest institution-stock positions")
print(f"Institutions: {documents_df['company_name'].n_unique()}")
print(f"Stocks: {documents_df['issuer'].n_unique()}")

# %% [markdown]
# <a id="2-benchmark-question-set"></a>
#
# ## 2. 基准问题集


# %%
class QueryKind(Enum):
    # 中文说明
    # RAG 对比基准中的问题类型。
    """Types of benchmark questions for RAG comparison."""

    HOLDERS = "holders"
    CO_OWNERS = "co_owners"
    HOLDINGS = "holdings"


# %% [markdown]
# <a id="benchmark-question-contract"></a>
#
# ### 基准问题的数据约定


# %%
@dataclass
class BenchmarkQuestion:
    # 中文说明
    # 一条基准问题，以及回答它所需的预期支持文档。
    """A single benchmark question with expected support documents."""

    text: str
    kind: QueryKind
    issuer: str | None = None
    issuer_2: str | None = None
    institution: str | None = None
    support_doc_ids: tuple[str, ...] = ()


# %% [markdown]
# <a id="question-generators"></a>
#
# ### 问题生成器
#
# 根据真实持仓数据生成基准问题，并记录应当召回的支持文档 ID，以便衡量召回率。


# %%
def make_holders_question(issuer: str) -> BenchmarkQuestion:
    # 中文说明
    # 构建“谁持有这只股票？”的问题，并给出预期支持记录。
    """Build a 'who holds this stock?' question with expected support rows."""
    support = (
        documents_df.filter(pl.col("issuer") == issuer)
        .sort("value_thousands", descending=True)
        .head(5)["doc_id"]
        .to_list()
    )
    return BenchmarkQuestion(
        text=f"Which institutions held {issuer}?",
        kind=QueryKind.HOLDERS,
        issuer=issuer,
        support_doc_ids=tuple(support),
    )


# %% [markdown]
# <a id="institution-holdings-questions"></a>
#
# #### 机构持仓问题


# %%
def make_holdings_question(institution: str) -> BenchmarkQuestion:
    # 中文说明
    # 构建“这家机构持有哪些证券？”的问题，并给出预期支持记录。
    """Build a 'what does this institution hold?' question with expected support rows."""
    support = (
        documents_df.filter(pl.col("company_name") == institution)
        .sort("value_thousands", descending=True)
        .head(5)["doc_id"]
        .to_list()
    )
    return BenchmarkQuestion(
        text=f"What were {institution}'s largest holdings?",
        kind=QueryKind.HOLDINGS,
        institution=institution,
        support_doc_ids=tuple(support),
    )


# %% [markdown]
# <a id="co-ownership-questions"></a>
#
# #### 共同持仓问题


# %%
def make_coowners_question(issuer_1: str, issuer_2: str) -> BenchmarkQuestion:
    # 中文说明
    # 构建“谁同时持有这两只股票？”的问题，并给出预期支持记录。
    """Build a 'who holds both stocks?' question with expected support rows."""
    holders_1 = set(
        documents_df.filter(pl.col("issuer") == issuer_1)["company_name"].unique().to_list()
    )
    holders_2 = set(
        documents_df.filter(pl.col("issuer") == issuer_2)["company_name"].unique().to_list()
    )
    shared_institutions = sorted(holders_1 & holders_2)

    support_rows = documents_df.filter(
        pl.col("company_name").is_in(shared_institutions)
        & pl.col("issuer").is_in([issuer_1, issuer_2])
    ).sort(["company_name", "value_thousands"], descending=[False, True])
    support = support_rows["doc_id"].head(6).to_list()

    return BenchmarkQuestion(
        text=f"Which institutions held both {issuer_1} and {issuer_2}?",
        kind=QueryKind.CO_OWNERS,
        issuer=issuer_1,
        issuer_2=issuer_2,
        support_doc_ids=tuple(support),
    )


# %%
top_issuers = top_stocks["issuer"].head(4).to_list()
benchmark_questions = [
    make_holders_question(top_issuers[0]),
    make_holders_question(top_issuers[1]),
    make_coowners_question(top_issuers[0], top_issuers[1]),
    make_coowners_question(top_issuers[0], top_issuers[2]),
]
benchmark_questions.extend(
    make_holdings_question(institution)
    for institution in top_institutions["company_name"].head(3).to_list()
)

# 显示文字：基准问题数：`{len(benchmark_questions)}`
print(f"Benchmark questions: {len(benchmark_questions)}")
for question in benchmark_questions:
    print("-", question.text)

# %% [markdown]
# <a id="3-graph-retrieval"></a>
#
# ## 3. 图检索
#
# 这里的图检索是确定性的结构化查询，相当于一个已知正确答案的参照（oracle）。它用定义标准支持证据集的同一组关系谓词回答每个问题，按构造必然返回精确匹配的记录。因此它是结构化数据库基准，并未作为一个需要克服语义歧义的模型同向量搜索竞争。这一比较考察显式关系表示相比嵌入相似度能带来什么，而非哪种模型“更聪明”。


# %%
def graph_retrieve(question: BenchmarkQuestion) -> list[str]:
    # 中文说明
    # 使用结构化持仓筛选条件返回精确匹配的支持记录。
    """Return exact support rows using structured holdings filters."""
    if question.kind == QueryKind.HOLDERS:
        rows = (
            documents_df.filter(pl.col("issuer") == question.issuer)
            .sort("value_thousands", descending=True)
            .head(5)
        )
        return rows["doc_id"].to_list()

    if question.kind == QueryKind.HOLDINGS:
        rows = (
            documents_df.filter(pl.col("company_name") == question.institution)
            .sort("value_thousands", descending=True)
            .head(5)
        )
        return rows["doc_id"].to_list()

    holders_1 = set(
        documents_df.filter(pl.col("issuer") == question.issuer)["company_name"].unique().to_list()
    )
    holders_2 = set(
        documents_df.filter(pl.col("issuer") == question.issuer_2)["company_name"]
        .unique()
        .to_list()
    )
    shared = sorted(holders_1 & holders_2)
    rows = documents_df.filter(
        pl.col("company_name").is_in(shared)
        & pl.col("issuer").is_in([question.issuer, question.issuer_2])
    ).sort(["company_name", "value_thousands"], descending=[False, True])
    return rows["doc_id"].head(6).to_list()


# %% [markdown]
# <a id="graph-token-budget"></a>
#
# ### 图检索的 token 预算
#
# 将选定的四个字段用分隔符连接，再使用与向量检索相同的粗略词数换算因子，估计结构化记录响应的 token 成本。统一的是估算方法。两种检索返回的行数仍不同，而且每行写出的字段也不同，第 6 节将前两项差异与格式差异分开讨论。两个数字都不是分词器精确计数。


# %%
def graph_token_budget(doc_ids: list[str]) -> int:
    # 中文说明
    # 估计结构化图记录的 token 预算。
    """Estimate the token budget for structured graph rows."""
    if not doc_ids:
        return 0
    rows = documents_df.filter(pl.col("doc_id").is_in(doc_ids)).select(
        pl.concat_str(
            ["company_name", "issuer", "value_thousands", "filing_date"],
            separator=" | ",
        ).alias("row_text")
    )
    return sum(ceil(len(text.split()) * 1.3) for text in rows["row_text"].to_list())


# %% [markdown]
# <a id="4-vector-retrieval"></a>
#
# ## 4. 向量检索

# %%
assert torch.cuda.is_available(), "Production embedding inference requires CUDA"
encoder = SentenceTransformer(EMBEDDING_MODEL, device="cuda")
assert encoder.device.type == "cuda"
# 显示文字：嵌入计算设备：`{encoder.device}`（`{torch.cuda.get_device_name(0)}`）
print(f"Embedding device: {encoder.device} ({torch.cuda.get_device_name(0)})")
document_texts = documents_df["document_text"].to_list()
document_ids = documents_df["doc_id"].to_list()
document_embeddings = encoder.encode(
    document_texts,
    normalize_embeddings=True,
    show_progress_bar=False,
)


# %% [markdown]
# <a id="embedding-similarity-retrieval"></a>
#
# ### 按嵌入相似度检索


# %%
def vector_retrieve(question: BenchmarkQuestion, top_k: int = TOP_K_VECTOR) -> list[str]:
    # 中文说明
    # 用嵌入相似度检索最接近问题的持仓记录。
    """Retrieve the closest holdings rows by embedding similarity."""
    query_embedding = encoder.encode([question.text], normalize_embeddings=True)[0]
    scores = document_embeddings @ query_embedding
    top_indices = np.argsort(scores)[-top_k:][::-1]
    return [document_ids[idx] for idx in top_indices]


# %% [markdown]
# <a id="vector-token-budget"></a>
#
# ### 向量检索的 token 预算
#
# 向量检索返回用自然语言表述的持仓记录，图检索返回紧凑的结构化字段。两边用同一粗略因子将词数换算为 token。因此差值包含表示格式的影响，不能解读为使用分词器实测的推理成本差。


# %%
def vector_token_budget(doc_ids: list[str]) -> int:
    # 中文说明
    # 根据检索到的自由文本持仓记录估计 token 预算。
    """Estimate token budget from retrieved free-text holdings rows."""
    if not doc_ids:
        return 0
    texts = documents_df.filter(pl.col("doc_id").is_in(doc_ids))["document_text"].to_list()
    return sum(ceil(len(text.split()) * 1.3) for text in texts)


# %% [markdown]
# <a id="5-run-benchmark"></a>
#
# ## 5. 运行基准测试

# %%
rows: list[dict[str, object]] = []
for question in benchmark_questions:
    gold = set(question.support_doc_ids)
    assert gold, f"Question has no support rows: {question.text}"

    graph_doc_ids = graph_retrieve(question)
    vector_doc_ids = vector_retrieve(question)

    graph_recall = len(gold & set(graph_doc_ids)) / len(gold) if gold else 0.0
    vector_recall = len(gold & set(vector_doc_ids)) / len(gold) if gold else 0.0

    rows.append(
        {
            "question": question.text,
            "kind": question.kind.value,
            "system": "graph",
            "support_recall": graph_recall,
            "retrieved_docs": len(graph_doc_ids),
            "retrieval_tokens": graph_token_budget(graph_doc_ids),
        }
    )
    rows.append(
        {
            "question": question.text,
            "kind": question.kind.value,
            "system": "vector",
            "support_recall": vector_recall,
            "retrieved_docs": len(vector_doc_ids),
            "retrieval_tokens": vector_token_budget(vector_doc_ids),
        }
    )

results = pl.DataFrame(rows)
assert results.filter(pl.col("system") == "graph")["support_recall"].min() == 1.0

# %%
summary = (
    results.group_by("system")
    .agg(
        pl.mean("support_recall").alias("avg_support_recall"),
        pl.mean("retrieval_tokens").alias("avg_retrieval_tokens"),
        pl.mean("retrieved_docs").alias("avg_retrieved_docs"),
    )
    .sort("system")
)

by_kind = (
    results.group_by(["system", "kind"])
    .agg(
        pl.mean("support_recall").alias("avg_support_recall"),
        pl.mean("retrieval_tokens").alias("avg_retrieval_tokens"),
    )
    .sort(["kind", "system"])
)

# 显示文字：逐问题检查检索结果：
print("Per-question retrieval audit:")
results.select(
    "question",
    "kind",
    "system",
    "support_recall",
    "retrieved_docs",
    "retrieval_tokens",
)

# %% [markdown]
# 支持证据召回率衡量检索器能否找回在基准截止时点用来定义答案的记录。结构化查询与标准证据集使用相同谓词，因此其完全召回来自构造，不能视为实测模型优势。

# %% [markdown]
# <a id="6-headline-metrics-and-how-to-read-them"></a>
#
# ## 6. 核心指标及其解读
#
# 这两个数字中，一个是测量值，另一个是按定义应当成立的断言。结构化参照的谓词就是生成标准集的谓词，所以其召回率为 1。所谓系统间“差值”仅是用一减去向量检索召回率换个名字，只有向量一侧的结果需要估计。
#
# token 数值对应两个检索器各自实际返回内容的上下文预算，其中有三项差异。关系查询返回谓词匹配的 5 或 6 条记录，向量检索始终返回 `TOP_K_VECTOR` = 10 条，光是数量差异就足以让预算近乎减半。关系查询每行写四个字段，自然语言描述每行涉及六个字段，多了 `shares` 和 `cusip`。减去前两类影响，剩下的才是格式。下文按行计算可剔除数量差异，但仍包含字段差异。

# %%
graph_summary = summary.filter(pl.col("system") == "graph").row(0, named=True)
vector_summary = summary.filter(pl.col("system") == "vector").row(0, named=True)

recall_delta = graph_summary["avg_support_recall"] - vector_summary["avg_support_recall"]
token_reduction = 1.0 - (
    graph_summary["avg_retrieval_tokens"] / vector_summary["avg_retrieval_tokens"]
)
graph_per_row = graph_summary["avg_retrieval_tokens"] / graph_summary["avg_retrieved_docs"]
vector_per_row = vector_summary["avg_retrieval_tokens"] / vector_summary["avg_retrieved_docs"]
per_row_reduction = 1.0 - (graph_per_row / vector_per_row)

# 显示文字：真实数据对照
print("\nReal-data comparison")
# 显示文字：关系查询参照的支持证据召回率：`{graph_summary['avg_support_recall']:.2%}`（按构造确定）
print(
    f"Relational oracle support recall: {graph_summary['avg_support_recall']:.2%} (by construction)"
)
# 显示文字：向量检索的支持证据召回率：`{vector_summary['avg_support_recall']:.2%}`
print(f"Vector support recall:            {vector_summary['avg_support_recall']:.2%}")
# 显示文字：差值 `{recall_delta:.2%}` 只是一减去向量检索结果，并无额外含义
print(f"  the difference, {recall_delta:.2%}, is one minus the vector figure and nothing more")
# 显示文字：上下文预算：`{graph_summary['avg_retrieved_docs']:.1f}` 条结构化记录共 `{graph_summary['avg_retrieval_tokens']:.0f}` 个 token，对照 `{vector_summary['avg_retrieved_docs']:.1f}` 条自然语言记录的 `{vector_summary['avg_retrieval_tokens']:.0f}` 个 token（减少 `{token_reduction:.0%}`）
print(
    f"Context budget: {graph_summary['avg_retrieval_tokens']:.0f} tokens over "
    f"{graph_summary['avg_retrieved_docs']:.1f} structured rows against "
    f"{vector_summary['avg_retrieval_tokens']:.0f} over "
    f"{vector_summary['avg_retrieved_docs']:.1f} prose rows ({token_reduction:.0%} fewer)"
)
# 显示文字：每条召回记录分别为 `{graph_per_row:.0f}` 和 `{vector_per_row:.0f}` 个 token（减少 `{per_row_reduction:.0%}`），对应四个结构化字段与含六个字段的句子
print(
    f"  per retrieved row: {graph_per_row:.0f} against {vector_per_row:.0f} tokens "
    f"({per_row_reduction:.0%} fewer), which is the four structured fields against the "
    "six-field sentence"
)

# %% [markdown]
# <a id="retrieval-comparison-by-query-type"></a>
#
# ### 按查询类型比较检索效果
#
# 按问题类型同时比较支持证据召回率与估计的上下文预算。由于标准支持记录由同一组谓词定义，结构化方法是已知正确答案的参照。

# %%
query_kinds = ["holders", "co_owners", "holdings"]
kind_labels = ["Holder", "Co-owner", "Holdings"]
x = np.arange(len(query_kinds))
width = 0.36
graph_recalls = [
    by_kind.filter((pl.col("system") == "graph") & (pl.col("kind") == kind))[
        "avg_support_recall"
    ].item()
    for kind in query_kinds
]
vector_recalls = [
    by_kind.filter((pl.col("system") == "vector") & (pl.col("kind") == kind))[
        "avg_support_recall"
    ].item()
    for kind in query_kinds
]
graph_tokens = [
    by_kind.filter((pl.col("system") == "graph") & (pl.col("kind") == kind))[
        "avg_retrieval_tokens"
    ].item()
    for kind in query_kinds
]
vector_tokens = [
    by_kind.filter((pl.col("system") == "vector") & (pl.col("kind") == kind))[
        "avg_retrieval_tokens"
    ].item()
    for kind in query_kinds
]

# %% [markdown]
# <a id="render-support-and-context-panels"></a>
#
# #### 绘制证据召回与上下文面板

# %% [markdown]
# 将结构化参照的召回率画成参考线。各问题类型下它都固定为 1，无法取其他值。若画成柱形，会将定义性断言与测量值并排，诱使读者比较柱高。

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], constrained_layout=True)
# 显示文字：向量检索
axes[0].bar(x, vector_recalls, width * 1.4, label="Vector retrieval", color=COLORS["amber"])
# 显示文字：关系查询参照（按构造为 1）
axes[0].axhline(
    graph_summary["avg_support_recall"],
    color=COLORS["blue"],
    linestyle="--",
    linewidth=2,
    label="Relational oracle (1 by construction)",
)
axes[0].set_xticks(x, kind_labels)
# 显示文字：平均支持证据召回率
axes[0].set_ylabel("Average support recall")
axes[0].set_ylim(0, 1.15)
axes[0].legend(frameon=False, ncol=2, loc="upper center")

# 显示文字：结构化记录（匹配 5-6 行）
axes[1].bar(
    x - width / 2,
    graph_tokens,
    width,
    color=COLORS["blue"],
    label="Structured rows (5-6 matched)",
)
# 显示文字：自然语言记录（前 `{TOP_K_VECTOR}` 条）
axes[1].bar(
    x + width / 2,
    vector_tokens,
    width,
    color=COLORS["amber"],
    label=f"Prose rows (top {TOP_K_VECTOR})",
)
axes[1].set_xticks(x, kind_labels)
# 显示文字：平均检索 token 数
axes[1].set_ylabel("Average retrieval tokens")
# 显示文字：按各检索器实际返回内容估计的每个问题上下文预算
axes[1].set_title("Context budget per question, over each retriever's own payload", loc="left")
axes[1].set_ylim(0, max(vector_tokens) * 1.35)
axes[1].legend(frameon=False, ncol=2, loc="upper center")

# 显示文字：各类问题的支持证据召回率与理论上限
# 显示文字：以截止时点最新披露的持仓为基础生成的基准问题
add_message_title(
    axes[0],
    "Support recall by question kind, against the oracle ceiling",
    subtitle="Benchmark questions over the latest disclosed positions at the cutoff",
)
# 显示文字：两幅图上下排列，横轴共用三类问题。上图的柱形表示向量检索的平均支持证据召回率。召回率为 1 处的水平虚线表示关系查询参照的召回率。三类问题的柱高各不相同，均明显低于虚线。下图用成对的柱形表示每个问题的平均检索 token 数。在每一类问题中，结构化记录的柱高都约为自然语言记录的四分之一。每对柱形对应的返回内容不同：结构化检索返回匹配的 5 或 6 行，每行有四个字段；向量检索返回排名前十的记录，每行用一句话表述六个字段。
show_with_alt(
    fig,
    "Two stacked panels sharing three question-kind categories on the horizontal axis. Top: "
    "bars for vector retrieval's average support recall, well below a dashed horizontal "
    "reference line at one marking the relational oracle; the bars differ across the three "
    "kinds and none reaches the line. Bottom: paired bars of average retrieval tokens per "
    "question, the structured-row bar roughly a quarter the height of the prose-row bar in "
    "every category. The two bars cover different payloads: 5 or 6 matched rows of four "
    "fields against the top ten rows of a six-field sentence.",
)

# %% [markdown]
# <a id="machine-readable-completion-record"></a>
#
# ### 机器可读的完成记录

# %%
completion_record = {
    "embedding_device": str(encoder.device),
    "embedding_model": EMBEDDING_MODEL,
    "embedding_shape": list(document_embeddings.shape),
    "embedding_sha256": hashlib.sha256(document_embeddings.tobytes()).hexdigest(),
    "raw_rows": len(holdings_df),
    "snapshot_rows": snapshot_row_count,
    "corpus_rows": len(documents_df),
    "institutions": documents_df["company_name"].n_unique(),
    "stocks": documents_df["issuer"].n_unique(),
    "questions": len(benchmark_questions),
    "graph_support_recall": round(graph_summary["avg_support_recall"], 6),
    "vector_support_recall": round(vector_summary["avg_support_recall"], 6),
    "support_recall_delta": round(recall_delta, 6),
    "token_reduction": round(token_reduction, 6),
}
print("COMPLETION_RECORD=" + json.dumps(completion_record, sort_keys=True))

# %% [markdown]
# 结构化检索达到完全召回，是因为基准所需证据由它自己的谓词定义。上方断言强制检查这一点；若变更破坏了这种恒等关系，笔记本会停止，避免悄然给出失真的比较。真正需要衡量的是嵌入基准的表现，但基于十家机构生成的七个问题，无法确立实际生产环境中的准确度或成本。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **这项基准中只有一侧接受了实测。** 关系查询运行定义标准支持集的同一组谓词，因此每道问题的召回率均为 1，其结果完全由谓词定义。实际估计的是嵌入检索器能从相同记录的自然语言描述中找回多少证据。看向量那一列即可；两列之差没有提供额外信息。
#
# 2. **结构化参照仍然值得画出。** 这是显式关系表示天然能提供的结果，它的价值在于确定上限。若两种方法都需要估计，将是另一项成本更高的实验。
#
# 3. **token 数之差包含三重差异。** 关系一侧只返回谓词匹配的 5 或 6 行；向量一侧一律返回十行，因为单靠相似度排序没有何时停止的标准。每行关系记录为 `institution | issuer | value | date`，而每行自然语言记录还包含 `shares` 与 `cusip`。单是行数差异，预算就大致减半。上方的逐行数字仍同时含有额外字段和组织成句子的文字，本篇未将两者拆开。这三项都无法直接度量检索器的效率，两侧的数字也都不是分词器计数。
#
# 4. **向量检索在哪类问题上漏检，值得按问题类型细看。** 详见上方的逐题检查。一道持有人问题完全召回，另一道却完全漏掉，这更能反映发行人在语料中如何被命名，而非问题本身的难度。
#
# 5. **十家机构、七个问题。** 足以展示失败的形态，还不足以估计失败有多常见。
#
# **下一篇**：[`03_graph_rag_qa`](03_graph_rag_qa.ipynb) 将在这些查询上叠加只读的
# 自然语言转 Cypher 查询层。
