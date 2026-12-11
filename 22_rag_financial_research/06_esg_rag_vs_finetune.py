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
# <a id="esg-screening-and-rag-implemented-classifier-vs-interface-contract"></a>
#
# # ESG 筛选与 RAG：实际实现的分类器与待实现的接口约定
#
# **Docker 镜像**：`ml4t-gpu`
#
# **对应书中内容**：第 22 章第 22.8 节（应用与策略选择）。
#
# 本笔记本比较两种 ESG 分析方法，其中一种已实际实现。
#
# 1. **关键词筛选加预训练情感模型。** 已实现并运行：先用一份 ESG 关键词清单筛选新闻标题，再用第二份清单标记 E（环境）、S（社会）或 G（治理）类别，最后用 FinBERT 评分。每条标题生成一行结果，可供因子模型直接使用。
# 2. **RAG 助手。** 本例只记录这类助手应该满足的接口约定：给出叙述性答案、引用具体的原文片段，并在证据不足时明确弃答。由此可以比较两种方法的输出类型，无须虚构基准测试结果。
#
# 筛选流程在本例中自然揭示了自身最主要的局限。第 2 节对此进行度量：在彭博新闻档案中，标称筛选“ESG 相关”标题的关键词规则，选出来的几乎全是环境新闻。筛选器本身的两个特性解释了很大一部分原因，即选择哪些词，以及分类时先检查哪类词。
#
# **学习目标**
#
# 完成本笔记本后，你将能够：
#
# - 用实际测量说明固定分类体系的代价。
# - 衡量关键词筛选器实际选出了什么，并指出筛选器的哪些特性造成了这样的类别构成。
# - 将模型推断成本与一次性的加载成本分开。
# - 说明 RAG 系统的输出在与分类器比较之前，必须满足怎样的证据要求。
#
# **预备知识**：需要彭博金融新闻档案（`data/alternative/news/bloomberg/`）。这里没有生成 RAG 回答。

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 环境设置

# %%
# 中文说明
# ESG 分析：RAG 与微调，对比分类与检索两种方法。
"""ESG Analysis: RAG vs Fine-Tuning - Comparing classification and retrieval approaches."""

import hashlib
import json
import time

import plotly.graph_objects as go

# 导入核心依赖
import polars as pl
import torch
from plotly.subplots import make_subplots
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
from transformers.utils import logging as transformers_logging

# ML4T 配置
from data import load_bloomberg_news
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

transformers_logging.set_verbosity_error()

# %% tags=["parameters"]
MAX_HEADLINES = 0  # 需要分类的标题总数；取 0 表示使用 3 * PER_CATEGORY
MAX_QUESTIONS = 0
PER_CATEGORY = 7  # 当 MAX_HEADLINES 为 0 时，每个类别的默认样本数
SEED = 42
REQUIRE_GPU = True
FINBERT_MODEL = "ProsusAI/finbert"
FINBERT_REVISION = "4556d13015211d73dccd3fdd39d39232506f3e43"

# %%
set_global_seeds(SEED)
if REQUIRE_GPU and not torch.cuda.is_available():
    raise RuntimeError("FinBERT inference requires the ml4t-gpu service with CUDA.")
INFERENCE_DEVICE = 0 if torch.cuda.is_available() else -1
# 显示文字：FinBERT 设备：`{('cuda:0' if INFERENCE_DEVICE == 0 else 'cpu')}`
print(f"FinBERT device: {'cuda:0' if INFERENCE_DEVICE == 0 else 'cpu'}")

# %% [markdown]
# <a id="2-what-the-keyword-screen-actually-selects"></a>
#
# ## 2. 关键词筛选器实际上选出了什么？
#
# 筛选器使用两份关键词清单。第一份决定某条标题是否总体上与 ESG 有关；第二份将入选标题分入环境、社会或治理类别。两份清单见下方。在抽样之前，要把第二份清单应用于整个入选池，因为样本池的构成决定了抽样能展现什么。

# %%
news_df = load_bloomberg_news()
required_columns = {"timestamp", "headline"}
missing_columns = required_columns - set(news_df.columns)
if missing_columns:
    raise ValueError(f"Bloomberg news loader violates canonical schema: missing {missing_columns}.")

ESG_SELECTION_PATTERN = (
    r"(?i)(climate|carbon|emission|sustain|ESG|renewable|diversity|governance|environmental"
    r"|green.bond|pollution|social.responsibility|net.zero|solar|wind.energy|deforestation"
    r"|water.scarcity|labor.rights|board.independence|executive.compensation)"
)
esg_news = (
    news_df.filter(pl.col("headline").str.contains(ESG_SELECTION_PATTERN))
    .filter(pl.col("headline").str.len_chars() > 30)
    .sort(["timestamp", "headline"], descending=[True, False])
)
# 显示文字：档案时间范围：`{news_df['timestamp'].min():%Y-%m-%d}` 至 `{news_df['timestamp'].max():%Y-%m-%d}`
print(
    f"Archive spans {news_df['timestamp'].min():%Y-%m-%d} to {news_df['timestamp'].max():%Y-%m-%d}"
)
# 显示文字：档案中的标题数：`{news_df.height:,}`
print(f"Headlines in archive: {news_df.height:,}")
# 显示文字：ESG 规则筛出的标题数：`{esg_news.height:,}`
print(f"Headlines the ESG screen selects: {esg_news.height:,}")


# %% [markdown]
# <a id="the-e-s-and-g-taxonomy"></a>
#
# ### E、S、G 三类标签
#
# 第二份关键词清单将入选的每一条标题分到一个类别。清单采用分析师首先会想到的那些词，匹配顺序也很重要：先检查环境，再检查社会，最后检查治理。因此，一条关于董事会气候政策的标题会归入环境类。


# %%
ESG_CATEGORY_TERMS = {
    "Environmental": [
        "carbon",
        "emission",
        "environmental",
        "environment",
        "solar",
        "sustainab",
        "net-zero",
        "net zero",
        "climate",
        "renewable",
        "wind",
        "pollution",
        "deforestation",
        "water scarcity",
        "green bond",
        "clean energy",
    ],
    "Social": [
        "worker",
        "safety",
        "labor",
        "labour",
        "diversity",
        "data breach",
        "customer",
        "human rights",
        "community",
        "social responsibility",
    ],
    "Governance": [
        "board",
        "ceo",
        "chief executive",
        "compensation",
        "shareholder",
        "governance",
        "audit",
        "disclosure",
    ],
}


def categorize_esg(text: str) -> str:
    # 中文说明
    # 根据关键词分配单一 ESG 类别；均不匹配时标为“其他”（Other）。
    """Assign one ESG category by keyword, or Other when no term matches."""
    lowered = text.lower()
    for category, terms in ESG_CATEGORY_TERMS.items():
        if any(term in lowered for term in terms):
            return category
    return "Other"


# %% [markdown]
# <a id="what-the-pool-contains"></a>
#
# ### 入选池中有什么？
#
# 在抽取任何标题之前，对全部入选标题应用这套分类规则。


# %%
esg_news = esg_news.with_columns(
    pl.col("headline").map_elements(categorize_esg, return_dtype=pl.String).alias("category")
)
pool_counts = esg_news.group_by("category").len().sort("len", descending=True)
pool_counts

# %% [markdown]
# 这套筛选器名为 ESG 筛选器，选出的却几乎全是环境新闻。各类标题的数量相差悬殊，社会类和治理类加起来，与环境类相比也几乎可以忽略不计。
#
# 筛选器自身的两项特性解释了很大一部分差异，两者都能从上面的代码中直接看出。
#
# **初筛词表偏向环境类。** 环境类词项多是常见的单词，如 *climate*（气候）、*carbon*（碳）、*solar*（太阳能）、*renewable*（可再生）和 *emission*（排放）。标题只需包含其中一个，就满足了初筛的关键词条件。社会类和治理类词项则大多是必须完整出现在标题中的词组，如 *social responsibility*（社会责任）、*labor rights*（劳工权利）、*board independence*（董事会独立性）和 *executive compensation*（高管薪酬）。报道这些话题时，标题常用的是 *board*（董事会）、*pay*（薪酬）、*workers*（工人）和 *safety*（安全）这样的日常用词。分类词表能匹配其中一些词，但单凭这些词都过不了初筛。因此，一条用这些词描述劳资纠纷、又未命中任何初筛词项的标题，根本进不了分类环节。
#
# **同时命中多个类别时，分类器优先归入环境类。** 它先检查环境词，因此一条关于董事会气候政策的标题会归入环境类，而非治理类。
#
# 这不足以证明关键词筛选天然偏向环境类。要作出这一判断，既需要试用其他初筛词表，也需要一批经过独立标注的标题，本例两者都没有。本例能确定的是，筛选结果的类别构成取决于词表，失衡程度可能大到让筛选器名不副实，而只需做一次分组计数就能查出这种失衡。
#
# `MAX_HEADLINES` 规定整个样本的标题总数上限，名额在三个类别间尽量均分。因此，为快速测试设置的上限约束的是整次测试处理的标题数。
#
# 入选标题的类别构成也决定了抽样方式。按上述比例等概率抽取二十条标题，样本中绝大多数会是环境类，一条社会类或治理类标题都抽不到的概率超过一半。因此，下文采用分层抽样，从每类抽取相同数量的标题，让三类都出现在样本中。这样做本身就承认，仅靠初筛很难让社会类和治理类在样本中得到充分体现。

# %%
esg_categories = ("Environmental", "Social", "Governance")
if MAX_HEADLINES > 0:
    # 使用商与余数分配各类名额；即使总上限小于类别数，也只抽取上限指定的标题数，而不是每类至少抽一条。
    quota, extra = divmod(MAX_HEADLINES, len(esg_categories))
    quotas = [quota + (1 if index < extra else 0) for index in range(len(esg_categories))]
else:
    quotas = [PER_CATEGORY] * len(esg_categories)

selected_headlines = pl.concat(
    [
        group.sample(min(quota, group.height), seed=SEED)
        for category, quota in zip(esg_categories, quotas, strict=True)
        if quota and (group := esg_news.filter(pl.col("category") == category)).height
    ]
).sort(["timestamp", "headline"], descending=[True, False])
ESG_HEADLINES = selected_headlines["headline"].to_list()
selection_sha256 = hashlib.sha256(
    "\n".join(
        f"{row['timestamp'].isoformat()}|{row['headline']}"
        for row in selected_headlines.iter_rows(named=True)
    ).encode()
).hexdigest()
# 显示文字：分层样本：`{len(ESG_HEADLINES)}` 条标题
print(f"Stratified sample: {len(ESG_HEADLINES)} headlines")
print(dict(selected_headlines.group_by("category").len().sort("category").iter_rows()))
# 显示文字：入选行的 SHA-256：`{selection_sha256}`
print(f"Selected-row SHA-256: {selection_sha256}")


# %% [markdown]
# <a id="sentiment-based-headline-classification"></a>
#
# ### 基于情感分析的标题分类
#
# 这里用 FinBERT 的情感判断作为代理指标。在生产环境中，会改用专门的 ESG 分类器（如 FinBERT-ESG），按更细的分类体系为标题输出类别。


# %% [markdown]
# <a id="load-the-sentiment-classifier"></a>
#
# ### 加载情感分类器
#
# 正式运行必须使用锁定版本的 FinBERT 快照。依赖缺失时直接报错，避免悄然更换模型，使报告的结果失去明确来源。


# %%
def load_finbert_pipeline():
    # 中文说明
    # 返回锁定版本的 FinBERT 情感分析流水线。
    """Return the pinned FinBERT sentiment pipeline."""
    tokenizer = AutoTokenizer.from_pretrained(
        FINBERT_MODEL,
        revision=FINBERT_REVISION,
        local_files_only=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        FINBERT_MODEL,
        revision=FINBERT_REVISION,
        local_files_only=True,
    )
    classifier = pipeline(
        "sentiment-analysis",
        model=model,
        tokenizer=tokenizer,
        device=INFERENCE_DEVICE,
    )
    return classifier, FINBERT_MODEL


# %% [markdown]
# <a id="classify-the-sample"></a>
#
# ### 对样本分类
#
# 运行 FinBERT，附加 E/S/G 标签，并分开记录加载和推断用时。若将一次性的权重加载时间计入吞吐量，得到的数值将高度依赖测量时所用的批量大小。在二十条标题的批次中，加载成本占主导；若按该数字规划夜间任务，估算可能相差一个数量级。


# %%
def classify_esg_headlines(headlines: list) -> pl.DataFrame:
    # 中文说明
    # 用 FinBERT 对标题分类，分别记录加载及推断耗时。
    """Classify headlines with FinBERT, timing the load and the inference apart."""
    load_start = time.time()
    classifier, model_used = load_finbert_pipeline()
    load_seconds = time.time() - load_start

    parameter_device = next(classifier.model.parameters()).device
    if REQUIRE_GPU and parameter_device.type != "cuda":
        raise RuntimeError(f"FinBERT parameters are on {parameter_device}, not CUDA.")
    # 显示文字：使用的情感模型：`{model_used}`，设备：`{parameter_device}`
    print(f"Sentiment model in use: {model_used} on {parameter_device}")

    inference_start = time.time()
    results = []
    for headline in headlines:
        result = classifier(headline[:512])[0]  # 截断至模型支持的最大长度
        results.append(
            {
                "headline": headline,
                "model": model_used,
                "category": categorize_esg(headline),
                "sentiment": result["label"],
                "confidence": result["score"],
            }
        )
    inference_seconds = time.time() - inference_start

    per_headline_ms = 1_000 * inference_seconds / max(len(headlines), 1)
    # 显示文字：加载模型：`{load_seconds:.2f}` 秒，每个进程只承担一次
    print(f"Model load:  {load_seconds:.2f}s, paid once per process")
    # 显示文字：推断：处理 `{len(headlines)}` 条标题耗时 `{inference_seconds:.2f}` 秒
    print(f"Inference:   {inference_seconds:.2f}s for {len(headlines)} headlines")
    # 显示文字：每条 `{per_headline_ms:.1f}` 毫秒，每秒 `{len(headlines) / inference_seconds:.0f}` 条
    print(
        f"             {per_headline_ms:.1f} ms each, {len(headlines) / inference_seconds:.0f} per second"
    )
    # 显示文字：在当前批量大小下，加载占总经过时间的 `{load_seconds / (load_seconds + inference_seconds):.0%}`；批量越大，这个占比越低。
    print(
        f"Load is {load_seconds / (load_seconds + inference_seconds):.0%} of the wall clock at "
        f"this batch size, and a smaller share of it at every larger one."
    )

    return pl.DataFrame(results).with_columns(
        pl.lit(per_headline_ms).alias("inference_ms_per_headline"),
        pl.lit(load_seconds).alias("model_load_seconds"),
    )


# %% [markdown]
# 每条标题产生一行结果，包含 ESG 类别、情感标签及置信度。这样的结构可以直接进入因子建模流程，这是分类方法相对于叙述性答案的结构优势，无论后者的文字写得多好。
# %%
# 运行分类
# 显示文字：=== 方法 A：使用预训练 FinBERT 推断 ===
print("=== Approach A: Pretrained FinBERT Inference ===\n")

classification_results = classify_esg_headlines(ESG_HEADLINES)
# 显示文字：分类结果：
print("\nClassification Results:")
classification_results

# %% [markdown]
# `confidence` 列是 FinBERT 对三种情感类别计算 softmax 后得到的分值。它并不等于预测标签正确的概率，也完全不能说明旁边的 ESG 类别有多可靠；该类别仅来自关键词匹配，没有附带任何不确定性估计。

# %% [markdown]
# <a id="approach-b-rag-interface-contract"></a>
#
# ## 方法 B：RAG 接口约定
#
# RAG 实现必须能用检索到的证据回答开放式问题，提供引用，并明确何时弃答。本笔记本只记录这些要求，不虚构回答、引文、置信度或延迟。

# %%
# 供 RAG 使用的 ESG 示例问题
ESG_QUESTIONS = [
    "Summarize the company's strategy for reducing Scope 2 emissions and list any stated targets.",
    "What key performance indicators does the company use to track progress on sustainability?",
    "Identify governance concerns related to executive compensation or board independence.",
]

if MAX_QUESTIONS > 0:
    ESG_QUESTIONS = ESG_QUESTIONS[:MAX_QUESTIONS]


# %% [markdown]
# <a id="declare-the-evidence-contract"></a>
#
# ### 声明证据要求
#
# 为每个问题规定实际运行的助手需要返回哪些证据；只有满足要求的输出才可纳入比较。


# %%
def build_rag_contract(questions: list[str]) -> pl.DataFrame:
    # 中文说明
    # 返回未来实际运行 RAG 时必须提供的验证字段。
    """Return validation fields required from a future live RAG run."""
    return pl.DataFrame(
        {
            "question": questions,
            "required_output": ["grounded narrative"] * len(questions),
            "required_evidence": ["source id + quoted span"] * len(questions),
            "required_checks": ["citation support + abstention"] * len(questions),
            "measured_here": [False] * len(questions),
        }
    )


# %% [markdown]
# 这里给出的是规格要求。`05_10k_rag_assistant` 实现了检索部分；在与上述分类器比较前，仍须实际生成回答，并就引用是否提供支持以及应否弃答进行评分。
# %%
# 运行 RAG 分析
# 显示文字：=== 方法 B：RAG 接口约定 ===
print("\n=== Approach B: RAG Interface Contract ===\n")

rag_contract = build_rag_contract(ESG_QUESTIONS)
# 显示文字：RAG 需要提供的证据：
print("\nRequired RAG evidence:")
rag_contract

# %% [markdown]
# `measured_here` 在每一行都为假。专门保留这一列，是为了让读者知道这张表列的是待满足的要求。

# %% [markdown]
# <a id="comparison-classification-vs-rag"></a>
#
# ## 对比：分类与 RAG
#
# 该表将已经实现的筛选流程，与未来 RAG 系统必须满足的要求分开列出。

# %%
# 构造比较表
comparison = pl.DataFrame(
    {
        "Dimension": [
            "Primary Output",
            "Scalability",
            "Flexibility",
            "Verifiability",
            "Knowledge Updates",
            "Latency",
            "Best Use Case",
        ],
        "Implemented Screening": [
            "Keyword category + sentiment label",
            "High (batch processing)",
            "Low (fixed taxonomy)",
            "Indirect (confidence)",
            "Update rules or replace model",
            "Measured here, load and inference apart",
            "Systematic factor construction",
        ],
        "RAG Contract": [
            "Requires narrative + citations",
            "Not measured here",
            "Open-ended by design",
            "Requires cited source spans",
            "Requires corpus provenance",
            "Not measured here",
            "Due-diligence interface specification",
        ],
    }
)

# 显示文字：=== 方法比较 ===
print("\n=== Approach Comparison ===\n")
comparison

# %% [markdown]
# “灵活性”这一行有本次运行的数字作支撑。第 2 节度量了固定分类体系的灵活性局限：筛选器无法按相称的比例选出社会或治理类标题，单纯调整关键词清单的顺序也无法做到。

# %% [markdown]
# <a id="decision-framework"></a>
#
# ## 决策框架
#
# 可根据以下框架选择合适的方法：
#
# | 问题 | 选择分类 | 选择 RAG |
# |----------|----------------------|------------|
# | 需要处理数以千计（1000s）的文档？ | **是** | 否 |
# | 需要数值时间序列？ | **是** | 否 |
# | 需要解释判断依据？ | 否 | **是** |
# | 需要追问？ | 否 | **是** |
# | 需要实时处理？ | **是** | 可能 |
# | 知识频繁变化？ | 否 | **是** |

# %%
# 性能对比
# 显示文字：=== 性能统计 ===
print("\n=== Performance Statistics ===\n")

# 分类统计
if classification_results.height > 0:
    # 显示文字：分类方法：
    print("Classification Approach:")
    # 显示文字：已处理的标题数：`{classification_results.height}`
    print(f"  Headlines processed: {classification_results.height}")
    # 显示文字：不同类别数：`{classification_results['category'].n_unique()}`
    print(f"  Unique categories: {classification_results['category'].n_unique()}")
    avg_confidence = classification_results["confidence"].mean()
    if avg_confidence is not None:
        # 显示文字：平均置信度：`{avg_confidence:.2%}`
        print(f"  Average confidence: {avg_confidence:.2%}")

# RAG 接口约定的满足状态
# 显示文字：RAG 接口约定：
print("\nRAG Contract:")
# 显示文字：已规定的问题数：`{rag_contract.height}`
print(f"  Questions specified: {rag_contract.height}")
# 显示文字：已生成的回答数：0
print("  Answers generated: 0")
# 显示文字：是否测量延迟：否
print("  Latency measured: No")

# %% [markdown]
# 样本中的三个 ESG 类别有两个之所以能够出现，是因为抽样时专门按类别分层纳入。

# %% [markdown]
# <a id="4-the-screen-in-two-pictures"></a>
#
# ## 4. 用两幅图查看筛选结果
#
# 抽取后的样本依设计在各类的数量相同，直接画其类别计数，看到的只会是分层设置。左图改为展示这些类别所来自的整个入选池；由于数量横跨三个数量级，使用对数轴。右图则显示分层样本的 FinBERT 情感分类结果。

# %%
category_counts = classification_results.group_by("category").len().sort("len", descending=True)
sentiment_counts = classification_results.group_by("sentiment").len().sort("len", descending=True)

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Selected pool by category", "Sentiment in the stratified sample"),
    horizontal_spacing=0.16,
)
fig.add_trace(
    go.Bar(
        x=pool_counts["category"],
        y=pool_counts["len"],
        marker_color=COLORS["blue"],
        text=pool_counts["len"],
        textposition="outside",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Bar(
        x=sentiment_counts["sentiment"],
        y=sentiment_counts["len"],
        marker_color=COLORS["amber"],
        text=sentiment_counts["len"],
        textposition="outside",
    ),
    row=1,
    col=2,
)
# 显示文字：ESG 关键词筛出了什么？FinBERT 怎样给样本评分？
fig.update_layout(
    title="What the ESG keyword screen selects, and how FinBERT scores a sample",
    height=430,
    showlegend=False,
    margin=dict(t=90),
)
# 显示文字：标题数（对数刻度）
fig.update_yaxes(title_text="Headlines (count, log scale)", type="log", row=1, col=1)
# 显示文字：标题数
fig.update_yaxes(title_text="Headlines (count)", row=1, col=2)
# 显示文字：两幅柱状图。左图以对数计数轴展示入选池的 ESG 类别分布，环境类标题数比其他类别高出一个数量级以上。未分类、治理和社会依次数量更少，远低于环境类。右图用线性轴展示分层样本中的情感分类，中性最多，正面次之，负面略低于正面。
show_plotly_with_alt(
    fig,
    "Two bar panels. Left, the selected pool by ESG category on a logarithmic count axis: "
    "the environmental bar runs off the top of the others by more than an order of "
    "magnitude, with uncategorised, governance and social following far below it in that "
    "order. Right, sentiment over the stratified sample on a linear axis: neutral is the "
    "tallest bar, positive next, negative slightly below it.",
)

# %%
# 显示文字：=== ESG 分析方法比较汇总 ===
print("\n=== ESG Analysis Comparison Summary ===")
# 显示文字：分类：`{classification_results.height}` 条标题 → 数值分数
print(f"Classification: {classification_results.height} headlines -> numeric scores")
# 显示文字：RAG：`{rag_contract.height}` 项问题规格 → 尚未生成回答
print(f"RAG: {rag_contract.height} question contracts -> no generated answers")
# 显示文字：比较边界：须先运行能够提供引用的 RAG 系统并评估其输出，再比较绩效
print("\nBoundary: execute and evaluate a cited RAG producer before comparing performance")

# %%
completion_record = {
    "selected_rows_sha256": selection_sha256,
    "headlines": classification_results.height,
    "rag_questions": rag_contract.height,
    "models": classification_results["model"].unique().sort().to_list(),
    "model_revision": FINBERT_REVISION,
    "device": "cuda" if INFERENCE_DEVICE == 0 else "cpu",
    "category_counts": category_counts.to_dicts(),
    "sentiment_counts": sentiment_counts.to_dicts(),
}
print(f"COMPLETION_RECORD={json.dumps(completion_record, sort_keys=True)}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **给关键词筛选器命名之前，先检查它实际上选中了什么。** 第 2 节对全部入选标题分类，发现这里的筛选器明显偏向环境新闻，足以使“ESG”这个名称产生误导。筛选器自身有两个清楚可见的原因：环境词多为常见单词，社会及治理词却多为必须完整匹配的词组；同时命中多个类别时，分类器又优先归为环境。若要判断关键词筛选方法普遍是否如此，需要其他词表及独立标签，本例无法回答。但发现当前失衡只需一次分组计数。
#
# 2. **样本的覆盖受样本池限制。** 从这个池中均匀抽取二十条，环境类很可能占绝大多数，社会类与治理类则很可能一条也没有。分类器之所以同时看到了三类，是因为采用了分层抽样。必须披露这项人为干预，因为所得类别数量此时反映的是抽样方案，不能用来代表新闻本身的构成。
#
# 3. **将加载时间与推断时间分开。** 在这个批量大小下，一次性加载权重占总耗时的很大一部分。如果混合计算吞吐量，测到的主要是批量大小带来的影响，而不单是模型的推断速度。
#
# 4. **分类能输出可直接用于组合研究的数据。** 这是保留这种方法的理由：每篇文档对应一行，带有标签与分数，能直接输入因子模型；叙述性回答再有据可查，也无法原样接入这种结构。
#
# 5. **本例的 RAG 部分仅定义接口约定。** 没有生成答案，因此也没有报告该方法的延迟、质量或性能比较。`05_10k_rag_assistant` 已实现检索部分；引用与弃答检查见 `04_ragas_evaluation`。
#
# **下一步**：[机构持仓图 `07_institutional_holdings_graph`](07_institutional_holdings_graph.ipynb) 从 13F 申报文件构建图结构特征。
#
# **对应书中内容**：第 22.8 节关于 RAG 与微调之间选择的讨论。
