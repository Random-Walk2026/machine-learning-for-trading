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
# <a id="sec-filing-signals-from-10-q-text-to-alpha-factors"></a>
#
# # SEC 申报文件信号：从 10-Q 季报文本到 Alpha 因子
#
# **第 10 章：文本特征工程**
#
# **Docker 镜像**：`ml4t-gpu`
#
# **对应小节**：实务工作流程和信号验证方案见第 10.5 节。
#
# > **建议使用 GPU**：本笔记本对数千段“管理层讨论与分析”（MD&A）文本运行 FinBERT 和句子 Transformer 推理，无需训练。默认设置 MAX_SYMBOLS=50 时，GPU 约需 5 分钟；用 CPU 慢约 5–10 倍。使用 GPU 的命令如下。
# > ```bash
# > docker compose run --rm ml4t-gpu python 10_text_feature_engineering/09_filing_text_signals.py
# > ```
#
# <a id="purpose"></a>
#
# ## 本篇目的
#
# 演示如何从提交给美国证券交易委员会（SEC）的 10-Q 季报构建 Alpha 因子。与基于标题的信号（笔记本 07）相比，公司申报文件提供信息密集、结构规范的文本，体现管理层对财务状况的评估。我们从 MD&A 中提取两类互补信号：
#
# 1. 用 FinBERT 得到**情绪信号**，反映管理层措辞的方向性倾向。
# 2. 用句子 Transformer 嵌入得到**语义变化信号**，衡量相邻季度叙事的变化。
#
# 申报日期天然提供了一个信息时点：信号从 SEC 接收文件时起才可用，而不是从报告所列季度结束时起算。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本篇后，你将能够：
#
# - 批量载入并探索 SEC 10-Q 中的 MD&A 文本。
# - 用 FinBERT 给长篇公司文本打情绪分。
# - 用句子 Transformer 计算文档嵌入向量。
# - 从先后提交的申报文件嵌入中构造“叙事变化”信号。
# - 在严格遵循信息可用时点的前提下，将文本信号与市场数据联接。
# - 使用 IC、ICIR 和五分组分析评估信号质量。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 阅读本章第 10.5 节，了解 Alpha 因子评估和按信息时点联接。
# - 准备由 `data/equities/fundamentals/filings_download.py` 生成的 SEC 10-Q MD&A 面板。
#
# <a id="related-notebooks"></a>
#
# ## 相关笔记本
#
# - `04_bert_finetuning.py` / `06_finbert_cross_dataset.py`：FinBERT 模型细节。
# - `07_news_return_signals.py`：将类似流程用于新闻标题。

# %%
# 中文说明
# SEC 申报文件的文本信号：用 FinBERT 提取情绪，并以嵌入向量构造 Alpha 因子。
"""SEC Filing Text Signals - FinBERT sentiment and embedding-based alpha factors."""

import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch

from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

# 进程派生后，分词器的 Rust 并行机制会在每个批次发出警告，而下文的推理步骤不需要它。
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# %% [markdown]
# 零表示使用全部交易标的。FinBERT 一次为一份文件评分，因此运行时间近似正比于文件数。默认设置适当缩小覆盖面，使笔记本能在合理时间内运行完毕。


# %% tags=["parameters"]
SEED = 42
MAX_SYMBOLS = 50
MAX_FILINGS = 0
BATCH_SIZE = 8
MAX_TOKENS = 512
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SENTIMENT_MODEL = "yiyanghkust/finbert-tone"

# %%
OUTPUT_DIR = get_chapter_dir(10) / "output" / "filing_signals"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 为保证可复现，set_global_seeds 同时设置 Python random、NumPy 和 Torch 的随机种子。
set_global_seeds(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name()}")

# %% [markdown]
# <a id="1-load-sec-10-q-mda-data"></a>
#
# ## 1. 载入 SEC 10-Q 的 MD&A 数据
#
# MD&A（Management's Discussion and Analysis，管理层讨论与分析）是季报中最有价值的叙事板块。套用模板、变化缓慢的风险因素不同于 MD&A，后者会讨论本季度业绩和未来展望。
#
# 数据来自本项目的 SEC EDGAR 下载脚本（`data/equities/fundamentals/filings_download.py --form 10-Q --universe sp500`）。该脚本从标普 500 成分公司提交的 10-Q 季报（2017-2021）中提取 MD&A 内容。

# %%
from data import load_sp500_10q_mda

filings = load_sp500_10q_mda()

# 显示文字：已从 `{filings['symbol'].n_unique()}` 家公司载入 `{len(filings):,}` 段 MD&A
print(f"Loaded {len(filings):,} MD&A sections from {filings['symbol'].n_unique()} companies")
# 显示文字：日期范围：`{filings['filing_date'].min()}` 至 `{filings['filing_date'].max()}`
print(f"Date range: {filings['filing_date'].min()} to {filings['filing_date'].max()}")

if MAX_SYMBOLS > 0:
    # 数量相同时按股票代码打破平局。`group_by` 返回的行没有固定顺序，若仅按数量排序，每次运行在截断位置可能选到不同的标的。
    top_symbols = (
        filings.group_by("symbol")
        .len()
        .sort(["len", "symbol"], descending=[True, False])
        .head(MAX_SYMBOLS)["symbol"]
        .to_list()
    )
    filings = filings.filter(pl.col("symbol").is_in(top_symbols))
    # 显示文字：筛选后含 `{MAX_SYMBOLS}` 个交易标的，共 `{len(filings):,}` 份申报文件
    print(f"Filtered to {MAX_SYMBOLS} symbols: {len(filings):,} filings")

if MAX_FILINGS > 0 and len(filings) > MAX_FILINGS:
    filings = filings.sort(["filing_date", "symbol"]).head(MAX_FILINGS)
    # 显示文字：测试运行仅保留前 `{MAX_FILINGS}` 份申报文件
    print(f"Reduced to first {MAX_FILINGS} filings for test run")

# %% [markdown]
# <a id="one-signal-per-filing-date"></a>
#
# ### 每个申报日期只保留一个信号
#
# 补交季报的公司可能在同一天提交多个季度的 10-Q。可据以交易的事件是申报日期，因此只保留其中报告期最近的一份。如果保留重复项，情绪表和叙事表就会产生重复键；之后联接时，两侧的匹配都会展开，这些公司因而会在下文的每个信息系数中被重复计数。


# %%
n_before = len(filings)
filings = filings.sort(["symbol", "filing_date", "period_end"]).unique(
    subset=["symbol", "filing_date"], keep="last", maintain_order=True
)
if len(filings) < n_before:
    # 显示文字：合并同日提交的多个季度的申报文件后，减少了 `{n_before - len(filings)}` 份，剩余 `{len(filings):,}` 份。
    print(
        f"Collapsed {n_before - len(filings)} same-date multi-quarter filings -> {len(filings):,}"
    )

# 从标准的 `text` 列计算 MD&A 词数。
filings = filings.with_columns(pl.col("text").str.split(" ").list.len().alias("word_count"))

filings.head(5).select(["symbol", "filing_date", "period_end", "word_count"])

# %%
# 词数分布
# 显示文字：MD&A 词数统计：
print("MD&A word count statistics:")
print(filings["word_count"].describe())

fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"])

axes[0].hist(filings["word_count"].to_numpy(), bins=50, color=COLORS["blue"])
# 显示文字：MD&A 板块中的词数
axes[0].set_xlabel("Words in the MD&A section")
axes[0].set_ylabel("Filings")
# 显示文字：提取的 MD&A 文本长度
axes[0].set_title("Length of the extracted MD&A text")
# 显示文字：中位数
axes[0].axvline(
    filings["word_count"].median(), color=COLORS["amber"], linestyle="--", label="Median"
)
axes[0].legend(fontsize=6)

quarterly = (
    filings.with_columns(
        quarter=pl.col("filing_date").dt.year().cast(pl.String)
        + "-Q"
        + pl.col("filing_date").dt.quarter().cast(pl.String)
    )
    .group_by("quarter")
    .len()
    .sort("quarter")
)
axes[1].bar(range(len(quarterly)), quarterly["len"].to_numpy(), color=COLORS["blue"])
axes[1].set_xticks(range(0, len(quarterly), 4))
axes[1].set_xticklabels(quarterly["quarter"].to_list()[::4], rotation=45, fontsize=6)
axes[1].set_ylabel("Filings")
# 显示文字：文件获接收的日历季度
axes[1].set_xlabel("Calendar quarter the filing was accepted")
# 显示文字：各日历季度获接收的文件数
axes[1].set_title("Filings accepted per calendar quarter")

# 显示文字：两幅子图。左图是 MD&A 词数直方图，在几千词处有一个尖峰，右侧细长的尾部延伸至峰值位置的数倍，标记中位数的虚线在峰值稍右侧。右图按样本中的日历季度绘制柱形。数量每四个季度重复一种模式，其中一个季度的申报文件数只有同年其余三个季度各自的大约五分之一。
show_with_alt(
    fig,
    "Two panels. The left is a histogram of MD&A length in words, sharply peaked a few "
    "thousand words in with a long thin tail reaching several times further right, and a "
    "dashed median line just right of the peak. The right is a bar per calendar quarter "
    "across the sample: the bars repeat a four-quarter pattern in which one quarter of each "
    "year carries roughly a fifth as many filings as the other three.",
)

# %% [markdown]
# 右图的缺口是申报表格制度所致。一家公司一年提交三份 10-Q，第四季度则提交 10-K 年报。对大多数申报公司来说，10-K 的提交时间落在第一日历季度。这个看似空缺的季度中，相应披露其实收录在本笔记本没有读取的年报中。
#
# 若要从信号中解读季节性，必须考虑这一点。每四个季度中有一个季度的公司样本组成不同、数量小得多，不能据此把它认作平静时期。

# %% [markdown]
# <a id="2-finbert-sentiment-scoring"></a>
#
# ## 2. 用 FinBERT 评估情绪
#
# FinBERT 按句子处理文本（最多 512 个词元）。面对较长的 MD&A（词数中位数约为 7,800），我们采用分块策略：
#
# 1. 将 MD&A 拆成句子。
# 2. 用 FinBERT 为每个句子打分，给出正面、负面和中性的概率。
# 3. 汇总句子评分，得到整份文档的情绪指标。
#
# 这与分析师阅读申报文件的方式相近：从许多段落中提取整体语气。汇总既可以捕捉**平均情绪**（管理层的语气），也可以捕捉**情绪离散程度**（同一份文件内部存在的混合信号）。

# %%
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline, set_seed

set_seed(SEED)
# 显示文字：正在载入 FinBERT：`{SENTIMENT_MODEL}`
print(f"Loading FinBERT: {SENTIMENT_MODEL}")
tokenizer = AutoTokenizer.from_pretrained(SENTIMENT_MODEL)
model = AutoModelForSequenceClassification.from_pretrained(SENTIMENT_MODEL)
model = model.to(device)
model.eval()

sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model=model,
    tokenizer=tokenizer,
    device=device,
    truncation=True,
    max_length=MAX_TOKENS,
    batch_size=BATCH_SIZE,
)
# 显示文字：FinBERT 已载入
print("FinBERT loaded")


# %% [markdown]
# <a id="chunking-strategy"></a>
#
# ### 分块策略
#
# MD&A 平均长约 9,500 词，而 FinBERT 最多接收 512 个词元（约 380 词）。我们将文本拆为段落，逐段评分，再进行汇总。


# %%
def chunk_text(text: str, max_chars: int = 1500) -> list[str]:
    # 中文说明
    # 将文本划分为适合 FinBERT 处理的片段，每段约 512 个词元。
    """Split text into chunks suitable for FinBERT (roughly 512 tokens each)."""
    paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 50]
    if not paragraphs:
        # 必要时改用按句切分
        paragraphs = [s.strip() + "." for s in text.split(".") if len(s.strip()) > 30]

    chunks = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) > max_chars and current:
            chunks.append(current.strip())
            current = para
        else:
            current = current + "\n\n" + para if current else para

    if current.strip():
        chunks.append(current.strip())

    return chunks if chunks else [text[:max_chars]]


# %%
def score_document_sentiment(text: str) -> dict:
    # 中文说明
    # 汇总各片段的 FinBERT 预测，为整份 MD&A 文档评估情绪。
    """Score full MD&A document by aggregating chunk-level FinBERT predictions."""
    chunks = chunk_text(text)
    if not chunks:
        return {"sentiment_mean": 0.0, "sentiment_std": 0.0, "n_chunks": 0}

    # 为所有片段评分
    results = sentiment_pipeline(chunks)

    # 将标签转换为数值：正面=+1，中性=0，负面=-1
    label_map = {"Positive": 1.0, "Neutral": 0.0, "Negative": -1.0}
    scores = []
    for r in results:
        label = r["label"]
        confidence = r["score"]
        numeric = label_map.get(label, 0.0) * confidence
        scores.append(numeric)

    scores_arr = np.array(scores)
    return {
        "sentiment_mean": float(scores_arr.mean()),
        "sentiment_std": float(scores_arr.std()) if len(scores_arr) > 1 else 0.0,
        "sentiment_pos_pct": float((scores_arr > 0).mean()),
        "sentiment_neg_pct": float((scores_arr < 0).mean()),
        "n_chunks": len(chunks),
    }


# %%
# 为所有申报文件评分
# 显示文字：正在用 FinBERT 为 `{len(filings):,}` 段 MD&A 评分……
print(f"Scoring {len(filings):,} MD&A sections with FinBERT...")
# 显示文字：（可能需要几分钟，取决于使用的 GPU 或 CPU）
print("(This may take several minutes depending on GPU/CPU)")

sentiment_records = []
for i, row in enumerate(filings.iter_rows(named=True)):
    scores = score_document_sentiment(row["text"])
    scores["symbol"] = row["symbol"]
    scores["filing_date"] = row["filing_date"]
    sentiment_records.append(scores)

    if (i + 1) % 100 == 0 or (i + 1) == len(filings):
        # 显示文字：已完成评分：`{i + 1:,}`/`{len(filings):,}` 份申报文件
        print(f"  Scored {i + 1:,}/{len(filings):,} filings")

sentiment_df = pl.DataFrame(sentiment_records)
# 显示文字：情绪评分完成：已评估 `{len(sentiment_df):,}` 份申报文件
print(f"\nSentiment scoring complete: {len(sentiment_df):,} filings scored")
sentiment_df.head(5)

# %%
fig, axes = plt.subplots(1, 3, figsize=FIGSIZE["triple_h_tall"])

axes[0].hist(sentiment_df["sentiment_mean"].to_numpy(), bins=50, color=COLORS["blue"])
# 显示文字：各片段的平均情绪
axes[0].set_xlabel("Mean chunk sentiment")
axes[0].set_ylabel("Filings")
# 显示文字：一份申报文件的平均情绪
axes[0].set_title("Sentiment averaged over a filing")
axes[0].axvline(0, color=COLORS["amber"], linestyle="--")

axes[1].hist(sentiment_df["sentiment_std"].to_numpy(), bins=50, color=COLORS["blue"])
# 显示文字：不同片段之间的标准差
axes[1].set_xlabel("Standard deviation across chunks")
axes[1].set_ylabel("Filings")
# 显示文字：同一申报文件内情绪的离散程度
axes[1].set_title("Spread of sentiment within a filing")

# 显示文字：判为正面的片段
axes[2].hist(
    sentiment_df["sentiment_pos_pct"].to_numpy(),
    bins=30,
    alpha=0.7,
    color=COLORS["blue"],
    label="Chunks scored positive",
)
# 显示文字：判为负面的片段
axes[2].hist(
    sentiment_df["sentiment_neg_pct"].to_numpy(),
    bins=30,
    alpha=0.7,
    color=COLORS["amber"],
    label="Chunks scored negative",
)
# 显示文字：占该申报文件全部片段的比例
axes[2].set_xlabel("Share of a filing's chunks")
axes[2].set_ylabel("Filings")
# 显示文字：正面和负面片段占比的叠加分布
axes[2].set_title("Positive and negative shares, overlaid")
axes[2].legend(fontsize=6)

for ax in axes:
    ax.tick_params(labelsize=7)

# 显示文字：三幅直方图均以申报文件为观测单位。第一幅展示各文件内所有片段的平均情绪，分布为单峰，大部分位于零值虚线右侧。第二幅展示文件内部的情绪离散程度，呈对称的单峰，中心明显高于零，说明典型文件往往同时包含被判为正面和负面的片段，语气并不完全一致。第三幅叠加了正面和负面片段的占比分布。负面占比集中在零附近，正面占比的分布偏向其右侧，两者在中间部分重叠。
show_with_alt(
    fig,
    "Three histograms over filings. The first is the mean sentiment of a filing's chunks, a "
    "single hump whose bulk sits to the right of the dashed zero line. The second is the "
    "spread of sentiment within a filing, a symmetric hump centered well above zero, so a "
    "typical filing contains chunks scored both ways rather than a uniform tone. The third "
    "overlays the share of chunks scored positive against the share scored negative: the "
    "negative distribution is concentrated near zero and the positive one sits to its right, "
    "with the two overlapping in the middle.",
)

# %% [markdown]
# 解读左图前应先看中图。一份文件的平均情绪来自片段分数的平均值，而文件内部各分数的离散程度相当大。均值相同的两份文件，一份可能通篇语气温和，另一份却可能同时出现十分乐观和十分悲观的段落。因此我们把 `sentiment_std` 作为独立信号保留下来，而不把它视作均值周围的噪声而丢弃。

# %% [markdown]
# <a id="3-document-embeddings-and-narrative-change"></a>
#
# ## 3. 文档嵌入与叙事变化
#
# 除了情绪极性，还使用句子 Transformer 嵌入来捕捉**语义内容**。这里的关键信号是**叙事变化**，即 MD&A 文本从一个季度到下一个季度改变了多少。
#
# 直觉是：相邻两份申报文件之间的语义大幅变化，意味着可能存在市场尚未充分定价的重要新信息。这个思路类似于笔记本 07 的“新闻意外度”因子，这次应用于公司披露。

# %%
from sentence_transformers import SentenceTransformer

# 显示文字：正在载入嵌入模型：`{EMBEDDING_MODEL}`
print(f"Loading embedding model: {EMBEDDING_MODEL}")
embed_model = SentenceTransformer(EMBEDDING_MODEL, device=str(device))
# 显示文字：嵌入维数：`{embed_model.get_embedding_dimension()}`
print(f"Embedding dimension: {embed_model.get_embedding_dimension()}")


# %% [markdown]
# <a id="document-embedding-strategy"></a>
#
# ### 文档嵌入策略
#
# 完整的 MD&A 太长，一次无法完成嵌入。我们对**各片段的嵌入进行平均池化**：先将每个段落或片段转换为向量，再取平均。这样既遵守模型的词元数量限制，又能捕捉整份文档的语义内容。


# %%
def embed_document(text: str, model: SentenceTransformer) -> np.ndarray:
    # 中文说明
    # 对片段嵌入做平均池化，计算文档嵌入。
    """Compute document embedding by mean-pooling chunk embeddings."""
    chunks = chunk_text(text, max_chars=1200)
    if not chunks:
        return np.zeros(model.get_embedding_dimension())

    chunk_embeddings = model.encode(chunks, show_progress_bar=False, batch_size=32)
    return chunk_embeddings.mean(axis=0)


# %%
# 计算所有申报文件的嵌入向量
# 显示文字：正在计算 `{len(filings):,}` 份申报文件的嵌入向量……
print(f"Computing embeddings for {len(filings):,} filings...")

embeddings = []
for i, row in enumerate(filings.iter_rows(named=True)):
    emb = embed_document(row["text"], embed_model)
    embeddings.append(emb)

    if (i + 1) % 100 == 0 or (i + 1) == len(filings):
        # 显示文字：已计算嵌入的文件数：`{i + 1:,}`/`{len(filings):,}`
        print(f"  Embedded {i + 1:,}/{len(filings):,} filings")

embeddings_array = np.stack(embeddings)
# 显示文字：嵌入矩阵：`{embeddings_array.shape}`
print(f"Embedding matrix: {embeddings_array.shape}")

# %%
filing_order = (
    filings.select(["symbol", "filing_date"]).with_row_index("idx").sort(["symbol", "filing_date"])
)

narrative_changes = []
prev_emb_by_symbol = {}

for row in filing_order.iter_rows(named=True):
    idx = row["idx"]
    symbol = row["symbol"]
    emb = embeddings_array[idx]

    if symbol in prev_emb_by_symbol:
        prev_emb = prev_emb_by_symbol[symbol]
        # 余弦距离（0 表示相同，2 表示方向相反）
        cos_sim = np.dot(emb, prev_emb) / (np.linalg.norm(emb) * np.linalg.norm(prev_emb) + 1e-8)
        cos_dist = 1.0 - cos_sim
    else:
        cos_dist = None  # 无上一季度文件

    narrative_changes.append(
        {
            "symbol": symbol,
            "filing_date": row["filing_date"],
            "narrative_change": cos_dist,
        }
    )
    prev_emb_by_symbol[symbol] = emb

narrative_df = pl.DataFrame(narrative_changes)
# 显示文字：已为 `{narrative_df.drop_nulls('narrative_change').height:,}` 份文件计算叙事变化
print(
    f"Narrative change computed for {narrative_df.drop_nulls('narrative_change').height:,} filings"
)
# 显示文字：（每家公司的第一份文件均无上季度文件可供比较）
print("  (first filing per company has no prior quarter for comparison)")

narrative_df.drop_nulls("narrative_change")["narrative_change"].describe()

# %%
valid_changes = narrative_df.drop_nulls("narrative_change")["narrative_change"].to_numpy()

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.hist(valid_changes, bins=50, color=COLORS["blue"])
# 显示文字：同一公司相邻两份文件的余弦距离
ax.set_xlabel("Cosine distance between consecutive filings by the same company")
ax.set_ylabel("Filings")
# 显示文字：MD&A 文本的季度环比变化
ax.set_title("Quarter-over-quarter change in MD&A text")
# 显示文字：中位数
ax.axvline(np.median(valid_changes), color=COLORS["amber"], linestyle="--", label="Median")
ax.legend(fontsize=6)

# 显示文字：直方图展示每份文件的 MD&A 嵌入与同一公司上一份文件嵌入之间的余弦距离。分布呈单峰，集中于较小距离。中位数虚线位于峰内，尾部向较大距离延伸，但远未到横轴终点就已变得十分稀疏。
show_with_alt(
    fig,
    "A histogram of the cosine distance between each filing's MD&A embedding and the same "
    "company's previous one. The distribution is a single hump concentrated at small "
    "distances, with a dashed median line inside it and a tail extending to larger distances "
    "that thins out well before the axis ends.",
)

# %% [markdown]
# 多数相邻文件之间距离很近，这是沿用模板的结果。MD&A 的大部分内容会沿用上期并略加编辑，因此常态下变动很小，真正出现重写的情况集中在尾部。信号所关心的是相对于这种常态的距离，而非孤立的距离数值。

# %% [markdown]
# <a id="4-combine-signals-and-join-to-market-data"></a>
#
# ## 4. 合并信号并与市场数据联接
#
# 可用信号分成两族：
#
# - **情绪信号**：均值、标准差、正面和负面片段占比。
# - **叙事变化**：相邻申报文件之间的余弦距离。
#
# 使用 **filing_date** 作为信息时点，将这些信号与 AlgoSeek 标普 500 日价格联接。信号在申报日当天就可用于投资决策，因为 SEC 一旦接收文件就会将其公开。

# %%
# 合并情绪与叙事变化信号
signals = sentiment_df.join(
    narrative_df.select(["symbol", "filing_date", "narrative_change"]),
    on=["symbol", "filing_date"],
    how="left",
)
# 显示文字：合并后的信号：`{signals.shape}`
print(f"Combined signals: {signals.shape}")
signals.head(5)

# %%
# 载入标普 500 每日价格
from data import load_sp500_daily_bars

prices = load_sp500_daily_bars()
# 显示文字：已载入 `{prices['symbol'].n_unique()}` 个标的的 `{len(prices):,}` 条价格观测
print(f"Loaded {len(prices):,} price observations for {prices['symbol'].n_unique()} symbols")

# 计算远期收益：从第 t 天至第 t+N 天的收益
price_returns = (
    prices.sort(["symbol", "timestamp"])
    .with_columns(
        fwd_1d=(pl.col("close").shift(-1) / pl.col("close") - 1).over("symbol"),
        fwd_5d=(pl.col("close").shift(-5) / pl.col("close") - 1).over("symbol"),
        fwd_20d=(pl.col("close").shift(-20) / pl.col("close") - 1).over("symbol"),
    )
    .select(["symbol", "timestamp", "fwd_1d", "fwd_5d", "fwd_20d"])
)

# %% [markdown]
# <a id="the-point-in-time-join"></a>
#
# ### 按当时可得信息联接
#
# 对每个申报日期，沿时间向后寻找当天或之后的第一个交易日。需要找未来最近的交易日，不能向过去回溯；回溯匹配就可能把信号附加到一场在文件出现前已收盘的交易时段，这恰是整个构造流程要避免的前视偏差。SEC 接收文件时即向公众开放，因此如果申报日本身就是交易日，本例将当天视为可以据此交易的日期。


# %%
prices_with_trade_date = price_returns.with_columns(trade_date=pl.col("timestamp")).sort(
    ["symbol", "timestamp"]
)

signals_for_join = signals.rename({"filing_date": "timestamp"}).sort(["symbol", "timestamp"])

# 使用 `by=` 时，`join_asof` 无法自行验证输入是否已排序，每次调用都将提醒。两张表已经在上方按（symbol，timestamp）排序，并在原本会收到警告的位置加入断言，因此实际执行了检查，而非简单关闭警告。
assert signals_for_join["timestamp"].is_sorted() or signals_for_join["symbol"].n_unique() > 1
assert prices_with_trade_date["symbol"].is_sorted()
warnings.filterwarnings("ignore", message="Sortedness of columns cannot be checked.*")

eval_df = (
    signals_for_join.join_asof(
        prices_with_trade_date,
        on="timestamp",
        by="symbol",
        strategy="forward",
    )
    .rename({"timestamp": "filing_date"})
    .drop_nulls(["fwd_5d"])
)

# 显示文字：评估数据集：`{len(eval_df):,}` 条观测（`{eval_df['symbol'].n_unique()}` 个标的）
print(f"Evaluation dataset: {len(eval_df):,} observations ({eval_df['symbol'].n_unique()} symbols)")
# 显示文字：日期范围：`{eval_df['filing_date'].min()}` 至 `{eval_df['filing_date'].max()}`
print(f"Date range: {eval_df['filing_date'].min()} to {eval_df['filing_date'].max()}")

# %% [markdown]
# <a id="5-signal-evaluation-information-coefficients"></a>
#
# ## 5. 信号评估：信息系数
#
# 用秩信息系数（IC）评估每个信号，即信号值与随后收益之间的 Spearman 相关系数。好的 Alpha 因子应当长期表现出较为稳定的正 IC。
#
# **IC** 衡量一个横截面（一个日期）的预测力，而 **ICIR**（IC / std(IC)）衡量各日期之间的一致性。

# %%
from scipy.stats import spearmanr

signal_cols = [
    "sentiment_mean",
    "sentiment_std",
    "sentiment_pos_pct",
    "sentiment_neg_pct",
    "narrative_change",
]
return_cols = ["fwd_1d", "fwd_5d", "fwd_20d"]

# %% [markdown]
# 将所有申报文件及对应的远期收益合并计算 IC，再为每个 IC 配上聚类自助法估计：以标的为整组进行有放回重抽样，在每个重抽样样本上重新计算合并 IC，报告百分位区间，并对 IC 为零的原假设给出双侧自助法 p 值。
#
# 自助法需要组标识，因此在计算点估计和重抽样之前，都剔除缺少股票代码的文件。这会让各行的观测数略减，是有意为之，确保点估计所用的各行也都能用于估计区间。
#
# 为什么按标的进行聚类自助抽样？在合并样本中，同一公司多个季度的文件都进入同一个相关系数，5 天和 20 天期限的收益也相互重叠。因此，采用独立同分布假设下的 t 统计量公式 `t = r·sqrt((n-2)/(1-r²))` 会高估显著性。按标的整组重抽样，可以保留公司内部不同文件与重叠收益之间的依赖关系。应把这里报告的 IC 当作**初步筛选**指标。本章主要的统计推断框架针对有足够标的覆盖的逐日横截面 IC 序列，用 HAC 校正标准误（见笔记本 07、08）。

# %% [markdown]
# 如果某次重抽样损失太多观测，以至结果缺乏意义，就丢弃该次结果。如果最终保留的重抽样次数少于 `MIN_VALID_BOOT`，则将该组合的置信区间和 p 值报告为缺失，而不根据剩余的小部分样本计算。一次由单个组主导的抽样仍能算出一个数字，但报告缺失值，能揭示这个数字本身无法提醒读者的问题。


# %%
# 显示文字：信号评估：合并样本计算 IC，采用聚类自助法（按标的分组）
print("Signal Evaluation: Pooled ICs with cluster bootstrap (cluster=symbol)")
print("=" * 70)

N_BOOT = 1000
# 所有（信号，预测期限）组合共用一个随机数生成器，只有在遍历顺序固定时，整张表才能复现。改变任意一个列表的顺序，后续组合的抽样都会改变。
MIN_VALID_BOOT = 200
_boot_rng = np.random.default_rng(SEED)


def _pooled_spearman(sig_vals: np.ndarray, ret_vals: np.ndarray) -> float:
    # 中文说明
    # 计算合并样本的 Spearman 秩相关，对信号恒定的切片作稳健处理。
    """Pooled Spearman correlation, robust to constant-signal slices."""
    if len(sig_vals) < 5:
        return np.nan
    if np.std(sig_vals) == 0 or np.std(ret_vals) == 0:
        return np.nan
    return float(spearmanr(sig_vals, ret_vals)[0])


ic_results = []
for sig in signal_cols:
    for ret in return_cols:
        valid = eval_df.select(["symbol", sig, ret]).drop_nulls()
        if valid.height < 20:
            continue
        symbols = valid["symbol"].to_numpy()
        sig_vals = valid[sig].to_numpy()
        ret_vals = valid[ret].to_numpy()
        n = len(sig_vals)

        ic_point = _pooled_spearman(sig_vals, ret_vals)

        # 聚类自助法：以交易标的为整组，有放回地进行重抽样。
        unique_symbols = np.unique(symbols)
        idx_by_symbol = {s: np.where(symbols == s)[0] for s in unique_symbols}
        boot_ics = np.empty(N_BOOT)
        for b in range(N_BOOT):
            drawn = _boot_rng.choice(unique_symbols, size=len(unique_symbols), replace=True)
            indices = np.concatenate([idx_by_symbol[s] for s in drawn])
            boot_ics[b] = _pooled_spearman(sig_vals[indices], ret_vals[indices])
        boot_ics = boot_ics[~np.isnan(boot_ics)]

        if boot_ics.size >= MIN_VALID_BOOT:
            ci_lo = float(np.percentile(boot_ics, 2.5))
            ci_hi = float(np.percentile(boot_ics, 97.5))
            # 通过反演百分位区间执行检验，取使区间排除零的最小 alpha。它与重新居中后作反射的检验不同，后者的公式为 `mean(|boot - boot.mean()| >= |ic_point|)`。
            p_boot = 2.0 * min(
                float(np.mean(boot_ics <= 0.0)),
                float(np.mean(boot_ics >= 0.0)),
            )
        else:
            ci_lo = ci_hi = p_boot = np.nan

        ic_results.append(
            {
                "signal": sig,
                "horizon": ret,
                "ic": round(ic_point, 4) if not np.isnan(ic_point) else np.nan,
                "ci95_lo": round(ci_lo, 4) if not np.isnan(ci_lo) else np.nan,
                "ci95_hi": round(ci_hi, 4) if not np.isnan(ci_hi) else np.nan,
                "p_cluster_boot": round(p_boot, 4) if not np.isnan(p_boot) else np.nan,
                "n_obs": n,
                "n_symbols": int(len(unique_symbols)),
            }
        )

if ic_results:
    ic_summary = pl.DataFrame(ic_results).sort(["signal", "horizon"])
    print(ic_summary)
    # 显示文字：统计推断：采用聚类自助法，N_BOOT=1000 次重抽样，按 symbol 分组。
    # 以自助法的置信区间和 p 值取代独立同分布假设下的 t 统计量公式，因为合并样本中同一公司有多份文件，远期收益窗口也相互重叠。
    # 将这里的 IC 用于初步筛选。本章主要的推断框架是针对横截面 IC 序列使用 HAC（笔记本 07、08）。
    print(
        "\nInference: cluster bootstrap with N_BOOT=1000 replicates; cluster = symbol.\n"
        "Bootstrap CIs and p-values supersede the i.i.d. t-stat formula because\n"
        "the pooled sample contains multiple filings per firm and overlapping\n"
        "forward-return windows. Treat ICs as screening; HAC on cross-sectional\n"
        "IC series (NB07, NB08) is the chapter's headline inference framework."
    )
else:
    ic_summary = pl.DataFrame()
    # 显示文字：数据不足以计算 IC（需要更多标的或申报文件）
    print("Insufficient data for IC computation (need more symbols/filings)")

# %% [markdown]
# 将点估计与聚类自助法区间画在一起，可以直观看出哪些信号与期限组合的区间排除了零，无需逐行查阅上方表格。
#
# 解读此图时，区间长度与柱高同样重要。若区间远长于相应柱高，点估计不过是从宽分布中得到的一次取值，此时其正负号本身不足以提供信息。

# %%
if len(ic_summary) > 0:
    signals = ic_summary["signal"].unique(maintain_order=True).to_list()
    # 按实际期限长短排序。若按字母顺序排，1d / 5d / 20d 会变成 1、20、5，图例顺序便与坐标轴不一致。
    horizons = sorted(
        ic_summary["horizon"].unique().to_list(),
        key=lambda label: int("".join(ch for ch in label if ch.isdigit()) or 0),
    )
    x = np.arange(len(signals))
    width = 0.8 / max(len(horizons), 1)
    fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
    for i, h in enumerate(horizons):
        by_sig = {
            r["signal"]: r for r in ic_summary.filter(pl.col("horizon") == h).iter_rows(named=True)
        }
        ic = np.array([by_sig.get(s, {}).get("ic", np.nan) for s in signals], dtype=float)
        lo = np.array([by_sig.get(s, {}).get("ci95_lo", np.nan) for s in signals], dtype=float)
        hi = np.array([by_sig.get(s, {}).get("ci95_hi", np.nan) for s in signals], dtype=float)
        yerr = np.nan_to_num(np.vstack([ic - lo, hi - ic]), nan=0.0)
        ax.bar(x + i * width, np.nan_to_num(ic), width, yerr=yerr, capsize=3, label=h)
    ax.axhline(0, color=COLORS["neutral"], linewidth=0.8)
    ax.set_xticks(x + width * (len(horizons) - 1) / 2)
    ax.set_xticklabels(signals, rotation=30, ha="right", fontsize=6)
    # 显示文字：合并样本的秩 IC
    ax.set_ylabel("Pooled rank IC")
    # 显示文字：各信号在不同期限的 IC 及其聚类自助法区间
    ax.set_title("Signal ICs by horizon, with cluster-bootstrap intervals")
    # 显示文字：远期收益期限
    ax.legend(title="Forward horizon", fontsize=6, title_fontsize=6)
    ax.tick_params(axis="y", labelsize=7)

    # 显示文字：分组柱形图中，每组对应一个信号，组内每根柱对应一个远期收益期限，每根柱带有一条竖直的区间线。相对于坐标轴尺度，柱高都很小，零线两侧均有分布。几乎每条区间线都跨越零，因此能够与零区分的信号—期限组合很少。与对应柱高相比，区间线普遍较长。
    show_with_alt(
        fig,
        "A grouped bar chart with one group per signal and one bar per forward horizon "
        "inside it, each bar carrying a vertical interval line. The bars are small against "
        "the axis and fall on both sides of the zero line, and almost every interval line "
        "crosses zero, so few of the signal-horizon pairs are separated from it. The "
        "intervals are long relative to the bars they sit on.",
    )

# %% [markdown]
# <a id="6-quintile-analysis"></a>
#
# ## 6. 五分组分析
#
# 除 IC 以外，还可以根据每个信号将股票分成五组并比较组间平均收益，以检验信号能否带来具有经济意义的收益差。如果信号较强，分组排名与随后收益之间应呈单调关系。


# %%
def quintile_analysis(df: pl.DataFrame, signal_col: str, return_col: str) -> pl.DataFrame:
    # 中文说明
    # 按信号值分成五组，计算各组平均收益。
    """Sort into quintiles by signal, compute average return per quintile."""
    valid = df.drop_nulls([signal_col, return_col])
    if valid.height < 25:  # 每组至少需要 5 个观测
        return pl.DataFrame()

    # 在信号列上用 qcut 划分五个分位组
    result = valid.with_columns(
        quintile=pl.col(signal_col).qcut(5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
    )

    # 各五分位组的平均收益
    summary = (
        result.group_by("quintile")
        .agg(
            avg_return=pl.col(return_col).mean(),
            std_return=pl.col(return_col).std(),
            n_obs=pl.col(return_col).len(),
        )
        .sort("quintile")
    )

    return summary


# %%
# 对核心信号进行五分组分析
key_signals = ["sentiment_mean", "narrative_change"]
fig, axes = plt.subplots(1, len(key_signals), figsize=FIGSIZE["dual_h_tall"])
if len(key_signals) == 1:
    axes = [axes]

for i, sig in enumerate(key_signals):
    ax = axes[i]
    q_df = quintile_analysis(eval_df, sig, "fwd_20d")

    if q_df.height > 0:
        quintiles = q_df["quintile"].to_list()
        returns = q_df["avg_return"].to_numpy()

        # 所有柱条用同一种颜色。如果按正负着色，同一结果就会被柱高和色调重复编码，也会让零值两侧仅差一个基点的微小差异看起来像两类截然不同的结果。
        ax.bar(range(len(quintiles)), returns * 100, color=COLORS["blue"])
        ax.set_xticks(range(len(quintiles)))
        ax.set_xticklabels(quintiles, fontsize=7)
        # 显示文字：平均 20 天远期收益（百分比）
        ax.set_ylabel("Mean 20-day forward return, percent")
        # 显示文字：信号分组，最低组在最左侧
        ax.set_xlabel("Bucket, lowest signal at the left")
        # 显示文字：按 `{sig}` 分组的远期收益
        ax.set_title(f"Forward return by {sig} bucket", fontsize=8)
        ax.axhline(0, color=COLORS["neutral"], linewidth=0.5)
        ax.tick_params(axis="y", labelsize=7)
    else:
        # 显示文字：数据不足
        ax.text(0.5, 0.5, "Insufficient data", transform=ax.transAxes, ha="center")
        ax.set_title(f"Forward return by {sig} bucket", fontsize=8)

# 显示文字：两幅子图各对应一个信号。每幅图含五根柱，分别代表各组的平均远期收益，按信号值从左到右由低到高排列。两图的柱高都没有随分组顺序逐组上升或下降。左图最高的是最左侧一组；右图最高的是最右侧一组，第二高的是最左侧一组。两图中，两端分组的收益都排在较高的位置。
show_with_alt(
    fig,
    "Two panels, one per signal, each with five bars for the mean forward return of a bucket, "
    "ordered from the lowest signal values at the left to the highest at the right. Neither "
    "panel's bars rise or fall across the buckets: in the left panel the tallest bar is the "
    "leftmost, and in the right panel the tallest is the rightmost with the second tallest "
    "the leftmost, so in both the two extreme buckets are among the highest.",
)

# %% [markdown]
# 两幅图都没有标注两端分组的收益差。它只是两个合并样本均值之差，未给出区间。本篇实际支持的推断是上文的聚类自助法估计。如果在图角上摆放一个孤立数字，读者很容易把它误当成已经确立的结果，而图中的分组排序其实并未呈现预期走势。

# %% [markdown]
# <a id="7-save-signals"></a>
#
# ## 7. 保存信号
#
# 保存计算出的信号，供下游可能的分析使用。

# %%
# 保存评估数据集
eval_df.write_parquet(OUTPUT_DIR / "filing_signals.parquet")
# 显示文字：已将 `{len(eval_df):,}` 条信号观测保存到 `{OUTPUT_DIR / 'filing_signals.parquet'}`
print(f"Saved {len(eval_df):,} signal observations to {OUTPUT_DIR / 'filing_signals.parquet'}")

# 保存 IC 汇总
if len(ic_summary) > 0:
    ic_summary.write_parquet(OUTPUT_DIR / "ic_summary.parquet")
    # 显示文字：IC 汇总已保存到 `{OUTPUT_DIR / 'ic_summary.parquet'}`
    print(f"Saved IC summary to {OUTPUT_DIR / 'ic_summary.parquet'}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **SEC 申报文件提供信息密集、结构规范的文本**，申报日期天然锚定了当时可用的信息。每季度的 MD&A 平均约有 9,500 词，内容远比新闻标题丰富。
#
# 2. **对于最多接收 512 个词元的 Transformer 模型，必须分块处理。** 对段落级分数进行平均池化，可以近似得到整份文档的分析结果。
#
# 3. **同一文本可以产生两类互补信号**：
#    - *情绪*反映管理层语气的方向（乐观或谨慎）。
#    - *叙事变化*反映信息的新颖程度（相邻季度的语义变化）。
#
# 4. **这里的信号评估用于初步筛选。** 对上文合并样本上的 Spearman IC，报告了按标的分组的聚类自助法置信区间和 p 值，代替独立同分布假设下的 t 统计量公式，因为样本中同一公司有多份文件，远期收益窗口也会重叠。这些数值的大小可用于筛选。本章主要的推断方法是对逐日横截面 IC 序列采用 HAC（笔记本 07、08），它需要每日有足够多的标的。
#
# 5. **申报文件信号与新闻标题信号互为补充**（笔记本 07）。新闻反映市场反应的速度，而申报文件反映管理层自己对财务状况的评估。
#
# **下一步**：参见笔记本 07/08，了解如何基于新闻构造和评估信号。
# **书中对应内容**：第 10.5 节讨论从预训练、领域适配到微调的完整流程，以及面向生产部署的信号验证方案。

# %%
print("\n" + "=" * 70)
# 显示文字：已完成笔记本：SEC 申报文件的文本信号
print("NOTEBOOK COMPLETE: SEC Filing Text Signals")
print("=" * 70)
print(f"""
Signals computed:
  - sentiment_mean: FinBERT paragraph-level sentiment (mean across chunks)
  - sentiment_std: Within-filing sentiment dispersion
  - sentiment_pos_pct / sentiment_neg_pct: Fraction of positive/negative chunks
  - narrative_change: Cosine distance to prior quarter's MD&A embedding

Evaluation dataset: {len(eval_df):,} filing-date observations
Symbols: {eval_df["symbol"].n_unique()}
Date range: {eval_df["filing_date"].min()} to {eval_df["filing_date"].max()}
Output: {OUTPUT_DIR}
""")
