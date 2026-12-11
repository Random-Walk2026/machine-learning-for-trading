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
# <a id="news-based-alpha-signals-from-text-to-factors"></a>
#
# # 基于新闻的 Alpha 信号：从文本到因子
#
# **第 10 章：文本特征工程**
#
# **Docker 镜像**：`ml4t-gpu`
#
# **对应小节**：实务工作流程与 Alpha 因子设计见第 10.5 节。
#
# <a id="purpose"></a>
#
# ## 本篇目的
#
# 本笔记本演示如何从财经新闻文本构建 Alpha 因子。我们从情绪分类进一步走向系统化信号，再用标准因子分析方法评估这些信号。
#
# “新闻意外度”概念源自 Bhargava、Lou、Ozik、Sadka 和 Whitmore（2023）的论文《量化叙事及其对金融市场的影响》（Quantifying Narratives and their impact on Financial Markets）。该研究发现，语义偏离近期叙事模式的程度可预测异常收益。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本篇后，你将能够：
#
# - 处理 FNSPID 数据集中的大规模财经新闻。
# - 用句子 Transformer 计算新闻嵌入向量。
# - 构造衡量语义偏离程度的“新闻意外度”因子。
# - 按股票和日期汇总信号，用于因子评估。
# - 在文本因子构造中处理前视偏差。
# - 用实际收益评估因子的信息系数（IC）。
# - 通过五分组收益差评估信号的实际作用。
#
# <a id="cross-references"></a>
#
# ## 相关章节与研究
#
# - **基础**：第 10.4 节介绍 Transformer 嵌入。
# - **因子评估**：第 9 章介绍 IC 分析与因子评估。
# - **应用**：第 16 章演示如何将因子纳入交易策略。
# - **学术研究**：Bhargava 等（2023）分析叙事对市场的影响。

# %%
# 中文说明
# 基于新闻的 Alpha 信号：从财经新闻文本构造并评估 Alpha 因子。
"""News-Based Alpha Signals — construct and evaluate alpha factors from financial news text."""

import json
import os
import warnings
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
from scipy.spatial.distance import cosine
from transformers import AutoModel, AutoTokenizer
from transformers import set_seed as set_transformers_seed

from data import load_fnspid
from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

# 进程派生后，分词器的 Rust 并行机制会在每个批次发出警告，下文的嵌入计算用不到它。如果某一天的整个横截面取值相同，`spearmanr` 会报警；几个单元后计算 IC 时，代码会明确剔除这种情况。
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

pl.Config.set_fmt_str_lengths(80)

# %% tags=["parameters"]
SEED = 42
MAX_ARTICLES = 50000
MAX_TICKERS = 50
LOOKBACK_DAYS = 20
SIGNAL_LAG_DAYS = 1

# %% [markdown]
# `set_global_seeds` 覆盖 Python、NumPy 和 Torch。transformers 流水线使用自己的随机数生成器，需要另设种子。


# %%
set_global_seeds(SEED)
set_transformers_seed(SEED)


def _safe_scalar(value: float | None, default: float = 0.0) -> float:
    # 中文说明
    # 返回用于报告和绘图的有限浮点数。
    """Return a finite float for reporting and plotting paths."""
    if value is None:
        return default
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    if np.isnan(value):
        return default
    return value


CONFIG = {
    "random_seed": SEED,
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "sentiment_model": "yiyanghkust/finbert-tone",
    "lookback_days": 20,
    "signal_lag_days": 1,  # 用第 t 天的新闻形成信号，到第 t+1 天才可用
    "dedup_threshold": 0.9,  # 未使用：去重采用精确匹配和前缀哈希，此参数保留以兼容 API
}

print("=" * 70)
print("EXPERIMENT CONFIGURATION")
print("=" * 70)
print(json.dumps(CONFIG, indent=2))
print("=" * 70)

# %%
# 参数单元执行完成后，再应用 Papermill 注入的运行时配置。
CONFIG["lookback_days"] = LOOKBACK_DAYS
CONFIG["signal_lag_days"] = SIGNAL_LAG_DAYS
CONFIG["max_articles"] = MAX_ARTICLES
CONFIG["max_tickers"] = MAX_TICKERS

# %% [markdown]
# <a id="the-news-corpus"></a>
#
# ## 新闻语料库
#
# FNSPID 将财经新闻文章与其中提到的交易代码及文章发布日期相匹配，跨度超过二十年。默认下载样本而非全部数据，足够用于此处的因子构造，也能在合理的时间内完成嵌入计算。
#
# ```bash
# python data/text/fnspid_download.py              # the default sample
# python data/text/fnspid_download.py --sample 0   # the complete dataset
# ```
#
# <!-- ml4t-zh-fence:67c5e224eb19fc6e -->
# **代码注释（中文对照）**
#
# - 第 1 行：默认样本
# - 第 2 行：完整数据集
# <!-- /ml4t-zh-fence -->
#
# 参考：[HuggingFace 上的 FNSPID](https://huggingface.co/datasets/Zihan1004/FNSPID)

# %%
# 载入 FNSPID 数据集
# 显示文字：正在载入 FNSPID 财经新闻数据集……
print("Loading FNSPID financial news dataset...")
news_df = load_fnspid()
# 显示文字：已从本地标准存储载入 `{len(news_df):,}` 篇文章
print(f"Loaded {len(news_df):,} articles from canonical local storage")
# 显示文字：（完整 FNSPID 数据集包含 15.7M 篇文章，即 1570 万篇，本地样本可能更小）
print("(Full FNSPID dataset contains 15.7M articles; local sample may be smaller)")

# 显示文字：数据集形状：`{news_df.shape}`
print(f"\nDataset shape: {news_df.shape}")
news_df.head(5)

# %%
# 检查数据集结构
# 显示文字：列名：
print("Column names:", news_df.columns)
# 显示文字：文章示例：
print("\nSample article:")
sample = news_df.head(1)
for col in news_df.columns:
    val = sample[col][0]
    if isinstance(val, str) and len(val) > 100:
        val = val[:100] + "..."
    print(f"  {col}: {val}")

# %% [markdown]
# <a id="data-preparation"></a>
#
# ## 准备数据
#
# 清洗新闻数据并整理结构，为构造因子做准备。

# %% [markdown]
# 不同版本的 FNSPID 使用的列名有所变化，因此这里按优先级查找已知名称，以识别文本、日期和股票代码列。文本优先选用标题而非摘要字段，因为自动生成的摘要并非读者当时看到的原文。


# %%
# 显示文字：正在准备新闻数据……
print("Preparing news data...")

# 识别文本、日期和交易代码列。优先顺序为 headline > title > text，以免误选 "Textrank_summary"。
text_col = None
date_col = None
ticker_col = None

for col in news_df.columns:
    col_lower = col.lower()
    # 文本列：匹配 headline 或 title 的优先级高于泛指的 "text"
    if (
        "headline" in col_lower
        or "title" in col_lower
        and text_col is None
        or "text" in col_lower
        and "summary" not in col_lower
        and text_col is None
    ):
        text_col = col
    # 日期列
    if ("date" in col_lower or col_lower == "timestamp") and "update" not in col_lower:
        date_col = col
    # 股票代码列
    if "ticker" in col_lower or "asset" in col_lower or "stock" in col_lower and ticker_col is None:
        ticker_col = col

# 显示文字：文本列：`{text_col}`
print(f"Text column: {text_col}")
# 显示文字：日期列：`{date_col}`
print(f"Date column: {date_col}")
# 显示文字：股票代码列：`{ticker_col}`
print(f"Ticker column: {ticker_col}")

# %%
# 统一 DataFrame 的格式
if text_col and date_col and ticker_col:
    news_clean = news_df.select(
        [
            pl.col(ticker_col).alias("ticker"),
            pl.col(date_col).alias("timestamp"),
            pl.col(text_col).alias("headline"),
        ]
    )
else:
    # 备用方案：取排在前面的字符串列作为替代
    # 显示文字：警告：未能自动识别列，使用备用方案
    print("Warning: Could not auto-detect columns, using fallback")
    string_cols = [c for c in news_df.columns if news_df[c].dtype == pl.String]
    news_clean = news_df.select(
        [
            pl.col(string_cols[0]).alias("ticker")
            if len(string_cols) > 0
            else pl.lit("UNK").alias("ticker"),
            pl.col(string_cols[1]).alias("timestamp")
            if len(string_cols) > 1
            else pl.lit("2020-01-01").alias("timestamp"),
            pl.col(string_cols[2]).alias("headline")
            if len(string_cols) > 2
            else pl.lit("").alias("headline"),
        ]
    )

# %%
# 筛选、统一日期格式并抽样
news_clean = news_clean.filter(
    pl.col("headline").is_not_null() & (pl.col("headline").str.len_chars() > 10)
)

# 将时间戳统一为 String，以便统一处理（加载器可能返回 Date 或 String）
if news_clean["timestamp"].dtype != pl.String:
    news_clean = news_clean.with_columns(pl.col("timestamp").dt.strftime("%Y-%m-%d"))

if MAX_TICKERS > 0:
    top_tickers = (
        news_clean.group_by("ticker")
        .len()
        .sort("len", descending=True)
        .head(MAX_TICKERS)["ticker"]
        .to_list()
    )
    news_clean = news_clean.filter(pl.col("ticker").is_in(top_tickers))

if MAX_ARTICLES > 0 and len(news_clean) > MAX_ARTICLES:
    per_ticker_limit = max(MAX_ARTICLES // max(news_clean["ticker"].n_unique(), 1), 1)
    news_clean = (
        news_clean.sort(["ticker", "timestamp"])
        .group_by("ticker", maintain_order=True)
        .head(per_ticker_limit)
        .sort(["timestamp", "ticker"])
    )

# 显示文字：清洗后的数据集：`{len(news_clean):,}` 篇文章
print(f"\nCleaned dataset: {len(news_clean):,} articles")
news_clean.head(5)

# %% [markdown]
# <a id="text-to-signal-pipeline-checklist"></a>
#
# ## 从文本到信号的检查清单
#
# 本章给出一份把文本转换为可交易信号的关键检查清单。以下逐项展示具体实现。
#
# | 检查项 | 实现方式 |
# |----------------|----------------|
# | 信息可用时间戳 | 使用发布日期，将信号滞后 1 天 |
# | 通讯社稿件去重 | 在各（股票代码，日期）组内先精确匹配，再比较前 50 个字符的哈希 |
# | 实体识别与统一 | 将不同形式的股票代码转换为标准代码 |

# %%
print("TEXT-TO-SIGNAL PIPELINE CHECKLIST")

# --- 1. 通讯社稿件去重 ---
# 不同来源的新闻往往包含通讯社分发的近似重复稿。这里使用快速哈希去重：规范化文本，计算哈希，再在每组内保留首次出现的记录。

print("\n1. WIRE DEDUPLICATION")
print("-" * 40)


# %% [markdown]
# <a id="wire-deduplication"></a>
#
# ### 通讯社稿件去重
#
# 在每个（股票代码，日期）组内用哈希识别并删除近似重复的文章。


# %%
def deduplicate_news(
    df: pl.DataFrame,
    text_col: str,
    date_col: str,
    ticker_col: str,
    similarity_threshold: float = 0.9,  # 未使用，但保留以兼容 API
) -> tuple[pl.DataFrame, float]:
    # 中文说明
    # 用哈希对新闻文章去重。
    #
    # 通讯社分发的重复稿件往往有相同或高度相似的标题。先将文本规范化（转为小写、清理首尾空白），再计算哈希，在每个（股票代码，日期）组内识别完全重复的标题。复杂度为 O(n)，而 TF-IDF 两两比较为 O(n²)。
    #
    # 为识别近似重复稿，还会对前 50 个字符计算哈希，找出只有末尾内容不同的文章。
    #
    # 返回值：
    #     去重后的 DataFrame，以及被删除的重复文章占比。
    """
    Remove duplicate news articles using hash-based deduplication.

    Wire duplicates typically have identical or near-identical headlines.
    We normalize text (lowercase, strip) and hash to detect exact duplicates
    within each (ticker, date) group. This is O(n) vs O(n²) for TF-IDF.

    For near-duplicates, we also hash the first 50 characters to catch
    articles that differ only in trailing content.

    Returns:
        Deduplicated DataFrame and the duplicate rate removed
    """
    import hashlib
    import re

    def normalize_text(text: str) -> str:
        # 中文说明
        # 规范化文本以供比较：转为小写、删除标点、合并连续空白。
        """Normalize text for comparison: lowercase, remove punctuation, collapse whitespace."""
        if not text:
            return ""
        text = text.lower()
        text = re.sub(r"[^\w\s]", "", text)  # 删除标点
        text = re.sub(r"\s+", " ", text).strip()  # 合并连续空白
        return text

    def text_hash(text: str) -> str:
        # 中文说明
        # 对规范化后的文本计算哈希。
        """Hash normalized text."""
        return hashlib.md5(normalize_text(text).encode()).hexdigest()

    def prefix_hash(text: str, n_chars: int = 50) -> str:
        # 中文说明
        # 对前 N 个字符计算哈希，以识别结尾不同的近似重复稿。
        """Hash first N characters (catches near-duplicates with different endings)."""
        normalized = normalize_text(text)
        return hashlib.md5(normalized[:n_chars].encode()).hexdigest()

    n_before = len(df)

    # 添加哈希列
    df = df.with_columns(
        [
            pl.col(text_col).map_elements(text_hash, return_dtype=pl.String).alias("_full_hash"),
            pl.col(text_col)
            .map_elements(prefix_hash, return_dtype=pl.String)
            .alias("_prefix_hash"),
        ]
    )

    # 去重：在每个（股票代码，日期）组内，每个哈希只保留第一次出现的记录。先比较全文哈希，再用前缀哈希识别近似重复稿。
    df = df.unique(subset=[ticker_col, date_col, "_full_hash"], keep="first")
    df = df.unique(subset=[ticker_col, date_col, "_prefix_hash"], keep="first")

    # 清理临时列
    df = df.drop(["_full_hash", "_prefix_hash"])

    n_after = len(df)
    dup_rate = (n_before - n_after) / max(n_before, 1)

    return df, dup_rate


# %%
# 执行去重
n_before = len(news_clean)
news_pre_dedup = news_clean  # 保留原始语料的快照，供下文比较 TF-IDF 方法
news_clean, dup_rate = deduplicate_news(
    news_clean,
    text_col="headline",
    date_col="timestamp",
    ticker_col="ticker",
    similarity_threshold=CONFIG["dedup_threshold"],
)
n_after = len(news_clean)

# 显示文字：去重前文章数：`{n_before:,}`
print(f"   Articles before: {n_before:,}")
# 显示文字：去重后文章数：`{n_after:,}`
print(f"   Articles after:  {n_after:,}")
# 显示文字：已删除重复稿：`{n_before - n_after:,}`（`{dup_rate:.1%}`）
print(f"   Duplicates removed: {n_before - n_after:,} ({dup_rate:.1%})")
# 显示文字：去重方法：在（股票代码，日期）组内精确匹配，并比较前 50 个字符的哈希
print("   Dedup method: exact + 50-char prefix hash within (ticker, date)")


# %% [markdown]
# <a id="optional-tf-idf-near-duplicate-comparison"></a>
#
# ### 可选比较：用 TF-IDF 识别相似稿件
#
# 上面的哈希步骤速度快（O(n)），可删除完全相同或前缀相同的副本，覆盖大部分通讯社重复稿。但它无法识别*改写过的*近似重复稿，例如编辑调整标题措辞，导致前缀改变。在每个（股票代码，日期）组内进一步比较 TF-IDF 余弦相似度，可以识别这些稿件，代价是每组需要 O(n²) 次量级的运算。本例的组较小，额外开销有限。
#
# 两种方法是互补的。默认流水线沿用快速哈希结果，下方在相同原始语料上运行模糊匹配，报告它还会删去哪些文章，供读者权衡取舍并调整 `dedup_threshold` 余弦阈值。


# %%
def deduplicate_news_tfidf(
    df: pl.DataFrame,
    text_col: str,
    date_col: str,
    ticker_col: str,
    similarity_threshold: float = 0.9,
) -> tuple[pl.DataFrame, float]:
    # 中文说明
    # 在每个（股票代码，日期）组内，根据 TF-IDF 余弦相似度剔除近似重复稿。
    #
    # 该方法补充快速哈希去重。哈希以 O(n) 的复杂度删除字节相同或前缀相同的副本。本方法以每组 O(n²) 的复杂度找到哈希漏掉的改写稿。组内先用 TF-IDF 将标题向量化，若一对标题的余弦相似度达到 ``similarity_threshold``，就保留首次出现的文章，删除随后出现的近似稿，即采用贪心的单连接聚类。
    #
    # 返回值：
    #     去重后的 DataFrame，以及被删除的重复文章占比。
    """Remove TF-IDF cosine near-duplicates within each (ticker, date) group.

    Complements the fast hash pass: the hash removes byte-identical and
    shared-prefix copies in O(n); this catches paraphrased near-duplicates the
    hash misses, at O(n²) per (ticker, date) group. Within each group the
    headlines are vectorized with TF-IDF and the first article in any pair whose
    cosine similarity meets ``similarity_threshold`` is kept while the rest are
    dropped (greedy single-link clustering).

    Returns:
        Deduplicated DataFrame and the duplicate rate removed.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    n_before = len(df)
    df = df.with_row_index("_tfidf_rid")
    kept: list[int] = []

    for _, grp in df.group_by([ticker_col, date_col], maintain_order=True):
        ids = grp["_tfidf_rid"].to_list()
        texts = [t or "" for t in grp[text_col].to_list()]
        if len(texts) < 2:
            kept.extend(ids)
            continue
        try:
            tfidf = TfidfVectorizer().fit_transform(texts)
        except ValueError:
            # 若词表为空（所有标题都为空或仅含停用词），保留该组原样。
            kept.extend(ids)
            continue
        sim = cosine_similarity(tfidf)
        dropped: set[int] = set()
        for i in range(len(texts)):
            if i in dropped:
                continue
            kept.append(ids[i])
            dropped.update(j for j in range(i + 1, len(texts)) if sim[i, j] >= similarity_threshold)

    df = df.filter(pl.col("_tfidf_rid").is_in(kept)).drop("_tfidf_rid")
    n_after = len(df)
    return df, (n_before - n_after) / max(n_before, 1)


# %% [markdown]
# 两种策略在同一语料上并排运行，以便直接观察它们的分歧。流水线使用哈希结果；通过这项比较，可以根据实际上会删除什么来设置余弦阈值。


# %%
_cmp = news_pre_dedup.with_row_index("_rid")
_hash_kept, _ = deduplicate_news(_cmp, "headline", "timestamp", "ticker")
news_tfidf, tfidf_dup_rate = deduplicate_news_tfidf(
    _cmp,
    text_col="headline",
    date_col="timestamp",
    ticker_col="ticker",
    similarity_threshold=CONFIG["dedup_threshold"],
)

_all_ids = set(_cmp["_rid"].to_list())
_removed_hash = _all_ids - set(_hash_kept["_rid"].to_list())
_removed_tfidf = _all_ids - set(news_tfidf["_rid"].to_list())
_both = _removed_hash & _removed_tfidf
_union = _removed_hash | _removed_tfidf

# 显示文字：1b. 去重方法比较（供参考；流水线使用哈希结果）
print("\n1b. DEDUP METHOD COMPARISON (informational; pipeline uses the hash result)")
print("-" * 40)
# 显示文字：哈希法删除：`{len(_removed_hash):,}`（`{dup_rate:.1%}`）
print(f"   Hash   removed: {len(_removed_hash):,} ({dup_rate:.1%})")
# 显示文字：TF-IDF 删除：`{len(_removed_tfidf):,}`（`{tfidf_dup_rate:.1%}`）
print(f"   TF-IDF removed: {len(_removed_tfidf):,} ({tfidf_dup_rate:.1%})")
# 显示文字：两种方法均删除：`{len(_both):,}`
print(f"   Removed by both:        {len(_both):,}")
# 显示文字：仅 TF-IDF 删除（改写的近似重复稿）：`{len(_removed_tfidf - _removed_hash):,}`
print(f"   TF-IDF only (paraphrased near-dups): {len(_removed_tfidf - _removed_hash):,}")
# 显示文字：仅哈希法删除：`{len(_removed_hash - _removed_tfidf):,}`
print(f"   Hash only:              {len(_removed_hash - _removed_tfidf):,}")
if _union:
    # 显示文字：一致度（两个删除集合的 Jaccard 系数）：`{len(_both) / len(_union):.1%}`
    print(f"   Agreement (Jaccard of removed sets): {len(_both) / len(_union):.1%}")

# --- 2. 实体识别与统一 ---
# 交易代码可能有不同的写法，将它们统一为标准代码。

# 显示文字：2. 实体识别与统一（交易代码规范化）
print("\n2. ENTITY RESOLUTION (Ticker Normalization)")
print("-" * 40)

# 常见交易代码变体的规范化对应关系
TICKER_ALIASES = {
    "GOOGL": "GOOG",  # Google 的 A 类与 C 类股票
    "BRK.B": "BRK-B",  # 伯克希尔股票代码的写法
    "BRK.A": "BRK-A",
    "FB": "META",  # 历史更名
}


# %% [markdown]
# <a id="ticker-normalization"></a>
#
# ### 股票代码规范化
#
# 将股票代码的各个别名映射到标准代码。


# %%
def normalize_ticker(ticker: str) -> str:
    # 中文说明
    # 将股票代码转换为标准写法。
    """Normalize ticker to canonical form."""
    if ticker is None:
        return "UNKNOWN"
    ticker = ticker.upper().strip()
    return TICKER_ALIASES.get(ticker, ticker)


# 应用规范化处理
news_clean = news_clean.with_columns(
    pl.col("ticker")
    .map_elements(normalize_ticker, return_dtype=pl.String)
    .alias("ticker_normalized")
)

# 展示规范化结果
original_tickers = news_clean["ticker"].n_unique()
normalized_tickers = news_clean["ticker_normalized"].n_unique()
# 显示文字：原始唯一股票代码数：`{original_tickers:,}`
print(f"   Original unique tickers: {original_tickers:,}")
# 显示文字：规范化后的数量：`{normalized_tickers:,}`
print(f"   After normalization: {normalized_tickers:,}")
# 显示文字：已应用的别名映射：`{TICKER_ALIASES}`
print(f"   Aliases applied: {TICKER_ALIASES}")

# 下文统一使用规范化后的股票代码
news_clean = news_clean.with_columns(pl.col("ticker_normalized").alias("ticker")).drop(
    "ticker_normalized"
)

# --- 3. 信息可用时间戳（见下方“前视偏差”一节）---
print("\n3. AVAILABILITY TIMESTAMP")
print("-" * 40)
# 显示文字：具体实现在下方“前视偏差”一节：
print("   Implemented in 'Look-Ahead Bias' section below:")
# 显示文字：- signal_date：新闻发布日期
print("   - signal_date: when news was published")
# 显示文字：- trade_date：signal_date + 1（可以使用信号的日期）
print("   - trade_date: signal_date + 1 (when signal can be USED)")
# 显示文字：- 这样可以避免在因子构造中引入前视偏差
print("   - This ensures no look-ahead bias in factor construction")

print("\n" + "=" * 70)

# %% [markdown]
# <a id="compute-news-embeddings"></a>
#
# ## 计算新闻嵌入
#
# 使用预训练的 Transformer 将标题转换为稠密向量。这些嵌入向量能够捕捉仅靠关键词匹配难以表达的语义。
#
# **平均池化**：按注意力掩码加权，对各词元的嵌入求平均，每个标题由此得到一个固定维度的向量。这是生成句子嵌入的标准做法。

# %%
# 载入用于生成嵌入向量的预训练模型
# 显示文字：正在载入嵌入模型……
print("Loading embedding model...")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)
model.eval()

# 有 GPU 时使用 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
# 显示文字：模型已载入设备 `{device}`：`{MODEL_NAME}`
print(f"Model loaded on {device}: {MODEL_NAME}")


# %% [markdown]
# <a id="mean-pooling"></a>
#
# ### 平均池化
#
# 使用注意力掩码对词元嵌入加权求平均，得到单个句子向量。


# %%
def mean_pooling(model_output, attention_mask):
    # 中文说明
    # 按注意力掩码对词元嵌入进行加权平均池化。
    """Apply mean pooling to token embeddings, weighted by attention mask."""
    token_embeddings = model_output.last_hidden_state
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(
        input_mask_expanded.sum(1), min=1e-9
    )


# %% [markdown]
# <a id="encode-texts-to-embeddings"></a>
#
# ### 将文本编码成嵌入向量
#
# 使用 Transformer 批量编码文本，进行平均池化和 L2 归一化。


# %%
def encode_texts(texts: list[str], batch_size: int = 32) -> np.ndarray:
    # 中文说明
    # 使用平均池化将文本编码成嵌入向量。
    """Encode texts to embeddings using mean pooling."""
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]

        # 分词
        encoded = tokenizer(
            batch, padding=True, truncation=True, max_length=128, return_tensors="pt"
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}

        # 获取嵌入向量
        with torch.no_grad():
            output = model(**encoded)
            embeddings = mean_pooling(output, encoded["attention_mask"])
            # 将嵌入向量归一化
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            all_embeddings.append(embeddings.cpu().numpy())

        if (i + batch_size) % 1000 == 0:
            print(f"  Processed {min(i + batch_size, len(texts)):,} / {len(texts):,}")

    return np.vstack(all_embeddings)


# %% [markdown]
# <a id="sentiment-scoring-with-finbert"></a>
#
# ### 用 FinBERT 评估情绪
#
# 用 FinBERT-tone 判断标题的情绪极性（-1=负面，0=中性，+1=正面）。


# %%
def score_sentiment_finbert(
    texts: list[str], batch_size: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 使用 FinBERT（yiyanghkust/finbert-tone）评估情绪。
    #
    # 返回值：
    #     scores：情绪极性分数数组（-1=负面，0=中性，+1=正面）
    #     confidences：模型置信度数组
    """
    Score sentiment using FinBERT (yiyanghkust/finbert-tone).

    Returns:
        scores: Array of polarity scores (-1=Negative, 0=Neutral, +1=Positive)
        confidences: Array of model confidence values
    """
    from transformers import pipeline

    # 显示文字：正在载入 FinBERT 情绪模型……
    print("Loading FinBERT sentiment model...")
    classifier = pipeline(
        "sentiment-analysis",
        model="yiyanghkust/finbert-tone",
        device=0 if torch.cuda.is_available() else -1,
        truncation=True,
        max_length=512,
    )

    label_to_score = {"Negative": -1.0, "Neutral": 0.0, "Positive": 1.0}

    all_scores = []
    all_confidences = []

    # 将 `batch_size` 直接传给流水线，而不在外部循环中切片。如果只传入普通列表，流水线会逐条处理，每次使用 GPU 运行时都会提醒。提供批大小后，流水线会自行组批，这正是警告建议的做法。
    for i, result in enumerate(classifier(texts, batch_size=batch_size)):
        all_scores.append(label_to_score.get(result["label"], 0.0))
        all_confidences.append(result["score"])

        if (i + 1) % 5000 == 0:
            # 显示文字：已完成情绪评分：`{i + 1:,}` / `{len(texts):,}`
            print(f"  Sentiment scored: {i + 1:,} / {len(texts):,}")

    return np.array(all_scores), np.array(all_confidences)


# %%
# 计算全部标题的嵌入向量
# 显示文字：正在为新闻标题计算嵌入向量……
print("Computing embeddings for news headlines...")

headlines = news_clean["headline"].to_list()

# 重要：标题列表的顺序决定嵌入数组的索引。news_clean 的行与嵌入数组中的位置保持 1:1 对应。此后如对 news_clean 排序或筛选，务必同步更新嵌入。

# 使用上文的平均池化函数编码
embeddings = encode_texts(headlines, batch_size=64)

# 显示文字：嵌入数组形状：`{embeddings.shape}`
print(f"Embedding shape: {embeddings.shape}")

# 将嵌入添加到 DataFrame，暂时存为列表列
news_with_embeddings = news_clean.with_columns(
    pl.Series("embedding_idx", list(range(len(embeddings))))
)

# %%
# 使用 FinBERT 计算情绪分数
# 显示文字：正在用 FinBERT 进行情绪评分……
print("\nScoring sentiment with FinBERT...")
sentiment_scores, sentiment_confidences = score_sentiment_finbert(headlines, batch_size=64)

# 显示文字：情绪分布：
print("Sentiment distribution:")
print(f"  Negative: {(sentiment_scores < 0).sum():,} ({(sentiment_scores < 0).mean() * 100:.1f}%)")
print(
    f"  Neutral:  {(sentiment_scores == 0).sum():,} ({(sentiment_scores == 0).mean() * 100:.1f}%)"
)
print(f"  Positive: {(sentiment_scores > 0).sum():,} ({(sentiment_scores > 0).mean() * 100:.1f}%)")

# 将情绪信息添加到 DataFrame
news_with_embeddings = news_with_embeddings.with_columns(
    [
        pl.Series("sentiment_score", sentiment_scores),
        pl.Series("sentiment_confidence", sentiment_confidences),
    ]
)

# %% [markdown]
# <a id="construct-news-surprise-factor"></a>
#
# ## 构造新闻意外度因子
#
# “新闻意外度”衡量每只股票今天的新闻与近期新闻有多大差异。意外度高意味着内容可能包含市场此前未知的信息，因此可能有助于预测异常收益。
#
# **构造方法：**
#
# 1. 对于每只股票的每个日期，计算当天全部新闻嵌入的平均值。
# 2. 计算滚动基准（每日嵌入向量的 20 日平均值）。
# 3. 计算当日嵌入向量与基准向量的余弦距离。
# 4. 距离越大，意外度越高，即新闻内容越偏离近期叙事。

# %%
# 按股票代码和日期汇总嵌入向量
# 显示文字：正在按股票代码和日期汇总新闻……
print("Aggregating news by ticker and date...")


def aggregate_by_ticker_date(
    news_df: pl.DataFrame, embeddings: np.ndarray, sentiment_scores: np.ndarray
) -> tuple[dict, pl.DataFrame]:
    # 中文说明
    # 将嵌入和情绪汇总至“股票代码—日期”层面。
    #
    # 返回值：
    #     ticker_date_embeddings：按股票代码、日期逐层索引至平均嵌入向量的字典
    #     sentiment_agg：含 ticker、date、sentiment_mean、sentiment_std、coverage_count 的 DataFrame
    """
    Aggregate embeddings and sentiment to ticker-date level.

    Returns:
        ticker_date_embeddings: Dict of ticker -> date -> mean embedding
        sentiment_agg: DataFrame with ticker, date, sentiment_mean, sentiment_std, coverage_count
    """
    ticker_date_data = defaultdict(lambda: defaultdict(lambda: {"embs": [], "sentiments": []}))

    # 用 embedding_idx 列安全索引，即使调整 DataFrame 行顺序也能正确取值
    for row in news_df.iter_rows(named=True):
        ticker = row["ticker"]
        date = str(row["timestamp"])[:10]  # 截取日期部分，格式为 YYYY-MM-DD
        idx = row["embedding_idx"]  # 使用已保存的索引，不依赖当前行顺序
        ticker_date_data[ticker][date]["embs"].append(embeddings[idx])
        ticker_date_data[ticker][date]["sentiments"].append(sentiment_scores[idx])

    # 汇总嵌入向量和情绪
    aggregated_embeddings = {}
    sentiment_records = []

    for ticker, dates in ticker_date_data.items():
        aggregated_embeddings[ticker] = {}
        for date, data in dates.items():
            aggregated_embeddings[ticker][date] = np.mean(data["embs"], axis=0)

            sentiments = np.array(data["sentiments"])
            sentiment_records.append(
                {
                    "ticker": ticker,
                    "timestamp": date,
                    "sentiment_mean": float(np.mean(sentiments)),
                    "sentiment_std": float(np.std(sentiments)) if len(sentiments) > 1 else 0.0,
                    "coverage_count": len(sentiments),
                }
            )

    sentiment_agg = pl.DataFrame(sentiment_records)
    return aggregated_embeddings, sentiment_agg


ticker_date_embeddings, sentiment_by_ticker_date = aggregate_by_ticker_date(
    news_with_embeddings, embeddings, sentiment_scores
)

# 统计股票代码数与新闻覆盖情况
n_tickers = len(ticker_date_embeddings)
total_ticker_dates = sum(len(dates) for dates in ticker_date_embeddings.values())
# 显示文字：有新闻报道的股票数：`{n_tickers:,}`
print(f"Tickers with news: {n_tickers:,}")
# 显示文字：股票—日期观测总数：`{total_ticker_dates:,}`
print(f"Total ticker-date observations: {total_ticker_dates:,}")


# %% [markdown]
# <a id="compute-news-surprise-factor"></a>
#
# ### 计算新闻意外度
#
# 衡量当日嵌入与 20 日滚动基准之间的余弦距离。


# %%
def compute_news_surprise(ticker_embeddings: dict, lookback: int = 20) -> pl.DataFrame:
    # 中文说明
    # 计算每只股票在每个日期的新闻意外度因子。
    #
    # 意外度是当日嵌入与此前 `lookback` 天嵌入的滚动平均值之间的余弦距离。
    #
    # **重要：回看窗口按有新闻的日期计数，不按交易日计数。**
    # - 要求该标的此前至少有 `lookback` 个有新闻的日期。
    # - 新闻稀疏、覆盖不足的标的会被完全剔除。
    # - 新闻频繁的高覆盖标的会留下更多观测。
    #
    # 这项设计意味着：
    # - 样本偏向新闻覆盖度高的标的，通常是大市值、高关注度股票。
    # - 生产系统可能更倾向于使用交易日回看窗口，并对没有新闻的日期作专门处理。
    """
    Compute news surprise factor for each ticker-date.

    Surprise = cosine distance between today's embedding and
    rolling average of past `lookback` days' embeddings.

    **Important: Lookback is NEWS-DAYS, not TRADING-DAYS.**
    - We require `lookback` prior days WITH NEWS for that ticker
    - This means low-coverage tickers (sparse news) are dropped entirely
    - High-coverage tickers (frequent news) have more observations

    This design choice has implications:
    - Bias toward high-coverage tickers (typically large-cap, high attention)
    - Production systems may prefer trading-day lookback with missing-news handling
    """
    results = []

    for ticker, date_embeddings in ticker_embeddings.items():
        # 将日期排序（这些是有新闻的日期，与交易日历中的日期不同）
        sorted_dates = sorted(date_embeddings.keys())

        if len(sorted_dates) < lookback + 1:
            continue  # 需要足够多的历史新闻日，覆盖不足的标的会被剔除

        for i in range(lookback, len(sorted_dates)):
            current_date = sorted_dates[i]
            current_emb = date_embeddings[current_date]

            # 计算基准：取此前 `lookback` 个新闻日的平均嵌入
            past_embs = [date_embeddings[sorted_dates[j]] for j in range(i - lookback, i)]
            baseline_emb = np.mean(past_embs, axis=0)

            # 余弦距离（1 减去余弦相似度）
            surprise = cosine(current_emb, baseline_emb)

            results.append({"ticker": ticker, "timestamp": current_date, "news_surprise": surprise})

    return pl.DataFrame(results)


# %% [markdown]
# <a id="create-directional-features"></a>
#
# ### 构造有方向的特征
#
# 将意外度与情绪方向相结合，得到可用于交易的信号。


# %%
def create_directional_features(
    surprise_df: pl.DataFrame, sentiment_df: pl.DataFrame, lookback: int = 20
) -> pl.DataFrame:
    # 中文说明
    # 结合意外度与情绪，构造带方向的新闻特征。
    #
    # 核心思路：仅知道内容“不同”无法提供交易方向。要构建可交易信号，需要将意外度乘以情绪方向，即 surprise × sentiment_direction。
    #
    # 构造的特征：
    # - news_surprise：相对 20 天基准的语义偏离度（0–1）
    # - sentiment_mean：FinBERT 情绪极性的平均值（-1 至 +1）
    # - sentiment_std：不同文章间情绪极性的分歧程度
    # - weighted_surprise：surprise × sign(sentiment)，是最主要的特征
    # - sentiment_momentum：平均情绪相对于回看期的变化
    # - coverage_count：每只股票在每个日期的文章数
    """
    Create directional news features combining surprise with sentiment.

    Key insight: "Different" alone is useless. We need surprise × sentiment_direction
    for a tradeable signal.

    Features created:
    - news_surprise: Semantic deviation from 20-day baseline (0-1)
    - sentiment_mean: Average FinBERT polarity (-1 to +1)
    - sentiment_std: Polarity disagreement across articles
    - weighted_surprise: surprise × sign(sentiment) - THE KEY FEATURE
    - sentiment_momentum: Change in avg sentiment vs lookback period
    - coverage_count: Article count per ticker-date
    """
    # 合并意外度与汇总后的情绪数据
    features = surprise_df.join(sentiment_df, on=["ticker", "timestamp"], how="inner")

    # 添加带方向的特征：weighted_surprise = surprise × sign(sentiment)。高意外度伴随正面情绪产生看涨信号；伴随负面情绪产生看跌信号。
    features = features.with_columns(
        (pl.col("news_surprise") * pl.col("sentiment_mean").sign()).alias("weighted_surprise")
    )

    # 计算情绪动量：衡量情绪相对回看期的变化
    features = features.sort(["ticker", "timestamp"]).with_columns(
        (pl.col("sentiment_mean") - pl.col("sentiment_mean").shift(lookback).over("ticker")).alias(
            "sentiment_momentum"
        )
    )

    return features


# %%
# 显示文字：正在计算新闻意外度因子……
print("Computing news surprise factor...")
surprise_df = compute_news_surprise(ticker_date_embeddings, lookback=CONFIG["lookback_days"])

# 将构建字典时使用的字符串时间戳转换为 Date 类型
if len(surprise_df) > 0 and surprise_df["timestamp"].dtype == pl.String:
    surprise_df = surprise_df.with_columns(pl.col("timestamp").str.to_date(format="%Y-%m-%d"))
if len(sentiment_by_ticker_date) > 0 and sentiment_by_ticker_date["timestamp"].dtype == pl.String:
    sentiment_by_ticker_date = sentiment_by_ticker_date.with_columns(
        pl.col("timestamp").str.to_date(format="%Y-%m-%d")
    )

# 显示文字：意外度观测数：`{len(surprise_df):,}`
print(f"Surprise observations: {len(surprise_df):,}")

if len(surprise_df) == 0:
    raise ValueError(
        f"No surprise observations produced. Each ticker needs at least "
        f"{CONFIG['lookback_days'] + 1} news dates. Increase MAX_ARTICLES or decrease "
        f"MAX_TICKERS/LOOKBACK_DAYS so tickers have enough news history."
    )

# 显示文字：正在构造有方向的特征……
print("\nCreating directional features...")
features_df = create_directional_features(
    surprise_df, sentiment_by_ticker_date, lookback=CONFIG["lookback_days"]
)
# 显示文字：特征观测数：`{len(features_df):,}`
print(f"Feature observations: {len(features_df):,}")
features_df.head(10)

# %%
# 分析因子分布
# 显示文字：新闻意外度因子统计：
print("\nNews Surprise Factor Statistics:")
print(surprise_df["news_surprise"].describe())

fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"])

axes[0].hist(surprise_df["news_surprise"].to_numpy(), bins=50, color=COLORS["blue"])
# 显示文字：新闻意外度：相对该股票近期报道的余弦距离
axes[0].set_xlabel("News surprise, cosine distance from the ticker's recent coverage")
axes[0].set_ylabel("Ticker-days")
# 显示文字：意外度指标的分布
axes[0].set_title("Distribution of the surprise measure")
# 显示文字：均值
axes[0].axvline(
    surprise_df["news_surprise"].mean(), color=COLORS["amber"], linestyle="--", label="Mean"
)
axes[0].legend(fontsize=6)

# 日期范围取自实际数据，避免硬编码截止日期。先前按固定日历区间筛选时，区间落在已载入 FNSPID 的样本期以外，导致这个子图在没有报错的情况下变为空白。
daily_surprise = (
    surprise_df.group_by("timestamp")
    .agg(pl.col("news_surprise").mean().alias("avg_surprise"))
    .sort("timestamp")
)

axes[1].plot(
    daily_surprise["timestamp"].to_numpy(),
    daily_surprise["avg_surprise"].to_numpy(),
    linewidth=0.5,
    color=COLORS["blue"],
)
axes[1].set_xlabel("Session")
# 显示文字：横截面平均意外度
axes[1].set_ylabel("Cross-sectional mean surprise")
# 显示文字：每日对各股票的同一意外度指标取平均
axes[1].set_title("The same measure averaged across tickers each day")
fig.autofmt_xdate()

# 显示文字：两幅子图。左图是按股票—日期统计的意外度直方图，只有一个较宽的峰。频数从接近零处开始上升，在中心偏左处达到峰值，右侧拖有长尾，表示均值的虚线在峰值稍偏右处。右图按样本中每一天画出同一指标在股票横截面上的均值。从第一年到最后一年，观测形成一条稠密、嘈杂的带状区域，宽度和整体水平大致稳定，没有趋势，也没有哪个时段比其他时段明显平静或波动更大。
show_with_alt(
    fig,
    "Two panels. The left is a histogram of the surprise measure over ticker-days, a single "
    "broad hump rising from near zero, peaking left of centre and trailing off to the right, "
    "with a dashed mean line just right of the peak. The right plots the daily cross-"
    "sectional average of the same measure across the sample: a dense noisy band of roughly "
    "constant width and level from the first year to the last, with no trend and no stretch "
    "that is quieter or more volatile than the rest.",
)

# %% [markdown]
# <a id="look-ahead-bias-considerations"></a>
#
# ## 前视偏差
#
# **因子研究的一项关键要求**：必须确保未来信息不会泄漏到信号中。
#
# **问题的核心**：第 t 天发布的新闻可能在收盘后才出现。如果用这类新闻预测从 t 到 t+1 的收益，就会引入前视偏差，因为这些信息在第 t 天的整个交易时段内都尚不可得。
#
# **解决方法**：将信号滞后一天。
# - 用第 t 天的新闻计算信号。
# - 用该信号预测从 t+1（下一个交易日）开始的收益。
#
# **已采取的措施：**
# 1. **回看窗口**：只用过去的新闻计算基准（t-20 至 t-1）。
# 2. **信号滞后**：用第 t 天的信号预测第 t+1 天的收益。
# 3. **避免嵌入向量引入未来信息**：使用在评估期开始前已完成训练的模型。

# %%
# 适当滞后信号以避免前视偏差
# 显示文字：正在将信号滞后以避免前视偏差……
print("Applying signal lag to avoid look-ahead bias...")

# 解析日期以计算滞后期
features_with_dates = features_df.with_columns(pl.col("timestamp").alias("signal_date"))

# 载入价格后，会把 signal_date 映射到随后的第一个交易日，避免简单地加 1 天时碰到周末或节假日。
# 显示文字：信号日期范围（映射至交易日历之前）：
print("Signal date range (before trading calendar mapping):")
print(f"  {features_with_dates['signal_date'].min()} to {features_with_dates['signal_date'].max()}")

# %% [markdown]
# <a id="load-price-data-for-factor-evaluation"></a>
#
# ## 载入价格数据以评估因子
#
# 严格评估因子需要股票的实际收益。这里使用美国股票数据集（1962-2018），原文称其与 FNSPID 新闻样本期（1999-2023）完全重叠；按给出的年份，两者实际只有部分重叠，从而可以获得多年的每日横截面 IC 观测。

# %%
# 载入美股价格以计算远期收益（生成特征和标签数据集的必需步骤）
# 显示文字：正在载入美股数据用于因子评估……
print("Loading US equities for factor evaluation...")

from data import load_us_equities

price_symbols = (
    news_clean["ticker"].unique().sort().to_list() if "ticker" in news_clean.columns else None
)
prices = load_us_equities(symbols=price_symbols)
# 显示文字：已载入 `{len(prices):,}` 个价格观测值
print(f"Loaded {len(prices):,} price observations")
prices = prices.rename({"symbol": "ticker"})

if "adj_close" not in prices.columns:
    if "adj_factor" in prices.columns:
        prices = prices.with_columns((pl.col("close") * pl.col("adj_factor")).alias("adj_close"))
    elif "adjustment_factor" in prices.columns:
        prices = prices.with_columns(
            (pl.col("close") * pl.col("adjustment_factor")).alias("adj_close")
        )
    else:
        prices = prices.with_columns(pl.col("close").alias("adj_close"))

# 计算远期收益（1 天、5 天、20 天）
prices = prices.sort(["ticker", "timestamp"]).with_columns(
    [
        (pl.col("adj_close").shift(-1).over("ticker") / pl.col("adj_close") - 1).alias(
            "fwd_ret_1d"
        ),
        (pl.col("adj_close").shift(-5).over("ticker") / pl.col("adj_close") - 1).alias(
            "fwd_ret_5d"
        ),
        (pl.col("adj_close").shift(-20).over("ticker") / pl.col("adj_close") - 1).alias(
            "fwd_ret_20d"
        ),
    ]
)

# 将日期转换为字符串以便联接
prices = prices.with_columns(pl.col("timestamp").dt.strftime("%Y-%m-%d").alias("date_str"))
# 显示文字：价格日期范围：`{prices['timestamp'].min()}` 至 `{prices['timestamp'].max()}`
print(f"Price date range: {prices['timestamp'].min()} to {prices['timestamp'].max()}")

# %% [markdown]
# <a id="getting-the-lag-onto-a-tradable-date"></a>
#
# ### 把滞后后的信号对齐到可交易日
#
# 由日期 `t` 的新闻形成的信号，最早能在 `t + 1` 使用，而 `t + 1` 经常并非交易日。简单加一个日历日再按日期相等来联接，会悄悄丢掉每周五及每个假期前一天的新闻。先加一天再取实际存在的下一个交易日，则能保留这些观测。使用向前查找策略的 `join_asof` 就执行这一操作。如果把查找方向颠倒，前视偏差就会在此处进入。


# %%
trading_dates = (
    prices.select(pl.col("timestamp").dt.date().alias("trade_date")).unique().sort("trade_date")
)

# 在 signal_date 上加 1 天，再查找当天或之后的第一个交易日
features_lagged = (
    features_with_dates.with_columns(
        (pl.col("signal_date") + pl.duration(days=CONFIG["signal_lag_days"])).alias("target_date")
    )
    .sort("target_date")
    .join_asof(
        trading_dates,
        left_on="target_date",
        right_on="trade_date",
        strategy="forward",  # 取大于或等于 target_date 的下一个交易日
    )
    .drop("target_date")
    .with_columns(pl.col("trade_date").dt.strftime("%Y-%m-%d").alias("trade_date_str"))
)

# 显示文字：已完成交易日历映射：
print("\nTrading calendar mapping applied:")
# 显示文字：- signal_date：新闻发布日期
print("  - signal_date: when news was published")
# 显示文字：- trade_date：signal_date 之后的下一个交易日（跳过周末和节假日）
print("  - trade_date: next trading date after signal_date (avoids weekends/holidays)")
# 显示文字：信号日期范围：`{features_lagged['signal_date'].min()}` 至 `{features_lagged['signal_date'].max()}`
print(
    f"  Signal date range: {features_lagged['signal_date'].min()} to {features_lagged['signal_date'].max()}"
)
# 显示文字：交易日期范围：`{features_lagged['trade_date'].min()}` 至 `{features_lagged['trade_date'].max()}`
print(
    f"  Trade date range: {features_lagged['trade_date'].min()} to {features_lagged['trade_date'].max()}"
)

# %%
# 核对新闻与价格日期的重叠范围
n_before = len(features_with_dates)
n_after = len(features_lagged.drop_nulls("trade_date"))
if n_before > n_after:
    # 显示文字：已删除 `{n_before - n_after}` 行无法匹配交易日期的记录
    print(f"  Dropped {n_before - n_after} rows with no matching trading date")

# 核对新闻与价格日期的重叠范围
news_dates = set(features_lagged["trade_date_str"].drop_nulls().unique().to_list())
price_dates = set(prices["date_str"].unique().to_list())
overlap_dates = news_dates & price_dates

# 显示文字：日期重叠核验：
print("\nDate overlap validation:")
# 显示文字：新闻对应的交易日：`{len(news_dates):,}`
print(f"  News trade dates: {len(news_dates):,}")
# 显示文字：价格日期：`{len(price_dates):,}`
print(f"  Price dates: {len(price_dates):,}")
# 显示文字：重叠日期：`{len(overlap_dates):,}`
print(f"  Overlapping dates: {len(overlap_dates):,}")

if not overlap_dates:
    # 此时可用于因子评估的行已全部丢失，如果继续，后续单元会写出空的 news_features.parquet，然后无报错结束。因此应在这里停止并报告两个日期范围，明确指出从本笔记本看，新闻样本与价格面板互不重叠。
    news_span = f"{min(news_dates)} to {max(news_dates)}" if news_dates else "empty"
    price_span = f"{min(price_dates)} to {max(price_dates)}" if price_dates else "empty"
    raise ValueError(
        "No trading date carries both news and prices: the lagged news dates span "
        f"{news_span} and the price panel spans {price_span}. The factor cannot be "
        "evaluated against a disjoint price panel, and a downstream notebook reading "
        "the feature file would see an empty one."
    )

if len(overlap_dates) < 100:
    # 显示文字：警告：日期重叠较少（`{len(overlap_dates)}` 天）
    print(f"  WARNING: Small date overlap ({len(overlap_dates)} days)")
    # 显示文字：因子评估的统计功效可能有限
    print("     Factor evaluation may have limited statistical power")
elif len(overlap_dates) < len(news_dates) * 0.5:
    pct = len(overlap_dates) / len(news_dates) * 100
    # 显示文字：警告：只有 `{pct:.1f}`% 的新闻日期具有价格数据
    print(f"  WARNING: Only {pct:.1f}% of news dates have price data")
else:
    # 显示文字：日期重叠足以开展评估
    print("  Sufficient date overlap for evaluation")

# %% [markdown]
# <a id="factor-evaluation-information-coefficient-ic"></a>
#
# ## 因子评估：信息系数（IC）
#
# 信息系数衡量因子与远期收益的横截面秩相关。一贯为正的 IC 表明因子具有预测力。
#
# 因子筛选文献中有两项惯例，可作为解读下列数字的尺度。IC 绝对值达到百分之几时，人们通常认为信号在经济上值得关注；信息比率约达到二分之一，是通常用于称一个信号稳健的门槛。两者都是经验惯例，而非统计检验；这里借它们说明值得关注的数量级。

# %%
# 将特征与收益合并并计算 IC
from scipy.stats import spearmanr

print("=" * 60)
print("INFORMATION COEFFICIENT ANALYSIS")
print("=" * 60)

# 关键：按已滞后的 trade_date 联接，而非 signal_date。这保证第 t 天形成的信号与从第 t+1 天起算的收益匹配。
factor_with_returns = features_lagged.join(
    prices.select(["ticker", "date_str", "fwd_ret_1d", "fwd_ret_5d", "fwd_ret_20d"]),
    left_on=["ticker", "trade_date_str"],
    right_on=["ticker", "date_str"],
    how="inner",
).drop_nulls(["news_surprise", "fwd_ret_1d", "weighted_surprise"])

# 显示文字：合并后的观测数：`{len(factor_with_returns):,}`
print(f"Merged observations: {len(factor_with_returns):,}")

if len(factor_with_returns) > 100:
    # 分别为 news_surprise 和 weighted_surprise 计算每日横截面 IC
    ic_surprise = []
    ic_weighted = []
    # `group_by` 返回的键是单元素元组，所以要在这里解包。直接存下元组，生成的列排序和打印时似乎正常，但它并不是日期，直到把它当日期使用才会暴露问题。
    for (trade_date,), group in factor_with_returns.group_by("trade_date_str"):
        if len(group) >= 10:  # 每天至少需要的股票数
            # 如果某天整个横截面的信号都取同一个值，就无法计算秩相关。直接跳过与事后删除 NaN 等效，也可避免 scipy 为已经处理过的情况再次报警。
            constant_surprise = group["news_surprise"].n_unique() < 2
            constant_weighted = group["weighted_surprise"].n_unique() < 2
            if constant_surprise and constant_weighted:
                continue
            ic1 = (
                np.nan
                if constant_surprise
                else spearmanr(group["news_surprise"], group["fwd_ret_1d"])[0]
            )
            ic2 = (
                np.nan
                if constant_weighted
                else spearmanr(group["weighted_surprise"], group["fwd_ret_1d"])[0]
            )
            if not np.isnan(ic1):
                ic_surprise.append({"timestamp": trade_date, "ic": ic1})
            if not np.isnan(ic2):
                ic_weighted.append({"timestamp": trade_date, "ic": ic2})

    date_column = pl.col("timestamp").str.to_date("%Y-%m-%d")
    ic_surprise_df = pl.DataFrame(ic_surprise).with_columns(date_column).sort("timestamp")
    ic_weighted_df = pl.DataFrame(ic_weighted).with_columns(date_column).sort("timestamp")
else:
    ic_surprise_df = pl.DataFrame()
    ic_weighted_df = pl.DataFrame()

# %%
# 汇总 IC 统计量
if len(ic_surprise_df) > 0:
    # 新闻意外度的 IC
    ic_mean = _safe_scalar(ic_surprise_df["ic"].mean())
    ic_std = _safe_scalar(ic_surprise_df["ic"].std())
    icir = ic_mean / ic_std if ic_std is not None and ic_std > 0 else 0
    t_stat = (
        ic_mean / (ic_std / np.sqrt(len(ic_surprise_df)))
        if ic_std is not None and ic_std > 0
        else 0
    )

    # 显示文字：1 天远期收益 IC（news_surprise）：
    print("\n1-Day Forward Return IC (news_surprise):")
    # 显示文字：IC 均值：`{ic_mean:.4f}`
    print(f"  Mean IC:  {ic_mean:.4f}")
    # 显示文字：IC 标准差：`{ic_std:.4f}`
    print(f"  Std IC:   {ic_std:.4f}")
    print(f"  ICIR:     {icir:.2f}")
    print(f"  t-stat:   {t_stat:.2f}")
    # 显示文字：日期数：`{len(ic_surprise_df)}`
    print(f"  N dates:  {len(ic_surprise_df)}")

# %%
# 加权意外度 IC（核心指标）
if len(ic_surprise_df) > 0:
    wt_mean = _safe_scalar(ic_weighted_df["ic"].mean())
    wt_std = _safe_scalar(ic_weighted_df["ic"].std())
    wt_icir = wt_mean / wt_std if wt_std is not None and wt_std > 0 else 0
    wt_t_stat = (
        wt_mean / (wt_std / np.sqrt(len(ic_weighted_df)))
        if wt_std is not None and wt_std > 0
        else 0
    )

    # 显示文字：1 天远期收益 IC（weighted_surprise = 意外度 × 情绪）：
    print("\n1-Day Forward Return IC (weighted_surprise = surprise × sentiment):")
    # 显示文字：IC 均值：`{wt_mean:.4f}`
    print(f"  Mean IC:  {wt_mean:.4f}")
    # 显示文字：IC 标准差：`{wt_std:.4f}`
    print(f"  Std IC:   {wt_std:.4f}")
    print(f"  ICIR:     {wt_icir:.2f}")
    print(f"  t-stat:   {wt_t_stat:.2f}")

    # 解读。
    print("\nInterpretation:")
    if abs(wt_mean) > abs(ic_mean):
        # 显示文字：[通过] 纳入情绪方向的加权意外度优于原始意外度
        print("  [OK] Weighted surprise (with sentiment direction) outperforms raw surprise")
    else:
        # 显示文字：○ 原始意外度的表现与加入方向的版本相当
        print("  ○ Raw surprise competitive with directional version")
    if abs(wt_mean) > 0.03:
        # 显示文字：[通过] IC 大小说明信号具有经济意义
        print("  [OK] IC magnitude suggests economically meaningful signal")
    else:
        # 显示文字：○ IC 幅度较小（单因子的常见情况）
        print("  ○ IC magnitude is modest (typical for single factors)")
    if wt_icir > 0.5:
        # 显示文字：[通过] ICIR > 0.5 表明信号在统计上具有稳健性
        print("  [OK] ICIR > 0.5 indicates statistically robust signal")
    elif wt_icir > 0.3:
        # 显示文字：○ ICIR 中等，信号存在但噪声较强
        print("  ○ ICIR moderate - signal present but noisy")
    else:
        # 显示文字：[未通过] ICIR 较低，信号可能不可靠
        print("  [FAIL] ICIR low - signal may not be reliable")
else:
    # 显示文字：数据不足以计算 IC
    print("Insufficient data for IC calculation")
    ic_mean, ic_std, icir, wt_mean, wt_icir = 0, 0, 0, 0, 0

# %%
if len(ic_surprise_df) > 0:
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"])

    axes[0].plot(
        ic_weighted_df["timestamp"].to_numpy(),
        ic_weighted_df["ic"].to_numpy(),
        linewidth=0.5,
        color=COLORS["blue"],
    )
    axes[0].axhline(0, color=COLORS["neutral"], linewidth=0.5)
    # 显示文字：均值
    axes[0].axhline(wt_mean, color=COLORS["amber"], linestyle="--", label="Mean")
    # 显示文字：均值上下各一个标准差
    axes[0].fill_between(
        ic_weighted_df["timestamp"].to_numpy(),
        wt_mean - wt_std,
        wt_mean + wt_std,
        alpha=0.2,
        color=COLORS["amber"],
        label="Mean plus and minus one standard deviation",
    )
    axes[0].set_xlabel("Session")
    # 显示文字：信息系数
    axes[0].set_ylabel("Information coefficient")
    # 显示文字：有方向信号的每日横截面 IC
    axes[0].set_title("Daily cross-sectional IC of the directional signal")
    axes[0].legend(fontsize=6)
    fig.autofmt_xdate()

    axes[1].hist(ic_weighted_df["ic"].to_numpy(), bins=50, color=COLORS["blue"])
    axes[1].axvline(0, color=COLORS["neutral"], linewidth=0.5)
    axes[1].axvline(wt_mean, color=COLORS["amber"], linestyle="--", label="Mean")
    axes[1].set_xlabel("Information coefficient")
    axes[1].set_ylabel("Sessions")
    # 显示文字：同一组每日观测值的分布
    axes[1].set_title("Distribution of the same daily values")
    axes[1].legend(fontsize=6)

    # 显示文字：两幅子图。左图按样本中每个交易日绘制一个信息系数，观测构成一条密集带，在较大的正负值之间摆动，没有明显趋势。虚线标出均值，在这一尺度上与零线重合，阴影表示一个标准差的范围。右图是同一组数值的直方图。分布呈宽阔的单峰，几乎覆盖负一到正一的整个区间，中心十分接近零，以至于表示均值的虚线与零线重合。
    show_with_alt(
        fig,
        "Two panels. The left plots one information coefficient per session across the "
        "sample, a dense band swinging between large positive and large negative values with "
        "no trend, around a dashed mean line that sits on the zero line at this scale, inside "
        "a shaded band one standard deviation wide. The right is a histogram of the same "
        "values: one broad hump spanning most of the range from minus one to plus one and "
        "centered so close to zero that its dashed mean line and the zero line coincide.",
    )

# %% [markdown]
# <a id="quintile-spread-analysis"></a>
#
# ## 五分组收益差分析
#
# 每天按因子值将股票分成五组，计算各组平均收益。最高组与最低组之间的收益差（Q5 - Q1）体现因子与未来收益的方向关系。

# %%
# 用 weighted_surprise（主要的方向性特征）进行五分组分析
print("\n" + "=" * 60)
# 显示文字：五分组收益差分析（加权意外度）
print("QUINTILE SPREAD ANALYSIS (Weighted Surprise)")
print("=" * 60)

if len(factor_with_returns) > 100:
    # 在每个交易日内按 weighted_surprise 分成五组。先计算当日排名百分位，再手动划组，因为某些版本的 Polars qcut 可能不会遵循 .over() 的分组设置。
    factor_with_quintiles = factor_with_returns.with_columns(
        # 逐日计算排名百分位（0 至 1）
        (
            (pl.col("weighted_surprise").rank(method="average").over("trade_date_str") - 1)
            / (pl.len().over("trade_date_str") - 1).clip(lower_bound=1)
        ).alias("rank_pct")
    ).with_columns(
        # 按区间划分五组：[0, 0.2) 对应 Q1，[0.2, 0.4) 对应 Q2，依此类推。
        pl.when(pl.col("rank_pct") < 0.2)
        .then(pl.lit("Q1"))
        .when(pl.col("rank_pct") < 0.4)
        .then(pl.lit("Q2"))
        .when(pl.col("rank_pct") < 0.6)
        .then(pl.lit("Q3"))
        .when(pl.col("rank_pct") < 0.8)
        .then(pl.lit("Q4"))
        .otherwise(pl.lit("Q5"))
        .alias("quintile")
    )

# %%
# 计算各五分组的平均收益
if len(factor_with_returns) > 100:
    quintile_returns = (
        factor_with_quintiles.group_by("quintile")
        .agg(
            [
                pl.col("fwd_ret_1d").mean().alias("mean_ret_1d"),
                pl.col("fwd_ret_5d").mean().alias("mean_ret_5d"),
                pl.col("fwd_ret_20d").mean().alias("mean_ret_20d"),
                pl.len().alias("n_obs"),
            ]
        )
        .sort("quintile")
    )

    # 显示文字：按加权意外度划分五组后的平均远期收益：
    print("\nAverage Forward Returns by Weighted Surprise Quintile:")
    print(quintile_returns)

    # 提取 Q5-Q1 收益差
    q5_ret = _safe_scalar(quintile_returns.filter(pl.col("quintile") == "Q5")["mean_ret_1d"][0])
    q1_ret = _safe_scalar(quintile_returns.filter(pl.col("quintile") == "Q1")["mean_ret_1d"][0])
    spread = q5_ret - q1_ret

    # 这是每日数值，不作年化。将一天的差值乘以 252，得到的量并未在这里实际测量，这个差值本身也没有任何不确定性估计。
    # 显示文字：最高组减最低组的 1 天远期收益：`{spread * 10000:.2f}` 个基点
    print(f"Top bucket minus bottom bucket, one-day forward return: {spread * 10000:.2f} bps")
else:
    # 显示文字：数据不足以进行五分组分析
    print("Insufficient data for quintile analysis")
    spread = 0

# %%
if len(factor_with_returns) > 100:
    fig, ax = plt.subplots(figsize=FIGSIZE["single"])

    quintiles = quintile_returns["quintile"].to_list()
    returns_1d = [_safe_scalar(r) * 10000 for r in quintile_returns["mean_ret_1d"].to_list()]

    # 用由浅到深的顺序色阶表示分组顺序，信号最高的一组颜色最深。
    quintile_colors = [
        COLORS["silver_muted"],
        COLORS["recede"],
        COLORS["slate"],
        COLORS["blue_light"],
        COLORS["blue"],
    ]
    bars = ax.bar(quintiles, returns_1d, color=quintile_colors)
    ax.axhline(0, color=COLORS["neutral"], linewidth=0.5)
    # 坐标轴标的是信号本身。若直接将两端分组称为看跌和看涨，就等于把本该由柱形检验的预期方向当成了既定结论。
    # 显示文字：加权意外度分组，最左侧为最低组
    ax.set_xlabel("Weighted surprise bucket, lowest at the left")
    # 显示文字：平均 1 天远期收益（基点）
    ax.set_ylabel("Mean 1-day forward return, basis points")
    # 显示文字：各加权意外度分组的远期收益
    ax.set_title("Forward return by weighted-surprise bucket")

    for bar, val in zip(bars, returns_1d, strict=True):
        ax.annotate(
            f"{val:.1f}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=6,
        )

    # 显示文字：五根柱分别代表五个信号分组，从左至右按信号值升序排列，每根柱都标出以基点计的平均远期收益。各组收益既未逐组上升，也未逐组下降。第四组最高，最左侧的第一组排第二，而信号值最高的最右侧一组却明显最低。
    show_with_alt(
        fig,
        "Five bars, one per signal bucket, ordered from the lowest signal values at the left "
        "to the highest at the right, each labeled with its mean forward return in basis "
        "points. The heights do not rise or fall across the buckets: the tallest is the "
        "fourth, the leftmost is the second tallest, and the rightmost - the bucket the "
        "signal ranks highest - is by some way the shortest.",
    )

# %%
# 因子汇总
# 显示文字：=== 因子评估汇总 ===
print("\n=== Factor Evaluation Summary ===")
# 显示文字：观测总数：`{len(surprise_df):,}`
print(f"Total observations: {len(surprise_df):,}")
# 显示文字：唯一股票代码数：`{surprise_df['ticker'].n_unique()}`
print(f"Unique tickers: {surprise_df['ticker'].n_unique()}")
# 显示文字：日期范围：`{surprise_df['timestamp'].min()}` 至 `{surprise_df['timestamp'].max()}`
print(f"Date range: {surprise_df['timestamp'].min()} to {surprise_df['timestamp'].max()}")

# %% [markdown]
# <a id="alternative-factor-sentiment-momentum"></a>
#
# ## 其他因子：情绪动量
#
# 除了意外度，还可构造其他文本因子：
#
# - **情绪动量**：平均情绪随时间的变化。
# - **报道强度**：新闻文章数（关注度信号）。
# - **主题转移**：报道中主要讨论话题的变化。

# %%
# 报道强度因子（较简单，不需要嵌入向量）
coverage_df = (
    news_clean.group_by(["ticker", pl.col("timestamp").alias("date_str")])
    .agg(pl.len().alias("article_count"))
    .sort(["ticker", "date_str"])
)

# 显示文字：报道强度因子：
print("\nCoverage Intensity Factor:")
print(coverage_df.describe())

# 报道强度高的事件
high_coverage = coverage_df.filter(
    pl.col("article_count") > coverage_df["article_count"].quantile(0.95)
)
# 显示文字：报道强度高的事件（前 5%）：`{len(high_coverage):,}`
print(f"\nHigh coverage events (top 5%): {len(high_coverage):,}")
print(high_coverage.head(10))

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **信号在本样本中无效，这本身就是研究结果。** 方向性信号的信息比率远低于任何常见筛选门槛，t 统计量落在噪声也能产生的范围内，按信号分组也未能排出远期收益的高低。计算流程没有问题，但在这个样本中，产出的信号没有可测得的优势。
# 2. **构造步骤提高了某个统计量，并不表示该步骤奏效。** 将意外度乘以情绪的符号，系数确实朝预期方向移动了。但它只是从一个无法与零区分的值变成另一个同样无法与零区分的值，这并不能验证这一构造。构造本身能预言各分组收益的走势，而实测排序与预期相矛盾。
# 3. **按单期报告收益差，并给出区间，避免年化。** 此处的组间收益差是两个合并样本均值之差，没有附带不确定性估计。上面的 t 统计量检验的是每日系数的均值，衡量的并非同一数量，无法代替收益差的检验。乘以一年的交易日数，会把数字换算成实际上从未测量过的量。若要估计区间，应构造每日多空收益，再把所得序列当作样本。这正是 `08_text_feature_evaluation` 所做的。
# 4. **在按文章汇总任何信息之前先去重。** 通讯社将同一篇文章分发给许多媒体，直接从原始数据计算平均情绪或报道数量会反复计入同一条新闻。在股票—日期组内做精确匹配和前缀哈希的复杂度为线性，而两两比较相似度为平方量级。
# 5. **按事件日回看与按实际时间回看含义不同。** 意外度回溯每只股票自身有新闻的日期，因此报道稀疏的标的有的会回看到数年前，有的会完全掉出样本。留下的主要是高关注度股票，这里的每个数字都以这种筛选为前提。
# 6. **当天的信号只能使用过去的信息，每个步骤都须遵守。** 嵌入、汇总、回看窗口和收益对齐都要逐项检查。任意一次不谨慎的联接，都可能使后续所有数字失去意义，后果远不止结果偏乐观。
#
# <a id="the-scope-these-numbers-have"></a>
#
# ### 这些数字的适用范围
#
# 研究覆盖同一个新闻语料库、同一个样本期中的部分股票，评估期限为一天至二十天。`08_text_feature_evaluation` 对本篇写出的特征重新进行诊断，通过另一条路径得到了相同的结论。

# %% [markdown]
# <a id="save-features--labels-dataset"></a>
#
# ## 保存包含特征与标签的数据集
#
# 保存完整特征集，并把远期收益作为下游机器学习建模的标签。该数据集可用于第 12 章（梯度提升）或第 16 章（策略模拟）的回测。

# %%
# 保存特征和标签数据集
from utils.paths import get_output_dir

OUTPUT_DIR = get_output_dir(10, "fnspid")
output_path = OUTPUT_DIR / "news_features.parquet"

# 输出目录不存在时创建它
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 选择最终要保留的特征列
# Note: signal_date = when news was published, trade_date = when signal can be used
# 标准 'date' 列取 trade_date，以对齐下游评估
output_df = factor_with_returns.select(
    [
        "ticker",
        pl.col("trade_date").alias(
            "date"
        ),  # 标准日期：实际可以使用信号的日期，供评估使用
        pl.col("signal_date").alias("news_date"),  # 新闻发布的日期
        pl.col("trade_date_str").alias("trade_date"),  # 提供字符串版本以便使用
        "news_surprise",
        "sentiment_mean",
        "sentiment_std",
        "weighted_surprise",
        "sentiment_momentum",
        "coverage_count",
        "fwd_ret_1d",
        "fwd_ret_5d",
        "fwd_ret_20d",
    ]
).drop_nulls()

output_df.write_parquet(output_path)

# %%
print("\n" + "=" * 60)
print("OUTPUT DATASET SAVED")
print("=" * 60)
print(f"Path: {output_path}")
# 显示文字：观测数：`{len(output_df):,}`
print(f"Observations: {len(output_df):,}")
print(f"Tickers: {output_df['ticker'].n_unique()}")
# 显示文字：新闻日期范围：`{output_df['news_date'].min()}` 至 `{output_df['news_date'].max()}`
print(f"News date range: {output_df['news_date'].min()} to {output_df['news_date'].max()}")
# 显示文字：交易日期范围：`{output_df['trade_date'].min()}` 至 `{output_df['trade_date'].max()}`
print(f"Trade date range: {output_df['trade_date'].min()} to {output_df['trade_date'].max()}")
print("\nSchema:")
for col in output_df.columns:
    dtype = output_df[col].dtype
    print(f"  {col}: {dtype}")

# %%
# 保存本次运行的元数据，以便复现和进行下游验证
run_metadata = {
    "embedding_model": CONFIG["embedding_model"],
    "sentiment_model": CONFIG["sentiment_model"],
    "lookback_days": CONFIG["lookback_days"],
    "signal_lag_days": CONFIG["signal_lag_days"],
    "dedup_threshold": CONFIG["dedup_threshold"],
    "lookback_type": "news_days",  # 回看该股票此前 20 个有新闻的日期，不是 20 个交易日
    "random_seed": SEED,
    "n_observations": len(output_df),
    "n_tickers": output_df["ticker"].n_unique(),
    "date_range": {
        "news_date_min": str(output_df["news_date"].min()),
        "news_date_max": str(output_df["news_date"].max()),
        "trade_date_min": str(output_df["date"].min()),
        "trade_date_max": str(output_df["date"].max()),
    },
}

metadata_path = OUTPUT_DIR / "run_metadata.json"
with open(metadata_path, "w") as f:
    json.dump(run_metadata, f, indent=2, default=str)
# 显示文字：运行元数据已保存到：`{metadata_path}`
print(f"\nRun metadata saved to: {metadata_path}")

# %%
# 将结果汇总保存到输出目录，与 news_features.parquet 放在一起
results_output_dir = get_chapter_dir(10) / "output" / "news_return_signals"
results_output_dir.mkdir(parents=True, exist_ok=True)
results_file = results_output_dir / "results.md"
with open(results_file, "w") as f:
    f.write("# News-Based Alpha Signals Results\n\n")
    f.write("## Data Summary\n")
    f.write(f"- News articles processed: {len(news_clean):,}\n")
    f.write(f"- Unique tickers: {n_tickers:,}\n")
    f.write(f"- Ticker-date observations: {total_ticker_dates:,}\n")
    f.write(f"- Factor observations (after lookback): {len(features_df):,}\n")
    f.write(f"- Observations with returns: {len(output_df):,}\n\n")
    f.write("## Features Computed\n")
    f.write("- `news_surprise`: Cosine distance from 20-day embedding baseline (0-1)\n")
    f.write("- `sentiment_mean`: Average FinBERT polarity per ticker-date (-1 to +1)\n")
    f.write("- `sentiment_std`: Polarity disagreement across articles\n")
    f.write("- `weighted_surprise`: surprise × sign(sentiment) - THE KEY FEATURE\n")
    f.write("- `sentiment_momentum`: Change in avg sentiment vs 20 days ago\n")
    f.write("- `coverage_count`: Article count per ticker-date\n\n")
    f.write("## Factor Evaluation\n")
    f.write(f"- Raw Surprise IC: {ic_mean:.4f} (ICIR: {icir:.2f})\n")
    f.write(f"- Weighted Surprise IC: {wt_mean:.4f} (ICIR: {wt_icir:.2f})\n")
    if "spread" in dir() and spread != 0:
        f.write(f"- Q5-Q1 Spread (1d): {spread * 10000:.1f} bps\n\n")
    else:
        f.write("- Q5-Q1 Spread: N/A (insufficient data)\n\n")
    f.write("## Output Dataset\n")
    f.write(f"- Path: {output_path}\n")
    f.write(f"- Observations: {len(output_df):,}\n\n")
    f.write("## Key Insight\n")
    f.write("Raw 'surprise' alone is insufficient—we need sentiment DIRECTION to create\n")
    f.write("a tradeable signal. The weighted_surprise = surprise × sign(sentiment)\n")
    f.write("captures whether unusual news is bullish or bearish.\n\n")
    f.write("## Look-Ahead Bias Prevention\n")
    f.write("Signals are lagged by 1 day: news from date t creates signals used on date t+1.\n")
    f.write("This ensures all information was available before the trading decision.\n")

# 显示文字：结果已保存到：`{results_file}`
print(f"\nResults saved to: {results_file}")

# %% [markdown]
# <a id="summary"></a>
#
# ## 小结
#
# 本笔记本在部分股票上构造了两个源自新闻的信号，并用远期收益评估它们。两者的表现都无法与零区分。信息比率远低于上文提到的常用筛选门槛，t 统计量落在噪声可以产生的范围内，按信号分组也未能以构造时预期的方向排出收益高低。
#
# 将意外度乘以情绪的符号确实提高了相关系数。但系数只是从一个无法与零区分的值升至另一个同样无法与零区分的值，并未为该构造提供证据。分组排序是唯一一项能在事前根据构造形式预测结果形态的检验，实测形态却与预期相反。
#
# `08_text_feature_evaluation` 会读取这里写出的特征，使用更多的预测期限进行相同的诊断。
