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
# <a id="asset-embeddings-word2vec-applied-to-portfolios"></a>
#
# # 资产嵌入：将 Word2Vec 应用于投资组合
#
# **第 10 章：文本特征工程**
# **相关小节**：分布假设和 Word2Vec 见第 10.2 节
#
# **Docker 镜像**：`ml4t-py312`
#
# > **需要 Docker**：本笔记本使用 `gensim`，而该库无法在仓库其他部分使用的
# > Python 版本下编译。请使用以下命令运行：
# > ```bash
# > docker compose --profile py312 run --rm py312 python 10_text_feature_engineering/02_asset_embeddings.py
# > ```
#
# <a id="purpose"></a>
#
# ## 目的
# 本笔记本演示如何将 Word2Vec 这一自然语言处理（NLP）的基础嵌入方法
# 从文本推广到金融资产。正如出现在相似上下文中的词含义相近，
# 出现在相似投资组合中的股票也可能具有相似的基本面特征。
#
# 我们使用机构的 13F 持仓数据训练 Word2Vec，将：
# - **投资组合**视为句子（有序的词序列）
# - **股票**视为词（句子中的词元）
# - **持仓排序**视为词序（按持仓规模对股票排序）
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# 完成本笔记本后，你将能够：
# - 将 Word2Vec（skip-gram）应用于非文本数据
# - 根据机构持仓构造“投资组合句子”
# - 使用 gensim 的 Word2Vec 训练资产嵌入
# - 利用嵌入距离寻找经济特征相似的股票
# - 理解 NLP 与量化金融之间的联系
#
# <a id="academic-foundation"></a>
#
# ## 研究依据
# - **Gabaix, Koijen, Richmond & Yogo (2025)**《资产嵌入》（Asset Embeddings），
#   NBER 工作论文 33651。作者表明，投资组合持仓包含“与资产定价相关的全部信息”，
#   并演示了如何将 Word2Vec、BERT 和推荐系统应用于机构持仓数据。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
# - 本章第 10.2 节（分布假设、Word2Vec）。
# - 关于 Skip-gram 在文本上的工作机制，见 `01_word2vec_training.py`。
# - `data/equities/positioning/13f/bulk/2024Q3/` 下的 2024Q3 批量 13F 持仓面板数据
#   （通过 `data/equities/positioning/13f_download.py --mode bulk --quarters 2024Q3` 下载）。

# %%
# 中文说明
# 资产嵌入：将 Word2Vec 应用于投资组合，利用机构的 13F 持仓数据训练股票嵌入。
"""Asset Embeddings: Word2Vec Applied to Portfolios - train stock embeddings from institutional 13F holdings data."""

import json
import warnings
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from gensim.models import Word2Vec

from data import load_13f_stock_features
from utils.config import ML4T_DATA_PATH
from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

# gensim 基于较旧的 NumPy ABI 编译 Cython 扩展，并通过已弃用的路径调用 scipy。
# 这两类警告都出现在导入时，都无法反映下方数值计算中的问题。
# 计算本身产生的警告仍会显示。
warnings.filterwarnings("ignore", category=DeprecationWarning, module="gensim")
warnings.filterwarnings("ignore", category=UserWarning, module="gensim")

# %% tags=["parameters"]
# 生产环境默认值，Papermill 会在持续集成时注入覆盖值
SEED = 42
MAX_INSTITUTIONS = 500  # 2024Q3 批量申报数据中按持仓数量排名前 K 的机构
QUARTER = "2024Q3"

# %%
# 为保证可复现性，Python 的 random、NumPy 和 Torch（如已安装）统一使用同一来源的随机种子。
set_global_seeds(SEED)

CONFIG = {
    "random_seed": SEED,
    "embedding_dim": 100,
    "window_size": 5,
    "min_count": 5,
    "sg": 1,  # Skip-gram
    "epochs": 10,
    "workers": 1,  # 使用单个工作线程以保证可复现性（多线程 Word2Vec 的结果具有不确定性）
    "benchmark": {
        "position_ranges": [(2, 10), (10, 50), (50, 200)],
        "samples_per_range": 25,
        "bootstrap_iterations": 1000,
    },
}

print("=" * 70)
print("EXPERIMENT CONFIGURATION")
print("=" * 70)
print(json.dumps(CONFIG, indent=2))
print("=" * 70)


# %% [markdown]
# <a id="the-core-insight-portfolios-as-sentences"></a>
#
# ## 核心思路：把投资组合视为句子
#
# 在 NLP 中，Word2Vec 学到的是，出现在相似上下文中的词含义相近。
# **skip-gram** 的训练目标是根据给定的目标词预测上下文词。
#
# Gabaix 等（2025）将这一思路应用于投资组合：
#
# | NLP 领域 | 金融领域 |
# |------------|----------------|
# | 句子 | 投资组合（股票按权重排序） |
# | 词 | 股票 |
# | 上下文窗口 | 排名相近的持仓（权重相近） |
# | 含义相近 | 投资特征相似 |
#
# **核心思路**：投资者会给特征相似的股票分配相近的组合权重。
# 如果 AAPL 和 MSFT 在侧重科技股的投资组合中经常分列第 2 和第 3 大持仓，
# 它们的嵌入就应当相似。

# %% [markdown]
# <a id="load-and-prepare-holdings-data"></a>
#
# ## 加载并准备持仓数据
#
# 每家管理资产超过 100 百万美元的机构投资者都必须按季度向美国证券交易委员会（SEC）提交 13F-HR 申报文件。
# 我们使用 2024Q3 申报期的批量数据，选取持仓数量最多的 500 家机构。
# 这样既有足够多的投资组合为 Word2Vec 提供有意义的共现信号，
# 又能将训练的计算量控制在可行范围内。

# %%
bulk_path = (
    ML4T_DATA_PATH
    / "equities"
    / "positioning"
    / "13f"
    / "bulk"
    / QUARTER
    / "institutional_holdings.parquet"
)
# 显示文字：正在从 `{bulk_path.relative_to(ML4T_DATA_PATH)}` 加载 13F 批量持仓数据...
print(f"Loading 13F bulk holdings from {bulk_path.relative_to(ML4T_DATA_PATH)}...")
holdings_full = pl.read_parquet(bulk_path)
# 显示文字：已加载 `{holdings_full.height:,}` 条持仓记录，涉及 `{holdings_full['cik'].n_unique():,}` 家机构
print(
    f"Loaded: {holdings_full.height:,} holdings across {holdings_full['cik'].n_unique():,} institutions"
)

# 选取持仓数量排名前 K 的机构。这种选法倾向于选中分散投资的基金，
# 其投资组合提供的共现信号最丰富。
institution_sizes = holdings_full.group_by("cik").len().sort("len", descending=True)
selected_ciks = institution_sizes.head(MAX_INSTITUTIONS)["cik"].to_list()
holdings = holdings_full.filter(pl.col("cik").is_in(selected_ciks))

# 显示文字：已选取排名前 `{MAX_INSTITUTIONS:,}` 的机构：共 `{holdings.height:,}` 条持仓记录，涉及 `{holdings['cusip'].n_unique():,}` 只不同的股票
print(
    f"Selected top-{MAX_INSTITUTIONS:,} institutions: {holdings.height:,} holdings, "
    f"{holdings['cusip'].n_unique():,} unique stocks"
)

stock_features = load_13f_stock_features()
cusip_to_name = dict(zip(stock_features["cusip"], stock_features["issuer_name"], strict=False))
# 对于整理后的 stock_features 文件未收录的股票，从批量持仓数据的发行人列补充名称
for cusip, name in zip(holdings["cusip"].to_list(), holdings["issuer"].to_list(), strict=False):
    if cusip and cusip not in cusip_to_name and name:
        cusip_to_name[cusip] = name
# 显示文字：有名称元数据的股票数：`{len(cusip_to_name):,}`
print(f"Stocks with name metadata: {len(cusip_to_name):,}")

# %%
# 按申报持仓总市值排名靠前的机构。
holdings.group_by("company_name").agg(
    pl.col("value_thousands").sum().alias("total_value_kusd"),
    pl.col("cusip").n_unique().alias("n_positions"),
).sort("total_value_kusd", descending=True).head(10)

# %% [markdown]
# <a id="create-portfolio-sentences"></a>
#
# ## 构造投资组合句子
#
# 我们按照 Gabaix 等（2025）的方法，将每个投资组合转换为一个“句子”：
# 1. 按机构标识符（CIK）对持仓分组
# 2. 对每家机构的股票按持仓市值降序排列
# 3. 将排好序的股票标识符列表作为一个“句子”
#
# 这样就保留了核心思路：组合权重相近的股票（在句子中的“位置”相近）
# 应当具有相似的嵌入。

# %% [markdown]
# 每家机构对应一个句子，构造句子时务必去重。同一申报主体可能在一个季度内提交
# 多份 13F-HR 文件，例如修订申报或不同子公司的单独申报，因此同一只股票可能在同一个
# `cik` 下出现多次。如果保留重复记录，同一只股票就会在句子中与自身相邻，
# 让模型学到它与自身共现。排序前，对每个机构与股票的组合只保留最大的申报持仓市值，
# 即可消除这种重复。


# %%
portfolio_positions = (
    holdings.group_by(["cik", "cusip"])
    .agg(pl.col("value_thousands").max())
    .sort(["cik", "value_thousands"], descending=[False, True])
)

portfolio_sentences = portfolio_positions.group_by("cik", maintain_order=True).agg(
    pl.col("cusip").alias("stocks")
)

sentences = portfolio_sentences["stocks"].to_list()
sentence_lengths = [len(s) for s in sentences]

# 显示文字：投资组合数（机构数）：`{len(sentences):,}`
print(f"Number of portfolios (institutions): {len(sentences):,}")
# 显示文字：股票与持仓位置的配对总数：        `{sum(sentence_lengths):,}`
print(f"Total stock-position pairs:        {sum(sentence_lengths):,}")
# 显示文字：组合持股数 - 最小值 / 中位数 / 最大值：`{min(sentence_lengths)}` / `{int(np.median(sentence_lengths))}` / `{max(sentence_lengths)}`
print(
    f"Portfolio size - min / median / max: {min(sentence_lengths)} / "
    f"{int(np.median(sentence_lengths))} / {max(sentence_lengths)}"
)

# %%
# 列出第一个投资组合的前 10 大持仓，方便预览。
preview_cik = portfolio_sentences["cik"][0]
preview_name = holdings.filter(pl.col("cik") == preview_cik)["company_name"].first()
preview_rows = [
    {"position": i + 1, "cusip": cusip, "issuer": cusip_to_name.get(cusip, "Unknown")[:40]}
    for i, cusip in enumerate(sentences[0][:10])
]
# 显示文字：投资组合预览：`{preview_name}`（CIK `{preview_cik}`）- 前 10 大持仓
print(f"\nPreview portfolio: {preview_name} (CIK {preview_cik}) - top-10 positions")
pl.DataFrame(preview_rows)

# %% [markdown]
# <a id="train-word2vec-on-portfolios"></a>
#
# ## 用投资组合训练 Word2Vec
#
# 按照论文的方法，我们使用 gensim 的 Word2Vec，
# 采用 **skip-gram** 架构（sg=1）。
#
# 关键参数：
# - `vector_size=100`：嵌入维度
# - `window=5`：上下文窗口（与目标位置相距不超过 5 个位置）
# - `sg=1`：Skip-gram（根据目标词预测上下文）
# - `min_count=5`：仅保留出现在 5+ 个投资组合中的股票

# %%
# 训练 Word2Vec
# 显示文字：正在用投资组合句子训练 Word2Vec...
print("Training Word2Vec on portfolio sentences...")

EMBEDDING_DIM = CONFIG["embedding_dim"]
WINDOW_SIZE = CONFIG["window_size"]
MIN_COUNT = CONFIG["min_count"]

model = Word2Vec(
    sentences=sentences,
    vector_size=EMBEDDING_DIM,
    window=WINDOW_SIZE,
    min_count=MIN_COUNT,
    sg=CONFIG["sg"],  # Skip-gram
    workers=CONFIG["workers"],
    epochs=CONFIG["epochs"],
    seed=SEED,
)

# 显示文字：词表大小（股票数）：`{len(model.wv):,}`
print(f"Vocabulary size (stocks): {len(model.wv):,}")
# 显示文字：嵌入维度：`{model.wv.vector_size}`
print(f"Embedding dimension: {model.wv.vector_size}")

# 统计词表中的每只股票被多少家机构持有，后续用来消除名称查询的歧义，
# 并选出持有机构最多的股票绘制 t-SNE 图。
occurrence_counts: dict[str, int] = {c: 0 for c in model.wv.key_to_index}
for sentence in sentences:
    for cusip in sentence:
        if cusip in occurrence_counts:
            occurrence_counts[cusip] += 1

# %% [markdown]
# <a id="why-skip-gram-works-for-portfolios"></a>
#
# ## 为什么 Skip-gram 适用于投资组合
#
# skip-gram 的训练目标是根据目标词预测上下文词，模型由此学习嵌入。
# 以投资组合为例：
#
# **训练示例**：假设伯克希尔的持仓按规模从大到小排列为 [AAPL, AMEX, KO, BAC, OXY]，
# 我们遮蔽第 3 个位置（KO），再根据上下文（第 2 个位置的 AMEX 和第 4 个位置的 BAC）
# 预测 KO。
#
# **结果**：在许多投资组合中处于相近位置的股票会获得相似的嵌入，
# 因为它们具有机构投资者看重的相似投资特征。
#
# Gabaix 等（2025）指出：“根据投资组合理论，投资者会给资产嵌入相似的资产
# 分配相近的组合权重。”

# %% [markdown]
# <a id="finding-similar-stocks"></a>
#
# ## 寻找相似股票
#
# 学得嵌入后，我们就可以找出在嵌入空间中距离最近的股票。
# 机构投资者对待这些股票的方式相似。


# %%
import re


def neighbours_frame(query: str, top_k: int = 10) -> pl.DataFrame:
    # 中文说明
    # 返回 `query` 在嵌入空间中最近的 k 个邻居（按 CUSIP 或名称中的完整词匹配）。
    """Return the top-k embedding neighbours of `query` (CUSIP or whole-word name match)."""
    if query in model.wv:
        cusip = query
    else:
        # 按完整词匹配发行人名称，避免查询 "APPLE" 时匹配到 PINEAPPLE。
        # 先将标点统一替换为空格，使 "COCA COLA" 这类带空格的查询也能匹配
        # 带连字符的发行人名称（"COCA-COLA CO"），同时保留 \b 词边界约束。
        pattern = re.compile(rf"\b{re.escape(query.upper())}\b")

        def _norm(name: str) -> str:
            return re.sub(r"[^A-Z0-9]+", " ", name.upper())

        matching = [c for c, n in cusip_to_name.items() if n and pattern.search(_norm(n))]
        if not matching:
            return pl.DataFrame(
                {
                    "probe": [query],
                    "rank": [0],
                    "cusip": [None],
                    "issuer": ["<not found>"],
                    "similarity": [None],
                }
            )
        # 优先选择词表中被最多投资组合持有的匹配项（即持有机构最多的股票）。
        in_vocab = [c for c in matching if c in model.wv]
        if in_vocab:
            in_vocab.sort(key=lambda c: -occurrence_counts.get(c, 0))
            cusip = in_vocab[0]
        else:
            cusip = matching[0]
    if cusip not in model.wv:
        return pl.DataFrame(
            {
                "probe": [query],
                "rank": [0],
                "cusip": [cusip],
                "issuer": ["<below min_count>"],
                "similarity": [None],
            }
        )
    label = f"{cusip_to_name.get(cusip, 'Unknown')} ({cusip})"
    rows = []
    for rank, (sim_cusip, similarity) in enumerate(
        model.wv.most_similar(cusip, topn=top_k), start=1
    ):
        rows.append(
            {
                "probe": label,
                "rank": rank,
                "cusip": sim_cusip,
                "issuer": cusip_to_name.get(sim_cusip, "Unknown")[:40],
                "similarity": float(similarity),
            }
        )
    return pl.DataFrame(rows)


# %%
neighbour_tables = {
    query: neighbours_frame(query, top_k=8)
    for query in ["APPLE", "MICROSOFT", "COCA COLA", "JPMORGAN"]
}

# 合并为一张表展示。
pl.concat(neighbour_tables.values())

# %% [markdown]
# <a id="visualizing-asset-embeddings"></a>
#
# ## 可视化资产嵌入
#
# 我们使用 t-SNE 将 100 维嵌入投影到 2 维平面上。
# 聚在一起的股票具有相似的机构持股模式。

# %%
# 获取全部嵌入
all_cusips = list(model.wv.key_to_index.keys())
all_embeddings = np.array([model.wv[c] for c in all_cusips])
# 显示文字：正在可视化 `{len(all_cusips):,}` 只股票的嵌入...
print(f"Visualizing {len(all_cusips):,} stock embeddings...")

# 按前面计算的出现次数选取前 500 只股票。
top_cusips = sorted(occurrence_counts.keys(), key=lambda c: occurrence_counts[c], reverse=True)[
    :500
]
# 使用字典查找（O(1)）代替 list.index()（O(n)），以提高效率
cusip_to_idx = {c: i for i, c in enumerate(all_cusips)}
top_indices = [cusip_to_idx[c] for c in top_cusips]
subset_embeddings = all_embeddings[top_indices]
subset_cusips = [all_cusips[i] for i in top_indices]

# 显示文字：已选取持有机构最多的 `{len(subset_cusips)}` 只股票用于可视化
print(f"Selected {len(subset_cusips)} most widely-held stocks for visualization")

# %% [markdown]
# <a id="measuring-the-claim-rather-than-projecting-it"></a>
#
# ### 在原空间中检验假设
#
# 这里的假设是，由相同机构持有的股票最终会彼此接近。这个判断涉及模型百维空间中的距离，
# 因此应当直接在这个空间中度量。
#
# 二维投影虽然直观，却无法检验这一假设。t-SNE 对点云边缘的点造成的扭曲最严重，
# 而这里的超大市值股票恰好位于边缘。在这个子集上运行 t-SNE，会把它们全都挤到紧贴左侧边界的同一点上。
# 乍看之下这像是有力的证据，其实只是投影本身的特性。
#
# 因此，我们选出那些耳熟能详的超大市值股票，计算它们两两之间的相似度，
# 再从其余被广泛持有的股票中随机抽样，计算这些超大市值股票与样本股票的相似度，以作比较。
# 如果嵌入空间的几何结构由共同持股决定，前一组的平均相似度应高于后一组。

# %%
highlight_keywords = [
    "APPLE",
    "MICROSOFT",
    "NVIDIA",
    "AMAZON",
    "GOOGLE",
    "META",
    "TESLA",
    "BERKSHIRE",
    "JPMORGAN",
    "EXXON",
]
mega_caps = [
    (c, cusip_to_name.get(c, ""))
    for c in subset_cusips
    if cusip_to_name.get(c, "")
    and any(kw in cusip_to_name.get(c, "").upper() for kw in highlight_keywords)
]
mega_cusips = [c for c, _ in mega_caps]
mega_labels = [name[:18] for _, name in mega_caps]
# 显示文字：词表中找到的知名超大市值股票数：`{len(mega_cusips)}`
print(f"Recognizable mega-caps found in the vocabulary: {len(mega_cusips)}")

others = [c for c in subset_cusips if c not in set(mega_cusips)]
rng_pairs = np.random.default_rng(SEED)
comparison = list(rng_pairs.choice(others, size=min(100, len(others)), replace=False))

within = [
    model.wv.similarity(a, b) for i, a in enumerate(mega_cusips) for b in mega_cusips[i + 1 :]
]
across = [model.wv.similarity(a, b) for a in mega_cusips for b in comparison]

# 显示文字：超大市值股票之间的平均相似度：        `{np.mean(within):.3f}`
print(f"Mean similarity among the mega-caps:        {np.mean(within):.3f}")
# 显示文字：与其他被广泛持有的股票的平均相似度：`{np.mean(across):.3f}`
print(f"Mean similarity to other widely-held stocks: {np.mean(across):.3f}")

# %%
similarity_matrix = np.array(
    [[model.wv.similarity(a, b) for b in mega_cusips] for a in mega_cusips]
)

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
image = ax.imshow(similarity_matrix, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(mega_labels)))
ax.set_yticks(range(len(mega_labels)))
ax.set_xticklabels(mega_labels, rotation=90, fontsize=6)
ax.set_yticklabels(mega_labels, fontsize=6)
# 显示文字：余弦相似度
fig.colorbar(image, ax=ax, shrink=0.7, label="Cosine similarity")
# 显示文字：知名持仓股票之间的余弦相似度
ax.set_title("Cosine similarity among widely recognized holdings")

# 显示文字：方阵显示词表中知名大公司股票嵌入之间的余弦相似度。这些公司包括软件和消费科技企业、一家银行、一家石油巨头、一家汽车制造商和一家多元化集团。矩阵侧边与底边按相同顺序列出公司名称，色标从零处的浅色渐变为一处的深色。这张图直接在模型自身的空间中考察共同持股假设，无需经过二维投影。
show_with_alt(
    fig,
    "A square matrix of cosine similarities between the embeddings of the large, widely "
    "recognized companies the vocabulary carries - software and consumer-technology names, a "
    "bank, an oil major, a carmaker and a conglomerate - with the same names down the side "
    "and across the bottom in the same order, and a colorbar shaded light at zero to dark at "
    "one. Drawn to put the co-ownership claim in the model's own space rather than in a "
    "two-dimensional projection.",
)

# %% [markdown]
# 输出的两个均值用于检验假设，矩阵则展示相似度的具体分布。这些公司的股票彼此接近，
# 与从其他被广泛持有的股票中随机抽取的样本距离较远，符合共同持股假设的预期：
# 规模达到 13F 申报门槛的机构持有其中大多数股票，因此这些股票会出现在相同的投资组合中，持仓排名也相近。
#
# 矩阵还揭示了均值无法体现的信息。矩阵分为两块：科技股彼此接近，银行、石油巨头、
# 汽车制造商和多元化集团则构成较为松散的第二组，两块之间的单元格颜色较浅。
# 如果不同股票的共同持股模式有别，就会呈现这样的图形，但这幅图本身无法检验这种解释：
# 这九只股票虽然都被广泛持有，被持有的频率却不同，这里并未在保持频率不变的条件下考察持有机构的差异。
# 下文的基准测试才会实际与按持有普遍程度预测的结果作比较。
#
# 需要明确这一结果尚不能证明什么。这些股票是样本中持有机构最多的股票，
# 几乎与所有股票都有共现。即使一种方法仅仅因为出现频率高就把所有高频股票放在一起，
# 也会产生相同的图形。要区分这两种解释，需要一个本身就按持有普遍程度进行预测的基线。
# 下文的基准测试在均匀随机基线之外加入了这一基线。

# %% [markdown]
# <a id="managed-portfolio-benchmark-masked-asset-prediction"></a>
#
# ## 受托管理投资组合基准测试：预测被遮蔽的资产
#
# 这是 Gabaix 等（2025）的关键实证检验。基准测试要回答的问题是：
# **给定投资组合的其余持仓，能否利用嵌入识别被移除的那只股票？**
#
# 方法：
# 1. 对每个测试组合遮蔽一个持仓位置（例如第 5 大持仓）
# 2. 根据相邻位置的上下文预测哪只股票被遮蔽
# 3. 报告 accuracy@k：真实股票是否出现在排名前 k 的预测中？
#
# 这直接检验了 Word2Vec 的假设：在投资组合中排名相近的股票
# 应当具有相似的嵌入。

# %%
# 受托管理投资组合基准测试简介
print("=" * 70)
# 显示文字：受托管理投资组合基准测试：预测被遮蔽的资产
print("MANAGED PORTFOLIO BENCHMARK: Masked Asset Prediction")
print("=" * 70)

# %% [markdown]
# <a id="predict-masked-asset"></a>
#
# ### 预测被遮蔽的资产
# 给定一个遮蔽了某项持仓的投资组合，根据相邻持仓预测被遮蔽的股票。


# %%
def predict_masked_asset(portfolio: list, mask_position: int, model, window: int = 5) -> list:
    # 中文说明
    # 根据相邻持仓提供的上下文预测被遮蔽的资产。
    #
    # 参数：
    #     portfolio: 按持仓市值排序的 CUSIP 列表
    #     mask_position: 待遮蔽位置的索引（从 0 开始）
    #     model: 已训练的 Word2Vec 模型
    #     window: 上下文窗口大小
    #
    # 返回值：
    #     排名靠前的预测结果，以 (cusip, score) 元组列表表示
    """
    Predict the masked asset using context from surrounding positions.

    Args:
        portfolio: List of CUSIPs ordered by holding value
        mask_position: Index of position to mask (0-indexed)
        model: Trained Word2Vec model
        window: Context window size

    Returns:
        List of (cusip, score) tuples for top predictions
    """
    if mask_position >= len(portfolio):
        return []

    # 获取上下文窗口（被遮蔽位置周围的持仓）
    start = max(0, mask_position - window)
    end = min(len(portfolio), mask_position + window + 1)

    context = []
    for i in range(start, end):
        if i != mask_position and portfolio[i] in model.wv:
            context.append(portfolio[i])

    if not context:
        return []

    # 利用上下文预测：对上下文嵌入取平均，查找与之相似的股票
    try:
        predictions = model.wv.most_similar(positive=context, topn=100)
        return predictions
    except KeyError:
        return []


# %% [markdown]
# <a id="hitrecord-and-benchmark-evaluation"></a>
#
# ### HitRecord 与基准评估
# 记录每个样本的预测结果，并汇总基准测试指标。


# %%
@dataclass
class HitRecord:
    # 中文说明
    # 一次被遮蔽资产预测的结果记录。
    """Record of a single masked asset prediction outcome."""

    # 这条记录所属投资组合的索引。从同一投资组合抽取的持仓位置共享该组合的上下文，
    # 因此彼此并不独立。对这些记录重采样时，必须以整个投资组合为单位，
    # 不能单独抽取持仓位置。
    portfolio: int
    # 被遮蔽的资产。保留它是为了让对照预测器在完全相同的一组试验上接受评分，
    # 无需另行抽取持仓位置。
    target: str
    bucket: str  # 持仓排名区间标签
    hit1: int  # 若 rank <= 1 则为 1，否则为 0
    hit5: int  # 若 rank <= 5 则为 1，否则为 0
    hit10: int  # 若 rank <= 10 则为 1，否则为 0
    rr: float  # 排名倒数（找到时为 1/rank，否则为 0）


# %% [markdown]
# <a id="run-benchmark-evaluation"></a>
#
# ### 运行基准评估
# 从各投资组合中抽取持仓位置加以遮蔽，并计算准确率指标。


# %%
def evaluate_benchmark(
    portfolios: list,
    model,
    position_ranges: list = [(2, 10), (10, 50), (50, 200)],
    samples_per_range: int = 100,
) -> tuple[dict, list[HitRecord]]:
    # 中文说明
    # 采用稳健的抽样方法运行遮蔽资产预测基准测试。
    #
    # 由于投资组合较少，而每个组合持有的股票很多，我们从每个组合中抽取多个位置加以遮蔽，
    # 以提高统计检验功效。
    #
    # 参数：
    #     portfolios: 投资组合句子列表
    #     model: 已训练的 Word2Vec 模型
    #     position_ranges: 定义待测持仓排名区间的 (start, end) 元组列表
    #     samples_per_range: 每个区间抽取并遮蔽的位置数
    #
    # 返回值：
    #     元组 (aggregate_metrics_dict, list_of_hit_records)
    #     - aggregate_metrics: 包含各持仓排名区间准确率指标的字典
    #     - hit_records: 各样本的结果，用于正确计算自助法置信区间
    """
    Run the masked asset prediction benchmark with robust sampling.

    Since we have few portfolios but many stocks per portfolio, we sample
    multiple masked positions from each portfolio for statistical power.

    Args:
        portfolios: List of portfolio sentences
        model: Trained Word2Vec model
        position_ranges: List of (start, end) tuples defining position ranges to test
        samples_per_range: Number of masked positions to sample per range

    Returns:
        Tuple of (aggregate_metrics_dict, list_of_hit_records)
        - aggregate_metrics: Dictionary with accuracy metrics by position range
        - hit_records: Per-sample outcomes for correct bootstrap CI computation
    """
    # 收集每个样本的命中记录，以便正确实施自助法
    hit_records: list[HitRecord] = []

    np.random.seed(SEED)

    for portfolio_index, portfolio in enumerate(portfolios):
        for start, end in position_ranges:
            label = f"pos_{start + 1}-{end}"

            # 获取该区间内的有效位置
            valid_positions = [
                i for i in range(start, min(end, len(portfolio))) if portfolio[i] in model.wv
            ]

            if not valid_positions:
                continue

            # 抽取待测试的持仓位置
            n_samples = min(samples_per_range, len(valid_positions))
            test_positions = np.random.choice(valid_positions, n_samples, replace=False)

            for mask_pos in test_positions:
                true_asset = portfolio[mask_pos]

                predictions = predict_masked_asset(portfolio, mask_pos, model)
                if not predictions:
                    continue

                # 查找真实资产在预测结果中的排名
                pred_cusips = [p[0] for p in predictions]
                if true_asset in pred_cusips:
                    rank = pred_cusips.index(true_asset) + 1
                    hit_records.append(
                        HitRecord(
                            portfolio=portfolio_index,
                            target=true_asset,
                            bucket=label,
                            hit1=int(rank <= 1),
                            hit5=int(rank <= 5),
                            hit10=int(rank <= 10),
                            rr=1.0 / rank,
                        )
                    )
                else:
                    hit_records.append(
                        HitRecord(
                            portfolio=portfolio_index,
                            target=true_asset,
                            bucket=label,
                            hit1=0,
                            hit5=0,
                            hit10=0,
                            rr=0.0,
                        )
                    )

    # 根据原始记录汇总指标
    results = {}
    for start, end in position_ranges:
        label = f"pos_{start + 1}-{end}"
        bucket_records = [r for r in hit_records if r.bucket == label]
        n = len(bucket_records)
        if n > 0:
            results[label] = {
                "hits@1": sum(r.hit1 for r in bucket_records) / n,
                "hits@5": sum(r.hit5 for r in bucket_records) / n,
                "hits@10": sum(r.hit10 for r in bucket_records) / n,
                "mrr": sum(r.rr for r in bucket_records) / n,
                "total": n,
            }
        else:
            results[label] = {"hits@1": 0, "hits@5": 0, "hits@10": 0, "mrr": 0, "total": 0}

    return results, hit_records


# %%
# 运行基准测试
SAMPLES_PER_RANGE = CONFIG["benchmark"]["samples_per_range"]
POSITION_RANGES = CONFIG["benchmark"]["position_ranges"]
# 显示文字：正在运行遮蔽资产预测基准测试...
print("\nRunning masked asset prediction benchmark...")
# 显示文字：正在测试持仓排名区间 `{POSITION_RANGES}`
print(f"Testing position ranges {POSITION_RANGES}")
# 显示文字：从每个投资组合的每个排名区间抽取 `{SAMPLES_PER_RANGE}` 个位置。
print(f"Sampling {SAMPLES_PER_RANGE} positions per range from each portfolio.\n")

benchmark_results, hit_records = evaluate_benchmark(
    sentences,
    model,
    position_ranges=POSITION_RANGES,
    samples_per_range=SAMPLES_PER_RANGE,
)

# 显示结果
benchmark_table = pl.DataFrame(
    [
        {
            "position_range": label,
            "hits_at_1": metrics["hits@1"],
            "hits_at_5": metrics["hits@5"],
            "hits_at_10": metrics["hits@10"],
            "mrr": metrics["mrr"],
            "n": metrics["total"],
        }
        for label, metrics in benchmark_results.items()
    ]
)
benchmark_table

# %%
# 与随机基线比较，并给出自助法置信区间
print("\n" + "=" * 70)
# 显示文字：与随机基线比较（含自助法置信区间）
print("COMPARISON TO RANDOM BASELINE (with Bootstrap CI)")
print("=" * 70)

vocab_size = len(model.wv)
random_hits1 = 1 / vocab_size
random_hits5 = 5 / vocab_size
random_hits10 = 10 / vocab_size

# 显示文字：词表大小：`{vocab_size:,}` 只股票
print(f"Vocabulary size: {vocab_size:,} stocks")
# 显示文字：随机基线（解析值）：
print("\nRandom baseline (analytical):")
print(f"  Hits@1:  {random_hits1:.4%} (= 1/{vocab_size:,})")
print(f"  Hits@5:  {random_hits5:.4%} (= 5/{vocab_size:,})")
print(f"  Hits@10: {random_hits10:.4%} (= 10/{vocab_size:,})")


# %% [markdown]
# <a id="bootstrap-confidence-intervals"></a>
#
# ### 自助法置信区间
# 使用每个样本的原始命中记录计算基准测试指标的置信区间。


# %%
def bootstrap_by_portfolio(
    records: list, n_iterations: int = 1000, alpha: float = 0.025
) -> tuple[float, float]:
    # 中文说明
    # 以整个投资组合为重采样单位，计算 Hits@5 命中率的百分位数区间。
    #
    # 每个投资组合贡献多个被遮蔽的位置，它们来自同一份持仓清单，
    # 上下文窗口有所重叠，因此预测结果也会一起波动。如果按位置重采样，就会把这些结果视为相互独立，
    # 得到的区间会过窄，低估实际的抽样变异。
    # 对整个组合重采样可以将同一组合中的位置保留在一起。
    """Percentile interval for the Hits@5 rate, resampling portfolios rather than positions.

    Each portfolio contributes many masked positions drawn from one holdings list with
    overlapping context windows, so those outcomes move together. Resampling positions would
    treat them as independent and return an interval narrower than the sampling variation
    warrants. Resampling whole portfolios keeps each one's positions together.
    """
    by_portfolio: dict[int, list[int]] = {}
    for record in records:
        by_portfolio.setdefault(record.portfolio, []).append(record.hit5)

    groups = list(by_portfolio.values())
    rng = np.random.default_rng(SEED)
    means = []
    for _ in range(n_iterations):
        drawn = rng.integers(0, len(groups), len(groups))
        pooled = [hit for index in drawn for hit in groups[index]]
        means.append(np.mean(pooled))
    return float(np.percentile(means, alpha * 100)), float(np.percentile(means, (1 - alpha) * 100))


def bootstrap_metrics(
    hit_records: list[HitRecord], n_iterations: int = 1000, confidence: float = 0.95
) -> dict:
    # 中文说明
    # 计算基准测试指标的自助法置信区间。
    #
    # 为正确估计不确定性，直接使用每个样本的原始命中记录，
    # 保留实际的抽样分布，无需根据汇总后的命中率重建分布。
    #
    # 参数：
    #     hit_records: HitRecord 列表，记录每个样本的结果
    #     n_iterations: 自助抽样次数
    #     confidence: 置信水平（默认 95%）
    #
    # 返回值：
    #     包含各持仓排名区间均值和置信区间的字典
    """
    Compute bootstrap confidence intervals for benchmark metrics.

    Uses raw per-sample hit records for correct uncertainty estimation,
    preserving the actual sampling distribution rather than reconstructing
    from aggregate rates.

    Args:
        hit_records: List of HitRecord with per-sample outcomes
        n_iterations: Number of bootstrap samples
        confidence: Confidence level (default 95%)

    Returns:
        Dictionary with mean and CI for each position bucket
    """
    alpha = (1 - confidence) / 2

    # 按持仓排名区间对记录分组
    buckets = {}
    for record in hit_records:
        if record.bucket not in buckets:
            buckets[record.bucket] = []
        buckets[record.bucket].append(record)

    bootstrap_stats = {}
    for label, records in buckets.items():
        if not records:
            continue

        hits5_indicators = np.array([r.hit5 for r in records])
        n = len(hits5_indicators)

        lower, upper = bootstrap_by_portfolio(records, n_iterations=n_iterations, alpha=alpha)

        bootstrap_stats[label] = {
            "mean": np.mean(hits5_indicators),
            "ci_lower": lower,
            "ci_upper": upper,
            "n": n,
            "n_portfolios": len({r.portfolio for r in records}),
        }

    return bootstrap_stats


# 显示文字：自助法置信区间（迭代 `{CONFIG['benchmark']['bootstrap_iterations']}` 次）：
print(
    f"\nBootstrap confidence intervals ({CONFIG['benchmark']['bootstrap_iterations']} iterations):"
)
boot_stats = bootstrap_metrics(
    hit_records, n_iterations=CONFIG["benchmark"]["bootstrap_iterations"]
)

for label, stats in boot_stats.items():
    # 显示文字：`{label}`：Hits@5 = `{stats['mean']:.1%}` [95% 置信区间：`{stats['ci_lower']:.1%}` - `{stats['ci_upper']:.1%}`] (n=`{stats['n']}`)
    print(
        f"  {label}: Hits@5 = {stats['mean']:.1%} "
        f"[95% CI: {stats['ci_lower']:.1%} - {stats['ci_upper']:.1%}] "
        f"(n={stats['n']})"
    )

# %% [markdown]
# <a id="one-number-over-all-of-it-pooled-rather-than-averaged"></a>
#
# ### 合并全部结果计算总体命中率
#
# 要用一个命中率概括整项基准测试，必须对所有被遮蔽的位置一起计算，不能直接对各组的命中率取平均。
# 各组的位置数相差很大。如果对三组命中率取平均，含四千个位置的组和含一万二千个位置的组权重就会相同，
# 得出的数字并不对应任何一组实际试验的命中率。
#
# 出于同样的原因，总体命中率的置信区间也必须从合并后的结果用自助法估计。
# 将三组置信区间的端点分别取平均，所得的两个数不具备任何覆盖率性质，
# 既不是总体命中率的置信区间，也不是其他任何量的置信区间。
#
# 重采样应以投资组合为单位，不能单独抽取被遮蔽的位置。每个组合在每个排名区间最多提供一百个位置，
# 这些位置来自同一份持仓清单，上下文窗口有所重叠，因此预测结果也会一起波动。
# 如果按位置重采样，就会把它们视为相互独立，得到的区间会过窄，低估实际的抽样变异。
#
# 报告总体结果时应引用合并命中率，但在这里，它提供的信息最少。它主要由持仓排名靠后的两个大组决定，
# 而这些位置的预测难度最大。因此，总体命中率低估了该方法在组合头部持仓上的表现，
# 又高估了它在尾部持仓上的表现。上面的分组结果表才能体现这一发现。

# %%
pooled_hits5 = np.array([r.hit5 for r in hit_records])
pooled_rate = pooled_hits5.mean()
pooled_lower, pooled_upper = bootstrap_by_portfolio(
    hit_records, n_iterations=CONFIG["benchmark"]["bootstrap_iterations"]
)

# 显示文字：已评分的遮蔽位置数：`{len(pooled_hits5):,}`，来自 `{len({r.portfolio for r in hit_records}):,}` 个投资组合
print(
    f"Masked positions scored: {len(pooled_hits5):,} "
    f"from {len({r.portfolio for r in hit_records}):,} portfolios"
)
# 显示文字：合并 Hits@5：`{pooled_rate:.1%}` [95% 置信区间：`{pooled_lower:.1%}` - `{pooled_upper:.1%}`]
print(f"Pooled Hits@5: {pooled_rate:.1%} [95% CI: {pooled_lower:.1%} - {pooled_upper:.1%}]")
# 显示文字：随机基线 Hits@5：`{random_hits5:.4%}`
print(f"Random baseline Hits@5: {random_hits5:.4%}")
# 显示文字：相对于随机基线的倍数：`{pooled_rate / random_hits5:.0f}`x [95% 置信区间：`{pooled_lower / random_hits5:.0f}`x - `{pooled_upper / random_hits5:.0f}`x]
print(
    f"Improvement over random: {pooled_rate / random_hits5:.0f}x "
    f"[95% CI: {pooled_lower / random_hits5:.0f}x - {pooled_upper / random_hits5:.0f}x]"
)

# %% [markdown]
# <a id="the-baseline-that-actually-competes"></a>
#
# ### 真正有竞争力的基线
#
# 超过从一万一千只股票中等概率抽取的结果，说明不了多少问题。值得检验的是，
# 嵌入是否学到了哪些股票经常被一起持有。另一种解释是，嵌入只学到了哪些股票常见，
# 因此基线预测器必须只利用股票被持有的普遍程度。
#
# 最简单的做法是完全忽略当前投资组合，始终给出样本中持有机构最多的五只股票。
#
# 评分直接使用已有的命中记录，无需再次遍历投资组合。
# 基准测试从每个组合的每个排名区间抽取有限数量的位置，并跳过上下文窗口为空的位置。
# 如果重新生成试验，得到的位置集合和各组权重就会不同，而在两个不同总体上得到的结果无法作有意义的比较。

# %%
most_popular = sorted(occurrence_counts, key=occurrence_counts.get, reverse=True)[:10]
popular_top5, popular_top10 = set(most_popular[:5]), set(most_popular)

popularity_hits5 = np.array([int(r.target in popular_top5) for r in hit_records])
popularity_hits10 = np.array([int(r.target in popular_top10) for r in hit_records])
popularity_rate5 = float(popularity_hits5.mean())
popularity_rate10 = float(popularity_hits10.mean())

assert len(popularity_hits5) == len(pooled_hits5), "the two predictors must score the same trials"

# 显示文字：两个预测器共同评分的试验数：`{len(pooled_hits5):,}`
print(f"Trials scored by both predictors: {len(pooled_hits5):,}")
# 显示文字：始终预测持有机构最多的五只股票：Hits@5 = `{popularity_rate5:.1%}`
print(f"Always answering the five most-held stocks: Hits@5 = {popularity_rate5:.1%}")
# 显示文字：始终预测持有机构最多的十只股票：  Hits@10 = `{popularity_rate10:.1%}`
print(f"Always answering the ten most-held stocks:  Hits@10 = {popularity_rate10:.1%}")
# 显示文字：嵌入模型在相同试验上的结果：         Hits@5 = `{pooled_rate:.1%}`
print(f"The embeddings, on the same trials:         Hits@5 = {pooled_rate:.1%}")

# %% [markdown]
# 两个预测器预测的是同一批被遮蔽的位置，因此可以直接比较两者的命中率。
# 解读时应看两个命中率之差，单看任何一个都不够：这个差值衡量的是，在已知哪些股票被广泛持有的基础上，
# 组合的其余持仓还能提供多少额外的预测信息。

# %%
# 可视化基准测试结果
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"])

# 左图：各持仓排名区间的准确率
labels = list(benchmark_results.keys())
hits5 = [m["hits@5"] for m in benchmark_results.values()]
hits10 = [m["hits@10"] for m in benchmark_results.values()]

ax = axes[0]
x = np.arange(len(labels))
width = 0.35
ax.bar(x - width / 2, hits5, width, label="Hits@5", color=COLORS["blue"])
ax.bar(x + width / 2, hits10, width, label="Hits@10", color=COLORS["amber"])
ax.axhline(
    y=random_hits5, color=COLORS["neutral"], linestyle="--", label=f"Random@5 ({random_hits5:.2%})"
)
# 显示文字：持仓在组合中的排名（按持仓市值）
ax.set_xlabel("Position in the portfolio, by holding value")
# 显示文字：被遮蔽持仓的识别率
ax.set_ylabel("Share of masked positions recovered")
# 显示文字：各持仓排名区间的 Hits@5 和 Hits@10
ax.set_title("Hits@5 and Hits@10 by portfolio position")
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=15, fontsize=7)
ax.legend(fontsize=7)
ax.set_ylim(0, max(max(hits10), 0.01) * 1.3)

# 右图：各持仓排名区间的 MRR
mrrs = [m["mrr"] for m in benchmark_results.values()]
ax = axes[1]
ax.bar(x, mrrs, color=COLORS["blue"])
ax.set_xlabel("Position in the portfolio, by holding value")
# 显示文字：平均倒数排名
ax.set_ylabel("Mean reciprocal rank")
# 显示文字：各持仓排名区间的平均倒数排名
ax.set_title("Mean reciprocal rank by portfolio position")
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=15, fontsize=7)

# 显示文字：左右两幅图的横轴均为相同的三个持仓排名区间，按组合中的持仓市值从大到小排列。左图每个区间有两根柱，分别对应图例中的两种识别率，接近零的虚线表示均匀随机基线。从第一组到第三组，两根柱都大幅降低，到第三组时已接近虚线。右图显示相同区间的平均倒数排名，也呈现相同的下降趋势。
show_with_alt(
    fig,
    "Two panels sharing the same three position buckets on their horizontal axes, ordered "
    "from the largest holdings in a portfolio to the smallest. The left panel has a pair of "
    "bars per bucket for the two recovery rates named in its legend, against a dashed line "
    "near zero for the uniform-random baseline; both bars fall steeply from the first bucket "
    "to the third, and by the third they sit close to that line. The right panel shows mean "
    "reciprocal rank over the same buckets and falls in the same way.",
)

# %% [markdown]
# <a id="benchmark-interpretation"></a>
#
# ## 解读基准测试结果
#
# - **Hits@k**：在全部预测中，被遮蔽的真实股票出现在上下文嵌入的 k 个最近邻中的比例。
# - **MRR**：真实股票在预测结果中的排名倒数的平均值，上限为 1。
#
# 可以对照上表检查以下两种现象：
#
# 1. 持仓排名的分组效应：不同基金的头部持仓（市值最大的持仓）较为一致，
#    因此相邻持仓具有预测力。排名靠后的持仓噪声更大，Hits@k 通常随之下降。
# 2. 相对于随机基线解析值（`5 / vocab_size`）的提升：即使只用单个季度的 500 个投资组合训练 Word2Vec，
#    其命中率也应比随机基线高一至两个数量级，随机基线应远在模型的自助法置信区间之外。
#
# Gabaix 等（2025）使用的正是这一遮蔽资产基准测试，
# 用以比较 Word2Vec、BERT 和推荐系统的嵌入。

# %% [markdown]
# <a id="connection-to-the-paper"></a>
#
# ## 与论文的联系
#
# Gabaix 等（2025）比较了三种嵌入方法：
#
# 1. **推荐系统（RS）**：对投资者与资产构成的持仓矩阵做主成分分析（PCA）
# 2. **Word2Vec**：对投资组合句子应用 Skip-gram（即本笔记本的方法）
# 3. **BERT**：使用带注意力机制的 Transformer 生成上下文相关的嵌入
#
# 本笔记本实现了第二种方法，并在单个季度的 13F 持仓快照上复现了遮蔽持仓的基准测试流程。
# 论文还比较了三种方法，并报告了估值方差方面的结果。这里没有复现这些结果，上述实验也未对其进行衡量。
# 下文的要点会说明各项数值的来源。

# %% [markdown]
# <a id="applications"></a>
#
# ## 应用
#
# 资产嵌入可用于以下实际任务：
#
# <a id="1-stock-substitution"></a>
#
# ### 1. 股票替代
# 当交易约束导致原股票无法交易时，寻找替代股票。
#
# <a id="2-portfolio-diversification"></a>
#
# ### 2. 投资组合分散化
# 衡量实际的分散化程度：在嵌入空间中相距较远的持仓，
# 比彼此接近的持仓更加分散。
#
# <a id="3-crowding-detection"></a>
#
# ### 3. 交易拥挤度检测
# 跟踪嵌入的变化。向密集区域移动的股票
# 可能面临交易拥挤带来的不利影响。
#
# <a id="4-risk-modeling"></a>
#
# ### 4. 风险建模
# 嵌入相似度可以捕捉收益率协方差未能体现的关系。

# %%
# 示例：投资组合分散化分析
# 显示文字：投资组合分散化分析
print("\nPortfolio Diversification Analysis")
print("=" * 50)

# 从被广泛持有的股票中随机选取 5 只
sample_cusips = np.random.choice(subset_cusips[:100], size=5, replace=False)
sample_names = [cusip_to_name.get(c, "Unknown")[:25] for c in sample_cusips]

# 显示文字：示例投资组合：
print("Sample portfolio:")
for name in sample_names:
    print(f"  - {name}")

# 计算股票两两之间的相似度
sims = []
for i, c1 in enumerate(sample_cusips):
    for c2 in sample_cusips[i + 1 :]:
        sims.append(model.wv.similarity(c1, c2))

# 显示文字：两两相似度的平均值：`{np.mean(sims):.3f}`
print(f"\nAverage pairwise similarity: {np.mean(sims):.3f}")
# 显示文字：（数值越低，表示从机构持股模式看，投资组合越分散）
print("(Lower = more diversified in terms of institutional ownership patterns)")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **Word2Vec 也适用于文本以外的数据**：可以把投资组合看作句子，把股票看作词。
#
# 2. **Skip-gram 从持仓排序中学习**：在投资组合中按权重排序时，
#    排名相近的股票会得到相似的嵌入向量。
#
# 3. **Gabaix 等人（2025）认为，持仓数据包含充足的信息**，足以用于
#    资产定价。本笔记本未复现该证明。我们实现了论文中的一种嵌入方法
#    （对投资组合句子应用 Skip-gram），并使用单个季度的 13F 持仓快照，
#    在 ~500 个投资组合上复现了掩码资产预测的基准测试流程。
#    本笔记本实际测得的指标包括上文输出的 Hits@k 和 MRR，
#    同时还给出了自助法置信区间以及相对于随机基线的提升倍数。
#
# 4. **请区分论文报告的数值与本笔记本测得的数值。** Gabaix 等人报告了估值方差的结果，
#    并与仅基于文本的嵌入进行了比较。本笔记本未进行这两项测量。
#    本笔记本实际测得的是各持仓排名区间的命中率、合并所有区间后的总体命中率
#    及其自助法置信区间，以及相对于随机基线的提升倍数。
#    其余结果请参阅原论文，不能从这里的测量结果推断。
#
# 5. **实际应用**：寻找替代股票、分散投资、
#    检测交易拥挤，以及改进风险模型。

# %%
# 将模型和结果保存到输出目录
chapter_dir = get_chapter_dir(10)
output_dir = chapter_dir / "output" / "asset_embeddings"
output_dir.mkdir(parents=True, exist_ok=True)
model_path = output_dir / "asset_word2vec.model"
model.save(str(model_path))
# 显示文字：模型已保存至：`{model_path}`
print(f"\nModel saved to: {model_path}")

# %%
# 用于验证结果可复现性的 JSON 文件
results_artifact = {
    "config": CONFIG,
    "data_summary": {
        "portfolios": len(sentences),
        "vocabulary_size": len(model.wv),
        "embedding_dim": EMBEDDING_DIM,
        "min_count": MIN_COUNT,
    },
    "benchmark_results": {
        label: {
            "hits_at_5": m["hits@5"],
            "hits_at_10": m["hits@10"],
            "mrr": m["mrr"],
            "n_samples": m["total"],
        }
        for label, m in benchmark_results.items()
    },
    "random_baseline": {
        "hits_at_5": random_hits5,
        "hits_at_10": random_hits10,
        "vocab_size": vocab_size,
    },
    "bootstrap_ci": {
        label: {
            "mean": stats["mean"],
            "ci_lower_95": stats["ci_lower"],
            "ci_upper_95": stats["ci_upper"],
            "n": stats["n"],
        }
        for label, stats in boot_stats.items()
    },
    "popularity_baseline": {
        "hits5": popularity_rate5,
        "hits10": popularity_rate10,
    },
    "pooled_hits5": {
        "point_estimate": float(pooled_rate),
        "ci_lower_95": float(pooled_lower),
        "ci_upper_95": float(pooled_upper),
        "n_positions": int(len(pooled_hits5)),
    },
    "improvement_over_random": {
        "point_estimate": float(pooled_rate / random_hits5),
        "ci_lower_95": float(pooled_lower / random_hits5),
        "ci_upper_95": float(pooled_upper / random_hits5),
    },
}

# %%
json_file = output_dir / "results.json"
with open(json_file, "w") as f:
    json.dump(results_artifact, f, indent=2)

# %%
# Markdown 摘要
results_file = output_dir / "results.md"
with open(results_file, "w") as f:
    f.write("# Asset Embeddings Results\n\n")
    f.write("## Method\n")
    f.write("- Word2Vec (skip-gram) trained on portfolio sentences\n")
    f.write("- Portfolios = sentences, stocks = words, position order = word order\n")
    f.write(f"- Random seed: {SEED}\n\n")
    f.write("## Data Summary\n")
    f.write(f"- Portfolios (institutions): {len(sentences):,}\n")
    f.write(f"- Vocabulary (stocks): {len(model.wv):,}\n")
    f.write(f"- Embedding dimension: {EMBEDDING_DIM}\n")
    f.write(f"- Context window: {WINDOW_SIZE}\n")
    f.write(f"- Min count (stock must appear in N portfolios): {MIN_COUNT}\n\n")
    f.write("## Managed Portfolio Benchmark\n")
    f.write("Masked asset prediction (paper's key test for Word2Vec):\n\n")
    f.write("| Position Range | Hits@5 | 95% CI | Hits@10 | MRR | N |\n")
    f.write("|----------------|--------|--------|---------|-----|---|\n")
    for label, m in benchmark_results.items():
        ci = boot_stats.get(label, {})
        ci_str = f"[{ci.get('ci_lower', 0):.1%}-{ci.get('ci_upper', 0):.1%}]" if ci else "N/A"
        f.write(
            f"| {label} | {m['hits@5']:.1%} | {ci_str} | {m['hits@10']:.1%} | {m['mrr']:.3f} | {m['total']} |\n"
        )
    f.write("\n### Random Baseline Comparison\n")
    f.write(f"- Vocabulary size: {vocab_size:,} stocks\n")
    f.write(f"- Random Hits@5: {random_hits5:.4%} (= 5/{vocab_size:,})\n")
    f.write(
        f"- Pooled Hits@5: {pooled_rate:.1%} "
        f"[95% CI: {pooled_lower:.1%} - {pooled_upper:.1%}], over {len(pooled_hits5):,} positions\n"
        f"- **Improvement over random: {pooled_rate / random_hits5:.0f}x** "
        f"[95% CI: {pooled_lower / random_hits5:.0f}x - {pooled_upper / random_hits5:.0f}x]\n"
        f"- Always answering the five most-held stocks: Hits@5 = {popularity_rate5:.1%}\n\n"
    )
    f.write("## Key Insight\n")
    f.write("Word2Vec on portfolio data learns stock representations that capture\n")
    f.write("institutional investor behavior. The masked asset prediction benchmark\n")
    f.write("demonstrates the method's practical utility for portfolio construction.\n\n")
    f.write("Reference: Gabaix et al. (2025).\n")

# 显示文字：结果已保存至：
print("Results saved to:")
print(f"  - {results_file}")
print(f"  - {json_file}")
