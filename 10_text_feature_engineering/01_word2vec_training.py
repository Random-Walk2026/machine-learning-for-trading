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
# <a id="word2vec-what-a-words-neighbors-can-and-cannot-tell-you"></a>
#
# # Word2Vec：从一个词的邻居中能看出什么，又看不出什么
#
# **第 10 章：文本特征工程**
# **对应章节**：第 10.2 节，介绍分布假设与 Word2Vec
#
# **Docker 镜像**：`ml4t-py312`
#
# > **需要 Docker**：本笔记本使用 `gensim`，它无法在本仓库其余部分使用的
# > Python 版本下构建。请使用以下命令运行：
# > ```bash
# > docker compose --profile py312 run --rm py312 python 10_text_feature_engineering/01_word2vec_training.py
# > ```
#
# <a id="what-this-notebook-is-for"></a>
#
# ## 本笔记本的用途
#
# Word2Vec 把一个想法转化为数值表示：一个词可以用出现在它旁边的词来描述。理解这个想法有双重用处，因为第 10 章还把完全相同的方法用于投资组合，用与某只股票一同持有的其他股票来描述它。
#
# 本笔记本用一个由金融语句组成的小型语料库训练模型，再考察得到的向量究竟学到了什么。答案比单纯展示方法有效更有意思：共现会拉近出现在相同句子里的词，而财经作者与 `profit` 写在同一句里的词就包括 `loss`。模型学到的是主题，情感极性与主题是两回事。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 学完本笔记本后，你将能够：
#
# - 用自己的句子训练 Word2Vec 模型，并说明五个主要参数各自如何影响结果。
# - 通过最近邻表判断模型衡量的是什么，而不把它当作同义词表。
# - 展示为什么基于共现的模型会把反义词放在一起，并指出在哪些情况下，这会使它成为不合适的特征。
# - 比较用几千个领域句子训练的模型与用数十亿个通用句子训练的模型，说明两者各自具备对方所缺少的什么。
#
# <a id="prerequisites"></a>
#
# ## 预备知识
#
# - 本章第 10.2 节。
# - 词表是模型保留的所有不重复词元的集合。上下文窗口指定一个词左右两侧各有多少个词算作它的邻居。除此之外，无需其他预备知识。
#
# <a id="related-notebooks"></a>
#
# ## 相关笔记本
#
# - `02_asset_embeddings.py` - 将同样的 Skip-gram 方法用于 13F 投资组合
# - `03_sentiment_evolution.py` - 将静态嵌入与 TF-IDF 和 Transformer 模型进行比较

# %%
# 中文说明
# 用金融语句训练 Word2Vec，并解读向量编码的信息。
"""Train Word2Vec on financial sentences and read what the vectors encode."""

import contextlib
import io
import json
import re
import warnings
from collections import Counter

import gensim.downloader as api
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from gensim.models import Word2Vec

from data import load_financial_phrasebank as load_financial_phrasebank_canonical
from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

# gensim 使用较旧的 NumPy ABI 构建 Cython 扩展，并通过 scipy 已弃用的路径导入 `scipy.linalg`。
# 这两类警告都出现在导入时，都无法反映本笔记本自身数值运算中的问题。
# 其他警告仍会显示。
warnings.filterwarnings("ignore", category=DeprecationWarning, module="gensim")
warnings.filterwarnings("ignore", category=UserWarning, module="gensim")

# %% tags=["parameters"]
# 生产环境的默认设置 - Papermill 会在 CI 中注入覆盖值
SEED = 42

# %%
# 可复现性 - 为 Python 的 random、NumPy 和 Torch（如已安装）统一设置随机种子。
set_global_seeds(SEED)

CONFIG = {
    "random_seed": SEED,
    "word2vec": {
        "vector_size": 100,
        "window": 5,
        "min_count": 3,
        "sg": 1,  # 1 表示使用 Skip-gram，0 表示使用 CBOW
        "negative": 10,  # 负采样
        "workers": 1,  # 设为 1 以保证可复现性（workers > 1 时结果具有不确定性）
        "epochs": 20,
    },
    "dataset": {
        "name": "takala/financial_phrasebank",
        "subset": "sentences_allagree",
    },
    "pretrained_comparison": "glove-wiki-gigaword-100",
}

print(json.dumps(CONFIG, indent=2))


# %% [markdown]
# <a id="the-one-assumption"></a>
#
# ## 唯一的假设
#
# 用 J. R. Firth 在 1957 年的话说，“要了解一个词，就看它常与哪些词为伴。”Word2Vec 把这句话转化为一个优化问题：如果两个词周围出现的是同一批词，优化过程就会让它们的向量趋于一致。预测任务有两种设定，区别仅在于方向。**Skip-gram** 根据给定的词预测它的邻词，**CBOW** 根据给定的邻词预测这个词。
#
# 这一假设的影响比乍看之下更深。它把“相似”定义为*用在相同的位置*，这与*意思相同*是两回事。如果语料库在相同的句式中使用两个反义词，按模型得到的定义，这两个词就是相似的，它给出的结果也会如此。本笔记本的其余部分主要探讨这两种“相似”之间的差距。

# %% [markdown]
# <a id="the-corpus"></a>
#
# ## 语料库
#
# Financial PhraseBank 收录了几千个来自财经新闻的句子，每句都由人工标注情感。`sentences_allagree` 子集只保留所有标注者评分一致的句子，在四个子集中标注最干净，规模也最小。规模正是后文比较的重点：这是一个领域语料库，规模并不大。


# %%
# 加载 Financial PhraseBank
def load_financial_phrasebank() -> pl.DataFrame:
    # 中文说明
    # 从本地标准存储位置加载 Financial PhraseBank 数据集。
    """Load Financial PhraseBank dataset from canonical local storage."""
    return load_financial_phrasebank_canonical()


# 显示文字：正在加载 Financial PhraseBank...
print("Loading Financial PhraseBank...")
df = load_financial_phrasebank()
# 显示文字：已加载 `{len(df):,}` 个句子
print(f"Loaded {len(df):,} sentences")
df.head()


# %% [markdown]
# 这里刻意采用最简单可行的分词方法：转为小写，去掉标点，按空白字符切分，再丢弃长度为一个字符的词元。注意它*没有*去掉数字，这个选择会影响下面的每一项结果。报道业绩的句子中有大量数字，它们会与词语争夺模型的注意。


# %%
def tokenize(text: str) -> list[str]:
    # 中文说明
    # 转为小写，去掉标点，按空白字符切分，丢弃长度为一个字符的词元。
    """Lowercase, strip punctuation, split on whitespace, drop single characters."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    tokens = text.split()
    return [t for t in tokens if len(t) > 1]


# 对所有句子分词
sentences = [tokenize(s) for s in df["sentence"].to_list()]
# 显示文字：句子总数：`{len(sentences):,}`
print(f"Total sentences: {len(sentences):,}")
# 显示文字：词元总数：`{sum((len(s) for s in sentences)):,}`
print(f"Total tokens: {sum(len(s) for s in sentences):,}")
# 显示文字：分词后的句子示例：
print("\nSample tokenized sentence:")
print(sentences[0])

# %% [markdown]
# 下面是用 `min_count` 过滤之前出现频率最高的十五个词元。与任何语料库一样，功能词位居前列。值得注意的是 `eur` 和 `mn` 的排名也很靠前：货币和数量级标记都是这个语料库中最常见的词元，它们所标示的数字也在词表中。


# %%
all_tokens = [t for s in sentences for t in s]
token_counts = Counter(all_tokens)
# 显示文字：经 min_count 过滤前的不重复词元数：`{len(token_counts):,}`
print(f"Distinct tokens before min_count filter: {len(token_counts):,}")

vocab_freq = pl.DataFrame(
    {
        "token": [t for t, _ in token_counts.most_common(15)],
        "count": [c for _, c in token_counts.most_common(15)],
    }
)
vocab_freq

# %% [markdown]
# <a id="training"></a>
#
# ## 训练
#
# 五个参数决定训练结果，各自回答一个不同的问题：
#
# - `vector_size` 决定用多少个数来描述一个词。容量越大，就需要越多文本才能充分利用。通常取 100 到 300，这个语料库的规模不足以支持取上限。
# - `window` 决定一个词左右两侧各有多少个词算作邻词。窗口小时，模型学到哪些词在短语中可以互换；窗口大时，模型学到哪些词属于同一主题。
# - `min_count` 会滤掉出现次数低于该值的词，因为仅凭寥寥几次出现，无法确定向量的位置。
# - `sg` 选择预测方向：1 表示 Skip-gram，0 表示 CBOW。
# - `negative` 决定每次更新时*推远*多少个随机选取的词，从而避免优化过程把所有向量都压到同一个点上。
#
# 选择 `workers=1` 并非出于性能考虑。如果有多个工作线程，更新的执行顺序就由操作系统决定，单凭随机种子便无法复现结果。


# %%
# 显示文字：正在训练 Word2Vec（Skip-gram）...
print("Training Word2Vec (Skip-gram)...")

w2v_config = CONFIG["word2vec"]
model = Word2Vec(
    sentences=sentences,
    vector_size=w2v_config["vector_size"],
    window=w2v_config["window"],
    min_count=w2v_config["min_count"],
    sg=w2v_config["sg"],
    negative=w2v_config["negative"],
    workers=w2v_config["workers"],
    epochs=w2v_config["epochs"],
    seed=CONFIG["random_seed"],
)

# 显示文字：以 min_count=`{w2v_config['min_count']}` 过滤后的词表：`{len(model.wv):,}` 个词元
print(f"Vocabulary after min_count={w2v_config['min_count']}: {len(model.wv):,} tokens")
# 显示文字：嵌入矩阵的形状：(`{len(model.wv)}`, `{model.wv.vector_size}`)
print(f"Embedding shape: ({len(model.wv)}, {model.wv.vector_size})")


# %% [markdown]
# <a id="what-the-neighbors-actually-are"></a>
#
# ## 近邻究竟是哪些词
#
# 考察一组词嵌入，最直接的问题是：在向量空间里，每个词旁边有哪些词？阅读下表时，应把它看作判断模型衡量什么的依据，而非同义词词典。


# %%
# 为一组固定的金融探测词构建相似度表。
def similar_words_frame(words: list[str], top_n: int = 5) -> pl.DataFrame:
    # 中文说明
    # 为每个探测词返回最相似的前 n 个词元及其余弦相似度。
    """Return top-n similar tokens (and cosine similarity) for each probe word."""
    rows = []
    for word in words:
        if word not in model.wv:
            rows.append({"probe": word, "rank": 0, "neighbor": "<OOV>", "similarity": float("nan")})
            continue
        for rank, (neighbor, score) in enumerate(model.wv.most_similar(word, topn=top_n), start=1):
            rows.append({"probe": word, "rank": rank, "neighbor": neighbor, "similarity": score})
    return pl.DataFrame(rows)


probe_words = ["profit", "loss", "revenue", "growth", "shares", "market"]
similar_words_frame(probe_words, top_n=5).pivot(values="neighbor", index="rank", on="probe")

# %% [markdown]
# 表中的两个现象概括了本笔记本的全部论点。
#
# **`profit` 的最近邻是 `loss`，而 `loss` 的最近邻是 `profit`。** 两者的含义毫不相似，甚至截然相反。但报道两者的句子写法几乎一样——“营业利润升至……百万欧元”与“营业亏损收窄至……百万欧元”——因此它们周围出现的是同一批词，仅凭共现无法区分。这并非本次训练出了问题，而是严格应用分布假设应得的结果。
#
# **有几个近邻是数字或带货币标记的片段。** 分词器保留了数字，而 `eur4`、`eur7` 和单独出现的数值都足够常见，因此各自都有向量。它们与 `profit` 靠得很近，因为它们出现在相同的句式中。生产流程会在训练前删除数字词元，或将其统一替换为占位符。这里保留它们，是为了让这种影响显现出来。

# %% [markdown]
# <a id="analogies-and-what-a-small-corpus-does-to-them"></a>
#
# ## 词语类比与小语料库对它的影响
#
# Word2Vec 有一个著名的性质：某些词语关系可以用向量加法表示。用 `king` 的向量减去 `man` 的向量，再加上 `woman` 的向量，结果就落在 `queen` 附近。这确实是向量空间的一项几何性质，也是这项技术在语料规模缩小时表现退化最明显的地方，因为它要求四个词的向量位置都足够准确。
#
# 仅靠几千个句子，无法准确确定这些位置。请用下面的补全结果检查这里的向量运算究竟能否成立，不要把它们当作类比题的答案。


# %%
def analogy_frame(triplets: list[tuple[str, str, str]], top_n: int = 3) -> pl.DataFrame:
    # 中文说明
    # 对每个 (a, b, c)，返回 a - b + c 排名最靠前的补全词。
    """For each (a, b, c), return top completions of a - b + c."""
    rows = []
    for a, b, c in triplets:
        try:
            results = model.wv.most_similar(positive=[a, c], negative=[b], topn=top_n)
        except KeyError as e:
            rows.append(
                {
                    "analogy": f"{a} - {b} + {c}",
                    "rank": 0,
                    "completion": f"<OOV: {e.args[0]}>",
                    "similarity": float("nan"),
                }
            )
            continue
        for rank, (word, score) in enumerate(results, start=1):
            rows.append(
                {
                    "analogy": f"{a} - {b} + {c}",
                    "rank": rank,
                    "completion": word,
                    "similarity": score,
                }
            )
    return pl.DataFrame(rows)


analogy_triplets = [
    ("profit", "increase", "decrease"),
    ("revenue", "growth", "decline"),
    ("shares", "rose", "fell"),
    ("strong", "profit", "loss"),
]
analogy_frame(analogy_triplets, top_n=3)

# %% [markdown]
# <a id="the-same-words-trained-on-six-billion-others"></a>
#
# ## 同一批词，用六十亿个词元训练
#
# GloVe 在 Wikipedia 和 Gigaword 上训练时见过约六十亿个词元，而本语料库只有四万个。值得比较的是两个模型各有所长：大模型读过足够多的文本，能区分这个小模型容易混淆的词；小模型则读过大模型几乎没见过的业绩报道语句。
#
# 下载量约为 128 MB，首次运行后便会缓存。进度条会持续输出数万行信息，因此这里捕获这些输出，不将其打印出来。


# %%
# 显示文字：正在加载预训练的 GloVe 嵌入（glove-wiki-gigaword-100）...
print("Loading pre-trained GloVe embeddings (glove-wiki-gigaword-100)...")
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    glove = api.load("glove-wiki-gigaword-100")
# 显示文字：GloVe 词表大小：`{len(glove):,}`
print(f"GloVe vocabulary size: {len(glove):,}")


# %%
def neighbors(word: str, vectors, top_n: int = 5) -> list[str]:
    if word not in vectors:
        return ["<OOV>"] + [""] * (top_n - 1)
    return [f"{w} ({s:.2f})" for w, s in vectors.most_similar(word, topn=top_n)]


probe_terms = ["profit", "dividend", "shares"]
comparison_rows = []
for term in probe_terms:
    custom_n = neighbors(term, model.wv)
    glove_n = neighbors(term, glove)
    for rank, (a, b) in enumerate(zip(custom_n, glove_n), start=1):
        comparison_rows.append(
            {
                "probe": term,
                "rank": rank,
                "custom (Financial PhraseBank)": a,
                "GloVe (Wikipedia)": b,
            }
        )

pl.DataFrame(comparison_rows)

# %% [markdown]
# <a id="the-same-finding-drawn"></a>
#
# ## 用图呈现同一发现
#
# 近邻表逐个探测词展示了这种现象。要看它在一组词中是否同样成立，可以选取读者很容易区分的三类词——正面词、负面词和表示金融主题的名词——测量每一对词的相似度。
#
# 这里测量的是模型自身的百维空间中的余弦相似度，再将其画成矩阵图，按组排列词语。相似度为零时颜色最浅，为一时颜色最深。因此，如果这些词按情感极性聚集，对角线上的两个区块（正面词与正面词、负面词与负面词）就应当比正负面词配对的非对角区块颜色更深。
#
# 读者也许更熟悉二维投影图，但它不适合这里。t-SNE 只能近似保持近邻关系，恰恰会扭曲点云边缘各点的位置。对这些词使用 t-SNE，会把 `profit` 和 `loss` 放在图的两个对角上。这与余弦相似度给出的结果正好相反，会让图与本笔记本输出的表格相矛盾。

# %%
categories = {
    "positive": ["profit", "growth", "increase", "gain", "strong", "positive", "improved"],
    "negative": ["loss", "decline", "decrease", "weak", "negative", "dropped", "fell"],
    "topical": ["revenue", "earnings", "dividend", "shares", "market", "stock", "company"],
}

selected_words = []
selected_groups = []
for category, word_list in categories.items():
    for word in word_list:
        if word in model.wv:
            selected_words.append(word)
            selected_groups.append(category)

vectors = np.array([model.wv[w] for w in selected_words])
unit_vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
similarity = unit_vectors @ unit_vectors.T
# 显示文字：词表中收录的词数：`{len(selected_words)}`，待查词总数：`{sum((len(v) for v in categories.values()))}`
print(
    f"{len(selected_words)} of {sum(len(v) for v in categories.values())} words are in vocabulary"
)

# %% [markdown]
# 看图前先看两个数，图中呈现的结果应当与它们一致。一个是相同极性的词之间的平均相似度，另一个是两种不同极性的词之间的平均相似度，计算时排除每个词与自身的相似度。
#
# 要准确理解这项检验回答的问题。它检验的是：用余弦相似度衡量时，这些词是否按极性聚集。凡是依据最近邻或距离来判断极性的应用，都依赖这一性质。它并不检验空间中是否存在某个表示极性的方向：即使存在，这个方向也可能被与情感无关的变异所淹没。这就解释了为什么监督分类器能找到仅靠相似度排序找不到的东西。

# %%
groups = np.array(selected_groups)
polarity = np.isin(groups, ["positive", "negative"])
polarity_similarity = similarity[np.ix_(polarity, polarity)]
polarity_groups = groups[polarity]

same = polarity_groups[:, None] == polarity_groups[None, :]
off_diagonal = ~np.eye(len(polarity_groups), dtype=bool)

# 显示文字：相同极性组内的平均余弦相似度： `{polarity_similarity[same & off_diagonal].mean():.3f}`
print(f"Mean cosine within a polarity group: {polarity_similarity[same & off_diagonal].mean():.3f}")
# 显示文字：两个极性组之间的平均余弦相似度：   `{polarity_similarity[~same].mean():.3f}`
print(f"Mean cosine across the two groups:   {polarity_similarity[~same].mean():.3f}")

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
image = ax.imshow(similarity, cmap="Blues", vmin=0, vmax=1)

ax.set_xticks(range(len(selected_words)))
ax.set_yticks(range(len(selected_words)))
ax.set_xticklabels(selected_words, rotation=90, fontsize=6)
ax.set_yticklabels(selected_words, fontsize=6)

# 标出三个组之间的分界线，无需逐个数词就能辨认各区块。
boundary = 0
for category in list(categories)[:-1]:
    boundary += sum(1 for g in selected_groups if g == category)
    ax.axhline(boundary - 0.5, color=COLORS["amber"], linewidth=1)
    ax.axvline(boundary - 0.5, color=COLORS["amber"], linewidth=1)

# 显示文字：余弦相似度
fig.colorbar(image, ax=ax, shrink=0.7, label="Cosine similarity")
# 显示文字：按类别分组的词向量之间的余弦相似度
ax.set_title("Cosine similarity between word vectors, grouped by category")
# 显示文字：方阵展示了约二十个词向量两两之间的余弦相似度，颜色从相似度为零时的白色渐变到为一时的深色。词语按三组排列，组间用琥珀色线条分隔。除每个词与自身对应的深色对角线外，整个矩阵的颜色深浅相当均匀：同组词配对的区块并不比不同组词配对的区块更深，对角线外颜色最深的单元格位于正面词与负面词配对的区块内。
show_with_alt(
    fig,
    "A square matrix of cosine similarities between about twenty word vectors, shaded from "
    "white at zero to dark at one, with the words ordered into three groups marked by amber "
    "lines. Apart from the dark diagonal where each word meets itself, the shading is fairly "
    "even across the whole matrix: the blocks pairing a group with itself are no darker than "
    "the blocks pairing it with a different group, and the darkest off-diagonal cell lies in "
    "the block pairing the positive words against the negative ones.",
)

# %% [markdown]
# 各区块之间没有明显区别，即使不看图，输出的两个均值也说明了同一点：用余弦相似度衡量时，这些词并不按极性聚集，一个词与同极性词的距离并不比它与相反极性词的距离更近。对角线外颜色最深的两个单元格都位于正负两组配对的区块中，分别对应 `improved` 与 `negative`，以及 `profit` 与 `loss`。
#
# 金融主题名词也呈现出同样的现象。它们没有形成独立的区块，因为决定 `revenue` 位置的是它所在的句子，而非它指代的事物，`profit` 和 `growth` 也出现在这些句子中。
#
# 这种几何结构确实编码了哪些词用在相同的句式中。这是一种真实而有用的信号，因此查找最近邻很适合扩展查询或寻找可替换的词语。但如果情感模型把距离近理解为情感一致，那么这个特征就不合适。
#
# <a id="the-same-machinery-on-portfolios"></a>
#
# ## 将同一方法用于投资组合
#
# `02_asset_embeddings` 并未针对资产改造这项技术，只是把它原样用于另一种语料。两者可以逐项对应：
#
# | 文本 | 投资组合 |
# |---|---|
# | 一个句子 | 一家申报机构的投资组合 |
# | 句子中的一个词 | 组合中持有的一只股票 |
# | 出现在同一句中的词彼此拉近 | 同一家机构持有的股票彼此拉近 |
# | 最近邻给出可替换的词语 | 最近邻给出可替换的股票 |
#
# 本笔记本的发现也随之适用于投资组合。正如词语共现不等于词义相近，股票被共同持有也不等于表现相似。基金经理在配对交易中同时持有两只股票，恰恰是因为预期两者的走势会分化。阅读下一篇笔记本时，要问的是：它的嵌入衡量的究竟是共同持有，还是表现相似？
#
# <a id="what-static-embeddings-do-not-encode"></a>
#
# ## 静态嵌入没有编码什么
#
# 以下四项局限按实际使用中遇到问题的先后排列。它们说的都是几何结构本身包含哪些信息，而非以此为基础最终能构建什么。
#
# 1. **极性并不是这个空间中的一个方向。** 上文已经展示，距离衡量的是用法能否互换，所以 `profit` 和 `loss` 离得很近。在带标签的句子上训练的监督分类器仍然可以区分两者，`03_sentiment_evolution` 正是用平均向量做到这一点的，因为两个向量即使相距很近，仍是不同的点。需要由标签提供的正是区分极性的方向，所以仅按相似度排序的无监督方法会把两者混为一谈。
# 2. **一个词只有一个向量，无论它取什么含义。** 表示公司的 `Apple` 和表示水果的 `apple` 被平均成同一个点，表示费用的 `charge` 和表示指控的 `charge` 也是如此。仅凭词向量无法判断一个词在某次出现时取哪个义项，因此下游模型必须结合周围的词来区分。后文的上下文模型在设计上就这样做，无需事后补救。
# 3. **无法表示从未见过的词。** 上个月刚上市的股票代码、语料库里没有的专业术语，以及任何拼写错误，都属于词表外词。它们根本没有向量，而不仅仅是向量质量差。
# 4. **没有比词更高一级的单位。** “净亏损收窄”表达的是正面情感，但原句中的三个词单独看都没有正面含义。对三个词的向量取平均或求和会忽略词序和否定关系，因此，词义怎样组合成句义需要下游模型学习，词向量本身无法提供这类信息。
#
# 第 10.4 节的上下文模型改变的是编码的内容，而非在已有编码之上能学到什么：词向量成为其所在句子的函数，解决了前三项局限；模型还为句子本身输出一个向量，解决了第四项局限。
#
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **共现衡量的是主题，而非词义。** 当两个词出现在相同的句式中时，这种方法就把它们放在一起。应把最近邻列表理解为“这些词也这样用”。在把它当作可靠特征之前，先看看目标词的反义词排在哪里。
# 2. **分词器是模型的一部分。** 由于保留了数字词元，语料库中最重要的词的近邻里出现了带货币标记的片段。要判断向量表达了什么，先要确定哪些内容算作词元。
# 3. **语料规模影响精确度，领域选择影响覆盖面。** 大型通用模型能区分小模型容易混淆的词，小型领域模型则读过大模型没见过的句子。两者无法互相替代，值得问的是你的任务能容忍哪一种失误。
# 4. **可复现性的代价是只用一个工作线程。** 使用多个训练线程时，更新顺序由操作系统决定，随机种子便无法再决定结果。

# %% [markdown]
# 训练好的模型和一份简短摘要会写入本章的输出目录。其他笔记本都不会读取它们：`02_asset_embeddings` 用投资组合训练自己的模型，`03_sentiment_evolution` 则下载预训练向量。这里保存结果，是为了让读者可以直接加载并探查这些向量，无需再次花费时间训练。


# %%
chapter_dir = get_chapter_dir(10)
output_dir = chapter_dir / "output" / "word2vec"
output_dir.mkdir(parents=True, exist_ok=True)
model.save(str(output_dir / "word2vec_financial.model"))
# 显示文字：模型已保存至：`{output_dir / 'word2vec_financial.model'}`
print(f"Model saved to: {output_dir / 'word2vec_financial.model'}")

results_file = output_dir / "results.md"
algorithm = "Skip-gram" if w2v_config["sg"] else "CBOW"
with open(results_file, "w") as f:
    f.write("# Word2Vec training results\n\n")
    f.write("## Configuration\n")
    f.write(f"- Training data: Financial PhraseBank ({len(sentences):,} sentences)\n")
    f.write(f"- Vocabulary size: {len(model.wv):,}\n")
    f.write(f"- Embedding dimension: {model.wv.vector_size}\n")
    f.write(f"- Context window: {w2v_config['window']}\n")
    f.write(f"- Algorithm: {algorithm} with {w2v_config['negative']} negative samples\n\n")
    f.write("## What the vectors encode\n")
    f.write("Co-occurrence, which is topic rather than meaning. On this corpus the nearest\n")
    f.write("neighbor of `profit` is `loss`, because the two are reported in identical\n")
    f.write("sentence frames. Treat a neighbor list as evidence of interchangeable usage.\n")

# 显示文字：结果已保存至：`{results_file}`
print(f"Results saved to: {results_file}")
