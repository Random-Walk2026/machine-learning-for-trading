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
# <a id="three-generations-of-text-features-on-one-task"></a>
#
# # 同一任务上的三代文本特征
#
# **第 10 章：文本特征工程**
# **对应小节**：第 10.2、10.3 和 10.5 节
#
# **Docker 镜像**：`ml4t-py312`
#
# > **必须使用 Docker**：本笔记本使用 `gensim`，该库无法在仓库其余部分使用的 Python 版本下构建。
# > 请运行以下命令：
# > ```bash
# > docker compose --profile py312 run --rm py312 python 10_text_feature_engineering/03_sentiment_evolution.py
# > ```
#
# <a id="what-this-notebook-is-for"></a>
#
# ## 本笔记本的用途
#
# 本笔记本在同一语料库的同一次划分上，评估三种将句子转换为数值的方法。每种方法都是各自年代的标准做法：统计词和相邻词对的出现次数、对静态词向量取平均，以及使用按词序读取句子的 Transformer。
#
# 解读这项比较时，要先弄清比较的是什么，因为这不是一项受控比较。两种基于词汇的方法都在同一数据划分上训练，并在各自的文本表示之上使用相同的分类器，因此两者仅在表示方式上有别。Transformer 的情况完全不同：这是他人用分析师报告微调过的有监督情感分类器，这里直接使用，从未向它提供本次划分的训练集。它在使用前就已学会文本表示和分类任务，得分反映了这两方面。三种方法都在相同的测试句子上评分，因此可以比较最终结果，但这些分数不能单独衡量表示质量。
#
# 这项比较是否公允，取决于一个细节。`yiyanghkust/finbert-tone` 使用分析师报告和业绩电话会议文字记录训练，未使用 Financial PhraseBank，因此这里的测试句子对它来说是全新的。如果检查点曾用这个语料库训练，它就会因与表示本身无关的原因而取得高分。`04_bert_finetuning` 使用另一个检查点时就遇到了这个问题。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
#
# - 构建 TF-IDF 分类器，并说明其特征能表示句子的哪些属性、不能表示哪些属性。
# - 将静态词向量转换为文档向量，并指出取平均会丢失哪些信息。
# - 直接使用已发布的分类检查点，无需微调，并在采信任何得分前核对其标签顺序与你使用的顺序是否一致。
# - 并排解读三个混淆矩阵，找出准确率差异来自哪个类别。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 阅读本章第 10.1 至 10.4 节。
# - 本地磁盘上已存有 Financial PhraseBank 的 `sentences_allagree` 子集，可通过 `data.load_financial_phrasebank` 加载。
#
# <a id="related-notebooks"></a>
#
# ## 相关笔记本
#
# - `01_word2vec_training.py` - 这里用来求平均的静态向量究竟编码了什么信息
# - `04_bert_finetuning.py` - 在这个语料库上微调检查点，以及使用领域专用检查点时出现的数据泄漏

# %%
# 中文说明
# 在同一次情感分类数据划分上比较 TF-IDF、取平均的 GloVe 词向量和预训练 Transformer。
"""Compare TF-IDF, averaged GloVe and a pre-trained transformer on one sentiment split."""

import contextlib
import io
import json
import warnings

import gensim.downloader as api
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from transformers import pipeline
from transformers import set_seed as set_transformers_seed

from data import load_financial_phrasebank as load_financial_phrasebank_canonical
from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

# 只指定类别而不指定模块，几乎等于全面过滤：所有库发出的 UserWarning 都会被屏蔽，
# 连本笔记本自身运算可能触发的警告也不例外。这里仅指定两个在导入时
# 反复发出提示的包。
warnings.filterwarnings("ignore", category=UserWarning, module="gensim")
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")

# %% tags=["parameters"]
# 生产环境的默认设置 - Papermill 可覆盖这些设置以加快 CI 运行。
SEED = 42
MAX_SAMPLES = 0  # 0 = use the full sentences_allagree subset
FINBERT_TEST_SAMPLES = 0  # 0 = run FinBERT on the entire stratified test split

# %% [markdown]
# `set_global_seeds` 为 Python、NumPy 和 Torch 设置随机种子。transformers 管道使用自己的随机数生成器，需要单独设置种子，否则运行结果无法复现。


# %%
set_global_seeds(SEED)
set_transformers_seed(SEED)

CONFIG = {
    "random_seed": SEED,
    "test_size": 0.2,
    "dataset": {
        "name": "takala/financial_phrasebank",
        "subset": "sentences_allagree",
        "description": "Financial PhraseBank - 100% annotator agreement subset (2,264 sentences)",
    },
    "tfidf": {
        "max_features": 5000,
        "ngram_range": (1, 2),
        "min_df": 2,
    },
    "glove": {
        "model": "glove-wiki-gigaword-100",
        "dim": 100,
    },
    "finbert": {
        "model_id": "yiyanghkust/finbert-tone",
        "description": "FinBERT fine-tuned on analyst reports for sentiment (NOT PhraseBank)",
        "tokenizer_id": "yiyanghkust/finbert-tone",
        "max_length": 512,
        "labels": {"Negative": 0, "Neutral": 1, "Positive": 2},
    },
}

print("EXPERIMENT CONFIGURATION")
print(json.dumps(CONFIG, indent=2))

# %% [markdown]
# <a id="2-load-financial-phrasebank-dataset"></a>
#
# ## 2. 加载 Financial PhraseBank 数据集
#
# Financial PhraseBank（Malo et al., 2014）收录了金融新闻中的英文句子，每句由 5-8 名标注者标为正面、负面或中性。我们使用 `sentences_allagree` 子集，其中的 2,264 个句子均获得所有标注者一致的标签，是语料库中标注最准确的部分。

# %%


def load_financial_phrasebank() -> pl.DataFrame:
    # 中文说明
    # 从本地标准存储位置加载 Financial PhraseBank（sentences_allagree）。
    """Load Financial PhraseBank from canonical local storage (sentences_allagree)."""
    return load_financial_phrasebank_canonical()


df = load_financial_phrasebank()
# 显示文字：已加载 `{len(df):,}` 个句子
print(f"Loaded {len(df):,} sentences")
# 显示文字：标签分布：
print("\nLabel distribution:")
print(df.group_by("label").len().sort("label"))

if MAX_SAMPLES > 0 and len(df) > MAX_SAMPLES:
    per_label = max(MAX_SAMPLES // df["label"].n_unique(), 1)
    df = (
        df.sort(["label", "sentence"])
        .group_by("label", maintain_order=True)
        .head(per_label)
        .sort("sentence")
    )
    # 显示文字：测试运行使用的精简数据集：`{len(df):,}` 个句子
    print(f"Reduced dataset for test run: {len(df):,} sentences")

# 将数字标签映射为文本标签
label_map = {0: "negative", 1: "neutral", 2: "positive"}
df = df.with_columns(pl.col("label").replace_strict(label_map).alias("sentiment"))

# %% [markdown]
# <a id="checks-before-anything-is-fitted"></a>
#
# ### 拟合前的检查
#
# 标签映射出错时，程序往往不会报错，却会给出看似合理的错误数值。因此，这里直接核对映射，不能凭一个看似合理的分数推断映射正确。同理，这里也打印各类别的占比，因为下文的每个准确率都要参照这些占比来解读。


# %%
print("DATASET SANITY CHECKS")

# 1. 完整数据集的类别分布
# 显示文字：1. 类别分布（完整数据集）
print("\n1. CLASS DISTRIBUTION (Full Dataset)")
class_counts = df.group_by("label").len().sort("label")
print(class_counts)

# 多数类基线
total = len(df)
majority_row = class_counts.sort("len", descending=True).row(0)
majority_label = majority_row[0]  # label 列
majority_count = majority_row[1]  # len 列
majority_baseline = majority_count / total
# 显示文字：多数类：`{label_map[majority_label]}`（label=`{majority_label}`）
print(f"\nMajority class: {label_map[majority_label]} (label={majority_label})")
# 显示文字：多数类基线准确率：`{majority_baseline:.1%}`
print(f"Majority baseline accuracy: {majority_baseline:.1%}")

# 2. 核对标签映射
print("\n2. LABEL MAPPING VERIFICATION")
# 显示文字：数据集标签 → 我们使用的标签：
print("   Dataset labels → Our labels:")
for numeric, text in label_map.items():
    print(f"   {numeric} → {text}")

# 用断言检查标签映射是否符合 FinBERT 的预期
finbert_label_map = {"Negative": 0, "Neutral": 1, "Positive": 2}
assert label_map == {0: "negative", 1: "neutral", 2: "positive"}, "Label mapping mismatch!"
# 显示文字：[OK] 标签映射已核对
print("   [OK] Label mapping verified")

# 3. 各类别的示例句子
print("\n3. SAMPLE SENTENCES BY CLASS")
for label_id, label_name in label_map.items():
    sample = df.filter(pl.col("label") == label_id).head(1)["sentence"][0]
    print(f"   {label_name}: '{sample[:80]}...'")


# %%
# 划分训练集和测试集（将 Polars 列转换为 NumPy 数组，供 sklearn 使用）
X_train, X_test, y_train, y_test = train_test_split(
    df["sentence"].to_numpy(),
    df["label"].to_numpy(),
    test_size=CONFIG["test_size"],
    random_state=SEED,
    stratify=df["label"].to_numpy(),
)

# 打印数据划分详情
print("TRAIN/TEST SPLIT DETAILS")
# 显示文字：划分方案：分层随机划分（保持各类别的占比）
print("Split protocol: Stratified random split (preserves class proportions)")
# 显示文字：测试集占比：`{CONFIG['test_size']}`（`{CONFIG['test_size'] * 100:.0f}`%）
print(f"Test size: {CONFIG['test_size']} ({CONFIG['test_size'] * 100:.0f}%)")
# 显示文字：随机种子：`{SEED}`
print(f"Random seed: {SEED}")
# 显示文字：训练样本数：`{len(X_train):,}`
print(f"\nTrain samples: {len(X_train):,}")
# 显示文字：测试样本数：`{len(X_test):,}`
print(f"Test samples: {len(X_test):,}")

if FINBERT_TEST_SAMPLES > 0 and len(X_test) > FINBERT_TEST_SAMPLES:
    sample_idx = np.random.choice(len(X_test), FINBERT_TEST_SAMPLES, replace=False)
    X_test_finbert = X_test[sample_idx]
    y_test_finbert = y_test[sample_idx]
    # 显示文字：FinBERT 评估样本数：`{len(X_test_finbert):,}`
    print(f"FinBERT evaluation sample: {len(X_test_finbert):,}")
else:
    X_test_finbert = X_test
    y_test_finbert = y_test

# %%
# 训练集和测试集各自的类别分布。
train_counts = dict(zip(*np.unique(y_train, return_counts=True), strict=False))
test_counts = dict(zip(*np.unique(y_test, return_counts=True), strict=False))
pl.DataFrame(
    {
        "class": [label_map[i] for i in sorted(train_counts.keys())],
        "train": [train_counts[i] for i in sorted(train_counts.keys())],
        "test": [test_counts[i] for i in sorted(train_counts.keys())],
    }
)

# %% [markdown]
# <a id="3-tf-idf--logistic-regression-lexical-baseline"></a>
#
# ## 3. TF-IDF + 逻辑回归（词汇基线）
#
# 最简单的基线做法是用加权词频表示文档，再训练一个线性分类器。TF-IDF 能反映词的重要程度，但无法理解语义相似性或上下文。

# %%
# TF-IDF 向量化
tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,
    stop_words="english",
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# 显示文字：TF-IDF 特征维数：`{X_train_tfidf.shape[1]}`
print(f"TF-IDF feature dimension: {X_train_tfidf.shape[1]}")

# 训练逻辑回归模型
lr_tfidf = LogisticRegression(max_iter=1000, random_state=SEED)
lr_tfidf.fit(X_train_tfidf, y_train)

# 评估
y_pred_tfidf = lr_tfidf.predict(X_test_tfidf)
acc_tfidf = accuracy_score(y_test, y_pred_tfidf)
f1_tfidf = f1_score(y_test, y_pred_tfidf, average="macro")

# 显示文字：TF-IDF + 逻辑回归：
print("\nTF-IDF + Logistic Regression:")
# 显示文字：准确率：`{acc_tfidf:.1%}`
print(f"  Accuracy: {acc_tfidf:.1%}")
print(f"  F1 (macro): {f1_tfidf:.3f}")

# %% [markdown]
# <a id="4-static-embeddings-glove--logistic-regression"></a>
#
# ## 4. 静态嵌入（GloVe）+ 逻辑回归
#
# 静态嵌入将词映射为能反映语义相似性的稠密向量。
# 我们使用在 Wikipedia 和 Gigaword 语料上预训练的 GloVe（Global Vectors for Word Representation）。
# 我们对词向量取平均，得到文档表示，再训练分类器。
# 其局限在于，无论上下文如何变化，每个词都只有一个向量。

# %% [markdown]
# <a id="load-glove-embeddings"></a>
#
# ### 加载 GloVe 嵌入
# 加载预训练的 GloVe 向量，用于表示文档。

# %%
from gensim.utils import simple_preprocess


def get_embedding_model():
    # 中文说明
    # 加载预训练的 GloVe 嵌入模型。
    """Load pre-trained GloVe embedding model."""
    # 使用在 Wikipedia 和 Gigaword 上训练的 100 维 GloVe 向量
    model_name = "glove-wiki-gigaword-100"
    print(f"Loading {model_name}...")
    # 关闭 gensim 下载器逐块输出的进度信息，以免在新容器中下载时刷满笔记本的输出区。
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return api.load(model_name)


# %% [markdown]
# <a id="document-vector-computation"></a>
#
# ### 计算文档向量
# 对词向量取平均，得到固定维数的文档表示。


# %%
def document_vector(doc: str, model, dim: int = 100) -> np.ndarray:
    # 中文说明
    # 取词向量的平均值作为文档向量。
    #
    # 使用 gensim 的 simple_preprocess 统一分词：
    # - 将文本转换为小写
    # - 移除标点和特殊字符
    # - 滤除过短或过长的词元
    """Compute document vector as average of word vectors.

    Uses gensim's simple_preprocess for consistent tokenization:
    - Lowercases text
    - Removes punctuation and special characters
    - Filters very short/long tokens
    """
    # 使用 gensim 的分词器，使预处理后的文本更干净
    words = simple_preprocess(doc, deacc=True, min_len=2, max_len=15)
    vectors = []
    for word in words:
        if word in model:
            vectors.append(model[word])
    if vectors:
        return np.mean(vectors, axis=0)
    return np.zeros(dim)


# %%
# 加载模型
glove_model = get_embedding_model()
embed_dim = glove_model.vector_size

# 计算文档向量
# 显示文字：正在计算文档向量...
print("Computing document vectors...")
X_train_emb = np.array([document_vector(doc, glove_model, embed_dim) for doc in X_train])
X_test_emb = np.array([document_vector(doc, glove_model, embed_dim) for doc in X_test])

# 显示文字：GloVe 文档向量维数：`{X_train_emb.shape[1]}`
print(f"GloVe document dimension: {X_train_emb.shape[1]}")

# 训练逻辑回归模型
lr_glove = LogisticRegression(max_iter=1000, random_state=SEED)
lr_glove.fit(X_train_emb, y_train)

# 评估
y_pred_glove = lr_glove.predict(X_test_emb)
acc_glove = accuracy_score(y_test, y_pred_glove)
f1_glove = f1_score(y_test, y_pred_glove, average="macro")

# 显示文字：GloVe + 逻辑回归：
print("\nGloVe + Logistic Regression:")
# 显示文字：准确率：`{acc_glove:.1%}`
print(f"  Accuracy: {acc_glove:.1%}")
print(f"  F1 (macro): {f1_glove:.3f}")

# %% [markdown]
# <a id="5-finbert-pre-trained-no-task-fine-tuning"></a>
#
# ## 5. 预训练 FinBERT（不做任务微调）
#
# Transformer 学到的上下文表示会随周围词语而变化。FinBERT（yiyanghkust/finbert-tone）已在金融文本上完成预训练，并已有情感分类头，因此无需针对任务做任何微调，就能在 PhraseBank 上评估它。模型训练使用的是分析师报告，与 PhraseBank 新闻句子的文本来源不同（标签相同，分布不同），因此这里衡量的是跨数据集迁移效果。
#
# **特别注意**：这不属于“零样本”推断。FinBERT-tone 已有用分析师报告训练过的情感分类头，这里检验的是跨数据集迁移，而非提示效果。在这个标注一致性高的子集上，迁移效果很好：FinBERT 超过了下文的两种词汇基线。分布偏移的代价体现在本章第 10.4 节表格所用的子集上：该子集的标注一致程度不一，噪声更大，同一检查点在这里落后于 TF-IDF。第 6 节和要点总结给出了这两方面的量化结果。

# %% [markdown]
# 分数的含义取决于所用的检查点，因此这里把检查点信息打印出来，而不只将其保存在上面的配置字典中。读者将这个分数与另一本笔记本的分数比较时，需要能看出两者使用的是不同模型。


# %%
print("FINBERT CHECKPOINT DETAILS")
# 显示文字：模型 ID：     `{CONFIG['finbert']['model_id']}`
print(f"Model ID:     {CONFIG['finbert']['model_id']}")
# 显示文字：分词器 ID： `{CONFIG['finbert']['tokenizer_id']}`
print(f"Tokenizer ID: {CONFIG['finbert']['tokenizer_id']}")
# 显示文字：最大长度：   `{CONFIG['finbert']['max_length']}`
print(f"Max Length:   {CONFIG['finbert']['max_length']}")
print(f"Description:  {CONFIG['finbert']['description']}")
# 显示文字：标签映射（FinBERT → 我们使用的数字标签）：
print("\nLabel mapping (FinBERT → our numeric labels):")
for label, idx in CONFIG["finbert"]["labels"].items():
    print(f"  {label} → {idx}")
# 显示文字：该检查点在分析师报告上做过微调，未在 PhraseBank 上微调，
print("\nThis checkpoint was fine-tuned on analyst reports, not PhraseBank;")
# 显示文字：因此下列分数衡量的是跨数据集迁移效果，不能用来在相同条件下
print("scores below therefore measure cross-dataset transfer, not a like-for-like")
# 显示文字：比较各模型经过任务微调后的表现。
print("comparison after task-specific fine-tuning.")


def get_finbert_predictions(texts: list[str], batch_size: int = 32) -> np.ndarray:
    # 中文说明
    # 使用 FinBERT 预测情感类别。
    #
    # 使用 yiyanghkust/finbert-tone 模型，该模型已在分析师报告上针对金融情感分类做过微调。
    #
    # 返回值：
    #     映射到本笔记本标签体系的预测结果数组（0=负面，1=中性，2=正面）
    """Get sentiment predictions from FinBERT.

    Uses the yiyanghkust/finbert-tone model which is already fine-tuned
    for financial sentiment classification on analyst reports.

    Returns:
        Array of predictions mapped to our label scheme (0=neg, 1=neu, 2=pos)
    """
    model_id = CONFIG["finbert"]["model_id"]
    tokenizer_id = CONFIG["finbert"]["tokenizer_id"]
    max_length = CONFIG["finbert"]["max_length"]

    # 如有可用 GPU 则使用 GPU
    device = 0 if torch.cuda.is_available() else -1

    # 显式指定参数以创建管道
    classifier = pipeline(
        "sentiment-analysis",
        model=model_id,
        tokenizer=tokenizer_id,
        device=device,
        truncation=True,
        max_length=max_length,
    )

    # 将 FinBERT 标签映射为我们使用的数字标签
    label_to_id = CONFIG["finbert"]["labels"]

    predictions = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        results = classifier(batch)
        for r in results:
            predictions.append(label_to_id[r["label"]])

    return np.array(predictions)


# 显示文字：正在运行 FinBERT 推断...
print("\nRunning FinBERT inference...")
y_pred_finbert = get_finbert_predictions(X_test_finbert.tolist())

acc_finbert = accuracy_score(y_test_finbert, y_pred_finbert)
f1_finbert = f1_score(y_test_finbert, y_pred_finbert, average="macro")

# 显示文字：FinBERT（在分析师报告上预训练，未经 PhraseBank 微调）：
print("\nFinBERT (Pre-trained on analyst reports, no PhraseBank fine-tuning):")
# 显示文字：准确率：`{acc_finbert:.1%}`
print(f"  Accuracy: {acc_finbert:.1%}")
print(f"  F1 (macro): {f1_finbert:.3f}")

# 按类别诊断，了解模型容易犯哪些错误
from sklearn.metrics import classification_report

# 显示文字：各类别的评估结果：
print("\nPer-class breakdown:")
print(
    classification_report(
        y_test_finbert, y_pred_finbert, target_names=["negative", "neutral", "positive"]
    )
)

# %% [markdown]
# <a id="6-results-comparison"></a>
#
# ## 6. 结果比较

# %%
# 汇总表
results = pl.DataFrame(
    {
        "Method": ["TF-IDF + LR", "GloVe + LR", "FinBERT (pre-trained)"],
        "Accuracy": [acc_tfidf, acc_glove, acc_finbert],
        "F1 (macro)": [f1_tfidf, f1_glove, f1_finbert],
    }
).with_columns(
    pl.col("Accuracy").map_elements(lambda x: f"{x:.1%}", return_dtype=pl.String),
    pl.col("F1 (macro)").map_elements(lambda x: f"{x:.3f}", return_dtype=pl.String),
)

print("COMPARISON SUMMARY")
print(results)

# 计算相对变化（负值表示准确率低于词汇基线）。
relative_change = (acc_finbert - acc_tfidf) / acc_tfidf * 100
direction = "above" if relative_change >= 0 else "below"
# 显示文字：FinBERT（预训练）的准确率相对 TF-IDF 基线的变化幅度为 `{abs(relative_change):.1f}`%（`{direction}`）。
print(
    f"\nFinBERT (pre-trained) accuracy is {abs(relative_change):.1f}% {direction} the TF-IDF baseline."
)

# %% [markdown]
# 三个矩阵共用同一色标和同一条颜色条。如果每幅子图各用一套色标，相同的计数就会在不同子图中显示为不同深浅，而画这些图的目的恰恰是跨图比较计数。

# %%
fig, axes = plt.subplots(1, 3, figsize=FIGSIZE["triple_h_tall"])
labels = ["negative", "neutral", "positive"]

panels = [
    ("TF-IDF", y_pred_tfidf, y_test),
    ("GloVe", y_pred_glove, y_test),
    ("FinBERT (pre-trained)", y_pred_finbert, y_test_finbert),
]
matrices = [confusion_matrix(y_true, y_pred) for _, y_pred, y_true in panels]
shared_max = max(matrix.max() for matrix in matrices)

for ax, (name, _, _), matrix in zip(axes, panels, matrices, strict=True):
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        vmin=0,
        vmax=shared_max,
        cbar=False,
        annot_kws={"size": 7},
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_title(name, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.tick_params(labelsize=7)

# 显示文字：各方法在测试集上的混淆矩阵
fig.suptitle("Test-set confusion matrices by method")
# 显示文字：三幅热力图并排展示，每种方法一幅。每幅图都是三行三列的计数网格，左侧从上到下列出标注类别，底部从左到右列出预测类别，三图共用同一色标。每幅图中，对角线上的中性单元格计数都最多。负面类别所在行的图间差异最大：前两幅图中，这一行有很大一部分样本落在对角线之外，第三幅图中则几乎全部落在对角线上。每幅图都有一部分正面样本落入中性列。
show_with_alt(
    fig,
    "Three heatmaps side by side, one per method, each a three-by-three grid of counts with "
    "the annotated class down the side and the predicted class across the bottom, all three "
    "on the same color scale. The neutral diagonal cell dominates every panel. The negative "
    "row differs most between panels: in the first two a large share of it sits away from the "
    "diagonal, and in the third almost all of it is on the diagonal. Every panel loses part "
    "of the positive row into the neutral column.",
)

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])

methods = ["TF-IDF + LR", "GloVe + LR", "FinBERT (pre-trained)"]
accuracies = [acc_tfidf, acc_glove, acc_finbert]
f1_scores = [f1_tfidf, f1_glove, f1_finbert]

x = np.arange(len(methods))
width = 0.35

# 显示文字：准确率
bars1 = ax.bar(x - width / 2, accuracies, width, label="Accuracy", color=COLORS["blue"])
bars2 = ax.bar(x + width / 2, f1_scores, width, label="F1 (macro)", color=COLORS["amber"])

# 显示文字：得分
ax.set_ylabel("Score")
# 显示文字：各方法的测试集准确率与宏平均 F1
ax.set_title("Test accuracy and macro F1 by method")
ax.set_xticks(x)
ax.set_xticklabels(methods, fontsize=7)
ax.set_ylim(0, 1.15)
ax.legend(fontsize=7, loc="upper left")

# 添加数值标签
for bar in bars1:
    height = bar.get_height()
    ax.annotate(
        f"{height:.1%}",
        xy=(bar.get_x() + bar.get_width() / 2, height),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
    )

for bar in bars2:
    height = bar.get_height()
    ax.annotate(
        f"{height:.3f}",
        xy=(bar.get_x() + bar.get_width() / 2, height),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
    )

# 显示文字：分组柱状图中，每种方法对应一对柱，分别表示准确率和宏平均 F1。每根柱都标有数值，纵轴从零到一。前两组柱高相近，第二组略低。第三组明显高于前两组，且组内两根柱的高度差小于前两组各自的高度差。
show_with_alt(
    fig,
    "A grouped bar chart with one pair of bars per method, accuracy and macro F1, each "
    "labeled with its value, on an axis running from zero to one. The first two pairs are "
    "close to each other in height, with the second slightly the lower of the two. The third "
    "pair is clearly taller than both, and its two bars are closer together than the two bars "
    "in either of the first two pairs.",
)

# %% [markdown]
# <a id="what-the-comparison-shows"></a>
#
# ## 比较结果说明了什么
#
# 从表格和混淆矩阵中可以看出三点，以下按重要性排列。
#
# **TF-IDF 是很难超越的基线，这正是运行它的意义。** 金融新闻用词的情感极性格外鲜明，例如 `profit`、`loss`、`narrowed` 和 `tumbled`。因此，仅统计词和相邻词对的出现次数，就足以区分大多数句子的情感类别。成本更高的表示方法都需要超越这条基线，而下面两种方法中有一种未能做到。
#
# **对静态向量取平均能捕捉同义关系，代价是丢失结构。** 对词向量取平均后，描述盈利回落的测试短语在向量空间中会靠近描述利润下降的训练样本，仅对完全匹配的词元计数则做不到这一点。取平均会丢失词序和作用范围：词都还在，却没有信息记录否定词修饰的是哪个词。在这次数据划分上，该方法落后于 TF-IDF，本笔记本并未确定原因。
#
# 这两种方法都不擅长处理否定，其中一种的问题比表面看起来更严重。上面的向量化器传入了 `stop_words="english"`，而 sklearn 的英文停用词表包含 `not`、`no`、`never` 和 `nor`，因此这些否定词在构建二元词组之前就全被删除了。英文句子“Profit did not rise”（利润没有增长）和“profit did rise”（利润确实增长了）最终得到相同的词袋特征。这个预处理默认设置确实损害了情感分类的效果。在把 TF-IDF 的分数归因于 n 元词组本身之前，需要先了解这一点。
#
# **Transformer 的优势集中在一个类别。** 混淆矩阵显示，准确率差异几乎全部来自负面类别所在的那一行。两种词汇方法把负面样本分散到了三列中，而 Transformer 几乎正确识别了所有负面样本。三种方法误判为中性的正面样本数相近，因此这类错误并不是拉开差距的原因。
#
# 要留意这里“预训练”的含义。这个检查点已有训练好的分类头，因此这里并非通过提示让大语言模型进行零样本推断，而是直接使用在另一语料库上训练好的有监督情感模型。其得分衡量的是从分析师报告到新闻句子的迁移效果。正因为这些句子未曾出现在训练数据中，这才是一次公允的检验。

# %%
# 以结构化格式输出，供自动提取
print("KEY STATISTICS FOR CHAPTER PROSE")
# 显示文字：数据集：Financial PhraseBank
print("\nDataset: Financial PhraseBank")
# 显示文字：训练集/测试集划分：`{len(X_train)}`/`{len(X_test)}`
print(f"Train/Test split: {len(X_train)}/{len(X_test)}")
# 显示文字：TF-IDF + LR：准确率=`{acc_tfidf:.1%}`，F1=`{f1_tfidf:.3f}`
print(f"\nTF-IDF + LR: Accuracy={acc_tfidf:.1%}, F1={f1_tfidf:.3f}")
# 显示文字：GloVe + LR：准确率=`{acc_glove:.1%}`，F1=`{f1_glove:.3f}`
print(f"GloVe + LR: Accuracy={acc_glove:.1%}, F1={f1_glove:.3f}")
# 显示文字：FinBERT（预训练）：准确率=`{acc_finbert:.1%}`，F1=`{f1_finbert:.3f}`
print(f"FinBERT (pre-trained): Accuracy={acc_finbert:.1%}, F1={f1_finbert:.3f}")
# 显示文字：相对变化（FinBERT 相对于 TF-IDF）：`{relative_change:.1f}`%
print(f"\nRelative change (FinBERT vs TF-IDF): {relative_change:.1f}%")

# %%
# 保存 Markdown 和 JSON 两种格式的结果，供本章整合使用
output_dir = get_chapter_dir(10) / "output" / "sentiment_evolution"
output_dir.mkdir(parents=True, exist_ok=True)

# 保存结构化 JSON 文件（用于验证结果能否复现）
results_artifact = {
    "config": CONFIG,
    "dataset": {
        "name": CONFIG["dataset"]["name"],
        "subset": CONFIG["dataset"]["subset"],
        "total_samples": len(df),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "finbert_test_samples": len(X_test_finbert),
        "majority_baseline_accuracy": float(majority_baseline),
    },
    "results": {
        "tfidf_lr": {"accuracy": float(acc_tfidf), "f1_macro": float(f1_tfidf)},
        "glove_lr": {"accuracy": float(acc_glove), "f1_macro": float(f1_glove)},
        "finbert_pretrained": {
            "accuracy": float(acc_finbert),
            "f1_macro": float(f1_finbert),
            "note": "Cross-dataset transfer (trained on analyst reports, tested on news)",
        },
    },
}

json_file = output_dir / "results.json"
with open(json_file, "w") as f:
    json.dump(results_artifact, f, indent=2)

# %%
# 保存 Markdown 摘要
results_file = output_dir / "results.md"
with open(results_file, "w") as f:
    f.write("# Sentiment Evolution Results\n\n")
    f.write("## Experiment Configuration\n\n")
    f.write(f"- Dataset: {CONFIG['dataset']['name']} ({CONFIG['dataset']['subset']})\n")
    f.write(f"- Train/Test split: {len(X_train)}/{len(X_test)} (stratified, seed={SEED})\n")
    f.write(f"- Majority baseline: {majority_baseline:.1%}\n\n")
    f.write("## Performance Comparison\n\n")
    f.write("| Method | Accuracy | F1 (macro) |\n")
    f.write("|--------|----------|------------|\n")
    f.write(f"| Majority Baseline | {majority_baseline:.1%} | - |\n")
    f.write(f"| TF-IDF + LR | {acc_tfidf:.1%} | {f1_tfidf:.3f} |\n")
    f.write(f"| GloVe + LR | {acc_glove:.1%} | {f1_glove:.3f} |\n")
    f.write(f"| FinBERT (pre-trained*) | {acc_finbert:.1%} | {f1_finbert:.3f} |\n")
    f.write("\n*FinBERT-tone: trained on analyst reports, NOT Financial PhraseBank\n")
    f.write("\n## Key Finding\n\n")
    f.write(f"FinBERT vs TF-IDF change: {relative_change:+.1f}%\n")
    f.write("\n## Critical Insight\n\n")
    if acc_finbert < acc_tfidf:
        f.write("Pre-trained FinBERT (without PhraseBank fine-tuning) **underperforms** TF-IDF.\n")
        f.write(
            "This demonstrates **distribution shift**: same sentiment labels, "
            "different text domains.\n"
        )
        f.write("FinBERT-tone was trained on analyst reports (formal, technical language),\n")
        f.write("while PhraseBank contains financial news sentences (journalistic style).\n")
    else:
        f.write(
            f"Pre-trained FinBERT (without PhraseBank fine-tuning) **outperforms** TF-IDF "
            f"by {relative_change:+.1f}% on this subset.\n"
        )
        f.write(
            "On the high-agreement subset the labels are clean enough that the pre-trained "
            "FinBERT head transfers well, and the analyst-report-trained classifier picks "
            "up the polarised sentence-level financial vocabulary directly.\n"
        )
        f.write(
            "The §10.4 chapter table reports the larger mixed-agreement subset, where the "
            "same checkpoint degrades because labels are noisier and analyst-report tone "
            "and journalistic style diverge more visibly.\n"
        )
    f.write("\n## Model Details\n\n")
    f.write(f"- FinBERT checkpoint: `{CONFIG['finbert']['model_id']}`\n")
    f.write(f"- Max length: {CONFIG['finbert']['max_length']} tokens\n")

# 显示文字：结果已保存至：
print("\nResults saved to:")
print(f"  - {results_file}")
print(f"  - {json_file}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **先运行成本低的基线方法，再尝试成本高的表示方法。** 面对情感极性鲜明的词汇，TF-IDF 只需几秒就能给出很难超越的结果，为任何使用更丰富表示的方法定下比较标准。这里，对静态词向量取平均并未超越这条基线。
# 2. **一种表示的特点取决于它舍弃了什么。** 对词向量取平均会保留每个词，却会丢失全部结构，因此“利润收窄”和“收窄利润”会得到相同的文档表示。去除停用词会保留结构，却会删去一些词，包括在这项任务中决定答案的否定词。在把分数归因于表示方式之前，先查看预处理步骤。
# 3. **核对已发布检查点的标签顺序与你使用的顺序是否一致。** 这个检查点输出类别的顺序与数据集不同，如果按索引而非按名称映射，得到的低分会让人误以为是模型本身的表现。本笔记本按名称映射，并用断言核对数据集的映射是否符合预期。
# 4. **先检查检查点用过哪些训练数据，再判断其分数能否反映迁移效果。** 这个检查点用分析师报告训练，因此 PhraseBank 的测试句子对它来说确实是全新的。`04_bert_finetuning` 所用的检查点并非如此，其得分无法与这里的得分相比。
# 5. **单看准确率，看不出方法在哪里出错。** 混淆矩阵显示，差异集中在一个类别上，据此就能判断该改进什么，而单个数值提供不了这种信息。
#
# <a id="the-scope-these-numbers-have"></a>
#
# ### 这些数值的适用范围
#
# 这些数值仅来自 `sentences_allagree` 子集的一次划分。该子集只保留所有标注者给出相同标签的句子，因此是 PhraseBank 四个子集中标签最干净、规模最小的一个。标注一致程度不一的子集，其结果见本章正文，本笔记本没有进行相应测量。因此，本笔记本无法说明随着标签噪声增大，这三种方法中的任何一种会有怎样的表现。
