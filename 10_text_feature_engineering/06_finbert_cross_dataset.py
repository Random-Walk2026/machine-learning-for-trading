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
# <a id="a-model-scored-against-labels-that-mean-something-else"></a>
#
# # 用含义不同的标签评估模型
#
# **第 10 章：文本特征工程**
# **对应小节**：第 10.4 节
#
# **Docker 镜像**：`ml4t-gpu`
#
# > **建议使用 GPU**：本例用 FinBERT 处理约八千条新闻标题。使用 GPU 全程约需一分钟，
# > 使用 CPU 的耗时则是其数倍。要启用 GPU 加速，请运行：
# > ```bash
# > docker compose run --rm ml4t-gpu python 10_text_feature_engineering/06_finbert_cross_dataset.py
# > ```
#
# <a id="what-this-notebook-is-for"></a>
#
# ## 本笔记本的目的
#
# 模型在自己的测试集上得分很高，在别人的数据上却表现不佳，这很常见。遇到这种情况，需要能从几种截然不同的原因中找出实际原因。本笔记本通过一个案例展示完整的诊断过程。
#
# 这里将 `ProsusAI/finbert` 应用于金融新闻标题语料库 FinMarBa。模型的训练语料和 FinMarBa 都是金融文本，都使用负面、中性和正面这三个标签，但测得的准确率远低于该模型在自身领域报告的水平。直观的解释是模型无法迁移到新领域。
#
# 这个解释是错的。证据就在数据集的一列里，本笔记本加载了这一列，随后却将其搁置。FinMarBa 的标签并不评价标题本身，而是将标题所提各交易标的随后的涨跌幅汇总，再取其符号。两个语料库中三个标签的*名称*相同，标签的*用途*却不同。因此，这里的准确率衡量的是根据标题情绪预判价格走势的能力。至于模型能否在新领域识别情绪，那是另一个问题。预判价格走势要难得多，`07_news_return_signals` 将讨论这个问题。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 学完本笔记本后，你将能够：
#
# - 根据标签的生成方式而非名称理解其定义，并判断两个标签同名的数据集在什么情况下对应同一项任务。
# - 在把准确率解读为模型具有预测能力之前，先将其与多数类占比进行比较。
# - 区分跨数据集评估中表现下降的三种常被混淆的原因：文本特征不同、标注标准不同，或目标本身就是另一个量。
# - 当模型与数据对类别的定义不一致时，说明混淆矩阵如何揭示模型倾向于把哪些类别错判成哪些类别。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 本章第 10.4 节。
# - 配置好 Hugging Face 的 `datasets` 缓存，使其能够获取 `baptle/financial_headlines_market_based`。首次运行时会下载该数据集。
#
# <a id="related-notebooks"></a>
#
# ## 相关笔记本
#
# - `04_bert_finetuning.py` - 在原有领域中微调同一模型检查点
# - `07_news_return_signals.py` - 对照收益率衡量新闻情绪的预测价值

# %%
# 中文说明
# 用根据市场走势生成的标签评估 FinBERT，分析得分差距究竟反映了什么。
"""Score FinBERT against market-derived labels and diagnose what the gap measures."""

import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from transformers import pipeline

from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

# 分词器的 Rust 并行机制会在当前进程已使用线程后派生子进程，
# 因此每处理一个批次都会发出警告。对八千条短标题做一轮推理
# 无需启用这种并行机制。
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# %% tags=["parameters"]
SEED = 42
SAMPLE_SIZE = 10000

# %%
# 可复现性 - set_global_seeds 会为 Python random / NumPy / Torch 设置随机种子。
set_global_seeds(SEED)

device = 0 if torch.cuda.is_available() else -1
# 显示文字：使用的设备：`{('GPU' if device == 0 else 'CPU')}`
print(f"Using device: {'GPU' if device == 0 else 'CPU'}")


# %% [markdown]
# <a id="the-corpus-and-where-its-labels-come-from"></a>
#
# ## 语料库及其标签的来源
#
# FinMarBa 将每条金融新闻标题与其中提及的各个交易标的随后的涨跌幅（百分比）配对。本笔记本使用 `Global Sentiment` 列作为标签。计算该标签时，先汇总各标的的涨跌幅，再取汇总值的符号。因此，只要标题所提标的整体上涨，无论标题说了什么，标签都是“正面”。
#
# 这与 Financial PhraseBank 的标注标准不同。在 Financial PhraseBank 中，标注者逐句阅读，判断每句话表达的情绪。两种方法都得到三个同名类别，但只有一种是在评价文本本身。
#
# 上游数据集的规模自首次发布以来已有变化，因此加载器最多请求 `SAMPLE_SIZE` 行，实际取回多少就使用多少。


# %%
def load_finmarba_dataset(sample_size: int = 10000) -> pl.DataFrame:
    # 中文说明
    # 从 Hugging Face 加载 FinMarBa 数据集。
    #
    # 参数：
    #     sample_size: 要使用的样本数（数据集有 60K+ 个样本）。
    #         设为 0 表示使用全部样本。
    #
    # 异常：
    #     RuntimeError: 无法加载数据集时抛出（例如发生网络错误）。
    """Load FinMarBa dataset from Hugging Face.

    Args:
        sample_size: Number of samples to use (dataset has 60K+ samples).
            Set to 0 for all samples.

    Raises:
        RuntimeError: If dataset cannot be loaded (network error, etc.)
    """
    try:
        # 先尝试加载 'test' 子集，失败时改用 'train'（数据集结构已变更）
        try:
            ds = load_dataset(
                "baptle/financial_headlines_market_based",
                split="test",
            )
            # 显示文字：已加载 FinMarBa 测试集
            print("Loaded FinMarBa test split")
        except ValueError:
            # 数据集现在可能只有 'train' 子集
            split_str = f"train[:{sample_size}]" if sample_size > 0 else "train"
            ds = load_dataset(
                "baptle/financial_headlines_market_based",
                split=split_str,
            )
            # 显示文字：已加载 FinMarBa 训练集（抽取了 `{sample_size:,}` 个样本）
            print(f"Loaded FinMarBa train split (sampled {sample_size:,} samples)")

        df = pl.DataFrame(ds.to_pandas())

        # 处理数据结构变更：新版使用不同的列名
        # 按 'Title' -> 'text' 和 'Global Sentiment' -> 'label' 进行映射
        if "Title" in df.columns and "text" not in df.columns:
            df = df.rename({"Title": "text"})
        if "Global Sentiment" in df.columns and "label" not in df.columns:
            # Global Sentiment 的取值为 -1/0/1，为保持一致，将其映射为 0/1/2
            # -1（负面）-> 0，0（中性）-> 1，1（正面）-> 2
            df = df.with_columns((pl.col("Global Sentiment") + 1).cast(pl.Int64).alias("label"))

        # 显示文字：已加载 FinMarBa 数据集：`{len(df):,}` 个样本
        print(f"Loaded FinMarBa dataset: {len(df):,} samples")
        return df
    except Exception as e:
        raise RuntimeError(
            f"\n"
            f"{'=' * 70}\n"
            f"DATASET NOT AVAILABLE: FinMarBa\n"
            f"{'=' * 70}\n"
            f"\n"
            f"Error: {e}\n"
            f"\n"
            f"This notebook requires the FinMarBa dataset from Hugging Face:\n"
            f"  baptle/financial_headlines_market_based\n"
            f"\n"
            f"Possible causes:\n"
            f"  - No internet connection\n"
            f"  - HuggingFace servers unavailable\n"
            f"  - Dataset has been moved or renamed\n"
            f"\n"
            f"To run this notebook, ensure you have internet access.\n"
            f"{'=' * 70}\n"
        ) from e


df = load_finmarba_dataset(sample_size=SAMPLE_SIZE)
LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}

# 显示文字：标签分布：
print("Label distribution:")
print(df.group_by("label").len().sort("label"))

majority_rate = df.group_by("label").len()["len"].max() / len(df)
# 显示文字：多数类占比：`{majority_rate:.1%}`
print(f"Majority-class rate: {majority_rate:.1%}")

# %% [markdown]
# 解读下文的每一个准确率时，都要先看样本中最常见标签所占的比例。分类器即使完全忽略新闻标题，只要每次都预测这个标签，准确率也能达到这一比例。因此，衡量模型在这份数据上有没有预测能力，应以这个比例为起点。若三个类别的样本一样多，这个基准准确率才会是 33%。

# %% [markdown]
# <a id="what-the-label-is-made-of"></a>
#
# ### 标签是怎样算出来的
#
# 数据集给出了生成每个标签所用的价格变动。只需一个代码单元，打印几行数据，将价格变动和对应标签放在一起看，就能说明本笔记本的整个论点。

# %%
if "Pct_Change" in df.columns:
    evidence = df.select(["text", "Pct_Change", "label"]).head(4)
    for row in evidence.iter_rows(named=True):
        print(f"{row['text'][:70]}")
        print(f"    moves: {row['Pct_Change']}")
        print(f"    label: {LABEL_MAP[row['label']]}\n")
else:
    # 显示文字：这份数据集没有 Pct_Change 列，但标签仍取自该列数值的符号。
    print("This copy of the dataset does not carry Pct_Change; the label is still its sign.")

# %% [markdown]
# 如果第二行讲的是美元大跌，就看这一行。任何读者都会认为这条标题表达了负面情绪，但它的标签却由两个走势相反的标的决定。标签是根据两者的涨跌幅算出来的，对这句话本身没有作出任何判断。

# %% [markdown]
# <a id="the-model"></a>
#
# ## 模型
#
# `ProsusAI/finbert` 是在 Financial PhraseBank 上针对情绪分析任务微调过的 BERT 模型。这里直接使用它，不再训练，这样比较的含义就很明确：模型的输出反映了它从标注者的判断中学到的内容，而评估这些输出时用的是价格走势。

# %%
model_name = "ProsusAI/finbert"
print(f"Loading {model_name}...")

classifier = pipeline(
    "sentiment-analysis",
    model=model_name,
    tokenizer=model_name,
    device=device,
    truncation=True,
    max_length=512,
)

# ProsusAI/finbert 的标签映射（标签使用小写字母）
FINBERT_LABEL_MAP = {"negative": 0, "neutral": 1, "positive": 2}


# %%
def get_finbert_predictions(texts: list[str], batch_size: int = 32) -> np.ndarray:
    # 中文说明
    # 获取 FinBERT 的预测结果。
    """Get predictions from FinBERT."""
    predictions = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        results = classifier(batch)
        for r in results:
            predictions.append(FINBERT_LABEL_MAP[r["label"]])
    return np.array(predictions)


# %% [markdown]
# <a id="4-evaluate-finbert-on-finmarba"></a>
#
# ## 4. 在 FinMarBa 上评估 FinBERT

# %%
# 获取文本列（列名可能是 'headline' 或 'text'，取决于数据集）
text_col = "headline" if "headline" in df.columns else "text"
texts = df[text_col].to_list()
true_labels = df["label"].to_numpy()

# 显示文字：正在对 `{len(texts)}` 个样本运行 FinBERT...
print(f"Running FinBERT on {len(texts)} samples...")
predictions = get_finbert_predictions(texts)

# 计算评估指标
accuracy = accuracy_score(true_labels, predictions)
f1 = f1_score(true_labels, predictions, average="macro")

# 显示文字：准确率：`{accuracy:.1%}`  （多数类占比：`{majority_rate:.1%}`）
print(f"Accuracy: {accuracy:.1%}  (majority-class rate: {majority_rate:.1%})")
print(f"F1 (macro): {f1:.3f}")

# %% [markdown]
# <a id="what-that-number-is-and-is-not"></a>
#
# ## 这个数值能说明什么，不能说明什么
#
# 准确率略高于多数类占比。文献中报告的这个模型检查点在其原有 PhraseBank 留出集上的准确率要高得多。本笔记本没有复现那项测量，因此该数值仅作为文献背景，不能视为本笔记本中实测的对照结果。
#
# 这样的下降可能有三种不同的原因，各自需要不同的应对方法：
#
# 1. **文本不同。** 新闻标题比训练模型时使用的分析师语句更短、更直白。这种差异确实存在，可以通过增加新领域的训练数据来应对。
# 2. **标注标准不同。** 两位标注者对什么算作中性可能有不同看法。这种分歧确实存在，可以采用统一的标注指南，或增加校准步骤。
# 3. **目标是另一个量。** 标签回答的是一个完全不同的问题。由于评估时提出的问题偏离了模型的设计目的，仅在文本上做再多适配也无法弥合这一差距。
#
# 本例属于第三种情况，上面的 `Pct_Change` 列就是证据。即使模型完全正确地识别了每条标题的情绪，只要一条悲观的标题之后行情上涨，它的预测仍会被判错。本笔记本所衡量的更接近新闻情绪对收益率的预测价值。这正是 `07_news_return_signals` 讨论的主题，而且谁也不指望这种预测价值会很高。

# %%
# 显示文字：FinMarBa，零样本评估：准确率 `{accuracy:.1%}`，宏平均 F1 `{f1:.3f}`，n=`{len(true_labels)}`
print(f"FinMarBa, zero-shot: accuracy {accuracy:.1%}, macro F1 {f1:.3f}, n={len(true_labels)}")
# 显示文字：始终预测多数类：准确率 `{majority_rate:.1%}`
print(f"Always answering the majority class: accuracy {majority_rate:.1%}")

# %% [markdown]
# 混淆矩阵能显示哪些类别被判成了哪些其他类别，单看准确率看不出这一点。行表示标题发布后的市场走势，列表示模型对标题情绪的判断。因此，每个非对角线单元格统计的是一种不一致的情形，整张矩阵则显示这些情形是均匀分布，还是集中在特定类别。
#
# 矩阵无法说明两者为何不一致。模型拿不准答案和模型回答了另一个问题，都可能产生同样的计数。仅凭计数表无法区分这两种情况。本例中，能确定原因的是前面打印出来的标签定义，而非这张图。
#
# 有一列值得细看，但也应避免过度解读。模型预测为中性的频率远低于数据中出现中性标签的频率。对于中间类别有多常见，双方的判断存在差异，这就是这些计数所能说明的全部。
#
# 造成这种差异的原因可能有好几种。模型在这类文本上可能校准得不好，本应不作倾向性判断时，却判为了正面或负面。也可能是两种“中性”根本就不是同一个类别：市场走势中性指价格变动很小，情绪中性指句子没有表达观点。即使考察的是同一批标题，这两种情况出现的频率也未必相同。要区分这两种解释，需要给这些标题标注情绪，目前还没有人做过。因此，本笔记本只记录这一差异，不判定其成因。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
labels = ["negative", "neutral", "positive"]

cm = confusion_matrix(true_labels, predictions)
ax.imshow(cm, cmap="Blues")

# 在计数较高的深色单元格上使用浅色文字，阈值取最大计数的一半。
threshold = cm.max() / 2.0
for i in range(3):
    for j in range(3):
        ax.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            fontsize=8,
            color=COLORS["silver"] if cm[i, j] > threshold else COLORS["blue"],
        )

ax.set_xticks(range(3))
ax.set_yticks(range(3))
ax.set_xticklabels(labels)
ax.set_yticklabels(labels)
# 显示文字：FinBERT 根据标题预测的情绪
ax.set_xlabel("Predicted by FinBERT from the headline")
# 显示文字：根据后续走势确定的标签
ax.set_ylabel("Labeled by the subsequent move")
# 显示文字：新闻标题情绪与市场后续涨跌方向的对照
ax.set_title("Headline sentiment against the direction the market moved")

# 显示文字：这是一张三行三列的计数图，纵轴为根据市场走势生成的标签，底部横轴为 FinBERT 对标题情绪的判断。计数分布较广，没有集中在对角线上，每一行都有不止一列占有较大比重。中间列表示模型预测为中性，在三行中都比左右两列的颜色浅得多。可见，即使是在标签表示市场几乎没有变动的那一行，模型也很少将标题判为中性。
show_with_alt(
    fig,
    "A three-by-three grid of counts, with the label derived from the market move down the "
    "side and FinBERT's reading of the headline across the bottom. The counts are spread "
    "widely rather than concentrated on the diagonal, and each row puts substantial weight in "
    "more than one column. The middle column, where the model predicts neutral, is much "
    "lighter than the two beside it in all three rows, so the model rarely calls a headline "
    "neutral even on the row whose label says the market barely moved.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **根据标签的生成方式理解其定义。** 两个数据集可以使用三个同名的类别，但这些类别的用途可能不同。本例中，一种标签来自标注者对句子的解读，另一种取自价格涨跌幅的符号。数据集中就包含用于生成后一种标签的那一列。
# 2. **在把准确率视为预测能力的体现之前，先将其与多数类占比比较。** 当三个类别分布不均衡时，基准准确率不是三分之一，而是始终预测最常见标签所能达到的准确率。
# 3. **跨数据集评估中表现下降至少有三种可能的原因，需要分别应对。** 可能是文本不同、标注标准不同，或目标量不同。让模型适应新领域只能应对前两种情况。第三种意味着问题本身变了，做再多适配也解决不了。
# 4. **辨明原因，下一步的做法也会随之改变。** 如果把这一结果归因于领域偏移，就会得出应当用新闻标题微调模型的结论。正确解读这一结果，则应先确定你需要哪一种模型：是解读文本含义的模型，还是预测后续价格走势的模型。它们是两种不同的模型，本例所用的模型只针对其中一项任务受过训练。
# 5. **混淆矩阵能显示分歧出现在哪里，却不能说明分歧的原因。** 可以借助矩阵看出哪些类别的预测与标签一致，哪些不一致，但无法据此判断模型是拿不准答案，还是在回答另一个问题。只有查明标签的来源才能作出区分。要衡量这个模型识别情绪的表现，需要对这些标题进行情绪标注，而目前还没有人做过。

# %%
output_dir = get_chapter_dir(10) / "output" / "finbert_cross_dataset"
output_dir.mkdir(parents=True, exist_ok=True)
results_file = output_dir / "results.md"
with open(results_file, "w") as f:
    f.write("# FinBERT scored against market-derived labels\n\n")
    f.write(f"- Headlines: {len(df):,}\n")
    f.write(f"- Accuracy: {accuracy:.1%}\n")
    f.write(f"- Macro F1: {f1:.3f}\n")
    f.write(f"- Majority-class rate: {majority_rate:.1%}\n\n")
    f.write("## What this measures\n\n")
    f.write(
        "FinMarBa's label is the sign of the subsequent move of the tickers a headline\n"
        "names, not a judgment about the headline. So this is the agreement between a\n"
        "sentiment reading and a price move, and not a measurement of how well the model\n"
        "reads sentiment in a new text domain.\n"
    )

# 打印相对于仓库根目录的路径，以免渲染结果中出现生成该结果时所用工作副本的绝对路径。
# 显示文字：结果已保存至：`{results_file.relative_to(get_chapter_dir(10).parent)}`
print(f"Results saved to: {results_file.relative_to(get_chapter_dir(10).parent)}")
