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
# <a id="financial-named-entity-recognition-ner-fine-tuning"></a>
#
# # 金融命名实体识别（NER）模型微调
#
# **第 10 章：从文本到特征——Transformer 带来的突破**
# **章节参考**：有关 Transformer 和词元分类，请参见第 10.4 节。
#
# **Docker 镜像**：`ml4t-gpu`
#
# > **建议使用 GPU**：本笔记本使用 PyTorch/CUDA 训练模型。也可以在 CPU 上运行，
# > 但训练可能很慢。要使用 GPU 加速，请运行：
# > ```bash
# > docker compose run --rm ml4t-gpu python 10_text_feature_engineering/05_financial_ner_finetuning.py
# > ```
#
#
# <a id="what-this-notebook-is-for"></a>
#
# ## 本笔记本的用途
#
# 命名实体识别将句子转换为结构化字段，指出哪些文本片段表示机构、哪些表示金额、哪些表示日期。这一步把文本变成表格，让人可以按字段查询申报文件或财报电话会议的内容。
#
# 这项任务与 `04_bert_finetuning` 中的情感分类有一处区别，也是大部分难点的来源：标签标记的是句子的一部分，而情感分类标记的是整句话。此外，Transformer 处理的是子词，子词与完整的词并非一一对应。因此，下面的大部分工作都在处理对齐问题，尤其值得细读的是将词级标签映射到子词词元的函数。
#
# 这里的基本单位是文本片段：标签标明实体从哪里开始、在哪里结束，并不描述整句话的主题。
#
# 这里的数据由模板生成，无需人工标注。这使本笔记本易于运行，但也带来了一个后果，本笔记本会实际衡量它：生成器会重复生成相同的句子，因此测试集中有很大一部分也出现在训练集中，得分也因此接近上限。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
#
# - 读写 BIO 标签，并说明用 `I-` 标记多词实体的开头会出现什么问题。
# - 将词级标签与 Transformer 的子词词元对齐，并解释哪些子词获得标签，哪些在计算损失时会被忽略。
# - 微调 Transformer 以执行词元分类，并以实体为单位评分，而非逐个词元评分。
# - 检查从生成数据中划出的留出集是否确实与训练集无重叠。
#
# <a id="prerequisites"></a>
#
# ## 先修内容
#
# - 本章第 10.4 节。
# - 有关 Trainer 的工作机制，请参见 `04_bert_finetuning.py`，此处不再赘述。
#
# <a id="related-notebooks"></a>
#
# ## 相关笔记本
#
# - `04_bert_finetuning.py` - 使用同一个 Trainer 对整句进行分类
# - `09_filing_text_signals.py` - 从申报文件中大规模提取特征

# %%
# 中文说明
# 微调 Transformer 模型以识别金融文本中的命名实体。
"""Fine-tune a transformer for financial named entity recognition."""

import json
import random
import warnings
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import torch

# 这两个模块间接导入的 `multiprocess` 会在编译时触发 SyntaxWarning，因此事后设置模块级过滤器已经太晚。这条警告曾出现在已提交的渲染结果中，还带有生成该结果的环境的绝对路径。
with warnings.catch_warnings():
    warnings.simplefilter("ignore", SyntaxWarning)
    import evaluate
    from datasets import Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)
from transformers import (
    set_seed as set_transformers_seed,
)

from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

# %% tags=["parameters"]
SEED = 42
N_SAMPLES = 500
N_EPOCHS = 3

# %% [markdown]
# `set_global_seeds` 为 Python、NumPy 和 Torch 设置随机种子。Trainer 使用自己的随机数生成器打乱样本顺序并执行 dropout，必须为它单独设置种子，否则运行结果无法复现。


# %%
set_global_seeds(SEED)
set_transformers_seed(SEED)

CONFIG = {
    "random_seed": SEED,
    "n_samples": N_SAMPLES,
    "n_epochs": N_EPOCHS,
    "model": {
        "base": "ProsusAI/finbert",
        "description": "FinBERT - BERT pre-trained on financial text",
    },
    "dataset": {
        "source": "synthetic (teaching-focused)",
        "schema": "IOB2 (Inside-Outside-Beginning variant 2)",
        "entity_types": ["ORG", "MONEY", "DATE", "PER", "PERCENT"],
        "note": "Synthetic data matches chapter's coarse-grained taxonomy",
    },
    "training": {
        "learning_rate": 2e-5,
        "batch_size": 16,
        "weight_decay": 0.01,
        "max_length": 128,
    },
}

print(json.dumps(CONFIG, indent=2))

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")


# %% [markdown]
# <a id="the-data-and-why-it-is-generated"></a>
#
# ## 数据及采用生成数据的原因
#
# 制作带标注的 NER 语料库成本很高，因为每个实体片段都需要人工标记，所以本笔记本用模板生成句子。这样做的取舍很明确：后续流程可以原样用于 CoNLL-2003、FiNER-139 或你自己的标注数据，但在这份生成数据上得到的分数不能照搬到那些数据上。
#
# 生成器使用五种句子模板，每个实体槽位都有五个选项。生成器一边填充槽位一边打标签，因此标签的正确性由生成方式保证，无需人工标注。


# %%
def generate_synthetic_ner_data(n_samples: int = 500, seed: int = 42):
    # 中文说明
    # 抽取 *n_samples* 个由模板生成、带 BIO 标签的金融句子。
    #
    # 每个槽位的词表都刻意设得很小，因此能生成的不同句子数量有上限，抽样数超过这个上限就一定会出现重复。
    """Draw *n_samples* template-generated financial sentences with BIO tags.

    The vocabulary per slot is deliberately small, so the number of distinct sentences this
    can produce is bounded and drawing more samples than that repeats them.
    """
    random.seed(seed)

    orgs = ["Apple Inc.", "Microsoft", "Goldman Sachs", "JPMorgan Chase", "Tesla Motors"]
    people = ["Tim Cook", "Satya Nadella", "Warren Buffett", "Elon Musk", "Janet Yellen"]
    money = ["$500 million", "$1.2 billion", "$50,000", "€10 million", "£5.5 billion"]
    dates = ["Q3 2024", "March 15, 2024", "fiscal year 2023", "last quarter", "January 2025"]
    percents = ["15%", "2.5%", "10 percent", "25.7%", "3.2%"]

    templates = [
        ("{ORG}", "announced", "revenue", "of", "{MONEY}", "for", "{DATE}"),
        ("{PER}", "CEO", "of", "{ORG}", "reported", "growth", "of", "{PERCENT}"),
        ("The", "stock", "of", "{ORG}", "rose", "{PERCENT}", "on", "{DATE}"),
        ("{ORG}", "plans", "to", "invest", "{MONEY}", "in", "new", "facilities"),
        ("{PER}", "sold", "{MONEY}", "worth", "of", "{ORG}", "shares"),
    ]

    samples = []
    for _ in range(n_samples):
        template = random.choice(templates)
        tokens = []
        ner_tags = []

        for word in template:
            if word == "{ORG}":
                org = random.choice(orgs)
                org_tokens = org.split()
                tokens.extend(org_tokens)
                ner_tags.append(1)  # B-ORG
                ner_tags.extend([2] * (len(org_tokens) - 1))  # I-ORG
            elif word == "{PER}":
                per = random.choice(people)
                per_tokens = per.split()
                tokens.extend(per_tokens)
                ner_tags.append(7)  # B-PER
                ner_tags.extend([8] * (len(per_tokens) - 1))  # I-PER
            elif word == "{MONEY}":
                mon = random.choice(money)
                mon_tokens = mon.split()
                tokens.extend(mon_tokens)
                ner_tags.append(3)  # B-MONEY
                ner_tags.extend([4] * (len(mon_tokens) - 1))  # I-MONEY
            elif word == "{DATE}":
                date = random.choice(dates)
                date_tokens = date.split()
                tokens.extend(date_tokens)
                ner_tags.append(5)  # B-DATE
                ner_tags.extend([6] * (len(date_tokens) - 1))  # I-DATE
            elif word == "{PERCENT}":
                pct = random.choice(percents)
                pct_tokens = pct.split()
                tokens.extend(pct_tokens)
                ner_tags.append(9)  # B-PERCENT
                ner_tags.extend([10] * (len(pct_tokens) - 1))  # I-PERCENT
            else:
                tokens.append(word)
                ner_tags.append(0)  # O

        samples.append({"tokens": tokens, "ner_tags": ner_tags})

    return Dataset.from_list(samples)


# %% [markdown]
# 这里预先固定标签表，不从数据中推断。这样，每次运行时同一标签编号都表示同一含义，某个样本缺少一个类别也不会改变其余类别的编号。


# %%
def load_ner_dataset():
    # 中文说明
    # 加载金融 NER 数据集，并明确记录数据来源。
    #
    # 使用与本章正文相符的合成数据，涵盖粗粒度的金融实体类别（ORG、MONEY、DATE、PER、PERCENT）。这样可以为教学提供一致且可复现的结果。
    #
    # 返回值：
    #     tuple: (dataset, label_list)，其中 label_list 是 BIO 标签表
    """Load financial NER dataset with explicit provenance tracking.

    Uses synthetic data designed to match chapter prose (coarse-grained financial
    entities: ORG, MONEY, DATE, PER, PERCENT). This provides consistent, reproducible
    results for teaching purposes.

    Returns:
        tuple: (dataset, label_list) where label_list is the BIO tag vocabulary
    """
    # 粗粒度金融 NER 标签方案（与本章正文一致）
    label_list = [
        "O",  # 0: 实体外部
        "B-ORG",  # 1: 机构名称开头
        "I-ORG",  # 2: 机构名称内部
        "B-MONEY",  # 3: 金额开头
        "I-MONEY",  # 4: 金额内部
        "B-DATE",  # 5: 日期开头
        "I-DATE",  # 6: 日期内部
        "B-PER",  # 7: 人名开头
        "I-PER",  # 8: 人名内部
        "B-PERCENT",  # 9: 百分比开头
        "I-PERCENT",  # 10: 百分比内部
    ]

    print("\n" + "=" * 70)
    print("DATASET PROVENANCE")
    print("=" * 70)
    # 显示文字：来源：合成金融 NER 数据
    print("  Source: Synthetic financial NER data")
    # 显示文字：用途：讲解 BIO 标注和词元分类
    print("  Purpose: Teaching BIO tagging and token classification")
    print(f"  Schema: {CONFIG['dataset']['schema']}")
    # 显示文字：实体类型：`{CONFIG['dataset']['entity_types']}`
    print(f"  Entity types: {CONFIG['dataset']['entity_types']}")
    # 显示文字：样本数：`{N_SAMPLES}`
    print(f"  Samples: {N_SAMPLES}")
    # 显示文字：说明：合成数据提供了可控的示例，符合
    print("\n  Note: Synthetic data provides controlled examples matching")
    # 显示文字：本章的粗粒度实体分类体系。在生产环境中进行
    print("  the chapter's coarse-grained entity taxonomy. For production")
    # 显示文字：NER 时，请使用 CoNLL-2003 等已标注的数据集，或使用特定领域的
    print("  NER, use annotated datasets like CoNLL-2003 or domain-specific")
    # 显示文字：语料库并采用适当的标签映射。
    print("  corpora with appropriate label mappings.")
    print("=" * 70 + "\n")

    return generate_synthetic_ner_data(n_samples=N_SAMPLES, seed=SEED), label_list


# %%
dataset, LABEL_LIST = load_ner_dataset()

id2label = dict(enumerate(LABEL_LIST))
label2id = {label: i for i, label in id2label.items()}

split = dataset.train_test_split(test_size=0.2, seed=SEED)
# 显示文字：训练集：`{len(split['train'])}`，测试集：`{len(split['test'])}`
print(f"Train: {len(split['train'])}, Test: {len(split['test'])}")

# %% [markdown]
# <a id="how-much-of-the-test-set-is-already-in-training"></a>
#
# ### 测试集中有多少句子已经出现在训练集中
#
# 生成器可以产生几百个不同的句子：四个模板各有三个实体槽位，另一个有两个槽位，每个槽位都有五个选项。每次抽取都是独立的、有放回的，因此样本数远未接近上限时，相同的句子就会反复出现。这种重复可以用生日问题来解释，并非因为可能的组合太少。
#
# 这里要关注的是重复带来的后果。随机划分含有重复句子的样本，会让同一句子同时出现在训练集和测试集中，因此模型的一部分得分来自训练时见过的句子。重叠的程度值得实际统计，不能凭空假定，因为它解释了下文的得分。统计时，只有词元序列完全相同才算重复。

# %%
train_sentences = [" ".join(row) for row in split["train"]["tokens"]]
test_sentences = [" ".join(row) for row in split["test"]["tokens"]]
distinct_test = set(test_sentences)
memorized = distinct_test & set(train_sentences)

# 显示文字：抽取的句子数：`{len(dataset):,}`，去重后的句子数：`{len(set(train_sentences) | distinct_test):,}`
print(f"Sentences drawn: {len(dataset):,}, distinct: {len(set(train_sentences) | distinct_test):,}")
# 显示文字：测试集去重后的句子数：`{len(distinct_test)}`
print(f"Distinct test sentences: {len(distinct_test)}")
# 显示文字：其中也原样出现在训练集中的句子数：`{len(memorized)}`
print(f"  of which also appear verbatim in training: {len(memorized)}")

# %% [markdown]
# 下面的示例展示了每个词元的标签。`B-` 表示实体的开头，`I-` 表示前一实体的延续，`O` 则标记实体以外的所有词元。因此，由两个词组成的公司名称会依次标为 `B-ORG` 和 `I-ORG`。这样就能标明一个实体在哪里结束、下一个实体又从哪里开始。

# %%
example = split["train"][0]
for token, tag in zip(example["tokens"][:10], example["ner_tags"][:10], strict=True):
    print(f"  {token:15} -> {id2label[tag]}")

# %% [markdown]
# <a id="aligning-labels-to-subwords"></a>
#
# ## 将标签与子词对齐
#
# 每个词有一个标签，而模型每次读入的词元对应一个子词，“JPMorgan”就可能被拆成三个词元。因此必须确定由哪个子词承载整个词的标签。
#
# 下面采用的约定是将标签赋给每个词的第一个子词，其余子词标为 -100。PyTorch 计算交叉熵损失时会忽略这个值。这样，每个词只计一次损失，无需按子词逐个计算。即使某个词恰好被拆成许多子词，它的权重也不会比未拆分的词更大。NER 流程训练时不报错、得分却很低，最常见的原因就是这一步处理有误。

# %%
model_name = "ProsusAI/finbert"
tokenizer = AutoTokenizer.from_pretrained(model_name)


def tokenize_and_align_labels(examples):
    # 中文说明
    # 将文本切分为词元，并将标签与子词词元对齐。
    """Tokenize and align labels with subword tokens."""
    tokenized_inputs = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True,
        padding="max_length",
        max_length=128,
    )

    labels = []
    for i, label in enumerate(examples["ner_tags"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []

        for word_idx in word_ids:
            if word_idx is None:
                # 将特殊词元标为 -100
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                # 将词的标签赋给它的第一个词元
                label_ids.append(label[word_idx])
            else:
                # 将后续子词标为 -100
                label_ids.append(-100)
            previous_word_idx = word_idx

        labels.append(label_ids)

    tokenized_inputs["labels"] = labels
    return tokenized_inputs


# 对数据集进行分词
tokenized_dataset = split.map(
    tokenize_and_align_labels,
    batched=True,
    remove_columns=split["train"].column_names,
)

# %%
# 加载模型
model = AutoModelForTokenClassification.from_pretrained(
    model_name,
    num_labels=len(LABEL_LIST),
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True,
)

# 数据整理器
data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

# %%
# 计算指标时优先使用 seqeval，若未安装则改用 sklearn
try:
    seqeval = evaluate.load("seqeval")
    SEQEVAL_AVAILABLE = True
except Exception:
    SEQEVAL_AVAILABLE = False
    # 显示文字：seqeval 不可用，改用 sklearn 计算指标
    print("seqeval not available, using sklearn metrics fallback")
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def compute_metrics(eval_pred):
    # 中文说明
    # 计算 NER 评估指标。
    #
    # 支持元组格式 (predictions, labels) 和 EvalPrediction 对象，以兼容不同版本的 HuggingFace transformers。
    """Compute metrics for NER evaluation.

    Handles both tuple format (predictions, labels) and EvalPrediction object
    for compatibility across HuggingFace transformers versions.
    """
    # 同时支持元组和 EvalPrediction 对象两种格式
    if hasattr(eval_pred, "predictions"):
        # EvalPrediction 对象
        predictions = eval_pred.predictions
        labels = eval_pred.label_ids
    else:
        # 元组格式
        predictions, labels = eval_pred

    predictions = np.argmax(predictions, axis=2)

    # 排除标为忽略索引的位置（特殊词元）
    true_predictions = [
        [LABEL_LIST[pred] for (pred, lab) in zip(prediction, label, strict=False) if lab != -100]
        for prediction, label in zip(predictions, labels, strict=False)
    ]
    true_labels = [
        [LABEL_LIST[lab] for (pred, lab) in zip(prediction, label, strict=False) if lab != -100]
        for prediction, label in zip(predictions, labels, strict=False)
    ]

    if SEQEVAL_AVAILABLE:
        results = seqeval.compute(predictions=true_predictions, references=true_labels)
        return {
            "precision": results["overall_precision"],
            "recall": results["overall_recall"],
            "f1": results["overall_f1"],
            "accuracy": results["overall_accuracy"],
        }
    else:
        # 展平序列以便用 sklearn 计算指标（按词元而非按实体评分）
        flat_preds = [tag for seq in true_predictions for tag in seq]
        flat_labels = [tag for seq in true_labels for tag in seq]
        return {
            "precision": precision_score(
                flat_labels, flat_preds, average="weighted", zero_division=0
            ),
            "recall": recall_score(flat_labels, flat_preds, average="weighted", zero_division=0),
            "f1": f1_score(flat_labels, flat_preds, average="weighted", zero_division=0),
            "accuracy": accuracy_score(flat_labels, flat_preds),
        }


# %%
# 设置训练参数，将检查点保存在本章的输出目录下
chapter_dir = get_chapter_dir(10)
output_dir = chapter_dir / "output" / "financial_ner"
output_dir.mkdir(parents=True, exist_ok=True)

# 使用与当前版本兼容的参数名构建训练参数字典
# transformers 4.36+ 使用 eval_strategy，旧版本使用 evaluation_strategy
import inspect

eval_strat_key = "eval_strategy"  # 默认使用较新的 API
try:
    sig = inspect.signature(TrainingArguments)
    if "evaluation_strategy" in sig.parameters and "eval_strategy" not in sig.parameters:
        eval_strat_key = "evaluation_strategy"
except Exception:
    pass  # 使用默认设置

training_kwargs = {
    "output_dir": str(output_dir),
    eval_strat_key: "epoch",
    "save_strategy": "epoch",
    "learning_rate": 2e-5,
    "per_device_train_batch_size": 16,
    "per_device_eval_batch_size": 16,
    "num_train_epochs": N_EPOCHS,
    "weight_decay": 0.01,
    "load_best_model_at_end": True,
    "metric_for_best_model": "f1",
    "report_to": "none",
    "fp16": torch.cuda.is_available(),
}

training_args = TrainingArguments(**training_kwargs)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["test"],
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# %%
# 显示文字：正在训练 NER 模型...
print("Training NER model...")
trainer.train()

results = trainer.evaluate()
# 显示文字：测试结果：
print("\nTest Results:")
# 显示文字：精确率：`{results['eval_precision']:.3f}`
print(f"  Precision: {results['eval_precision']:.3f}")
# 显示文字：召回率：`{results['eval_recall']:.3f}`
print(f"  Recall: {results['eval_recall']:.3f}")
print(f"  F1: {results['eval_f1']:.3f}")

# %% [markdown]
# <a id="what-these-scores-are-measuring"></a>
#
# ### 这些得分衡量的是什么
#
# 得分接近上限，划分数据后打印的计数说明了原因：测试集去重后，大多数句子仍能在训练集中原样找到。模型需要为见过的句子复现标签，而它有能力做到这一点，得分也反映了这一点。
#
# 因此，可以把这个分数看作对整个流程的一次检查。它说明分词器、子词与词级标签的对齐、数据整理器和训练循环已正确衔接。这一点确实值得确认，因为 NER 流程中最容易悄然出错的正是这些环节的衔接。至于模型能否识别从未见过的实体，这个分数无法说明。
#
# 在真正的标注语料库上，例如 CoNLL-2003、FiNER-139 或你自己的申报文件，那些值得分析的错误才会显现：实体边界标错了位置、股票代码被当作普通词、模型未能识别从没见过的机构。处理这些语料时，下面的流程可以照用，只需更换数据。
#
# 判断任何 NER 得分是否可信，还要检查第二件事。标准做法是按实体评分：只有预测片段的完整范围和实体类型都与标注一致，才算识别正确。`seqeval` 计算的就是这一指标。如果未安装 `seqeval`，本笔记本会改用 `sklearn` 计算词元级得分。这种评分更宽松，因为即使片段里有一个词元标错了，其余标对的词元仍可得分。在这份得分已接近上限的数据上，两种得分一致；在真实数据上，两者会有差异，应报告实体级得分。

# %% [markdown]
# <a id="reading-entities-back-out"></a>
#
# ## 从预测标签还原实体
#
# 词元分类模型为每个子词词元输出一个标签。要从这些标签还原下游系统需要的实体片段，就要根据标签将连续词元归为一组。这正是区分 `B-`/`I-` 的目的，也是下面这个函数的作用。


# %%
def extract_entities(text: str) -> list[tuple[str, str]]:
    # 中文说明
    # 使用微调后的模型从文本中提取命名实体。
    """Extract named entities from text using the fine-tuned model."""
    # 分词
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
    )

    # 将输入移至模型所在的设备
    model_device = next(model.parameters()).device
    inputs = {k: v.to(model_device) for k, v in inputs.items()}

    # 预测
    model.eval()
    with torch.no_grad():
        outputs = model(**inputs)

    predictions = torch.argmax(outputs.logits, dim=2)
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

    # 获取需要滤除的特殊词元
    special_tokens = set(tokenizer.all_special_tokens)

    # 提取实体
    entities = []
    current_entity = []
    current_type = None

    for token, pred in zip(tokens, predictions[0], strict=False):
        # 跳过 [CLS]、[SEP]、[PAD] 等特殊词元
        if token in special_tokens:
            continue

        label = id2label[pred.item()]

        if label.startswith("B-"):
            # 如果存在上一个实体，就将其保存
            if current_entity:
                entity_text = tokenizer.convert_tokens_to_string(current_entity)
                entities.append((entity_text.strip(), current_type))

            # 开始一个新实体
            current_entity = [token]
            current_type = label[2:]

        elif label.startswith("I-") and current_type == label[2:]:
            # 延续当前实体
            current_entity.append(token)

        else:
            # 结束当前实体
            if current_entity:
                entity_text = tokenizer.convert_tokens_to_string(current_entity)
                entities.append((entity_text.strip(), current_type))
                current_entity = []
                current_type = None

    # 别漏掉最后一个实体
    if current_entity:
        entity_text = tokenizer.convert_tokens_to_string(current_entity)
        entities.append((entity_text.strip(), current_type))

    return entities


# 测试句子
test_sentences = [
    "Apple Inc. reported quarterly revenue of $94.8 billion in January 2024.",
    "Goldman Sachs CEO David Solomon announced a 15% increase in dividends.",
    "Tesla shares rose 5% following Elon Musk's announcement.",
]

print("\n" + "=" * 60)
print("ENTITY EXTRACTION EXAMPLES")
print("=" * 60)

for sentence in test_sentences:
    print(f"\nText: {sentence}")
    entities = extract_entities(sentence)
    if entities:
        print("Entities:")
        for text, etype in entities:
            print(f"  - {text}: {etype}")
    else:
        # 显示文字：（未检测到实体）
        print("  (No entities detected)")

# %% [markdown]
# <a id="how-many-of-each-type-it-found-against-how-many-there-were"></a>
#
# ## 各类实体识别出了多少，实际又有多少
#
# 只统计 `B-` 标签，得到的就是实体数。如果统计所有非 `O` 标签，得到的就是被标记的词元数，每个多词实体都会被重复计数。这里的机构名称和人名通常由两个词组成，而百分比通常只有一个词，因此不同类型的计数会被放大到不同程度。这样一来，分布反映的就是片段长度，而非实体出现的频率。
#
# 仅凭预测数量也无法回答图表要说明的问题。既然已有真实标签，就可以在同一坐标轴上同时绘出真实数量和预测数量。在这份数据上，每对柱子都一样高。这是划分数据后统计到的样本重叠在输出中的体现，不能视为一项独立的结果。

# %%
predictions = trainer.predict(tokenized_dataset["test"])
pred_labels = np.argmax(predictions.predictions, axis=2)

predicted_counts, true_counts = Counter(), Counter()
for pred_seq, label_seq in zip(pred_labels, predictions.label_ids, strict=True):
    for predicted, actual in zip(pred_seq, label_seq, strict=True):
        if actual == -100:
            continue
        # `B-` 标记实体的开头，所以一个 `B-` 对应一个实体；`I-` 表示同一实体的延续。
        if id2label[predicted].startswith("B-"):
            predicted_counts[id2label[predicted][2:]] += 1
        if id2label[actual].startswith("B-"):
            true_counts[id2label[actual][2:]] += 1

entity_types = sorted(set(predicted_counts) | set(true_counts))
print({t: (true_counts[t], predicted_counts[t]) for t in entity_types})

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
positions = np.arange(len(entity_types))
width = 0.38

# 显示文字：标注数量
ax.bar(
    positions - width / 2,
    [true_counts[t] for t in entity_types],
    width,
    label="In the labels",
    color=COLORS["blue"],
)
ax.bar(
    positions + width / 2,
    [predicted_counts[t] for t in entity_types],
    width,
    label="Predicted",
    color=COLORS["amber"],
)

ax.set_xticks(positions)
ax.set_xticklabels(entity_types)
# 显示文字：实体类型
ax.set_xlabel("Entity type")
# 显示文字：测试集中的实体数
ax.set_ylabel("Entities in the test split")
# 显示文字：各类实体的标注数量与预测数量对比
ax.set_title("Entity counts by type, labeled against predicted")
ax.legend(fontsize=7)

# 显示文字：分组柱状图展示了测试集中出现的实体类型，每种类型对应一对柱子。左柱表示测试标签中该类实体的数量，右柱表示模型预测的数量，两者用颜色区分，并在图例中标明。横轴为实体类型，纵轴为实体数量。该图用于对比微调模型识别出的实体类型分布与真实标签中的类型分布。
show_with_alt(
    fig,
    "A grouped bar chart over the entity types present in the test split, with one pair of "
    "bars per type: the left bar of each pair counts the entities in the test labels and the "
    "right bar counts those the model predicted, the two distinguished by color and named in "
    "the legend. Entity type runs along the horizontal axis and entity count up the vertical. "
    "Drawn to set the entity mix the fine-tuned model recovers against the mix the labels "
    "carry.",
)

# %% [markdown]
# <a id="downstream-feature-engineering-from-entities-to-ml-features"></a>
#
# ## 下游特征工程：从实体到机器学习特征
#
# 统计文档中提及的实体数量，是 NER 能提供的最简单的特征，也是入手之处：一份申报文件提到了多少家机构、作出了多少项注明日期的承诺、引用了多少个数字。只有先识别出实体片段，才能得到这些可供模型直接读取的计数。


# %%
def extract_entity_features(text: str) -> dict:
    # 中文说明
    # 从文本中提取基于 NER 的特征，用于机器学习建模。
    #
    # 返回值：
    #     特征字典，其中的特征由提取出的实体生成。
    """
    Extract NER-based features from text for ML modeling.

    Returns:
        Dictionary of features derived from extracted entities.
    """
    entities = extract_entities(text)

    # 初始化各项特征的计数
    features = {
        "n_org": 0,  # 提及的机构数
        "n_money": 0,  # 金额数量
        "n_date": 0,  # 日期数量
        "n_per": 0,  # 人物数量
        "n_percent": 0,  # 百分比数量
        "n_total_entities": 0,  # 实体总数
        "has_money": 0,  # 二元特征：是否提及金额？
        "has_multiple_orgs": 0,  # 二元特征：提及的机构数是否 >1？
    }

    for _, etype in entities:
        features["n_total_entities"] += 1
        if etype == "ORG":
            features["n_org"] += 1
        elif etype == "MONEY":
            features["n_money"] += 1
        elif etype == "DATE":
            features["n_date"] += 1
        elif etype == "PER":
            features["n_per"] += 1
        elif etype == "PERCENT":
            features["n_percent"] += 1

    # 派生特征
    features["has_money"] = 1 if features["n_money"] > 0 else 0
    features["has_multiple_orgs"] = 1 if features["n_org"] > 1 else 0

    return features


# 用金融文本示例演示特征提取
sample_texts = [
    "Apple Inc. reported quarterly revenue of $94.8 billion in January 2024.",
    "Goldman Sachs CEO David Solomon announced a 15% increase in dividends.",
    "The Federal Reserve raised interest rates by 0.25% following inflation data.",
    "Tesla shares rose 5% after Elon Musk announced new factory plans.",
]

import polars as pl

feature_records = []
for text in sample_texts:
    features = extract_entity_features(text)
    features["text"] = text[:50] + "..." if len(text) > 50 else text
    feature_records.append(features)

features_df = pl.DataFrame(feature_records).select(
    ["text", "n_org", "n_money", "n_per", "n_percent", "has_money", "n_total_entities"]
)
features_df

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **检查生成数据的留出集是否真正独立。** 词表有限的生成器会重复生成相同的句子，随机划分后，同一句子就会同时出现在训练集和留出集中。只需一行代码就能比较两边去重后的序列并统计重叠，判断得分能说明什么。少了这一步，就无法区分指标已达上限和模型确实表现良好这两种情况。
# 2. **子词对齐是词元分类流程中容易悄然出错的环节。** 标签以词为单位，模型读入的却是子词。只有第一个子词应承载该词的标签，其余子词在计算损失时应忽略。即使这一步有误，代码依然能运行、训练模型并给出分数。
# 3. **BIO 标签既标记类型，也标记边界。** `B-` 标记开头，`I-` 表示延续，这样才能区分两个相邻的机构名称和一个由两个词组成的机构名称。如果只给词元标记类型，就无法区分这两种情况。
# 4. **根据起始标签统计实体。** 统计所有非 `O` 词元，得到的是词元数。由于各类实体的片段长度不同，这样得到的分布就偏离了实体类型分布，转而反映每类实体通常由多少个词组成。
# 5. **实体级得分与词元级得分是两种不同的指标。** 只有片段范围与实体类型都匹配才算识别正确。`seqeval` 计算的就是这个指标，也是应当报告的指标。按词元评分时，即使片段边界有误，仍可获得部分分数。
# 6. **NER 的输出是特征，并非最终答案。** 每份文档中的机构数、金额数和日期数都可以整理成模型能直接读取的结构化数据列。对申报文件语料库运行 NER，目的就是生成这些列。
