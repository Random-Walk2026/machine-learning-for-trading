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
# <a id="fine-tuning-a-transformer-and-checking-what-its-checkpoint-already-saw"></a>
#
# # 微调 Transformer，并核查其检查点见过哪些数据
#
# **第 10 章：文本特征工程**
#
# **Docker 镜像**：`ml4t-gpu`
#
# **对应章节**：第 10.4 节和第 10.5 节
#
# <a id="what-this-notebook-is-for"></a>
#
# ## 本笔记本的用途
#
# 微调预训练 Transformer 来做句子分类只需几个步骤，现有工具也提供了完善的支持：加载检查点，进行分词，交给 Trainer 训练，再查看评估指标。本笔记本在一个领域专用检查点和两个通用检查点上分别走一遍流程，用一个规模小、跑得动的任务展示具体做法。
#
# 需要谨慎解读的是比较结果。三个检查点中，`ProsusAI/finbert` 本身就用 Financial PhraseBank 微调过，而本笔记本的测试集正是从这个语料库中划出的。因此，测得的分数来自它训练时已经见过的句子，不能算作留出集得分。介绍模型时就会说明这一点，结果表中也会标出，因为读者会先看比较表，很久之后才会读到笔记本末尾的注意事项。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 学完本笔记本后，你将能够：
#
# - 使用 Hugging Face Trainer 微调预训练 Transformer 来做句子分类，并说明各项训练参数的作用。
# - 核查已发布的检查点在训练时是否用过即将用于测试的数据，并说明这对测试得分有何影响。
# - 解读三分类情感任务的混淆矩阵，找出模型实际混淆的是哪两个类别。
# - 判断两个模型在同一测试集上的表现差异是否大到足以作为决策依据。
#
# <a id="prerequisites"></a>
#
# ## 预备知识
#
# - 本章第 10.4 节和第 10.5 节。
# - `03_sentiment_evolution` 介绍了用来与这些模型比较的基线方法。
#
# <a id="related-notebooks"></a>
#
# ## 相关笔记本
#
# - `03_sentiment_evolution.py` - 词典、TF-IDF 和静态嵌入基线
# - `06_finbert_cross_dataset.py` - 在另一个语料库上对已发布的 FinBERT 检查点进行零样本评估
# - `12_gradient_boosting/10_shap_nlp_sentiment.py` - 对文本模型的决策进行归因分析
#
# <a id="what-it-costs-to-run"></a>
#
# ## 运行成本
#
# 在一块 GPU 上进行三次微调。每次训练所需的时间取决于显卡，因此下文给出实测耗时，这里不预设数值。

# %%
# 中文说明
# 针对金融文本情感分类微调三个 Transformer 检查点，并比较它们的表现。
"""Fine-tune three transformer checkpoints on financial sentiment and compare them."""

import json
import time
import warnings
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
import torch

# 这两项导入间接引入的 `multiprocess` 会在编译时触发 SyntaxWarning，因此等到导入之后再设置模块级过滤器就太晚了。此前提交的渲染结果就包含了这条警告，还带有生成该结果的工作副本的绝对路径。
with warnings.catch_warnings():
    warnings.simplefilter("ignore", SyntaxWarning)
    import evaluate
    from datasets import Dataset, DatasetDict

from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)
from transformers import (
    set_seed as set_transformers_seed,
)
from transformers import utils as transformers_utils

transformers_logging = transformers_utils.logging

from data import load_financial_phrasebank
from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

# 从 sentencepiece 转换为快速分词器时，每构建一个这样的分词器，就会出现一次关于字节回退的警告。它说明的是转换本身的特性，与本笔记本的数据无关。
warnings.filterwarnings(
    "ignore", category=UserWarning, module="transformers.convert_slow_tokenizer"
)

# %% [markdown]
# 缩小运行规模时会覆盖下面两个参数。`MAX_TRAIN_STEPS` 限制优化器的总步数；设为 -1 时，Trainer 按配置的轮数训练。这两项声明都不带行尾注释，因为 papermill 逐行解析这个单元格，同行的注释会让它识别不出参数名。这样一来，覆盖设置就会被忽略，也不会有任何提示，本应缩小规模的运行仍会按正式规模训练。

# %% tags=["parameters"]
SEED = 42
MAX_TRAIN_STEPS = -1
# 验证集和测试集各评估多少个句子；0 表示全部评估。
# 这个参数决定了 CI 能否运行本笔记本，详见下方数据集划分处上方的注释。
MAX_EVAL_SAMPLES = 0

# %% [markdown]
# `set_global_seeds` 为 Python、NumPy 和 Torch 设置随机种子。Trainer 使用自己的随机数生成器来打乱数据和执行 dropout，因此还需单独为它设置种子，否则即使其他条件都已固定，运行结果也无法复现。


# %%
set_global_seeds(SEED)
set_transformers_seed(SEED)

CONFIG = {
    "random_seed": SEED,
    "dataset": {
        "name": "takala/financial_phrasebank",
        "subset": "sentences_allagree",
        "test_size": 0.15,
        "val_size": 0.15,
    },
    # `saw_phrasebank` 字段决定了该如何解读结果表中的每一行。它描述的是已发布检查点本身的属性，与本笔记本执行的操作无关。在这里声明这个字段，是为了避免后续比较在不知不觉中遗漏这一信息。
    "models": {
        "finbert": {
            "model_id": "ProsusAI/finbert",
            "description": "BERT already fine-tuned for sentiment on Financial PhraseBank",
            "saw_phrasebank": True,
        },
        "deberta": {
            "model_id": "microsoft/deberta-v3-small",
            "description": "General checkpoint, disentangled attention",
            "saw_phrasebank": False,
        },
        "modernbert": {
            "model_id": "answerdotai/ModernBERT-base",
            "description": "General checkpoint, long context window",
            "saw_phrasebank": False,
        },
    },
    "training": {
        "learning_rate": 2e-5,
        "batch_size": 16,
        "num_epochs": 3,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "max_length": 128,
        "early_stopping_patience": 2,
    },
}

print(json.dumps(CONFIG, indent=2))

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")


# %% [markdown]
# <a id="the-corpus-and-the-split"></a>
#
# ## 语料库与数据集划分
#
# `sentences_allagree` 子集只保留所有标注者给出相同标签的句子。由于三个类别的样本数很不均衡，这里按标签进行分层划分。如果不分层抽样，测试集的类别比例就会与训练集不同，即使模型本身没有变化，准确率也会随之改变。

# %%
df = load_financial_phrasebank(agreement="100")
# 显示文字：数据集大小：`{len(df):,}`
print(f"Dataset size: {len(df):,}")

# %%
dataset_config = CONFIG["dataset"]
held_out_fraction = dataset_config["test_size"] + dataset_config["val_size"]

df_pd = df.to_pandas()
train_pd, temp_pd = train_test_split(
    df_pd, test_size=held_out_fraction, random_state=SEED, stratify=df_pd["label"]
)
val_pd, test_pd = train_test_split(
    temp_pd,
    test_size=dataset_config["test_size"] / held_out_fraction,
    random_state=SEED,
    stratify=temp_pd["label"],
)

train_df = pl.from_pandas(train_pd)
val_df = pl.from_pandas(val_pd)
test_df = pl.from_pandas(test_pd)

# 显示文字：训练集：`{len(train_df)}`，验证集：`{len(val_df)}`，测试集：`{len(test_df)}`
print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")


# %% [markdown]
# Trainer 读取的是用 pandas 数据构建的 `DatasetDict`。Polars 无法直接转换为这种格式，因此这里使用 pandas 是为了衔接两者，并非出于偏好。


# %%
def create_dataset_dict(train_df: pl.DataFrame, val_df: pl.DataFrame, test_df: pl.DataFrame):
    return DatasetDict(
        {
            "train": Dataset.from_pandas(
                train_df.select(["sentence", "label"]).to_pandas(), preserve_index=False
            ),
            "validation": Dataset.from_pandas(
                val_df.select(["sentence", "label"]).to_pandas(), preserve_index=False
            ),
            "test": Dataset.from_pandas(
                test_df.select(["sentence", "label"]).to_pandas(), preserve_index=False
            ),
        }
    )


dataset = create_dataset_dict(train_df, val_df, test_df)

# %% [markdown]
# 本笔记本的大部分时间花在评估上，而非训练上，`MAX_TRAIN_STEPS` 也不影响评估。训练期间，每个模型每隔 `eval_steps` 步就在验证集上评估一次，最后还要在测试集上评估一次。因此，运行时间主要取决于评估的句子数，而非训练步数。限制验证集和测试集中参与评估的样本数，才能控制这部分耗时；如果改为削减模型数量，原本比较三个模型的表里就会只剩一项。
#
# `MAX_EVAL_SAMPLES = 0` 表示评估全部样本，正式运行时就是这样做的。`train_test_split` 已经打乱数据并做了分层划分，因此取各数据集开头的一部分样本，其类别比例在期望上与各自的完整数据集一致。

# %%
if MAX_EVAL_SAMPLES > 0:
    dataset = DatasetDict(
        {
            "train": dataset["train"],
            "validation": dataset["validation"].select(
                range(min(MAX_EVAL_SAMPLES, len(dataset["validation"])))
            ),
            "test": dataset["test"].select(range(min(MAX_EVAL_SAMPLES, len(dataset["test"])))),
        }
    )
    # 显示文字：每个评估集最多取 `{MAX_EVAL_SAMPLES}` 个样本：验证集 `{len(dataset['validation'])}`，测试集 `{len(dataset['test'])}`
    print(
        f"Scored splits bounded to {MAX_EVAL_SAMPLES}: "
        f"val {len(dataset['validation'])}, test {len(dataset['test'])}"
    )

# %% [markdown]
# <a id="the-three-checkpoints-and-which-of-them-can-be-read-as-held-out"></a>
#
# ## 三个检查点中，哪些可以按留出集得分解读
#
# `ProsusAI/finbert` 是一个 BERT 模型，其作者已经在 Financial PhraseBank 上针对情感分类做过微调。另外两个是通用检查点，都没有见过这个语料库。这里用同一个训练集微调这三个检查点，操作完全相同，但只有其中两个的测试得分具有通常意义。
#
# 对 FinBERT 来说，测试句子并不陌生：训练其已发布权重时所用的语料库就包含这些句子。它在这里取得的任何分数都只能视为因训练时见过这些句子而被抬高的上限，既不能与另外两个模型的得分相比，也不能归功于本笔记本中的微调。之所以仍将它纳入比较，是因为读者往往会先选领域专用检查点，应当看到核查其训练数据来源的价值。

# %%
MODELS = {
    "FinBERT": CONFIG["models"]["finbert"],
    "DeBERTa-v3": CONFIG["models"]["deberta"],
    "ModernBERT": CONFIG["models"]["modernbert"],
}

id2label = {0: "negative", 1: "neutral", 2: "positive"}
label2id = {"negative": 0, "neutral": 1, "positive": 2}


# %% [markdown]
# 分词时不做填充。这些句子的长度远低于上限，如果把每个句子都填充到 `max_length`，大部分算力就会耗在填充词元上。`DataCollatorWithPadding` 只把每个批次中的句子填充到该批最长句子的长度。


# %%
def tokenize_function(examples, tokenizer, max_length=128):
    return tokenizer(
        examples["sentence"],
        truncation=True,
        max_length=max_length,
        # 注意：此处不要填充，使用 DataCollatorWithPadding 进行动态填充
    )


# %% [markdown]
# 这里计算两个指标，应重点看第二个。在类别如此不均衡的语料库上，准确率主要由多数类决定。宏平均 F1 对各类别的 F1 得分取等权平均，因此，如果模型从来不预测样本最少的类别，另外两类的表现也掩盖不了这个问题。

# %%
accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_metric.compute(predictions=predictions, references=labels)
    f1 = f1_metric.compute(predictions=predictions, references=labels, average="macro")
    return {"accuracy": acc["accuracy"], "f1": f1["f1"]}


# %%
def fine_tune_model(model_name: str, spec: dict, dataset: DatasetDict) -> dict:
    # 中文说明
    # 针对情感分类微调一个检查点，并在测试集上评估其表现。
    """Fine-tune one checkpoint for sentiment classification and score it on the test split."""
    model_path = spec["model_id"]
    # 显示文字：正在微调 `{model_name}`，起始检查点为 `{model_path}`
    print(f"Fine-tuning {model_name} from {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    # 处理没有填充词元的模型（适用于纯编码器模型的做法）
    # BERT 这类编码器模型没有 eos_token；使用 [PAD]，若没有则添加一个
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            # 为 BERT 类模型添加 [PAD] 词元
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})

    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=3,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    # 如果添加了新词元，则调整嵌入矩阵的大小
    model.resize_token_embeddings(len(tokenizer))

    # 在模型配置中设置填充词元
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    # 创建数据整理器以进行动态填充（比填充到 max_length 更高效）
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # 对数据集进行分词
    # 使用 `partial` 而不用 lambda 表达式，因为 `datasets` 会用 pickle 序列化转换函数来计算其指纹。在这里定义的 lambda 表达式无法用 pickle 序列化，因而缓存永远不会命中。
    tokenized = dataset.map(
        partial(tokenize_function, tokenizer=tokenizer),
        batched=True,
        remove_columns=["sentence"],
    )

    # 训练参数 - 将检查点保存在本章的输出目录下
    chapter_dir = get_chapter_dir(10)
    output_dir = chapter_dir / "output" / "bert_finetuning" / model_name.lower().replace("-", "_")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 统一使用 CONFIG 中的值
    train_config = CONFIG["training"]
    num_epochs = train_config["num_epochs"]
    batch_size = train_config["batch_size"]
    train_size = len(tokenized["train"])

    max_steps = MAX_TRAIN_STEPS

    # `load_best_model_at_end` 要求 save_steps 是 eval_steps 的整数倍，因此这两个值按同一规则计算，不单独设定。
    if max_steps > 0:
        eval_steps = max(10, max_steps // 5)
        # save_steps 必须是 eval_steps 的整数倍
        save_steps = eval_steps * 2  # 每评估两次，保存一次
    else:
        eval_steps = None
        save_steps = None

    training_kwargs = {
        "output_dir": str(output_dir),
        "num_train_epochs": num_epochs,
        "max_steps": max_steps,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size * 2,
        "warmup_steps": min(50, max(10, train_size // batch_size // 4)),
        "weight_decay": train_config["weight_decay"],
        "logging_steps": max(10, train_size // batch_size // 3),
        "eval_strategy": "steps" if max_steps > 0 else "epoch",
        "eval_steps": eval_steps,
        "save_strategy": "steps" if max_steps > 0 else "epoch",
        "save_steps": save_steps,
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1",
        "greater_is_better": True,
        "report_to": "none",  # 禁用 wandb/tensorboard
        "fp16": torch.cuda.is_available(),
    }

    training_args = TrainingArguments(**training_kwargs)

    # 创建 Trainer，并为其配备支持动态填充的数据整理器
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=train_config["early_stopping_patience"])
        ],
    )

    # 训练
    start_time = time.time()
    train_result = trainer.train()
    train_time = time.time() - start_time

    # 只需对测试集做一遍前向计算，无需做两遍。设置 `compute_metrics` 后，`predict` 与 `evaluate` 会计算相同的指标，而 `metric_key_prefix="eval"` 可保留下方调用代码读取的键名。
    predictions = trainer.predict(tokenized["test"], metric_key_prefix="eval")
    test_results = predictions.metrics
    y_pred = np.argmax(predictions.predictions, axis=-1)
    y_true = predictions.label_ids

    return {
        "model_name": model_name,
        "accuracy": test_results["eval_accuracy"],
        "f1": test_results["eval_f1"],
        "train_time": train_time,
        "num_params": sum(p.numel() for p in model.parameters()),
        "saw_phrasebank": spec["saw_phrasebank"],
        "y_pred": y_pred,
        "y_true": y_true,
        "train_loss": train_result.training_loss,
    }


# %% [markdown]
# <a id="fine-tuning-the-three"></a>
#
# ## 微调三个检查点
#
# 在调低日志详细程度之前，值得先看看 `transformers` 在加载时输出的消息。三个检查点的提示并不相同。
#
# DeBERTa-v3 和 ModernBERT 都是通用检查点，没有针对任何任务的分类头，因此库会新建一个分类头，随机初始化其权重，并提示：“部分权重为新初始化的权重……你可能需要训练此模型”。一句话说清微调就是：编码器已经训练过，分类头还没有，接下来要在训练分类头的同时调整底层编码器。
#
# 加载 FinBERT 时没有这条提示，因为它已经带有训练好的三分类情感分类头，权重形状也匹配，所以这些权重会保留下来。这看似是个优势，实则不然。它的分类头是按自己的标签顺序 `0: positive, 1: negative, 2:
# neutral` 训练的，而本笔记本为了与语料库一致，采用的是 `0: negative, 1: neutral, 2: positive`。保留权重却重新指定输出标签，会让分类头学到的类别含义与当前评估所用的标签错位。因此，微调必须先纠正这种错位，之后才谈得上改善表现。
#
# 由此就能看清泄漏究竟发生在哪里。FinBERT 带来的并非拿来就能用的分类头，它的分类头起初甚至是错位的。真正的问题在于，它的编码器已经读过本笔记本即将用来测试它的句子。

# %%
transformers_logging.set_verbosity_error()

# %%
results = {name: fine_tune_model(name, spec, dataset) for name, spec in MODELS.items()}

# %% [markdown]
# <a id="the-comparison-with-the-contaminated-row-marked"></a>
#
# ## 比较结果，并标明受数据泄漏影响的行
#
# 要正确解读这张表，得看最后一列。如果某个检查点已用这个语料库训练过，对应行就不能算作留出集上的评估结果。把它和真正的留出集结果放在一起排名，比较的就是两种不同的测量结果。

# %%
summary_df = pl.DataFrame(
    [
        {
            "Model": r["model_name"],
            "Accuracy": f"{r['accuracy']:.1%}",
            "F1 (macro)": f"{r['f1']:.3f}",
            "Parameters": f"{r['num_params'] / 1e6:.1f}M",
            "Train Time": f"{r['train_time']:.0f}s",
            "Test split held out?": "no, checkpoint saw it" if r["saw_phrasebank"] else "yes",
        }
        for r in results.values()
    ]
)

summary_df

# %% [markdown]
# 两幅图都没有给模型排名。看左图时，注意相对于纵轴的整个取值范围，三个模型的得分差距有多小；还要记住，带星号模型的得分并非在留出集上测得。再对照右图：训练成本的差异远大于得分差异，这是这里对实际选择有意义的发现。右图所示耗时均在本次运行所用的设备上测得，设备信息已在上方输出。

# %%
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"])

ax = axes[0]
model_names = list(results.keys())
accuracies = [results[m]["accuracy"] for m in model_names]
f1_scores = [results[m]["f1"] for m in model_names]
bar_labels = [f"{m}*" if results[m]["saw_phrasebank"] else m for m in model_names]

x = np.arange(len(model_names))
width = 0.35

# 显示文字：准确率
ax.bar(x - width / 2, accuracies, width, label="Accuracy", color=COLORS["blue"])
ax.bar(x + width / 2, f1_scores, width, label="F1 (macro)", color=COLORS["amber"])

# 显示文字：得分
ax.set_ylabel("Score")
# 显示文字：各模型的测试集准确率与宏平均 F1
ax.set_title("Test accuracy and macro F1 by model")
ax.set_xticks(x)
ax.set_xticklabels(bar_labels, fontsize=7)
ax.set_ylim(0, 1.18)
ax.legend(fontsize=7, loc="upper right", framealpha=0.9)

ax = axes[1]
times = [results[m]["train_time"] for m in model_names]
bars = ax.bar(model_names, times, color=COLORS["slate"])
ax.set_ylabel("Seconds")
# 显示文字：各模型的微调实际耗时
ax.set_title("Fine-tuning wall-clock time by model")
ax.tick_params(axis="x", labelsize=7)

for bar in bars:
    height = bar.get_height()
    ax.annotate(
        f"{height:.0f}s",
        xy=(bar.get_x() + bar.get_width() / 2, height),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=7,
    )

# 显示文字：图分左右两幅。左图中每个模型对应两根柱，分别表示准确率和宏平均 F1，纵轴从零到一。六根柱都很高，高度也很接近。检查点已经见过测试语料库的模型用星号标出。右图中每个模型对应一根柱，表示以秒为单位的训练时间，柱上标有具体数值。三个模型的耗时差异远大于左图中的得分差异。
show_with_alt(
    fig,
    "Two panels. The left has a pair of bars per model, accuracy and macro F1, on an axis "
    "running from zero to one; all six bars are tall and close to the same height, and the "
    "model whose checkpoint had already seen the test corpus is marked with an asterisk. "
    "The right has one bar per model for training time in seconds, each labeled with its "
    "value, and the three differ from one another far more than the scores on the left do.",
)

# %% [markdown]
# 单看准确率，只能知道模型答对的比例，看不出它错在哪里。下方的混淆矩阵显示了各模型实际混淆的是哪两个类别，据此可以区分模型是对类别拿不准，还是已经把某一类完全归入其他类。值得留意的是，三幅图中计数较大的非对角线单元格是否出现在相同位置。这只是对本次三次运行的观察，不能当作对任务本身的测量结论。不同模型的错误彼此相关，可能是因为它们用的训练集有同样的局限，也可能是因为类别不均衡。要区分这些原因，需要阅读被误分类的句子及其标签，单看矩阵不够。

# %%
n_models = len(results)
# 设置 `squeeze=False`，使这个单元格不受实际运行的模型数量影响。`n_models` 从 `results` 中读取。如果省略上述设置，当字典中只有一个模型时，得到的就是单个 Axes 对象而非数组，下方的 zip 会引发 `'Axes' object is not iterable` 错误。
fig, axes = plt.subplots(1, n_models, figsize=FIGSIZE["triple_h_tall"], squeeze=False)

labels = ["negative", "neutral", "positive"]

for ax, (name, r) in zip(axes[0], results.items(), strict=True):
    cm = confusion_matrix(r["y_true"], r["y_pred"])
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        annot_kws={"size": 7},
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    # 各模型的得分已列在上表中，图标题里不再重复，以免重新运行后表中的数值已更新，图上却仍显示旧值。
    ax.set_title(name, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.tick_params(labelsize=7)

# 显示文字：各模型在测试集上的混淆矩阵
fig.suptitle("Test-set confusion matrices by model")
# 显示文字：三幅热力图并排显示，每个模型对应一幅。每幅图都是三行三列的计数矩阵，左侧纵轴表示真实类别，底部横轴表示预测类别。三幅图中，对角线单元格的计数都远大于任何非对角线单元格的计数。其中两幅图中，非对角线计数的最大值都出现在同一位置，即真实类别为中性、预测为正面。第三幅图中的非对角线计数没有哪一项格外突出。
show_with_alt(
    fig,
    "Three heatmaps side by side, one per model, each a three-by-three grid of counts with "
    "the true class down the side and the predicted class across the bottom. In all three the "
    "diagonal cells carry far larger counts than any cell off it. Two of the panels have "
    "their largest off-diagonal count in the same cell, true neutral predicted positive; the "
    "third has no cell that stands out from the other off-diagonal counts.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **测试已发布的检查点之前，先核查它用过哪些训练数据。** `ProsusAI/finbert` 在整个 Financial PhraseBank 上做过微调，所以从这个语料库中划出测试集，实际评估的就是它在已见句子上的表现。训练代码、评估指标和混淆矩阵都不会揭示这一点；信息写在模型卡里，核查的具体做法就是阅读模型卡。人们通常会优先选用领域专用检查点，这正是这个陷阱如此常见的原因。
# 2. **存在数据泄漏的比较，单看结果未必看得出来。** 受泄漏影响的那一行未必得分最高，所以只在结果表里找高得可疑的分数，发现不了泄漏。判断依据是检查点的训练数据来源。读者阅读和引用的是表格，因此必须在表中专列一栏标明来源，而不能只在笔记本末尾加一句提醒。
# 3. **跨笔记本比较微调前后的表现，必须使用同一个检查点。**
#    `03_sentiment_evolution` 评估的是用分析师报告训练的 `yiyanghkust/finbert-tone`。将其得分与本笔记本中 `ProsusAI/finbert` 的得分对照，比较的是两个不同的模型，并非同一个模型微调前后的表现。
# 4. **在类别不均衡的语料库上，准确率容易突出模型在多数类上的表现。** 宏平均 F1 对三个类别赋予相同权重，混淆矩阵则显示模型实际混淆的是哪两个类别。三者要结合起来看；单个数值无法区分模型是拿不准类别，还是已经完全不再预测某一类。
# 5. **在这个任务上，微调成本的差距与效果的差距并不相称。** 选择检查点前，先把各模型训练耗时的差距与得分的差距作个对照。对于这种规模的任务，选择哪个检查点更像是工程决策，而非建模决策。
# 6. **混淆矩阵能指出模型错在哪里，却不能解释原因。** 它能定位哪两个类别之间出现了误判，却无法给出归因；即使两个模型都混淆同一对类别，也是如此。这两个类别究竟确实难以区分，还是训练集中相关样本不足，抑或标注不一致，都要通过阅读具体样本来判断。
#
# <a id="the-scope-these-numbers-have"></a>
#
# ### 这些数值的适用范围
#
# 这些结果来自同一个语料库，在一个随机种子下做了一次分层划分。模型迁移到其他来源文本上的表现，在 `06_finbert_cross_dataset` 中评估；这些结果是否包含可用于交易的信号，则在 `07_news_return_signals` 和 `09_filing_text_signals` 中检验。仅做一次划分、用几百个句子测试时，两个模型之间一两个百分点的差距，仍在更换随机种子就可能产生的波动范围内。

# %%
for r in results.values():
    held_out = "held-out" if not r["saw_phrasebank"] else "NOT held out, checkpoint saw this corpus"
    # 显示文字：`{r['model_name']}`：准确率 `{r['accuracy']:.1%}`，宏平均 F1 `{r['f1']:.3f}`（`{held_out}`）
    print(f"{r['model_name']}: accuracy {r['accuracy']:.1%}, macro F1 {r['f1']:.3f} ({held_out})")
    # 显示文字：`{r['num_params'] / 1000000.0:.1f}`M 个参数，微调耗时 `{r['train_time']:.0f}`s
    print(f"  {r['num_params'] / 1e6:.1f}M parameters, {r['train_time']:.0f}s to fine-tune")
