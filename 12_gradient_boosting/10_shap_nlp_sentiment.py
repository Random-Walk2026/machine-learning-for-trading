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
# <a id="interpreting-financial-nlp-models-with-shap"></a>
#
# # 用 SHAP 解释金融自然语言处理模型
#
# **第 12 章：表格数据的高级模型**
# **第 12.5 节：用 SHAP 解释模型**
#
# <a id="purpose"></a>
#
# ## 本笔记本的用途
#
# 这里将 SHAP 从表格数据模型扩展到预训练金融语言模型。我们将检查各个词元的归因能否解释 FinBERT 为什么作出某种情感判断，并观察上下文怎样改变同一词元的贡献。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
#
# - 用词元级 SHAP 值解释 Transformer 输出的情感类别概率；
# - 区分一个词元对特定预测的贡献和这个词元单独使用时表达的情感；
# - 通过有控制地修改文本来检验对上下文的解释；
# - 说明在模型验证中，归因结果能支持哪些判断，又有哪些问题无法靠归因回答。
#
# **预备知识**：第 12.5 节对 SHAP 的介绍，以及第 10 章的金融文本特征。本笔记本首次运行时会下载指定版本的 FinBERT-tone 检查点。支持 CUDA 的 PyTorch 环境速度更快，CPU 上也可以运行同一套推断代码。

# %%
# 中文说明
# 用 SHAP 解释 FinBERT，把金融文本情感预测归因到各个词元。
"""Apply SHAP to FinBERT for token-level financial sentiment attribution."""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

import torch  # isort:skip  # Import before SHAP to initialize the CUDA runtime first.
import shap
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt, zero_line

# %% tags=["parameters"]
MAX_SENTENCES = 0  # 设为 0 表示使用全部教学样本
SEED = 42

# %%
set_global_seeds(SEED)

MODEL_NAME = "yiyanghkust/finbert-tone"
MODEL_REVISION = "4921590d3c0c3832c0efea24c8381ce0bda7844b"
LABEL_ORDER = ("Negative", "Neutral", "Positive")
TORCH_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 显示文字：推断设备：`{('CUDA GPU' if TORCH_DEVICE.type == 'cuda' else 'CPU')}`
print(f"Inference device: {'CUDA GPU' if TORCH_DEVICE.type == 'cuda' else 'CPU'}")
# 显示文字：FinBERT 版本：`{MODEL_REVISION[:12]}`
print(f"FinBERT revision: {MODEL_REVISION[:12]}")

# %% [markdown]
# <a id="load-a-pinned-finbert-checkpoint"></a>
#
# ## 加载指定版本的 FinBERT 检查点
#
# FinBERT-tone 已针对金融文本的三分类情感判断进行过微调。固定模型版本，才能确保复现时拿到相同的权重和分词器。先校验检查点原有的类别索引，再统一将输出重新排列成面向读者的顺序：负面（Negative）、中性（Neutral）、正面（Positive）。

# %%
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    revision=MODEL_REVISION,
).to(TORCH_DEVICE)
model.eval()

model_labels = tuple(model.config.id2label[index] for index in range(model.config.num_labels))
if set(model_labels) != set(LABEL_ORDER):
    raise ValueError(f"Unexpected FinBERT labels: {model_labels}")

# %% [markdown]
# FinBERT 与 SHAP 之间的类别顺序只在这层概率封装中转换。它分批执行推断，对模型原始 logits 应用 softmax，再依据检查点的标签元数据重新排列各列。这样就无须对每个模型索引所代表的类别作出假设。


# %%
def predict_proba(texts):
    # 中文说明
    # 按 LABEL_ORDER 指定的顺序返回 FinBERT 的类别概率，供 SHAP 使用。
    """Return FinBERT probabilities in LABEL_ORDER for SHAP."""
    text_batch = [str(text) for text in texts]
    encoded = tokenizer(text_batch, padding=True, return_tensors="pt").to(TORCH_DEVICE)
    with torch.inference_mode():
        native_probabilities = torch.softmax(model(**encoded).logits, dim=-1).cpu().numpy()
    display_indices = [model_labels.index(label) for label in LABEL_ORDER]
    return native_probabilities[:, display_indices]


# %% [markdown]
# 在做归因之前，先用五个短句观察模型会给出什么判断。这五句是为教学编写的例子，没有构成带有真实标签的评估样本。因此，置信度只描述模型对各例判断的把握程度，不能用来衡量样本外准确率。

# %%
test_sentences = [
    "Revenue growth exceeded analyst expectations.",
    "The company announced significant layoffs.",
    "Net loss narrowed from the prior year.",
    "Guidance was raised for the fiscal year.",
    "Management expressed concerns about margin pressure.",
]

test_probabilities = predict_proba(test_sentences)
winner_indices = test_probabilities.argmax(axis=1)

prediction_summary = pl.DataFrame(
    {
        "text": test_sentences,
        "prediction": [LABEL_ORDER[index] for index in winner_indices],
        "confidence": test_probabilities.max(axis=1),
    }
)
prediction_summary

# %% [markdown]
# <a id="explain-individual-predictions"></a>
#
# ## 解释单次预测
#
# 文本遮蔽器隐藏若干组词元并调用概率函数，从而构造不同的特征联盟。这里要解释的输出是概率，所以每个 SHAP 值表示相对于解释器基线的概率增减量。正值推高指定类别的概率，负值则拉低它。

# %%
# 分区解释器的 tqdm 进度条会写入 stderr，因此每次调用都传入 silent=True。
explainer = shap.Explainer(
    predict_proba,
    tokenizer,
    output_names=list(LABEL_ORDER),
    algorithm="partition",
)

explain_sentences = [
    "Net loss narrowed significantly from the prior year.",
    "Revenue growth slowed amid weakening demand.",
    "The company raised its full-year guidance.",
]

explain_probabilities = predict_proba(explain_sentences)
explain_winners = explain_probabilities.argmax(axis=1)
shap_values = explainer(explain_sentences, silent=True)

# %% [markdown]
# 每个子图按贡献的绝对值给词元排序，所考察的是该句被预测为相应类别的概率。颜色表示方向：绿色推高预测类别的概率，红色则将其拉低。

# %%
fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

panel_rows = []
max_abs_contribution = 0.0
for sentence_index, (sentence, class_index) in enumerate(
    zip(explain_sentences, explain_winners, strict=True)
):
    tokens = shap_values[sentence_index].data
    values = shap_values[sentence_index, :, class_index].values
    contributions = [
        (str(token).strip(), float(value))
        for token, value in zip(tokens, values, strict=True)
        if str(token).strip() and str(token).strip() not in {"[CLS]", "[SEP]", "[PAD]"}
    ]
    strongest = sorted(contributions, key=lambda item: abs(item[1]), reverse=True)[:6]
    max_abs_contribution = max(max_abs_contribution, *(abs(value) for _, value in strongest))
    predicted = LABEL_ORDER[class_index]
    panel_rows.append((sentence, predicted, strongest))

for ax, (_, predicted, strongest) in zip(axes, panel_rows, strict=True):
    tokens = [token for token, _ in strongest]
    contributions = [value for _, value in strongest]
    colors = [COLORS["positive"] if value >= 0 else COLORS["negative"] for value in contributions]

    ax.barh(tokens, contributions, color=colors)
    ax.invert_yaxis()
    ax.set_xlim(-1.05 * max_abs_contribution, 1.05 * max_abs_contribution)
    ax.set_title(f"Predicted: {predicted}", loc="left")
    zero_line(ax, axis="x")

axes[1].set_ylabel("Token")
# 显示文字：SHAP 对预测类别概率的贡献
axes[-1].set_xlabel("SHAP contribution to predicted-class probability")
# 显示文字：FinBERT 每个判断背后的词元贡献
fig.suptitle("Token contributions behind each FinBERT decision", x=0.06, ha="left")
# 显示文字：每句话对应一幅水平条形图，显示对该句预测类别贡献最大的词元。图中以零为基准线，颜色区分 SHAP 贡献的正负。
show_with_alt(
    fig,
    "One horizontal bar chart per sentence, each showing the tokens with the largest "
    "SHAP contributions to that sentence's predicted class, coloured by sign against a "
    "line at zero.",
)

# %% [markdown]
# <a id="controlled-context-test-narrowed-versus-widened"></a>
#
# ## 控制上下文的检验：将“收窄”换成“扩大”
#
# 一个词元的 SHAP 值由完整输入决定，不能脱离上下文赋予这个词元一个固定的值。为了检验这一区别，保持句式不变，只把 *narrowed*（收窄）替换成 *widened*（扩大）。再看预测和正面类别的归因如何变化，以这种有针对性的反例检验对上下文的解释。即使一个局部解释看起来合理，模型对稍作改动的输入也可能给出不合常理的判断。

# %%
context_sentences = [
    "Net loss narrowed significantly from the prior year.",
    "Net loss widened significantly from the prior year.",
]
context_probabilities = predict_proba(context_sentences)
context_shap = explainer(context_sentences, silent=True)
positive_index = LABEL_ORDER.index("Positive")

context_summary = pl.DataFrame(
    {
        "wording": ["narrowed", "widened"],
        "prediction": [LABEL_ORDER[index] for index in context_probabilities.argmax(axis=1)],
        "positive_probability": context_probabilities[:, positive_index],
    }
)
context_summary

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)

context_panels = []
context_limit = 0.0
for sentence_index, wording in enumerate(("narrowed", "widened")):
    tokens = context_shap[sentence_index].data
    values = context_shap[sentence_index, :, positive_index].values
    contributions = [
        (str(token).strip(), float(value))
        for token, value in zip(tokens, values, strict=True)
        if str(token).strip() and str(token).strip() not in {"[CLS]", "[SEP]", "[PAD]"}
    ]
    strongest = sorted(contributions, key=lambda item: abs(item[1]), reverse=True)[:7]
    context_limit = max(context_limit, *(abs(value) for _, value in strongest))
    context_panels.append((wording, strongest))

for ax, (wording, strongest) in zip(axes, context_panels, strict=True):
    tokens = [token for token, _ in strongest]
    contributions = [value for _, value in strongest]
    colors = [COLORS["positive"] if value >= 0 else COLORS["negative"] for value in contributions]

    ax.barh(tokens, contributions, color=colors)
    ax.invert_yaxis()
    ax.set_xlim(-1.05 * context_limit, 1.05 * context_limit)
    ax.set_title(wording.capitalize(), loc="left")
    zero_line(ax, axis="x")

fig.supylabel("Token")
# 显示文字：SHAP 对正面类别概率的贡献
fig.supxlabel("SHAP contribution to Positive probability")
# 显示文字：仅更换一个词后，各词元的贡献
fig.suptitle("Token contributions with one word changed", x=0.06, ha="left")
# 显示文字：两幅水平条形图分别对应同一句式的两种用词，展示各词元对正面类别的 SHAP 贡献。图中以零为基准线，颜色区分贡献的正负。
show_with_alt(
    fig,
    "Two horizontal bar charts of token SHAP contributions to the Positive class, one "
    "per wording of the same sentence template, coloured by sign against a line at zero.",
)

# %% [markdown]
# <a id="aggregate-a-small-teaching-sample"></a>
#
# ## 汇总一小组教学样本
#
# 将词元对正面类别的贡献保留正负号后累加，可以发现反复出现的模式。不过，下面这十个句子是为教学专门编写的，样本太小，筛选痕迹也太重，无法从中概括整个金融领域的词汇规律。因此，图表只能用于诊断这组教学样本。同一词元在语料中每出现一次，其贡献便计入总和一次。

# %%
teaching_sentences = [
    "Revenue exceeded expectations.",
    "Profit margins improved significantly.",
    "The company beat analyst estimates.",
    "Earnings per share increased.",
    "Growth accelerated in Q4.",
    "Sales declined sharply.",
    "Losses mounted during the quarter.",
    "Margins contracted due to costs.",
    "Revenue missed forecasts.",
    "Guidance was lowered.",
]
if MAX_SENTENCES > 0:
    teaching_sentences = teaching_sentences[:MAX_SENTENCES]

teaching_shap = explainer(teaching_sentences, silent=True)

token_totals: dict[str, float] = {}
for sentence_index in range(len(teaching_sentences)):
    tokens = teaching_shap[sentence_index].data
    values = teaching_shap[sentence_index, :, positive_index].values
    for token, value in zip(tokens, values, strict=True):
        normalized = str(token).strip().lower()
        if not normalized or normalized in {"[cls]", "[sep]", "[pad]"}:
            continue
        token_totals[normalized] = token_totals.get(normalized, 0.0) + float(value)

top_positive = sorted(
    ((token, value) for token, value in token_totals.items() if value > 0),
    key=lambda item: item[1],
    reverse=True,
)[:6]
top_negative = sorted(
    ((token, value) for token, value in token_totals.items() if value < 0),
    key=lambda item: item[1],
)[:6]
ranked_tokens = sorted(
    ((token, value) for token, value in top_negative + top_positive if abs(value) >= 0.01),
    key=lambda item: item[1],
)

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])

tokens = [token for token, _ in ranked_tokens]
contributions = [value for _, value in ranked_tokens]
colors = [COLORS["positive"] if value >= 0 else COLORS["negative"] for value in contributions]

ax.barh(tokens, contributions, color=colors)
zero_line(ax, axis="x")
# 显示文字：各词元对正面类别概率的 SHAP 贡献之和
ax.set_xlabel("Summed SHAP contribution to Positive probability")
ax.set_ylabel("Token")
# 显示文字：词元对正面类别的累计贡献
# 显示文字：在这组自编教学句子中保留正负号计算的合计值
add_message_title(
    ax,
    "Summed token contribution to the Positive class",
    subtitle="Signed totals across the constructed teaching sentences",
)
# 显示文字：水平条形表示每个词元在样本中对正面类别的 SHAP 贡献之和。图中以零为基准线，颜色区分累计贡献的正负。
show_with_alt(
    fig,
    "Horizontal bars of each token's summed SHAP contribution to the Positive class "
    "across the sample, coloured by sign against a line at zero.",
)

# %% [markdown]
# <a id="what-attribution-can-support"></a>
#
# ## 归因结果可以支持哪些判断
#
# - **模型验证**：词元归因可以揭示模型对不合理的人为痕迹或某些值得进一步检验的措辞的依赖。它无法证明训练数据没有泄漏。
# - **调试**：有控制地修改文本，可以找出不稳健或违反直觉的模型判断，但所得解释仍只适用于特定的模型、遮蔽器和输入。
# - **研究假设**：在有代表性的语料中反复出现的归因模式，可以成为提出候选信号的依据。这些模式反映的是预测关联，不代表因果效应，单凭它们也不能作为存在阿尔法的证据。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. 对表格特征和文本词元，SHAP 采用相同的特征联盟逻辑。借此可将 FinBERT 的类别概率分解到各个词元。
# 2. 将 narrowed（收窄）替换为 widened（扩大）的实验说明，归因也需要针对性的反例检验：局部解释看似合理，模型对略有变化的输入却可能给出违反直觉的预测。
# 3. 词元分数的汇总结果依赖所抽取的文档。这组自编样本演示了工作流程，无法据此建立一套稳定的金融领域词汇表。
# 4. 归因是诊断手段。在策略中使用文本预测前，还须分别检查数据泄漏、使用有代表性的样本验证模型，并检验信号的经济意义。
#
# 以上示例完成了**第 12.5 节**对词元归因的扩展。接下来的 `11_conformal_gbm` 为梯度提升预测加入经过校准的不确定性区间。
