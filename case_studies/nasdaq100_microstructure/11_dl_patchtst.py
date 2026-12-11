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
# <a id="patchtst---nasdaq-100-microstructure"></a>
#
# # PatchTST - NASDAQ-100 市场微观结构
#
# PatchTST 将窗口切成一连串短片段，称为分块，并将每个分块视为序列中的一个元素。注意力机制让每个分块都能直接为其他每个分块赋予权重，因此模型可以将窗口中的两段联系起来，无需让信息经过中间所有元素。
#
# 分块使这种计算的成本变得可控。注意力的计算成本随参与比较的元素数量的平方增长，因此，对 60 个单独的观测值计算注意力，远比对覆盖同一窗口的少数几个分块计算注意力昂贵。分块也让每个元素比单个观测值包含更多信息。当任意一分钟的观测主要是噪声时，这一点尤其重要。
#
# 标签以一分钟为步长，向前看 15 分钟，因此相邻窗口高度重叠，相邻数据行远非相互独立。这决定了下文如何构建窗口、在哪里划分各折，以及从训练集中抽取多少样本。
#
# **学习目标**：
# - 只需声明一个请求，即可在面板数据上拟合基于注意力的序列模型，无需在本笔记本中手动组装各折和窗口
# - 解读学习曲线随训练轮次的变化，说明它反映了怎样的模型容量与噪声特征
# - 在使用任何预测结果之前，检查拟合后的模型是否已为所有指定的折生成预测
#
# **本书参考章节**：第 13 章
#
# **先修内容**：[`05_evaluation`](05_evaluation.ipynb)
#
# **写入内容**：每个标签对应一次训练运行，每个标签与检查点的组合对应一个完整的验证预测集。结果写入 `run_log/registry.db` 以及 `run_log/training/` 和 `run_log/predictions/` 目录，归入一个仅由本笔记本发布的候选总体。[`13_model_analysis`](13_model_analysis.ipynb) 将该总体与其他模型族的总体一并读入。**本笔记本不做筛选**：由 [`14_backtest`](14_backtest.ipynb) 根据验证期回测的夏普比率进行筛选。

# %%
# 中文说明
# 在各个前向滚动验证折上，拟合已声明的 NASDAQ-100 市场微观结构 PatchTST 候选总体。
"""Fit the declared NASDAQ-100 microstructure PatchTST population on the walk-forward folds."""

import plotly.graph_objects as go
import polars as pl

from case_studies.research import (
    declared_labels,
    load_model_configs,
    model_requests,
    open_study,
    resolved_model_plan,
    run_model_population,
)
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_REDUCTIONS: dict = {}
CONFIG_NAMES: list[str] = []
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = ""
DEVICE: str = ""

# %%
study = open_study(
    "nasdaq100_microstructure",
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="11_dl_patchtst",
)

# %% [markdown]
# <a id="1-which-labels-and-which-model"></a>
#
# ## 1. 使用哪些标签和哪个模型
#
# 这里使用训练菜单中声明了 `deep_learning` 的所有标签，并在同一次运行中针对每个标签拟合模型。这样，该候选总体就可以与线性模型和梯度提升模型的候选总体比较：模型族不同，预测目标相同。`fwd_ret_15m` 是决策分钟之后十五分钟的收益率，策略章节也按这一期限交易。`fwd_ret_5m` 和 `fwd_ret_60m` 的构造方式相同，只是期限分别更短和更长。
#
# 这里有意排除了分类标签 `fwd_dir_15m`。序列运行器会直接拒绝非回归标签，`case_studies/utils/deep_learning.py` 中的提示是“序列运行器目前仅支持回归标签”，因此该标签只声明了 `linear` 和 `gbm`。

# %%
declared_labels(study, "deep_learning")

# %% [markdown]
# `patchtst` 是本笔记本负责的架构，属于已声明的模型族。菜单声明了四种架构，每种架构各有一本笔记本，因为它们对窗口中哪些结构重要有不同的假设。四者均按同一份菜单解析，使用相同的折和窗口，因此结果之间的差异反映的是架构差异。
#
# `lookback` 指定每个窗口纳入多少个此前的一分钟观测值。取值为 60 时，模型可以看到过去一小时的数据。四种架构的取值相同，因此评估样本也相同。`n_epochs` 和 `checkpoint_interval` 随架构一起声明，而不在这里传入，因为两者共同决定每种配置应生成多少个预测集：训练 100 轮，每 5 轮保存一次，就会生成 20 个预测集。如果某次运行悄然减少了训练轮数，就会以相同名称发布一个不同的候选总体。

# %%
SEQUENCE_CONFIG = "patchtst"
declared = load_model_configs(study, "deep_learning", config_names=[SEQUENCE_CONFIG])
configs = load_model_configs(
    study,
    "deep_learning",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or [SEQUENCE_CONFIG],
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 可在本笔记本负责的范围内进一步缩小运行范围。范围缩小后，运行所声明的成员集合就与已发布候选总体的成员集合不同。候选总体一经写入便不可更改，因此这类运行必须以自己的名称发布。
#
# 同一单元格还会检查设备，因为设备是训练标识的一部分：同一网络在 GPU 和 CPU 上训练时，累加求和的顺序不同，最终得到的权重也不同。请求指定 GPU 时，运行器会拒绝改用 CPU，以免用已发布的名称发布另一个模型。因此，在没有 NVIDIA 显卡的机器上，本笔记本会在下一个单元格停止。若要在这台机器上拟合同一组网格配置，请设置 `DEVICE="cpu"` 并传入 `POPULATION_NAME`。

# %%
PUBLISHED_DEVICE = "gpu"
device = DEVICE or PUBLISHED_DEVICE
# 显示文字：训练设备：`{device}`
print(f"training device: {device}")

narrows = set(zip(configs["label"], configs["config_name"], strict=True)) != set(
    zip(declared["label"], declared["config_name"], strict=True)
)
if (narrows or device != PUBLISHED_DEVICE) and not POPULATION_NAME:
    raise ValueError(
        f"this run declares {configs.height} label-configuration pairs on device {device!r}, "
        f"which is not this notebook's declared slice on {PUBLISHED_DEVICE!r}, so it cannot "
        f"publish the {SEQUENCE_CONFIG} population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明与数据对应起来
#
# 菜单条目指定要拟合哪个网络，却没有说明当前有哪些特征列、前向滚动验证的各折在哪里划分，或哪些股票与分钟的组合同时具有特征行和标签。对于序列模型，还需要知道这些组合中有哪些具备此前的六十个观测值。**解析**请求时会查明这些信息，但不会拟合模型，因此可以在训练开始前查看计划。
#
# 计划中有三项需要检查。
#
# - **`eligible_rows` 应小于线性模型族和梯度提升模型族针对同一标签报告的行数。** 每次预测都需要一个完整且无缺口的历史窗口，因此，被排除的可能是历史太短、尚未积累一个完整窗口的股票，也可能是窗口跨越交易时段边界的那段数据。因此，比较序列模型与表格模型的结果，实际上是在比较不同样本上的测量值，[`13_model_analysis`](13_model_analysis.ipynb) 必须考虑这一点。
# - **各处的 `folds` 都应相同**，且与 `05_evaluation` 确定的前向滚动划分一致。
# - **`validation_start` 和 `validation_end` 应界定开发样本的起止范围。** 末尾的留出集不得出现在其中，只在案例研究结束时评估一次。
#
# **训练窗口的间距由配置显式声明，不由执行层级决定。** 面板中的每一行都可以作为一个窗口的起点。由于面板由分钟线构成，如果每行都取一个窗口，一折就会生成约四百万个几乎相同的重叠序列：相邻窗口的 60 个观测值中有 59 个相同。`config/setup.yaml` 中的 `modeling.dl.train_sequence_stride_horizons` 指定了间距：每隔一个标签期限取一个窗口，使同一股票相邻窗口的标签覆盖互不重叠的区间。[`02_labels`](02_labels.ipynb) 在 t 时刻的 K 线收盘时做出决策，按下一根 K 线的成交量加权平均价（VWAP）入场，并从成交时起持有一个标签期限。因此，相隔 H 个观测值的两次决策对应的收益区间首尾相接，没有共用的 K 线：前一笔交易的出场点正是下一笔的入场点。间距以标签期限而非窗口数声明，因为不同标签的期限不同：`fwd_ret_5m` 的步长为 5 个观测值，`fwd_ret_15m` 为 15 个，`fwd_ret_60m` 为 60 个，恰好分别与各自的标签期限一致。如果统一指定一个窗口数，就只能适用于其中一个标签。间距计入训练标识；**由此产生的窗口数在运行时推导**，依据是每一折符合条件的行，而非预先声明的数量，结果会在下方打印。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    overrides={"device": device},
    preview_reductions=PREVIEW_REDUCTIONS,
)
resolved = tuple(request.resolve() for request in requests)

plan = resolved_model_plan(resolved)
plan.select(
    "label",
    "config_name",
    "feature_count",
    "eligible_rows",
    "folds",
    "checkpoints",
    "validation_start",
    "validation_end",
)

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合候选总体
#
# `run_model_population` 会对每个已解析的请求执行拟合。对于每个请求，它逐折执行以下操作：
#
# 1. 取出该折训练时段内的行，将其切成相互重叠的窗口，窗口数量不超过声明的上限。每个窗口包含同一只股票的六十个一分钟观测值，并在要预测的那一分钟之前结束。
# 2. 用训练行对每一列进行标准化，并将同一组标准化参数原样应用于验证行，确保验证窗口内测得的任何信息都不会参与拟合。
# 3. 按声明的轮数训练，在每个检查点将权重写入磁盘。
# 4. 用每组已保存的权重分别对该折的验证行生成预测。
#
# **每个窗口只包含一只股票，且只读取在待预测的那一分钟已经可以观测到的信息。** 切换股票或切换折时都会重置隐藏状态。窗口中只有当时已经可用的特征值，绝不包含预测区间的标签，因此不会越过各折通过样本清除设置的隔离边界。
#
# 正是第 4 步让一次训练运行能够产生二十组结果。对于每个检查点，各折的预测会拼接成一条覆盖整个验证期的序列，并注册为一个具有独立标识的预测集。
#
# **这次调用发布的是一个候选总体**：它是一份有名称且不可更改的清单，在首次拟合之前就列明将要生成的预测集。运行结束时，每个成员都必须存在且完整。因此，任何一项配置抛出异常都会导致整个调用失败，以免发布缺少一个成员的总体。所有已完成的结果都会保留在注册表中，重新运行时只训练缺失的部分。
#
# `SUPERSEDES_POPULATION` 指定本次运行将替代的候选总体的哈希值。任何会改变训练标识的改动，无论是调整训练轮次安排、回看长度、序列数量上限或设备，还是修改菜单，都会在同一名称下产生不同的候选总体。如果没有指明要替代哪份快照，注册表就会拒绝写入。这项检查在首次拟合之前就会拒绝请求，因此忘记指定快照只会损失几秒钟，而不会浪费整次运行。

# %%
population_name = POPULATION_NAME or "nasdaq100_microstructure-patchtst-validation-v1"
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=SUPERSEDES_POPULATION or None,
)

reused = sum(1 for item in execution.diagnostics if item.get("reused"))
# 显示文字：共 `{len(execution.runs)}` 个配置：训练了 `{len(execution.runs) - reused}` 个，从已有结果中读取了 `{reused}` 个
print(
    f"{len(execution.runs)} configurations: {len(execution.runs) - reused} trained, {reused} read"
)
# 显示文字：候选总体 `{population.name}`：`{len(population.members)}` 个预测集
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，`reused` 不为零。每个标识都会根据输入重新推导，注册表中已经有匹配的记录和保存的权重，因此运行器直接返回已存储的结果，无需重新训练。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 训练结果
#
# 学习曲线展示每个检查点在验证行上的信息系数，即预测值与实际收益率之间的秩相关系数。解读时比较的是同一次拟合的不同检查点，而非不同配置，因此曲线反映的是增加训练轮数对这个模型的影响，不能据此推断换用另一个模型会有什么表现。
#
# 这张图着重展示信息系数在各检查点之间如何变化，而非它达到的具体水平。[`13_model_analysis`](13_model_analysis.ipynb) 会在相同的数据行上比较四种架构。

# %% tags=["results"]
# 只检查本候选总体的成员。`catalog_rows` 是整个研究的预测表，如果不先筛选就检查行数，就会拿本次运行与注册表中所有序列模型的记录比较，导致检查因与本次运行无关的原因通过或失败。
catalog = execution.catalog_rows.filter(
    pl.col("prediction_hash").is_in(list(population.members))
).sort("label", "checkpoint_value")
if catalog.height != len(population.members) or catalog.filter(~pl.col("complete")).height:
    raise RuntimeError(
        f"the {SEQUENCE_CONFIG} population declares {len(population.members)} members and the "
        f"registry holds {catalog.height} complete ones"
    )
catalog.select("label", "config_name", "checkpoint_value", "ic_mean", "complete")

# %%
fig = go.Figure()
for _label in catalog["label"].unique().sort().to_list():
    _rows = catalog.filter(pl.col("label") == _label).sort("checkpoint_value")
    fig.add_scatter(
        x=_rows["checkpoint_value"].to_list(),
        y=_rows["ic_mean"].to_list(),
        mode="lines+markers",
        name=_label,
    )
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["recede"])
# 显示文字：各检查点的验证集信息系数 - `{SEQUENCE_CONFIG}`
# 显示文字：训练轮次
# 显示文字：信息系数
fig.update_layout(
    title=f"Validation IC by checkpoint - {SEQUENCE_CONFIG}",
    xaxis_title="training epoch",
    yaxis_title="information coefficient",
)
# 显示文字：验证集信息系数随训练轮次的变化，每条曲线对应一个标签，虚线表示零值。
show_plotly_with_alt(
    fig,
    "Validation information coefficient against training epoch, one line per label, with a "
    "dashed line at zero.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **检查点是配置的一部分，并非拟合过程中的细节。** 在一次拟合的二十个时间点评分，会产生二十个候选项。如果保留本页得分最高的一项，就用错了筛选统计量：下方曲线展示的是信息系数，而 [`14_backtest`](14_backtest.ipynb) 根据验证期回测的夏普比率，从这里发布的候选总体中进行筛选。
#
# 2. **训练窗口的间距是模型的一部分。** 在分钟级面板数据中，间距决定了实际用于拟合的样本，因此 `config/setup.yaml` 将其声明为每隔一个标签期限取一个窗口，并将其计入训练标识，无需在调用时传入。
#
# 3. **序列模型族的评估行数少于表格模型族。** 每次预测都需要一个完整的历史窗口，因此两类模型的评估样本不同，比较时必须说明这一点。
#
# **已知局限。** 窗口长度固定为六十个观测值，因此无论架构能表示怎样的结构，模型能看到的数据都仅限于过去一小时。窗口间距是一项建模选择，并非计算预算：每隔一个标签期限取一个窗口，是为了避免两个训练样本重复包含同一段收益。因此，每折产生的窗口数取决于该折有多少行符合条件；即使声明不变，面板规模变化也会改变窗口数。
