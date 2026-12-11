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
# <a id="lstm---nasdaq-100-microstructure"></a>
#
# # LSTM - NASDAQ-100 市场微观结构
#
# 长短期记忆网络逐个读取窗口内的观测值，把不断更新的信息摘要传到下一步。每一步，它都决定保留多少已有信息、纳入多少新观测中的信息。这些决策由网络学习得出，并非预先固定。因此，窗口早期出现的信息如果后来证明重要，模型就能保留它，否则就将其舍弃。
#
# 这与先把窗口展平、再通过单个线性层进行映射的模型有实质区别：同一个特征的权重会随前面的观测而变化。对于这一预测期限下的订单流特征，这种区别是否*有用*，要通过拟合来回答。
#
# 标签在每分钟一个观测点的时间网格上向前看 15 分钟，因此连续窗口高度重叠，相邻行远非相互独立。这决定了下文的各项安排：如何构造窗口、在哪里划分各折，以及从训练集中抽取多少样本。
#
# **学习目标**:
# - 通过声明一个请求，在面板数据上拟合循环序列模型，无需在笔记本中手动组装各折和窗口
# - 解读学习曲线随训练轮次的变化，说明它反映了怎样的模型容量和噪声情况
# - 在使用任何预测前，检查拟合后的模型是否已为指定的每一折生成预测
#
# **对应章节**: 第 13 章
#
# **先修内容**: [`05_evaluation`](05_evaluation.ipynb)
#
# **写入内容**: 每个标签对应一次训练运行，每个标签与检查点的组合对应一个完整的验证预测集。结果写入 `run_log/registry.db` 以及 `run_log/training/` 和 `run_log/predictions/` 目录下，统一归入由本笔记本单独发布的预测集总体。[`13_model_analysis`](13_model_analysis.ipynb) 将这个总体与其他模型族的总体一并读入。**本笔记本不做任何筛选**：模型选择在 [`14_backtest`](14_backtest.ipynb) 中进行，依据是验证期回测的夏普比率。

# %%
# 中文说明
# 在各个前向滚动折上拟合已声明的 NASDAQ-100 市场微观结构 LSTM 总体。
"""Fit the declared NASDAQ-100 microstructure LSTM population on the walk-forward folds."""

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
    entry_point="09_dl_lstm",
)

# %% [markdown]
# <a id="1-which-labels-and-which-model"></a>
#
# ## 1. 使用哪些标签和哪个模型
#
# 这里使用训练菜单中声明了 `deep_learning` 的所有标签。在一次运行中对所有这些标签进行拟合，所得总体便可与线性模型和梯度提升模型的总体比较：模型族不同，预测目标相同。`fwd_ret_15m` 是决策分钟结束后十五分钟内的收益率，策略章节采用的也是这一持有期限。`fwd_ret_5m` 和 `fwd_ret_60m` 的构造方式相同，只是期限分别更短和更长。
#
# 这里有意排除了分类标签 `fwd_dir_15m`。序列运行器会直接拒绝非回归标签，`case_studies/utils/deep_learning.py` 中的提示是“序列运行器目前仅支持回归标签”。因此，该标签只声明了 `linear` 和 `gbm`。

# %%
declared_labels(study, "deep_learning")

# %% [markdown]
# `lstm_h64` 是已声明模型族中由本笔记本负责的配置。菜单声明了四种架构，每种架构各有一本笔记本，因为它们对窗口中哪些结构重要有着不同的假设。四种架构都按同一份菜单解析，使用相同的折和窗口，因此结果上的差异体现的是架构间的差异。
#
# `lookback` 指定每个窗口纳入多少个过去的一分钟观测值。取值为 60 时，模型可以看到过去一小时的数据。四种架构的这一参数相同，所以评估样本也相同。`n_epochs` 和 `checkpoint_interval` 随架构一同声明，而不在此处传入，因为两者共同决定每个配置应生成多少个预测集：训练 100 轮，每 5 轮保存一次，就有 20 个预测集。如果某次运行悄然缩减训练轮数，就会以同一名称发布不同的总体。

# %%
SEQUENCE_CONFIG = "lstm_h64"
declared = load_model_configs(study, "deep_learning", config_names=[SEQUENCE_CONFIG])
configs = load_model_configs(
    study,
    "deep_learning",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or [SEQUENCE_CONFIG],
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 可以在本笔记本负责的配置范围内进一步缩小运行范围。缩小范围后，运行所声明的成员集合就与已发布总体的成员集合不同。总体一经写入便不可更改，因此这样的运行必须用自己的名称发布。
#
# 同一单元格还会检查设备，因为设备也是训练标识的一部分：同一网络在 GPU 和 CPU 上训练时，求和的累加顺序不同，最终得到的权重也不同。为避免以已发布的名称发布另一个模型，当请求指定 GPU 时，运行器会拒绝用 CPU 替代。因此，在没有 NVIDIA 显卡的机器上，本笔记本会在下一个单元格停止。设置 `DEVICE="cpu"` 并传入 `POPULATION_NAME`，即可在该机器上拟合同一组参数组合。

# %%
PUBLISHED_DEVICE = "gpu"
device = DEVICE or PUBLISHED_DEVICE
# 显示文字：训练设备: `{device}`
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
# ## 2. 将声明与数据关联起来
#
# 菜单条目只说明要拟合哪个网络。它并不说明当前有哪些特征列、各个前向滚动折在哪里划分、哪些“股票代码–分钟”组合同时具有特征行和标签。对于序列模型，它也不说明这些组合中哪些已有此前的六十个观测值可用。**解析**请求时会查明所有这些信息，但不会拟合模型，因此可以在训练开始前查看计划。
#
# 检查计划时要看三点。
#
# - **`eligible_rows` 低于线性模型族和梯度提升模型族在同一标签上报告的合格行数。** 每次预测都需要一个完整且无缺口的历史窗口，因此，新纳入且尚未积累足够历史数据的股票，以及窗口跨越交易时段边界的区段，都会被排除。比较序列模型与表格模型的结果，实际比较的是不同样本上的测量值，[`13_model_analysis`](13_model_analysis.ipynb) 必须考虑这一点。
# - **各处的 `folds` 都相同**，与 `05_evaluation` 确定的前向滚动划分一致。
# - **`validation_start` 和 `validation_end` 界定了开发样本的范围。** 末尾的留出集不得出现在其中，它只在本案例研究结束时评估一次。
#
# **训练窗口之间的间隔由配置显式声明，不由执行级别决定。** 面板中的每一行都可以作为窗口起点，而面板由分钟 K 线构成。如果不拉开起点间距，一折就会生成约四百万条几乎相同的重叠序列：相邻窗口的 60 个观测值中有 59 个相同。`config/setup.yaml` 中的 `modeling.dl.train_sequence_stride_horizons` 明确规定了间隔：每经过一个标签期限取一个窗口，因此同一股票相邻窗口的标签覆盖的区间互不重叠。[`02_labels`](02_labels.ipynb) 在 t 时刻的 K 线收盘时作出决策，按下一根 K 线的成交量加权平均价（VWAP）入场，并从成交时起持有一个标签期限。因此，相隔 H 个观测值的两次决策对应的收益区间首尾相接，没有共同的 K 线：前一次的出场点就是后一次的入场点。间隔按标签期限而不是窗口数声明，是因为标签的期限不同：`fwd_ret_5m` 的步长为 5 个观测值，`fwd_ret_15m` 为 15 个，`fwd_ret_60m` 为 60 个。每种步长都恰好把各自的标签区间隔开，而统一的窗口数只能适配其中一种标签。间隔是训练标识的一部分。**由此得到的窗口数在运行时推算**，依据是每一折的合格行，而非预先声明的数值。下方会打印这一数量。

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
# ## 3. 拟合总体
#
# `run_model_population` 对每个已解析的请求执行拟合。对于每个请求，它会遍历各折，并在每一折上执行以下步骤：
#
# 1. 取出该折训练时段内的数据行，从中截取相互重叠的窗口，数量不超过声明的上限。每个窗口包含同一只股票的六十个一分钟观测值，并在待预测的那一分钟之前结束。
# 2. 用训练行对各列做标准化，再将同一套标准化参数原样应用于验证行，确保验证窗口上的任何测量值都不会进入拟合过程。
# 3. 按声明的轮数训练，在每个检查点将权重写入磁盘。
# 4. 用每组已保存的权重分别为该折的验证行生成预测。
#
# **每个窗口只涵盖一只股票，也只读取在待预测的那一分钟已经可以观测到的信息。** 切换股票或折时，都会重置隐藏状态。窗口中只有该分钟已经可用的特征值，绝不包含来自预测所覆盖区间的标签，因此不会跨越划分各折时为隔离样本而留出的间隔。
#
# 正是第 4 步让一次训练运行能够产生二十个结果。对每个检查点，将各折的预测拼接成一条覆盖整个验证期的序列。每条序列都单独注册为一个预测集，并拥有各自的标识。
#
# **这次调用发布的是一个总体**：在首次拟合之前，就把将要生成的预测集写成一份有名称且不可更改的清单。拟合结束后，清单上的每个成员都必须存在且完整。因此，只要有一个配置抛出异常，整个调用就会失败，以免发布缺少成员的总体。所有已完成的结果仍保留在注册表中，再次运行时只训练缺失的部分。
#
# `SUPERSEDES_POPULATION` 指定本次运行要替换的总体的哈希值。只要训练标识发生变化，无论改动的是训练轮次安排、回看长度、序列数量上限、设备还是菜单，同一名称下都会产生不同的总体。如果没有指明它要替换哪个快照，注册表就会拒绝写入。检查在首次拟合之前就会拒绝这样的请求，因此忘记指定快照只会损失几秒钟，无须付出完整运行一次的代价。

# %%
population_name = POPULATION_NAME or "nasdaq100_microstructure-lstm_h64-validation-v1"
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=SUPERSEDES_POPULATION or None,
)

reused = sum(1 for item in execution.diagnostics if item.get("reused"))
# 显示文字：共 `{len(execution.runs)}` 个配置：本次训练 `{len(execution.runs) - reused}` 个，从已有结果读取 `{reused}` 个
print(
    f"{len(execution.runs)} configurations: {len(execution.runs) - reused} trained, {reused} read"
)
# 显示文字：总体 `{population.name}`：`{len(population.members)}` 个预测集
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，`reused` 不为零。运行器根据输入重新推导每个标识，而注册表中已经有匹配的记录和保存的权重，因此运行器会返回已存储的结果，无需重新训练。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 拟合结果
#
# 学习曲线展示每个检查点在验证行上的信息系数，即预测值与实际收益率之间的秩相关系数。解读这条曲线时，比较的是同一次拟合中的不同检查点，而不是不同配置。因此，它反映的是继续训练对当前模型的影响，无法说明换一个模型会有怎样的表现。
#
# 在十五分钟的预测期限上，目标值几乎全是噪声，因此不应预期曲线会一路上升。曲线先升后降，表明模型开始贴合训练窗口内的数据。如果曲线始终没有上升，则说明这种架构没有找到能改善该目标预测的规律，这本身就是一个结果，并不意味着拟合失败。

# %% tags=["results"]
# 检查范围仅限于当前总体的成员。`catalog_rows` 是整个案例研究的预测表。如果不先筛选就检查行数，就会拿本次运行与注册表中的所有序列预测记录比较，检查可能因与本次运行无关的因素而通过或失败。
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
# 显示文字：验证集信息系数随训练轮次的变化，每条曲线对应一个标签，虚线标示零值。
show_plotly_with_alt(
    fig,
    "Validation information coefficient against training epoch, one line per label, with a "
    "dashed line at zero.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **检查点是配置的一部分，不只是拟合过程中的细节。** 在二十个检查点评估同一次拟合，就得到二十个候选结果。如果只保留本页上得分最高的那个，就用错了选择指标：下方曲线展示的是信息系数，而 [`14_backtest`](14_backtest.ipynb) 会以验证期回测的夏普比率为依据，在这里发布的总体中进行选择。
#
# 2. **训练窗口之间的间隔是模型的一部分。** 在分钟级面板数据上，间隔决定了哪些样本参与拟合。因此，`config/setup.yaml` 将其声明为每经过一个标签期限取一个窗口，并将其纳入训练标识，而不在调用时传入。
#
# 3. **序列模型族可用于评估的数据行少于表格模型族。** 每次预测都需要一个完整的历史窗口，因此两者使用的样本不同，比较时必须说明这一点。
#
# **已知局限。** 窗口长度固定为六十个观测值，因此无论架构的表示能力如何，模型都无法看到过去一小时之前的信息。窗口间隔是一项建模选择，并非计算预算限制。每经过一个标签期限取一个窗口，可以避免两个训练样本重复计入同一段收益。因此，每一折能产生多少个窗口取决于其中的合格行数。即使声明不变，面板规模改变也会使窗口数量随之变化。
