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
# <a id="sp-500-equityoptions-sequence-models"></a>
#
# # 标普 500 股票与期权：序列模型
#
# 此前各个模型家族每次都只读取一行数据。**序列模型**每次读取一个窗口内的多行数据：给定一只股票和一个决策日，窗口涵盖该股在待预测日期之前六十个交易日的期权波动率曲面和价格历史。本笔记本要回答的是，这个窗口是否包含单行数据所没有的信息。
#
# **我们用两种架构回答这个问题，关键在于将它们配对比较。** `nlinear` 从窗口中的每个观测值减去最后一个观测值，再拟合一个从所得差值到目标值的线性映射。它没有记忆，也只能通过观测值在线性映射中的位置来区分先后。序列建模文献之所以采用它，是因为兼具记忆和顺序建模能力的架构往往也无法胜过它。`lstm_h64` 兼具这两种能力：它的门控记忆沿窗口传递状态，并在每一步决定保留哪些信息。如果门控模型在这里未能与线性模型拉开差距，就说明窗口中的信息无需记忆也能提取，额外的机制在这组面板数据上没有带来收益。
#
# **使用窗口的代价是损失一部分样本行。** 要首次对一只股票作出预测，必须先有该股的六十个历史观测值。在每一折的训练窗口内，最早的那些行用来凑足这段历史，不能作为预测对象。验证行则得以保留：对每只股票，都用紧邻验证窗口起点之前的观测值补足历史，因此第一个验证日期也能像其他日期一样得到预测。一只股票也可能损失全部样本行：如果它加入股票池太晚，或者历史记录在窗口内有缺口，就始终凑不出一个可用窗口。第 2 节的计划列出了满足这些条件后剩余的行数，这些行才是实际评估模型所用的样本。
#
# **学习目标。** 学完本笔记本后，你将能够：
#
# - 说明序列模型能读取哪些表格模型读不到的信息，以及在拟合开始之前，回看窗口会损失哪些样本行。
# - 解释为什么无记忆的线性架构是循环架构必须超越的基线，而非一个较弱的备选方案。
# - 解读样本外排序准确度随训练轮次变化的曲线，区分仍在学习的模型和已开始过拟合训练窗口的模型。
# - 说明为什么按各配置自己的最佳轮次进行比较属于看过结果后再作选择，以及本案例在哪个环节作出这一选择才合理。
#
# **书中参考章节**：第 13 章第 13.3-13.5 节（用于时间序列的循环网络）。关于本笔记本写入的运行日志，参见第 6 章第 6.7 节（搜索记录与运行日志）。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已确定前向滚动验证的各折，[`08_tabular_dl`](08_tabular_dl.ipynb) 已拟合使用单个时点特征的神经网络模型集合。本笔记本拟合的是与之对应的序列模型集合。
#
# **写入内容**：每个标签与配置的组合对应一条训练运行记录，该组合的每个训练轮次检查点各对应一个完整的验证预测集。这些结果写入 `run_log/registry.db` 以及 `run_log/training/` 和 `run_log/predictions/` 目录下，归入一个命名集合。`deep_learning` 配置菜单还为一个标签声明了第三种配置 `patchtst`；[`10_dl_patchtst`](10_dl_patchtst.ipynb) 发布这一部分结果，两份笔记本合起来覆盖所声明的整个模型家族。**筛选在 [`14_backtest`](14_backtest.ipynb) 中进行，本笔记本不作筛选。**

# %%
# 中文说明
# 在前向滚动验证的各折上拟合已声明的期权分析序列模型集合。
"""Fit the declared option-analytics sequence population on the walk-forward folds."""

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from case_studies.research import (
    declared_labels,
    load_model_configs,
    model_requests,
    open_study,
    population_supersedes,
    primary_label,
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
SUPERSEDES_POPULATION: str = "ffa4bdcec1b4"
DEVICE: str = ""

# %%
study = open_study(
    "sp500_equity_option_analytics",
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="09_dl_lstm",
)

# %% [markdown]
# <a id="1-which-labels-and-which-models"></a>
#
# ## 1. 使用哪些标签和模型
#
# 这里使用的标签都在训练菜单中声明了 `deep_learning`。一次运行拟合所有这些标签，使这组模型可以与线性模型、梯度提升和 TabM 模型集合进行比较：模型家族不同，预测目标相同。`fwd_ret_5d` 是股票在决策日之后五个交易日的总收益率，`fwd_ret_10d` 是之后十个交易日的总收益率，`fwd_ret_risk_adj_5d` 则用五日收益率除以衡量其自身离散程度的指标。两个 `fwd_dir_*` 分类标签只声明了线性模型和梯度提升模型，因此原本就不在这里的拟合范围内，并非被剔除。

# %%
declared_labels(study, "deep_learning")

# %% [markdown]
# `SEQUENCE_CONFIGS` 是所声明的模型家族中由本笔记本处理的部分。配置菜单声明了三种架构；第三种 `patchtst` 只用于一个标签，其结果由 [`10_dl_patchtst`](10_dl_patchtst.ipynb) 发布。分开处理是出于章节编排的考虑，而非建模需要：两份笔记本解析请求时使用同一份菜单和相同的折，两者的模型集合合起来就是所声明的整个家族。
#
# 每个名称都对应 `case_studies/config/` 下的一组预设参数。`lookback` 表示一个输入窗口包含多少个历史观测值。三种架构的设置相同，因此评估所用的样本相同，结果的差异反映的是架构差异。`hidden_size` 是 LSTM 的状态宽度，`n_layers` 是状态经过的循环层数。`dropout` 是每次训练时随机停用的单元比例。
#
# `n_epochs` 和 `checkpoint_interval` 随架构一同声明，而不在这里传入，因为它们决定了每种配置应生成多少个预测集：训练 100 轮，每 5 轮保存一次，就有 20 个预测集。如果某次运行悄悄减少了训练轮数，就会以同一名称发布一个不同的集合。

# %%
SEQUENCE_CONFIGS = ("nlinear", "lstm_h64")
declared = load_model_configs(study, "deep_learning", config_names=list(SEQUENCE_CONFIGS))
configs = load_model_configs(
    study,
    "deep_learning",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or list(SEQUENCE_CONFIGS),
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 可以进一步缩小本笔记本的运行范围，缩小范围后声明的成员集合就与已发布集合不同。集合一经写入便不可更改，因此这样的运行必须以自己的名称发布。否则，在新的工作区中，它会以已发布集合的名称登记一份不完整的快照；如果该集合已经存在，注册表会拒绝写入。判断范围是否有变，比较的是标签与配置的组合，而非行数，因为两个不同的子集可能行数相同。
#
# 同一单元格还会检查设备。同一个网络在 GPU 和 CPU 上训练时，加法的累积顺序不同，得到的权重也不同。因此，设备也是决定拟合模型的因素之一，会计入这次计算的标识，而非仅作为附带信息记录。若请求使用 GPU，运行器会拒绝用 CPU 替代，以免用已发布的名称发布另一个模型。因此，在没有 NVIDIA 显卡的机器上，本笔记本会在下一个单元格停止；要在这台机器上拟合相同的配置网格，请设置 `DEVICE="cpu"` 并传入 `POPULATION_NAME`。

# %%
PUBLISHED_DEVICE = "cuda"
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
        f"publish the sequence population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明与数据对应起来
#
# 菜单条目指定要拟合哪个网络，但没有说明当前有哪些特征列、前向滚动验证的各折如何划分，或者哪些股票代码与日期的组合同时具备特征行和标签。对于序列模型，它也没有说明这些组合中哪些已有六十个历史观测值。**解析**请求就是要查明所有这些信息。
#
# 解析只读取输入，不拟合模型，因此可以在训练开始前检查计划。其中有四项需要核对：
#
# - **对于同一标签，`feature_count`、`eligible_entities` 和 `eligible_rows` 在各行的取值应分别一致。**
#   三者分别表示设计矩阵的列数、股票数量，以及待预测的股票代码与日期的组合数。如果某行的数值不同，就说明该配置的评估样本与相邻配置不同，结果也无法直接比较。这些数值在*不同标签之间*会有差异，因为越接近数据末尾，十日远期窗口会比五日窗口更早凑不足所需天数。
# - **`eligible_rows` 小于表格模型家族在同一标签上报告的行数。** 每次预测都需要一段完整、无缺口的历史观测窗口。因此，新加入、历史尚短的股票会被排除，而窗口内缺少交易日记录的时段也会被排除。比较序列模型和表格模型的结果，实际上是在比较不同样本上的评估值。第 4 节的 `full_coverage` 标记了本家族内部的样本覆盖情况，[`13_model_analysis`](13_model_analysis.ipynb) 在跨家族比较时也必须考虑这一点。
# - **`folds` 在所有行都相同**，并且等于 `05_evaluation` 确定的前向滚动划分次数。
# - **`validation_start` 和 `validation_end` 界定了开发样本的起止日期。** 末尾的留出集不能出现在这里：它只在案例研究结束时评分一次，只要有任何一部分出现在这个窗口中，就意味着它已被用于某项选择。
#
# 每行还包含一个 `training_hash`，即本次计算的标识。它由所有可能改变结果的因素共同决定，包括设备和回看长度。[`RUN_LOG.md`](../RUN_LOG.md#identity) 说明了这个标识由哪些因素生成，以及这样定义标识有何影响。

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
    "eligible_entities",
    "eligible_rows",
    "folds",
    "checkpoints",
    "validation_start",
    "validation_end",
)

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合模型集合
#
# `run_model_population` 对每个已解析的请求执行拟合。对于每个请求，它遍历各折，并在每一折中：
#
# 1. 取出该折训练窗口内的行，切分成彼此重叠的窗口。每个窗口包含同一只股票的六十个观测值，且结束于待预测的时间戳之前。
# 2. 先用零填补缺失的特征值，再将每一列标准化为零均值、单位方差。均值和缩放系数均在填补后的训练行上计算，再原样用于验证行，因此拟合过程不会使用在验证窗口上计算的任何统计量。
# 3. 按声明的轮数训练，每五轮将权重写入磁盘一次。
# 4. 用每组已保存的权重分别对该折的验证行作出预测。
#
# **每个窗口只包含一只股票，且只读取当时可观测的信息。** 切换股票或折时都会重置隐藏状态，因此每次预测所依据的六十个观测值都来自该股自身。这些观测值并不限于训练窗口：每只股票都用紧邻验证窗口之前的数据行补足初始历史，之后的验证日期也会读取较早验证日期的数据行。窗口只包含在待预测时间戳已经可以获得的特征值，绝不包含来自该次预测所覆盖时段的标签，因此不会跨越各折为标签设置的隔离区间。
#
# 正是第 4 步使一次训练运行产生二十个结果。对于每个检查点，将各折的预测依次拼接成一个覆盖整个验证期的序列，再将每个序列分别登记为具有独立标识的预测集。
#
# **这次调用发布的是一个集合**，即一份有名称、不可更改的清单，列出它将生成的预测集。第一次拟合前，就根据已解析的规格计算并记录这份清单；拟合结束后，每个成员都必须存在且完整。由此可以明确界定成员：它们由这里列出的标识确定，而不取决于注册表中恰好有哪些 `deep_learning` 记录。因此，只要一个配置抛出异常，整次调用就会失败，以免发布一个缺少成员的集合。所有已完成的结果都会保留在注册表中，再次运行时只训练缺失的部分。
#
# `SUPERSEDES_POPULATION` 指定本次运行所替代集合的哈希值。这里它为空，因为这是以该名称发布的第一代集合。一个集合由预测标识组成，因此，任何会改变训练标识的变动，无论是调整训练轮次安排、回看长度、设备，还是更改配置菜单，都会在同一名称下产生不同的集合。如果没有指明它将替代哪份快照，注册表就会拒绝写入。

# %%
population_name = POPULATION_NAME or "sp500_equity_option_analytics-sequence-validation-v1"
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=population_supersedes(study, name=population_name, declared=SUPERSEDES_POPULATION),
)

reused = sum(1 for item in execution.diagnostics if item.get("reused"))
# 显示文字：共 `{len(execution.runs)}` 种配置：本次训练 `{len(execution.runs) - reused}` 种，读取已有结果 `{reused}` 种
print(
    f"{len(execution.runs)} configurations: {len(execution.runs) - reused} trained, {reused} read"
)
# 显示文字：集合 `{population.name}`：`{len(population.members)}` 个预测集
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，`reused` 不为零。运行器根据输入重新计算每个标识，此时注册表中已有匹配的记录和已保存的权重，因此运行器直接返回已存储的结果，无需重新训练。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 运行结果
#
# 每个标签、配置和训练轮次检查点的组合占一行。从注册表读回这些行，再与声明的参数关联，就能对照查看模型架构及其结果。`ic_mean` 是验证期的平均**信息系数**：在每个验证日期，分别按模型预测值和股票随后实际取得的收益率对股票排序，计算两个排名的相关系数，再对验证期内的每日相关系数取平均。它衡量模型对股票横截面排序的准确程度，零表示两种排名之间没有相关性。
#
# `ic_n_days` 是能够算出相关系数的验证日期数，它决定了下方哪些行可以相互比较。如果网络已趋于对某日的每只股票都给出几乎相同的预测值，当天就没有足够的差异可供排序，该日期也就不计入平均值。`full_coverage` 标出覆盖所属标签全部可评估日期的行，下面的所有图表都只使用这些行。
#
# **覆盖度在每个标签内部判断，不跨标签判断**，这里的所有汇总也都按标签分别计算。接近样本末尾时，十日远期窗口比五日窗口更早凑不足所需天数；如果统一采用全局最大日期数，就会因为与模型无关的原因，将某个标签的所有结果都标为覆盖不完整。

# %% tags=["results"]
catalog = (
    execution.catalog_rows.select(
        "config_name",
        "label",
        "task",
        "complete",
        "checkpoint_value",
        "ic_mean",
        "ic_std",
        "ic_n_days",
        "auc_mean_daily",
        "direction_label",
        "n_folds",
        "training_hash",
        "prediction_hash",
    )
    .sort(["label", "ic_mean"], descending=[False, True])
    .join(configs.select("config_name", "label", "params"), on=["config_name", "label"], how="left")
)

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("sequence execution returned a partial prediction set")
if set(catalog.get_column("prediction_hash")) != set(population.members):
    raise RuntimeError("the published catalog differs from the population declared before fitting")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 如果拟合了主标签，就将其面板排在首位。如果只运行了一个不含主标签的子集，则按实际拟合的标签排列面板，不按缺席的标签排序。
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
pairs = catalog.select("label", "config_name").unique().height
# 显示文字：`{catalog.height}` 个候选模型：`{pairs}` 个标签与配置的组合
print(f"{catalog.height} candidate models: {pairs} label-configuration pairs")
# 显示文字：每个组合有 `{catalog.n_unique('checkpoint_value')}` 个检查点，共涵盖 `{len(panel_labels)}` 个标签
print(f"at {catalog.n_unique('checkpoint_value')} checkpoints each, on {len(panel_labels)} labels")
catalog.select(
    "label",
    "config_name",
    "params",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "full_coverage",
).head(12)

# %% [markdown]
# <a id="memory-against-no-memory-on-each-label"></a>
#
# ### 在每个标签上比较有记忆与无记忆的架构
#
# 每个标签与架构的组合占一行。读表时，应纵向比较同一标签的两行：两种架构在相同的折上读取相同的窗口，唯一区别在于是否沿窗口传递状态。按标签和配置名称分组后，每行自然只对应一种配置，因此行中报告的变化范围来自不同的训练轮次，而非网格中的不同配置。
#
# 当标签声明了对应的方向标签时，才会有 `auc_mean_daily`。回归结果本身没有类别，因此将其作为排序信号，以对应方向标签的取值为依据评分：`fwd_ret_5d` 对照 `fwd_dir_5d`，`fwd_ret_10d` 对照 `fwd_dir_10d`。这些方向标签在 [`06_linear`](06_linear.ipynb) 和 [`07_gbm`](07_gbm.ipynb) 中拟合，本笔记本不拟合它们。`fwd_ret_risk_adj_5d` 未声明对应的方向标签，因此没有 AUC；该处的空值表示未计算。

# %% tags=["results"]
by_architecture = (
    catalog.filter("full_coverage")
    .group_by("label", "config_name")
    .agg(
        checkpoints=pl.len(),
        scored_dates=pl.col("ic_n_days").max(),
        ic_high=pl.col("ic_mean").max(),
        ic_low=pl.col("ic_mean").min(),
        epoch_at_high=pl.col("checkpoint_value").sort_by("ic_mean").last(),
        n_positive=(pl.col("ic_mean") > 0).sum(),
        best_auc_daily=pl.col("auc_mean_daily").max(),
    )
    .sort("label", "config_name")
)
by_architecture

# %% [markdown]
# **`epoch_at_high` 只用于诊断，不能当作比较结果。** 它指出每种配置恰好在自身曲线的哪个轮次达到峰值。如果直接用两个 `ic_high` 值评判架构优劣，就相当于先看哪一轮对各自最有利，再挑出那一轮作比较。作出这种比较的恰当环节是 [`14_backtest`](14_backtest.ipynb)：所有家族的所有检查点都按同一验证标准竞争，胜出者进入下一阶段。在这里，这一列值得关注的原因不同：如果某种架构的峰值出现在最后一个检查点，它可能还没学完；如果峰值较早出现，它从那以后就一直在过拟合训练窗口。

# %% [markdown]
# <a id="what-more-training-does"></a>
#
# ### 增加训练轮数的影响
#
# 每条曲线都画在对应标签的面板内，表示一种配置的样本外 IC 如何随训练轮数增加而变化。保留检查点这一维度正是为了绘制这张图，它能区分仅凭训练结束时的一个数值无法辨别的两种情况。
#
# 先升后降的曲线在训练过程的中途达到最优点：起初网络仍在学习，随后开始过拟合训练窗口，验证折上的表现因而下降。如果曲线只是在零附近无趋势地波动，就说明从一开始就没有可学的信号，最高点只是噪声恰好达到峰值的位置。两种情况都能产生一个看似不错的最大值，因此不能凭最大值评判配置。
#
# 各面板共用同一纵轴刻度。将面板上下排列，就能直接比较各标签；如果分别缩放纵轴，让每个面板的曲线充满各自所在的行，三种不同的波动范围就会显得相似。

# %%
curves = catalog.filter("full_coverage").sort("label", "config_name", "checkpoint_value")
charted = set(curves.get_column("config_name"))
# 沿用第 1 节展示的菜单顺序，将无记忆基线排在首位。如果按格式化后的参数字符串排序，得到的就会是按架构名称排列的顺序。
config_order = [
    name
    for name in configs.get_column("config_name").unique(maintain_order=True)
    if name in charted
]
line_colors = [COLORS["blue"], COLORS["copper"], COLORS["amber"], COLORS["positive"]]
if len(config_order) > len(line_colors):
    raise ValueError(
        f"{len(config_order)} configurations against {len(line_colors)} distinct line colours; "
        "add colours rather than letting two configurations share one"
    )
color_of = dict(zip(config_order, line_colors, strict=False))

fig_curves = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.06,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = curves.filter(pl.col("label") == label)
    for config_name in config_order:
        series = panel.filter(pl.col("config_name") == config_name).sort("checkpoint_value")
        if not series.height:
            continue
        fig_curves.add_trace(
            go.Scatter(
                x=series.get_column("checkpoint_value").to_list(),
                y=series.get_column("ic_mean").to_list(),
                mode="lines+markers",
                name=config_name,
                legendgroup=config_name,
                showlegend=row == 1,
                line=dict(color=color_of[config_name], width=2),
                marker=dict(size=5, color=color_of[config_name]),
            ),
            row=row,
            col=1,
        )
    fig_curves.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    # 显示文字：平均 IC（验证期）
    fig_curves.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
    # `shared_yaxes` 用于匹配不同列的坐标轴，因此只有一列时不起作用。将每一行的纵轴与第一行匹配，才能让各标签共用同一纵轴刻度。
    if row > 1:
        fig_curves.update_yaxes(matches="y", row=row, col=1)
# 显示文字：已完成的训练轮数
fig_curves.update_xaxes(title_text="Training epochs completed", row=len(panel_labels), col=1)
# 显示文字：各架构在不同标签上的验证 IC 随训练轮次的变化
fig_curves.update_layout(
    title="Validation IC against training epoch, by architecture and label",
    height=300 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
    legend=dict(title_text="Configuration"),
)
# 每个面板的取值范围以及穿过零线的曲线条数都由当前数据表决定，因此图表说明直接从表中读取这些信息，以免预设下次运行未必会出现的曲线形态。
panel_facts = {
    row["label"]: row
    for row in curves.group_by("label")
    .agg(
        lowest=pl.col("ic_mean").min(),
        highest=pl.col("ic_mean").max(),
        total=pl.col("config_name").n_unique(),
        below=pl.col("config_name").filter(pl.col("ic_mean") < 0).n_unique(),
    )
    .to_dicts()
}
panel_text = ". ".join(
    "The {} panel spans {:+.3f} to {:+.3f}, with {} of its {} lines dipping below zero at some "
    "checkpoint".format(
        label,
        panel_facts[label]["lowest"],
        panel_facts[label]["highest"],
        panel_facts[label]["below"],
        panel_facts[label]["total"],
    )
    for label in panel_labels
)
# 显示文字：上下排列的折线图，每个标签各占一个面板，各面板共用同一纵轴刻度，展示验证期平均信息系数随已完成训练轮数的变化。每条线代表一种架构，每个面板都用虚线标出零线。根据数据表统计：`{panel_text}`。
show_plotly_with_alt(
    fig_curves,
    "Stacked line charts, one panel per label sharing a vertical scale, of mean validation "
    "information coefficient against training epochs completed, one line per architecture with a "
    f"dashed zero line in each panel. Counted from the frame: {panel_text}.",
)

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 观察要点
#
# **基线有明确的比较作用。** `nlinear` 从窗口内的每个观测值中减去该窗口的末次观测值，再对所得差值拟合一个线性映射。循环模型多出的机制，包括沿窗口传递的状态和决定保留哪些信息的门控，都必须体现为同一标签上两条曲线之间的差距，否则在这组面板数据上，引入这些机制的代价就不值得。
#
# **选择回看长度既是在选择模型设置，也是在选择样本。** 每个窗口需要六十个观测值，因此每折最早的那些行无法作为预测对象，在股票池中停留时间较短的股票甚至可能完全不符合条件。这个家族用于评估的行数因而少于表格模型家族。计划中的 `eligible_rows` 会显示这一差异，因此跨家族比较 IC 时，除了 IC 数值，还要查看覆盖度一列。
#
# **这里不作任何筛选。** 对于每个已声明的标签，两种架构的每个检查点都会单独登记。[`14_backtest`](14_backtest.ipynb) 根据验证期回测中扣除成本后的夏普比率，决定哪些检查点对应的候选模型进入下一阶段。上面的曲线展示训练时长如何影响排序指标，不决定筛选结果。
#
# **下一步**：[`10_dl_patchtst`](10_dl_patchtst.ipynb) 发布所声明模型家族中剩余的部分，[`13_model_analysis`](13_model_analysis.ipynb) 将整个家族与其他模型家族进行比较。
