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
# <a id="us-equities-panel-what-a-penalized-linear-map-of-the-cross-section-is-worth"></a>
#
# # 美国股票面板：带惩罚项的横截面线性模型能做到什么？
#
# 这是本案例拟合的第一个模型。我们有意选用能够利用全部特征的最简单模型，将某次收盘时观测到的特征线性映射为随后几天的收益。
#
# 先拟合这个模型有实际意义。线性模型本身无法表示两个特征之间的交互，因此它取得的成绩体现了这些特征各自能提供的信息。后续每个模型的表达能力都更强，计算成本也高得多。只有与这个基准成绩比较，才能看出各模型带来了多少增益。
#
# 这个面板有两个特点决定了应如何解读参数网格，两者都与书中规模较小的案例不同。
#
# **横截面很宽，历史也很长。** 股票约有三千只，共做十六次向前滚动划分，每次都使用此前十年的训练窗口。因此，单个配置的运行时间以分钟计，而非以秒计。这也使估计相对稳定。每天有数千只股票，再对十六个验证年份取平均，所得 IC 的抽样噪声远小于从一百只股票、两个验证折算出的同一指标。
#
# **各项特征从不同角度观察同一段价格与成交量历史，所用数据彼此重叠。** 动量和波动率各有多个窗口，同一个量也会用不同回看长度计算，因此许多列携带近乎相同的信息。这样的设计矩阵具有**共线性**，许多不同的系数向量在训练窗口内都能取得近似的拟合效果。普通最小二乘法无法在这些解之间取舍，可能给一个特征很大的正系数，同时给一个近乎相同的特征很大的负系数。**正则化**通过惩罚系数的大小，使权重分散在相关特征上的解优于靠大系数相互抵消的解。惩罚多强才合适，需要实证回答，下面的网格就是为此设计的实验。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 读懂本案例为各标签声明的模型集合，并说明每个声明名称对应哪个估计器、使用哪些超参数。
# - 将这些声明与磁盘上的数据绑定，在拟合前核实各配置使用相同的股票、日期和验证折接受评估。
# - 解释为何对这种规模的面板采用*规划*而非预先解析整个网格，并说明这样做的代价和节省的开销。
# - 按向前滚动划分拟合一组模型，并为每个配置与标签组合发布一套完整的验证预测。
# - 区分惩罚项对共线特征集的两种作用：使彼此相关的特征的回归系数相互靠拢，或只保留少数特征、将其余系数置零；并根据结果判断哪种作用在这组数据上更有效。
# - 识别某个模型的信息系数何时因其可评分日期少于其他模型而产生假象，并利用覆盖情况排除这种结果。
#
# **Docker 镜像**：`ml4t`
#
# **书中对应内容**：第 11 章第 11.2 节（正则化线性模型）。第 6 章第 6.7 节（搜索次数核算与运行日志）介绍本笔记本写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已确定向前滚动划分。
#
# **写入内容**：每个配置与标签组合对应一次训练运行和一套完整的验证预测。结果保存在 `run_log/registry.db` 以及 `run_log/training/` 和 `run_log/predictions/` 下，归入一个具名模型总体。[`16_backtest`](16_backtest.ipynb) 读取该总体，将每个成员的回测表现与等权基准比较，并依据验证期回测的夏普比率进行筛选。**筛选在回测阶段进行。** 本笔记本按信息系数给配置排序，只为展示正则化对共线特征集的作用，这一排名不决定哪些配置入选。

# %%
# 中文说明
# 在向前滚动验证折上拟合美国股票面板声明的线性模型总体。
"""Fit the declared US equities panel linear population on the walk-forward folds."""

import re

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from case_studies.research import (
    candidate_set_supersedes,
    declared_labels,
    load_model_configs,
    model_requests,
    narrows_declared_catalog,
    open_study,
    plan_models,
    planned_model_plan,
    primary_label,
    run_model_population,
    supersedes_for_run,
)
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_REDUCTIONS: dict = {}
CONFIG_NAMES: list[str] = []
DIAGNOSTIC_CONFIG_NAMES = ["ols"]
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = ""

# 候选集合一经写入就会封存。若运行成员与登记的版本不同，须采用集合全名为键指明被替代的集合，因为拒绝操作时显示的正是全名。2026-09-10 以生产规模重建 04_model_based_features 后，这两个集合都变了。此前登记的每次阶段 06 训练都固定指向已被替代的 `model_based` 产物，因此整个目录重新拟合，2026-08-18 的两个版本均已过期。通过 `candidate_set_supersedes` 解析而非直接将其传给 `freeze`，因为读者全新克隆后没有可替代的版本，而 `create` 会拒绝声称要替换已有版本的首版。
#
# 这四项 `fwd_ret_5d` 和 `fwd_ret_21d` 条目于 2026-09-11 加入。此前的注释说“尚无已登记版本，不需要条目”，写下时正确，但本笔记本运行后就不再成立。2026-09-10 的运行创建了全部六个集合；其中两个 `fwd_ret_1d` 集合已有版本可替代，只有它们需要显式声明才能发布当次运行。其余四个现在也都有了生效的第 1 版，因此下次若变更其成员，会在拟合完成后的冻结阶段被拒绝。此前已有一次因为这种拒绝浪费了 78 分钟从零开始拟合的时间。
#
# 此处的字面值指当前生效版本，只要版本更新就要重填。`candidate_set_supersedes` 的两个分支并非同样合适。`create` 在读取声明前先匹配成员清单，所以未变更的重跑中即使填写当前版本，也不会写入新记录。而若填写当前版本的前一版，一旦成员确有变化，就会在拟合后的冻结阶段报出“must explicitly supersedes <tip>”（必须明确替代当前版本）。因此无论重跑还是重新拟合，填写当前版本都正确；前一版只在其中一种情况下可用，没有任何运行优先需要它。该行为已于 2026-09-11 用 `CandidateSet.create` 与 `OfficialPopulation.create` 复现；相应检查在 research/population.py 的 `same_list` 和 research/comparison.py 的 `bound is not None` 分支中。
SUPERSEDES_SETS: dict = {
    "us-equities-fwd-ret-1d-linear-v1": "55d64275dfd6",
    "us-equities-fwd-ret-1d-linear-diagnostics-v1": "ed1840bfaeb8",
    "us-equities-fwd-ret-5d-linear-v1": "e7b744f380d5",
    "us-equities-fwd-ret-5d-linear-diagnostics-v1": "5514968cd0bb",
    "us-equities-fwd-ret-21d-linear-v1": "6e8179623f0a",
    "us-equities-fwd-ret-21d-linear-diagnostics-v1": "636c1c2425aa",
}

# %%
study = open_study("us_equities_panel", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-labels-and-which-models"></a>
#
# ## 1. 哪些标签，哪些模型
#
# 标签指要预测的量。本案例在 `config/setup.yaml` 中声明三个：`fwd_ret_1d` 是策略章节实际交易的主标签，`fwd_ret_5d` 与 `fwd_ret_21d` 采用相同构造，但前瞻窗口更长。
#
# **`LABELS = []` 在一次运行中拟合所有相关标签。** 空列表表示“训练菜单中声明该模型族的所有标签”。每个标签在 `config/training/{label}.yaml` 中有自己的菜单，网格直接从菜单读取，因此无须在笔记本中维护另一个必须同步更新的常量。

# %%
declared_labels(study, "linear")

# %% [markdown]
# 菜单中的每个名称都对应 `case_studies/config/{model_type}/` 中含配置超参数的预设。下表逐项将菜单名称解析成估计器类及其实例化参数。要改变运行内容，应编辑菜单或预设。
#
# 网格涵盖惩罚项的两种基本形式：
#
# - **岭回归（Ridge）**惩罚系数平方和。它保留所有特征，使相关特征的系数向彼此靠拢，强度由 `alpha` 控制。网格令 `alpha` 按十倍递增，跨度达十个数量级，因为合适取值取决于设计矩阵的尺度与共线性，而这两者无法预先得知。
# - **Lasso** 惩罚系数绝对值之和，会把部分系数精确压为零，因而可以选择特征，而不只是缩小系数。**ElasticNet** 将两类惩罚结合起来。
#
# Lasso 和 ElasticNet 均直接声明 `alpha`，各取两个相差一个数量级的值。ElasticNet 还声明 `l1_ratio`，即总惩罚中 L1 相对于 L2 的占比。L1 惩罚与岭回归在一点上不同：每一折都有使全部系数归零的最小惩罚阈值 $\alpha_{\max}$，其位置取决于该折自己的设计矩阵。因此同一个声明值 `alpha` 在不同折中相对阈值的比例并不相同，某配置可能在部分折系数全零，在其他折却不会。第 4 节的覆盖列能够揭示这一点。

# %%
configs = load_model_configs(
    study,
    "linear",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 与 `CONFIG_NAMES` 都能缩小拟合范围，而缩小范围的运行声明的总体不同于正式总体。若仍以正式名称发布，同一名称会在不同时间代表不同成员。因此下方要求凡是缩小范围的运行，都另行指明自己的总体名称。

# %%
if narrows_declared_catalog(study, "linear", configs) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {configs.height} of the declared configurations, so it cannot publish "
        "the canonical population; pass POPULATION_NAME to give it its own"
    )

# 只有未缩小范围的正式运行才发布诊断集合，因此也只有它必须包含所有诊断配置。缩小范围或预览的运行不发布名称，可以省略其中任意配置。
is_published_population = (
    EXECUTION_TIER == "canonical" and not POPULATION_NAME and not PREVIEW_REDUCTIONS
)
if is_published_population:
    unknown_diagnostics = sorted(
        set(DIAGNOSTIC_CONFIG_NAMES) - set(configs.get_column("config_name").unique().to_list())
    )
    if not DIAGNOSTIC_CONFIG_NAMES or unknown_diagnostics:
        raise ValueError(
            "an unnarrowed canonical run publishes the diagnostic set, so its configurations "
            f"have to be among the ones fitted: {unknown_diagnostics}"
        )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明与数据绑定
#
# 菜单条目说明拟合哪个估计器，却没有说明当前有哪些特征列、向前滚动验证折边界在哪，或哪些“股票代码—日期”同时具有特征行与标签。**规划**根据声明及 `config/setup.yaml` 中的验证折边界确定所有这些内容，包括全部训练与预测标识，但不保留用于推导标识的数据。
#
# 对这个案例而言，这一区别直接决定笔记本能否运行。*已解析*请求会持有一个配置的所有已准备验证折，包括每个训练窗口标准化后的设计矩阵。若先解析整个网格再拟合，就必须为每个配置分别存一份大约三千只股票、十六个十年训练窗口的面板。规划仅依据声明计算网格规模，只保留计划；实际运行时外层遍历折、内层遍历配置，因此不论声明多少配置，内存中同时只保留一个准备好的折。
#
# 计划就是在拟合之前写下的总体。下表需检查三件事：
#
# - **同一标签内的 `feature_count` 和 `eligible_rows` 应分别一致。** 任一行不同，就说明该配置与相邻配置使用了不同的测量样本。
# - **`folds` 应在各行相同**，且等于 `config/setup.yaml` 所声明的向前滚动划分次数。
# - **`validation_start` 与 `validation_end` 框定开发样本**，不能出现末尾留出期的任何数据。
#
# `eligible_rows` 在不同标签*之间*理应不同：21 日前瞻窗口比一日窗口更早耗尽，因此较长期限本来就有较少可评分日期。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    preview_reductions=PREVIEW_REDUCTIONS,
    notebook="06_linear",
)
plan = plan_models(study, requests=requests)

planned = planned_model_plan(plan)
planned.select(
    "label",
    "config_name",
    "task",
    "feature_count",
    "eligible_rows",
    "folds",
    "checkpoints",
    "validation_start",
    "validation_end",
)

# %% [markdown]
# 每行的 `checkpoints` 都是 1，这是本笔记本与 [`07_gbm`](07_gbm.ipynb) 的结构差别。线性模型没有值得评分的中间状态：每个配置与折只拟合一次，每个配置只有一个候选。提升模型在每次迭代后都有有意义的状态，所以下一本笔记本必须用不同的方法计数候选。

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合总体
#
# `run_model_population` 拟合每个计划请求。对一个请求，它遍历各折，在每折执行以下步骤：
#
# 1. 取出该折训练窗口内的记录。
# 2. 用该列训练窗口的中位数填补缺失特征值，再把每列标准化为均值零、方差一；两个步骤都仅在训练行上拟合，再应用到验证行，所以验证窗口的信息不会进入拟合。
# 3. 使用为本折解析的参数拟合估计器。
# 4. 预测该折的验证行。
#
# 各折的预测拼接为覆盖整个验证期的一个序列，这就是向前滚动预测集合：每个日期都由只看过此前数据的模型预测。随后写下 `training_runs` 记录与拟合系数、`prediction_sets` 记录与预测本身，以及基于预测计算的指标。每个配置完成即写入，若中断，损失的只有当时正在处理的配置。在单个配置就要跑几分钟的面板上，这可能是损失一次拟合与损失整天工作量的区别。
#
# **此调用发布一个总体**：它是一份具名、不可变的清单，列出运行将要
# 生成的全部预测集合。清单在第一次拟合前算出并写下，运行完成后每个成员都须存在且完整。下游比较因此有明确定义：`16_backtest` 回测的是这个总体，而非登记库中碰巧存在的预测。如果某配置抛出异常，整个调用就失败，不会发布少一个成员的总体。此前完成的结果仍已登记，重跑只拟合缺少的部分。
#
# **三个标签共用一个总体**，因为一次运行就拟合全部标签，而总体是该运行所声明的内容。总体写入后不可更改。若每次只拟合一个标签却都使用同一个总体名称，笔记本会成功发布第一个标签，却在第二次被拒绝。
#
# `SUPERSEDES_POPULATION` 指明本次运行替代的总体哈希。总体是一组预测标识；任何改变训练标识的调整，无论更改估计器参数还是菜单，都会在同一名称下产生不同的总体，登记系统只有得知替代哪个快照才允许写入。这个沿革记录是区分各代结果的唯一依据。
#
# 只有该名称下已经存在某一代结果时，声明 `SUPERSEDES_POPULATION` 哈希才有意义。预览、在空 `run_log/` 上首次开展的正式运行、采用调用方自定 `POPULATION_NAME` 的运行，若强行传入哈希，都会被 `OfficialPopulation.create` 拒绝。因此 `supersedes_for_run` 会判断本次属于哪种情形，再据此解析哈希。

# %%
population_name = POPULATION_NAME or "us-equities-linear-checkpoints-v1"
supersedes = supersedes_for_run(
    study,
    population_name=population_name,
    declared=SUPERSEDES_POPULATION,
    execution_tier=EXECUTION_TIER,
)
execution, population = run_model_population(
    study,
    plan,
    population_name=population_name,
    supersedes=supersedes,
)

fitted = sum(len(item["fitted_folds"]) for item in execution.diagnostics)
reused = sum(len(item["reused_folds"]) for item in execution.diagnostics)
# 显示文字：`{len(execution.runs)}` 个配置：新拟合 `{fitted}` 折，复用 `{reused}` 折
print(f"{len(execution.runs)} configurations: {fitted} folds fitted, {reused} reused")
# 显示文字：总体 `{population.name}`：`{len(population.members)}` 个预测集合
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，`reused` 不为零。所有标识会从输入重新推导；登记库已有匹配行，运行器会返回存储的结果，免去再次拟合。因此原样重跑这本笔记本的开销主要是读取数据所需的时间。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志为只读。要添加运行，请指定工作区打开案例。工作区使用自己的登记库与产物目录，并读取相同的标签与特征：
#
# ```python
# study = open_study("us_equities_panel", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "linear", labels=["fwd_ret_1d"], config_names=["ridge_a100.0", "ridge_a1000.0"]
# )
# requests = model_requests(study, configs)
# plan = plan_models(study, requests=requests)
# execution, population = run_model_population(study, plan, population_name="my-linear-v1")
# ```
#
# 先在一个标签上选一两个配置，再尝试扩大范围；完整面板上的整个网格需数小时，第一次只要确认流程能够运转。
#
# `CONFIG_NAMES` 只拟合菜单已声明的子集；若传入未声明的名称，会明确报错，避免悄悄减少拟合数量。要拟合新模型，可在 `case_studies/config/ridge/ridge_a3.0.yaml` 增加一个预设，并在标签菜单的 `linear:` 下列出 `ridge_a3.0`。编辑已有预设会更改配置标识，结果会作为新行与旧结果并列登记。其他细节见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)，其中包括如何先用缩小的股票池演练。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 运行结果
#
# 每个配置与标签的组合占一行，结果从登记库读回。`ic_mean` 是**信息系数**：在每个验证日期，按模型预测给股票排序，再按实际后续收益排序，计算两份排名的相关系数，然后在验证期内取日度相关系数的均值。它衡量模型能否排对股票，在这个尺度上零表示无关联。
#
# 覆盖情况须与**每个标签自身**可评分验证日期数的最大值比较。较长前瞻窗口更早耗尽，如果共用一个全局最大值，会因与模型无关的原因把整个标签标记为不完整。在同一标签内，`full_coverage` 标明哪些配置覆盖了全部这些日期。
#
# 之所以计数，是因为当模型大部分系数都压到零、仅剩一两个特征时，它在某些日期会对所有股票预测几乎相同的值。常数与任何量都没有秩相关，因此这些日期不贡献分数。此时 `ic_mean` 的平均值覆盖日期少于其他配置，而且纳入哪些日期是由模型恰好未退化的位置决定的。把它与其他值相比较，相当于比较不同样本。

# %% tags=["results"]
catalog = (
    execution.catalog_rows.select(
        "config_name",
        "label",
        "complete",
        "ic_mean",
        "ic_std",
        "ic_n_days",
        "n_folds",
        "training_hash",
        "prediction_hash",
    )
    .sort(["label", "ic_mean"], descending=[False, True])
    .join(
        configs.select("label", "config_name", "model_class", "params"),
        on=["label", "config_name"],
        how="left",
    )
)

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("linear execution returned a partial prediction set")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
# 显示文字：`{len(panel_labels)}` 个标签，共 `{catalog.height}` 个候选模型
print(f"{catalog.height} candidate models across {len(panel_labels)} labels")
catalog.select(
    "label",
    "config_name",
    "model_class",
    "params",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "full_coverage",
)

# %% [markdown]
# <a id="freeze-the-compatible-result-sets"></a>
#
# ## 冻结可比的结果集合
#
# 上面的总体是一份不可变清单，涵盖本次运行拟合的所有标签。`16_backtest` 从不打开这份清单。它打开的是按 `(label, family)` 分别命名的*候选集合*，因为只有在同一标签的评估协议内比较才有意义。`15_model_analysis` 两者都打开：用总体确认本次运行承诺的每个成员都已齐备，再用候选集合进行比较。冻结操作为这些集合建立名称。
#
# 如果省去这一步，两个下游笔记本就会引用六个没有任何步骤生成的集合，后果各不相同。`CandidateSet.one` 找不到名称时，`15` 会抛出异常；`16` 则只会回测能够解析出的名称所对应的子集。缺少一个名称，就会在没有提示的情况下缩小策略流程的范围。具名集合正是为了防止这种情况。
#
# 诊断子集有严格的规模上限，原因可以从内存用量看出。`15` 会加载每个诊断成员的原始预测数据框，在两两连接时将它们全部保留在内存中。这个面板上的一张数据框就超过七百万行，约占 225 MB 内存。因此，每个标签与模型族的组合只取一个成员，即诊断配置的最后一个检查点。这里的诊断配置是 `ols`，它提供未加惩罚的基准，各惩罚配置得到的系数估计都是相对于这一基准收缩的结果。线性模型只有一个拟合状态，因此最后一个检查点也是唯一的检查点。
#
# 只有未缩小范围的正式运行才会发布这些集合。上面对 `narrows_declared_catalog` 的检查已经禁止缩小范围的运行发布正式*总体*。正式集合名称也受同一条件约束，原因相同：一个名称不能代表两套不同的成员。

# %% tags=["results"]
set_rows = []
if is_published_population:
    for label_value in panel_labels:
        label_name = label_value.replace("_", "-")
        label_rows = execution.catalog_rows.filter(pl.col("label") == label_value)
        full_set_name = f"us-equities-{label_name}-linear-v1"
        full_set = study.predictions.freeze(
            label_rows,
            name=full_set_name,
            supersedes=candidate_set_supersedes(
                study, name=full_set_name, declared=SUPERSEDES_SETS.get(full_set_name, "")
            ),
        )
        diagnostic_rows = label_rows.filter(
            pl.col("config_name").is_in(DIAGNOSTIC_CONFIG_NAMES)
            # `.fill_null(True)` 处理完全不发布检查点值的模型族，此时比较结果为空值而非假。若不作处理，会把表中全部行都滤掉。
            & (
                pl.col("checkpoint_value") == pl.col("checkpoint_value").max().over("config_name")
            ).fill_null(True)
        )
        if diagnostic_rows.height == 0:
            raise ValueError(
                f"no {label_value} rows for diagnostic configurations {DIAGNOSTIC_CONFIG_NAMES}"
            )
        diagnostic_set_name = f"us-equities-{label_name}-linear-diagnostics-v1"
        diagnostic_set = study.predictions.freeze(
            diagnostic_rows,
            name=diagnostic_set_name,
            supersedes=candidate_set_supersedes(
                study,
                name=diagnostic_set_name,
                declared=SUPERSEDES_SETS.get(diagnostic_set_name, ""),
            ),
        )
        set_rows.extend(
            [
                {
                    "role": "backtest population",
                    "set_name": full_set.name,
                    "members": len(full_set.members),
                },
                {
                    "role": "bounded diagnostics",
                    "set_name": diagnostic_set.name,
                    "members": len(diagnostic_set.members),
                },
            ]
        )
compatible_sets = pl.DataFrame(
    set_rows,
    schema={"role": pl.String, "set_name": pl.String, "members": pl.Int64},
)
compatible_sets

# %% [markdown]
# <a id="how-the-penalty-grid-ranks"></a>
#
# ### 惩罚网格中各配置的排名
#
# 图中只纳入覆盖各自标签所有可评分日期的配置。部分覆盖的配置可在上表找到，其 `full_coverage` 为假。它们的平均 IC 源自不同的日期集合，因此未画入图中。
#
# 各面板共用纵向尺度，便于直接比较各期限，避免每个面板各自缩放到填满图框。


# %%
def compact(params: str) -> str:
    # 中文说明
    # 为标题格式化声明的参数，例如将 `alpha=1000000.0` 显示为 `alpha=1e+06`。
    """Render declared parameters for a title: `alpha=1000000.0` reads as `alpha=1e+06`."""
    return re.sub(r"\d+\.?\d*(?:[eE][+-]?\d+)?", lambda m: f"{float(m.group()):g}", params)


full = catalog.filter("full_coverage")
config_order = (
    full.filter(pl.col("label") == panel_labels[0])
    .sort("ic_mean", descending=True)
    .get_column("config_name")
    .to_list()
)

# `shared_yaxes` 在不同列之间匹配坐标轴。只有一列时它不起作用，各面板就会各自缩放到填满画面。必须将每一行与第一行对齐，所有预测期限才会共用同一个纵向尺度，这才是纵向排列面板的目的。
fig_ic = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = full.filter(pl.col("label") == label)
    order = [name for name in config_order if name in set(panel.get_column("config_name"))]
    order += [name for name in panel.get_column("config_name").to_list() if name not in order]
    panel = panel.with_columns(
        rank=pl.col("config_name").replace_strict(
            {name: index for index, name in enumerate(order)}, return_dtype=pl.Int32
        )
    ).sort("rank")
    best = panel.get_column("ic_mean").max()
    fig_ic.add_trace(
        go.Bar(
            x=panel.get_column("config_name").to_list(),
            y=panel.get_column("ic_mean").to_list(),
            marker_color=[
                COLORS["amber"] if value == best else COLORS["blue"]
                for value in panel.get_column("ic_mean")
            ],
            showlegend=False,
        ),
        row=row,
        col=1,
    )
    fig_ic.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    # 显示文字：平均 IC（验证集）
    fig_ic.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
    if row > 1:
        fig_ic.update_yaxes(matches="y", row=row, col=1)
# 显示文字：配置，按在 `{panel_labels[0]}` 上的排名排列
fig_ic.update_xaxes(
    title_text=f"Configuration, ordered by rank on {panel_labels[0]}",
    tickangle=-45,
    row=len(panel_labels),
    col=1,
)
# 显示文字：三个预测期限下各惩罚配置的验证集 IC
fig_ic.update_layout(
    title="Validation IC across the penalty grid, at three prediction horizons",
    height=300 * len(panel_labels),
    width=1100,
    margin=dict(t=90),
)
# 显示文字：柱状图显示每个完整覆盖的线性配置的验证集平均信息系数，每个已声明的标签各占一个面板，共用纵向尺度。各面板用琥珀色标出领先配置，其余为深藏青色。所有面板都按主标签排名排列柱体；若某个面板不呈递减，就表明该期限改变了网格的排序。每个面板都有零值虚线。
show_plotly_with_alt(
    fig_ic,
    "Bar charts of mean validation information coefficient for every full-coverage linear "
    "configuration, one panel per declared label, sharing a vertical scale. Each panel's leading "
    "configuration is highlighted in amber and the rest are dark navy; the bars are held in the "
    "primary label's ranking order across every panel, so a panel that does not descend is a "
    "horizon that orders the grid differently. A dashed zero line runs across each panel.",
)

# %% [markdown]
# <a id="what-shrinkage-does-on-its-own"></a>
#
# ### 单独考察收缩的作用
#
# 上方柱状图混合了三种估计器。只沿岭回归惩罚绘制 IC，就能单独观察收缩效应：固定估计器、特征和验证折，仅改变 `alpha`。alpha 直接取自各配置声明的参数，不从名称推断，因此曲线准确反映实际拟合的取值。

# %%
ridge = (
    catalog.filter(pl.col("model_class") == "Ridge")
    .with_columns(alpha=pl.col("params").str.extract(r"alpha=([0-9.eE+-]+)").cast(pl.Float64))
    .drop_nulls("alpha")
    .sort("label", "alpha")
)
if ridge.height:
    line_colors = [
        COLORS["blue"],
        COLORS["copper"],
        COLORS["positive"],
        COLORS["negative"],
        COLORS["slate"],
        COLORS["recede"],
    ]
    if len(panel_labels) > len(line_colors):
        raise ValueError(
            f"{len(panel_labels)} labels declared but only {len(line_colors)} distinct line "
            "colours; add colours rather than letting two labels share one"
        )
    fig_alpha = go.Figure()
    for index, label in enumerate(panel_labels):
        series = ridge.filter(pl.col("label") == label)
        if not series.height:
            continue
        log_alpha = np.log10(series.get_column("alpha").to_numpy())
        values = series.get_column("ic_mean").to_numpy()
        peak = int(np.argmax(values))
        # 每个标签分配一种颜色，但避开琥珀色，因为琥珀色用于标出峰值，若曲线也取该色，圈出的峰值就不醒目。若把太短的调色板循环使用，还会让两个标签共用同色，在图例中出现两个一模一样的色块。
        color = line_colors[index]
        fig_alpha.add_trace(
            go.Scatter(
                x=log_alpha,
                y=values,
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=2),
                marker=dict(size=7, color=color),
            )
        )
        fig_alpha.add_trace(
            go.Scatter(
                x=[log_alpha[peak]],
                y=[values[peak]],
                mode="markers",
                marker=dict(size=14, color=COLORS["amber"]),
                showlegend=False,
            )
        )
    fig_alpha.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
    # 显示文字：跨十个数量级的岭回归惩罚强度与 IC
    fig_alpha.update_layout(
        title="Ridge IC against penalty strength, over ten orders of magnitude",
        height=520,
        width=950,
        margin=dict(t=70),
        legend=dict(title_text="Label"),
    )
    # 显示文字：log₁₀(α)（岭回归惩罚强度）
    fig_alpha.update_xaxes(title_text="log₁₀(α)  (Ridge penalty strength)", zeroline=False)
    # 显示文字：横截面平均 IC（验证集）
    fig_alpha.update_yaxes(title_text="Mean cross-sectional IC (validation)")
    # 显示文字：折线图横轴是岭回归惩罚强度的常用对数，纵轴是验证集平均信息系数。每个声明的标签各有一条线，横跨十个数量级；各线的最高点用琥珀色标记，零值处有虚线。左侧平坦说明惩罚太弱、尚未起约束作用；曲线开始转为下行的位置，说明收缩不再恢复信号，转而开始削弱它。
    show_plotly_with_alt(
        fig_alpha,
        "Line chart of mean validation information coefficient against the base-ten logarithm of "
        "the Ridge penalty, one line per declared label over ten orders of magnitude, with each "
        "line's highest point marked in amber and a dashed zero line across the chart. A line "
        "that is flat at the left is a penalty too weak to bind; where it turns over is where "
        "shrinkage stops recovering signal and starts eroding it.",
    )
else:
    # 显示文字：未拟合任何岭回归配置，所以没有可绘制的惩罚扫描曲线。本节可以展示什么估计器，取决于 config/training/ 下的菜单。
    print(
        "No Ridge configurations were fitted, so there is no penalty sweep to trace. Which "
        "estimators this section can show is decided by the menus under config/training/."
    )

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 解读要点
#
# **岭回归曲线何时转折，有助于判断设计矩阵的共线程度。** 惩罚太弱时曲线平坦。收缩开始把近乎重复的特征组压向其共同方向时，曲线上升；当惩罚强到连信号和噪声一起削弱后，曲线下降。与左侧平坦段相比抬高了多少，可以看出共线性原先掩埋了多少信号，因为左端的惩罚弱到不足以改变拟合。若特征近似正交，整条曲线都会接近平坦。在自己的数据上决定是否投入一次网格扫描前，值得先作这种对照。
#
# **第二个关注点是三个期限的排序是否一致。** 三个标签用相同特征和相同验证折，只改变前瞻期限。排序一致的部分体现估计器的性质；不一致的部分反映期限的作用。在某个期限选中的惩罚强度，不能仅靠这次选择就推广到另一个期限。
#
# **阅读排名时一定要同时看覆盖列。** 激进的 L1 配置有时原始 IC 很高，却不能与其他配置直接比较：它们在若干折中只留下少数特征，其余系数全归零，导致部分日期的预测近乎常数，无法贡献相关系数。若忽略 `ic_n_days`，这张表似乎表明严格筛选特征胜出；把覆盖列算进去，同一张表却说明这些配置在部分样本上失效。一般而言，如果一个模型自行筛选了用于平均的样本，这个平均数就不能充当公平的比较指标。
#
# **这里仍未选择任何模型。** IC 衡量能否正确排列个股，而按预测交易的策略在换手并扣除成本后能否赚钱，是另一个问题。某个配置可以赢得前者而输掉后者。筛选依据是本笔记本刚发布的总体上的验证回测夏普比率，具体在 [`16_backtest`](16_backtest.ipynb) 中进行。
#
# **已知局限。** 此处 IC 是逐日秩相关的平均值，没有校正前瞻收益窗口重叠引起的序列依赖，因此仅是排序诊断，不能当作统计检验。网格在固定特征和固定验证折下对惩罚强度做一维扫描，无法说明惩罚与二者的交互。所有数字也都是在案例推进至此时已被反复查看的验证折上测得。
#
# **下一步**：[`07_gbm`](07_gbm.ipynb) 研究梯度提升能否在这些特征中发现
# 线性映射完全无法表示的交互关系。
