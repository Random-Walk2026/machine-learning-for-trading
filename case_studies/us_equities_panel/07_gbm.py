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
# <a id="us-equities-panel-capacity-loss-function-and-when-to-stop-adding-trees"></a>
#
# # 美国股票面板：模型容量、损失函数与何时停止加树
#
# [`06_linear`](06_linear.ipynb) 在这些特征上拟合了一组不同强度的惩罚项，用以衡量线性映射的价值。线性模型只有在输入具备合适形式时才能表示某种关系：它能看到动量与波动率的交互，是因为有人先将两列相乘，并把乘积作为特征。梯度提升没有这种限制。它依次构建浅树，每棵树都拟合之前各树留下的误差。树可以在其他特征划定的区域内再按某一特征分裂，因而能自己发现交互。
#
# 问题恰在这种自由度。表达能力强的模型也能拟合噪声。在约三千只股票、每折十年训练窗口的数据里，信号和噪声都有大量机会出现。以下三个因素决定模型能走多远，本笔记本逐一改变它们：
#
# - **容量**由 `num_leaves` 设置，决定单棵树最多能把特征空间划成多少个区域。七个叶节点只够表达少数条件；63 个叶节点则可能把训练期切得足够细，只能描绘这个训练窗口，无法推广。
# - **损失函数**定义何为“预测错了”。`mse` 最小化平方误差，`mae` 最小化绝对误差，`huber` 则在小残差时类似平方误差，超过按每折自身标签离散程度确定的阈值后类似绝对误差。股票横截面收益具有厚尾，平方误差让每个观测的损失随其误差的平方增长，所以少数极端变动的权重可以是典型变动的数百倍。比较这三个目标，就是在比较允许尾部值多大程度影响拟合。下文的秩信息系数恰好不关心平方误差着力追踪的变动幅度。
# - **何时停止**由树的数量决定。提升模型每次迭代都对应一个有意义的状态，因此每个配置在自身训练过程中的十个位置评分，而不只看终点；线性模型则没有这种迭代状态。
#
# 第三个因素决定了如何解读结果。**检查点是配置的一部分。** 每个配置在十个检查点评分，会让候选数扩大十倍。若表面上每种配置只算一个候选，实际上却保留其最佳迭代，就等于把十个数的最大值当成一次测量报告。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 阅读声明的梯度提升网格，说明各配置改变了哪些因素。
# - 解释为什么提升模型每个检查点各有一个结果，而线性模型总共只产生一个，并说明这对候选计数有何影响。
# - 阅读样本外信息系数随树数量变化的学习曲线，区分仍在学习的模型与已经开始过度贴合训练窗口的模型。
# - 说明为什么选择损失函数体现了对标签尾部的处理方式，并将它与基于排名的指标奖励什么联系起来。
# - 在三个预测期限之间比较同一个网格，并说明排名反转排除了哪种结论。
# - 识别看过结果后挑选每个配置的最佳检查点本身就是筛选，并找出本案例真正执行筛选的阶段。
#
# **Docker 镜像**：`ml4t`
#
# **书中对应内容**：第 12 章第 12.2 节（GBM 库）和第 12.3 节（如何调优
# 提升模型）。第 6 章第 6.7 节（搜索次数核算与运行日志）介绍本笔记本要写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和
# [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已确定向前滚动验证折，[`06_linear`](06_linear.ipynb) 已拟合将与此模型族比较的线性模型总体。
#
# **写入内容**：每个配置对应一次训练运行；每个配置、标签和检查点的组合各生成一套完整验证预测，
# 保存到 `run_log/registry.db` 以及 `run_log/training/` 和 `run_log/predictions/` 下，并归入具名总体。[`16_backtest`](16_backtest.ipynb) 读取这个总体，按验证回测夏普比率筛选。**选择留到这一阶段。**

# %%
# 中文说明
# 在向前滚动验证折上拟合美国股票面板声明的梯度提升模型总体。
"""Fit the declared US equities panel gradient boosting population on the walk-forward folds."""

import plotly.graph_objects as go
import polars as pl
from IPython.display import display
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
DIAGNOSTIC_CONFIG_NAMES = ["default_mse"]
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = "1ce92c9f8dc0"

# 候选集合一经写入就会封存。若本次成员与已登记的版本不同，必须写明所替代的集合，键采用集合全名，即拒绝操作时显示的名称。2026-09-10 按生产规模重建 04_model_based_features 时，两者都发生了变化：已登记的 15 次 gbm 运行都把 `model_based` 固定在 sha256 86ece972，磁盘文件却为 0e74d15f，因此这 15 次运行均无法复用，目录须从头拟合。`fwd_ret_5d` 与 `fwd_ret_21d` 没有已登记版本，不需要对应条目，因为 `create` 会拒绝声称要替代既有版本的首个版本。通过 `candidate_set_supersedes` 解析，而不直接传给 `freeze`，这样读者全新克隆后可以正常发布第一版。
SUPERSEDES_SETS: dict = {
    "us-equities-fwd-ret-1d-gbm-v1": "464646b3bd65",
    "us-equities-fwd-ret-1d-gbm-diagnostics-v1": "30766ca63471",
}

# %%
study = open_study("us_equities_panel", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-labels-and-which-models"></a>
#
# ## 1. 哪些标签，哪些模型
#
# 标签与 [`06_linear`](06_linear.ipynb) 拟合的三个标签相同：主标签 `fwd_ret_1d`，以及期限较长的 `fwd_ret_5d` 和 `fwd_ret_21d`。两本笔记本使用同一组标签，模型总体才有可比性，因为变的是模型族，目标保持一致。
#
# **`LABELS = []` 会在一次运行中拟合全部相关标签。** 此处空列表表示“训练菜单声明了这个模型族的每个标签”。各标签分别在 `config/training/{label}.yaml` 中拥有自己的菜单。

# %%
declared_labels(study, "gbm")

# %% [markdown]
# 每个名称都对应 `case_studies/config/lgb/` 中一个含完整 LightGBM 参数的预设。网格由两条轴交叉组成：
#
# - **容量等级**，包括 7、15、31 和 63 个叶节点，再加一个 `default` 配置方案。
# - **三种目标函数**，定义见上文。
#
# **`default` 不是第五级容量，整个网格也不能完全分离容量效应。** 每个 `default_*` 预设的 `params` 区块只包含 `objective` 和 `seed`，上面的数据框将两种区块并列展示。`default_huber` 还声明顶层 `huber_alpha_scale`，但每个 `leaves_*_huber` 都声明相同的值，所以它区分的是不同目标，而无法把 `default` 与容量梯级区分开来。
#
# `default_*` 预设未列出的设置由 LightGBM 自身的默认值补齐，两种配置方案正是在此处分道扬镳。默认叶数上限与 `leaves_31` 那一级相同，两者在梯级所改变的轴上实际相等。但其学习率是十二个 `leaves_*` 预设声明值的两倍，且不包含那些预设中的 `bagging_fraction`、`bagging_freq`、`feature_fraction`、`lambda_l1`、`lambda_l2` 或 `min_child_samples`。解析后的设置意味着完全没有 L1 或 L2 惩罚、子采样被关闭而非简单减弱，以及叶节点最小样本数远低于梯级方案的一半。因此 `default` 与 `leaves_31` 虽共享叶数上限，却不具有相同容量，二者实际有七项声明参数不同。
#
# 若把二者差距直接解读为容量差异，就看错了维度。在第 4 节的末次迭代图上，两者在相同叶数下并列，分开它们的是这七项参数，而非一棵树能划出多少个区域。库的默认值也取决于安装版本，因此实际拟合采用的值应查本次运行登记的训练规格。
#
# 网格确实固定了训练长度：每种配置都声明 `max_iterations: 500` 和 `checkpoint_interval: 50`。因此即使容量比较不能完全控制其他变量，下面的检查点比较仍有依据。

# %%
configs = load_model_configs(
    study,
    "gbm",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 与 `CONFIG_NAMES` 都能缩小拟合范围，而缩小范围的运行声明的总体不同于正式总体。若仍以正式名称发布，同一名称会在不同时间代表不同成员。因此下方要求凡是缩小范围的运行，都另行指明自己的总体名称。

# %%
if narrows_declared_catalog(study, "gbm", configs) and not POPULATION_NAME:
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
# **规划阶段**根据声明和 `config/setup.yaml` 中的验证折边界确定每个训练与预测标识，无须保留推导它们所用的数据。对这个规模的面板，这个顺序是可行性的要求。*已解析*的请求会持有准备完成的各折，若先解析整个网格再拟合，就得为每个配置分别保存跨十六个十年训练窗口、含三千只股票的面板副本。执行改为外层遍历折、内层遍历配置，所以无论声明多少配置，内存中一次只保留一个准备好的折。
#
# 下表应检查四件事：
#
# - **同一标签内的 `feature_count` 和 `eligible_rows` 应分别一致。** 任一行不同，就说明该配置与相邻配置使用了不同的测量样本。
# - **`folds` 应在所有行中相同**，并等于向前滚动划分的次数。
# - **`validation_start` 和 `validation_end` 框定开发样本**，不应见到末尾留出期的任何数据。
# - **`checkpoints` 是这里与线性模型规划不同之处。** 它表示每个配置会从多少个训练状态发布预测。将它与行数相乘，就得到本笔记本即将创建的候选模型数。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    preview_reductions=PREVIEW_REDUCTIONS,
    notebook="07_gbm",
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
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合总体
#
# `run_model_population` 拟合每个计划请求。对一个请求，它遍历各折，在每折执行以下步骤：
#
# 1. 取出该折训练窗口内的记录。
# 2. 将设计矩阵转换为 LightGBM 使用的精度，并保留缺失值。树能将缺失值引向专门的分支，此处若用中位数填补，就会给模型一个从未实际观测到的数。
# 3. 按声明的提升迭代次数拟合。
# 4. 在每个检查点仅用截至该次迭代已建好的树，预测该折的验证行。
#
# 第 4 步使一次拟合能产生多个结果。对每个检查点，把各折预测拼接成覆盖整个验证期的一个序列，再分别登记为具有独立标识的预测集合。
#
# **特征量化为多少个箱属于模型定义。** LightGBM 在考虑分裂之前先对每个特征分箱。相同数据分为 63 箱和 255 箱，会长出不同的树，因此 `config/setup.yaml` 显式声明 `max_bin`。若按碰巧可见的设备决定，GPU 默认 63 箱、CPU 默认 255 箱，同一具名配置就可能在两次运行中拟合不同模型，却登记在同一名称下。
#
# **此调用发布一个总体**：它是一份具名、不可变的清单，列出运行将要
# 产生的预测集合，在第一次拟合前就写下。之后每个成员都必须存在且完整，下游比较才有明确定义。每个配置一完成就立即登记，如果中断，损失的只有当时正在处理的配置。
#
# **三个标签共用一个总体**，因为一次运行就拟合全部标签，而总体是该运行所声明的内容。总体写入后不可更改。若每次只拟合一个标签却都使用同一个总体名称，笔记本会成功发布第一个标签，却在第二次被拒绝。
#
# `SUPERSEDES_POPULATION` 指明本次运行将替代的总体哈希。改变估计器参数与改变菜单一样，都会改变每个训练标识，所以重新拟合会在同一名称下生成不同总体。若不指明替代哪个快照，登记系统就会拒绝写入。这条版本沿革是区分各代结果的唯一记录。
#
# 只有该名称下已有一代结果时，声明 `SUPERSEDES_POPULATION` 哈希才有意义。对于预览、在空 `run_log/` 上首次进行的正式运行，以及采用调用者自选 `POPULATION_NAME` 的运行，强行传入哈希都会被 `OfficialPopulation.create` 拒绝。因此 `supersedes_for_run` 会先判断本次运行属于哪种情况，再据此解析哈希。

# %%
population_name = POPULATION_NAME or "us-equities-gbm-checkpoints-v1"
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
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志为只读。要添加运行，请指定工作区打开案例。工作区使用自己的登记库与产物目录，并读取相同的标签与特征：
#
# ```python
# study = open_study("us_equities_panel", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "gbm", labels=["fwd_ret_1d"], config_names=["leaves_15_huber", "leaves_31_huber"]
# )
# requests = model_requests(study, configs)
# plan = plan_models(study, requests=requests)
# execution, population = run_model_population(study, plan, population_name="my-gbm-v1")
# ```
#
# 先在一个标签上选一两个配置，再扩大范围；完整面板的网格耗时数小时，第一轮只需检验流程能否运转。要拟合新模型，可在 `case_studies/config/lgb/leaves_127_huber.yaml` 添加预设，并在标签菜单的 `gbm:` 下列出 `leaves_127_huber`。编辑已有预设会改变该配置的标识，所以结果会作为新行与旧结果并列登记。其他细节见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 运行结果
#
# 每个配置、标签与检查点组合占一行。`ic_mean` 是**信息系数**：在每个验证日期按模型预测给股票排序，再按实际后续收益排序，求两份排名的相关系数，最后在验证期内取日度相关系数的平均值。
#
# 表格先按标签再按 IC 排序。每个标签区块的首行恰好就是本笔记本提醒读者的陷阱：它是整个网格各自十个检查点中的最大值。若当成一次实验结果，就会把停止位置贡献的部分算到模型身上。下面先衡量这部分贡献有多大，再决定能从排名得出什么结论。
#
# 各标签的覆盖情况，分别与该标签可评分验证日期数的最大值比较。较长的前瞻窗口会较早耗尽可用结果，若统一采用一个全局最大值，就会因与模型无关的原因把整个标签标记为不完整。

# %% [markdown]
# <a id="what-the-run-produced-and-the-sets-it-publishes"></a>
#
# ### 运行产生了什么，又发布哪些集合
#
# 下面的单元同时报告两者，因为它们属于同一项声明：总体是一份不可变清单，涵盖本次拟合的所有标签；候选集合则提供后续笔记本用来打开这些成员的名称。
#
# `16_backtest` 从不打开整个总体，只打开按 `(label, family)` 命名的*候选集合*，因为比较只有在同一标签的评估协议下才有意义。`15_model_analysis` 两种都打开：从总体确认所有承诺的成员已填满，再用候选集合做比较。冻结操作会创建这些名称。
#
# 缺了这一步，两个下游笔记本会引用六个无人生成的集合，而且出错方式不同：`CandidateSet.one` 找不到名称时，`15` 会抛出异常；`16` 却可能仅回测碰巧能解析出的名称子集。少一个名称就会让策略流程在没有提示的情况下变窄，具名集合正是为了防止这种失败。
#
# 诊断子集的规模有严格上限，原因是实实在在的内存需求。`15` 会加载所有诊断成员的原始预测表并保留在内存中，以便两两连接；面板中的一张表就有七百多万行，内存占用约 225 MB。因此每个标签和模型族只取一个成员，即诊断配置的最后一个检查点。这里的配置是 `default_mse`，它是改变叶数和目标函数之前的未调优起点；最后一个检查点也适合与其他模型族训练完成的状态比较。缩减诊断集合并未丢失检查点维度：上面的学习曲线仍会展示该维度，且所用数据来自登记指标，无须读取原始表。
#
# 只有未缩小范围的正式运行才可发布。上面对 `narrows_declared_catalog` 的检查已经禁止缩小范围的运行发布正式*总体*；同一条件也控制正式集合名称，因为一个名称不能有两套不同的成员。

# %% tags=["results"]
catalog = execution.catalog_rows.select(
    "config_name",
    "label",
    "complete",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "n_folds",
    "training_hash",
    "prediction_hash",
).sort(["label", "ic_mean"], descending=[False, True])

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("gbm execution returned a partial prediction set")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 如果拟合了主标签，就将它排在首位。若子集运行未包含主标签，面板顺序则以实际拟合的标签为准。
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
order_label = panel_labels[0]
# 显示文字：`{catalog.height}` 个候选模型：`{catalog.n_unique('config_name')}` 个配置
print(f"{catalog.height} candidate models: {catalog.n_unique('config_name')} configurations")
# 显示文字：每个配置有 `{catalog.n_unique('checkpoint_value')}` 个检查点，覆盖 `{len(panel_labels)}` 个标签
print(f"at {catalog.n_unique('checkpoint_value')} checkpoints each, on {len(panel_labels)} labels")
# 使用 `display` 显式显示：单元默认只渲染最后一个值，这里的最后一项是冻结集合表。若省略显式显示，模型结果表虽被算出，读者却看不到。
display(
    catalog.select(
        "label",
        "config_name",
        "checkpoint_value",
        "ic_mean",
        "ic_std",
        "ic_n_days",
        "full_coverage",
    )
    # 每个标签取前五项，而不是从总表顶部取十五项。表格先按标签再按 IC 排序，直接取表头只会显示第一个标签的区块，而上文请读者查看全部三个标签。
    .group_by("label", maintain_order=True)
    .head(5)
)

set_rows = []
if is_published_population:
    for label_value in panel_labels:
        label_name = label_value.replace("_", "-")
        label_rows = execution.catalog_rows.filter(pl.col("label") == label_value)
        full_set_name = f"us-equities-{label_name}-gbm-v1"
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
        diagnostic_set_name = f"us-equities-{label_name}-gbm-diagnostics-v1"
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
# <a id="what-more-trees-do"></a>
#
# ### 加入更多树会怎样
#
# 每条线追踪一个配置随树增加时的样本外 IC。保存多个检查点正是为了画出这张图，区分只看单个训练终点数字无法分辨的两种情形。
#
# 先升后降意味着有内部最优点：模型最初还在学习，随后开始过度贴合训练窗口，损害验证折表现。若曲线在零附近无趋势地游走，可能从一开始就没有可学的信息，最高点只是噪声碰巧达到峰值的位置。两类曲线都能产生体面的最大值，区分二者很重要。

# %%
curves = catalog.filter("full_coverage").sort("label", "config_name", "checkpoint_value")
objectives = {"mse": COLORS["blue"], "mae": COLORS["amber"], "huber": COLORS["copper"]}


def objective_of(name: str) -> str:
    # 中文说明
    # 从声明的配置名称中读取损失函数。
    """Read the loss function out of a declared configuration name."""
    match = next((key for key in objectives if name.endswith(key)), None)
    if match is None:
        raise ValueError(f"{name!r} does not end in a declared objective: {sorted(objectives)}")
    return match


fig_curves = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
drawn_objectives: set[str] = set()
for row, label in enumerate(panel_labels, start=1):
    panel = curves.filter(pl.col("label") == label)
    for objective, color in objectives.items():
        members = [
            name
            for name in panel.get_column("config_name").unique(maintain_order=True)
            if objective_of(name) == objective
        ]
        for config_name in members:
            series = panel.filter(pl.col("config_name") == config_name)
            fig_curves.add_trace(
                go.Scatter(
                    x=series.get_column("checkpoint_value").to_list(),
                    y=series.get_column("ic_mean").to_list(),
                    mode="lines",
                    name=objective,
                    legendgroup=objective,
                    # 每种损失函数仅设置一个图例条目。颜色所表达的是损失函数差别；若给四十五条曲线逐一命名，反而会淹没这层信息。
                    showlegend=objective not in drawn_objectives,
                    line=dict(color=color, width=1.5),
                    opacity=0.75,
                ),
                row=row,
                col=1,
            )
            drawn_objectives.add(objective)
    fig_curves.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    # 显示文字：平均 IC（验证集）
    fig_curves.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
# 显示文字：提升迭代次数（保留的树数）
fig_curves.update_xaxes(title_text="Boosting iterations (trees kept)", row=len(panel_labels), col=1)
# 显示文字：按损失函数和标签划分的验证集 IC 与提升迭代次数
fig_curves.update_layout(
    title="Validation IC against boosting iteration, by loss function and label",
    height=300 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
    legend=dict(title_text="Loss function"),
)
# 有多少条曲线跌破零，可以直接从数据框得知，所以替代文本按实际数据描述。如果某面板并非处处为正，却被说成全为正值，这种描述会被数据推翻。
dip_text = " and ".join(
    f"{row['below']} of {row['total']} in the {row['label']} panel"
    for row in curves.group_by("label")
    .agg(
        total=pl.col("config_name").n_unique(),
        below=pl.col("config_name").filter(pl.col("ic_mean") < 0).n_unique(),
    )
    .sort("label")
    .iter_rows(named=True)
)
# 显示文字：折线图展示验证集平均信息系数与提升迭代次数的关系，每个配置一条线，按损失函数着色：深藏青色为平方误差、金色为绝对误差、铜色为 Huber 损失。每个已声明标签占一个面板，共用迭代次数轴，零值处有虚线。根据底层数据框计数，曾在某个检查点跌破零的曲线为 `{dip_text}`。
show_plotly_with_alt(
    fig_curves,
    "Line charts of mean validation information coefficient against boosting iteration, one line "
    "per configuration, coloured by loss function: dark navy for squared error, gold for absolute "
    "error, copper for Huber. One panel per declared label, sharing the iteration axis, each "
    "carrying a dashed zero line. Counted from the underlying frame, the lines that dip below "
    f"zero at some checkpoint are {dip_text}.",
)

# %% [markdown]
# 曲线是否有趋势、趋势朝哪一方，不宜靠目测大量重叠的线条判断。下表会实际计算每个配置最后与首个检查点的 IC 之差，并标明最佳检查点是否在中间。仍在学习的模型族应表现为正的变化并出现内部峰值；过拟合的模型族应出现负变化；无东西可学的模型族变化应围绕零分布，峰值则散落在各处。

# %% tags=["results"]
drift = (
    curves.group_by("label", "config_name")
    .agg(
        first_ic=pl.col("ic_mean").sort_by("checkpoint_value").first(),
        last_ic=pl.col("ic_mean").sort_by("checkpoint_value").last(),
        peak_checkpoint=pl.col("checkpoint_value").sort_by("ic_mean", descending=True).first(),
        first_checkpoint=pl.col("checkpoint_value").min(),
        last_checkpoint=pl.col("checkpoint_value").max(),
    )
    .with_columns(
        change=pl.col("last_ic") - pl.col("first_ic"),
        interior_peak=pl.col("peak_checkpoint").is_between(
            pl.col("first_checkpoint"), pl.col("last_checkpoint"), closed="none"
        ),
    )
)
trees_effect = (
    drift.group_by("label")
    .agg(
        configurations=pl.len(),
        median_change=pl.col("change").median(),
        ended_lower=(pl.col("change") < 0).sum(),
        interior_peaks=pl.col("interior_peak").sum(),
    )
    .sort("label")
)
trees_effect

# %% [markdown]
# <a id="comparing-every-configuration-at-the-same-training-length"></a>
#
# ### 在相同训练长度下比较全部配置
#
# 曲线按目标函数着色，因为这个维度有具体的机制解释。如果厚尾正在主导平方误差拟合，三种颜色应当分开，而且随树数增加差距应扩大，因为每棵新增的树都拟合前面留下的残差。
#
# 下图对各配置统一取其最终状态，从而消除检查点维度，无须事后选择。此处每个预设声明相同的 `max_iterations`，因此这也是等训练长度的比较；下方的输出会实际确认这一点。各面板的配置采用同一顺序，即主标签上的排名。因此某个面板若不呈递减，说明该期限下配置排序发生了变化。
#
# 下面的最终状态指各配置自身的最后一个检查点，所以即使某配置的训练日程比其他配置短，仍可按它实际达到的状态比较。网格中的每个预设都声明相同的 `max_iterations`，所以当前的最后检查点相同。排序一致性表下方会打印它们共同达到的迭代次数。

# %%
final = (
    catalog.filter(
        pl.col("checkpoint_value") == pl.col("checkpoint_value").max().over("label", "config_name")
    )
    .filter("full_coverage")
    .sort(["label", "ic_mean"], descending=[False, True])
)
final_iterations = sorted(set(final.get_column("checkpoint_value").to_list()))
config_order = (
    final.filter(pl.col("label") == order_label)
    .sort("ic_mean", descending=True)
    .get_column("config_name")
    .to_list()
)

# `shared_yaxes` 在不同列之间匹配坐标轴。只有一列时它不起作用，各面板就会各自缩放到填满画面。必须将每一行与第一行对齐，所有预测期限才会共用同一个纵向尺度，这才是纵向排列面板的目的。
fig_final = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = final.filter(pl.col("label") == label)
    order = [name for name in config_order if name in set(panel.get_column("config_name"))]
    order += [name for name in panel.get_column("config_name").to_list() if name not in order]
    panel = panel.with_columns(
        rank=pl.col("config_name").replace_strict(
            {name: index for index, name in enumerate(order)}, return_dtype=pl.Int32
        )
    ).sort("rank")
    fig_final.add_trace(
        go.Bar(
            x=panel.get_column("config_name").to_list(),
            y=panel.get_column("ic_mean").to_list(),
            marker_color=[
                objectives[objective_of(name)] for name in panel.get_column("config_name")
            ],
            showlegend=False,
        ),
        row=row,
        col=1,
    )
    fig_final.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    # 显示文字：平均 IC（验证集）
    fig_final.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
    if row > 1:
        fig_final.update_yaxes(matches="y", row=row, col=1)
# 显示文字：配置，按在 `{order_label}` 上的排名排列
fig_final.update_xaxes(
    title_text=f"Configuration, ordered by rank on {order_label}",
    tickangle=-45,
    row=len(panel_labels),
    col=1,
)
# 显示文字：末次迭代的验证集 IC，按主标签排名顺序排列
fig_final.update_layout(
    title="Validation IC at the final iteration, in the primary label's order",
    height=300 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
)
# 显示文字：柱状图显示提升算法最后一次迭代的验证集平均信息系数，每个已声明标签一个面板，共用纵向尺度。各面板都按主标签排名排列柱体，并按损失函数着色：深藏青色为平方误差、金色为绝对误差、铜色为 Huber 损失。主面板必然递减；其他面板是否递减，正是此图要比较的问题。每个面板都有零值虚线。
show_plotly_with_alt(
    fig_final,
    "Bar charts of mean validation information coefficient at the final boosting iteration, one "
    "panel per declared label sharing a vertical scale, bars coloured by loss function - dark "
    "navy for squared error, gold for absolute error, copper for Huber - and held in the primary "
    "label's ranking order across every panel. The primary panel descends by construction; "
    "whether the others do is the comparison the figure exists for. Each panel carries a dashed "
    "zero line.",
)

# %% [markdown]
# 下表把图中的现象量化：对每个标签，计算该期限下的配置排序与主标签排序之间的秩相关系数，并衡量该期限内网格分数的离散程度。接近 1 表示期限几乎不改变排名；接近 0 表示知道一个期限的赢家，对判断另一个期限的赢家几乎没有帮助。

# %% tags=["results"]
order_ic = final.filter(pl.col("label") == order_label).select("config_name", "ic_mean")
agreement = (
    final.join(order_ic, on="config_name", suffix="_primary")
    .group_by("label")
    .agg(
        configurations=pl.len(),
        rank_agreement=pl.corr(
            pl.col("ic_mean").rank(), pl.col("ic_mean_primary").rank(), method="pearson"
        ),
        best_ic=pl.col("ic_mean").max(),
        spread=pl.col("ic_mean").max() - pl.col("ic_mean").min(),
    )
    .sort("label")
)
if len(final_iterations) == 1:
    # 显示文字：均在第 `{final_iterations[0]}` 次提升迭代比较
    print(f"compared at {final_iterations[0]} boosting iterations")
else:
    # 若末次迭代数不同，应明确说明，不要只打印其中一个数。此时面板比较的是不同训练长度达到的最终状态，所得结论弱于上文所说的等长度比较。
    # 显示文字：各配置在自身的末次迭代比较，迭代次数并不相同：`{final_iterations}`
    print(f"compared at each configuration's own final iteration, which differ: {final_iterations}")
agreement

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 解读要点
#
# **学习曲线表明保留多个检查点究竟有无收获。** 如果每个配置的最高 IC 都位于最后一个检查点，那么存十份检查点只花了存储空间，直接在训练结束时评分就够了。如果最佳检查点在中间且曲线随后下行，提前停止就是一个有实际影响的因素，`trees_effect` 表会指出涉及哪些标签。应先读该表再看排名，区分容量是否已经成为约束。
#
# **损失函数决定如何处理尾部，而秩 IC 并不会奖励与平方误差相同的目标。** 平方误差把模型容量用于尽量接近最大幅度的变动；秩 IC 只在乎它是否排在下一个观测前面，完全不在乎变动究竟多大。如果绝对误差和 Huber 配置在网格中领先，这不能证明平方误差拟合不好，却表明损失函数和排名指标对模型用途持有不同标准。哪一种符合交易目的，要由回测来回答。
#
# **最具可推广性的发现来自预测期限之间的比较。** 三个标签采用相同特征与相同验证折，只改变前瞻期限。排序一致的部分反映模型差异，排序分歧的部分反映期限的作用。如果在一个期限下选出配置，就不宜仅凭这次选择把它照搬到另一个期限。
#
# **阅读排名时必须同时查看覆盖列。** 某配置若在部分日期给出近乎常数的预测，那些日期无法贡献秩相关，于是其 `ic_mean` 实际上是按它自己筛出的样本求平均。`full_coverage` 标明哪些配置在全部日期都测得结果，图中只绘制这些配置。
#
# **上述诊断不作筛选。** IC 衡量能否给股票正确排序，无法回答按排名交易的策略在换手并扣除成本后能否盈利。对三千只股票的面板，换手是实质约束。筛选以本笔记本刚刚发布的总体为基础，在 [`16_backtest`](16_backtest.ipynb) 中依据验证回测夏普比率进行。
#
# **已知局限。** 这里的 IC 是各日期秩相关的平均值，没有针对前瞻收益重叠造成的序列依赖作校正，因此只能作为排序诊断，不能当作统计检验。网格固定特征和训练长度，改变容量与损失函数，却没有固定学习率：`default` 配置方案的学习率是梯级配置的两倍。因此不能只从容量角度将 `default` 的记录与其余配置比较，这里的结果也无法区分学习率和正则化的影响。所有数值均来自验证折，而案例推进至此时，这些验证折已经反复查看过多次。
#
# **下一步**：[`08_tabular_dl`](08_tabular_dl.ipynb) 将检验一个能自行学习
# 特征交互的神经网络，是否比树集成更能发掘这个面板中的信息。
