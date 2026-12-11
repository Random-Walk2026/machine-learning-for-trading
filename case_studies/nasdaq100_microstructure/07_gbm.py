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
# <a id="nasdaq-100-microstructure-what-trees-find-in-order-flow-that-a-linear-map-cannot"></a>
#
# # NASDAQ-100 微观结构：树模型能从订单流中发现哪些线性映射捕捉不到的关系
#
# [`06_linear`](06_linear.ipynb) 在一组惩罚参数下用微观结构特征拟合模型，得到的十五分钟期秩相关系数为千分之几。线性模型只能表示已经以适当形式提供给它的关系：它之所以能识别价差与订单流失衡的交互作用，是因为有人事先将这两列相乘，并给乘积列命了名。梯度提升没有这种限制。它依次构建一系列浅树，每棵树都针对前面各棵树未能拟合好的部分进行拟合。一棵树可以在其他特征划定的区域内按某一特征继续分裂，因此它能自行发现交互作用，无须预先提供交互项。
#
# 这里有一个可以预期的具体交互作用，也正因如此，值得运行本笔记本实际检验，而不应直接认定它存在。订单流失衡的信息量随价差而异：当订单簿上的买卖价差很窄时，偏向一侧的订单流会推动价格变动；当价差很宽时，同样的失衡可能反映的是流动性供给，价格变动随后可能反转。在线性模型中，这两种状态只能共用一个失衡系数。树则可以先按价差分裂，再在两个分支中分别刻画失衡的作用。
#
# 另一方面，共线性使得保留稠密系数的惩罚方式在 `06_linear` 中更合适，却给贪心分裂算法带来了困难。面对几列几乎相同的特征，树每次分裂都要从中选一列，而选中哪一列近乎任意。岭回归的优势恰恰来自*不做*这种选择。这组网格实验衡量的，就是捕捉交互作用的收益能否抵消这种不稳定性带来的代价。
#
# 有三个因素控制提升模型的拟合程度，本笔记本会逐一考察：
#
# - **模型容量**，由 `num_leaves` 设定，即一棵树最多能把特征空间划分成多少个区域。七个叶节点只能表达少数几种条件；63 个叶节点则能把空间划分得十分细致，足以描述训练窗口内的数据，却可能无法描述窗口外的数据。
# - **损失函数**，它决定怎样衡量“预测错了多少”。`mse` 最小化平方误差，`mae` 最小化绝对误差，`huber` 在残差较小时表现得像平方误差，而当残差超过根据各折标签自身离散程度确定的阈值时，则表现得像绝对误差。十五分钟收益率几乎全是噪声，偶尔会大幅跳动，因此允许尾部观测对拟合产生多大影响，是需要实际检验的问题，绝非细枝末节。
# - **何时停止**，由树的数量决定。与线性拟合不同，提升模型每迭代一次就得到一个可以评估的模型状态，因此每种配置都在自身训练过程中的十个时点评分，而非只在结束时评分。
#
# 第三个因素改变了结果的解读方式。**检查点是配置的一部分，不能仅仅当作拟合过程的细节。** 如果网格中的每种配置都在十个检查点上评分，候选模型数就会增至十倍。如果仍按每种配置一个候选模型来计数，却只保留各自表现最好的迭代，就等于把十个数的最大值当作单次测量结果来报告。
#
# **本笔记本一次运行就对所有已声明的标签进行拟合**，涵盖三个预测期限，以及主标签的分类形式。其中可以推广的是期限之间的比较：如果同一网格在五分钟期和六十分钟期的排名不同，这个差异反映的是预测期限的特性，而非模型自身的特性。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 读懂预先声明的梯度提升参数网格，说明每种配置改变了哪些设置。
# - 解释为什么提升模型在每个检查点都产生一个结果，而线性模型总共只产生一个结果，以及这对候选模型计数意味着什么。
# - 读懂样本外信息系数随树的数量变化的学习曲线，区分模型是在继续学习信号，还是已经开始迎合训练窗口内的数据。
# - 说明损失函数的选择如何体现对标签分布尾部的处理，并将其与基于排名的指标所奖励的表现联系起来。
# - 比较同一网格在三个预测期限下的表现，说明期限之间的排名反转能排除什么结论。
# - 认识到看过结果后再为每种配置挑选最佳检查点，本身就是一次模型选择，并指出实际选择发生在哪一步。
#
# **Docker 镜像**：`ml4t`
#
# **书中对应内容**：第 12 章第 12.2 节（GBM 库）和第 12.3 节（如何调优提升模型）。第 6 章第 6.7 节（搜索计数与运行日志）介绍了本笔记本写入的运行日志。
#
# **先决条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已划定前推验证的各折，[`06_linear`](06_linear.ipynb) 已拟合供本次比较的线性模型集合。
#
# **写入内容**：每种配置对应一次训练运行，每种配置的每个检查点对应一套完整的验证预测。结果记录在 `run_log/registry.db` 中，并存放在 `run_log/training/` 和 `run_log/predictions/` 下，统一归入一个具名集合。
# [`14_backtest`](14_backtest.ipynb) 读取该集合，并根据验证期回测的夏普比率进行选择。**选择在回测时进行，本笔记本不做选择。**

# %%
# 中文说明
# 在各折上拟合已声明的 NASDAQ-100 微观结构梯度提升模型集合。
"""Fit the declared NASDAQ-100 microstructure gradient boosting population on the folds."""

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from case_studies.research import (
    declared_labels,
    load_model_configs,
    model_requests,
    narrows_declared_catalog,
    open_study,
    plan_models,
    planned_model_plan,
    primary_label,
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

# %%
study = open_study(
    "nasdaq100_microstructure",
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="07_gbm",
)

# %% [markdown]
# <a id="1-which-labels-and-which-models"></a>
#
# ## 1. 使用哪些标签和模型
#
# 标签就是要预测的目标。本案例在 `config/setup.yaml` 中声明了四个标签。主标签 `fwd_ret_15m` 是决策分钟之后十五分钟内的收益率，策略章节按这一期限交易。`fwd_ret_5m` 和 `fwd_ret_60m` 的构造方式相同，分别对应更短和更长的期限，`fwd_dir_15m` 则是主标签的分类形式。
#
# **`LABELS = []` 会在一次运行中拟合所有这些标签**。空列表的含义不是“没有标签”，而是“训练菜单中声明了这一模型族的所有标签”。每个标签都有自己的菜单，位于 `config/training/{label}.yaml`，因此各标签的网格未必相同。分类标签只声明多分类目标函数，因为对类别目标使用平方误差来拟合并不合适。

# %%
declared_labels(study, "gbm")

# %% [markdown]
# 菜单中的每个名称都对应 `case_studies/config/lgb/` 中的一项预设，其中包含该配置的完整 LightGBM 参数。回归网格由两个维度交叉组合而成：
#
# - **五种参数方案。** 其中四种将 `num_leaves` 分别固定为 7、15、31 和 63，其余设置相同，均使用正则化：学习率为 0.05，每棵树抽取 80% 的行和 70% 的列，L1 为 0.5，L2 为 5.0，每个叶节点至少包含 50 个观测。第五种方案 `default` 使用 LightGBM 的默认设置：31 个叶节点，学习率为 0.1，不抽样，也不施加惩罚。
# - **三种目标函数**，如上文所述。
#
# 只有四种 `leaves_*` 方案每次只改变一个参数。`default` 与 `leaves_31` 的叶节点数相同，但学习率和所有正则化设置都不同，因此比较这两者无法衡量容量的作用。应把 `default` 看作未经调参的基线，把 `leaves_*` 这一组看作容量维度。全部十五种配置都进行 500 次提升迭代，每 50 次发布一个检查点。要改变运行哪些配置，应编辑菜单或预设，无须修改本笔记本。

# %%
configs = load_model_configs(
    study,
    "gbm",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都可以缩小拟合范围，而范围缩小后，本次运行声明的集合就与标准集合不同。如果仍以标准集合的名称发布，同一名称在不同时间就会指代两组不同的成员。因此，只要缩小了任何一项范围，下面的检查就会要求为这次运行的集合指定名称。

# %%
if narrows_declared_catalog(study, "gbm", configs) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {configs.height} of the declared configurations, so it cannot publish "
        "the canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将配置声明与数据对应起来
#
# 菜单条目指定要拟合哪种估计器，但没有说明当前有哪些特征列、前推验证的各折如何划分，也没有说明哪些证券代码与时间戳的组合同时具有特征行和标签。**规划**阶段会确定所有这些信息，并根据配置声明和 `config/setup.yaml` 中的各折边界推导出每次训练和每套预测的标识，无须保留用于推导的原始数据。
#
# 这一区分在这里比在本书其他任何地方都更重要。一个*已解析*的请求会携带为其准备好的各折数据，而本案例使用的是分钟级面板数据：为每种配置保留一个已解析的请求，就意味着每种配置都要保存一份相同的设计矩阵。规划阶段在任何拟合开始前就估算处理整个面板的开销，最后只保留计划。执行时，外层循环遍历各折，内层循环遍历配置，因此无论声明多少种配置，内存中每次都只需保留一个准备好的折。
#
# 这份计划就是在任何拟合开始前列出的完整集合。请检查下表中的四点：
#
# - **对于同一个标签，`feature_count` 和 `eligible_rows` 各自的值在各行应当一致。** 如果某一行不同，说明该配置的评估样本与同组其他配置不同。
# - **各行的 `folds` 都相同**，并且等于前推验证的划分次数。
# - **`validation_start` 和 `validation_end` 标出开发样本的起止边界**，末尾留出的数据完全不可见。
# - **`checkpoints` 是本计划与线性模型计划的不同之处。** 它表示每种配置将为多少个训练状态发布预测。用它乘以行数，就得到本笔记本即将创建的候选模型数。
#
# `eligible_rows` 在*不同标签之间*理应有所不同：越接近样本末尾，六十分钟的前瞻窗口就越早无法取满，因此较长期限从一开始就有较少的可评分决策时点。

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
# ## 3. 拟合集合中的模型
#
# `run_model_population` 会执行计划中的每个拟合请求。对于单个请求，它遍历各折，并在每一折上：
#
# 1. 取出该折训练窗口内的数据行；
# 2. 将设计矩阵转换为 LightGBM 使用的数值精度，并保留缺失值。树会将缺失值送入相应分支，如果在这里用中位数填补，就等于给模型提供了一个从未实际观测到的值；
# 3. 按声明的提升迭代次数拟合模型；
# 4. 在每个检查点预测该折的验证数据行，只使用截至该次迭代已构建的树。
#
# 正是第 4 步让一次拟合产生多个结果。对每个检查点，将各折的预测拼接为一条覆盖整个验证期的序列，每条序列都单独注册为一套预测，并拥有自己的标识。
#
# **特征量化时划分多少个箱，是模型设定的一部分，不是机器的属性。** LightGBM 在考虑任何分裂之前，都会先将各特征的取值分箱。同一份数据分为 63 个箱和 255 个箱，生成的树会不同。因此，`config/setup.yaml` 显式声明了 `max_bin`。如果根据运行时恰好可见的设备取默认值（GPU 默认为 63，CPU 默认为 255），同一名称的配置运行两次就可能拟合出不同模型，却以同一名称注册。
#
# **这次调用发布的是一个集合**：在首次拟合前，先列出将要生成的所有预测集，为这份清单命名，此后清单不可更改。运行结束时，每个成员都必须存在且完整，这就明确了下游比较的对象：`14_backtest` 回测的是这个集合，而非注册表中碰巧存在的预测。
#
# **一个集合涵盖全部四个标签**，因为一次运行会拟合所有标签，而集合就由这次运行声明。集合一经写入便不可更改，因此，如果笔记本每次运行只拟合一个标签，却始终使用同一个集合名称，那么第一个标签的结果可以发布，第二个就会被拒绝。
#
# `SUPERSEDES_POPULATION` 指定本次运行所替代集合的哈希值。修改估计器参数和修改菜单一样，都会改变每个训练标识，因此重新拟合会在同一名称下生成一个不同的集合。除非明确指定要替代哪个快照，否则注册表会拒绝写入。这种沿袭关系是区分各代集合的唯一记录。

# %%
population_name = POPULATION_NAME or "nasdaq100_microstructure-gbm-validation-v1"
execution, population = run_model_population(
    study,
    plan,
    population_name=population_name,
    supersedes=SUPERSEDES_POPULATION or None,
)

fitted = sum(len(item["fitted_folds"]) for item in execution.diagnostics)
reused = sum(len(item["reused_folds"]) for item in execution.diagnostics)
# 显示文字：`{len(execution.runs)}` 种配置：已拟合 `{fitted}` 折，已复用 `{reused}` 折
print(f"{len(execution.runs)} configurations: {fitted} folds fitted, {reused} reused")
# 显示文字：集合 `{population.name}`：`{len(population.members)}` 套预测
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，`reused` 不为零。程序会根据输入重新推导每个标识，而注册表中已有匹配的记录，因此执行程序会直接返回已存储的结果，无须再次拟合。原样重跑本笔记本只需花费读取数据的时间。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志是只读的。要添加运行记录，请在打开研究项目时指定一个工作区。工作区有自己的注册表和产物，并读取相同的标签与特征：
#
# ```python
# study = open_study("nasdaq100_microstructure", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "gbm", labels=["fwd_ret_15m"], config_names=["leaves_15_huber", "leaves_31_huber"]
# )
# requests = model_requests(study, configs)
# plan = plan_models(study, requests=requests)
# execution, population = run_model_population(study, plan, population_name="my-gbm-v1")
# ```
#
# `CONFIG_NAMES` 可用于只拟合菜单声明的部分配置。要拟合一种新配置，请在 `case_studies/config/lgb/leaves_127_huber.yaml` 添加预设，并在该标签菜单的 `gbm:` 项下列出 `leaves_127_huber`。编辑已有预设会改变该配置的标识，因此新结果会在旧记录旁另增一行，而不会覆盖旧记录。
# 其余细节见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 拟合结果
#
# 每种配置的每个检查点对应一行。`ic_mean` 是**信息系数**：在每个决策时点，先按模型预测值对成分股排名，再按这些股票随后实际取得的收益率排名，计算两组排名的相关系数，最后对验证期内各时点的相关系数取平均。它衡量模型能否正确排列股票，零表示两个排名之间没有相关性。日内 IC 低于本书其他案例中日频预测的 IC：以分钟计的收益率大多是噪声，因此在这些期限上，稳定在千分之几的秩相关就是真实效应。五分钟标签与六十分钟标签的区别在于各自期限内含有多少这样的噪声，而一次运行多个标签的目的正是将它们并列比较。
#
# **`ic_n_days` 在这里统计的不是天数。** 该列沿用了日频案例中的名称，在那些案例中，每个决策日期产生一个横截面。本案例每分钟做一次决策，因此实际记录的是*决策时点数*，整个验证期共有数万个。由于各配置都按同一方式计数，仍可据此比较配置，但不要把它理解成交易日数。
#
# 覆盖情况以**各标签自身的**最大计数为基准。不同期限原本就有不同数量的可评分决策时点，若统一使用全局最大值，就会把某个标签下的所有结果都标为不完整，而原因与任何模型都无关。对于同一标签，如果某个配置只在较少的时点获得评分，其 `ic_mean` 就是在它自身筛选出的样本上取的平均值，无法与同组其他配置相比。

# %% tags=["results"]
catalog = execution.catalog_rows.select(
    "config_name",
    "label",
    "task",
    # 将回归预测当作方向信号评分时用作参照的同源标签。本案例中该值为空，因为方向标签有三种状态，而评分器只接受二元同源标签。将该字段与 AUC 并列保存，是为了表明两个空值反映的是同一事实，而非缺失了两项测量。
    "direction_label",
    "complete",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "auc_mean_daily",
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
# 如果拟合了主标签，就将其面板排在首位。如果某次运行只拟合了部分标签，其中不含主标签，则按实际拟合的标签排列面板，无须参照缺席的主标签。
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
order_label = panel_labels[0]
# 显示文字：`{catalog.height}` 个候选模型：`{catalog.n_unique('config_name')}` 种配置
print(f"{catalog.height} candidate models: {catalog.n_unique('config_name')} configurations")
# 显示文字：每种配置有 `{catalog.n_unique('checkpoint_value')}` 个检查点，涵盖 `{len(panel_labels)}` 个标签
print(f"at {catalog.n_unique('checkpoint_value')} checkpoints each, on {len(panel_labels)} labels")
catalog.select(
    "label",
    "config_name",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "full_coverage",
).head(15)

# %% [markdown]
# `ic_mean` 让四个标签都能在同一尺度上比较。对于回归标签，它按预测收益率给成分股排名；对于 `fwd_dir_15m`，它按预测概率给成分股排名，再计算该排名与划分出该标签的连续收益率之间的秩相关。两种情况下衡量的是同一件事，因此可以并列解读分类模型和三个回归模型的结果。
#
# **本案例中每一行的 `auc_mean_daily` 都为空**。值得弄清原因，因为这是有意作出的建模选择，并非数据缺失。这里计算 AUC 需要二元结果。本案例的方向标签有下跌、持平、上涨三种状态，不满足这一条件，因此分类结果行没有 AUC。
#
# 原则上，回归标签也可以按这种方式评分，参照的是由其自身收益率划分出的方向标签：按预测收益率排名，再看成分股是否上涨。`config/setup.yaml` 只声明了一种这样的划分，即从 `fwd_ret_15m` 得到 `fwd_dir_15m`。不过，注册表也有意不记录这项评分。将三种状态合并为“上涨或未上涨”，会把持平归入下跌一组。这样，“上涨”实际指*涨幅超出中性区间*，但排名评分时却把它当作一般意义上的上涨，同一列就混用了两个不同的事件。为了避免在没有说明的情况下记录这种结果，评分器会跳过所有非严格二元的同源标签。
#
# 因此，该列在这里保持为空，`auc_scored_against` 也没有指定任何标签。这两个字段都予以保留，是因为同一笔记本还会用于方向标签为二元的案例，届时两者都会有值。在本案例中，**IC 是唯一可跨标签比较的指标**。这正是上文的意思：分类模型与三个回归模型只能在 `ic_mean` 上比较。

# %% tags=["results"]
by_label = (
    catalog.group_by("label")
    .agg(
        task=pl.col("task").first(),
        configurations=pl.col("config_name").n_unique(),
        candidates=pl.len(),
        scored_times=pl.col("ic_n_days").max(),
        full_coverage=pl.col("full_coverage").sum(),
        best_ic=pl.col("ic_mean").max(),
        best_auc_daily=pl.col("auc_mean_daily").max(),
        auc_scored_against=pl.col("direction_label").drop_nulls().first(),
    )
    .sort("label")
)
by_label

# %% [markdown]
# <a id="what-more-trees-do"></a>
#
# ### 增加树的数量有什么影响
#
# 每条曲线都描绘了一种配置的样本外 IC 如何随树的增加而变化。设置检查点这一维度，正是为了画出这张图，区分仅凭训练结束时的一个数值无法区分的两种情况。
#
# 先升后降的曲线在两个端点之间达到最优：模型起初还在学习信号，随后开始迎合训练窗口内的数据，验证折上的表现因此变差。如果曲线在零附近无趋势地波动，则说明模型从一开始就没有信号可学，最高点只是噪声碰巧达到峰值的位置。这一区别很重要，因为两种情况都能产生看似不错的最大值。
#
# 图中只绘制覆盖完整的配置，各面板共用横轴，因此可以在相同的训练长度下比较各期限，而无须分别取各自的最佳点。

# %%
curves = catalog.filter("full_coverage").sort("label", "config_name", "checkpoint_value")
objectives = {
    "mse": COLORS["blue"],
    "mae": COLORS["amber"],
    "huber": COLORS["copper"],
    # 这里不用 `slate`：它的色值 #1a2d4a 与表示平方误差的 `blue` 只有细微差别，在四个面板共用的图例中，读者很难分辨这两个色块。
    "multiclass": COLORS["recede"],
}


def objective_of(name: str) -> str:
    # 中文说明
    # 从已声明的配置名称中提取损失函数。
    """Read the loss function out of a declared configuration name."""
    match = next((key for key in objectives if name.endswith(key)), None)
    if match is None:
        raise ValueError(f"{name!r} does not end in a declared objective: {sorted(objectives)}")
    return match


fig_curves = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.04,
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
                    # 每种损失函数对应一个图例项，无须为每种配置单列一项：颜色用来区分损失函数，给五十条线逐一标名反而会掩盖这层含义。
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
    # 显示文字：平均 IC（验证期）
    fig_curves.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
# 显示文字：提升迭代次数（保留的树数）
fig_curves.update_xaxes(title_text="Boosting iterations (trees kept)", row=len(panel_labels), col=1)
# 显示文字：不同损失函数和标签下验证期 IC 随提升迭代次数的变化
fig_curves.update_layout(
    title="Validation IC against boosting iteration, by loss function and label",
    height=280 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
    legend=dict(title_text="Loss function"),
)
# 有多少条线最终落在零以下应以数据表为准，因此替代文本从表中读取这一结果，而不预设结论。如果某个面板并非所有值都为正，却将其描述为全为正值，就与数据相矛盾。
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
# 显示文字：折线图展示验证期平均信息系数随提升迭代次数的变化。每条线代表一种配置，颜色表示损失函数：深藏青色表示平方误差，金色表示绝对误差，铜色表示 Huber 损失，柔和的灰蓝色表示多分类损失。每个已声明的标签各占一个面板，各面板共用迭代次数轴，并各有一条表示零值的虚线。根据底层数据表统计，在至少一个检查点降至零以下的曲线数量为 `{dip_text}`。各面板的纵轴均为千分位量级，这与十五分钟预测期限所能达到的水平相符。
show_plotly_with_alt(
    fig_curves,
    "Line charts of mean validation information coefficient against boosting iteration, one line "
    "per configuration, coloured by loss function: dark navy for squared error, gold for absolute "
    "error, copper for Huber, muted grey-blue for multiclass. One panel per declared label, "
    "sharing the iteration axis, each carrying a dashed zero line. Counted from the underlying frame, the "
    f"lines that dip below zero at some checkpoint are {dip_text}. The vertical scale is "
    "thousandths throughout, which is what a fifteen-minute horizon supports.",
)

# %% [markdown]
# 仅凭一页相互重叠的曲线，很难判断是否有趋势以及趋势朝哪个方向。下表直接衡量这两点：对每种配置，用最后一个检查点的 IC 减去第一个检查点的 IC，并查看最佳检查点是否位于两个端点之间。仍在学习信号的模型族，其 IC 变化量会为正，峰值会出现在中间；过拟合的模型族会呈现负变化；没有信号可学的模型族，其变化量会围绕零分布，峰值则可能散落在任何位置。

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
# ### 在相同的训练长度下比较所有配置
#
# 下图取每种配置的最终状态，去掉了检查点这一维度，因此所有配置都在相同的迭代次数下比较。这种比较无须事后作出任何选择。
#
# 各面板中的配置都按同一顺序排列，即它们在主标签上的排名。因此，如果某个面板的柱高没有依次递减，就说明该期限下网格内各配置的排名有所不同。这正是遍历三个期限值得考察的结果：如果变换期限后排名仍然保持一致，它反映的就是模型的特性；如果排名随之改变，它反映的就是期限的特性。

# %%
final = (
    catalog.filter(pl.col("checkpoint_value") == pl.col("checkpoint_value").max().over("label"))
    .filter("full_coverage")
    .sort(["label", "ic_mean"], descending=[False, True])
)
final_iteration = int(final.get_column("checkpoint_value").max())
config_order = (
    final.filter(pl.col("label") == order_label)
    .sort("ic_mean", descending=True)
    .get_column("config_name")
    .to_list()
)

fig_final = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.04,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = final.filter(pl.col("label") == label)
    # 如果某个标签的菜单声明了不同的配置（分类标签就是如此），则保留该标签特有的成员，按共有配置的顺序排完后再追加这些成员，以免遗漏。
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
    # 显示文字：平均 IC（验证期）
    fig_final.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
# 显示文字：配置（按在 `{order_label}` 上的排名排列）
fig_final.update_xaxes(
    title_text=f"Configuration, ordered by rank on {order_label}",
    tickangle=-45,
    row=len(panel_labels),
    col=1,
)
# 显示文字：网格中各配置的排名在三个预测期限上并不一致
fig_final.update_layout(
    title="The grid does not keep one order across the three horizons",
    height=280 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
)
# 显示文字：柱状图展示最后一次提升迭代时的验证期平均信息系数。每个已声明的标签各占一个面板，柱子的颜色表示损失函数，所有面板都按主标签上的配置排名排列。按照这一排列方式，主标签面板中的柱高必然依次递减；其他面板是否也如此，正是这张图要比较的内容。每个面板都有一条表示零值的虚线，纵轴上的秩相关系数为千分位量级。
show_plotly_with_alt(
    fig_final,
    "Bar charts of mean validation information coefficient at the final boosting iteration, one "
    "panel per declared label, bars coloured by loss function and held in the primary label's "
    "ranking order across every panel. The primary panel descends by construction; whether the "
    "others do is the comparison the figure exists for. Every panel carries a dashed zero line "
    "and the vertical scale is thousandths of rank correlation.",
)

# %% [markdown]
# 下表量化了图中展示的结果。对于每个标签，表中给出网格中各配置在该标签上的排名与它们在主标签上的排名之间的秩相关系数。该值接近一，表示改变预测期限几乎不影响排名；接近零，则表示知道哪个配置在一个期限上胜出，并不能帮助判断哪个配置会在另一个期限上胜出。

# %% tags=["results"]
shared = final.filter(pl.col("config_name").is_in(config_order))
order_ic = shared.filter(pl.col("label") == order_label).select("config_name", "ic_mean")
agreement = (
    shared.join(order_ic, on="config_name", suffix="_primary")
    .group_by("label")
    .agg(
        shared_configurations=pl.len(),
        rank_agreement=pl.corr(
            pl.col("ic_mean").rank(), pl.col("ic_mean_primary").rank(), method="pearson"
        ),
        best_ic=pl.col("ic_mean").max(),
    )
    .sort("label")
)
# 显示文字：在提升迭代 `{final_iteration}` 次后进行比较
print(f"compared at {final_iteration} boosting iterations")
agreement

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 解读结果时要注意什么
#
# **学习曲线能看出设置多个检查点是否有价值。** 如果每个配置的 IC 都在最后一个检查点达到最高值，那么设置十个检查点只占用了存储空间，没有带来额外收益，整个网格只需在训练结束时评分即可。如果最高点位于两个端点之间，且曲线由升转降，那么何时提前停止就确实是一个值得调节的参数，`trees_effect` 表会显示哪些标签存在这种情况。先看这张表，再看排名，才能分清模型容量是否构成了这个网格的约束。
#
# **不同预测期限之间的比较，才是可以推广的发现。** 用提升模型预测十五分钟收益率和六十分钟收益率，用的是同一套代码和相同的特征，唯一的变化是标签向前看多远。排名一致时，网格衡量的是模型本身的特性；排名不一致时，网格衡量的则是预测期限的特性。不能仅凭某个配置在一个期限上入选，就把它沿用到另一个期限。
#
# **看排名时要对照覆盖情况一栏，否则排名会误导你。** 如果某个配置在某些决策时点的预测值几乎都相同，这些时点就无法提供秩相关系数，因此它的 `ic_mean` 实际上是在它自己筛选出的样本上求得的平均值。`full_coverage` 标出在所有这些时点都有测量结果的配置，图中也只绘制这些配置。
#
# **这里各个预测期限的 IC 绝对值都很小，这符合日内预测所能达到的水平。** 日频股票信号的 IC 在百分位量级；在分钟尺度上，有效信号的 IC 只有千分之几，因为五分钟或十五分钟收益率几乎全是噪声。按这一推理，预测期限越长，IC 应当越高，可以用 `by_label` 表核对是否如此。至于这些信号能否用于交易，单靠 IC 根本无法判断。在这些期限上，头寸频繁换手，因此交易成本起决定作用，而本笔记本没有计入成本。
#
# **到这里还没有做任何模型选择。** 目录中排名第一的那一行，是整个网格在十个检查点上的最高值。如果把它当作一次实验的结果，就会把选择停止时点带来的那部分表现也归功于模型。模型选择在 [`14_backtest`](14_backtest.ipynb) 中进行，它从本笔记本刚发布的候选集合中，依据验证期回测的夏普比率进行选择。
#
# **已知局限。** 这里的 IC 是各时点秩相关系数的平均值，没有针对前瞻收益率窗口重叠所造成的序列依赖进行调整，因此只能用于诊断排序表现，不能用作统计检验。网格在学习率和特征固定的条件下改变模型容量和损失函数，因此无法说明容量或损失函数与学习率或特征有何交互作用。所有数值都在验证折上测得，而案例研究进行到本笔记本时，这些验证折已经被反复查看过多次。
#
# **下一步**：[`08_dl_nlinear`](08_dl_nlinear.ipynb) 介绍四个序列模型中的第一个。它改变的是模型看到的输入，模型本身的灵活程度并未改变。此前拟合的所有模型在每个决策分钟都只读取一行汇总特征；NLinear 则读取每个特征在过去几分钟的取值，并将整个窗口映射为一个预测值。特征近期的变化轨迹是否包含那行汇总特征未能体现的信息，与本笔记本所回答的是两个不同的问题。
