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
# <a id="crypto-perpetuals-400-candidate-models-from-two-validation-years"></a>
#
# # 加密货币永续合约：用两年验证数据评估 400 个候选模型
#
# [`06_linear`](06_linear.ipynb) 考察了惩罚项对这样一组特征的影响：各个特征都是同一个经济量的不同度量，即永续合约相对于现货的溢价。沿着 L1 正则化路径，最终只剩下一列特征，排序也不再变化。梯度提升面对同一组特征，却受到另一种约束：树根据特征列进行分裂，而不为各列分配权重。面对一组几乎重复的列，树可以接连选用溢价的不同度量进行分裂。这样就能把训练窗口内的情况刻画得非常细致，却没有增加任何信息。
#
# 这种拟合能细致到什么程度，取决于三个因素，本笔记本对三者都做了调整：
#
# - **模型容量**，由 `num_leaves` 设定，决定一棵树最多能把特征空间划分成多少个区域。
# - **损失函数**，决定怎样衡量“预测错了多少”。平方误差按误差的平方衡量每个观测的损失，绝对误差和 Huber 损失则不按这一规则处理所有误差。加密货币八小时收益率的尾部足够厚，因此选择哪种损失函数会有实质影响。
# - **何时停止**，由树的数量决定。提升模型在每次迭代后都可以用于预测，因此本笔记本对每种配置都在其训练过程中的十个节点上评分。
#
# **算一算候选模型的数量，就知道为什么这份笔记本值得细读。** 在声明的四个标签中，两个收益率期限各有十五种配置，两种方向划分各有五种配置，共四十种。每种配置有十个检查点，合计 400 个候选模型。在九个案例中，本案例可用的历史数据也最短：`05_evaluation` 根据现有的、流动性充足时期的资金费率数据划出了两个前推验证折。因此，这 400 个数值中的每一个都只用两年的验证数据测得，而市场结构在这两年间还发生了变化。仅仅增加搜索中的候选数量，就会让最优者看起来更出色，即使数据本身没有为它提供更多依据。这里恰好是候选模型多，而评判每个模型的证据少。
#
# 模型在同一标签内比较。一个候选模型由（标签、配置、检查点）这一三元组确定。下文不会把收益率模型和方向模型放在一起排名，仿佛二者在争夺同一席位。跨标签比较的是各自的网格能达到什么水平。
#
# **学习目标。** 学完本笔记本后，你将能够：
#
# - 读懂声明的梯度提升网格，说明每种配置调整了什么。
# - 解释为什么提升模型在每个检查点各产生一个结果，而线性模型总共只产生一个结果，以及这对候选模型计数有何影响。
# - 读懂样本外信息系数随树的数量变化的学习曲线，判断看似明显的峰值究竟是转折点，还是十个含噪读数中的最高值。
# - 说明损失函数的选择为何体现了对标签分布尾部的判断，并将其与基于排名的指标所看重的预测表现联系起来。
# - 根据结果是从多少个候选模型中得到的、有多少验证数据支撑它来评价结果，而不只看它在表中的名次。
#
# **书中参考章节**：第 12 章第 12.2 节（GBM 库）和第 12.3 节（如何为提升模型调参）。第 6 章第 6.7 节（搜索计数与运行日志）介绍了本笔记本写入的运行日志，第 6.8 节介绍了这个网格带来的多重检验问题。
#
# **先决条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已确定前推验证折，[`06_linear`](06_linear.ipynb) 已拟合供本笔记本比较的线性模型集合。
#
# **写入内容**：每种配置对应一次训练运行，每个配置与检查点组合对应一套完整的验证预测。结果写入 `run_log/registry.db` 以及 `run_log/training/` 和 `run_log/predictions/` 目录，归入一个有名称的模型集合。
# [`13_backtest`](13_backtest.ipynb) 读取该集合，根据验证期回测的夏普比率进行选择。**模型选择在回测笔记本中进行，本笔记本不做选择。**

# %%
# 中文说明
# 在前推验证各折上拟合已声明的加密货币永续合约梯度提升模型集合。
"""Fit the declared crypto perpetuals gradient boosting population on the walk-forward folds."""

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from case_studies.research import (
    declared_labels,
    load_model_configs,
    model_requests,
    narrows_declared_catalog,
    open_study,
    primary_label,
    resolved_model_plan,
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
POPULATION_NAME = ""
# 已发布版本所替代的上一代 `crypto_perps_funding-gbm-validation-v1`。
# `OfficialPopulation.create` 将 `supersedes` 纳入快照哈希的计算，因此运行时若传入 None，
# 算出的哈希就会与登记记录不符，运行也会被拒绝。这曾导致本笔记本
# 无法使用自己的注册表运行。该值是在 2026-08-22 运行时传入的，
# 此后没有留下记录，因此已提交的源代码无法复现它所发布的模型集合。
# 经与 `official_populations` 核对，`178c8b6cef03` 是当前一代，
# 它替代了 `32770bf22544`。重新运行会再次算出 `178c8b6cef03`，匹配成功后
# 直接返回现有集合，无须重新拟合。
# 此处留空，并保持为空。为在阶段 04 重建留出集，注册表已重置，
# 因此下列每个名称都是首次发布，没有上一代需要替代。
# 只有当重新运行改变了已有名称下的成员时，才需要声明替代关系：注册表拒绝登记时
# 会打印名称和哈希，随后由共享解析器解析该声明，而不直接传入哈希，
# 因为读者新克隆的仓库中没有可供替代的上一代。
SUPERSEDES_POPULATION: str = ""

# %%
study = open_study(
    "crypto_perps_funding", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None
)

# %% [markdown]
# <a id="1-which-labels-and-which-models"></a>
#
# ## 1. 使用哪些标签和模型
#
# 这里拟合的标签与线性模型笔记本相同，理由也一样：两个模型家族使用完全相同的目标、验证折和特征进行比较，这样结果的差异就来自模型家族本身。这里拟合全部四个标签，而不只拟合一个，也能进一步检验线性模型笔记本的发现：在输入相同的情况下，按八小时涨跌方向对合约排序，远比按涨跌幅度排序容易。

# %%
declared_labels(study, "gbm")

# %% [markdown]
# 每个标签的配置清单位于 `config/training/{label}.yaml`，其中 `gbm:` 下列出了有名称的配置，每项都对应 `case_studies/config/lgb/` 中的一项预设。每个收益率标签声明了十五种配置，来自两个维度的组合。方向标签的清单较短，因为收益率网格中的部分配置没有对应的分类器配置。
#
# - **五种容量设置。** `default` 使用库默认的叶节点数，其余设置分别固定为 7、15、31 和 63。叶节点数直接决定单棵树能把特征空间划分得多细。对于这样一组高度冗余的特征，调整容量有一个特别的作用：由于溢价的许多度量几乎相同，较深的树可以接连选用不同度量进行分裂，把训练窗口内的情况刻画得很细，却没有增加信息。
# - **三种目标函数。** `mse` 最小化平方误差，`mae` 最小化绝对误差。`huber` 在残差较小时表现得像平方误差，残差幅度超过阈值后则表现得像绝对误差。阈值根据各折自身标签的离散程度确定。
#
# 所有配置都使用相同的学习率，运行相同次数的提升迭代，因此网格可以单独考察容量和损失函数的影响，不会混入训练长度的影响。

# %%
configs = load_model_configs(
    study,
    "gbm",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都能缩小拟合范围。范围缩小后，本次运行声明的成员就与标准集合不同。集合一经写入便不可更改，因此这类运行必须用自己的名称发布。否则，在新工作区中，不完整的快照会被登记在标准集合的名称下；如果完整集合已经存在，注册表则会拒绝登记。将加载的各行与完整的声明目录比较，就能发现任一参数造成的范围缩减，并在此处指出原因，不必等到几个单元格之后才看到有关哈希的提示。

# %%
if narrows_declared_catalog(study, "gbm", configs) and not POPULATION_NAME:
    raise ValueError(
        f"this run declares {configs.height} label-configuration pairs, which is not the "
        "complete declared catalog, so it cannot publish the canonical population; pass "
        "POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明与数据绑定
#
# 解析时会读取标签和特征文件，计算各折边界，确定每次拟合后必须对哪些行进行预测，并为所有依赖数据的参数算出实际取值。Huber 损失的阈值就是一例：它取训练标签标准差的一定比例，因此每折的阈值不同，要用该折自己的数据算出。
#
# 此处尚未拟合任何模型，可以先检查计划。需要核对四项：
#
# - **`feature_count`、`eligible_entities` 和 `eligible_rows` 各自在所有行中的取值一致。** 如果某一行有差异，说明这项配置的评估样本与相邻配置不同。
# - **`folds` 在各行取值相同**，且等于前推验证的划分次数。
# - **`validation_start` 和 `validation_end` 界定了开发样本的范围**，末尾留出的数据完全不可见。
# - **`checkpoints` 是这份计划与线性模型计划的不同之处。** 它表示每种配置将为多少个训练状态发布预测。用它乘以行数，即可得到本笔记本即将创建的候选模型数。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    preview_reductions=PREVIEW_REDUCTIONS,
)
resolved = tuple(request.resolve() for request in requests)

plan = resolved_model_plan(resolved)
plan.select(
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
# `run_model_population` 拟合每个已解析请求指定的模型。对于每个请求，它逐折执行以下操作：
#
# 1. 取出该折训练窗口内的数据行，
# 2. 将设计矩阵转换为 LightGBM 使用的数值精度，保留缺失值。树会把缺失值送入相应的分支，此处若用中位数填补，就等于向模型提供一个从未实际观测到的值，
# 3. 按声明的迭代次数拟合提升模型，
# 4. 在每个检查点，仅用截至该次迭代已构建的树，对该折的验证数据行进行预测。
#
# 正是第 4 步让一次拟合产生多个结果。对每个检查点，将各折的预测拼接成一条覆盖整个验证期的序列。每条序列都单独登记为一套预测，并有自己的标识。
#
# 有两种方式可以把配置网格交给运行器，本笔记本采用第一种。**先解析每个请求再提交**，会固定该配置使用的各折，因此运行器逐个执行请求，每个请求分别准备自己的各折数据。**提交尚未解析的请求**，则可让该模型家族的批量运行器在外层遍历各折，在内层遍历各配置，整个网格的每折数据只需准备一次。
#
# 正因为先做了解析，上面的计划表才描述了实际将执行的运行，而不只是意图：表中列出的 `feature_count`、`eligible_rows` 和各折边界，就是拟合时会使用的值，可在任何拟合开始前核对。批量执行方式使用占位折制定计划，无法显示这些实际值。它的好处是每折只需准备一次，无须为每种配置重复准备。如果一套准备好的折数据大到重复持有多份会成为瓶颈，这一点就很有价值。由十九个永续合约组成的面板还没有这个问题。
#
# **此次调用发布的是一个模型集合**：它在首次拟合前就把即将生成的各套预测记入一份有名称、不可更改的清单。运行结束后，清单中的每个成员都必须存在且完整，下游比较的对象由此有了明确界定。
#
# **一个集合涵盖所有标签**，因为一次运行就拟合所有标签。集合一经写入便不可更改，因此，如果笔记本每次只拟合一个标签，却始终使用同一名称，那么第一个标签能成功发布，第二个就会被拒绝。将它们一起拟合，才能用一个名称代表声明的整个集合。

# %%
population_name = POPULATION_NAME or "crypto_perps_funding-gbm-validation-v1"
# 这项声明要先解析，不能直接传入。它属于已提交的源代码，必须适用于笔记本自身无法区分的三种情况：
# 读者新克隆仓库时，Git 会忽略 `run_log/`，而 `create` 会拒绝创建声称要替代已有版本的第一代；
# 作者重新运行时，当前生效的一代正是这项声明生成的，传入该哈希会重新算出同一代的哈希；
# 重新拟合时，声明指向最新一代。`supersedes_for_run` 会处理
# 这三种情况，也会考虑执行级别：预览会随工作区一起丢弃，
# 没有需要延续的版本沿革。
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=supersedes_for_run(
        study,
        population_name=population_name,
        declared=SUPERSEDES_POPULATION,
        execution_tier=EXECUTION_TIER,
    ),
)

# 显示文字：已拟合 `{len(execution.runs)}` 种配置
print(f"{len(execution.runs)} configurations fitted")
# 显示文字：模型集合 `{population.name}`：`{len(population.members)}` 套预测
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 原样重新运行本笔记本，只需花读取数据的时间。运行器会根据输入重新推导所有标识，注册表中已有匹配的记录，因此会直接返回已保存的结果，无须重新拟合。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志为只读。要添加运行记录，请指定工作区打开本研究。工作区保存自己的注册表和运行产物，并读取相同的标签与特征：
#
# ```python
# study = open_study("crypto_perps_funding", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "gbm", labels=["fwd_ret_8h"], config_names=["leaves_15_huber", "leaves_31_huber"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-gbm-v1")
# ```
#
# 使用 `CONFIG_NAMES` 可以只拟合清单中声明的部分配置。要拟合新配置，请在 `case_studies/config/lgb/leaves_127_huber.yaml` 添加预设，并将 `leaves_127_huber` 列入该标签清单的 `gbm:` 下。修改已有预设会改变该配置的标识，因此其结果会登记为新的一行，与旧行并存。
# 其余细节见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 运行结果
#
# 每个配置与检查点组合占一行。`ic_mean` 是**信息系数**：在每个验证时间点，先按模型预测给合约排序，再按合约随后实际取得的收益率排序，计算这两个排名的相关系数，最后在整个验证期内对相关系数取平均。
#
# `auc_mean_daily` 从分类器的角度评估同一批预测。在每个验证时间点，把上涨合约与下跌合约两两配对，计算模型排序正确的配对所占的比例，再在整个验证期内取平均。用抛硬币的方式随机排序，预期能排对一半。这一指标和 `ic_mean` 都是先在每个时间点内计算，再跨时间取平均，因此二者回答的是同一个问题。
#
# `auc_n_days` 小于 `ic_n_days`，差距源于指标的定义，并非数据有问题。每一对都需要一个上涨合约和一个下跌合约，因此当整个横截面的合约同涨或同跌时，该时间点的 AUC 没有定义，而秩相关系数仍然有定义。在这里，2,189 个时间点中有 540 个因此无法计算 AUC。`full_coverage` 仅指 `ic_n_days`。
#
# 结合两项指标，可以回答单看其中任何一项都无法回答的问题。这些模型有的拟合下一期收益率的大小，有的拟合其正负：`fwd_dir_8h` 与 `fwd_ret_8h` 采用相同期限的同一收益率，只是按方向划分类别，而 `fwd_dir_8h_3c` 将其划分为三类。本次运行拟合全部四个标签，因此两种目标设定出现在同一目录中，使用完全相同的验证折和特征。哪种设定适合这些数据，单凭推理无法定论：平方误差会让模型把容量集中在幅度最大的收益率上，而加密货币资金费率策略的收益率又具有厚尾特征。为每个模型同时计算这两项指标，就可以直接比较。`06_linear` 做过这一比较，发现按方向划分后排序容易得多。下文将对梯度提升模型家族再做一次比较。
#
# 表格先按标签、再按 IC 排序。每个标签分组的首行，正是本笔记本要说明的陷阱。一个标签的首行是从“配置数乘以十个检查点”这么多个结果中取出的最大值。若将它视为单次实验的结果，就会把选择停止点带来的提升也归功于模型。下文会先衡量这部分贡献有多大，再根据排名作出判断。
#
# 覆盖情况以各标签自身可评分的最大时间点数为准，因为不同标签的可评分时间点数不同：越接近数据末尾，24 小时标签越早失去完整的前瞻窗口，八小时标签则可以再往后延伸。若统一使用全局最大值，整个 24 小时标签都会因与模型无关的原因被标记为不完整。方向标签不受影响，因为计算其 IC 时使用连续收益率，而非二元编码，所以它们的 `ic_n_days` 与 `fwd_ret_8h` 相同。如上所述，所有合约方向一致的时间点影响的是 AUC 的覆盖率。

# %% tags=["results"]
catalog = execution.catalog_rows.select(
    "config_name",
    "label",
    "complete",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "auc_mean_daily",
    "auc_n_days",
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
# 如果拟合了主标签，就把它的面板放在最前面。如果只拟合部分标签且未包含主标签，
# 就根据实际拟合的标签安排面板顺序。
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
order_label = panel_labels[0]
# 统计 (label, config_name) 组合数，不能只统计 config_name：两个收益率标签都声明了相同的十五个回归配置名称，
# 只数名称会使打印出的数量对不上。
# 显示文字：`{catalog.height}` 个候选模型：`{catalog.select('label', 'config_name').n_unique()}` 个标签与配置组合
print(
    f"{catalog.height} candidate models: "
    f"{catalog.select('label', 'config_name').n_unique()} label-configuration pairs"
)
# 显示文字：每个组合有 `{catalog.n_unique('checkpoint_value')}` 个检查点，共涉及 `{len(panel_labels)}` 个标签
print(f"at {catalog.n_unique('checkpoint_value')} checkpoints each, on {len(panel_labels)} labels")
catalog.select(
    "label",
    "config_name",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "auc_mean_daily",
    "auc_n_days",
    "full_coverage",
).head(15)

# %% [markdown]
# <a id="what-more-trees-do"></a>
#
# ### 增加树的数量有何影响
#
# 每条曲线显示一种配置的样本外 IC 如何随树的增加而变化。设置多个检查点正是为了绘制这张图，它能区分仅凭训练结束时的一个数值无法区分的两种情况。
#
# 先升后降的曲线在两端之间存在一个最优点：起初模型仍在学习，随后开始以牺牲验证折上的表现为代价去拟合训练窗口。若曲线始终在零附近无趋势地波动，则模型从一开始就没有什么可学，最高点只是噪声恰好达到峰值的位置。区分二者很重要，因为两种情况都能产生看起来相当不错的最大值。

# %%
curves = catalog.filter("full_coverage").sort("label", "config_name", "checkpoint_value")
objectives = {
    "mse": COLORS["blue"],
    "mae": COLORS["amber"],
    "huber": COLORS["copper"],
    "binary": COLORS["slate"],
    "multiclass": COLORS["recede"],
}


def objective_of(name: str) -> str:
    # 中文说明
    # 从已声明的配置名称中读出目标函数。
    #
    # 收益率标签的清单列出三种回归损失，方向标签的清单列出两种分类损失。
    # 遇到无法识别的后缀时，有意选择抛出异常：如果使用默认值，分类器就会被标上平方误差的颜色，
    # 让读者以为图中展示了某种损失函数的效果，
    # 而训练时根本没有使用过该损失函数。
    """Read the objective out of a declared configuration name.

    The return menus name three regression losses and the direction menus two classification
    ones. Raising on an unrecognised suffix rather than defaulting is deliberate: a default would
    colour a classifier as squared error and the chart would read as a claim about a loss function
    that was never fitted.
    """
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
legend_shown: set[str] = set()
for row, label in enumerate(panel_labels, start=1):
    panel = curves.filter(pl.col("label") == label)
    for config_name in panel.get_column("config_name").unique(maintain_order=True):
        series = panel.filter(pl.col("config_name") == config_name)
        objective = objective_of(config_name)
        # 每种目标函数只设一个图例项。若按配置列出，名称会在四个面板中反复出现，
        # 图例比整张图还高，而它需要说明的只有颜色的含义。
        first_of_objective = objective not in legend_shown
        legend_shown.add(objective)
        fig_curves.add_trace(
            go.Scatter(
                x=series.get_column("checkpoint_value").to_list(),
                y=series.get_column("ic_mean").to_list(),
                mode="lines",
                name=objective,
                legendgroup=objective,
                showlegend=first_of_objective,
                line=dict(color=objectives[objective], width=1.5),
                opacity=0.75,
            ),
            row=row,
            col=1,
        )
    fig_curves.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    # 显示文字：平均 IC（验证期）
    fig_curves.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
# 显示文字：提升迭代次数（保留的树数）
fig_curves.update_xaxes(title_text="Boosting iterations (trees kept)", row=len(panel_labels), col=1)
# 显示文字：各目标函数和标签的验证期 IC 随提升迭代次数的变化
fig_curves.update_layout(
    title="Validation IC against boosting iteration, by objective and label",
    height=300 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
    legend=dict(title_text="Objective", font=dict(size=10)),
)
# 显示文字：上下排列的折线图显示验证期平均信息系数如何随提升迭代次数变化。每个标签一个面板，每种配置一条线，按目标函数着色：收益率标签中，蓝色代表平方误差，琥珀色代表绝对误差，铜色代表 Huber 损失。每个方向标签的清单只声明一种目标函数，因此各用一种颜色。每个面板都用虚线标出零线，几乎所有曲线都保持在零线上方，只有一条平方误差曲线在后期检查点略低于零。在两个收益率面板中，从最初的几个检查点起，铜色的 Huber 曲线就位于整组曲线的上沿，蓝色的平方误差曲线位于下沿，两组明显分开。四个面板中的大多数曲线都在早期达到最高点，之后大致走平或缓慢下降。
show_plotly_with_alt(
    fig_curves,
    "Stacked line charts of mean validation information coefficient against boosting iteration, "
    "one panel per label, with one line per configuration coloured by objective: blue for squared "
    "error, amber for absolute error, copper for Huber on the return labels, and a single colour "
    "for each direction label, whose menu declares one objective. Each panel carries a dashed zero "
    "line and almost every line in every panel stays above it, one squared-error line dipping "
    "just below at the later checkpoints. In the two return panels the copper Huber lines sit at "
    "the top of the band and the blue squared-error lines at the bottom, separated from the first "
    "checkpoints onwards. Across all four panels most lines reach their highest point early and "
    "drift sideways or down after it.",
)

# %% [markdown]
# 仅凭一页彼此重叠的曲线，很难判断它们有无趋势、趋势朝向何方。下表对每种配置计算最后一个检查点的 IC 减去第一个检查点的 IC，并记录最佳检查点是否位于两端之间。表中列出了峰值位于内部的配置数，但不据此推断趋势：一种配置的十个读数来自同一个不断增加树的模型，因此即使完全没有趋势，这类路径的最大值出现的位置也往往集中在两端。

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
        median_peak_checkpoint=pl.col("peak_checkpoint").median(),
    )
    .sort("label")
)
trees_effect

# %% [markdown]
# <a id="whether-the-loss-function-is-what-separates-them"></a>
#
# ### 差异是否来自损失函数
#
# 曲线按目标函数着色，因为有一个具体机制可以解释这个维度上的差异。如果厚尾主导了平方误差模型的拟合，三种颜色的曲线就应当分开，而且随着树的数量增加，间距应当更大，因为每棵新增的树都拟合此前各棵树留下的残差。
#
# 下图只取每种配置的最终状态，省去检查点这一维度，让所有配置都在相同的训练长度下比较。这种比较无须事后作任何选择。

# %%
final = (
    catalog.filter(pl.col("checkpoint_value") == pl.col("checkpoint_value").max().over("label"))
    .filter("full_coverage")
    .with_columns(objective=pl.col("config_name").map_elements(objective_of, return_dtype=pl.Utf8))
    .sort(["label", "ic_mean"], descending=[False, True])
)
final_iteration = int(final.get_column("checkpoint_value").max())
config_order = (
    final.filter(pl.col("label") == order_label)
    .sort("ic_mean", descending=True)
    .get_column("config_name")
    .to_list()
)

fig_obj = make_subplots(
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
    fig_obj.add_trace(
        go.Bar(
            x=panel.get_column("config_name").to_list(),
            y=panel.get_column("ic_mean").to_list(),
            marker_color=[objectives[value] for value in panel.get_column("objective")],
        ),
        row=row,
        col=1,
    )
    fig_obj.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    # 显示文字：平均 IC（验证期）
    fig_obj.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
# 显示文字：配置（按 `{order_label}` 上的验证期 IC 排序）
fig_obj.update_xaxes(
    categoryorder="array",
    categoryarray=config_order,
    tickangle=-45,
    title_text=f"Configuration (ordered by validation IC on {order_label})",
    row=len(panel_labels),
    col=1,
)
# 显示文字：各目标函数和标签在最后一次迭代时的验证期 IC
fig_obj.update_layout(
    title="Validation IC at the final iteration, by objective and label",
    height=300 * len(panel_labels),
    width=1000,
    showlegend=False,
    margin=dict(t=90),
)
# 显示文字：上下排列的柱状图展示最后一次提升迭代时的验证期平均信息系数，每个标签一个面板，按目标函数着色。所有面板中的每根柱都在零值虚线上方。各面板的配置顺序相同，依据是它们在 `{order_label}` 上的排名。收益率标签与方向标签声明的配置清单没有交集，因此每个面板只占用横轴上属于自己的部分，其余位置留空。在两个收益率面板中，同色柱各自成组，没有交错：铜色的 Huber 损失柱排在左侧，琥珀色的绝对误差柱居中，蓝色的平方误差柱排在右侧。两个方向面板各自只声明一种目标函数，因此各用一种颜色，柱的排列顺序就是容量设置的顺序。
show_plotly_with_alt(
    fig_obj,
    "Stacked bar charts of mean validation information coefficient at the final boosting "
    "iteration, one panel per label, coloured by objective. Every bar in every panel is above the "
    f"dashed zero line. The configurations are in the same order in each panel, that order being "
    f"their ranking on {order_label}; the return labels and the direction labels declare disjoint "
    "menus, so each panel fills its own part of the axis and leaves the rest empty. In the two "
    "return panels the colours group rather than interleave, with copper Huber bars at the left "
    "of the ranking, amber absolute-error bars in the middle and blue squared-error bars at the "
    "right. The two direction panels declare one objective each, so they are single-coloured and "
    "their bar order is the capacity ordering.",
)

# %% [markdown]
# 上图通过颜色呈现的结论，在这里用数字表示：对每个标签，列出最后一次迭代时每种目标函数的平均 IC、最佳 IC，以及最终 IC 高于零的配置数。在收益率具有厚尾的案例中，Huber 损失的 IC 最高，绝对误差次之，平方误差最低。

# %% tags=["results"]
objective_summary = (
    final.group_by("label", "objective")
    .agg(
        configurations=pl.len(),
        mean_ic=pl.col("ic_mean").mean(),
        best_ic=pl.col("ic_mean").max(),
        above_zero=(pl.col("ic_mean") > 0).sum(),
    )
    .sort(["label", "mean_ic"], descending=[False, True])
)
objective_summary

# %% [markdown]
# <a id="what-each-label-reached-and-what-its-tails-look-like"></a>
#
# ### 各标签的 IC 达到什么水平，分布的尾部又有多厚
#
# 下一节将用到两张表。第一张列出每个标签在最后一次迭代时的最高和最低 IC，用来检验线性模型笔记本关于收益率幅度与方向的发现，在另一类模型上是否仍然成立。
#
# 第二张表给出各标签的尾部厚度，因为损失函数之所以会影响排序指标，通常可以从分布尾部找到原因。用平方误差拟合时，残差按其平方计入损失，因此一个极端观测值对拟合结果的影响可能超过许多个普通观测值，而排序指标并不奖励模型对这个极端值的追逐。超额峰度直接衡量尾部厚度：正态分布的超额峰度为零，数值越大，意味着方差中来自罕见大幅波动的部分越多。应当先计算这个指标，再用尾部厚度解释结果。
#
# 每个标签的数据行都截取到各自的 `validation_end`，这是为该标签确定拟合方案时所用的开发样本截止点。磁盘上保存的数据一直延伸到整个数据集的末尾。如果用全部数据计算，就会在验证阶段的笔记本中引入一个部分依据留出集实际结果算出的统计量。

# %% tags=["results"]
horizons = (
    final.group_by("label")
    .agg(
        configurations=pl.len(),
        best_config=pl.col("config_name").sort_by("ic_mean", descending=True).first(),
        best_ic=pl.col("ic_mean").max(),
        worst_ic=pl.col("ic_mean").min(),
        above_zero=(pl.col("ic_mean") > 0).sum(),
    )
    .sort("label")
)
horizons

# %% tags=["results"]
development_end = dict(plan.group_by("label").agg(pl.col("validation_end").max()).iter_rows())
# 只考察连续标签。`fwd_dir_8h` 有两个取值，`fwd_dir_8h_3c` 有三个取值。原文称，无论数据如何，两点分布的超额峰度都是 -2，因此若在表中报告这两个标签的超额峰度，所得数字反映的是编码方式，而非市场。
#
# 译注：两点分布仅在两个取值等概率时才有 -2 的超额峰度，此时普通峰度为 1。若两个取值的概率不同，超额峰度会随类别比例变化。三分类标签也不属于两点分布。
continuous_labels = [
    label for label in panel_labels if study.labels.get(label).definition.task_type == "regression"
]
tails = pl.DataFrame(
    [
        {
            "label": label,
            "development_end": development_end[label],
            "rows": measured.height,
            "excess_kurtosis": measured.get_column(label).kurtosis(),
        }
        for label in continuous_labels
        for measured in [
            pl.read_parquet(study.labels.get(label).path)
            .filter(pl.col("timestamp") <= development_end[label])
            .drop_nulls(label)
        ]
    ]
)
tails

# %% [markdown]
# <a id="how-much-the-checkpoint-moves-a-configuration"></a>
#
# ### 检查点对同一配置的 IC 有多大影响
#
# 对每个配置与标签的组合，计算一个数：该配置在其十个检查点上的 IC 极差。选取停止点究竟值得仔细权衡，还是实际上由噪声决定，就看这个量。如果同一配置的 IC 在训练过程中的变化比不同配置之间的差异还大，那么主导排名的就是检查点，而非模型。
#
# 下表将其归结为每个标签下的一组比较：一边是固定训练长度时各配置之间的 IC 极差，另一边是先对每个配置计算其各检查点上的 IC 极差，再取这些极差的中位数。比值接近一，意味着选择配置和选择停止点对结果的影响相当。随后列出每个标签下跨检查点 IC 极差最大的五个配置。

# %%
spread = (
    curves.group_by("label", "config_name")
    .agg(
        ic_min=pl.col("ic_mean").min(),
        ic_max=pl.col("ic_mean").max(),
        ic_final=pl.col("ic_mean").filter(pl.col("checkpoint_value") == final_iteration).first(),
    )
    .with_columns(checkpoint_range=pl.col("ic_max") - pl.col("ic_min"))
    .sort(["label", "checkpoint_range"], descending=[False, True])
)
comparison = (
    final.group_by("label")
    .agg(across_configurations=pl.col("ic_mean").max() - pl.col("ic_mean").min())
    .join(
        spread.group_by("label").agg(within_one_configuration=pl.col("checkpoint_range").median()),
        on="label",
    )
    .with_columns(ratio=pl.col("across_configurations") / pl.col("within_one_configuration"))
    .sort("label")
)
comparison

# %% tags=["results"]
spread.group_by("label", maintain_order=True).head(5)

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 值得注意的结果
#
# **线性模型笔记本发现，预测收益率幅度与预测方向的排序表现相差很大。这是线性模型家族的特性，并非这些标签的特性。** `06_linear` 在根据 `fwd_ret_8h` 划分的方向标签上取得的 IC，比在收益率本身上高出一个数量级，于是得出结论，认为收益率的正负要容易排序得多。逐行查看这里 `horizons` 表中的 `best_ic` 列：收益率标签与方向标签的最佳 IC 落在同一范围内，而且每个标签的所有配置的 IC 都大于零。一旦模型能够根据一个特征的取值来利用另一个特征，这两种目标定义就取得了相近的结果。线性模型网格衡量出来的，是它自身难以利用这组特征对收益率幅度排序，并不能据此断定在这一预测期限内什么可以预测。之所以能修正原来的结论，是因为两份笔记本现在都拟合全部四个标签。如果每次运行只拟合一个标签，比较所需的两部分结果就会分散在不同运行中，无法直接对照。
#
# **对于收益率标签，损失函数是影响结果的主要因素，按损失函数分组后，各组几乎泾渭分明。** `objective_summary` 显示，在两个收益率标签上，Huber 损失都排第一，绝对误差第二，平方误差最后。图中各组曲线上下分层，几乎没有交错。与其他一些案例不同，这里的尾部统计表支持通常的解释：`fwd_ret_8h` 的超额峰度约为 25，`fwd_ret_24h` 的超额峰度则远高于此。平方误差按每个观测值的误差平方计入损失，因此拟合主要受最大幅度的波动支配。信息系数是秩相关系数，只关心次序，不关心幅度，因此更准确地预测极端值的幅度本身并不能提高这一指标。**选择目标函数，就是在判断哪些误差更重要，而平方误差所看重的，恰好是这一指标并不奖励的。** 两个方向标签的配置清单各自只声明了一种目标函数，改变的只有模型容量，因此相应的子图单独反映了叶节点数的影响，无法说明损失函数的影响。
#
# **大多数配置很早就达到峰值，随后缓慢下降。** `trees_effect` 显示，网格总共运行 500 次迭代，按标签统计，峰值检查点的中位数落在第 100 或第 150 次迭代。对于每个标签，各配置从首个到末个检查点的 IC 变化量的中位数均为负。这组特征只是对同一个量的多种测量，因此这样的结果符合预期：可供发掘的独立结构不多，后续的树用于分裂的特征列，与已经用过的列几乎相同。就这批数据而言，这些预设配置给出的迭代次数偏多，缩短训练过程的损失不会很大。表中列出了峰值出现在两个端点之间的配置数，但这里并不以此为证据。一个配置的十个检查点对应的是同一个模型，只是树逐渐增多；要解读这条路径上最大值的位置，还需要一个参照基准，而本笔记本没有计算它。
#
# **检查点的选择仍会改变结果，其影响介于模型选择影响的三分之一与三分之二之间。** 比较表将固定训练长度时不同配置间的 IC 极差，与各配置在自身十个检查点上的 IC 极差的中位数相比。对每个标签，前者都是后者的几倍，倍数在个位数中偏低。因此，停止点的影响虽小于模型选择，却不能忽略。表中排名第一的结果，仍然是从配置数乘以十个检查点这么多个结果中取出的最大值。固定迭代次数的图则无需事后挑选即可比较。
#
# **要记住的数字是两个验证折。** 以上每个判断都建立在两个验证年份上，其间市场结构发生了变化，而得出这些判断的搜索涵盖 400 个候选模型。候选模型多、数据少，正是在这种情况下，即使出于与数据无关的原因，最佳模型也可能显得很有说服力。这里测到的是短样本上的中等效应，并非精确测得的微小效应。如实概括结果时，应着眼于效应的方向，而非幅度。[`12_model_analysis`](12_model_analysis.ipynb) 会把各模型家族的搜索规模一并纳入考量。
#
# **在每个标签上，梯度提升都比线性模型的惩罚参数网格找到了更多预测信号。** 在线性模型笔记本中，收益率标签上各配置的 IC 都接近零，L1 正则化路径最后只保留了一个波动率特征列。这里的每个配置在训练结束时 IC 都为正；对于收益率标签，即使是表现最弱的配置，也超过了线性模型家族的最佳结果。树可以根据一个特征的取值对另一个特征做进一步划分。在这组特征上，这种能力似乎带来了对相同特征列求加权和所无法获得的预测价值。
#
# **到这里还没有进行任何筛选。** IC 衡量预测能否正确排列合约，却不能说明按这些预测交易的策略在计入成本和资金费后能否盈利。在这里，两者的差别尤其大，因为无论价格如何变动，持仓者都会收取或支付资金费这笔现金流，所以即使对价格的预测有误，头寸仍可能盈利。[`13_backtest`](13_backtest.ipynb) 将根据验证期回测的夏普比率，从刚刚发布的候选模型集合中进行筛选，检查点也是筛选对象的一部分。
#
# **已知局限。** 只有两个验证折，其中一个还很短。IC 是各时间戳上秩相关系数的平均值，没有针对相互重叠的八小时收益率所产生的序列依赖进行调整，因此只能用作诊断指标，不能用作统计检验。它也没有附带可用于判断各配置之间是否存在差异的区间估计。网格在固定学习率下改变模型容量和损失函数。此外，所有数值都来自验证折，而案例研究进行到本笔记本时，这些验证折已经被反复查看过多次。
#
# **下一步**：[`08_tabular_dl`](08_tabular_dl.ipynb) 将用专为表格数据设计的神经网络考察同一问题。值得关注的是，该网络是否也偏好相同的损失函数。如果这里不同目标函数的表现之所以分化，是由分布尾部造成的，那么用相同目标函数拟合另一类模型时，应当也会看到相同的分化。
