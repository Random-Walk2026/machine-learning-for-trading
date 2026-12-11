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
# <a id="crypto-perpetuals-a-design-matrix-that-is-mostly-one-number"></a>
#
# # 加密货币永续合约：设计矩阵中的多数列都在衡量同一个量
#
# 永续期货没有到期日，因此没有什么机制迫使其价格向现货价格收敛。交易所采用**资金费率**来调节价差：当永续合约的交易价格高于现货价格时，多头向空头付款，价差越大，付款金额越高。这个价差就是**溢价**，也是本案例研究的核心变量，大部分特征都由它构建。超过半数的列名含有 `premium`：这些列分别衡量溢价水平、六种期限的变动、四种期限的波动率、两个窗口的 z 分数、三个窗口的分位位置，以及溢价的排名和横截面 z 分数。另有六列描述由溢价产生的资金费率。其余列包括少数几个波动率估计值和两个市场状态概率。
#
# 因此，这个设计矩阵的问题不只是共线性：它用多种方式衡量同一个经济量，只有少数列描述其他量。这使它成为九个案例中最能看清惩罚项实际作用的一个。**正则化**在拟合目标中加入对系数大小的惩罚，两种形式的惩罚在这里产生了相反的作用。**Ridge** 将权重分散到整组溢价特征上，近似于对同一个量的多种度量取平均。**Lasso** 只保留少数列，将其余列的系数置零。对于一组几乎重复的特征，这意味着要在携带相同信息的度量之间作出选择；随着惩罚增强，最终整组特征都会被舍弃。
#
# 这里用两折，而非八折：流动性良好的永续合约可用的历史资金费率数据较短，`05_evaluation` 根据实际可用的数据安排前推验证，而不是为了方便而划分。以下每项结果都基于两个验证年度。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 阅读案例为某个标签声明的模型集合，说明每个名称对应哪种估计器和哪些超参数。
# - 将这些声明与磁盘上的数据关联起来，在拟合开始前检查所有配置是否都将使用相同的合约、日期和验证折进行评估。
# - 在前推验证的各折上拟合一组模型，并为每种配置发布一套完整的验证预测。
# - 读取一次运行保存的系数，沿 L1 惩罚路径统计非零系数的数量，并找出路径上只剩一列特征的位置。
# - 正确解读稳定为负的信息系数：这种关系确实存在，只是训练窗口中拟合出的方向与验证期实际收益体现的方向相反。
# - 运行自己的配置，将结果写入运行日志的私有副本，并在相同条件下与本书提供的配置比较。
#
# **书中参考**：第 11 章（机器学习流程）。第 6 章第 6.7 节（搜索记录与运行日志）介绍了本笔记本写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已完成前推验证的分折。
#
# **写入内容**：每种配置对应一条训练运行记录和一套完整的验证预测，写入 `run_log/registry.db` 以及 `run_log/training/` 和 `run_log/predictions/` 目录下，并归入一个命名的模型集合。[`13_backtest`](13_backtest.ipynb) 读取该集合，将每个成员与等权基准比较，并依据验证期回测的夏普比率进行选择。**选择在回测阶段进行，本笔记本不作选择。** 本笔记本按信息系数对配置排序，以展示正则化如何作用于一组冗余特征；这个排名不决定取舍。

# %%
# 中文说明
# 在前推验证的各折上拟合已声明的加密货币永续合约线性模型集合。
"""Fit the declared crypto perpetuals linear-model population on the walk-forward folds."""

import re

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from case_studies.research import (
    Result,
    declared_labels,
    load_model_configs,
    model_requests,
    narrows_declared_catalog,
    open_study,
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
SUPERSEDES_POPULATION: str = ""

# %%
study = open_study(
    "crypto_perps_funding", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None
)

# %% [markdown]
# <a id="1-which-label-and-which-models"></a>
#
# ## 1. 预测哪些标签，使用哪些模型
#
# 标签就是预测目标。本案例在 `config/setup.yaml` 中定义了四个标签。主标签 `fwd_ret_8h` 是决策时点之后一个资金费结算间隔的收益率。策略章节按这个期限交易，它也与实际支付资金费的时间一致。`fwd_ret_24h` 同样衡量收益率，但覆盖三个结算间隔。`fwd_dir_8h` 和 `fwd_dir_8h_3c` 是分类变体，预测变动方向，而非变动幅度。
#
# **本笔记本对每个已声明的标签都进行拟合。** 每个标签在 `config/training/{label}.yaml` 都有自己的训练配置清单，按模型族列出要为该标签拟合的各个配置名称。本笔记本拟合所有清单的并集。没有清单文件的标签没有声明任何配置，也就没有配置需要拟合。下面列出的是声明了线性模型的标签。
#
# 在一次运行中拟合全部四个标签，才能直接比较不同的预测方式。`fwd_ret_8h` 和 `fwd_dir_8h` 描述同一期限的同一次变动，一个取其幅度，一个取其方向。要判断方向是否更容易预测，需要比较用完全相同的特征和验证折拟合的两组模型。如果一次只运行一个标签，就得手动汇总各次运行的结果才能比较；在完成这项工作之前，四个标签中有三个虽然已经声明，却从未拟合。需要时，可用 `LABELS` 将运行范围限制为一个子集，默认范围是清单声明的全部配置。

# %%
declared_labels(study, "linear")

# %% [markdown]
# 清单中的每个名称都对应共享目录 `case_studies/config/{model_type}/` 中的一个预设文件，文件中保存着该配置的超参数。下表列出上述各标签的配置清单，并将每个名称解析为对应的估计器类及其实例化参数。方向标签的清单比收益率标签的短，因为收益率网格中的一些估计器没有对应的分类器。要更改运行的配置，请编辑清单或预设文件，无须修改本笔记本。
#
# 网格涵盖了两种形式的惩罚：
#
# - **Ridge** 惩罚各系数的平方和。它使相关特征的系数向彼此收缩，并保留所有特征，惩罚强度由 `alpha` 设置。网格中 `alpha` 的取值按十的幂次递增，跨越十个数量级，因为合适的取值取决于设计矩阵的尺度和共线性，而两者事先都不确定。
# - **Lasso** 惩罚各系数的绝对值之和，使部分系数恰好等于零，因此它不只是收缩系数，还会筛选特征。**ElasticNet** 结合了这两种惩罚。
#
# 这里用 `alpha_frac` 为 Lasso 和 ElasticNet 设定惩罚，而不直接指定惩罚强度。每一折都有一个惩罚阈值 $\alpha_{\max}$，即使所有系数都归零的最小惩罚强度，由该折自身的数据计算得出。`alpha_frac` 表示实际采用该阈值的几分之几。因此，同一个声明的 `alpha_frac` 在每一折上含义相同，而固定的绝对惩罚强度在不同折上的含义会不同。这也使 L1 网格可以解读为一条路径：各配置依次排列，越往后就越接近所有系数归零的状态。

# %%
configs = load_model_configs(
    study,
    "linear",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都可以缩小拟合范围，范围缩小后，本次运行声明的成员就与标准模型集合不同。模型集合一经写入便不可更改，因此这样的运行必须以自己的名称发布。否则，在新工作区中，它会把不完整的快照登记在标准名称下；如果完整集合已经存在，注册表就会拒绝登记。将载入的各行与完整的声明目录对照，就能发现这两个选项中的任何一个是否缩小了范围，并在此处直接提示原因，不必等到几个单元格之后才看到一条有关哈希值的消息。

# %%
if narrows_declared_catalog(study, "linear", configs) and not POPULATION_NAME:
    raise ValueError(
        f"this run declares {configs.height} label-configuration pairs, which is not the "
        "complete declared catalog, so it cannot publish the canonical population; pass "
        "POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将配置声明与数据关联
#
# 清单条目说明要拟合哪种估计器，却没有说明当前有哪些特征列、前推验证的各折如何划分，或哪些合约与时间的组合既有特征行又有标签。**解析**请求就是要确定这些信息：读取标签和特征文件，根据 `config/setup.yaml` 中的前推验证参数计算各折边界，确定每次拟合后需要预测的确切行集，并算出各个依赖数据的超参数实际要用的数值。对 Lasso 而言，这个数值就是每折自身的 $\alpha_{\max}$ 乘以 `alpha_frac`。
#
# 解析只读取输入，不拟合模型，因此可以在开始拟合计算前检查下面的计划。需要核对三点：
#
# - **`feature_count`、`eligible_entities` 和 `eligible_rows` 这三项各自在所有行上的取值都应一致。** 它们分别表示设计矩阵的列数、永续合约数量，以及待预测的合约与时间组合数。这里的各配置读取同一个特征矩阵，因此如果某一行的值不同，就说明该配置使用了与其他配置不同的样本进行评估，结果无法直接比较。
# - **所有行的 `folds` 都相同**，且等于 `05_evaluation` 确定的前推验证折数。
# - **`validation_start` 和 `validation_end` 界定了开发样本的范围。** 末尾的留出集不能出现在这里：它只在案例结束时评分一次，只要其中任何部分出现在这个窗口内，就意味着它已被用于某项选择。
#
# 每行还包含一个 `training_hash`，作为该次计算的标识，由所有可能改变计算结果的因素共同决定。[`RUN_LOG.md`](../RUN_LOG.md#identity) 说明了这个标识由哪些因素决定，以及由此可以得出什么结论。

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
    "validation_start",
    "validation_end",
)

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合模型集合
#
# `run_model_population` 对每个已解析的请求进行拟合。对于每个请求，它依次遍历各折，在每一折中：
#
# 1. 取出该折训练窗口内的各行；
# 2. 用训练窗口中各特征列的中位数填补该列的缺失值，再将各列标准化为均值为零、方差为一。这两步所需的参数都只在训练行上估计，然后应用于验证行，因此验证窗口的信息不会进入拟合过程；
# 3. 用该折解析得到的参数拟合估计器；
# 4. 对该折的验证行进行预测。
#
# 将各折的预测拼接成一个覆盖整个验证期的序列，就得到了前推预测集：负责预测每个日期的模型只见过该日期之前的数据。随后，本次运行写入一行 `training_runs` 记录及拟合出的系数、一行 `prediction_sets` 记录及预测值本身，以及根据预测结果计算的指标。每完成一个配置就写入一次，无须等到最后统一写入，因此中断只会影响当时正在处理的配置。
#
# 所有拟合线性模型的案例都调用同一个运行程序，因此结果具有可比性。与梯度提升或神经网络不同，线性模型没有值得评分的中间状态：每种配置只拟合一次，因此只有一个检查点，也没有可绘制的学习曲线。
#
# **这次调用发布的是一个模型集合**：一份有名称、不可更改的清单，列出它将生成的所有预测集。首次拟合之前，程序就根据解析后的规格生成并写入清单；执行完毕后，清单中的每个成员都必须存在且完整。因此，只要有一个配置抛出异常，整个调用就会失败，不会发布缺少一个成员的集合。
#
# **一个集合涵盖所有标签**，因为一次运行会拟合每个标签，而集合记录的是该次运行声明的内容。集合一经写入便不可更改：除非调用方指明要替代哪个快照，否则系统会拒绝在已有名称下登记另一组成员。因此，如果笔记本每次只拟合一个标签，却始终以同一名称发布，第一个标签会发布成功，第二个就会被拒绝。本笔记本改为一次拟合所有标签之前，遇到的正是这个问题。所有已完成的结果都会保留在注册表中，再次运行时只拟合缺失的部分。
#
# `SUPERSEDES_POPULATION` 指明本次运行将替代的集合的哈希值。和修改清单一样，修改估计器参数也会改变每个训练标识，因此重新拟合会在同一名称下产生一个不同的集合。如果没有指明要替代哪个快照，`OfficialPopulation.create` 就会拒绝写入。拒绝发生在首次拟合之前：`run_official_models` 先为集合创建快照，然后才执行，因此无法指明前一快照的运行会立即失败，无须等到遍历完整个网格。无论调用方如何声明，若生成的成员清单完全相同，就不会执行任何更改，因此这个参数只在清单确实不同时才起作用。

# %%
population_name = POPULATION_NAME or "crypto_perps_funding-linear-validation-v1"
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=SUPERSEDES_POPULATION or None,
)

fitted = sum(len(item["fitted_folds"]) for item in execution.diagnostics)
reused = sum(len(item["reused_folds"]) for item in execution.diagnostics)
# 显示文字：`{len(execution.runs)}` 种配置：已拟合 `{fitted}` 折，复用 `{reused}` 折
print(f"{len(execution.runs)} configurations: {fitted} folds fitted, {reused} reused")
# 显示文字：模型集合 `{population.name}`：`{len(population.members)}` 个预测集
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，`reused` 不为零。程序会根据输入重新推导每个标识，注册表中已有匹配的记录，因此运行程序会直接返回已保存的结果，无须重新拟合。原样重新运行本笔记本，只需花费读取数据的时间。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志为只读。要添加运行记录，请在自己的工作区中打开本研究。工作区有自己的注册表和产物，但读取相同的标签与特征：
#
# ```python
# study = open_study("crypto_perps_funding", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "linear", labels=["fwd_ret_8h"], config_names=["ols", "ridge_a1.0", "ridge_a3.0"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-linear-v1")
# ```
#
# `CONFIG_NAMES` 用于拟合清单中已声明配置的一个子集。如果指定了清单中没有声明的名称，程序会抛出异常，不会悄悄少拟合几个模型。要拟合新配置，请在 `case_studies/config/ridge/ridge_a3.0.yaml` 添加预设文件，并在该标签清单的 `linear:` 下列出 `ridge_a3.0`。编辑已有预设会改变该配置的标识，因此注册表会新增一行来保存结果，原记录仍然保留。
#
# 请为本次运行指定自己的 `population_name`：每个名称永久对应一组成员，将它用于另一组成员会引发异常。所有下游步骤都从注册表读取数据，无须读取笔记本，因此在你的工作区内，这样生成的预测与本书提供的预测按相同条件参与筛选和回测。[`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 介绍了其他细节，包括如何先在较小的合约范围内试运行。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 拟合结果
#
# 从注册表中读回结果，每种配置与标签的组合占一行。`ic_mean` 是**信息系数**：在每个验证时间点，先按模型预测值对合约排名，再按随后实现的收益率排名，计算两组排名的相关系数，最后在整个验证期内取平均值。它衡量模型能否正确排列合约：零表示没有相关性，正值表示排名方向正确，负值表示排名方向相反。
#
# `ic_n_days` 表示能算出相关系数的验证时间点数量。如果一个模型的系数全部归零，它对每份合约给出的预测值就相同，而常数与任何变量的秩相关系数都没有定义。因此，这些时间点不会计入，该配置的 IC 就会比其他配置少用一些样本来计算平均值。`full_coverage` 标出覆盖全部这些时间点的配置。
#
# **覆盖情况按标签分别判断，不跨标签比较。** 各标签可评分的时间点数原本就不同：`fwd_ret_24h` 的每个观测值都跨越三个资金费结算间隔，因此比 `fwd_ret_8h` 更早遇到剩余前瞻窗口不足的情况。如果把每种配置都与同一个全局最大值比较，这个标签下的所有配置都会被标为不完整，原因却与模型无关。因此，参照值是每个标签自身的最大值。方向标签不受影响：其 IC 是对照连续收益率而非二元编码计算的，因此可用的时间点与 `fwd_ret_8h` 相同。所有合约同向变动的时间点影响的是 AUC 的覆盖范围，下面将对此加以说明。
#
# `auc_mean_daily` 从分类的角度评估同一组预测。在每个时间点，将上涨合约与下跌合约两两配对，计算模型排序正确的合约对占全部配对的比例，再对整个验证期取平均值。抛硬币随机排序的得分是二分之一。这个指标先在各时间点分别计算，再取平均值，计算方式与 `ic_mean` 一致，因此两者回答的是同一个问题：模型在同一时点对合约的相对排序有多准确。即使整个市场恰好朝模型倾向的方向变动，两项指标也都不会因此给模型加分。
#
# **这两项指标的评估时间点不完全相同，原因体现在 `auc_n_days` 上。** 每一对合约都必须一个上涨、一个下跌，因此当整个横截面同向变动时，该时间点的 AUC 没有定义，而秩相关系数仍有定义。这样一来，2,189 个验证时间点中有 540 个无法计算 AUC，约占四分之一。这四分之一并非随机缺失，恰好都是整个横截面同向变动的时间点。要把两列结合起来读。`full_coverage` 只反映 `ic_n_days` 的覆盖情况，无法说明 AUC 的覆盖情况。
#
# 这里同时列出两项指标，因为只有部分模型以收益率的幅度为拟合目标。`fwd_dir_8h` 取 `fwd_ret_8h` 同一期限、同一收益率的方向，`fwd_dir_8h_3c` 则将它划分为三类，而非两类。本次运行拟合所有这些标签，因此两种预测方式的结果都列在同一份目录中，使用相同的验证折和特征。方向是否比幅度更容易预测，可以从下表找答案，无须事先断言。

# %% tags=["results"]
catalog = (
    execution.catalog_rows.select(
        "config_name",
        "label",
        "complete",
        "ic_mean",
        "ic_std",
        "ic_n_days",
        "auc_mean_daily",
        "auc_n_days",
        "n_folds",
        "training_hash",
        "prediction_hash",
    )
    .sort(["label", "ic_mean"], descending=[False, True])
    .join(
        configs.select("config_name", "label", "model_class", "params"),
        on=["config_name", "label"],
        how="left",
    )
)

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("linear execution returned a partial prediction set")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)
catalog.select(
    "label",
    "config_name",
    "model_class",
    "params",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "auc_mean_daily",
    "auc_n_days",
    "full_coverage",
)

# %% [markdown]
# <a id="what-each-label-reached"></a>
#
# ### 各标签取得的结果
#
# 每个标签占一行，只汇总该标签实际绘入图中的配置。下文比较引用的数字都来自这张表，采用的是同一批配置：`best_ic` 是该标签下覆盖全部时间点的配置所取得的最佳结果。如果某个仅覆盖部分时间点的配置在较少的时间点上得分更高，这个值就不同于所有配置中的最高分。

# %% tags=["results"]
labels_reached = (
    catalog.filter("full_coverage")
    .group_by("label")
    .agg(
        charted=pl.len(),
        scorable_timestamps=pl.col("ic_n_days").max(),
        best_config=pl.col("config_name").sort_by("ic_mean", descending=True).first(),
        best_ic=pl.col("ic_mean").max(),
        best_auc=pl.col("auc_mean_daily").max(),
        above_zero=(pl.col("ic_mean") > 0).sum(),
    )
    .sort("label")
)
labels_reached

# %% [markdown]
# <a id="how-the-penalty-grid-ranks"></a>
#
# ### 惩罚参数网格中各配置的排名
#
# 每个标签对应一个面板，便于查看同一网格在各预测方式下的表现。图中只显示覆盖各自标签全部验证时间点的配置。零线是重要的参照：柱子低于零线，表示模型在样本外的排名方向与实际收益相反。
#
# **所有面板的配置顺序一致**，都按配置在主标签上的表现排名。如果各面板独立排序，每个面板最左侧就可能是不同的配置，无论数值如何变化，各面板看起来都很相似。
#
# 这样排列后，横轴还反映出配置清单本身的一项设定：两个收益率标签声明的是带惩罚项的最小二乘配置，两个方向标签声明的是带惩罚项的逻辑回归配置，两组配置没有同名项。因此，每个面板的柱子只占据其清单覆盖的半条横轴，另一半留空。空白由清单的范围决定，并非结果缺失。
#
# **每个面板都有自己的纵轴刻度。** 各标签产生的 IC 大小不同，如果共用刻度，较小的值会被压得几乎成为一条线。看单个面板时，关注各配置按排名呈现的分布形态；跨面板比较时，请看上表的数值，不要直接比较柱高。


# %%
def compact(params: str) -> str:
    # 中文说明
    # 在标签中简洁地显示已声明的参数：`alpha=1000000.0` 显示为 `alpha=1e+06`。
    """Render declared parameters for a label: `alpha=1000000.0` reads as `alpha=1e+06`."""
    return re.sub(r"\d+\.?\d*(?:[eE][+-]?\d+)?", lambda m: f"{float(m.group()):g}", params)


primary = primary_label(study)
full = catalog.filter("full_coverage")
charted = sorted(set(full.get_column("label")))
# 如果本次运行拟合了主标签，主标签的面板就排在首位。如果只拟合了部分标签且其中没有主标签，首个面板就取自实际拟合的标签。各面板中的配置统一按其在首个面板所对应标签上的验证期平均 IC 从高到低排列。
panel_labels = [label for label in [primary] if label in charted] + [
    label for label in charted if label != primary
]
order_label = panel_labels[0]
config_order = (
    full.filter(pl.col("label") == order_label)
    .sort("ic_mean", descending=True)
    .get_column("config_name")
    .to_list()
)
leader = full.sort("ic_mean", descending=True).row(0, named=True)

fig_ic = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.04,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = full.filter(pl.col("label") == label)
    fig_ic.add_trace(
        go.Bar(
            x=panel.get_column("config_name").to_list(),
            y=panel.get_column("ic_mean").to_list(),
            marker_color=[
                COLORS["amber"]
                if (name, label) == (leader["config_name"], leader["label"])
                else COLORS["blue"]
                for name in panel.get_column("config_name")
            ],
        ),
        row=row,
        col=1,
    )
    fig_ic.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    # 显示文字：平均 IC（验证期）
    fig_ic.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
# 显示文字：配置（按 `{order_label}` 上的验证期 IC 排序）
fig_ic.update_xaxes(
    categoryorder="array",
    categoryarray=config_order,
    tickangle=-45,
    title_text=f"Configuration (ordered by validation IC on {order_label})",
    row=len(panel_labels),
    col=1,
)
# 显示文字：各标签下惩罚参数网格中全覆盖配置的验证期 IC
fig_ic.update_layout(
    title="Validation IC across the full-coverage penalty grid, by label",
    height=300 * len(panel_labels),
    width=1100,
    showlegend=False,
    margin=dict(t=90),
)
# 显示文字：上下排列的柱状图展示线性模型惩罚参数网格中各配置的验证期平均信息系数。每个标签对应一个面板，各面板都按配置在 `{order_label}` 上的排名排列。每个面板均以虚线标出零线。全图最高的柱子以琥珀色突出显示，对应配置 `{leader['config_name']}`（`{compact(leader['params'])}`），标签为 `{leader['label']}`，IC 为 `{leader['ic_mean']:+.3f}`。
show_plotly_with_alt(
    fig_ic,
    "Stacked bar charts of mean validation information coefficient across the linear penalty "
    "grid, one panel per label and the configurations in the same order in each, that order "
    f"being their ranking on {order_label}. Each panel carries a dashed zero line. The highest "
    f"bar anywhere is {leader['config_name']} ({compact(leader['params'])}) on {leader['label']} "
    f"at IC {leader['ic_mean']:+.3f}, highlighted in amber.",
)

# %% [markdown]
# <a id="how-much-of-the-design-matrix-the-penalty-leaves-standing"></a>
#
# ### 施加惩罚后，设计矩阵还剩多少列
#
# L1 网格构成一条路径：`alpha_frac` 的取值每前进一步，受到抑制的系数就比前一步更多。统计非零系数，可以直观看出惩罚对设计矩阵的影响，也就能理解上面的排名。这些统计来自各次运行保存的系数，通过 `fitted_states()` 读回，因此反映的是实际拟合的结果，而非配置中指定的要求。每个计数旁边显示的名称，是第一折中系数绝对值最大的特征。

# %% tags=["results"]
l1 = (
    # 分类模型的清单用惩罚强度的倒数 `C` 设置惩罚，而不是用使全部系数归零的惩罚强度的某个比例，因此这些模型没有可追踪的 alpha_frac 路径，本节只讨论收益率标签。
    catalog.filter(pl.col("model_class").is_in(["Lasso", "ElasticNet"]))
    .with_columns(alpha_frac=pl.col("config_name").str.extract(r"_f([0-9.]+)$").cast(pl.Float64))
    .drop_nulls("alpha_frac")
    .sort("label", "alpha_frac")
)


def per_feature_magnitude(model) -> np.ndarray:
    # 中文说明
    # 取每个特征在分类器各类别中的最大系数绝对值。
    #
    # 回归模型为每个特征保存一个系数，多分类模型则为每个类别保存一行系数，因此对三分类标签使用 `coef_.ravel()` 会使索引超出特征名称的范围。先沿类别维度取最大值，无论任务类型如何，每个特征都会得到一个数值，既可用来统计保留下来的特征数量，也可用来确定主导特征。
    """Largest absolute coefficient each feature carries, across a classifier's classes.

    A regression fit stores one coefficient per feature and a multi-class fit stores one row per
    class, so `coef_.ravel()` indexes past the feature names on the three-class label. Reducing
    over classes first gives one number per feature whatever the task is, which is what both the
    surviving count and the dominant feature want.
    """
    return np.abs(np.atleast_2d(np.asarray(model.coef_))).max(axis=0)


surviving, dominant = [], []
for row in l1.iter_rows(named=True):
    # 预览运行的拟合状态保存在预览命名空间中，而 Result.open 默认只查找正式运行的拟合状态。
    # 这个笔记本以前只拟合一个标签，因而这个查找问题没有显现出来：
    # 主标签的正式结果随版本发布，所以预览运行也能在那里找到结果。
    # 变体标签没有随版本发布的结果，因此预览运行在查找第一个变体标签时
    # 就抛出了异常。
    states = Result.open(
        study, row["training_hash"], include_preview=EXECUTION_TIER == "preview"
    ).fitted_states()
    magnitudes = [per_feature_magnitude(state["model"]) for state in states]
    counts = [int(np.count_nonzero(values)) for values in magnitudes]
    surviving.append(sum(counts) / len(counts))
    first = states[0]
    dominant.append(first["feature_names"][int(np.argmax(magnitudes[0]))] if counts[0] else "none")

l1 = l1.with_columns(surviving_features=pl.Series(surviving), dominant_feature=pl.Series(dominant))
# 列出网格中所有曾取得最大绝对系数的特征，每个特征只列一次。下方数据框共有 32 行，
# 只显示其中十行。因此，要说明各个惩罚强度下保留了什么特征，就得列出完整集合，
# 否则读者无法核对省略的行。
# 显示文字：L1 网格中的主导特征：`{sorted(set(l1.get_column('dominant_feature')))}`
print(f"dominant features across the L1 grid: {sorted(set(l1.get_column('dominant_feature')))}")
l1.select(
    "label",
    "config_name",
    "model_class",
    "alpha_frac",
    "surviving_features",
    "dominant_feature",
    "ic_mean",
)

# %%
path_colors = [COLORS["blue"], COLORS["copper"], COLORS["amber"], COLORS["recede"]]
# 每个（标签，估计器）组合绘制一条曲线。对于每个
# alpha_frac 值，Lasso 和 ElasticNet 各有一行数据，因此每个标签若只绘制一条曲线，就会在每个 x 处折返，
# 把两条不同的惩罚路径连成一条锯齿线。
path_traces = [
    (label, model_class)
    for label in panel_labels
    for model_class in ("Lasso", "ElasticNet")
    if l1.filter((pl.col("label") == label) & (pl.col("model_class") == model_class)).height
]
fig_path = go.Figure()
for label, model_class in path_traces:
    series = l1.filter((pl.col("label") == label) & (pl.col("model_class") == model_class)).sort(
        "alpha_frac"
    )
    fig_path.add_trace(
        go.Scatter(
            x=series.get_column("alpha_frac").to_list(),
            y=series.get_column("surviving_features").to_list(),
            mode="lines+markers",
            name=f"{label} · {model_class}",
            line=dict(
                color=path_colors[panel_labels.index(label) % len(path_colors)],
                width=2,
                dash="solid" if model_class == "Lasso" else "dot",
            ),
            marker=dict(size=8, color=path_colors[panel_labels.index(label) % len(path_colors)]),
        )
    )
# 显示文字：各标签的网格沿 L1 路径走了多远
fig_path.update_layout(
    title="How far along the L1 path each label's grid goes",
    height=520,
    width=900,
    margin=dict(t=70),
    legend=dict(title_text="Label and estimator"),
)
# 显示文字：alpha_frac  （相对于使该折全部系数归零所需惩罚强度的比例）
fig_path.update_xaxes(title_text="alpha_frac  (fraction of the fold's fully suppressing penalty)")
# 显示文字：非零系数个数（各折平均）
fig_path.update_yaxes(title_text="Non-zero coefficients, averaged over folds")
# 显示文字：折线图展示非零系数的平均个数随 alpha_frac 的变化。每个标签与估计器组合对应一条线，实线表示 Lasso，点线表示 ElasticNet。从最弱的惩罚强度开始，每条曲线都急剧下降。八小时标签的曲线在 alpha_frac 为 0.7 时降至一个系数，随后保持不变；24 小时标签的曲线在约三个系数处趋于平坦，直到网格中的惩罚强度达到最大时才降至平均一个半。没有一条曲线达到使所有系数归零的惩罚强度。
show_plotly_with_alt(
    fig_path,
    "Line chart of the average number of non-zero coefficients against alpha_frac, one line per "
    "label and estimator, solid for Lasso and dotted for ElasticNet. Every line falls steeply "
    "from the weakest penalty. The eight-hour lines reach one coefficient at alpha_frac 0.7 and "
    "stay there; the 24-hour lines flatten at about three and reach one and a half only at the "
    "strongest penalty in the grid. None of them reaches the value that would zero every "
    "coefficient.",
)

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 值得留意的现象
#
# **对带惩罚项的线性模型而言，预测涨跌方向比预测涨跌幅度容易得多，两者差距很大。**
# 沿着 `labels_reached` 数据框中的 `best_ic` 和 `above_zero` 两列逐行看。在 `fwd_ret_8h` 上，最优配置的 IC 还不到千分之一，网格中大多数配置的 IC 都低于零。`fwd_dir_8h` 取的是同一预测期内同一收益率的正负号，其最优配置的 IC 却高出一个数量级，而且整个网格的 IC 都高于零。把收益率划分为三类也有同样的表现。特征、验证折、合约和时间戳都相同，唯一的变化是预测目标从涨跌幅度换成了涨跌方向。
#
# 一种可能的解释是，收益率中可预测的信息主要体现在方向上。要按幅度排序，就得大致预测准每份合约的涨跌幅。如果横截面收益率主要由少数几次大幅波动主导，排名在很大程度上就取决于哪些合约碰巧出现了跳涨。取正负号会舍去幅度，保留下来的信息较少，却可能恰好是这些特征所能反映的部分。这是关于标签分布的假设，当前网格没有检验它。网格结果证实了差距的存在，但没有确定成因。
#
# 这一差距并非来自度量尺度的变化。两种情况下的 IC 都是秩相关系数，计算方法、时间戳和作为对照的连续型实际收益率都相同，因此两列结果可以直接比较。AUC 列用另一种尺度也得出了相符的结果：最优方向配置的得分略高于抛硬币所能达到的二分之一。从合约两两比较的角度看，这体现的是同一个微小优势。
#
# 本案例研究原本就要做这项比较，直到这个笔记本在一次运行中拟合所有标签，才得以实现。这并不表明方向模型值得用于交易：在不足 20 份合约和两个验证折上得到的秩相关系数只有百分之几，仍然很小。这一优势能否经受交易成本和资金费用的考验，还要看 `13_backtest` 的结果。
#
# 这一结论也不能推广到其他模型族。[`07_gbm`](07_gbm.ipynb) 用树集成模型拟合同样的四个标签后，差距就消失了：两种预测目标的表现相当。因此，上面的结果衡量的是这些特征列的加权和在哪些情况下能有效排序、在哪些情况下做不到，并不能据此断言在这一预测期内哪个目标可预测。
#
# **在 `fwd_ret_8h` 上，L1 路径最终只保留一列，排名也恰好从那一点起不再变化。** 经过网格中设定的 `alpha_frac = 0.7` 这一点后，该标签的非零系数减至一个，此后各配置的信息系数完全相同。原因在于，这条路径已走到尽头：一旦只剩一个系数，继续加大惩罚只会缩小该系数，不会改变它给出的排序，而秩相关系数只取决于排序。平坦的尾段实际上是同一个模型的排序结果被报告了多次。统计非零系数个数，正是为了避免把这种重复误读为多个不同配置得出了一致结论。
#
# 24 小时标签的路径没有走到这一步。它在剩下约三个系数时趋于平坦，直到网格设定的最强惩罚下才降至平均一个半，因此在强惩罚端比较的仍是不同的模型。同一组 `alpha_frac` 取值在两个标签上由此到达了不同的位置，因为 $\alpha_{\max}$ 是用每一折自身的数据算出的，对两个标签而言取值不同。
#
# **最终保留下来的并不是溢价特征列。** L1 数据框上方打印的那一行，列出了两个收益率标签在所有惩罚强度下曾取得最大绝对系数的全部特征。这个集合只有一个成员：一个波动率估计值。众多溢价指标中没有一个入选。在 `fwd_ret_8h` 上，到了强惩罚端，只有这项特征的系数仍非零。联系开头对设计矩阵的描述，这一点尤其值得留意。溢价特征列虽然多，彼此之间的信息却高度重复，没有哪一列特别突出。因此，当惩罚强到只能保留一列时，选中的反而是溢价特征之外的一列。Ridge 把权重分散到整组溢价特征上，无须从中挑选一列，也就没有出现同样的缩减。
#
# **信息系数稳定为负，也表明存在关联。** 覆盖全部验证时间戳时，仅保留一列的配置得到的 IC 在整个网格中绝对值最大，符号却为负。这说明剩下的那一列确实能对横截面上的合约排序，只是训练窗口中拟合出的系数符号与验证期的实际收益关系相反。这究竟是真正的反转，还是仅用两个折造成的假象，这个笔记本无法判定。这正是 [`11_causal_dml`](11_causal_dml.ipynb) 要探讨的一类问题。这里能够确定的是，把结果概括为“模型什么也没发现”并不正确。
#
# **这里的信号都还没有强到值得据此交易，方向信号也包括在内。** 在两个验证折上，最优收益率配置的 IC 仅比零高出远不到一个百分点，网格中大多数配置的 IC 都低于零。方向配置的 IC 全部为正，但也只有百分之几，确实有排序能力，只是优势微弱。真正有意义的是与零、与等权基准比较，而非与网格中的其他配置比较。
#
# **这些结果都不用于选择配置。** IC 衡量预测能否正确排列合约，却不能说明按预测交易的策略在计入交易成本和资金费用后能否获利。在本案例中，两者的差别格外大：无论价格怎样变化，持仓者都会收取或支付资金费用，因此即使价格预测错误，头寸也可能盈利。[`13_backtest`](13_backtest.ipynb) 才会从这个笔记本刚刚发布的配置集合中，按验证期回测的夏普比率进行选择。
#
# **已知局限。** 两个折很少，上述每项判断都建立在两个验证年度的数据上，而市场结构在这两年间发生了实质性变化。IC 是对各时间戳的横截面秩相关系数取平均，横截面上的合约不足 20 份，因此估计每个相关系数所用的观测值都很少。并且，这里的所有数值都来自验证折，而案例研究进行到这个笔记本时，这些验证折已经被反复查看过多次。
#
# **下一步**：[`07_gbm`](07_gbm.ipynb) 将考察梯度提升能否发现线性模型根本无法表达的结构。在本案例中，接着探讨这个问题尤为自然：面对一组几乎重复的特征列，树集成模型可以在每个节点上选取有助于当前分裂的那一列，无须为整个模型只选一列，也无须把权重分摊到所有列上。
