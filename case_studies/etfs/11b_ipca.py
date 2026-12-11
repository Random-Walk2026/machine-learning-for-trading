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
# <a id="etfs-letting-the-features-set-the-exposures"></a>
#
# # ETF：由特征决定因子暴露
#
# [`11a_pca`](11a_pca.ipynb) 在训练窗口的收益矩阵上拟合一次，为每只基金在每个因子上估计一个载荷，全程不使用任何特征。这对这一百只基金施加了很强的假设。无论一只基金的动量、波动率或收益率曲线暴露如何变化，它对每种共同变动的暴露在整个训练窗口内都是常数。
#
# **工具变量主成分分析（IPCA）保留因子结构，放弃暴露恒定的假设。** 一只基金在某日的暴露是其自身当日特征行的线性函数。从特征到暴露只有一个映射，所有基金和日期共用。给定这些暴露，每日的因子收益取最能解释当日收益截面的值。映射与因子收益通过交替估计共同拟合，直到两者都趋于稳定。
#
# 这种做法引入了约束，并未增加模型容量。[`06_linear`](06_linear.ipynb) 为每个特征设置一个自由系数，每次用一个截面估计这些系数。IPCA 用一个共享映射将特征转换为 `n_factors` 个因子暴露，同时使用训练窗口内的全部基金—日期观测估计该映射。用更多数据估计更少的自由参数，正是采用这类模型的理由。这也是它的局限。如果特征与其所决定的暴露之间并非线性关系，那么这项约束本身就是错误的，而非仅仅过严。[`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 放宽的正是这项约束。
#
# **估计器可能拟合失败，一旦失败，本篇就拒绝发布。** 交替最小二乘法并不保证收敛。当截面窄到无法识别所要求的因子数时，迭代就不会收敛。用一百只基金估计五个因子比较充裕，只用寥寥几只基金估计五个因子则不然。[`case_studies/utils/latent_factors/cv.py`](../utils/latent_factors/cv.py) 中的 `_require_ipca_convergence` 会抛出异常，阻止登记来自未收敛拟合的预测。因此，未收敛的运行会明确失败，不会悄然成为总体中的一条记录。
#
# **学习目标。** 完成本篇后，你将能够：
#
# - 说明固定暴露的因子模型与暴露取决于可观测特征的因子模型有何区别，以及各自的好处。
# - 阅读交替最小二乘配置，解释迭代上限、容差和两项岭惩罚各控制什么。
# - 解释为什么不能发布未收敛的拟合结果，并指出代码在何处强制执行这一要求。
# - 阅读涵盖所有已声明标签的已发布总体，其中也包括未用于交易的标签。
#
# **书中对应内容**：第 14 章第 14.5 节（用高级模型连接经济学与统计学）。第 6 章第 6.7 节（搜索核算与运行日志）介绍了本笔记本写入的运行日志。
#
# **准备工作**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 提供这里读入的特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 定义前滚折，[`11a_pca`](11a_pca.ipynb) 展示同一因子结构在去除条件信息后的形式。
#
# **写入内容**：每个标签对应一次训练运行和一组完整的验证预测，记录在 `run_log/registry.db` 中，产物存放于 `run_log/training/` 和 `run_log/predictions/` 下，统一归入以本模型命名的总体。这个模型族分布在五本笔记本中，每本各自发布一个总体。[`13_model_analysis`](13_model_analysis.ipynb) 将它们与其他模型族进行比较，[`14_backtest`](14_backtest.ipynb) 对每个成员进行回测，并按验证期回测夏普比率进行选择。**选择发生在回测那一步。**

# %%
# 中文说明
# 在前滚验证折上拟合已声明的 ETF 工具变量 PCA 总体。
"""Fit the declared ETF instrumented-PCA population on the walk-forward folds."""

import json

import plotly.graph_objects as go
import polars as pl

from case_studies.research import (
    declared_labels,
    load_model_configs,
    model_requests,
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
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = ""

MODEL_NAME = "ipca"

# %%
study = open_study("etfs", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-labels-and-what-the-configuration-says"></a>
#
# ## 1. 哪些标签需要拟合，配置如何规定
#
# 拟合训练菜单中声明 `latent_factors:` 的所有标签，本例两个标签均有声明：`fwd_ret_21d` 是决策日期之后 21 个交易日的总收益，`fwd_ret_5d` 为随后五个交易日的总收益。和 [`11a_pca`](11a_pca.ipynb) 对照，此处标签直接定义要估计的对象：因子收益旨在最好地解释*该项*远期收益的截面。因此下方两行是两次独立拟合。可用 `LABELS` 仅运行子集。

# %%
declared_labels(study, "latent_factors")

# %% [markdown]
# 配置来自两个文件，分别声明不同内容。`case_studies/config/ipca/ipca.yaml` 声明提取的共同因子数 `n_factors`，以及表示没有中间训练状态需要发布的 `checkpoint_interval: 0`。交替最小二乘持续到收敛，无需预设训练轮次，所以每折产生一组拟合映射和一组预测。读者没有可供挑选的中途停止点，若发布检查点日程，反倒虚构了估计器本身没有的选择。
#
# `config/setup.yaml` 在 `modeling.latent_factors.model_kwargs.ipca` 下声明求解器设置：`max_iter` 为交替次数上限，`tol` 界定多小的更新视为稳定，`factor_ridge` 与 `gamma_ridge` 分别惩罚两步最小二乘估计。四项都进入训练标识，因为用不同容差停止的拟合对应不同模型。

# %%
configs = load_model_configs(
    study,
    "latent_factors",
    labels=LABELS or None,
    config_names=[MODEL_NAME],
)
configs.select("label", "config_name", "params")

# %% [markdown]
# `LABELS` 可缩小拟合范围，精简运行所声明的成员集与正式总体不同。总体一经写入便不可更改，因此精简运行须使用自己的名称发布。否则，它可能在空工作区中占用正式名称、登记不完整的快照；若完整总体已存在，登记系统则会拒绝这次写入。
#
# 比较依据是本模型自身声明的行。整个 `latent_factors` 目录分属五本笔记本，每本只发布一个模型，因此目录规模是本篇发布量的五倍；若用完整目录作参照，每次正式运行都会被误判为精简运行。

# %%
declared = load_model_configs(study, "latent_factors", config_names=[MODEL_NAME])
if set(configs.get_column("label")) != set(declared.get_column("label")) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {configs.height} of the {declared.height} declared labels, so it cannot "
        "publish the canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="where-this-one-runs"></a>
#
# ### 使用哪种计算设备
#
# `config/setup.yaml` 未为潜在因子族指定设备，意味着由本机硬件决定。但同一拟合在两台机器上分别落到 GPU 和 CPU 时，由于设备进入标识哈希，它们属于不同计算。IPCA 对面板执行交替最小二乘，没有 GPU 实现，因此本篇显式声明 CPU，并限制并行处理折的任务数。各折独立拟合，而本模型是该族中唯一允许执行器并行拟合各折的成员。

# %%
overrides = {"device": "cpu", "fold_workers": 4}
overrides

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明与数据对应
#
# 菜单项说明用哪个估计器，但没有给出哪些基金与日期同时具备特征行和标签，也没有给出前滚折的边界。**解析**请求会查明这些细节：读取标签及特征文件，按 `config/setup.yaml` 的前滚参数推导折边界，确定每次拟合应预测的确切记录。此时尚未训练模型，可以先阅读计划。
#
# 应核对四项：
#
# - **`feature_count` 是待估计映射的输入宽度。** 它表示用于生成因子暴露的特征列数。与 [`11a_pca`](11a_pca.ipynb) 不同，本模型读取每一列。`eligible_entities` 是拟合因子时截面的基金数，必须明显大于 `n_factors` 才有足够信息识别模型。
# - **两行的 `folds` 相同**，且等于 [`05_evaluation`](05_evaluation.ipynb) 设定的前滚划分数。
# - **`validation_start` 和 `validation_end` 应界定开发样本。** 末尾留出期只在案例结束时评分一次，如在此已可见，就意味着参与了某项选择。
# - **`checkpoints` 为 1**，原因见上述配置。
#
# 每行还包含 `training_hash`，表示该次计算的标识，由所有能够改变结果的输入推导。[`RUN_LOG.md`](../RUN_LOG.md#identity) 说明标识包括什么及其作用。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    overrides=overrides,
    preview_reductions=PREVIEW_REDUCTIONS,
    notebook="11b_ipca",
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
# 计划还能揭示总体是否缺了成员。即使比菜单少拟合几个标签，程序仍会打印 IC 表、登记已有行，单看这些操作不会发现缺口。

# %%
planned_pairs = set(zip(plan["label"], plan["config_name"], strict=True))
requested_pairs = set(zip(configs["label"], configs["config_name"], strict=True))
if planned_pairs != requested_pairs:
    raise RuntimeError(
        "the plan does not match the loaded IPCA menu; "
        f"missing {sorted(requested_pairs - planned_pairs)}, "
        f"unexpected {sorted(planned_pairs - requested_pairs)}"
    )
# 显示文字：`{len(requested_pairs)}` 个标签与配置组合
print(f"{len(requested_pairs)} label-configuration pairs")

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合候选总体
#
# `run_model_population` 运行每个已解析的请求。对于每个请求，它依次处理各折，并在每折执行以下步骤：
#
# 1. 取出该折训练窗口内的基金—日期观测。
# 2. 交替求解两个最小二乘问题，直至估计稳定。给定当前从特征到暴露的映射，求各日的因子收益，再给定这些因子收益，求映射。两步都使用岭惩罚，强度由 `config/setup.yaml` 声明。当更新幅度低于 `tol` 或达到迭代上限时，停止交替求解。
# 3. 将拟合出的映射应用于验证日的特征行，得到各基金当日的因子暴露，再将各项暴露与相应因子在训练窗口内的平均收益相乘并求和，得到预测收益。
#
# 步骤 3 将分解变为预测。映射和因子溢价完全由训练窗口估计，验证日的数据不参与这两项估计。它与 [`11a_pca`](11a_pca.ipynb) 的区别也体现在输出中。暴露由逐日变化的特征行决定，预测因而随之变化。第 4 节用已发布的预测核实这一点。
#
# **只要有一折未收敛，整个运行就会中止。** 执行器记录每折的交替估计是否稳定。只要有一折未稳定，`_require_ipca_convergence` 就会在登记任何结果之前抛出异常。这样，过窄的截面会导致运行明确失败，迭代碰巧停止时得到的结果不会成为总体成员。
#
# **截面窄到什么程度会出问题，可以通过实测回答。这也是本篇在缩小基金范围进行精简运行时，必须同时减少因子数的原因。** 每日的因子收益由当日截面求得，因此当天有价格的基金数构成因子数的硬上界。无论怎样设置容差，五只基金都无法支撑五个因子。实际可用的上限比算术上限更低。用 CI 入口采用的五基金测试数据，在上文声明的 `max_iter` 下实测，五因子和三因子都耗尽迭代次数仍未稳定，二因子在一折收敛、另一折不收敛，而一因子不到一秒就收敛了。`tests/overrides.yaml` 记录了各折耗时，据此可以区分两种解释：失败的折耗尽迭代次数，收敛的折提前停止，因此耗时反映了实际迭代次数。问题在于系统能否得到识别，单纯增加迭代预算无法解决。
#
# **该调用发布的是候选总体**，即一份有名称、不可更改的清单，列出本次运行将产生的各个预测集。清单由已解析的规格推导，在首次拟合前就已记录。拟合完成后，每个成员都必须存在且完整，因此后续比较有明确定义的范围。[`14_backtest`](14_backtest.ipynb) 回测的是这个总体，而非登记库里碰巧已有的预测。
#
# `SUPERSEDES_POPULATION` 指明本次运行所替代的总体的哈希。总体是预测标识的集合，因此任何使训练标识发生变化的修改，无论是改变容差还是改变标签菜单，都会使同一名称对应一组不同的成员。若未指明要替代哪份快照，登记系统就会拒绝写入。此处留空，因为按原样执行本笔记本会重现此前以该名称发布的成员，复现已发布的清单不构成替代。若修改已使标识发生变化，且希望新集合沿用原名，就应填写此项。尝试写入时抛出的异常会提示要填写哪个哈希。精简运行无论默认设置如何，一律传入空值，因为精简总体会随其所在工作区一同丢弃，没有需要延续的版本沿革。

# %%
population_name = POPULATION_NAME or f"etfs-{MODEL_NAME}-validation-v1"
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=SUPERSEDES_POPULATION or None,
)

published_sets = sum(len(run.predictions) for run in execution.runs)
# 显示文字：`{len(execution.runs)}` 个配置，`{published_sets}` 个预测集
print(f"{len(execution.runs)} configurations, {published_sets} prediction sets")
# 显示文字：总体 `{population.name}`：`{len(population.members)}` 个成员
print(f"population {population.name}: {len(population.members)} members")

# %% [markdown]
# 再次运行本篇无需重新拟合。由输入重新推导各标识后，登记库已有匹配记录，执行器直接返回原结果。因此原样重跑的时间开销只是读取数据。与线性模型和提升模型族不同，潜在因子执行器不逐折区分新拟合与复用，所以上述计数代表总体中已有的内容。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自己的配置
#
# 已发布的运行日志为只读。如需加入自己的运行，可在工作区中打开该研究。工作区拥有独立的登记库及产物，仍使用相同的标签和特征：
#
# ```python
# study = open_study("etfs", workspace="~/ml4t-experiments")
# configs = load_model_configs(study, "latent_factors", labels=["fwd_ret_5d"], config_names=["ipca"])
# requests = model_requests(study, configs, overrides={"device": "cpu", "fold_workers": 4})
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-ipca-v1")
# ```
#
# 修改因子数请编辑 `case_studies/config/ipca/ipca.yaml`；修改求解器请编辑 `config/setup.yaml` 中的 `model_kwargs.ipca`。两者都会改变配置标识，使新结果与原结果并列登记。为运行分配独立的 `population_name`，一个名称永久指向一组成员，若复用于不同集合就会报错。其余说明见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)，其中也介绍如何先在缩小的标的范围上预演。请注意，缩小的截面恰好可能无法识别这个估计器，因此缩减标的时因子数也必须一起减少。
#
# **为精简运行选因子数，有一个听起来合理却容易出错的答案。** 人们往往想保留勉强能跑完的最大数量，使它接近正式配置的五因子，并不断提高 `max_iter` 直到各折不再失败。这样虽接近正式配置，却让预演落在识别边界上；折能否稳定可能仅取决于浮点运算次序，使同一夹具与参数在一台机器收敛、另一台却不收敛。`sp500_equity_option_analytics` 用二因子运行精简 IPCA，并配有 `reruns: 2`，实际上是通过重试吸收这种不稳定，却未诊断其原因。应查看各折迭代数来辨认边界，并选取明显低于边界的因子数，而非仅看运行是否通过。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 拟合结果
#
# 从登记库读回每个标签的一行结果。`ic_mean` 是**信息系数**：在每个验证日按模型预测与随后实现的收益分别给基金排名，计算两组排名的相关性，再对整个验证期的每日相关取平均。它衡量模型对截面排序的准确程度，零表示没有关联。
#
# `ic_n_days` 是能够计算出有效相关的验证日期数；只覆盖部分日期的一行无法直接与覆盖全部日期的行相比，因此在均值旁也列出计数。两个标签即使尚未拟合任何模型，可评分日期数也已不同，因为 21 日远期收益比五日远期收益更早触及样本末端。
#
# 应把发布目录与拟合前规划的总体进行比对。如果只看发布目录自身行数，少一个成员也只会打印一张短一点的表，无法发觉遗漏。

# %% tags=["results"]
catalog = execution.catalog_rows.select(
    "label",
    "config_name",
    "complete",
    "checkpoint_kind",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "n_folds",
    "training_hash",
    "prediction_hash",
).sort("label")

if set(catalog.get_column("prediction_hash")) != set(population.members):
    raise RuntimeError("the published catalog differs from the population planned before fitting")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("a partial IPCA prediction set cannot pass to backtesting")

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 若主标签参加拟合就将其放在首位，子集运行若未拟合主标签，就按实际拟合的标签排序。
ordered_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
# 显示文字：`{len(ordered_labels)}` 个标签共有 `{catalog.height}` 个候选模型
print(f"{catalog.height} candidate models across {len(ordered_labels)} labels")
catalog.select("label", "checkpoint_value", "ic_mean", "ic_std", "ic_n_days", "n_folds")

# %% [markdown]
# <a id="what-the-headline-number-averages-and-what-the-fit-had-to-do-to-produce-it"></a>
#
# ### 汇总数字对什么取了平均，又经过多少迭代才得到
#
# `ic_mean` 把整个验证期压缩为一个数字，其背后的八折使用不同训练窗口，在不同年份评分。下表从已发布预测重新计算每折平均 IC，以展示单个数字掩盖的折间分散程度。
#
# 旁边一列从训练运行写出的 `fold_extras.json` 读回每折实际交替多少次，更新幅度才小于 `tol`。只有这些计数能确认 `config/setup.yaml` 中的上限只是上界，没有在实际拟合中被触及。数据来自持久化产物，所以本次无论是重新拟合还是复用已登记结果，都能查到。

# %%
published = {result.hash: result for run in execution.runs for result in run.predictions}
training_by_label = {
    run.training.registry_record()["label"]: run.training for run in execution.runs
}


def _fold_ic(prediction_hash: str) -> pl.DataFrame:
    # 中文说明
    # 在各折内，计算预测与实现收益之间每日秩相关的平均值。
    """Mean daily rank correlation of prediction against realised return, within each fold."""
    return (
        published[prediction_hash]
        .load()
        .group_by("fold", "timestamp")
        .agg(pl.corr("prediction", "actual", method="spearman").alias("ic"))
        .group_by("fold")
        .agg(pl.col("ic").mean().alias("fold_ic"))
        .sort("fold")
    )


def _fold_solver(label: str) -> pl.DataFrame:
    training = training_by_label[label]
    extras_path = training.root / "run_log" / "training" / training.hash / "fold_extras.json"
    return pl.DataFrame(
        [
            {
                "fold": int(extra["fold_id"]),
                "iterations": int(extra["iterations"]),
                "iteration_cap": int(extra["max_iter"]),
                "converged": bool(extra["converged"]),
            }
            for extra in json.loads(extras_path.read_text())
        ]
    ).sort("fold")


by_fold = {
    row["label"]: _fold_ic(row["prediction_hash"]).join(_fold_solver(row["label"]), on="fold")
    for row in catalog.iter_rows(named=True)
}
for label in ordered_labels:
    folds = by_fold[label]
    ic = folds.get_column("fold_ic")
    iterations = folds.get_column("iterations")
    # 缩小总体后，某标签可能没有任何折获得评分。polars 对空列取均值、对仅一行取标准差时都会返回 None，传入下方格式化会报错，让本来只负责描述测量的单元崩溃。因此要明确指出缺少了哪项测量。
    if folds.height == 0:
        # 显示文字：`{label}`：没有折得到评分，因此没有分折 IC 可汇总
        print(f"{label}: no fold scored, so there is no fold IC to summarise")
        continue
    spread = (
        f"standard deviation across folds {ic.std():.4f}"
        if folds.height > 1
        else "one fold only, so no spread across folds"
    )
    # 显示文字：`{label}`：均值 `{ic.mean():+.4f}`，`{spread}`，`{folds.height}` 折中有 `{(ic < 0).sum()}` 折为负；交替 `{iterations.min()}` 至 `{iterations.max()}` 次，上限为 `{folds.get_column('iteration_cap').max()}`
    print(
        f"{label}: mean {ic.mean():+.4f}, {spread}, "
        f"{(ic < 0).sum()} of {folds.height} folds negative; "
        f"{iterations.min()}-{iterations.max()} alternations against a cap of "
        f"{folds.get_column('iteration_cap').max()}"
    )

by_fold[ordered_labels[0]]

# %% [markdown]
# <a id="the-prediction-moves-within-a-fold-and-that-is-the-whole-difference"></a>
#
# ### 预测会在同一折内变化，这是两者的核心区别
#
# [`11a_pca`](11a_pca.ipynb) 已验证：由于每折只拟合一次载荷与因子溢价，二者均不依赖日期，因此各基金在整个验证窗口只有一个预测值。这里溢价仍在每折只拟合一次，但暴露来自每日变化的特征，所以同样的检查应得到相反结果。下方单元统计每只基金在各折内拥有多少个不同预测值；只要有基金仅获一个数值，便抛出异常。预测恒定说明特征行没有传递到暴露上，这正是条件化旨在避免、而任何单一 IC 都无法揭示的问题。

# %%
# 显式命名本节其余部分使用的预测标签：`execution.runs` 按请求提交顺序排列，不能根据位置判断哪个是主标签。
charted_label = ordered_labels[0]
charted_hash = catalog.filter(pl.col("label") == charted_label).get_column("prediction_hash")[0]
charted = published[charted_hash]
predictions = pl.read_parquet(
    charted.root / "run_log" / "predictions" / charted.hash / "predictions.parquet"
)
per_fund_values = predictions.group_by("fold", "symbol").agg(
    pl.col("prediction").n_unique().alias("distinct_predictions"),
    pl.len().alias("dates"),
)
frozen = per_fund_values.filter((pl.col("distinct_predictions") == 1) & (pl.col("dates") > 1))
if frozen.height:
    raise RuntimeError(
        f"{frozen.height} fund-fold pairs carry a single predicted value across several dates; "
        "the exposures are not moving with the features"
    )
# 显示文字：`{predictions.n_unique('timestamp')}` 个验证日期共含 `{per_fund_values.height}` 个基金与折的组合
print(
    f"{per_fund_values.height} fund-fold pairs over "
    f"{predictions.n_unique('timestamp')} validation dates"
)

# %% [markdown]
# <a id="how-fast-the-ranking-turns-over"></a>
#
# ### 排名的更替速度
#
# 暴露变化时，各基金的相对排序也会变动，更替速度本身是值得单独考察的模型性质。计算每个验证日的预测截面与前一日预测截面的秩相关，再在各折内取平均。接近一表示条件信息几乎没有改变相邻日的排序，接近 [`11a_pca`](11a_pca.ipynb) 的静态排名；明显低于一则表示特征变化经常使基金彼此换位，对应策略须支付较多的换手成本。
#
# 该指标不说明准确度。排名快速更替本身无所谓优劣，但持有这种组合会有不同成本，[`17_costs`](17_costs.ipynb) 将予以核算。

# %%
ranked = predictions.with_columns(rank=pl.col("prediction").rank().over("timestamp"))
dates = ranked.select("fold", "timestamp").unique().sort("timestamp")
pairs = dates.with_columns(previous=pl.col("timestamp").shift(1).over("fold")).drop_nulls(
    "previous"
)
today = ranked.select("timestamp", "symbol", today_rank="rank")
yesterday = ranked.select(previous="timestamp", symbol="symbol", previous_rank="rank")
daily = (
    pairs.join(today, on="timestamp", how="inner")
    .join(yesterday, on=["previous", "symbol"], how="inner")
    .group_by("fold", "timestamp")
    .agg(pl.corr("today_rank", "previous_rank").alias("rank_correlation"))
)
persistence = (
    daily.group_by("fold")
    .agg(
        pl.col("rank_correlation").mean().alias("mean_day_over_day_rank_correlation"),
        pl.len().alias("date_pairs"),
    )
    .sort("fold")
)
persistence

# %%
fig = go.Figure(
    go.Bar(
        x=[str(fold) for fold in persistence.get_column("fold").to_list()],
        y=persistence.get_column("mean_day_over_day_rank_correlation").to_list(),
        marker_color=COLORS["blue"],
        showlegend=False,
    )
)
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
# 显示文字：相邻交易日的平均秩相关
fig.update_yaxes(title_text="Mean day-over-day rank correlation")
fig.update_xaxes(title_text="Fold")
# 显示文字：排名从一天到下一天保留多少（`{charted_label}`）
fig.update_layout(
    title=f"How much the ordering carries from one day to the next ({charted_label})",
    height=420,
    width=800,
    margin=dict(t=90),
)
# 范围从数据表读取，使图表替代文字能反映下次运行的实际结果。
_values = persistence.get_column("mean_day_over_day_rank_correlation")
# 显示文字：条形图展示预测截面的日间平均秩相关，每个前滚折一条，以虚线标出零点。按数据表计得：共 `{persistence.height}` 折，数值由 `{_values.min():.2f}` 至 `{_values.max():.2f}`。
show_plotly_with_alt(
    fig,
    "Bar chart of the mean day-over-day rank correlation of the predicted cross-section, one bar "
    "per walk-forward fold, with a dashed zero line. Counted from the frame: "
    f"{persistence.height} folds, values from {_values.min():.2f} to {_values.max():.2f}.",
)

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 阅读结果时要注意什么
#
# **让特征决定暴露，使平均值偏离零，但改善尚不足以超过折间离散程度。** 主标签和五日变体的平均验证 IC 分别为 **+0.041** 和 **+0.035**；[`11a_pca`](11a_pca.ipynb) 的无条件分解则为 **-0.033** 和 **+0.010**。主标签八折的 IC 分别为 -0.008、-0.018、+0.118、+0.052、+0.150、+0.013、+0.157 和 -0.133，八折中三折为负，折间标准差 0.099，约为均值的两倍半。对两个标签加入条件信息都有价值，但不足以保证任一单折的排序可靠。
#
# **排名每天都会改变，但变化很小。** 上述检查未发现哪只基金整折只有一个预测值，说明暴露按预期随特征变化。八折的相邻日秩相关都处于 **0.92 至 0.98**。这对使用模型的读者有两个方向相反的含义。首先，基于这种信号的策略换手较慢，[`17_costs`](17_costs.ipynb) 会在成本核算中体现为优势。其次，`ic_mean` 背后的 1,995 个日度相关远不等于 1,995 个独立观测：相邻日期是在用不同日收益给几乎相同的排名评分。因此 `ic_std / sqrt(ic_n_days)` 会低估 `ic_mean` 的不确定性，类似于折内预测固定时的情况，程度虽减轻，低估仍然存在。
#
# **迭代次数本身就是结果，以前本案例从未读过它们。** 相对 `tol = 1e-05`，主标签八折在 85、97、110、107、69、59、53 和 77 次交替后稳定，五日标签为 28 至 61 次。`config/setup.yaml` 原先把上限设为 100，这个值落在主标签实际分布内部，却高于五日标签的全部结果。因此一个标签有两折超出了原先的预算，另一个从未接近预算。现在的上限 1000 就是据此设定的。从未发布过被强制截断的拟合结果：只要一折触及上限，`_require_ipca_convergence` 就会拒绝整个运行。因此上限设置错误表现为明确失败，未生成八个看似合理的 IC。以前没有在本案例的正式宽度上运行过这个估计器，才一直没有发现预设上限不够用。
#
# **这为同族其他模型确立了什么参照？** PCA 与 IPCA 在本比较中差别在于基金暴露是固定数值，还是该基金当日 71 个特征值的函数。两者在同一面板和相同折上拟合，用相同训练窗口计算平均因子收益，都发布一个检查点。主标签从 -0.033 到 +0.041 的变化，是**线性**特征—暴露映射在此设置下带来的差别。[`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 保留两步结构，将映射替换为网络，所以下一步比较改变的是映射形式。
#
# **已知局限。** `n_factors` 预设为五，没有检验其他数值能否形成更好的截面排名；那样做会变成此处有意避免的按验证 IC 搜索。五个因子对大约 96 只基金的比例尚算充裕，但谈不上很大，且随着折向前滚动，第一折定价 96 只基金，最后一折仅 90 只，所以八个分折 IC 并非同一实验的八次测量。岭惩罚同样事先声明，实际起约束作用的岭惩罚会改变收敛结果。所有数字都来自验证折，本案例进行到本篇时这些折已被多次查看。

# %% [markdown]
# **下一步**：[`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) 完整保留“特征生成暴露，再用暴露乘以因子收益”的结构，把线性映射替换为网络。两个模型的差别因此集中在一个函数的形状上。
