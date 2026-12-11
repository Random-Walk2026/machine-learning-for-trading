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
# <a id="equal-weight-backtest---fx-pairs"></a>
#
# # 等权回测：外汇货币对
#
# 本笔记本建立策略基准。每个决策时点，按货币对得分排序，多头侧和空头侧取相同数量并等权持有，再通过现有外汇回测引擎运行。每个完整的模型配置和检查点都接受评估。输入直接采用 Polars 目录中选出的行，无须把预测哈希复制到流程代码里。
#
# 这一步首次把模型变为策略。之前的阶段都只为货币对打分，没有说明你会持有什么，能获得多少收益。秩相关和 AUC 衡量排序是否包含信息，但一个模型即使在两项指标上都明显有信息，将排名转成仓位后依然可能亏钱。信息也许集中在流动性不足、实际无法持有的货币对上，或集中在多空两侧选不到的分布区间。这里生成的收益序列，是整条流程中第一个交易者有可能亲身经历的量，也是衡量后续各阶段的基准。
#
# 刻意用等权，可避免另作仓位大小的判断，使收益序列单独反映排名的贡献。其他权重都会把模型的信息与仓位规模的判断混合，这样资产配置笔记本就无法将改善归因于配置方法。
#
# **这些结果在登记表中如何出现。** 此类运行以 `stage='signal'` 登记，本笔记本用断言核实。该存储值标记正在改变的策略成分，此处是信号映射，并不表示回测之前还有一个独立的“信号阶段”。这些运行*就是*基准回测。文字描述宜用“基准回测”和“基准（等权）夏普”；避免写“信号夏普”，因为那会让读者以为是预测指标，而非交易策略的表现。
#
# **学习目标**
#
# - 在进行基准扫描前冻结精确的预测总体。
# - 将选定的目录行传给正式外汇引擎。
# - 核实每个声明的预测与组合规模组合各产生一项回测。
# - 把基准作为后续配置、风控和成本阶段共同的比较依据。
#
# **书中位置**：第 16 章
#
# **先修条件**：`12_model_analysis`。

# %%
# 中文说明
# 运行完整的外汇等权验证回测总体。
"""Run the complete equal-weight FX validation backtest population."""

import polars as pl
import yaml

from case_studies.research import (
    OfficialPopulation,
    open_study,
    plan_backtests,
    population_supersedes,
    research_name,
    reuse_disclosure,
    run_backtests,
    superseded_members,
)
from case_studies.utils.sweep_config import get_top_k_values_for
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds

# %% tags=["parameters"]
CASE_STUDY_ID = "fx_pairs"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
LABEL = ""
SPLIT = "validation"
TOP_K = 0
SEED = 42
RUN_SWEEP = True
FORCE_REBACKTEST = False
TOP_N_PREDICTIONS = None
POPULATION_NAME = ""
# 两者都指定来源链，而不锁定某个批次。它们替换的哈希 `59edb30b6271` 和 `16787d96bf75` 均不在登记表现存的任何链中，而发布名称是经 `research_name` 构造的，因此无法从哈希判断它们已经失效，还是仍在等待首次发布。`"live"` 无须作这种猜测，只需按本次运行实际发布的名称解析，而两个调用处都已经知道该名称。见 `case_studies.research.population.SUPERSEDES_LIVE`。
SUPERSEDES_EQUAL_WEIGHT_BASELINES: str = "live"
SUPERSEDES_VALIDATION_PREDICTIONS: str = "live"

# %% [markdown]
# <a id="select-the-exact-prediction-population"></a>
#
# ## 确定精确的预测总体
#
# 正式生产运行纳入模型笔记本目前发布的全部完整验证预测。对标签、配置或总体规模的限制属于预览控制，不得用来定义正式基准。
#
# **“目前发布什么”取决于来源链，目录本身回答不了。** 每行的 `identity_status` 根据它写入时所用的模式版本推导，表明登记表仍能理解该行，并不说明生成它的程序仍为该行背书。两者在模型重训前往往一致。重新拟合后，模型笔记本以相同名称发布第二个批次，第一个批次的预测集却仍完整保留在登记表中并标记为当前有效。只按目录筛选，就会把新旧两批都纳入扫描。运行不会失败，而会对双倍规模的总体报告每个成员都已完成，再将已退役的那一半也冻结进本案例后续各阶段使用的基准。
#
# `superseded_members` 向登记表查询：哪些标识已被后来批次退役，并且不再由任何有效批次列出？这恰是需要剔除的集合。此处 `tabular_dl` 和 `deep_learning` 两个总体各有一个退役批次，因为训练标识包含运行器自身的源文件，而这两个运行器在首次拟合结果登记后都发生过修改。下文显式打印因此剔除的数量。
#
# **已发布的总体本身也可能需要第二个批次。** 本笔记本发布的两个名称都对应标识列表。上游模型笔记本一旦重训，前述过滤会同时改变两个列表：预测总体失去退役成员，从它们解析出的基准回测也被移除。`OfficialPopulation.create` 不允许在已有名称下变更成员清单，除非指明新清单替代哪个快照。因此每个名称单独声明，并按模型笔记本相同的规则经由 `population_supersedes` 提交。这里两项初始为空，因为两个名称都还没有发布首个批次。第一次正式运行之后，再遇上游重训时，应填入首次运行所打印的哈希。

# %% tags=["results"]
set_global_seeds(SEED)
if SPLIT != "validation":
    raise ValueError("the baseline sweep uses validation predictions")
if FORCE_REBACKTEST:
    raise ValueError("identical complete backtests are reused by identity")
if not RUN_SWEEP:
    raise ValueError("set RUN_SWEEP=True to execute the visible baseline request")

study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
# 执行层级决定本次运行读写注册表中的哪个命名空间，
# 缩小范围的参数只决定本次运行覆盖该命名空间中的多少数据。
# 此前根据这些参数推断执行层级，混淆了两者的作用，导致任何缩小范围的运行都会去查找预览层级的预测。
# 因此，当上游提供的是正式层级的预测时，缩小范围的运行就一行记录也找不到。
# 测试套件检验的正是这种情况。
include_preview = EXECUTION_TIER == "preview"
catalog = study.predictions.table(include_preview=include_preview).filter(
    (pl.col("identity_status") == "current") & (pl.col("split") == SPLIT) & pl.col("complete")
)
if include_preview:
    catalog = catalog.filter(pl.col("execution_tier") == "preview")
else:
    catalog = catalog.filter(pl.col("execution_tier") == "canonical")
retired = superseded_members(study, member_kind="prediction")
if retired:
    offered = catalog.height
    catalog = catalog.filter(~pl.col("prediction_hash").is_in(list(retired)))
    # 显示文字：已被后续批次退役并排除：共 `{offered}` 项，其中 `{offered - catalog.height}` 项被剔除
    print(f"Retired by a later generation, excluded: {offered - catalog.height} of {offered}")
if LABEL:
    catalog = catalog.filter(pl.col("label") == LABEL)
if TOP_N_PREDICTIONS is not None:
    catalog = catalog.sort("label", "family", "config_name", "checkpoint_value").head(
        TOP_N_PREDICTIONS
    )

if catalog.is_empty():
    raise RuntimeError("the baseline request resolved no complete prediction rows")

# TOP_K 和 TOP_N_PREDICTIONS 都会缩小回测范围。缩减运行声明的成员名单与完整正式总体不同，而总体一旦写入便不可变，所以必须用自己的名称发布，不能把局部快照登记在正式名称下。执行层级是另一回事：正式运行也可以缩减，但不能自称覆盖完整总体。
if (
    (TOP_K or TOP_N_PREDICTIONS is not None or LABEL)
    and not include_preview
    and not POPULATION_NAME
):
    raise ValueError(
        "this run narrows the baseline sweep, so it cannot publish the canonical "
        "population; pass POPULATION_NAME to give it its own"
    )
if catalog.get_column("prediction_hash").n_unique() != catalog.height:
    raise RuntimeError("the baseline population contains duplicate prediction identities")

if not include_preview:
    predictions_name = research_name(CASE_STUDY_ID, "validation-predictions", scope=POPULATION_NAME)
    prediction_population = OfficialPopulation.create(
        study,
        name=predictions_name,
        member_kind="prediction",
        members=catalog.get_column("prediction_hash").to_list(),
        supersedes=population_supersedes(
            study, name=predictions_name, declared=SUPERSEDES_VALIDATION_PREDICTIONS
        ),
    )
    prediction_population.require_complete()
    # 显示文字：已冻结的预测总体：`{prediction_population.hash}`
    print(f"Frozen prediction population: {prediction_population.hash}")
else:
    # 显示文字：预览所选成员与正式预测总体相互隔离。
    print("Preview selection is isolated from the official prediction population.")

catalog.select(
    "label",
    "family",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "prediction_hash",
)

# %% [markdown]
# <a id="build-the-baseline-strategy-grid"></a>
#
# ## 构造基准策略网格
#
# `top_k` 是多头或空头每一侧的货币对个数。本账户允许卖空，因此引擎持有 `top_k` 个多头和 `top_k` 个空头，并将每侧限制在投资范围的一半以内，保证两侧不重叠。由此产生两个影响，读网格时需要区分：
#
# - 当 `top_k` 小于投资范围的一半时，排名决定*持有哪些货币对*。
# - 当 `top_k` 等于投资范围的一半时，每次再平衡都会持有全部货币对，排名只决定*方向*。此时网格考察的是集中度和多空方向暴露，持仓成员不变。
#
# `top_k` 若超过投资范围的一半，无法产生有别于恰好取一半时的组合：引擎会将其截到相同的两侧头寸，导致为完全一致的权重序列登记另一个标识。因此程序会拒绝含这种重复的网格。

# %%
universe_symbols = yaml.safe_load(
    (get_case_study_dir(CASE_STUDY_ID) / "config" / "setup.yaml").read_text()
)["universe"]["symbols"]
n_assets = len(universe_symbols)
max_sleeve = n_assets // 2

jobs = []
for label in sorted(catalog.get_column("label").unique()):
    selected = catalog.filter(pl.col("label") == label)
    top_k_values = [TOP_K] if TOP_K else get_top_k_values_for(CASE_STUDY_ID, label, n_assets)
    duplicates = sorted({value for value in top_k_values if value > max_sleeve})
    if duplicates:
        raise RuntimeError(
            f"top_k {duplicates} exceed the {max_sleeve}-pair sleeve ceiling for a long-short "
            f"account on {n_assets} pairs; the engine would clamp them to {max_sleeve} and register "
            "a duplicate weight series under a distinct identity"
        )
    for top_k in top_k_values:
        jobs.append(
            {
                "label": label,
                "top_k": top_k,
                "predictions": selected,
                "expected": selected.height,
            }
        )

pl.DataFrame(
    [
        {"label": job["label"], "top_k": job["top_k"], "prediction_sets": job["expected"]}
        for job in jobs
    ]
)

# %% [markdown]
# <a id="freeze-the-expected-baseline-population"></a>
#
# ## 冻结预期基准总体
#
# 在规划阶段解析每个回测标识，不执行回测也不写入回测结果。正式运行在第一个成员启动之前就冻结完整的预期集合，因此结果中能看见失败造成的缺口。
#
# 让缺口可见是这一步的目的。如果扫描只收集顺利完成的运行，发布的基准就取决于哪些运行碰巧成功。失败通常与被测对象有关：得分退化，或预测太稀疏以至填不满多头或空头一侧的配置，更容易失败，也更容易悄悄离开总体。存活者构成的基准因而显得比原本扫描的策略群更好，输出却不会说明剔除了哪些项。先声明预期集合，就能把这种悄然出现的“改善”变为明确的不完整总体，并拒绝发布它。

# %% tags=["results"]
planned_hashes = []
for job in jobs:
    plan = plan_backtests(
        study,
        predictions=job["predictions"],
        signal={"method": "equal_weight_top_k", "top_k": job["top_k"]},
        chapter="16",
    )
    if len(plan.members) != job["expected"]:
        raise RuntimeError("a baseline plan omitted a selected prediction")
    planned_hashes.extend(plan.expected_hashes)

if len(planned_hashes) != len(set(planned_hashes)):
    raise RuntimeError("two planned baseline jobs collapse to the same backtest identity")

baseline_population = None
if not include_preview:
    baselines_name = research_name(CASE_STUDY_ID, "equal-weight-baselines", scope=POPULATION_NAME)
    baseline_population = OfficialPopulation.create(
        study,
        name=baselines_name,
        member_kind="backtest",
        members=planned_hashes,
        supersedes=population_supersedes(
            study, name=baselines_name, declared=SUPERSEDES_EQUAL_WEIGHT_BASELINES
        ),
    )
    # 显示文字：已冻结的预期基准总体：`{baseline_population.hash}`
    print(f"Frozen expected baseline population: {baseline_population.hash}")
else:
    # 显示文字：预览回测不进入正式总体和选择流程。
    print("Preview backtests remain outside official populations and selection.")

# %% [markdown]
# <a id="run-every-catalog-row-through-the-fx-engine-then-validate-what-was-frozen"></a>
#
# ## 将每个目录行交给外汇引擎执行，再核验冻结的集合
#
# 每个入选行产生一项独立回测。循环不设“报错后继续”的分支：只要一个成员失败，预先声明的总体就不完整，发布也会停止。
#
# 在填充总体的同一单元中核验总体，因为两步本是一件事的两个部分。首个成员运行之前就已写下预期集合，只有 `require_complete` 能将其从一份声明变为已发布的结果。所有计划中的模型、检查点和组合规模都执行完成，检查才能通过。

# %% tags=["results"]
# 除非分别计数，全部重算与完全复用两种扫描会打印同样的摘要。对于标识已登记且完整的成员，`run_backtests` 会直接返回结果以避免重复运行，重跑因而负担得起。但只看总体成员数，无法知道本次到底做了多少计算。
#
# 运行器知道各成员的结果从何而来，会在 `execution.diagnostics` 中逐项以 `status` 记录为“reused”（已复用）或“completed”（已完成）。改用登记哈希比对会双向出错：已登记但不完整的回测也在哈希集合内，重算后会误报复用；而预览重跑所读的表默认排除预览行，又会把所有复用的成员都报成重新计算。
run_status: list[str] = []
backtests = []
for job in jobs:
    execution = run_backtests(
        study,
        predictions=job["predictions"],
        signal={"method": "equal_weight_top_k", "top_k": job["top_k"]},
        chapter="16",
    )
    if len(execution.results) != job["expected"]:
        raise RuntimeError("a baseline member disappeared during execution")
    backtests.extend(execution.results)
    run_status.extend(entry["status"] for entry in execution.diagnostics)

expected_count = sum(job["expected"] for job in jobs)
if len(backtests) != expected_count:
    raise RuntimeError(f"expected {expected_count} baseline runs, found {len(backtests)}")
if {result.hash for result in backtests} != set(planned_hashes):
    raise RuntimeError("completed baseline identities differ from the frozen plan")
if any(not result.complete for result in backtests):
    raise RuntimeError("the baseline population contains an incomplete backtest")

backtest_rows = pl.DataFrame(
    [
        {
            "backtest_hash": result.hash,
            "prediction_hash": result.registry_record()["prediction_hash"],
            "stage": result.registry_record()["stage"],
            "complete": result.complete,
        }
        for result in backtests
    ]
)
if set(backtest_rows.get_column("stage")) != {"signal"}:
    raise RuntimeError("equal-weight baseline runs must register with stage='signal'")

served = run_status.count("reused")
# 显示文字：等权基准：`{reuse_disclosure(len(backtests) - served, served)}`，总体内共 `{len(backtests)}` 项
print(
    f"Equal-weight baselines: {reuse_disclosure(len(backtests) - served, served)}, "
    f"{len(backtests)} in the population"
)

if not include_preview:
    if baseline_population is None:
        raise RuntimeError("the canonical baseline population was not frozen before execution")
    baseline_population.require_complete()
    # 显示文字：正式等权总体：`{baseline_population.hash}`
    print(f"Official equal-weight population: {baseline_population.hash}")

backtest_rows

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - 基准回测评估每个完整的模型配置及其各个检查点。总体规模等于配置数乘以检查点数，再乘以组合规模的取值数。这个乘积就是后续每次比较所依据的试验总数。
# - 等权使排名本身的贡献可以单独衡量。后续的资产配置、风险和成本阶段都以等权基准为参照，因此要先计算这一基准。
# - 目录行直接传给现有的外汇回测引擎。
# - 总体的成员名单一经确定便不可变，因此可以看出哪些任务缺失或失败。失败与被衡量的表现有关，只发布成功完成的成员会美化扫描结果。
# - 这些行带有 `stage='signal'`。它们就是基准回测。该字段标明本轮改变的是哪个策略组成部分，并不代表回测之前还有一个阶段。
#
# 这里的夏普比率都是在同一段历史数据上得到的验证结果。大型网格中的最高值之所以高，部分原因就在于试验次数多。本阶段无法区分一个配置是持续具有良好的排序能力，还是仅在这段历史中排得好。留出评估正是为了作出这一区分。留出集只在最后使用一次，评估范围包括整个候选集，而非仅限于排名第一的配置。
