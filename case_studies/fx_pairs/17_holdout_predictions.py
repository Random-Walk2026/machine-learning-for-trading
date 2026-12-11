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
# <a id="holdout-predictions---fx-pairs"></a>
#
# # 留出期预测：外汇货币对
#
# 本笔记本为留出区间重新拟合验证阶段选定的唯一配置，并登记其预测。这里只写出预测；回测由 `18_holdout_backtest` 执行，结果的意义则由 `19_strategy_analysis` 分析。
#
# 选择结果不是参数，也不在这里作出。`resolve_solvent_carrier` 从基准、配置和风险叠加阶段已登记的验证回测中，限定为未破产的运行，读取夏普比率最高者。因此，本笔记本不可能选中一个在验证阶段并未排到第一的配置。
#
# 留出评估可以重复运行，这里不预注册，也不加锁、封存或设置准入关卡。规则只有一条：用截至留出窗口前的全部数据重新训练入选配置、生成预测，再用相同策略配置回测这些预测。因此正常重跑没有问题。如果有人运行五百次只引用最佳数字，这个数字就无法解释；症结是使用者的做法，软件无法杜绝。早期设计曾试图禁止这么做，代价却是结果无法修正：发现程序缺陷并修复后，错误的留出结果仍不能纠正，因为按当时设计，锁恰好是唯一不能修订的文件。
#
# **学习目标**
#
# - 按面板的实际观测网格推导留出区间，而非直接用日历天数倒推。
# - 从不可变的验证规格重建唯一的训练标识。
# - 登记留出预测，同时避免留出结果反过来影响选模。
#
# **书中位置**：第 16–20 章
#
# **先修条件**：`16_costs`。入选配置根据已登记的验证回测确定，因此所有负责登记候选回测的阶段都必须已运行。

# %%
# 中文说明
# 为留出区间重新拟合验证阶段选中的外汇配置。
"""Refit the validation-selected FX configuration on the holdout interval."""

import polars as pl

from case_studies.research import open_study
from case_studies.research.comparison import CandidateSet
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.research.models import (
    reconstruct_locked_model_request,
    validate_locked_model_run,
)
from case_studies.utils.strategy_analysis import resolve_solvent_carrier

# %% tags=["parameters"]
CASE_STUDY_ID = "fx_pairs"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
CANDIDATE_SET_NAME = "fx_pairs:holdout-candidates"

# %% [markdown]
# <a id="resolve-the-selection-and-the-holdout-interval-it-determines"></a>
#
# ## 确定入选配置及其对应的留出区间
#
# 选模使用的标签决定沿哪个观测网格向前倒推留出区间，因此要从入选运行的来源记录中读取标签。外汇案例的三个标签恰好共享一个日度网格，若在这里想当然地假定网格，这种巧合就会让错误的写法一直不被发现。
#
# 训练窗口在留出期开启之前提前一个完整的标签缓冲期结束，以观测数计量，确保最后一个训练标签的结果不会在留出期内才确定。缓冲取本案例各配置中的最大值：21 日远期收益要到标记交易日的三个星期后才兑现，而 1 日缓冲会让训练窗口仍然能够接触到三个星期的留出结果。

# %% tags=["results"]
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# 入选配置是在基准、配置和风险叠加阶段已登记且未破产的**验证**回测中夏普最高者。它由登记表解析得到，不在这里点名，因此本笔记本不会选中验证阶段未排第一的配置。`15_risk_management` 冻结了留出期可从中选取的集合；我们把集合传进解析步骤，不能事后才检查答案是否属于集合。两种检验并不等效。若候选场中包含保形方法，解析器会按全体共有的时间戳重排所有候选；一个从未获准的行也可能改变交集的覆盖范围，进而改变获准成员中谁胜出。外汇案例包含 194 项保形回测，所以这条路径实际会用到。即使事后的成员检查通过，答案也可能早已被不合格的行改变。
holdout_candidates = CandidateSet.one(study, name=CANDIDATE_SET_NAME)
carrier = resolve_solvent_carrier(CASE_STUDY_ID, admitted=frozenset(holdout_candidates.members))
# 显示文字：冻结的候选集 `{holdout_candidates.hash}`：共 `{len(holdout_candidates.members)}` 个成员，按原始夏普选出 `{holdout_candidates.best_validation_sharpe().hash}`
print(
    f"Frozen candidate set {holdout_candidates.hash}: "
    f"{len(holdout_candidates.members)} members, "
    f"raw-Sharpe pick {holdout_candidates.best_validation_sharpe().hash}"
)

validation_prediction = study.results.open(carrier["val_prediction_hash"])
prediction_record = validation_prediction.registry_record()
CHECKPOINT_KIND = prediction_record["checkpoint_kind"]
CHECKPOINT_VALUE = prediction_record["checkpoint_value"]

# 入选配置拟合时使用的标签决定沿哪个观测网格向前倒推留出区间，因此应从入选配置读取标签。外汇案例的三个标签共享一个日度网格，恰好可能使未验证的假设长期不被察觉。
observation_timeline = (
    pl.read_parquet(study.root / "labels" / f"{carrier['label']}.parquet")
    .get_column("timestamp")
    .unique()
    .sort()
    .to_list()
)
validation_spec = study.results.open(carrier["training_hash"]).spec()
holdout_spec = build_holdout_training_spec(
    study,
    validation_spec,
    timeline=observation_timeline,
    case_study=CASE_STUDY_ID,
)
holdout_fold = holdout_spec["computation"]["cv"]["folds"][0]

pl.DataFrame(
    {
        "field": [
            "selected backtest",
            "selected stage",
            "validation Sharpe",
            "family",
            "configuration",
            "label",
            "checkpoint",
            "validation training",
            "validation prediction",
            "holdout train window",
            "holdout evaluation window",
        ],
        "value": [
            carrier["val_backtest_hash"],
            str(carrier["val_stage"]),
            f"{carrier['val_sharpe']:.4f}",
            str(carrier["family"]),
            str(carrier["config_name"]),
            str(carrier["label"]),
            f"{CHECKPOINT_KIND}={CHECKPOINT_VALUE}",
            str(carrier["training_hash"]),
            validation_prediction.hash,
            f"{holdout_fold['train_start']} to {holdout_fold['train_end']}",
            f"{holdout_fold['val_start']} to {holdout_fold['val_end']}",
        ],
    }
)

# %% [markdown]
# <a id="refit-the-selected-configuration-on-the-holdout-fold"></a>
#
# ## 为留出折重新拟合入选配置
#
# 根据不可变验证规格重建训练请求，只重新设定折的区间及相应标识，使留出模型与验证模型唯一的差异是拟合所用数据。只发布已经选中的检查点。如果把留出重训的全部检查点都发布出去，下一本笔记本又可以从中挑选，这等于借另一个名称在留出集上选模。
#
# 运行后须核实一件规格自身无法证明的事：是否真的重新训练了。如果留出训练标识等于验证训练标识，说明重设折的信息什么也没改变；模型只是将验证阶段的拟合向后外推，而未用截至更晚区间之前的数据重新训练。

# %% tags=["results"]
request = reconstruct_locked_model_request(
    study,
    holdout_spec,
    checkpoint_kind=CHECKPOINT_KIND,
    checkpoint_value=CHECKPOINT_VALUE,
)
model_run = request.run()
if model_run.training.hash == carrier["training_hash"]:
    raise RuntimeError(
        f"the holdout refit produced the validation training identity "
        f"{carrier['training_hash']}, so it did not refit"
    )
if len(model_run.predictions) != 1:
    raise RuntimeError(
        f"the holdout refit published {len(model_run.predictions)} prediction sets; "
        "only the selected checkpoint may be published"
    )
prediction = model_run.predictions[0]

record = prediction.registry_record()
if record["split"] != "holdout":
    raise RuntimeError(f"the holdout refit published a {record['split']!r} prediction")
if record["checkpoint_kind"] != CHECKPOINT_KIND or record["checkpoint_value"] != CHECKPOINT_VALUE:
    raise RuntimeError(
        f"the holdout prediction is at checkpoint {record['checkpoint_kind']}="
        f"{record['checkpoint_value']}, not the carrier's {CHECKPOINT_KIND}={CHECKPOINT_VALUE}"
    )
if not prediction.complete:
    raise RuntimeError("the holdout prediction is incomplete")

# 完整性检查验证发布的预测文件，却不能证明持久化的拟合状态可以复现它。缓存运行即使遗失模型状态或状态不一致，也可能通过上面的检查，直到有人再次使用模型才报错。因此调用模型族自身的验证器读取该状态并返回摘要值，这是规格自身无法证明的运行信息。
fitted_state_digest = validate_locked_model_run(request, model_run)

# 显示文字：留出期训练运行：`{model_run.training.hash}`
print(f"Holdout training run:   {model_run.training.hash}")
# 显示文字：拟合状态摘要值：`{fitted_state_digest}`
print(f"Fitted-state digest:    {fitted_state_digest}")
# 显示文字：留出预测集：`{prediction.hash}`
print(f"Holdout prediction set: {prediction.hash}")

# %% [markdown]
# <a id="what-the-holdout-refit-covers"></a>
#
# ## 留出期重训覆盖了哪些数据
#
# 打印实际覆盖范围。如果某份留出预测没有报错就悄然缩短到小于折所声明的窗口，下游所有数字衡量的区间就会与本笔记本声称的区间不同。

# %% tags=["results"]
frame = prediction.load()
coverage = pl.DataFrame(
    {
        "field": ["prediction", "rows", "symbols", "sessions", "first session", "last session"],
        "value": [
            prediction.hash,
            str(frame.height),
            str(frame.get_column("symbol").n_unique()),
            str(frame.get_column("timestamp").n_unique()),
            str(frame.get_column("timestamp").min()),
            str(frame.get_column("timestamp").max()),
        ],
    }
)
coverage

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - 此处重新拟合的配置，已在上游验证阶段从不可变集合中选出。
# - 从留出期起点向前留足一个完整标签缓冲才到训练窗口的终点；缓冲按观测数而非日历天数计算。
# - 只发布已选检查点，下游无需也不能在多个留出结果之间再选一次。
