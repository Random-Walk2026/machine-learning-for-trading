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
# <a id="us-equities-panel-refitting-the-selected-configuration-for-the-holdout"></a>
#
# # 美国股票面板：为留出期重新拟合入选配置
#
# 到目前为止，本案例的每个结果都在验证折上测得，所有选择也都看过这些结果再作出：选择哪一类模型、哪一种配置，多头和空头各持多少只股票，如何分配仓位，叠加哪些风控，以及每笔交易按什么标准收费。通过这种方式筛选出的成绩，不能同时作为选择正确的证据，否则排名与论据用的都是同一项测量。
#
# 留出期是整个筛选流程从未据以作出选择的窗口，对应 `config/setup.yaml` 中的 `evaluation.holdout_start` 至 `evaluation.holdout_end`。从 [`16_backtest`](16_backtest.ipynb) 到 [`19_costs`](19_costs.ipynb) 的笔记本都不读取该窗口。本篇用窗口开启前可得的历史重新拟合入选配置，再为留出期生成预测。本篇仅发布预测；[`21_holdout_backtest`](21_holdout_backtest.ipynb) 将其转化为收益序列，[`22_strategy_analysis`](22_strategy_analysis.ipynb) 再读取两类结果并给出区间。
#
# **留出预测并非直接拿验证模型给后续窗口打分。** 第 2 节重新拟合模型，训练区间在窗口开启前结束。新的训练标识使重新拟合可以核实：标识包含交叉验证区间，如果本次运行返回的仍是验证期训练哈希，就说明并未进行规定的重估。第 3 节专门检查这一点，失败时会抛出异常。
#
# **学习目标**
#
# - 依据既有声明推导留出重训区间，说明区间两端分别由哪项声明提供。
# - 解释为何训练上界需比留出期开端提前一个标签期限，以及若间隔为零会泄漏什么。
# - 将留出预测集理解为对单一配置的一次测量，避免把它当成对多个配置的比较。
# - 解释如果希望在同一窗口评估第二种配置，笔记本为何应拒绝，而非替换第一种。
#
# **教材对应内容**：第 20 章第 20.2 节
#
# **先修内容**：[`19_costs`](19_costs.ipynb) 是最后一个进行筛选的阶段；
# 本篇重估的正是它据以计算交易成本的配置。
#
# **输出**：一个训练运行和一组预测，二者均登记在 `split='holdout'`。没有
# 回测、筛选或配置间比较。

# %%
# 中文说明
# 美国股票面板：重新拟合入选配置，为留出窗口生成预测。
"""US equities panel: refit the selected configuration and predict the holdout window."""

import polars as pl

from case_studies.research import open_study
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.research.models import reconstruct_locked_model_request
from case_studies.utils.registry import training_hash_from_spec
from case_studies.utils.strategy_analysis import (
    holdout_generations_to_retire,
    registered_holdout_generations,
    resolve_solvent_carrier,
)
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)

# %% [markdown]
# <a id="1-which-configuration-the-holdout-runs"></a>
#
# ## 1. 留出期运行哪种配置
#
# 留出期采用本案例最终报告的配置，通过与 [`19_costs`](19_costs.ipynb) 计算成本时相同的 `resolve_solvent_carrier` 解析。这里有意再次解析，而不传递哈希值，使两本笔记本在构造上保持一致。如果一个地方抄下某个哈希、另一个地方照读，重新运行扫描后便可能失效。
#
# 这项选择不涉及任何留出数据。入选者是在基准、配置和风控叠加几个验证阶段中跨阶段排名第一的配置，在本篇开始前就已固定。在这个面板上，排名第一者不一定来自风控阶段，因此明确打印其来源阶段。

# %%
carrier = resolve_solvent_carrier(CASE_STUDY_ID)
# 显示文字：入选配置：`{carrier['val_backtest_hash']}`  阶段=`{carrier['val_stage']}`  模型族=`{carrier['family']}`  配置=`{carrier['config_name']}`  标签=`{carrier['label']}`
print(
    f"Selected configuration: {carrier['val_backtest_hash']}  stage={carrier['val_stage']}  "
    f"family={carrier['family']}  config={carrier['config_name']}  "
    f"label={carrier['label']}"
)
# 显示文字：验证期夏普比率 `{carrier['val_sharpe']:.3f}`，最大回撤 `{carrier['max_drawdown']:.3f}`
print(
    f"  validation Sharpe {carrier['val_sharpe']:.3f}, max drawdown {carrier['max_drawdown']:.3f}"
)
# 显示文字：拟合该配置的训练运行：`{carrier['training_hash']}`
print(f"  fitted by training run {carrier['training_hash']}")

# %% [markdown]
# 检查点也是配置的一部分。如果某模型族按预定计划为各检查点分别发布预测集，入选配置的预测集就对应其中一个检查点。重训时若忽略它，得到的会是训练结束处的模型，而非当初参与排名的那个模型。没有检查点维度的模型族在两列都保存 NULL，这些空值原样传递。

# %%
validation_prediction = study.results.open(carrier["val_prediction_hash"])
prediction_record = validation_prediction.registry_record()
CHECKPOINT_KIND = prediction_record["checkpoint_kind"]
CHECKPOINT_VALUE = prediction_record["checkpoint_value"]
print(f"Checkpoint: {CHECKPOINT_KIND}={CHECKPOINT_VALUE}")

# %% [markdown]
# <a id="2-the-window-and-the-model-that-is-allowed-to-see-it"></a>
#
# ## 2. 留出窗口与允许用于该窗口的模型
#
# 留出窗口并非在此处另外选择。它使用本案例 `setup.yaml` 中的 `evaluation.holdout_start` 和 `evaluation.holdout_end`，并经由推导验证折与切分回测数据时共用的 `canonical_window` 读取，因此这三处不会产生分歧。
#
# 训练区间使用留出窗口之前可用的全部历史，上界另扣除标签缓冲期。**缓冲有多长，取决于最终入选的标签。** 本面板声明了三种标签 `fwd_ret_1d`、`fwd_ret_5d` 和 `fwd_ret_21d`，对应一个、五个、二十一个交易日的缓冲。程序读取入选标签的缓冲长度，没有默认假定其中一种。标记为 `t` 的样本，其结果直到 `t` 加上预测期限之后才能知晓；如果训练一直用到留出窗口开启当日，就会把需借助窗口内收益才能确定的标签用于拟合。下方打印两端边界，读者可自行核对间隔。
#
# 配置的其余部分照原样沿用。不能直接沿用的内容，包括入选资格清单，以及该模型族根据每折自身训练行确定的参数，均针对留出折重新计算。若它们原样照搬，实际上只是在拟合与验证折绑定的模型，却称为留出重训。

# %%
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

fold = holdout_spec["computation"]["cv"]["folds"][0]
# 显示文字：留出折 `{fold['fold']}`
print(f"Holdout fold {fold['fold']}")
print(f"  trains   {fold['train_start']} -> {fold['train_end']}")
print(f"  predicts {fold['val_start']} -> {fold['val_end']}")
# 显示文字：标签缓冲期：`{holdout_spec['computation']['cv']['request']['label_buffer']}`
print(f"  label buffer: {holdout_spec['computation']['cv']['request']['label_buffer']}")

# 缓冲期以验证折为参照来衡量，最后一个验证折在留出窗口开启前结束。将验证折和留出窗口的相关日期一并打印出来，读者就能核对其间的间隔。
validation_folds = validation_spec["computation"]["cv"]["folds"]
latest_validation_end = max(str(entry["val_end"]) for entry in validation_folds)
# 显示文字：验证折数：`{len(validation_folds)}`，最晚的评估结束时间为 `{latest_validation_end}`
print(f"Validation folds: {len(validation_folds)}, latest evaluation end {latest_validation_end}")
# 显示文字：留出训练结束于 `{fold['train_end']}`，留出窗口开启于 `{fold['val_start']}`
print(f"Holdout training ends {fold['train_end']}, holdout opens {fold['val_start']}")

# %% [markdown]
# <a id="3-fit-and-register-the-predictions"></a>
#
# ## 3. 拟合并登记预测
#
# `reconstruct_locked_model_request` 根据上述规格构建请求。它的名称来自一种本案例未使用的锁定留出流程；实际接收的是训练规格与检查点，无需传入锁。使用它是因为只有这一调用会拒绝与传入规格不完全一致的请求：训练标识、检查点计划、特征来源及运行参数均在拟合前核对。
#
# 下方必须出现新的训练标识，因为它涵盖交叉验证区间，而留出折不属于十六个验证折。若返回验证训练哈希，就说明没有真正重估，因此通过检查明确验证。
#
# **这个窗口只承载一种配置，本笔记本不提供绕过限制的办法。** 检查针对入选配置本身，只有两种结果。若入选配置不变，重复执行就是幂等重放：规格推导具有确定性，且已由训练标识覆盖，因此返回相同标识，直接复用注册表里的拟合结果，无须重新训练。若入选配置已变，程序会列出新旧两种配置并拒绝继续。
#
# 之所以没有“替换”开关，是因为替换记录不能撤销此前已经看过的结果。选择新配置时可能已受到旧留出数字的影响，删除记录也无法消除这种影响。若允许这样切换，案例便可第二次查看同一窗口，而注册表中却只留下看过一次的记录；这会使样本外声明失实，而不只是使证据较弱。

# %%
holdout_training_hash = training_hash_from_spec(holdout_spec)
this_generation = (holdout_training_hash, (CHECKPOINT_KIND, CHECKPOINT_VALUE))
retire = holdout_generations_to_retire(CASE_DIR, this_generation=this_generation)
# 某条记录的训练运行若没有登记交叉验证切分，就无法证明它属于哪种情况。自动删除会丢弃一个尚未被证实错误的结果，因此应停止运行。
if retire.unattributable:
    raise RuntimeError(
        "the holdout window carries prediction sets whose training runs record no CV split, "
        "so whether they were refitted for the holdout cannot be established: "
        + ", ".join(
            f"{row['prediction_hash']} (training {row['training_hash']})"
            for row in retire.unattributable
        )
        + ". Establish what produced them before registering another evaluation on the same "
        "window; this notebook will not delete a row it cannot show is not a holdout result."
    )
# 若训练运行声明的是非留出交叉验证，则该行不能报告为留出结果，也不宜无人审核就删除。`generate_holdout` 会在留出折重训，却随后将预测登记在验证训练标识下。因此，这类记录可能是验证拟合模型在留出窗口上发布的预测，也可能是真正重训却登记错了标识。
if retire.not_out_of_sample:
    raise RuntimeError(
        "the holdout window carries prediction sets whose training runs declare a CV split "
        "other than the holdout: "
        + ", ".join(
            f"{row['prediction_hash']} ({row['config_name']}, training {row['training_hash']})"
            for row in retire.not_out_of_sample
        )
        + ". Each is either a validation-fitted model published over the window, which is not "
        "an out-of-sample result, or a refit registered under its validation training identity, "
        "which the retired `20_strategy_synthesis/holdout.py::generate_holdout` wrote until it "
        "was deleted on 2026-09-12 - and the registry cannot tell those apart. This notebook has no way past that: establish which it is and "
        "resolve it through the registry's own lifecycle, which records that the row was retired."
    )
superseded = list(retire.superseded)
if superseded:
    raise RuntimeError(
        "the holdout window already carries a refit of a different configuration: "
        + ", ".join(
            f"{row['prediction_hash']} ({row['config_name']}, training {row['training_hash']})"
            for row in superseded
        )
        + f". This run would evaluate {carrier['config_name']} (training "
        f"{holdout_training_hash}, checkpoint {CHECKPOINT_KIND}={CHECKPOINT_VALUE}) on the same "
        "window, which would be a second configuration measured on a period this case study "
        "reports as unseen. This notebook has no way past that: deleting the earlier generation "
        "would not undo having observed it, and the selection bias it introduces is not removed "
        "by removing the rows. Either leave the selection where it was, or retire the earlier "
        "evaluation through the registry's own lifecycle, which records that a second look was "
        "taken."
    )

# %% tags=["results"]
request = reconstruct_locked_model_request(
    study,
    holdout_spec,
    checkpoint_kind=CHECKPOINT_KIND,
    checkpoint_value=CHECKPOINT_VALUE,
)
model_run = request.run()
holdout_prediction = model_run.predictions[0]

if model_run.training.hash == carrier["training_hash"]:
    raise RuntimeError(
        "the holdout refit produced the validation training identity "
        f"{carrier['training_hash']}, which means it did not refit"
    )
# 显示文字：留出训练运行：`{model_run.training.hash}`
print(f"Holdout training run:   {model_run.training.hash}")
# 显示文字：留出预测集：`{holdout_prediction.hash}`
print(f"Holdout prediction set: {holdout_prediction.hash}")

# %% [markdown]
# 从注册表回读预测集实际覆盖的范围，不只看原请求。只有拟合确实发布了声明的内容，二者才吻合。可用数量核对窗口：这是日频面板，交易日数应为窗口内的交易日数量，总行数相当于在各交易日分别计入当天符合资格的证券后加总。

# %% tags=["results"]
record = holdout_prediction.registry_record()
predictions = holdout_prediction.load()
# 显示文字：切分=`{record['split']}`  检查点=`{record['checkpoint_kind']}`=`{record['checkpoint_value']}`
print(
    f"split={record['split']}  checkpoint={record['checkpoint_kind']}={record['checkpoint_value']}"
)
# 显示文字：行数=`{predictions.height:,}`  交易日数=`{predictions['timestamp'].n_unique():,}`
print(f"rows={predictions.height:,}  sessions={predictions['timestamp'].n_unique():,}")
print(
    f"  {predictions['timestamp'].min()} -> {predictions['timestamp'].max()}, "
    f"{predictions['symbol'].n_unique():,} names"
)

# %% [markdown]
# 列出注册表中的每一组留出预测，并显示其模型是否针对该窗口重训。由于注册表不可变，后来查看记录的读者会看到其中所有内容，现在就应全部列出，不应暗自偏好某一组。不论数值看起来怎样，标为 VALIDATION-FITTED（验证期拟合）的行都不能作为这里要求的样本外结果。

# %% tags=["results"]
for row in registered_holdout_generations(CASE_DIR):
    note = (
        "refitted for the holdout" if row["refitted"] else "VALIDATION-FITTED - not out of sample"
    )
    # 显示文字：`{row['prediction_hash']}`  训练=`{row['training_hash']}`  `{row['config_name']}`  `{note}`
    print(
        f"  {row['prediction_hash']}  training={row['training_hash']}  {row['config_name']}  {note}"
    )

# %% [markdown]
# <a id="what-this-notebook-establishes-and-what-it-does-not"></a>
#
# ## 本笔记本确认了什么，哪些问题仍未回答
#
# 本篇确认了一件事：案例选定的配置生成了一组覆盖留出窗口的预测，其拟合数据的截止时间比留出窗口开启时间早整整一个标签期限。这是提出样本外结论的前提，结论本身尚待检验。这里还无法判断预测质量，因为这些预测尚未经过评分，也尚未用于确定仓位或执行交易。
#
# 严格来说，这并未使留出期成为一次全新的检验。配置经过验证折上的筛选才进入本篇，每个进入此处的配置都会使用该窗口一次。这里消除的是一种具体的循环论证：在原本用来评判模型的时期内，直接对验证阶段拟合的模型评分。
#
# 重跑本篇无须重新拟合：同一配置会推导出相同的训练标识，注册表会直接返回已有的拟合结果。评估另一种配置则是再次使用留出窗口，上文的检查会拒绝执行。
#
# **下一篇：** [`21_holdout_backtest`](21_holdout_backtest.ipynb)。
