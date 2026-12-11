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
# <a id="cme-futures-holdout-predictions"></a>
#
# # CME 期货：留出集预测
#
# **第 20 章 - 样本外评估**
#
# 到目前为止，本案例研究中的所有数值都在验证期内测得，所有选择也都依据这些数值作出：选哪个模型族、用哪种配置、如何确定头寸规模，以及是否值得加入风险控制措施。按这种方式选出的结果，不能同时用来证明选择合理，否则，用于排名和用于佐证的就是同一次测量。
#
# 留出集是此前未用于作出任何选择的时间窗口，从 2024-01-01 到 2025-12-31。本笔记本用窗口开始前可获得的历史数据拟合选定的配置，并写出该配置在窗口内的预测结果。
# [`18_holdout_backtest`](18_holdout_backtest.ipynb) 按本案例研究最终确定的头寸规模设定，将这些预测转换为收益率序列，[`19_strategy_analysis`](19_strategy_analysis.ipynb) 则读回预测结果和收益率序列。
#
# **本笔记本特别注意的问题**
#
# 生成留出集预测，不等于用验证阶段的模型在更晚的窗口上打分。两种做法中，模型拟合时见到的数据不同，只有前者属于样本外预测。第 3 节会重新拟合模型，新的训练标识使这次重新拟合有据可查。如果运行返回的仍是验证阶段的训练哈希值，就说明没有重新拟合。
#
# 要让重新拟合有意义，本案例研究还必须解决第二个问题。`04_model_based_features` 针对每个时段分别拟合 ARIMA 和隐马尔可夫模型，因此，文件中未写入的时段既没有预测值，也没有市场状态概率。此前，留出期被追加到了折的规格中，却没有为该时段生成这些特征，导致模型在接受评估的窗口内只能读到九个特征中的两个。现在，特征文件中包含专供留出期使用的版本：在窗口开始前的最后一个交易日估计系数，随后在整个窗口内用固定的系数向前滚动计算。
#
# **前置步骤：** [`16_costs`](16_costs.ipynb)，其中确定了留出集评估使用的配置。
#
# **范围：** 一次训练运行和一个预测集。这里不做回测、选择或比较，这些工作由笔记本 18 和 19 完成。

# %%
# 中文说明
# CME 期货：留出集预测。
"""CME Futures: Holdout Predictions."""

import polars as pl

from case_studies.research import open_study
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.research.models import reconstruct_locked_model_request
from case_studies.utils.notebook_contracts import require_bool_parameter
from case_studies.utils.registry import training_hash_from_spec
from case_studies.utils.registry.maintenance import delete_prediction_generation
from case_studies.utils.strategy_analysis import (
    holdout_generations_to_retire,
    registered_holdout_generations,
    resolve_solvent_carrier,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from utils.paths import get_case_study_dir

apply_notebook_warning_policy()

# %% tags=["parameters"]
CASE_STUDY_ID = "cme_futures"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
# 是否允许本次运行替换由其他配置生成的一版留出集结果。
# 默认关闭，见第 3 节。
#
# 设置这个开关，是因为留出集可以重复使用。这是有意作出的规定，并非疏漏。不得参考留出集的规则所禁止的是依据留出集作选择：这里评估的配置按验证期回测的夏普比率选出，留出集上的任何数值都不会反馈到这项选择中。规则没有限制评估可以计算多少次。结果有误就删除并重新运行，不能仅因结果已被看到就保留下来。此前正是因为把这条规则理解成了使用次数上的硬性限制，才给窗口加了一层锁，现在正在移除这层锁。这里的检查针对一个范围更窄、确实存在的问题：防止两版结果同时可读，这样下游使用者就不必在两者之间作选择，也无人能挑选自己偏好的数值来引用。
REPLACE_HOLDOUT = False

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)


def _delete_holdout_generation(case_dir, prediction_hash):
    # 中文说明
    # 删除一个留出集预测集及所有与之关联的登记记录。
    #
    # 这些行会直接删除，而不只是加上标记。只要留出集评估结果仍可读取，就仍有人能够引用其中的数值，而删除的目的就是让这个数值不再可供引用。
    #
    # 级联删除逻辑位于 `case_studies/utils/registry/maintenance.py`，它根据数据库模式确定子表，因此，基于该版预测的所有回测，以及引用该版预测或这些回测的所有行，都会一并删除。
    """Remove one holdout prediction set and everything registered against it.

    The rows go rather than being marked, because a holdout evaluation that is still
    readable is still a number someone can quote, and the point of removing it is that it
    should not be one.

    The cascade lives in `case_studies/utils/registry/maintenance.py` and derives the child
    tables from the schema, so every backtest on the generation and every row referencing
    either goes with it.
    """
    deleted = delete_prediction_generation(case_dir / "run_log" / "registry.db", prediction_hash)
    for table, n in sorted(deleted.items()):
        # 显示文字：已从 `{table}` 删除 `{n:>3}` 行
        print(f"  deleted {n:>3} from {table}")


# %% [markdown]
# <a id="1-which-configuration-the-holdout-runs"></a>
#
# ## 1. 留出集评估使用哪种配置
#
# 留出集评估使用本案例研究报告的配置，确定配置时调用的 `resolve_solvent_carrier` 与 [`16_costs`](16_costs.ipynb) 使用的是同一个函数。这里有意再次调用选择器来确定配置。两个笔记本必须从设计上保证选出同一个配置；如果只是在一个笔记本中记下哈希值，再由另一个读取，那么一旦参数扫描的结果重建，先前记下的哈希值就未必还对应当前选定的配置。
#
# 选择配置时没有使用任何留出集信息。选定的是验证期排名第 1 的配置，在本笔记本运行之前就已确定。

# %%
carrier = resolve_solvent_carrier(CASE_STUDY_ID)
# 显示文字：选定的配置：`{carrier['val_backtest_hash']}`  阶段=`{carrier['val_stage']}`  模型族=`{carrier['family']}`  配置=`{carrier['config_name']}`  标签=`{carrier['label']}`
print(
    f"Selected configuration: {carrier['val_backtest_hash']}  stage={carrier['val_stage']}  "
    f"family={carrier['family']}  config={carrier['config_name']}  "
    f"label={carrier['label']}"
)
# 显示文字：验证期夏普比率 `{carrier['val_sharpe']:.3f}`，最大回撤 `{carrier['max_drawdown']:.3f}`
print(
    f"  validation Sharpe {carrier['val_sharpe']:.3f}, max drawdown {carrier['max_drawdown']:.3f}"
)
# 显示文字：由训练运行 `{carrier['training_hash']}` 拟合
print(f"  fitted by training run {carrier['training_hash']}")

# %% [markdown]
# 检查点是配置的一部分，要从选定配置自身的预测集中读取，不能靠假定。本案例研究拟合的所有模型族都在训练结束时发布预测，因此这里的值是 `final`，不带迭代次数。实际读取这个值，才能确认情况确实如此。如果今后某个模型族改为按计划分阶段发布预测，这里就会指明它的某个检查点。重新拟合时若忽略该检查点，得到的将是训练结束时的模型，而不是当初参与排名的模型。

# %%
validation_prediction = study.results.open(carrier["val_prediction_hash"])
prediction_record = validation_prediction.registry_record()
CHECKPOINT_KIND = prediction_record["checkpoint_kind"]
CHECKPOINT_VALUE = prediction_record["checkpoint_value"]
print(f"Checkpoint: {CHECKPOINT_KIND}={CHECKPOINT_VALUE}")

# %% [markdown]
# <a id="2-the-window-and-the-model-that-is-allowed-to-see-it"></a>
#
# ## 2. 留出集窗口与可在该窗口上预测的模型
#
# 留出集窗口并非在这里选定。其起止日期由本案例研究自身 `setup.yaml` 中的 `evaluation.holdout_start` 和 `evaluation.holdout_end` 指定。这里通过 `canonical_window` 读取，推导各折和截取回测区间时也使用同一函数，因此三处的窗口必然一致。
#
# 训练区间涵盖留出集窗口之前所有可用的数据，但截止日期受标签缓冲期限制。设置缓冲期是为了避免最后一个训练标签的结果落在留出期内：本案例研究以作出决策的交易日作为每行的日期，标签则从该日向前看，因此，如果某行的日期距 2024-01-01 不足一个预测期限，它对应的结果就会在留出期内实现。因此，缓冲期的交易日数等于预测期限：`fwd_ret_5d` 为 5 个交易日，`fwd_ret_21d` 为 21 个交易日。推导训练截止日期时，以所有已声明标签中最长的预测期限为准，而不只看当前拟合所用的标签，从而确保所有标签都不越界。将间隔设为零会造成数据泄漏，谈不上保守，因此推导时不允许默认采用零间隔。
#
# 其余配置原样沿用。无法沿用的字段包括符合条件的样本清单，以及该模型族根据每折自身的训练行确定的任何参数，这些都要针对留出集折重新计算。若连这些字段也照搬，拟合出的模型仍以验证折为依据，却被称作重新训练的模型。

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
# 显示文字：留出集折 `{fold['fold']}`
print(f"Holdout fold {fold['fold']}")
print(f"  trains  {fold['train_start']} -> {fold['train_end']}")
print(f"  predicts {fold['val_start']} -> {fold['val_end']}")
# 显示文字：标签缓冲期：`{holdout_spec['computation']['cv']['request']['label_buffer']}`
print(f"  label buffer: {holdout_spec['computation']['cv']['request']['label_buffer']}")

# 缓冲期以验证折为参照衡量，最后一个验证折在留出期开始前结束。打印两边的日期，读者就能自行核对间隔，无须只凭推导结果下结论。
validation_folds = validation_spec["computation"]["cv"]["folds"]
latest_validation_end = max(str(entry["val_end"]) for entry in validation_folds)
# 显示文字：验证折数：`{len(validation_folds)}`，最晚评估结束日期 `{latest_validation_end}`
print(f"Validation folds: {len(validation_folds)}, latest evaluation end {latest_validation_end}")
# 显示文字：留出集模型训练截止日期 `{fold['train_end']}`，留出期开始日期 `{fold['val_start']}`
print(f"Holdout training ends {fold['train_end']}, holdout opens {fold['val_start']}")

# %% [markdown]
# <a id="3-fit-and-register-the-predictions"></a>
#
# ## 3. 拟合模型并登记预测结果
#
# `reconstruct_locked_model_request` 根据上述规格构建请求。它的名称源自本案例研究已停用的留出集锁定流程。它接收训练规格和检查点，无须传入锁。这里使用它，是因为只有这个调用会拒绝与传入规格不完全一致的请求：在开始任何拟合之前，它会核对训练标识、检查点计划、特征血缘和运行时参数。
#
# 下面的训练标识必须是新的，因为标识涵盖交叉验证区间，而留出集折不属于任何一个验证折。如果运行返回验证阶段的训练哈希值，就说明没有重新拟合。
#
# **窗口每次只保留一种配置。** 留出集评估可以重新运行，但每次都有代价：每多评估一种配置，就多看了一次本案例研究报告为未见数据的时段。如果评估了两种配置却对此只字不提，那么关于该时段的说法就不再属实。
#
# 因此，下面检查的是选定的配置，而非笔记本本身，结果只有两种。如果选定的配置没有变化，重复运行就是幂等的：推导过程是确定性的，训练标识也涵盖了这项推导，因此会得到相同的标识，并直接从注册表取回拟合结果。如果选定的配置已改变，检查就会拒绝继续，列出两种配置并停止运行。
#
# 只有 `REPLACE_HOLDOUT` 能让运行继续，而且执行的是替换，不是追加：旧版结果的记录会被删除，因此注册表中绝不会同时保留同一留出集窗口的两份重新拟合结果，下游也无须在两者之间作选择。删除意味着放弃先前的评估确实要付出代价。如果新旧两版并存，读者就可以任意选取自己偏好的数值。

# %%
holdout_training_hash = training_hash_from_spec(holdout_spec)
this_generation = (holdout_training_hash, (CHECKPOINT_KIND, CHECKPOINT_VALUE))
retire = holdout_generations_to_retire(CASE_DIR, this_generation=this_generation)
# 如果某行对应的训练运行未记录交叉验证划分，就无法判定是否针对留出集重新拟合。仅据此删除该行，就会丢弃一项尚未证实有误的结果。因此遇到这种情况会停止运行。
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
# 如果某行对应的训练运行声明使用了留出集以外的交叉验证划分，就不能将其报告为留出集结果，也不能在未经核实的情况下自动删除：`generate_holdout` 会针对留出集折重新拟合，却将预测登记在验证阶段的训练标识下。因此，这种记录可能来自验证阶段拟合的模型在留出期内发布的预测，也可能来自确实重新拟合、但登记在错误标识下的模型。此前没有逻辑处理这种情况：这里原先用 `row["refitted"]` 过滤，恰好把这些行排除在拒绝运行的检查以及之后的所有处理之外。
require_bool_parameter("REPLACE_HOLDOUT", REPLACE_HOLDOUT)
if retire.not_out_of_sample and not REPLACE_HOLDOUT:
    raise RuntimeError(
        "the holdout window carries prediction sets whose training runs declare a CV split "
        "other than the holdout: "
        + ", ".join(
            f"{row['prediction_hash']} ({row['config_name']}, training {row['training_hash']})"
            for row in retire.not_out_of_sample
        )
        + ". Each is either a validation-fitted model published over the window, which is "
        "not an out-of-sample result, or a refit registered under its validation training "
        "identity, which `20_strategy_synthesis/holdout.py::generate_holdout` produces - and "
        "the registry cannot tell those apart. Establish which, then set REPLACE_HOLDOUT="
        "True to remove it, or leave it and resolve the identity instead."
    )
for row in retire.not_out_of_sample:
    # 显示文字：正在删除 `{row['prediction_hash']}`（`{row['config_name']}`，训练标识 `{row['training_hash']}`）：其训练运行声明使用了留出集以外的交叉验证划分，因此无法以当前标识将其报告为留出集评估结果
    print(
        f"REMOVING {row['prediction_hash']} ({row['config_name']}, training "
        f"{row['training_hash']}): its training run declares a non-holdout CV, so it is not "
        "reportable as a holdout evaluation under the identity it carries"
    )
    _delete_holdout_generation(CASE_DIR, row["prediction_hash"])
superseded = list(retire.superseded)
if superseded and not REPLACE_HOLDOUT:
    raise RuntimeError(
        "the holdout window already carries a refit of a different configuration: "
        + ", ".join(
            f"{row['prediction_hash']} ({row['config_name']}, training {row['training_hash']})"
            for row in superseded
        )
        + f". This run would evaluate {carrier['config_name']} (training "
        f"{holdout_training_hash}, checkpoint {CHECKPOINT_KIND}={CHECKPOINT_VALUE}) on the "
        "same window. Set REPLACE_HOLDOUT=True to discard the earlier generation, or leave "
        "the selection where it was."
    )
for row in superseded:
    # 显示文字：正在替换留出集结果版本 `{row['prediction_hash']}`（`{row['config_name']}`）
    print(f"REPLACING holdout generation {row['prediction_hash']} ({row['config_name']})")
    _delete_holdout_generation(CASE_DIR, row["prediction_hash"])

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
# 显示文字：留出集训练运行：  `{model_run.training.hash}`
print(f"Holdout training run:  {model_run.training.hash}")
# 显示文字：留出集预测集： `{holdout_prediction.hash}`
print(f"Holdout prediction set: {holdout_prediction.hash}")

# %% [markdown]
# 下面从注册表读回预测集实际覆盖的范围，而不从请求中读取。只有拟合过程实际发布的结果符合请求中的声明，两者才会一致。读者可以用行数核对窗口的覆盖情况：留出期横跨两年的交易日，策略每周决策一次，每个决策日符合条件的产品各占一行，各日加总即为总行数。

# %% tags=["results"]
record = holdout_prediction.registry_record()
predictions = holdout_prediction.load()
# `13_backtest` 中已说明，面向读者的数据行使用 `product`，共用接口会将其转换为引擎使用的 `symbol` 键，因此传入的预测集可能带有其中任一列。这里从数据框中确定实际列名，不预设列名，以免这一行在没有提示的情况下输出空结果。
_ENTITY_COL = next(c for c in ("product", "symbol") if c in predictions.columns)
# 显示文字：数据划分=`{record['split']}`  检查点=`{record['checkpoint_kind']}`=`{record['checkpoint_value']}`
print(
    f"split={record['split']}  checkpoint={record['checkpoint_kind']}={record['checkpoint_value']}"
)
# 显示文字：行数=`{predictions.height:,}`  日期数=`{predictions['timestamp'].n_unique()}`
print(f"rows={predictions.height:,}  dates={predictions['timestamp'].n_unique()}")
print(
    f"  {predictions['timestamp'].min()} -> {predictions['timestamp'].max()}, "
    f"{predictions[_ENTITY_COL].n_unique():,} {_ENTITY_COL}s"
)

# %% [markdown]
# 下面列出注册表为本案例研究保存的所有留出集预测集，并说明每个模型是否使用截止于窗口开始前的数据重新拟合。经过上述检查，只会留下本次运行的重新拟合结果：其他记录要么已使运行停止，要么已在启用 `REPLACE_HOLDOUT` 时于拟合前删除。

# %% tags=["results"]
for row in registered_holdout_generations(CASE_DIR):
    note = (
        "refitted for the holdout" if row["refitted"] else "VALIDATION-FITTED - not out of sample"
    )
    # 显示文字：`{row['prediction_hash']}`  训练标识=`{row['training_hash']}`  `{row['config_name']}`  `{note}`
    print(
        f"  {row['prediction_hash']}  training={row['training_hash']}  {row['config_name']}  {note}"
    )

# %% [markdown]
# <a id="what-this-notebook-establishes-and-what-it-does-not"></a>
#
# ## 本笔记本能证实什么，不能证实什么
#
# 本笔记本证实了一件事：本案例研究选定的配置使用截止于窗口开始前的数据完成拟合，并生成了覆盖留出集窗口的预测集。这是对样本外表现作出判断的前提，本身还不足以得出结论。这里无法判断预测好坏，因为尚未对预测评分，也未据此确定头寸规模或进行交易。
#
# 严格来说，这并不能让留出集评估成为一次全新的检验。配置先经过验证折上的选择才进入本笔记本，每种进入这里的配置都会使用该窗口一次。这里消除的是一种特定的循环论证：直接拿验证阶段拟合的模型，在本应用来检验它的时段上打分。
#
# 留出集评估可以重新运行。如果后续运行发现配置选错了，应删除这一版结果并生成新的一版，无须认为第一次评估已经用尽了使用留出集的机会。
#
# **下一步：** [`18_holdout_backtest`](18_holdout_backtest.ipynb)。
