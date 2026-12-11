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
# <a id="us-firm-characteristics-holdout-predictions"></a>
#
# # 美国公司特征：留出期预测
#
# **第 20 章：样本外评估**
#
# 本案例至此的所有数值都在验证折上测得，形成策略的每项选择也参考了这些数值：用哪个模型族、哪种配置，持有多少只股票，如何分配头寸。同一个测量结果既用于排名，就不能再独立证明按该排名作出的选择正确。
#
# 留出期是此前任何选择都未使用的窗口。本笔记本用窗口开始前已有的历史数据重拟合入选配置，并写出它在窗口内的预测。[`16_holdout_backtest`](16_holdout_backtest.ipynb) 按案例选定的头寸规则把预测转换为收益序列，随后 [`17_strategy_analysis`](17_strategy_analysis.ipynb) 读回两者。
#
# **本笔记本特别注意什么**
#
# 生成留出期预测，不能仅把验证模型拿到较晚的窗口打分。本案例此前恰好犯过这个错误：登记库中一组留出期预测沿用了验证运行的训练标识，因此，接受评判的模型在定参数时已参考了用于评判它的验证折。第 2 节重新拟合，新训练标识让读者能核实确实进行了重拟合。
#
# **前置条件：** [`14_costs`](14_costs.ipynb)，它确定留出期所运行的配置。
#
# **范围：** 一次训练运行、一组预测。回测、选择和比较由笔记本 16 和 17 完成。

# %%
# 中文说明
# 美国公司特征：留出期预测。
"""US Firm Characteristics: Holdout Predictions."""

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
CASE_STUDY_ID = "us_firm_characteristics"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
# 是否允许本次运行取代另一种配置生成的留出期结果。默认关闭，见第 3 节。
#
# 之所以有这个开关，是因为留出期可以重新运行。这是一项明确的约定。禁止查看留出期，指的是禁止利用它做选择：此处依据验证期回测的夏普比率选配置，留出期数值不参与。该规则没有限制评估可计算几次；发现错误就删除并重算，不能因为已经见过错误结果便保留它。此前把规则当成物理约束，给窗口上了一层锁，现在正移除它。这里要防的是一个具体问题：不能让两个版本同时可读，迫使下游在二者间做选择，或让人挑自己喜欢的数值引用。
REPLACE_HOLDOUT = False

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)


def _delete_holdout_generation(case_dir, prediction_hash):
    # 中文说明
    # 删除一组留出期预测及所有关联登记项。
    #
    # 直接删除行，不给它们打标记，因为只要旧评估仍可读取，就仍有人可以引用其数值；删除的目的正是让它退出可引用的结果。
    #
    # 级联删除位于 `case_studies/utils/registry/maintenance.py`，根据模式定义找出子表。旧实现手工列举子表，已经漏掉 `cohort_metrics.leader_hash`。启用外键后，删除操作会中止，因此在包含候选组的登记库中，函数总是报错，原本要删除的结果仍然保留。
    """Remove one holdout prediction set and everything registered against it.

    The rows go rather than being marked, because a holdout evaluation that is still
    readable is still a number someone can quote, and the point of removing it is that it
    should not be one.

    The cascade lives in `case_studies/utils/registry/maintenance.py` and derives the child
    tables from the schema. The version this replaces listed them by hand and was already
    missing `cohort_metrics.leader_hash`, which with foreign keys enabled aborts the delete
    rather than orphaning a row - so on any registry with a cohort this function raised
    instead of deleting, and the generation it was called on stayed.
    """
    deleted = delete_prediction_generation(case_dir / "run_log" / "registry.db", prediction_hash)
    for table, n in sorted(deleted.items()):
        # 显示文字：已从 `{table}` 删除 `{n:>3}`
        print(f"  deleted {n:>3} from {table}")


# %% [markdown]
# <a id="1-which-configuration-the-holdout-runs"></a>
#
# ## 1. 留出期运行哪种配置
#
# 留出期运行案例最终报告的配置，通过 [`14_costs`](14_costs.ipynb) 使用的同一个 `resolve_solvent_carrier` 来确定。这里有意重新解析，不在笔记本间传递结果：两者应从机制上保证一致，若在一处记下哈希再由另一处读取，重新构建参数扫描后便可能不一致。
#
# 这一选择完全没有参考留出期。入选配置在验证期排名第一，在本笔记本运行前已确定。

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
# 显示文字：对应的训练运行 `{carrier['training_hash']}`
print(f"  fitted by training run {carrier['training_hash']}")

# %% [markdown]
# 检查点也是配置的一部分。这个模型族按预定的提升迭代轮次发布预测集，入选配置的预测集指明了其中一个轮次。重拟合时忽略它，将得到训练结束时的模型，而非参与排名的模型。

# %%
validation_prediction = study.results.open(carrier["val_prediction_hash"])
prediction_record = validation_prediction.registry_record()
CHECKPOINT_KIND = prediction_record["checkpoint_kind"]
CHECKPOINT_VALUE = prediction_record["checkpoint_value"]
print(f"Checkpoint: {CHECKPOINT_KIND}={CHECKPOINT_VALUE}")

# %% [markdown]
# <a id="2-the-window-and-the-model-that-is-allowed-to-see-it"></a>
#
# ## 2. 窗口及可对它进行预测的模型
#
# 本笔记本不另选留出窗口。起止界限为案例自身 `setup.yaml` 中的 `evaluation.holdout_start` 和 `evaluation.holdout_end`，通过推导各折和切分回测所共用的 `canonical_window` 读取，所以三者的窗口必然一致。
#
# 训练区间纳入该窗口之前可得的全部历史，其上界由标签缓冲期确定。缓冲期确保最后一个训练标签的结果不会在留出期内才揭晓。本案例每行按实现收益的月份标记日期，因此 12 月底观察到的月度标签已实现，缓冲只需一个观测，而非整个预测周期。零间隔会导致泄漏，因此推导程序拒绝将其设为默认值。
#
# 其余配置原样沿用，但有些字段必须按留出折重新计算，包括资格清单和该模型族从每一折自身训练样本中推导出的参数。若直接沿用，就会把根据验证折确定的模型误称为重新训练的模型。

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
print(f"  trains  {fold['train_start']} -> {fold['train_end']}")
print(f"  predicts {fold['val_start']} -> {fold['val_end']}")
# 显示文字：标签缓冲期：`{holdout_spec['computation']['cv']['request']['label_buffer']}`
print(f"  label buffer: {holdout_spec['computation']['cv']['request']['label_buffer']}")

# 缓冲期以验证折为参照，最后一个验证折在留出期开始前结束。将两者都打印出来，读者便可自行核对间隔。
validation_folds = validation_spec["computation"]["cv"]["folds"]
latest_validation_end = max(str(entry["val_end"]) for entry in validation_folds)
# 显示文字：验证折：`{len(validation_folds)}`，最晚评估结束日期 `{latest_validation_end}`
print(f"Validation folds: {len(validation_folds)}, latest evaluation end {latest_validation_end}")
# 显示文字：留出折训练截止 `{fold['train_end']}`，留出期开始于 `{fold['val_start']}`
print(f"Holdout training ends {fold['train_end']}, holdout opens {fold['val_start']}")

# %% [markdown]
# <a id="3-fit-and-register-the-predictions"></a>
#
# ## 3. 拟合并登记预测
#
# `reconstruct_locked_model_request` 根据上述规格构造请求。它沿用了本案例过去给留出期上锁时使用的名字，实际接收的是训练规格和检查点。这里使用它，是因为只有这个调用会拒绝任何与传入规格不完全一致的请求：拟合前会核对训练标识、检查点安排、特征谱系及运行时参数。
#
# 下面列出的训练标识必须是新的：它涵盖交叉验证区间，而留出折并非验证折中的一折。若返回的是验证期的训练哈希，就说明没有发生重拟合。
#
# **同一时间，窗口只对应一种配置。** 留出期可以重跑，但每增加一种被评估的配置，就又察看了一次案例称为未见的时期。若悄悄评估两种配置，该说法就不再真实。
#
# 因而下面检查的是入选配置，且只会出现两种结果。若配置未变，就是一次幂等重放：推导是确定性的，训练标识涵盖这项推导，所以会返回相同标识，直接从登记库取回拟合结果。若配置已变，则拒绝继续，列出两个配置后停止。
#
# 只有 `REPLACE_HOLDOUT` 可以解除这一限制，方式是取代原结果：删除被取代版本的记录，因此登记库不会同时保存对同一留出窗口的两次重拟合，下游也无需二选一。要求删除，意味着放弃第一次评估须真正付出代价。如果把已经观察过的结果悄悄留在替代结果旁边，读者就能任意选择喜欢的数值。

# %%
holdout_training_hash = training_hash_from_spec(holdout_spec)
this_generation = (holdout_training_hash, (CHECKPOINT_KIND, CHECKPOINT_VALUE))
retire = holdout_generations_to_retire(CASE_DIR, this_generation=this_generation)
# 若某行关联的训练运行没有记录交叉验证划分，就无从判断；此时删除相当于丢弃一个尚未证实有错的结果。因此程序停止运行。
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
# 若某行的训练运行声明的是非留出期交叉验证，则不能把它当作留出期结果报告，也不应自动删除。`generate_holdout` 会在留出折重新拟合，但把预测登记到验证期训练标识之下；因此该记录既可能是验证期模型应用于留出窗口的结果，也可能是真正的重拟合被录在错误标识下。此前没有处理这类记录：原来的筛选条件 `row["refitted"]` 恰好使它们避开拒绝检查和后续所有处理。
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
    # 显示文字：正在删除 `{row['prediction_hash']}`（`{row['config_name']}`，训练 `{row['training_hash']}`）：训练运行声明了非留出期交叉验证，因此不能用现有标识将其作为留出期评估报告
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
    # 显示文字：正在替换留出期结果版本 `{row['prediction_hash']}`（`{row['config_name']}`）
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
# 显示文字：留出期训练运行：`{model_run.training.hash}`
print(f"Holdout training run:  {model_run.training.hash}")
# 显示文字：留出期预测集：`{holdout_prediction.hash}`
print(f"Holdout prediction set: {holdout_prediction.hash}")

# %% [markdown]
# 从登记库读回预测集实际覆盖的范围。只有拟合发布了它所声明的输出，才会与请求一致。读者可以用计数核对窗口：一年的月度面板应有十二个决策日，行数等于各决策日合资格股票数量之和。

# %% tags=["results"]
record = holdout_prediction.registry_record()
predictions = holdout_prediction.load()
# 显示文字：数据划分=`{record['split']}`  检查点=`{record['checkpoint_kind']}`=`{record['checkpoint_value']}`
print(
    f"split={record['split']}  checkpoint={record['checkpoint_kind']}={record['checkpoint_value']}"
)
# 显示文字：行数=`{predictions.height:,}`  日期数=`{predictions['timestamp'].n_unique()}`
print(f"rows={predictions.height:,}  dates={predictions['timestamp'].n_unique()}")
print(
    f"  {predictions['timestamp'].min()} -> {predictions['timestamp'].max()}, "
    f"{predictions['symbol'].n_unique():,} names"
)

# %% [markdown]
# 登记库现在有多组本案例的留出期预测，但只有一组是在窗口开始前截止的数据上拟合的。另一组是本笔记本所替换的错误版本，可凭其验证期训练标识识别。这里把两者都列出来，因为登记库不可变，后来查看的人也会看到两者。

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
# ## 本笔记本能确立什么，又有哪些问题仍待回答
#
# 这里只确立一件事：用本案例选定的配置和截止于留出期开始前的数据拟合模型，得到了覆盖留出窗口的预测集。这是主张样本外效果的前提。预测还没有评分、转换为头寸或用于交易，因此其质量仍未得到检验。
#
# 严格而言，这并没有使留出期成为全新的测试。配置已经过验证折筛选，每一组进入此处的配置都会使用该窗口一次。这里消除的是特定的循环论证，即直接拿验证期拟合的模型在本应用来评判它的时期打分。
#
# 留出期可以重新运行。如果后来发现选择有误，应删除这一版本并重新生成，而不是认为第一次评估已把留出期用完。
#
# **下一步：** [`16_holdout_backtest`](16_holdout_backtest.ipynb)。
