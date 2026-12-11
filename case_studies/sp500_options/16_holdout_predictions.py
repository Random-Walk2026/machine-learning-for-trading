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
# <a id="sp-500-options-holdout-predictions"></a>
#
# # 标普 500 期权：留出集预测
#
# **第 20 章：样本外评估**
#
# 到目前为止，本案例的所有数值都在验证折上测得，所有选择也都依据这些数值：模型族、配置、每周卖出多少个跨式组合、仓位大小、期权价差和对冲分别计多少成本。不能再把这样筛出来的结果当作筛选可靠的证据，否则排名和证据就成了同一次测量。
#
# 留出窗口此前未用于作出任何选择。本笔记本在该窗口开始之前可用的历史上拟合选定配置，再写出它对该窗口的预测。[`17_holdout_backtest`](17_holdout_backtest.ipynb) 根据预测生成卖出跨式组合的交易和收益序列，并使用案例已确定的集中度、配置器与成本假设；[`18_strategy_analysis`](18_strategy_analysis.ipynb) 将预测与回测结果一并读回分析。
#
# **本笔记本如何把关**
#
# 留出集预测不是拿验证阶段的模型直接对较晚时段打分。第 2 节会重新拟合，训练区间在留出窗口打开前结束。新的训练标识使重新拟合这件事可验证：标识包含交叉验证区间。如果返回的仍是验证训练哈希，就意味着没有真正重新拟合。第 3 节对此进行检查，不合格便抛错。
#
# 本例的标签使训练与留出之间需要留出较长间隔。`ret_to_expiry` 到合约到期才确定，并非在作出决策后的固定交易日数便可观察；因此在 `setup.yaml` 中通过 `labels.buffer` 声明缓冲，足足跨越一个期权周期。
#
# **前置笔记本：** [`15_costs`](15_costs.ipynb)，这是进入留出前完成选择流程的最后一道工序。
#
# **范围：** 一次训练、一个预测集。这里不回测、不建立跨式仓位、不选择也不比较；相应评估见 17 和 18。

# %%
# 中文说明
# 标普 500 期权：留出集预测。
"""S&P 500 Options: Holdout Predictions."""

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
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
CASE_STUDY_ID = "sp500_options"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
# 替换这个窗口已有的留出评估，而不是并列添加第二份。默认关闭，因为默认行为应体现方法原则：留出集只测一个配置，只有在这个条件持续满足时，数值才有其声称的意义。这里仍允许用参数替换，是因为有时必须重新推导留出评估。例如上游输入修正后，所有训练标识都随之变化，按旧时间边界得到的评估此时可能对应本案例已不再选择的配置。完全禁止替换会使上游修正永远无法贯通整个流程。
REPLACE_HOLDOUT = False

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)


def _delete_holdout_generation(case_dir, prediction_hash):
    # 中文说明
    # 删除一个留出预测集及以它为依据登记的全部记录。
    #
    # 只有在 ``REPLACE_HOLDOUT`` 明确说明某一代已被替代时，才会进入此路径。此处直接移除记录：即使标为“已替代”，只要仍可读取，就仍可能被引用，而替换的目的正是使它不再作为有效结果。
    #
    # 级联删除逻辑位于 `case_studies/utils/registry/maintenance.py`，会从数据库模式推导子表。先前手工列子表的版本漏掉了 `cohort_metrics.leader_hash`；启用外键时，删除会因此中止，而不会留下孤立记录。
    """Remove one holdout prediction set and everything registered against it.

    Reached only when ``REPLACE_HOLDOUT`` says a generation is superseded. The rows go rather
    than being marked, because a superseded holdout evaluation that is still readable is still
    a number someone can quote, and the point of replacing it is that it should not be one.

    The cascade lives in `case_studies/utils/registry/maintenance.py` and derives the child
    tables from the schema, because the version of this that listed them by hand missed
    `cohort_metrics.leader_hash` - which with foreign keys enabled aborts the delete rather
    than orphaning a row.
    """
    deleted = delete_prediction_generation(case_dir / "run_log" / "registry.db", prediction_hash)
    for table, n in sorted(deleted.items()):
        # 显示文字：从 `{table}` 删除 `{n:>3}` 行
        print(f"  deleted {n:>3} from {table}")


# %% [markdown]
# <a id="1-which-configuration-the-holdout-runs"></a>
#
# ## 1. 留出评估使用哪一配置
#
# 留出评估使用本案例正式报告、由 `resolve_solvent_carrier` 解析的配置，对应 [`15_costs`](15_costs.ipynb) 成本环节考察的配置。这里重新解析有意为之：两份笔记本应在构造上保证一致。从一处抄出哈希再在另一处读入，只能保持到网格下次重建为止。
#
# 决定时不使用任何留出信息。选定配置在验证期跨阶段排名第 1，早在运行本笔记本以前便已固定。
#
# **它在验证期的夏普比率为负。** 这是这个案例的发现，不能成为改挑配置的理由：信号太弱，卖出跨式组合赚取的收益无法抵消期权价差和对冲成本。留出评估要检验这一解读在从未用于选择的窗口是否仍成立。若因结果正负去挑配置，恰好破坏了设置留出检验要保障的选择纪律。

# %%
carrier = resolve_solvent_carrier(CASE_STUDY_ID)
# 显示文字：选定配置：`{carrier['val_backtest_hash']}`  阶段=`{carrier['val_stage']}`  模型族=`{carrier['family']}`  配置=`{carrier['config_name']}`  标签=`{carrier['label']}`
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
# 检查点是配置的一部分。某些模型族按预定日程为每个检查点发布一组预测，选定配置的预测集会指明其中一个。若重新拟合时忽略它，得到的将是训练终点模型，而非当时参与排序的模型。若模型族没有检查点维度，就在两列都存 NULL，并原样传递这个 NULL；本案例的选定配置正属于这种情况。

# %%
validation_prediction = study.results.open(carrier["val_prediction_hash"])
prediction_record = validation_prediction.registry_record()
CHECKPOINT_KIND = prediction_record["checkpoint_kind"]
CHECKPOINT_VALUE = prediction_record["checkpoint_value"]
print(f"Checkpoint: {CHECKPOINT_KIND}={CHECKPOINT_VALUE}")

# %% [markdown]
# <a id="2-the-window-and-the-model-that-is-allowed-to-see-it"></a>
#
# ## 2. 留出窗口，以及获准对它评分的模型
#
# 留出窗口不是在此处选择的。起止日期来自本案例 `setup.yaml` 中的 `evaluation.holdout_start` 和 `evaluation.holdout_end`，并通过推导验证折和切分回测数据时共同使用的 `canonical_window` 读取，因此三个环节不会采用不同窗口。
#
# 训练区间覆盖窗口开启前可用的全部历史，上限还须受标签缓冲期约束。**对本案例，缓冲期确有实际作用。** `ret_to_expiry` 在到期时实现，而非决策后固定天数实现。因此日期为 `t` 的一行，其结果直到合约到期才知道。如果训练集一直延伸到留出窗口开启日，拟合就会用到在该窗口内才揭晓的标签。缓冲必须保留一个期权周期；推导函数拒绝使用隐式默认值，因为零间隔会泄漏信息。
#
# 其余配置原样沿用。不能照搬的部分，包括合格样本清单以及模型族根据某一折自身训练行推导的参数，则针对留出折重算。否则得到的仍是按验证折设定的模型，只是换了个“重新训练”的名称。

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

# 缓冲间隔需对照原验证折；其中最后一折在留出窗口开启前结束。把两边日期打印出来，读者才能亲自核实这个间隔。
validation_folds = validation_spec["computation"]["cv"]["folds"]
latest_validation_end = max(str(entry["val_end"]) for entry in validation_folds)
# 显示文字：验证折数：`{len(validation_folds)}`，最晚评估结束日期 `{latest_validation_end}`
print(f"Validation folds: {len(validation_folds)}, latest evaluation end {latest_validation_end}")
# 显示文字：留出训练截止 `{fold['train_end']}`，留出窗口始于 `{fold['val_start']}`
print(f"Holdout training ends {fold['train_end']}, holdout opens {fold['val_start']}")

# %% [markdown]
# <a id="3-fit-and-register-the-predictions"></a>
#
# ## 3. 拟合并登记预测
#
# `reconstruct_locked_model_request` 根据上述规范构造请求。它得名于本案例没有采用的一条锁定留出流程，实际接收训练规范和检查点，不需要锁。这里使用它，是因为它会拒绝与传入规范不完全一致的请求：拟合开始之前，逐项检查训练标识、检查点日程、特征谱系和运行时参数。
#
# 下方训练标识是新的，这一点必不可少。标识包含交叉验证区间，而留出折并非原来的任何验证折。如果运行返回验证训练哈希，就意味着没有发生合规的重新拟合，因此必须核查。**这里确有先例。** 曾有两个留出预测集登记在本案例的验证训练标识下。生成它们的驱动程序重新拟合模型，却用出发时的旧标识登记结果。其数据划分写着 `holdout`，对应模型的训练折却在窗口内才结束。它们后来已删除，下方检查可防止相同形式的记录再次混入。
#
# **同一窗口同时只能有一个配置。** 下方针对选定配置进行检查，共有三种结果。配置不变时，重放是幂等的：推导结果确定且包含在训练标识中，因此得到同一标识，直接取回已经登记的拟合，无须重新计算。若选定配置改变，则停止并指明两个配置。若设置 `REPLACE_HOLDOUT`，用新一代替换旧一代，避免在登记库中并列存放同一窗口的两次重新拟合。
#
# 替换操作无法抹去研究者看过旧结果这一事实，这是需要理解的方法问题。一个留出数值之所以是样本外证据，是因为没有在看过它以后才决定模型的任何要素。如果在同一窗口评估第二套配置，无论如何整理登记库，第二个数字都不再有最初那种严格意义上的样本外性质，因为第一次结果可能影响了选择。删掉记录能移除证据，却移不走已经获得的知识。
#
# 因此，这个开关的正当用途很有限：上游输入得到纠正，各训练标识随之改变，待替换的评估属于本案例已经不再选择的配置。这属于维护；若不允许，修正就无法传到流水线末端。若因第一次留出结果令人失望而使用开关，就不能再如实声称结果是样本外的。参数默认值无从分辨这两种动机，研究者必须自己判断并负责。

# %%
holdout_training_hash = training_hash_from_spec(holdout_spec)
this_generation = (holdout_training_hash, (CHECKPOINT_KIND, CHECKPOINT_VALUE))
retire = holdout_generations_to_retire(CASE_DIR, this_generation=this_generation)
# 如果训练运行没有记录交叉验证的数据划分，就不能证明这条记录属于哪边；据此删除可能丢弃未经证明有错的结果。因此改为停止运行。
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
# 若某条记录的训练运行明示采用的不是留出交叉验证，就不得作为留出结果报告，也不宜无人复核便删除。`generate_holdout` 会在留出折重新拟合，再把预测登记在验证训练标识下，因此这种记录可能是直接用验证模型在留出窗口给出预测，也可能是确实重新拟合却登记错标识。在此之前没有代码负责处理：这里原来按 `row["refitted"]` 筛选，偏偏使这类记录逃过拒绝检查以及后续所有步骤。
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
        "identity, which the retired `20_strategy_synthesis/holdout.py::generate_holdout` "
        "wrote until it was deleted on 2026-09-12 - and "
        "the registry cannot tell those apart. Establish which, then set REPLACE_HOLDOUT="
        "True to remove it, or leave it and resolve the identity instead."
    )
for row in retire.not_out_of_sample:
    # 显示文字：正在移除 `{row['prediction_hash']}`（`{row['config_name']}`，训练 `{row['training_hash']}`）：其训练运行声明采用非留出交叉验证，因此不能按当前标识把它报告为留出评估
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
        "same window, which is a second configuration measured on a period this case study "
        "reports as unseen. Set REPLACE_HOLDOUT=True to replace the earlier generation - "
        "correct when an upstream fix moved every training identity and the evaluation being "
        "replaced belongs to a configuration no longer selected - or leave the selection "
        "where it was."
    )
for row in superseded:
    # 显示文字：正在替换留出版本 `{row['prediction_hash']}`（`{row['config_name']}`）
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
# 显示文字：留出训练运行：`{model_run.training.hash}`
print(f"Holdout training run:  {model_run.training.hash}")
# 显示文字：留出预测集：`{holdout_prediction.hash}`
print(f"Holdout prediction set: {holdout_prediction.hash}")

# %% [markdown]
# 从登记库读回预测集实际覆盖的范围。只有拟合过程真正发布了所声明的结果，才会与请求相符。这里的观测单位是“日期 × 合约”，而非“日期 × 标的”。一只标的同时对应多个行权价和到期日，所以行数远大于交易日数，标的代码数统计的是标的资产，不是可交易合约数。

# %% tags=["results"]
record = holdout_prediction.registry_record()
predictions = holdout_prediction.load()
# 显示文字：数据划分=`{record['split']}`  检查点=`{record['checkpoint_kind']}`=`{record['checkpoint_value']}`
print(
    f"split={record['split']}  checkpoint={record['checkpoint_kind']}={record['checkpoint_value']}"
)
# 显示文字：行数=`{predictions.height:,}`  交易日数=`{predictions['timestamp'].n_unique():,}`
print(f"rows={predictions.height:,}  sessions={predictions['timestamp'].n_unique():,}")
print(
    f"  {predictions['timestamp'].min()} -> {predictions['timestamp'].max()}, "
    f"{predictions['symbol'].n_unique():,} underlyings"
)

# %% [markdown]
# 列出登记库中的全部留出预测集，并说明各自的模型是否针对该窗口重新拟合。逐项列出，是因为登记库不可任意改写，日后读者会看到其中所有记录，不能暗中偏选一条。标为 VALIDATION-FITTED 的行，即使用数字看起来再好，也不是样本外结果。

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
# ## 本笔记本能证实什么，还有哪些问题无法回答
#
# 它证实一件事：在离留出窗口开启整整一个期权周期就结束的训练数据上，拟合了本案例预先选定的配置，并得到了覆盖该窗口的预测集。这只是提出样本外主张的前提。预测至今还没有评分、没有转成跨式组合、没有实际回测，所以这里不能判断预测好坏。
#
# 它不能使留出窗口成为严格意义上完全新鲜的检验。进入本笔记本的配置是在验证折上选出的，每个进入此处的配置都在这个窗口上使用一次。这里消除的是一种具体的循环论证，即用验证阶段拟合的模型在本应用来检验它的窗口上打分；本案例里这并非抽象风险，以前确实发生过。
#
# 重跑本笔记本无需额外拟合：相同配置推导出同一训练标识，拟合直接从登记库返回。评估不同配置则不是同一回事，这里默认拒绝。如果后来发现当时选错了配置，应交由登记库的生命周期管理，记录确实第二次查看过这一窗口，而不能通过不断删除记录使登记库表面符合预期。
#
# **下一步：** [`17_holdout_backtest`](17_holdout_backtest.ipynb)。
