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
# <a id="crypto-perpetuals-funding-holdout-predictions"></a>
#
# # 加密货币永续合约资金费：留出集预测
#
# **第 20 章 - 样本外评估**
#
# 本案例研究迄今报告的每个数值都来自验证折上的测量。标签、模型族、入场规则、资金分配方法和风险控制措施，也都是根据这些测量结果选定的。这样选出的结果不能同时证明选择合理，因为用于排名和用作证据的是同一次测量。
#
# 留出集是从未用于任何选择的时间窗口。本笔记本用窗口开始前的历史数据重新拟合选定配置，并写入该配置在窗口内的预测。[`18_holdout_backtest`](18_holdout_backtest.ipynb) 按照本案例已确定的仓位规模规则和风险叠加措施，将这些预测转化为收益率序列。[`19_strategy_analysis`](19_strategy_analysis.ipynb) 再读回预测和收益率序列。
#
# **本笔记本着重核查什么**
#
# 生成留出集预测，不能只拿验证阶段拟合的模型到较晚的窗口打分。第 3 节会重新拟合，并用新的训练标识来核实这一步确已执行。如果运行返回的仍是验证阶段的训练哈希值，就说明没有重新拟合，程序会抛出异常。
#
# **前置步骤：** [`16_costs`](16_costs.ipynb)，这是最后一个仍可能改变选择结果的阶段。
#
# **范围：** 一次训练运行和一个预测集。回测、筛选和比较由笔记本 18 和 19 完成。

# %%
# 中文说明
# 加密货币永续合约资金费：留出集预测。
"""Crypto Perpetuals Funding: Holdout Predictions."""

import sqlite3

import polars as pl

from case_studies.research import open_study
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.research.models import reconstruct_locked_model_request
from case_studies.utils.notebook_contracts import require_bool_parameter
from case_studies.utils.registry import training_hash_from_spec
from case_studies.utils.registry.maintenance import delete_prediction_generation
from case_studies.utils.strategy_analysis import (
    resolve_solvent_carrier,
    training_run_fitted_for_the_holdout,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from utils.paths import get_case_study_dir

apply_notebook_warning_policy()

# %% tags=["parameters"]
CASE_STUDY_ID = "crypto_perps_funding"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
# 是否允许本次运行替换另一配置生成的留出集结果。
# 默认关闭，见第 3 节。
#
# 设置这个开关，是因为留出集可以重复使用。禁止查看留出集的规则，具体禁止的是依据留出集做选择：此处评估的配置是根据信号、资金分配和风险控制各阶段的验证集夏普比率选出的，留出集上的任何数值都不会反馈到这项选择中。该规则没有限制评估可以计算多少次。结果有误就应删除并重新运行，不能仅因有人看过就将其保留。下面的检查防范的是一个更具体的实际问题：两版结果同时可读。这样，后续使用者就无须在两者间做选择，也无法挑自己偏好的数值引用。
REPLACE_HOLDOUT = False

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)


def _registered_holdout_generations(case_dir):
    # 中文说明
    # 列出注册表中的每个留出集预测集，以及对应模型是否经过重新拟合。
    #
    # ``refitted`` 取自训练运行本身的交叉验证配置，而非预测集的数据划分字段。该字段只说明预测覆盖哪个区间，在验证折上拟合的模型同样可以发布覆盖留出集窗口的预测。只看数据划分字段，就会把这种情况也算作留出集评估。
    """Every holdout prediction set in the registry, and whether its model was refitted.

    ``refitted`` is read from the training run's own CV rather than from the prediction
    set's split: the split says where the predictions land, and a model fitted on the
    validation folds can publish predictions over the holdout window. Reading the split
    alone would call that a holdout evaluation.
    """
    with sqlite3.connect(str(case_dir / "run_log" / "registry.db")) as conn:
        rows = conn.execute(
            """
            SELECT p.prediction_hash, p.training_hash, p.checkpoint_kind, p.checkpoint_value,
                   t.config_name, t.spec_json
            FROM prediction_sets p
            JOIN training_runs t ON t.training_hash = p.training_hash
            WHERE p.split = 'holdout'
            ORDER BY p.prediction_hash
            """
        ).fetchall()
    return [
        {
            "prediction_hash": prediction_hash,
            "training_hash": training_hash,
            # 检查点是配置的一部分，不能当作无关紧要的细节。若仅按训练哈希值识别结果，就会把同一次运行的两个检查点视为同一版结果，并允许两者同时保留。
            "checkpoint": (checkpoint_kind, checkpoint_value),
            "config_name": config_name,
            "refitted": training_run_fitted_for_the_holdout(training_spec_json),
        }
        for (
            prediction_hash,
            training_hash,
            checkpoint_kind,
            checkpoint_value,
            config_name,
            training_spec_json,
        ) in rows
    ]


# %% [markdown]
# <a id="1-which-configuration-the-holdout-runs"></a>
#
# ## 1. 在留出集上运行哪种配置
#
# 留出集上运行的是本案例研究最终报告的配置。`resolve_solvent_carrier` 沿用本案例筛选流程已有的规则：比较信号、资金分配和风险控制各阶段已登记的验证回测，选择夏普比率最高的配置。这里直接按规则确定配置，无须从 [`16_costs`](16_costs.ipynb) 传入，因此两处结果的一致性由规则本身保证，无须在两者之间复制哈希值。
#
# 我们核对了确定该配置的两条路径：这个解析器与 [`15_risk_management`](15_risk_management.ipynb) 冻结的 `crypto-final-validation-{label}` 候选集返回的是同一次回测，两者的一致性已经过查验。
#
# 这项选择没有使用留出集的任何信息。选定的配置在本笔记本运行前就已确定。

# %%
carrier = resolve_solvent_carrier(CASE_STUDY_ID)
# 显示文字：选定配置：`{carrier['val_backtest_hash']}`  阶段=`{carrier['val_stage']}`  模型族=`{carrier['family']}`  配置=`{carrier['config_name']}`  标签=`{carrier['label']}`
print(
    f"Selected configuration: {carrier['val_backtest_hash']}  stage={carrier['val_stage']}  "
    f"family={carrier['family']}  config={carrier['config_name']}  "
    f"label={carrier['label']}"
)
# 显示文字：验证集夏普比率 `{carrier['val_sharpe']:.3f}`，最大回撤 `{carrier['max_drawdown']:.3f}`
print(
    f"  validation Sharpe {carrier['val_sharpe']:.3f}, max drawdown {carrier['max_drawdown']:.3f}"
)
# 显示文字：由训练运行 `{carrier['training_hash']}` 拟合
print(f"  fitted by training run {carrier['training_hash']}")

# %% [markdown]
# 检查点是配置的一部分。对于在训练过程中保存多个检查点的模型族，每个预先指定的迭代轮次都会发布一个预测集。选定配置的预测集指明了对应的检查点，因此重新拟合时若忽略它，得到的就会是训练结束时的模型，而非参与排名的那个模型。只保存一次检查点的模型族在这些字段中使用空值。将字段值原样传递，两种情况下都能精确查找。

# %%
validation_prediction = study.results.open(carrier["val_prediction_hash"])
prediction_record = validation_prediction.registry_record()
CHECKPOINT_KIND = prediction_record["checkpoint_kind"]
CHECKPOINT_VALUE = prediction_record["checkpoint_value"]
print(f"Checkpoint: {CHECKPOINT_KIND}={CHECKPOINT_VALUE}")

# %% [markdown]
# <a id="2-the-window-and-the-model-that-is-allowed-to-see-it"></a>
#
# ## 2. 留出集窗口与可以使用该窗口做预测的模型
#
# 留出集窗口并非在这里选定。它由本案例 `setup.yaml` 中的 `evaluation.holdout_start` 和 `evaluation.holdout_end` 指定，分别为 2024 年和 2025 年。读取窗口、推导各折和截取回测区间都使用同一个 `canonical_window`，因此三处的窗口必然一致。
#
# 训练区间涵盖窗口开始前所有可用的数据，其结束时间受标签缓冲期限制。缓冲期确保最后一个训练标签的结果不会到留出集窗口内才揭晓。这里的缓冲期对应实际的预测期限：标签是未来 8 小时和 24 小时的收益率，因此最后一个训练时间戳上的观测，其收益率要再过一个完整的预测期才能确定。推导缓冲期时，取本案例所有标签声明的最长预测期限，不允许使用默认值。间隔为零会造成数据泄漏，不能算保守做法。
#
# 配置中其余内容均原样沿用。无法沿用的字段，包括符合条件的标的清单，以及该模型族根据各折自身的训练样本确定的所有参数，都要针对留出集折重新计算。如果把这些字段也沿用下来，拟合出的模型仍以验证折为依据，却会被当作重新训练的模型。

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

# 缓冲期以验证折为参照衡量，最后一个验证折在留出集窗口开始前结束。把两边的时间都打印出来，读者就能自行核对间隔，无须仅凭推导结果判断。
validation_folds = validation_spec["computation"]["cv"]["folds"]
latest_validation_end = max(str(entry["val_end"]) for entry in validation_folds)
# 显示文字：验证折数：`{len(validation_folds)}`，最晚评估结束时间 `{latest_validation_end}`
print(f"Validation folds: {len(validation_folds)}, latest evaluation end {latest_validation_end}")
# 显示文字：留出集预测的训练结束于 `{fold['train_end']}`，留出集窗口开始于 `{fold['val_start']}`
print(f"Holdout training ends {fold['train_end']}, holdout opens {fold['val_start']}")

# %% [markdown]
# <a id="3-fit-and-register-the-predictions"></a>
#
# ## 3. 拟合模型并登记预测结果
#
# `reconstruct_locked_model_request` 根据上述规范构建请求。它的名称源于一种锁定留出集的流程，本案例并未采用该流程。它接收的是训练规范和检查点，无须传入锁。这里使用它，是因为只有这个调用会拒绝与传入规范不完全相符的请求：开始拟合之前，它会逐一核对训练标识、检查点安排、特征的来源与处理过程，以及运行时参数。
#
# 下面的训练标识必须是新的，因为它涵盖交叉验证区间，而留出集折并不属于先前的验证折。如果运行返回验证阶段的训练哈希值，就说明没有重新拟合，随后的检查会抛出异常。
#
# **同一窗口一次只保留一种配置。** 留出集评估可以重跑，但每次都有代价：每多评估一种配置，就多看了一次本案例报告为未见数据的时期。如果悄悄评估两种配置，这一说法就不再属实。
#
# 因此，下面的检查针对选定配置，而非笔记本本身，结果只有两种。如果选定配置未变，重复运行是幂等的：推导过程是确定的，且已包含在训练标识中，因此返回的标识相同，拟合结果直接从注册表中取回。如果选定配置发生变化，检查会拒绝继续，列出两种配置并停止运行。
#
# 只有 `REPLACE_HOLDOUT` 能允许在配置变更后继续，而且执行的是替换：旧版结果的记录将被删除。因此，注册表中不会同时保留针对同一留出集窗口的两份重新拟合结果，后续解析器也无须在两者之间做选择。

# %%
holdout_training_hash = training_hash_from_spec(holdout_spec)
this_generation = (holdout_training_hash, (CHECKPOINT_KIND, CHECKPOINT_VALUE))
superseded = [
    row
    for row in _registered_holdout_generations(CASE_DIR)
    if row["refitted"] and (row["training_hash"], row["checkpoint"]) != this_generation
]
require_bool_parameter("REPLACE_HOLDOUT", REPLACE_HOLDOUT)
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
    # 显示文字：正在替换留出集结果 `{row['prediction_hash']}` (`{row['config_name']}`)
    print(f"REPLACING holdout generation {row['prediction_hash']} ({row['config_name']})")
    # 这些行会被删除，而不只是加上标记。只要已被替换的留出集评估仍可读取，就仍有人可以引用其中的数值，而替换的目的正是让这些数值不再可供引用。`delete_prediction_generation` 通过 `PRAGMA foreign_key_list` 确定子表，无须逐一列出表名，因此以后在数据库模式中添加新表也无须修改代码。它还会在自己的连接上启用外键约束。SQLite 默认对每个连接关闭外键约束，这正是删除操作漏掉子表时仍会看似成功的唯一原因。
    removed = delete_prediction_generation(
        CASE_DIR / "run_log" / "registry.db", row["prediction_hash"]
    )
    # 显示文字：已删除 `{sum(removed.values())}` 行：`{removed}`
    print(f"  removed {sum(removed.values())} rows: {removed}")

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
# 这里从注册表读回预测集的实际覆盖范围，而非从请求中读取预期范围。只有拟合过程按声明发布了结果，两者才会一致。读者可以根据计数核对窗口：永续合约资金费每八小时结算一次，因此两年约有两千个决策时间戳，总行数等于各时间戳上符合条件的标的数之和。资产自上市时才纳入面板，因此这是一个非平衡面板，标的总数只是每个时间戳上标的数的上限，并非常数。

# %% tags=["results"]
record = holdout_prediction.registry_record()
predictions = holdout_prediction.load()
# 显示文字：数据划分=`{record['split']}`  检查点=`{record['checkpoint_kind']}`=`{record['checkpoint_value']}`
print(
    f"split={record['split']}  checkpoint={record['checkpoint_kind']}={record['checkpoint_value']}"
)
# 显示文字：行数=`{predictions.height:,}`  时间戳数=`{predictions['timestamp'].n_unique():,}`
print(f"rows={predictions.height:,}  timestamps={predictions['timestamp'].n_unique():,}")
print(
    f"  {predictions['timestamp'].min()} -> {predictions['timestamp'].max()}, "
    f"{predictions['symbol'].n_unique():,} names"
)

# %% [markdown]
# 这里列出注册表中的每个留出集预测集，并说明对应模型是否专为该窗口拟合。两类结果都会列出，不会默认优先展示其中一类：注册表不可变，读者日后查阅时会看到其中留存的全部记录。

# %% tags=["results"]
for row in _registered_holdout_generations(CASE_DIR):
    note = (
        "refitted for the holdout" if row["refitted"] else "VALIDATION-FITTED - not out of sample"
    )
    # 显示文字：`{row['prediction_hash']}`  训练运行=`{row['training_hash']}`  `{row['config_name']}`  `{note}`
    print(
        f"  {row['prediction_hash']}  training={row['training_hash']}  {row['config_name']}  {note}"
    )

# %% [markdown]
# <a id="what-this-notebook-establishes-and-what-it-does-not"></a>
#
# ## 本笔记本能确认什么，还有什么尚未验证
#
# 本笔记本确认了一件事：本案例选定的配置仅用留出集窗口开始前的数据拟合，并生成了覆盖该窗口的预测集。这是得出样本外结论的前提，本身还不足以得出结论。这里尚无法判断预测的好坏，因为还没有对预测打分，也没有据此确定仓位规模或进行交易。
#
# 这并未使留出集评估成为严格意义上全新的检验。进入本笔记本的配置已经过验证折上的筛选，每个进入此处的配置都会使用该窗口一次。这里确实消除了一种特定的循环论证：用在验证阶段拟合的模型，在本该用来评判它的时期内打分。
#
# 留出集评估可以重跑。如果后续检查发现配置选错了，就应删除这版结果并重新生成，无须把第一次评估视为已经耗尽了使用留出集的机会。
#
# **下一步：** [`18_holdout_backtest`](18_holdout_backtest.ipynb)。
