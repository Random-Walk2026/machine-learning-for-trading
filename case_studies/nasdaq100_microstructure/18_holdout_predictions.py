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
# <a id="nasdaq-100-microstructure-holdout-predictions"></a>
#
# # 纳斯达克 100 微观结构：留出期预测
#
# **第 20 章——样本外评估**
#
# 本案例到此为止的每个数字都在验证折上测得，每个选择也都考虑了这些结果：用哪个模型族、哪个配置，每次决策持有几只股票、如何确定仓位、附加哪种风险控制，以及跨越买卖价差计多少成本。按这些结果选出的配置，不能又用同一结果来证明选择合理，否则排名与证据就是同一项测量。
#
# 留出窗口从未用来作上述选择。本笔记本使用窗口开启前可获得的历史数据拟合选定配置，并写出它在留出期内的预测。[`19_holdout_backtest`](19_holdout_backtest.ipynb) 根据本案例确定的仓位分配和风险叠加规则，把预测转化为收益序列；[`20_strategy_analysis`](20_strategy_analysis.ipynb) 则读回预测和回测结果。
#
# **本笔记本要特别留意的事项**
#
# 留出预测不同于把验证阶段的模型拿到较晚的窗口评分。第 2 节重新拟合模型，训练区间在留出窗口开启前就已结束。新的训练标识提供了重新拟合的可查证记录：标识涵盖交叉验证区间，如果返回的是验证阶段的训练哈希，就说明没有重新拟合。第 3 节会进行这一检查，不符合时抛出异常。
#
# **准备工作：** [`17_costs`](17_costs.ipynb)，这是最后一个作选择的阶段。
#
# **范围：** 一次训练、一组预测。回测和比较留给 19 与 20，这里也不作选择。

# %%
# 中文说明
# 纳斯达克 100 微观结构：留出期预测。
"""NASDAQ-100 Microstructure: Holdout Predictions."""

import pandas as pd
import polars as pl

from case_studies.research import open_study
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.research.models import _family_module, reconstruct_locked_model_request
from case_studies.utils.registry import training_hash_from_spec
from case_studies.utils.strategy_analysis import (
    holdout_generations_to_retire,
    registered_holdout_generations,
    resolve_solvent_carrier,
)
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
CASE_STUDY_ID = "nasdaq100_microstructure"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %%
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)


# %% [markdown]
# <a id="1-which-configuration-the-holdout-runs"></a>
#
# ## 1. 留出期将运行哪一种配置
#
# 留出期运行本案例最终报告的配置，解析时使用 [`17_costs`](17_costs.ipynb) 在核算成本时用到的同一个 `resolve_solvent_carrier`。我们有意在此重新解析：两个笔记本应当从设计上就能得到相同配置。若仅在一个笔记本中记录哈希供另一个读取，一旦重建参数扫描，两者便可能不再一致。
#
# 此选择不使用任何留出期信息。入选者是在全部已声明标签上统一解析的跨阶段验证第一名，并非每标签各选一个，运行本笔记本之前就已固定。下文会打印它究竟来自哪个阶段，不在这里预设答案。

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

# 在任何步骤读取留出窗口之前，先确认这个模型族是否支持重新拟合。
#
# 下方每一步，包括推导留出交叉验证、重设标识、提交请求、检查退役，都假定入选配置能在更晚的折上重复拟合。`14_backtest` 第 4 节介绍的集成不符合这项假设。它是十二个 gbm 预测的平均，所以留出的对应结果应取十二个模型各自的*留出预测*再平均。这需要十二次重训和一次取平均，不是本笔记本执行的一次重训。`case_studies/utils/ensemble.py` 因此拒绝重设这种标识。若不预先检查，要等到窗口已经推导完并执行数步之后才能发现。
#
# 向适配器询问能力，不按模型族名写死判断。这样，某个模型族今后增加所需接口后，无须改动这里就能通过。
_carrier_module = _family_module(carrier["family"])
_missing_hooks = [
    hook
    for hook in ("rekey_holdout_spec", "reconstruct_locked_request", "validate_locked_run")
    if not callable(getattr(_carrier_module, hook, None))
]
if _missing_hooks:
    msg = (
        f"the selected configuration is {carrier['family']}/{carrier['config_name']}, and that "
        f"family cannot be refitted on the holdout fold: {_carrier_module.__name__} implements "
        f"none of {_missing_hooks}. For the mean-forecast ensemble this is not an oversight in "
        "the adapter - an ensemble has no fit of its own, so its holdout forecast is the mean of "
        "its members' holdout forecasts and producing it means refitting every member and "
        "averaging the results under a new ensemble identity. That is a stage this case study "
        "does not have. Nothing has been written and the window has not been read."
    )
    raise NotImplementedError(msg)

# %% [markdown]
# 检查点也是配置的一部分。有的模型族按预设时间表在各检查点发布一组预测，选定配置的预测集会标明其中一个检查点。重新拟合时若忽略这一点，得到的是训练结束时的模型，可能与参与排名的模型不同。没有检查点维度的模型族在两列中都存储 NULL，后续原样沿用。

# %%
validation_prediction = study.results.open(carrier["val_prediction_hash"])
prediction_record = validation_prediction.registry_record()
CHECKPOINT_KIND = prediction_record["checkpoint_kind"]
CHECKPOINT_VALUE = prediction_record["checkpoint_value"]
print(f"Checkpoint: {CHECKPOINT_KIND}={CHECKPOINT_VALUE}")

# %% [markdown]
# <a id="2-the-window-and-the-model-that-is-allowed-to-see-it"></a>
#
# ## 2. 留出窗口，以及能在该窗口做预测的模型
#
# 留出窗口在此之前已经确定。其边界是本案例 `setup.yaml` 中的 `evaluation.holdout_start` 和 `evaluation.holdout_end`。这里通过 `canonical_window` 读取，推导数据折和截取回测区间也采用同一入口，三者的窗口因而必然一致。
#
# 训练区间包含该窗口之前一切可用历史，上界要提前一个标签缓冲。**该缓冲不专属于入选标签。** `build_holdout_cv` 取本案例所有标签声明的最宽缓冲，这里是 `fwd_ret_60m` 的 `61min`，而非主标签 `fwd_ret_15m` 的 `16min`。原因是留出折只有一个：按折生成的时序文件只保存一套边界，每个标签的留出模型都使用带有这些边界的特征，因而划分必须独立于标签。取最大值，才不会有任何标签发生泄漏。若将按十六分钟缓冲构造的折交给六十分钟模型，某些训练行的特征就已看到自身 `train_end` 之后四十五分钟的信息；缓冲本是为了防这种泄漏，只不过这里是经特征而不是标签泄漏。
#
# **缓冲虽以分钟计，作用与较长的缓冲一样。** 与 ETF 案例的二十一个交易日相比，在 2021-07-01 开启的窗口前留六十一分钟看似很短，但去掉后会产生同类泄漏。若训练一直延续到窗口第一根行情柱，部分训练标签的结果将在留出窗口内才兑现。每个标签分别声明自己的缓冲（`fwd_ret_5m: 6min`、`fwd_ret_15m` 和 `fwd_dir_15m: 16min`、`fwd_ret_60m: 61min`），没有直接继承主标签。每项都等于预测期限加一根行情柱，因为仅知道期限不足以描述结果最终确定时所涉及的数据窗口宽度。推导过程不允许为其中任何一个标签猜测默认值。
#
# 配置的其他部分原样沿用。必须重新确定的字段包括标的资格清单，以及模型族根据每一折自身训练行推导的参数，这些均基于留出折重新计算。若照搬验证折的值，拟合出的模型仍以验证折为依据，却被称为重新训练的模型。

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

# 缓冲按验证折衡量，最后一折在留出期开始前结束。同时打印两个边界，让读者可以看到间隔；还会通过代码检查，不能把自动执行时的核验寄托在读者身上。
#
# 这项检查并非同义反复，不能仅靠两处声明碰巧一致。`fold["val_start"]` 来自当前 `setup.yaml` 中的 `evaluation.holdout_start`；`latest_validation_end` 却来自**入选配置自身**的训练规格，登记于该配置最初拟合时，并未重新推导。本案例的 `published_members_at(member_kind="backtest")` 为 None，候选池从不让行退役，每项曾登记过的回测都可能入选。因此解析器可能返回按旧窗口划折的配置。若旧窗口超过如今的 `holdout_start`，该配置早已在本笔记本即将称作样本外的部分区间受过评估，其他检查却不会提醒：下方封存检查从留出自身起点倒推，无论哪种情况都可能通过。
#
# 2026-09-13 在当前登记表实测：最新验证评估结束于 2021-06-30 15:43:00，留出期从 2021-07-01 开始，因此此时检查通过。拒绝条件留给未来不符合要求的批次。
#
# 以时间戳而非字符串比较。两边由不同代码格式化：`_boundary_iso` 将午夜边界写成只有日期的字符串，折的 `val_end` 则含时分秒。所以 `"2021-06-30 15:43:00" < "2021-07-01"` 目前成立，只是因为空格的排序在数字之前，任意一方改变格式就可能失效。先把两者放在面板自己的同一套无时区本地时钟上，因为推导时声明的窗口会本地化到面板时区，而验证折边界也来自该面板。
validation_folds = validation_spec["computation"]["cv"]["folds"]
latest_validation_end = max(str(entry["val_end"]) for entry in validation_folds)
# 显示文字：验证折数：`{len(validation_folds)}`，最晚的评估结束时间：`{latest_validation_end}`
print(f"Validation folds: {len(validation_folds)}, latest evaluation end {latest_validation_end}")
# 显示文字：留出折训练期结束于 `{fold['train_end']}`，留出窗口开启于 `{fold['val_start']}`
print(f"Holdout training ends {fold['train_end']}, holdout opens {fold['val_start']}")


def _on_naive_panel_clock(moment: str) -> "pd.Timestamp":
    # 中文说明
    # 按面板记录的时刻处理，若带时区只去掉标记，不做时区换算。
    """The moment as the panel keeps it, with any zone dropped rather than converted."""
    stamp = pd.Timestamp(moment)
    return stamp.tz_localize(None) if stamp.tzinfo is not None else stamp


_validation_closed = _on_naive_panel_clock(latest_validation_end)
_holdout_opened = _on_naive_panel_clock(str(fold["val_start"]))
if _validation_closed >= _holdout_opened:
    msg = (
        f"the selected configuration {carrier['family']}/{carrier['config_name']} on "
        f"{carrier['label']} was evaluated to {latest_validation_end}, and the holdout opens "
        f"{fold['val_start']}. Its validation window reaches into the period this notebook "
        "would report as out-of-sample, so the holdout number it produced would not be one. "
        "That configuration's folds predate the current evaluation.holdout_start rather than "
        "disagreeing with it: a backtest row is never retired, so the resolver can still "
        "select a generation built under an earlier window. Re-fit it under the current "
        "window, or restrict selection so it cannot carry. Nothing has been written."
    )
    raise RuntimeError(msg)

# %% [markdown]
# <a id="3-fit-and-register-the-predictions"></a>
#
# ## 3. 拟合模型并登记预测
#
# `reconstruct_locked_model_request` 用上面的规格构造请求。它的名字源自本案例并未采用的一条锁定留出期的流程；它接收的是训练规格和检查点，无需传入锁。这里选用它，是因为只有这个入口会拒绝与所传规格不完全相符的请求。拟合之前，它会核验训练标识、检查点安排、特征来源及运行参数。
#
# 下面的训练标识必须是新的。它涵盖交叉验证区间，而留出折不属于任何一个验证折。如果返回的还是验证阶段的训练哈希，就意味着没有重新拟合，因此要明确检查。
#
# **此窗口只允许一个配置，本笔记本没有绕过这一约束的途径。** 下方检查针对选定配置本身，只有两种结果。若选定配置未变，这就是一次幂等重放：确定性推导得出相同训练标识，登记系统直接返回原拟合结果，因而重跑无需重复计算，也不会改变结果。若选定配置变了，系统会列出两个配置并拒绝继续。
#
# 这里没有允许替换的开关，因为删除旧记录无法真正替换此前的观察。删除上一批记录，无法消除已经看过它的结果这一事实：新配置的选择可能受旧留出期数字影响，删除任何记录都抹不掉这一影响。允许替换会让案例再次查看窗口，而登记系统只留下查看一次的记录。那会使样本外结论失实，而不仅仅是降低其说服力。

# %%
holdout_training_hash = training_hash_from_spec(holdout_spec)
this_generation = (holdout_training_hash, (CHECKPOINT_KIND, CHECKPOINT_VALUE))
retire = holdout_generations_to_retire(CASE_DIR, this_generation=this_generation)
# 如果某行对应的训练运行没有记录交叉验证划分，就无法判定其归属。删除它会丢掉尚无证据表明有错的结果，因此在此停止运行。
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
# 若某行的训练运行声明使用的是非留出期的交叉验证划分，就不能把它当作留出期结果报告，也不应自动删除。`generate_holdout` 会在留出折上重新拟合，却将预测登记在验证阶段的训练标识下，因此这类记录既可能是验证期拟合的模型在留出窗口发布的预测，也可能是确实重新拟合、但归入错误标识的预测。此前没有步骤处理这种情况：当时的过滤条件是 `row["refitted"]`，恰好让拒绝逻辑及后续所有步骤都看不到这些行。
if retire.not_out_of_sample:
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
        "the registry cannot tell those apart. This notebook has no way past that: "
        "establish which it is and resolve it through the registry's own lifecycle, which "
        "records that the row was retired."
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
        f"{holdout_training_hash}, checkpoint {CHECKPOINT_KIND}={CHECKPOINT_VALUE}) on the "
        "same window, which would be a second configuration measured on a period this case "
        "study reports as unseen. This notebook has no way past that: deleting the earlier "
        "generation would not undo having observed it, and the selection bias it introduces "
        "is not removed by removing the rows. Either leave the selection where it was, or "
        "retire the earlier evaluation through the registry's own lifecycle, which records "
        "that a second look was taken."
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
# 显示文字：留出期训练运行：`{model_run.training.hash}`
print(f"Holdout training run:  {model_run.training.hash}")
# 显示文字：留出期预测集：`{holdout_prediction.hash}`
print(f"Holdout prediction set: {holdout_prediction.hash}")

# %% [markdown]
# 从登记表读回预测集实际覆盖的范围。只有拟合按请求发布了结果，两者才一致；读者应拿下面的计数核对窗口。这是按各标签决策频率评估的**分钟**面板，行数是各决策时间戳当时合格证券数的合计，不是交易日数乘证券数。单列交易日数，是因为它才与 `evaluation.holdout_start` 和 `holdout_end` 对应；在日内面板上很容易混淆这两种计数。

# %% tags=["results"]
record = holdout_prediction.registry_record()
predictions = holdout_prediction.load()
# 显示文字：数据划分=`{record['split']}`  检查点=`{record['checkpoint_kind']}`=`{record['checkpoint_value']}`
print(
    f"split={record['split']}  checkpoint={record['checkpoint_kind']}={record['checkpoint_value']}"
)
# 显示文字：行数=`{predictions.height:,}`，决策时间戳数=`{predictions['timestamp'].n_unique():,}`，交易日数=`{predictions['timestamp'].dt.date().n_unique():,}`
print(
    f"rows={predictions.height:,}  "
    f"decision timestamps={predictions['timestamp'].n_unique():,}  "
    f"sessions={predictions['timestamp'].dt.date().n_unique():,}"
)
print(
    f"  {predictions['timestamp'].min()} -> {predictions['timestamp'].max()}, "
    f"{predictions['symbol'].n_unique():,} symbols"
)

# %% [markdown]
# 列出登记系统持有的每个留出期预测集，及其背后的模型是否为这个窗口重新拟合。登记记录不可变，以后查阅时能看到现存的所有记录，因此这里全部列出，不暗中优先选用其中一个。标为 VALIDATION-FITTED 的行无论数字如何，都不能视为样本外结果。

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
# ## 本笔记本能证实什么，还有哪些问题悬而未决
#
# 我们得到了一组覆盖留出窗口的预测。它由本案例选定的配置产生，拟合所用的数据在窗口开启前已提前一个完整的标签期限截止。这是提出样本外主张的前提，尚不足以证明策略表现。预测还未评分、分配仓位或交易，因此这里无法判断预测优劣。
#
# 严格而言，这也未能让留出期成为一个全新的测试。配置是通过验证折的选拔进入本笔记本的，对到达这里的每个配置，该窗口各使用一次。这里消除的是一种特定的循环论证，即在本应用来评判模型的时期内，给验证阶段拟合的模型评分。
#
# 重复运行本笔记本无需重新计算：同一配置推导出相同训练标识，登记系统直接返回拟合结果。评估另一种配置则另当别论，此处会拒绝执行。若后续发现先前的选择有误，应通过登记系统的生命周期管理记录第二次查看，而非反复删除数据直至登记记录与设想相符。
#
# **下一步：** [`19_holdout_backtest`](19_holdout_backtest.ipynb)。
