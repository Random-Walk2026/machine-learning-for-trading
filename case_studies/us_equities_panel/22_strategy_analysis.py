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
# <a id="us-equities-panel-what-the-one-holdout-was-spent-on-and-what-it-bought"></a>
#
# # 美国股票面板：唯一一次留出检验用在哪里，得到了什么
#
# 本篇读取不可变的验证回测集合，将筛选规则应用于该集合，再找到这条规则选中的配置在留出期的评估。筛选规则可以用一句话概括：取验证回测夏普比率最高的配置，若并列，则按回测哈希打破平局。各项引用都经注册表重新解析，无须手工传递，使评估既不依赖注册表行序，也不会被后来添加的实验改变。
#
# **学习目标**
#
# - 从一个不可变的回测集合复现确定性验证筛选。
# - 验证留出期评估恰好来自入选配置的重新拟合。
# - 结合不确定性区间与对象严格对应的配对比较解读业绩。
# - 分别比较收益及回撤路径，避免混合验证期和留出期观测。
# - 区分验证期的预测证据与唯一一次留出评估。
#
# **教材对应内容**：第 16-20 章有关信号评估、资产配置、交易成本、风险及
# 策略评估的内容。
#
# **先修内容**：[`18_risk_management`](18_risk_management.ipynb) 已冻结按标签划分的
# 验证策略集合，本篇会读取该集合；[`20_holdout_predictions`](20_holdout_predictions.ipynb) 已登记重新拟合的结果，[`21_holdout_backtest`](21_holdout_backtest.ipynb) 已登记对应的回测。
#
# **输出**：只写入 `backtest_paired_metrics`。不会重新拟合模型，也不
# 登记新的回测。配对结果来自对已有收益序列的自助抽样比较。其余步骤仅从注册表取数、应用筛选规则并报告。

# %%
# 中文说明
# 评估一条从验证延伸到留出期的完整策略链路，以及相应的配对证据。
"""Assessment of one validation and holdout lineage, and the paired evidence for it."""

import json

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from case_studies.research import (
    BacktestResult,
    CandidateSet,
    Study,
    split_unpublished_members,
)
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.research.strategy import strategy_warmup_periods
from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.backtest_loaders import load_backtest_prices_for
from case_studies.utils.paired_metrics import populate_paired_metrics
from case_studies.utils.registry import (
    load_backtest_metrics,
    load_paired_metrics,
    load_prediction_index,
    training_hash_from_spec,
)
from case_studies.utils.registry.specs import project_training_identity
from case_studies.utils.strategy_analysis import (
    resolve_solvent_carrier,
    select_holdout_self_backtest,
)
from utils.style import COLORS, add_message_title, show_with_alt

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
VALIDATION_BACKTEST_SET_NAME = "us-equities-fwd-ret-1d-validation-strategies-v1"

# %% [markdown]
# <a id="reopen-the-validation-set"></a>
#
# ## 重新打开验证集
#
# 候选集合的成员均为完整的标准验证回测，具有明确的比较协议。筛选按验证回测夏普比率进行，并以回测哈希作为确定性的并列裁决依据。留出期只运行验证夏普比率最高的配置，这就是全部选择规则。

# %% tags=["results"]
if not VALIDATION_BACKTEST_SET_NAME:
    raise ValueError("VALIDATION_BACKTEST_SET_NAME is required")

study = Study.open(CASE_STUDY_ID)
# 20 全程只读，使用正式层，因此这里指 `study.root`。通过 `storage_root` 来定位，使指标读取明确针对“当前层的注册表”，无须自行假定位置。
metrics_case_dir = study.storage_root()
validation_set = CandidateSet.one(study, name=VALIDATION_BACKTEST_SET_NAME)

if validation_set.member_kind != "backtest":
    raise ValueError("strategy selection requires a backtest candidate set")

# %% [markdown]
# <a id="validate-the-comparison-protocol"></a>
#
# ## 验证比较协议
#
# 正式分析将通用候选集限定为同一个标准比较协议。每个回测必须使用标准验证期价格窗口，并加上它自己声明的预热期。
#
# **集合必须只包含一个标签。** 这里的确定性验证规则只应用一次，以此选中的配置也只使用留出窗口一次。因此用什么集合排名，决定了唯一一次留出检验回答什么问题。若同一个集合横跨 `fwd_ret_1d`、`fwd_ret_5d` 和 `fwd_ret_21d`，就会把预测一天的夏普与预测二十一个交易日的夏普混在一起排名，等于把留出机会用于跨期限比较，偏离本筛选漏斗的问题。因此全书各案例均按标签分别运行漏斗。要求 `label_artifact` 在集合内恒定，就是执行这一限制，所以本篇打开单一标签的集合，而不取其并集。`feature_artifacts` 与 `cv` 则允许变化，因为在同一标签内要比较不同模型族，而它们不共享相同的特征来源：`latent_factors` 用 `input_lineage["files"]` 构建 `feature_artifacts`，其他模型则用 `["artifacts"]`。如果三个字段都要求恒定，反而会拒绝漏斗产生的所有候选集。

# %% tags=["results"]
CONSTANT_IDENTITY_FIELDS = {"label_artifact"}
comparable_fields = set(validation_set.comparison_contract.get("comparable_fields", ()))
varying_identity_fields = CONSTANT_IDENTITY_FIELDS & comparable_fields
if varying_identity_fields:
    raise ValueError(
        "validation set varies identity fields, so one ranking would compare across labels: "
        f"{sorted(varying_identity_fields)}"
    )
validation_protocol = validation_set.comparison_contract.get("protocol", {})
missing_identity_fields = {
    field for field in CONSTANT_IDENTITY_FIELDS if not validation_protocol.get(field)
}
if missing_identity_fields:
    raise ValueError(f"validation set lacks identity fields {sorted(missing_identity_fields)}")
if (
    validation_protocol.get("split") != "validation"
    or validation_protocol.get("execution_tier") != "canonical"
):
    raise ValueError("strategy analysis requires canonical validation results")

# %% [markdown]
# 每个成员必须能够复现其自身标签和预热要求对应的标准验证期价格标识。

# %% tags=["results"]
canonical_price_digests = {}
for candidate_hash in validation_set.members:
    candidate = study.results.open(candidate_hash)
    if not isinstance(candidate, BacktestResult) or not candidate.complete:
        raise ValueError(f"{candidate_hash} is not a complete backtest result")
    candidate_protocol = candidate.protocol()
    missing_identity_fields = {
        field
        for field in ("label_artifact", "feature_artifacts", "cv")
        if not candidate_protocol.get(field)
    }
    if missing_identity_fields:
        raise ValueError(
            f"{candidate_hash} lacks input identity fields {sorted(missing_identity_fields)}"
        )
    if any(
        candidate_protocol.get(field) != validation_protocol[field]
        for field in (*CONSTANT_IDENTITY_FIELDS, "split", "execution_tier")
    ):
        raise ValueError(f"{candidate_hash} differs from the validation input protocol")
    training_spec = candidate.lineage()["training_spec"]
    label = training_spec.get("label")
    if not label:
        raise ValueError(f"{candidate_hash} has no label")
    strategy_spec = candidate.spec()
    warmup_periods = strategy_warmup_periods(strategy_spec)
    price_key = (str(label), warmup_periods)
    if price_key not in canonical_price_digests:
        canonical_prices = load_backtest_prices_for(
            CASE_STUDY_ID,
            str(label),
            split="validation",
            warmup_periods=warmup_periods,
        )
        canonical_price_digests[price_key] = value_digest(canonical_prices)
    if strategy_spec.get("input_identity", {}).get("prices") != canonical_price_digests[price_key]:
        raise ValueError(f"{candidate_hash} does not use canonical validation prices")

# %% [markdown]
# 先确认各成员均通过协议检查，再应用筛选规则。候选集规定可以从哪些回测中选择，`resolve_solvent_carrier` 决定选哪一个。传给它的是这个集合，不是整个注册表。[`20_holdout_predictions`](20_holdout_predictions.ipynb) 和 [`21_holdout_backtest`](21_holdout_backtest.ipynb) 使用相同的解析器。

# %% tags=["results"]
carrier = resolve_solvent_carrier(CASE_STUDY_ID, admitted=frozenset(validation_set.members))
selected_validation = study.results.open(carrier["val_backtest_hash"])
if not isinstance(selected_validation, BacktestResult) or not selected_validation.complete:
    raise ValueError("selected validation backtest is incomplete")
if selected_validation.execution_tier != "canonical":
    raise ValueError("selected validation backtest is not canonical")

# 显示文字：验证集合：`{validation_set.hash}`（`{len(validation_set.members)}` 个回测）
print(f"Validation set: {validation_set.hash} ({len(validation_set.members)} backtests)")
# 显示文字：入选的验证回测：`{selected_validation.hash}`
print(f"Selected validation backtest: {selected_validation.hash}")

# %% [markdown]
# 通过目录重建入选结果，因此下方的预测集、训练运行和策略规格都是注册表中与它对应的记录，无须手工传入具体值。

# %% tags=["results"]
selected_record = selected_validation.registry_record()
selected_prediction = study.results.open(selected_record["prediction_hash"])
selected_prediction_record = selected_prediction.registry_record()
selected_training = study.results.open(selected_prediction_record["training_hash"])
selected_training_record = selected_training.registry_record()
selected_training_spec = selected_training.spec()
selected_training_identity = project_training_identity(selected_training_spec)
selected_training_computation = selected_training_identity.get(
    "computation", selected_training_identity
)

# %% [markdown]
# <a id="validation-selection-evidence"></a>
#
# ## 验证筛选的证据
#
# 证据表保留所有候选。先按夏普比率再按哈希排序，可重现筛选规则；其他指标仅用于描述。成本敏感性由候选集的资格约定排除在选择规则之外。

# %% tags=["results"]
required_selection_metrics = {"sharpe", "sharpe_ci95_lo", "sharpe_ci95_hi"}
candidate_catalog = study.backtests.table().filter(
    pl.col("backtest_hash").is_in(validation_set.members)
)
candidate_catalog = candidate_catalog.drop(
    *sorted(required_selection_metrics & set(candidate_catalog.columns))
)
metric_frames = []
for candidate_hash in validation_set.members:
    metrics = load_backtest_metrics(
        CASE_STUDY_ID,
        backtest_hash=candidate_hash,
        case_dir=metrics_case_dir,
    )
    if metrics.height != 1 or not required_selection_metrics <= set(metrics.columns):
        raise ValueError(f"missing exact selection metrics for {candidate_hash}")
    metric_frames.append(metrics.select("backtest_hash", *sorted(required_selection_metrics)))
selection_metrics = pl.concat(metric_frames, how="vertical_relaxed")
selection_evidence = candidate_catalog.join(
    selection_metrics,
    on="backtest_hash",
    how="inner",
    validate="1:1",
    suffix="_exact",
)

# %% [markdown]
# 连接后的记录必须精确复现候选集成员身份。每个成员都需要属于正式层和验证切分，预测覆盖完整，策略阶段符合资格，且具有有限的夏普比率值。

# %% tags=["results"]
if selection_evidence.height != len(validation_set.members):
    raise ValueError("validation set contains incomplete selection evidence")
if set(selection_evidence["backtest_hash"]) != set(validation_set.members):
    raise ValueError("selection evidence differs from candidate-set membership")
if selection_evidence.filter(
    (pl.col("execution_tier") != "canonical")
    | (pl.col("split") != "validation")
    | (~pl.col("complete"))
    | (~pl.col("stage").is_in(["signal", "allocation", "risk_overlay"]))
).height:
    raise ValueError("validation set contains an ineligible selection member")
if not required_selection_metrics <= set(selection_evidence.columns) or any(
    selection_evidence[name].null_count() or not selection_evidence[name].is_finite().all()
    for name in required_selection_metrics
):
    raise ValueError("validation set contains a non-finite selection metric")

selection_evidence = selection_evidence.sort(["sharpe", "backtest_hash"], descending=[True, False])
if selected_validation.hash not in selection_evidence["backtest_hash"].to_list():
    raise ValueError("the selected configuration is not among the candidates this table describes")
# 表按已存储的夏普排序，而当初筛选是在所有候选共同覆盖的期间上排名。若二者给出不同结果，下方会明确说明。
if selection_evidence["backtest_hash"][0] != selected_validation.hash:
    # 显示文字：按存储夏普排序领先的是 `{selection_evidence['backtest_hash'][0]}`，入选配置为 `{selected_validation.hash}`，后者是在每个候选均有定价的共同交易日上选出
    print(
        f"stored-Sharpe order leads with {selection_evidence['backtest_hash'][0]}; the selected configuration "
        f"is {selected_validation.hash}, selected over the sessions every candidate prices"
    )
selection_evidence

# %% [markdown]
# <a id="resolve-the-exact-holdout-evaluation"></a>
#
# ## 定位确切的留出评估
#
# 通过注册表查找留出链路，将入选验证回测自己的策略规格与同一配置下登记的留出回测匹配。这样找到的才是入选策略的重放，而非留出期评分最高的某次回测；查看留出结果来选择配置正是漏斗绝对禁止的做法。

# %% tags=["results"]
holdout_backtest_hash = select_holdout_self_backtest(CASE_STUDY_ID, selected_validation.hash)
if holdout_backtest_hash is None:
    raise ValueError(
        f"no holdout backtest replays the selected validation strategy "
        f"{selected_validation.hash}; run 20_holdout_predictions and 21_holdout_backtest first"
    )
holdout_backtest = study.results.open(holdout_backtest_hash)
holdout_prediction = study.results.open(holdout_backtest.registry_record()["prediction_hash"])
holdout_training = study.results.open(holdout_prediction.registry_record()["training_hash"])

if not isinstance(holdout_backtest, BacktestResult) or not holdout_backtest.complete:
    raise ValueError("holdout backtest is incomplete")
if holdout_backtest.execution_tier != "canonical":
    raise ValueError("holdout backtest is not canonical")
if holdout_prediction.registry_record()["split"] != "holdout":
    raise ValueError("holdout prediction has the wrong split")
if holdout_prediction.registry_record()["training_hash"] != holdout_training.hash:
    raise ValueError("holdout training and prediction lineage disagree")

# %% [markdown]
# 留出链路必须对应入选配置的重新拟合，与验证运行之间只允许训练区间和预测窗口不同。检查点属于配置，因此必须一致；策略也必须使用同一份规格。但训练标识必须是**新的**：留出折不属于验证折，若仍返回验证训练哈希，就没有真正重训。

# %% tags=["results"]
selected_label = selected_training.spec()["label"]
selected_checkpoint = (
    selected_prediction_record["checkpoint_kind"],
    selected_prediction_record["checkpoint_value"],
)
holdout_prediction_record = holdout_prediction.registry_record()
holdout_checkpoint = (
    holdout_prediction_record["checkpoint_kind"],
    holdout_prediction_record["checkpoint_value"],
)
if holdout_checkpoint != selected_checkpoint:
    raise ValueError(
        f"holdout checkpoint {holdout_checkpoint} is not the selected checkpoint "
        f"{selected_checkpoint}"
    )
if holdout_training.hash == selected_training.hash:
    raise ValueError(
        "the holdout carries the validation training identity, which means it was not refitted"
    )

# %% [markdown]
# **找到留出重放记录，还不等于证明两者配置相同。** 解析器匹配的是声明的模型族、配置名、标签、检查点及策略规格。即使使用了不同的特征文件或修改模型参数后重训，配置名仍可不变，以上各项仍可能全部匹配。
#
# 因此，本篇从入选验证规格重新构建预期的留出训练规格，再将其标识与实际登记的留出训练标识对照。哈希覆盖特征来源、模型参数和交叉验证区间，吻合意味着完整身份吻合，而非仅抽查了部分字段。若不一致，存档的留出结果实际上回答了与验证筛选不同的问题。

# %% tags=["results"]
expected_holdout_spec = build_holdout_training_spec(
    study,
    selected_training.spec(),
    timeline=(
        pl.read_parquet(study.root / "labels" / f"{selected_label}.parquet")
        .get_column("timestamp")
        .unique()
        .sort()
        .to_list()
    ),
    case_study=CASE_STUDY_ID,
)
expected_holdout_hash = training_hash_from_spec(expected_holdout_spec)
if holdout_training.hash != expected_holdout_hash:
    raise ValueError(
        f"the registered holdout refit {holdout_training.hash} is not the one this validation "
        f"selection derives ({expected_holdout_hash}); its feature lineage, model parameters or "
        "training interval differ from the selected configuration's"
    )
if holdout_backtest.registry_record()["prediction_hash"] != holdout_prediction.hash:
    raise ValueError("holdout backtest and prediction lineage disagree")
if holdout_backtest.spec().get("strategy") != selected_validation.spec().get("strategy"):
    raise ValueError("holdout strategy differs from the selected validation strategy")
if not holdout_backtest.spec().get("input_identity", {}).get("prices"):
    raise ValueError("holdout backtest lacks canonical price identity")

# %% [markdown]
# <a id="two-kinds-of-check-and-why-they-differ"></a>
#
# ### 两类检查，以及为何要求不同
#
# 此前各项都是**身份一致性**检查。检查点、策略规格、预测来源链路与标准价格标识必须与入选验证链路对应；另有一个必须*不同*的字段，就是训练哈希。任何一项都能改变结果，所以若在不该不同之处出现差异，留出结果就不再回答原验证选择提出的问题。
#
# 以下两项属于**运行溯源**，只要求存在。`git_commit` 与 `runtime_json` 记录由哪个提交、哪台机器生成结果，其本身并不改变结果。留出评估晚于验证扫描，所以可能合理地运行在较新提交和另一种机器配置上。要求完全一致，反而会禁止协议本身规定的先后流程。有意义的要求是记录齐全：缺少提交或运行环境的结果无法回溯到来源。
#
# 差别不在于一类严格、另一类宽松。凡能改变所报数值的字段都严格核对，另两项不能改变该数值的字段则检查是否有记录。

# %% tags=["results"]
holdout_training_record = holdout_training.registry_record()
holdout_runtime_provenance = json.loads(holdout_training_record.get("runtime_json") or "{}")
if not holdout_training_record.get("git_commit") or not holdout_runtime_provenance:
    raise ValueError("holdout training lacks operational provenance")

if holdout_training.spec()["label"] != selected_label:
    raise ValueError("holdout label differs from the selected label")

# 显示文字：入选标签：`{selected_label}`
print(f"Selected label: {selected_label}")
# 显示文字：留出训练：`{holdout_training.hash}`
print(f"Holdout training: {holdout_training.hash}")
# 显示文字：留出预测：`{holdout_prediction.hash}`
print(f"Holdout prediction: {holdout_prediction.hash}")
# 显示文字：留出回测：`{holdout_backtest.hash}`
print(f"Holdout backtest: {holdout_backtest.hash}")

# %% [markdown]
# <a id="validation-and-holdout-performance"></a>
#
# ## 验证期与留出期业绩
#
# 用确切的回测哈希读取点估计与自助抽样区间。将两个窗口并排展示供评估，二者的统计差异则由下一节中已登记的独立窗口比较给出。

# %% tags=["results"]
required_performance_metrics = {
    "sharpe",
    "sharpe_ci95_lo",
    "sharpe_ci95_hi",
    "total_return",
    "max_drawdown",
    "max_dd_ci95_lo",
    "max_dd_ci95_hi",
    "volatility",
    "avg_turnover",
    "num_trades",
}
performance_rows = []

for period, result in (
    ("validation", selected_validation),
    ("holdout", holdout_backtest),
):
    metrics = load_backtest_metrics(
        CASE_STUDY_ID,
        backtest_hash=result.hash,
        case_dir=metrics_case_dir,
    )
    if metrics.height != 1 or not required_performance_metrics <= set(metrics.columns):
        raise ValueError(f"missing exact performance metrics for {result.hash}")
    values = metrics.row(0, named=True)
    if any(
        values[name] is None or not np.isfinite(values[name])
        for name in required_performance_metrics
    ):
        raise ValueError(f"non-finite performance metric for {result.hash}")
    performance_rows.append(
        {
            "period": period,
            "backtest_hash": result.hash,
            **{name: values[name] for name in required_performance_metrics},
        }
    )

selected_performance = pl.DataFrame(performance_rows)
selected_performance

# %% [markdown]
# <a id="required-paired-comparisons"></a>
#
# ## 必需的配对比较
#
# 验证窗口与留出窗口没有重叠观测，无法形成逐期配对的差值序列。因此各按自身长度重采样，并登记在 `val_rank1_self` 下。无法逐期配对并不表示统计独立：两组夏普来自相邻期间的同一策略，仍然相关。此区间针对这两个具体窗口的差距，不涵盖市场状态在两段恰好分布不同造成的额外变动。基准证据取自入选标签和对应窗口的等权收益文件。每项比较都应恰好解析出一条记录，且上下界为有限数值。

# %% [markdown]
# 配对数据在这里构建，不依赖后续章节碰巧留下的结果。过去由第 20 章的一本笔记本遍历所有案例产生，因此按顺序学习本案例的读者会看到空表，必须等后面的章节运行后才能读懂本篇。`case_studies/etfs/20_strategy_analysis.py` 出于同样原因也作了相同调整。这一步不重新拟合模型，不新增回测；每一对都是对注册表现有两条收益序列实施分块自助抽样。
#
# `replace_all=False` 采用增量方式，本次没有生成的配对原样保留。以挑战策略与基准作为组合键进行更新或插入，因此重跑会重新计算相同记录，不会无限累积。候选总体仅包括本案例当前有效的验证预测集，已退役的生成版本不能成为比较的任意一侧。

# %% tags=["results"]
live_predictions = (
    split_unpublished_members(study, load_prediction_index(CASE_STUDY_ID, split="validation"))
    .live["prediction_hash"]
    .to_list()
)
if not live_predictions:
    raise ValueError("no live validation prediction sets, so no pair has a population to draw on")
paired_rows = populate_paired_metrics(
    CASE_STUDY_ID,
    prediction_hashes=live_predictions,
    carrier=carrier,
    replace_all=False,
)
written = [row for row in paired_rows if "skip" not in row]
# 显示文字：当前有效的验证预测集：`{len(live_predictions)}` 个
print(f"{len(live_predictions)} live validation prediction sets")
# 显示文字：backtest_paired_metrics：`{len(paired_rows)}` 个配对中已写入 `{len(written)}` 个
print(f"backtest_paired_metrics: wrote {len(written)} of {len(paired_rows)} pairs")
for row in paired_rows:
    if "skip" in row:
        # 显示文字：未构建：`{row['skip']}`
        print(f"  not built: {row['skip']}")

# %% tags=["results"]
holdout_pairs = load_paired_metrics(
    CASE_STUDY_ID,
    challenger_hash=holdout_backtest.hash,
    case_dir=metrics_case_dir,
)
validation_pairs = load_paired_metrics(
    CASE_STUDY_ID,
    challenger_hash=selected_validation.hash,
    case_dir=metrics_case_dir,
)
paired_identity_columns = {"benchmark_hash", "benchmark_kind"}
if holdout_pairs.is_empty() or not paired_identity_columns <= set(holdout_pairs.columns):
    raise ValueError("holdout paired evidence is missing")
if validation_pairs.is_empty() or not paired_identity_columns <= set(validation_pairs.columns):
    raise ValueError("validation paired evidence is missing")

validation_to_holdout = holdout_pairs.filter(
    (pl.col("benchmark_hash") == selected_validation.hash)
    & (pl.col("benchmark_kind") == "val_rank1_self")
)
holdout_to_benchmark = holdout_pairs.filter(
    pl.col("benchmark_kind") == "equal_weight_holdout_side_artifact"
)
validation_to_benchmark = validation_pairs.filter(
    pl.col("benchmark_kind") == "equal_weight_side_artifact"
)

# %% [markdown]
# 每项具名对照必须解析为一行有限数值结果。等权基准的标识也包含入选配置拟合时使用的标签。

# %% tags=["results"]
benchmark_prefix = f"side_ew:{CASE_STUDY_ID}:{selected_label}"
if any(
    not frame["benchmark_hash"][0].startswith(benchmark_prefix)
    for frame in (holdout_to_benchmark, validation_to_benchmark)
    if frame.height == 1
):
    raise ValueError("benchmark lineage does not match the selected label")

paired_required = {
    "sharpe_diff",
    "sharpe_diff_ci95_lo",
    "sharpe_diff_ci95_hi",
    "ret_diff",
    "ret_diff_ci95_lo",
    "ret_diff_ci95_hi",
    "prob_challenger_wins",
    "p_value",
}
paired_rows = []

for comparison, frame in (
    ("holdout minus validation", validation_to_holdout),
    ("holdout minus equal weight", holdout_to_benchmark),
    ("validation minus equal weight", validation_to_benchmark),
):
    if frame.height != 1 or not paired_required <= set(frame.columns):
        raise ValueError(f"missing required paired comparison: {comparison}")
    values = frame.row(0, named=True)
    if any(values[name] is None or not np.isfinite(values[name]) for name in paired_required):
        raise ValueError(f"non-finite paired comparison: {comparison}")
    paired_rows.append(
        {
            "comparison": comparison,
            "challenger_hash": values["challenger_hash"],
            "benchmark_hash": values["benchmark_hash"],
            **{name: values[name] for name in paired_required},
        }
    )

paired_evidence = pl.DataFrame(paired_rows)
paired_evidence

# %% [markdown]
# <a id="return-and-drawdown-paths"></a>
#
# ## 收益与回撤路径
#
# 诊断路径时分别保留两个窗口各自的日期。累计收益由窗口内的日收益复合得到，回撤则以该窗口内部滚动更新的财富峰值为基准计算。

# %% tags=["results"]
return_frames = {}

for period, result in (
    ("validation", selected_validation),
    ("holdout", holdout_backtest),
):
    paths = [path for path in result.artifacts() if path.name == "daily_returns.parquet"]
    if len(paths) != 1:
        raise ValueError(f"{result.hash} must have one daily return artifact")
    returns = pl.read_parquet(paths[0])
    required_columns = {"timestamp", "daily_return"}
    if not required_columns <= set(returns.columns):
        raise ValueError(f"{result.hash} return artifact has the wrong schema")
    returns = returns.select(
        pl.col("timestamp").cast(pl.Date),
        pl.col("daily_return").cast(pl.Float64),
    ).sort("timestamp")
    if returns["timestamp"].n_unique() != returns.height:
        raise ValueError(f"{result.hash} repeats a return timestamp")
    if (
        returns.select(pl.col("daily_return").is_null().any()).item()
        or returns.select((~pl.col("daily_return").is_finite()).any()).item()
    ):
        raise ValueError(f"{result.hash} has invalid daily returns")
    return_frames[period] = returns

# %% [markdown]
# 下列两列图分别为验证期与留出期保留独立的时间轴。上排绘制复合收益，下排绘制相对于各窗口自身历史峰值的跌幅。

# %% tags=["results"]
fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex="col")
summary = {}
for column, period in enumerate(("validation", "holdout")):
    returns = return_frames[period]
    values = returns["daily_return"].to_numpy()
    wealth = np.cumprod(1.0 + values)
    running_peak = np.maximum.accumulate(np.concatenate(([1.0], wealth)))[1:]
    drawdown = wealth / running_peak - 1.0
    summary[period] = (float(wealth[-1] - 1.0), float(drawdown.min()))
    axes[0, column].plot(returns["timestamp"], wealth - 1.0, color=COLORS["blue"])
    axes[0, column].axhline(0, color=COLORS["neutral"], linewidth=0.8, linestyle="--")
    # 显示文字：`{period}` 累计收益
    axes[0, column].set_title(f"{period} cumulative return")
    axes[1, column].fill_between(
        returns["timestamp"],
        drawdown,
        0,
        color=COLORS["negative"],
        alpha=0.35,
    )
    # 显示文字：`{period}` 回撤
    axes[1, column].set_title(f"{period} drawdown")
# 显示文字：累计收益
axes[0, 0].set_ylabel("Cumulative return")
# 显示文字：回撤
axes[1, 0].set_ylabel("Drawdown")
# 显示文字：验证期和留出期的累计收益与回撤
# 显示文字：两列分别使用自己的日期；回撤以各窗口自身的峰值为基准
add_message_title(
    axes[0, 0],
    "Cumulative return and drawdown, validation and holdout",
    subtitle="Each column keeps its own dates; drawdown is measured from that window's own peak",
)
# 图的替代文字直接从数据表读取两个期末值和两个谷值，不凭外观描述走势。因此，若某个窗口期末其实没有盈利，任何声称“以盈利收尾”的文字都会被数据否定。
_read = "; ".join(
    f"{period} ends at {total:+.1%} cumulative return with a worst drawdown of {worst:.1%}"
    for period, (total, worst) in summary.items()
)
# 显示文字：四个面板分为两列，左侧是验证期，右侧是留出期，同一列共享时间轴。上排以曲线绘制累计收益，在零处加一条虚线；下排以阴影标出相对各窗口自身滚动峰值的回撤。直接从数据表读得：`{_read}`。
show_with_alt(
    fig,
    "Four panels in two columns, validation on the left and holdout on the right, each column "
    "sharing a time axis. The top row traces cumulative return with a dashed line at zero; the "
    f"bottom row shades the decline from each window's running peak. Read from the frames: {_read}.",
)

# %% [markdown]
# <a id="computed-assessment"></a>
#
# ## 由数据计算的评估结果
#
# 下文陈述由注册表中的实际指标生成。如果区间整体在零之上或之下，则在其登记的置信水平上支持相应方向；若跨过零，就无法确定方向。

# %% tags=["results"]
for row in paired_evidence.iter_rows(named=True):
    lower = row["sharpe_diff_ci95_lo"]
    upper = row["sharpe_diff_ci95_hi"]
    if lower > 0:
        interval_read = "above zero"
    elif upper < 0:
        interval_read = "below zero"
    else:
        interval_read = "spans zero"
    # 显示文字：`{row['comparison']}`：夏普比率差 `{row['sharpe_diff']:+.3f}`，区间 [`{lower:+.3f}`, `{upper:+.3f}`]，`{interval_read}`；挑战策略获胜概率 `{row['prob_challenger_wins']:.3f}`。
    print(
        f"{row['comparison']}: Sharpe difference {row['sharpe_diff']:+.3f}, "
        f"interval [{lower:+.3f}, {upper:+.3f}] {interval_read}; "
        f"challenger win probability {row['prob_challenger_wins']:.3f}."
    )

# %% [markdown]
# <a id="what-the-drawdown-figure-does-and-does-not-say"></a>
#
# ## 回撤数字能说明什么，不能说明什么
#
# 入选配置登记的 `max_drawdown` 显示很深的回撤，而供其入选的大多数候选也如此。读者很可能理解为初始资金几乎全部亏光，因此这里直接查验存储的净值路径，避免仅凭汇总数字下结论。
#
# 下方单元将验证净值路径拆成先达到的峰值和从峰值开始的下跌，另外列出最差单日表现及组合曾有的最低保证金缓冲；再统计各候选中有多少回撤只是回吐浮盈，有多少蚕食了投入的本金。这两种情形可能有相同的 `max_drawdown`，后果却不同，而筛选规则并不读取这些区别。

# %% tags=["results"]
validation_returns = return_frames["validation"]["daily_return"].to_numpy()
validation_wealth = np.cumprod(1.0 + validation_returns)
peak_index = int(validation_wealth.argmax())
trough_index = int(
    (
        validation_wealth / np.maximum.accumulate(np.concatenate(([1.0], validation_wealth)))[1:]
    ).argmin()
)
validation_dates = return_frames["validation"]["timestamp"].to_list()

state_paths = [
    path for path in selected_validation.artifacts() if path.name == "portfolio_state.parquet"
]
if len(state_paths) != 1:
    raise ValueError(f"{selected_validation.hash} must have one portfolio state artifact")
state = pl.read_parquet(state_paths[0]).sort("timestamp")

# 保证金要求直接从该运行自己的规格读取，避免账户配置将来修改后，下文仍按过时的条件作对照。
spec_paths = [path for path in selected_validation.artifacts() if path.name == "spec.json"]
if len(spec_paths) != 1:
    raise ValueError(f"{selected_validation.hash} must have one spec artifact")
account = json.loads(spec_paths[0].read_text())["backtest_config"]["account"]
short_maintenance_margin = float(account["short_maintenance_margin"])
equity = state["equity"].to_numpy()
gross = state["gross_exposure"].to_numpy()
# 首日尚无任何持仓，因此总敞口为零，缓冲比率无定义，不能把它记作无穷大。只在真正有持仓时执行除法，可将该交易日排除在最小值计算之外，也避免用运算警告代替实际处理。
held = gross > 0.0
cushion = np.full(gross.shape, np.nan)
cushion[held] = equity[held] / gross[held]

# 显示文字：财富峰值为初始资金的 `{validation_wealth[peak_index]:,.0f}` 倍，日期 `{validation_dates[peak_index]}`；谷值为 `{validation_wealth[trough_index]:,.0f}` 倍，日期 `{validation_dates[trough_index]}`；期末为 `{validation_wealth[-1]:,.0f}` 倍
print(
    f"peak wealth {validation_wealth[peak_index]:,.0f}x initial on {validation_dates[peak_index]}, "
    f"trough {validation_wealth[trough_index]:,.0f}x on {validation_dates[trough_index]}, "
    f"ending at {validation_wealth[-1]:,.0f}x"
)
# 显示文字：下跌历时 `{trough_index - peak_index}` 个交易日，最差单日收益为 `{validation_returns.min():+.2%}`
print(
    f"the decline ran {trough_index - peak_index} sessions; "
    f"the worst single session was {validation_returns.min():+.2%}"
)
# 显示文字：初始现金为 `{equity[0]:,.0f}`，账户权益从未跌破 `{equity.min():,.0f}`
print(f"equity never fell below {equity.min():,.0f} against {equity[0]:,.0f} of initial cash")
# 显示文字：最低的权益／总敞口缓冲比率为 `{np.nanmin(cushion):.4f}`，相应空头维持保证金要求为 `{short_maintenance_margin:.2f}`
print(
    f"the smallest equity-to-gross cushion was {np.nanmin(cushion):.4f}, "
    f"against a {short_maintenance_margin:.2f} short maintenance requirement"
)

# 对筛选规则所排名的整个候选集合，也作同样拆分。“回吐此前赚取的收益”和“亏损了投入本金”是解读一次深度回撤的两种不同情形。计数说明哪种更常见，不应把下文对入选者的描述当成对每个候选的描述。
deep = selection_evidence.filter(pl.col("max_drawdown") <= -0.90)
recovered = deep.filter(pl.col("total_return") > 0.0).height
lost = deep.filter(pl.col("total_return") <= -0.90).height
# 显示文字：共 `{selection_evidence.height}` 个候选，`{deep.height}` 个回撤达到 -90% 或更差。其中 `{lost}` 个最终损失超过初始投入的 90%，`{recovered}` 个期末仍高于初始本金
print(
    f"\nof {selection_evidence.height} candidates, {deep.height} draw down to -90% or worse; "
    f"of those, {lost} end having lost more than 90% of the capital committed "
    f"and {recovered} end above water"
)

# %% [markdown]
# 对入选配置，这次回撤是在回吐此前的高额盈利：期末权益仍远高于最初投入的现金，保证金缓冲始终高于维持要求，因此没有应当追缴而被引擎漏报的保证金事件。上面的计数也显示，这种解释只适用于少数候选。相同深度回撤的大多数候选确实亏掉了本金，而规则选中了那个未亏掉本金的例子。这正是在包含一段意外暴利的长窗口内按夏普排名所可能产生的结果。
#
# 下方按日历年的表定位了这段意外暴利的时期，也解释了后续留出结果的来由。

# %% tags=["results"]
for period in ("validation", "holdout"):
    frame = return_frames[period]
    yearly = (
        frame.with_columns(pl.col("timestamp").dt.year().alias("year"))
        .group_by("year")
        .agg(((1.0 + pl.col("daily_return")).product() - 1.0).alias("annual_return"))
        .sort("year")
    )
    print(f"{period}:")
    for row in yearly.iter_rows(named=True):
        print(f"  {row['year']}  {row['annual_return']:+9.2%}")

# %% [markdown]
# 该配置的验证期业绩全靠 2000–2002 年的市场下跌和 2008 年的下跌取得，而从 2009 年到 2014 年，它年年亏损。按整个窗口计算的夏普比率把两个市场状态汇总成一个数，筛选规则也只看这个数。留出窗口开始时已处于后一种市场状态，其覆盖的每一年都亏损，延续了 2009–2014 年的表现。验证窗口末尾连续六年亏损，在当初用于筛选的数据中就已清楚可见。
#
# 还有一项特征值得说明，因为本章在其他地方没有衡量它。组合的总敞口约为账户权益的两倍，每日换手金额约等于组合的全部名义持仓金额，验证回测记录的佣金和滑点成本高达期末资金的许多倍。因此，上述收益反映的是该信号在所声明的成本模型和回测假定的名义持仓规模下的表现。

# %% [markdown]
# <a id="key-takeaways-and-limitations"></a>
#
# ## 主要结论与局限
#
# - 验证搜索的候选总体由不可变的回测集合确定。集合冻结后，注册表中的新增记录无法改变筛选结果。
# - 验证期夏普比率和回测哈希决定选择结果。预测 IC、成本敏感性和留出期业绩均不参与筛选。
# - 留出评估沿用入选配置的检查点、策略、标签、特征和价格标识，使用截至留出窗口开始前的历史数据重新拟合模型。
# - 已登记的配对比较区分了两项估计之差的不确定性与两项点估计各自的不确定性。
# - 验证期和留出期的路径诊断各自保留原有时间窗口，两侧的结果并列解读，不跨越验证期与留出期的分界合并数据。
# - 在验证期，始终无法从统计上区分入选配置与等权基准的表现。上文的计算结果显示，夏普比率之差为正，但区间跨越零。筛选规则只按点估计排名，不考虑区间，因此即使证据如此薄弱，配置仍可能排名第一。
# - 该配置登记的回撤衡量的是从峰值回落的幅度，投入的本金并未因此亏掉，保证金缓冲也从未接近空头维持保证金要求。纵观所有候选，相同幅度的回撤通常确实意味着亏掉了投入的本金，因此不能对各次运行的同一统计量一概而论。
# - 验证期夏普比率涵盖两个市场状态，该配置在这两个状态下的表现截然相反。留出窗口完全落在第二种状态内，因此即便暂不考虑重新拟合，留出评估与验证评估所衡量的表现也有不同。
#
# 留出模型使用留出窗口之前年份的全部历史数据拟合，各验证模型则使用约十年的滚动窗口拟合。因此，筛选时比较的是按一种训练窗口构造的模型，最终检验的模型则采用另一种训练窗口。这是留出评估设计中已明确说明的特性，并非设计缺陷，也是不能把验证期与留出期之间的全部差距当作选择偏差估计值的一个原因。
#
# 本评估仅涵盖一条入选策略链路及其声明的等权基准。对于所选策略规格中成本与风险假设之外的实盘市场冲击、借券可得性或策略容量，本评估未作估计。
