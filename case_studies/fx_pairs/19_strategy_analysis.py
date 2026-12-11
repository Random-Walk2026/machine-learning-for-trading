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
# <a id="strategy-analysis---fx-pairs"></a>
#
# # 策略分析：外汇货币对
#
# 本笔记本读取固定验证候选集中选出的策略，以及由该选择决定的留出期运行记录，评估两者。选择依据是验证回测的夏普比率，遇到并列则按回测标识确定顺序。成本敏感性不参与选择，留出期测出的任何结果也不能改变选择。原因在于，上游早已从冻结的候选集里作出决定，流程本身不需要加锁。
#
# 留出期结果由 `17_holdout_predictions` 和 `18_holdout_backtest` 生成。本笔记本不写出结果，缺少任一输入都会报错，不会自行生成。这样就能把读取留出结果与决定要在留出期上运行什么分成两个独立环节。
#
# **学习目标**
#
# - 从完整、不可变的候选集中复现验证阶段的选择。
# - 核实留出期运行的来源确实由该选择决定。
# - 通过一次只改变一个条件的同源对照，解释成本和风险变体。
# - 用区间估计和配对证据评估验证期与留出期表现。
#
# **书中位置**：第 16–20 章
#
# **先修条件**：`17_holdout_predictions`、`18_holdout_backtest`，以及 `15_risk_management` 冻结的候选集。

# %%
# 中文说明
# 读回选中的外汇验证运行及对应留出运行，并评估两者。
"""Read back the selected FX validation lineage and its holdout, and assess both."""

import json
import sqlite3
import warnings
from collections import Counter
from copy import deepcopy
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import plotly.express as px
import polars as pl
import yaml

from case_studies.research import (
    BacktestResult,
    CandidateSet,
    OfficialPopulation,
    PredictionResult,
    Result,
    TrainingResult,
    open_study,
)
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.research.strategy import strategy_warmup_periods
from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.backtest_loaders import get_backtest_config, load_backtest_prices_for
from case_studies.utils.backtest_presets import (
    EngineBacktestConfig,
    cost_view,
    ensure_backtest_spec,
)
from case_studies.utils.backtest_runner import resolved_allow_short_selling
from case_studies.utils.cohort_metrics import compute_and_register
from case_studies.utils.paired_metrics import populate_paired_metrics
from case_studies.utils.registry import (
    backtest_run_status,
    load_backtest_metrics,
    load_paired_metrics,
)
from case_studies.utils.registry.specs import training_hash_from_spec
from case_studies.utils.strategy_analysis import (
    resolve_canonical_rank1_lineage,
    resolve_solvent_carrier,
    selectable_validation_candidates,
)
from case_studies.utils.uncertainty import ENTIRE_REGISTRY
from utils.paths import get_case_study_dir
from utils.style import COLORS

# %% tags=["parameters"]
CASE_STUDY_ID = "fx_pairs"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
CANDIDATE_SET_NAME = "fx_pairs:holdout-candidates"

# %% [markdown]
# <a id="resolve-the-selected-configuration-and-its-holdout-lineage"></a>
#
# ## 确定入选配置及其对应的留出运行
#
# 选择结果不是参数，也不在这里作出。`resolve_solvent_carrier` 从基准、配置与风险叠加各阶段已登记的验证回测中，限于未破产且所属批次仍然有效的运行，读取夏普比率最高者。成本对照变体不在候选之列，因为它是在选定配置之后衍生出来的。页面上的任何内容都无法改选。
#
# 留出运行按**配置**与选择结果匹配，包括模型族、配置名、标签与检查点，不采用验证模型的训练哈希。真正重新训练的模型自然有不同的训练哈希；拿验证哈希查询，只能找到把验证阶段已拟合模型拿到更晚窗口评分的结果。
#
# 这里既没有锁，也没有台账。规则很简单：取得验证排名第一的配置，用截至留出窗口前的所有数据重新训练、预测，然后用相同回测配置在预测上运行。早期设计曾在研究锁中预注册整条运行链，使留出评估成为只能执行一次、从此无法纠错的操作。上游修复需要重新训练，但锁禁止重训，也不能重新签发。

# %% tags=["results"]
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# 从基准、配置和风险叠加阶段已登记的验证回测中，挑选未破产、批次仍有效且夏普比率最高的运行。直接读取登记表，所以本页不可能报告验证阶段并未排在第一的配置。候选范围与 `17`、`18` 完全一致，均是冻结集合。本页要把该配置作为案例研究的答案，因此必须在同一受限范围内解析；如果查询整个登记表，集合从未接纳的一行也可能改变时间戳公共交集，进而改变最终报告的入选行。
holdout_candidates = CandidateSet.one(study, name=CANDIDATE_SET_NAME)
ADMITTED = frozenset(holdout_candidates.members)
# 这里取得获准回测背后的预测集。`compute_and_register` 按预测而非回测来限定组别范围。如果不指定范围，它会在整个登记表上计算有效试验次数和折减夏普比率，连已退役批次和任何已发布集合都不包含的配置也算在内。折减要使用 K 作分母，无范围调用报告的修正就会基于本页没有描述的总体。
with sqlite3.connect(str(get_case_study_dir(CASE_STUDY_ID) / "run_log" / "registry.db")) as _con:
    ADMITTED_PREDICTIONS = [
        row[0]
        for row in _con.execute(
            "SELECT DISTINCT prediction_hash FROM backtest_runs "
            f"WHERE backtest_hash IN ({','.join('?' * len(ADMITTED))})",
            tuple(sorted(ADMITTED)),
        )
    ]
carrier = resolve_solvent_carrier(CASE_STUDY_ID, admitted=ADMITTED)

selected_validation = study.results.open(str(carrier["val_backtest_hash"]))
selected_prediction = study.results.open(str(carrier["val_prediction_hash"]))
selected_training = study.results.open(str(carrier["training_hash"]))
selected_record = selected_validation.registry_record()
selected_prediction_record = selected_prediction.registry_record()
selected_training_record = selected_training.registry_record()
selected_training_spec = selected_training.spec()
selected_computation = selected_training_spec.get("computation", selected_training_spec)

# 纳入本案例在验证期回测过、目前仍然发布的全部运行：等权基准、配置变体和风险叠加。成本变体除外，因为它们是选定策略的衍生结果，没有参与竞选。
#
# `selectable_validation_candidates` 是选择流程实际用来给候选排名的函数。这里传入同一个冻结集合，因此下表与选择步骤天然使用相同的候选范围，无需依赖两个各自实现的过滤器碰巧一致。先前曾在旁边用另一条查询重建候选范围，但结果不同：它排除*已退役*集合，却未限定为*已发布*集合。一个从未被任何总体收录的回测，也不会被任何总体退役，因而能通过排除式过滤，但过不了选择器的成员资格测试。其中一行 `56070f34dff1` 原始夏普高于入选配置，曾导致本页拒绝生成。
#
# 各行按解析器给出的顺序排列。候选集中只要有保形候选策略，解析器就会取所有候选策略都实际评估了交易决策收益的时间戳，在这些时点上重新计算排名。保形方法在校准预热期内若放弃决策，就会将相应收益记为零。若不统一比较区间，与它比较的其他资产配置方法所用的实际评估时段就会更长。因此，每行都列出两个数值：登记表保存的 `sharpe`，以及选择流程实际采用的 `comparison_sharpe`。
candidate_field = selectable_validation_candidates(CASE_STUDY_ID, admitted=ADMITTED)

pl.DataFrame(
    {
        "field": ["selected backtest", "selected stage", "candidates ranked", "validation Sharpe"],
        "value": [
            selected_validation.hash,
            str(carrier["val_stage"]),
            str(len(candidate_field)),
            f"{carrier['val_sharpe']:.4f}",
        ],
    }
)

# %% [markdown]
# <a id="the-selected-validation-lineage"></a>
#
# ## 入选验证运行的来源
#
# 一并打印模型族、配置、标签、检查点及拟合读取的数据文件，因为留出期比较要固定这些条件。对来源字段直接进行校验：若选中的训练运行没有记录源代码提交或运行环境，读者就无法复现，而无法复现的运行产生的留出数字也不能充当证据。

# %% tags=["results"]
for field in ("label_artifact", "feature_artifacts", "cv"):
    if not selected_computation.get(field):
        raise ValueError(f"the selected training run records no {field}")
if not selected_training_record.get("git_commit"):
    raise ValueError("the selected training run records no source commit")
if not json.loads(selected_training_record.get("runtime_json") or "{}"):
    raise ValueError("the selected training run records no runtime provenance")

selected_identity = pl.DataFrame(
    {
        "field": [
            "label",
            "family",
            "configuration",
            "checkpoint kind",
            "checkpoint value",
            "training hash",
            "prediction hash",
            "validation backtest hash",
            "source commit",
        ],
        "value": [
            str(selected_training_spec["label"]),
            str(selected_training_spec["family"]),
            str(selected_training_spec["config_name"]),
            str(selected_prediction_record["checkpoint_kind"]),
            str(selected_prediction_record["checkpoint_value"]),
            selected_training.hash,
            selected_prediction.hash,
            selected_validation.hash,
            str(selected_training_record["git_commit"]),
        ],
    }
)
selected_identity

# %% [markdown]
# <a id="validation-candidate-evidence"></a>
#
# ## 验证候选的证据
#
# 下方保留每个候选。显示顺序复现选择规则；IC 与夏普之外的其他指标都只供描述。

# %% tags=["results"]


def _metric_row(result: BacktestResult) -> dict[str, Any]:
    metrics = load_backtest_metrics(
        CASE_STUDY_ID,
        backtest_hash=result.hash,
        case_dir=study.root,
    )
    if metrics.height != 1:
        raise ValueError(f"backtest {result.hash} has {metrics.height} metric rows")
    return metrics.row(0, named=True)


candidate_rows = []
for _candidate in candidate_field:
    member_hash = _candidate["backtest_hash"]
    result = Result.open(study, member_hash)
    if not isinstance(result, BacktestResult) or not result.complete:
        raise ValueError(f"candidate {member_hash} is not a complete backtest")
    record = result.registry_record()
    lineage = result.lineage()
    training = lineage["training_spec"]
    prediction = Result.open(study, record["prediction_hash"])
    if not isinstance(prediction, PredictionResult):
        raise TypeError(f"candidate {member_hash} does not reference a prediction")
    prediction_record = prediction.registry_record()
    metric = _metric_row(result)
    if record["stage"] not in {"signal", "allocation", "risk_overlay"}:
        raise ValueError(f"candidate {member_hash} has an ineligible stage")
    if any(metric.get(name) is None for name in ("sharpe", "sharpe_ci95_lo", "sharpe_ci95_hi")):
        raise ValueError(f"candidate {member_hash} lacks Sharpe interval evidence")
    candidate_rows.append(
        {
            "backtest_hash": result.hash,
            "prediction_hash": record["prediction_hash"],
            "stage": record["stage"],
            "label": training["label"],
            "family": training["family"],
            "config_name": training["config_name"],
            "checkpoint_kind": prediction_record["checkpoint_kind"],
            "checkpoint_value": prediction_record["checkpoint_value"],
            "sharpe": metric["sharpe"],
            "comparison_sharpe": _candidate["comparison_sharpe"],
            "sharpe_ci95_lo": metric["sharpe_ci95_lo"],
            "sharpe_ci95_hi": metric["sharpe_ci95_hi"],
        }
    )

# 不重新排序：行已按选择步骤的原始排名返回，因此首行理应是选中配置。下文仍保留一项确有意义的检查：若解析器返回的候选首项与自己判定的入选配置不同，检查即失败，这表明同一个函数的两部分已不再一致。
candidate_evidence = pl.DataFrame(candidate_rows)
if candidate_evidence["backtest_hash"][0] != selected_validation.hash:
    raise ValueError(
        f"the ranked candidate field begins with {candidate_evidence['backtest_hash'][0]} "
        f"and the resolved carrier is {selected_validation.hash}. Both come from "
        "`selectable_validation_candidates` over the same admitted set, so the ranking and "
        "the resolution disagree with each other."
    )
candidate_evidence

# %% tags=["results"]
# 显示文字：固定外汇候选集的验证夏普比率分布
candidate_figure = px.scatter(
    candidate_evidence,
    x="sharpe",
    y="family",
    color="stage",
    facet_row="label",
    hover_data=["config_name", "backtest_hash"],
    title="Validation Sharpe distribution for the immutable FX candidate set",
    labels={"sharpe": "Validation Sharpe", "family": "Model family"},
)
candidate_figure.add_vline(x=0, line_dash="dot", line_color=COLORS["recede"])
candidate_figure.show()

# %% [markdown]
# <a id="controlled-cost-and-risk-comparisons"></a>
#
# ## 成本和风险的受控比较
#
# 从各自正式登记的总体中读取成本敏感性与风险叠加结果。排除正在变动的字段后，只有在预测、信号、资产配置、再平衡、执行、价格标识均与入选运行一致时，该同源变体才可参与对照。

# %% tags=["results"]


def _comparison_projection(
    result: BacktestResult,
    *,
    omit_costs: bool,
    omit_risk: bool,
) -> dict[str, Any]:
    projected = deepcopy(result.spec())
    projected.pop("chapter", None)
    projected.pop("_runtime_backtest_config", None)
    if omit_risk:
        projected.get("strategy", {}).pop("risk", None)
    metadata = projected.get("backtest_config", {}).get("metadata")
    if isinstance(metadata, dict):
        metadata.pop("chapter", None)
        # 绝对文件系统路径。`case_studies/utils/registry/specs.py` 没将它算入标识哈希，这里也将其排除，原因相同：比较这个路径，会使提取出的比较字段取决于写入该行的是哪份本地检出。
        metadata.pop("preset_path", None)
    if omit_costs:
        config = projected.get("backtest_config", {})
        config.pop("commission", None)
        config.pop("slippage", None)
    # 待比较各行是由登记它们时各自的引擎版本序列化的。因此，`BacktestConfig` 后来新增的字段可能一侧存在、另一侧缺失，尽管二者描述同一策略。`ml4t-backtest` 从 0.1.3 到 0.1.6 新增了 `account.lock_notional_update_mode` 和 `position_sizing.share_rounding`。本登记表在 2026-09-12 以前写入的行都没有这两项，所以之后写入的成本变体匹配不到任何选中策略，本笔记本会停在“没有匹配的受控成本变体”。让双方都经过当前安装的模式反序列化并重新序列化，就能以同一组字段判断是否为相同策略，无须比较由哪个版本写入，下次新增字段也会自动纳入。`ensure_backtest_spec` 有意跳过这种来回转换，因为它的结果用于计算哈希，丢掉一个未知键就会改变标识；这里的结果比较后即丢弃。数据类的模式固定，会舍弃不认识的键，所以还要把元数据合并回序列化视图。
    config = projected.get("backtest_config", {})
    if EngineBacktestConfig is not None and config:
        original_metadata = dict(metadata) if isinstance(metadata, dict) else {}
        rebuilt = EngineBacktestConfig.from_dict(config).to_dict()
        if omit_costs:
            rebuilt.pop("commission", None)
            rebuilt.pop("slippage", None)
        rebuilt_metadata = dict(rebuilt.get("metadata") or {})
        rebuilt_metadata.update(original_metadata)
        rebuilt["metadata"] = rebuilt_metadata
        projected["backtest_config"] = rebuilt
    return {
        "prediction_hash": result.registry_record()["prediction_hash"],
        "spec": projected,
    }


cost_population = OfficialPopulation.one(study, name=f"{CASE_STUDY_ID}:cost-sensitivity-backtests")
risk_population = OfficialPopulation.one(study, name=f"{CASE_STUDY_ID}:risk-overlay-backtests")
cost_population.require_complete()
risk_population.require_complete()

selected_cost_core = _comparison_projection(selected_validation, omit_costs=True, omit_risk=True)
selected_risk_core = _comparison_projection(selected_validation, omit_costs=False, omit_risk=True)

cost_rows = []
for member_hash in cost_population.members:
    result = Result.open(study, member_hash)
    if not isinstance(result, BacktestResult):
        raise TypeError("cost population contains a non-backtest result")
    if _comparison_projection(result, omit_costs=True, omit_risk=True) != selected_cost_core:
        continue
    costs = cost_view(result.spec())
    metric = _metric_row(result)
    if any(metric.get(name) is None for name in ("sharpe", "sharpe_ci95_lo", "sharpe_ci95_hi")):
        raise ValueError(f"cost sibling {result.hash} lacks Sharpe interval evidence")
    cost_rows.append(
        {
            "total_cost_bps": costs["commission_bps"] + costs["slippage_bps"],
            "sharpe": metric["sharpe"],
            "sharpe_ci95_lo": metric["sharpe_ci95_lo"],
            "sharpe_ci95_hi": metric["sharpe_ci95_hi"],
            "backtest_hash": result.hash,
        }
    )
if not cost_rows:
    raise ValueError("no controlled cost siblings match the selected strategy")
cost_evidence = pl.DataFrame(cost_rows).sort("total_cost_bps")
cost_evidence

# %% tags=["results"]
cost_figure = px.line(
    cost_evidence,
    x="total_cost_bps",
    y="sharpe",
    markers=True,
    title="Validation Sharpe for exact cost siblings of the selected FX strategy",
    labels={"total_cost_bps": "Total cost per traded leg (basis points)", "sharpe": "Sharpe"},
)
cost_figure.add_hline(y=0, line_dash="dot", line_color=COLORS["recede"])
cost_figure.show()

# %% tags=["results"]
risk_rows = []
for member_hash in risk_population.members:
    result = Result.open(study, member_hash)
    if not isinstance(result, BacktestResult):
        raise TypeError("risk population contains a non-backtest result")
    if _comparison_projection(result, omit_costs=False, omit_risk=True) != selected_risk_core:
        continue
    metric = _metric_row(result)
    if any(metric.get(name) is None for name in ("sharpe", "sharpe_ci95_lo", "sharpe_ci95_hi")):
        raise ValueError(f"risk sibling {result.hash} lacks Sharpe interval evidence")
    risk = result.spec()["strategy"]["risk"]
    risk_rows.append(
        {
            "risk_name": risk["name"],
            "sharpe": metric["sharpe"],
            "sharpe_ci95_lo": metric["sharpe_ci95_lo"],
            "sharpe_ci95_hi": metric["sharpe_ci95_hi"],
            "backtest_hash": result.hash,
        }
    )
if not risk_rows:
    raise ValueError("no controlled risk siblings match the selected strategy")
risk_evidence = pl.DataFrame(risk_rows).sort("sharpe", descending=True)
risk_evidence

# %% tags=["results"]
# 显示文字：与入选外汇策略严格匹配的各风险变体的验证夏普比率
risk_figure = px.bar(
    risk_evidence.sort("sharpe"),
    x="sharpe",
    y="risk_name",
    orientation="h",
    title="Validation Sharpe for exact risk siblings of the selected FX strategy",
    labels={"sharpe": "Sharpe", "risk_name": "Position-risk rule"},
)
risk_figure.add_vline(x=0, line_dash="dot", line_color=COLORS["recede"])
risk_figure.show()

# %% [markdown]
# 成本曲线可能单调、非单调、全为正或全为负。计算所得摘要按实际形状报告，不强求曲线穿过零点。风险结果按描述性指标排序，不会取代候选集的选择规则。

# %% tags=["results"]
cost_differences = cost_evidence.get_column("sharpe").diff().drop_nulls()
if (cost_differences < 0).all():
    cost_shape = "strictly decreasing over the declared grid"
elif (cost_differences <= 0).all():
    cost_shape = "nonincreasing over the declared grid"
else:
    cost_shape = "nonmonotone over the declared grid"

if (cost_evidence.get_column("sharpe") > 0).all():
    sign_summary = "all observed Sharpe estimates are positive"
elif (cost_evidence.get_column("sharpe") < 0).all():
    sign_summary = "all observed Sharpe estimates are negative"
else:
    sign_summary = "the observed Sharpe estimates include both signs or zero"

controlled_summary = pl.DataFrame(
    {
        "comparison": ["cost sensitivity", "position-risk controls"],
        "finding": [
            f"Sharpe is {cost_shape}; {sign_summary}.",
            (
                f"The highest point estimate belongs to {risk_evidence['risk_name'][0]}; "
                "the interval columns determine whether that ordering is resolved."
            ),
        ],
    }
)
controlled_summary

# %% [markdown]
# <a id="require-the-holdout-lineage-the-selected-configuration-determines"></a>
#
# ## 核实留出运行确由入选配置决定
#
# 并非任何带有留出集标记的结果都合乎要求，必须是入选配置所决定的那次运行。不能按验证训练的哈希匹配，因为重新训练本就应该产生新的训练标识；也不能只看模型族、配置名和标签，因为多种训练规格可能共享这三个名称。这里按 `17_holdout_predictions` 所用的方法推导留出训练标识，并按该哈希查询。

# %% tags=["results"]
_carrier_ck = selected_prediction_record["checkpoint_kind"]
_carrier_cv = selected_prediction_record["checkpoint_value"]
_observation_timeline = (
    pl.read_parquet(study.root / "labels" / f"{carrier['label']}.parquet")
    .get_column("timestamp")
    .unique()
    .sort()
    .to_list()
)
EXPECTED_HOLDOUT_TRAINING_HASH = training_hash_from_spec(
    build_holdout_training_spec(
        study,
        study.results.open(carrier["training_hash"]).spec(),
        timeline=_observation_timeline,
        case_study=CASE_STUDY_ID,
    )
)
with sqlite3.connect(str(study.root / "run_log" / "registry.db")) as _conn:
    _holdout_rows = _conn.execute(
        """
        SELECT prediction_hash
        FROM prediction_sets
        WHERE split = 'holdout'
          AND training_hash = ?
          AND checkpoint_kind IS ? AND checkpoint_value IS ?
        ORDER BY prediction_hash
        """,
        (EXPECTED_HOLDOUT_TRAINING_HASH, _carrier_ck, _carrier_cv),
    ).fetchall()
if len(_holdout_rows) != 1:
    raise ValueError(
        f"holdout training run {EXPECTED_HOLDOUT_TRAINING_HASH} resolves "
        f"{len(_holdout_rows)} prediction sets at checkpoint {_carrier_ck}={_carrier_cv}; "
        "exactly one is required - run 17_holdout_predictions, or delete the superseded one"
    )
holdout_prediction = Result.open(study, _holdout_rows[0][0])

_holdout_backtests = (
    study.backtests.table()
    .filter((pl.col("prediction_hash") == holdout_prediction.hash) & pl.col("complete"))
    .get_column("backtest_hash")
    .to_list()
)
if len(_holdout_backtests) != 1:
    raise ValueError(
        f"holdout prediction {holdout_prediction.hash} has {len(_holdout_backtests)} complete "
        "backtests; exactly one is required - run 18_holdout_backtest"
    )
holdout_backtest = Result.open(study, _holdout_backtests[0])

# 在留出预测上存在一项完整回测，并不能证明它是入选策略的重放；只比较 `strategy` 区块也不够。佣金、滑点、账户设置与价格标识全在该块之外，因而同一预测集下登记的成本变体或使用过期价格的运行，也能通过策略区块比较，被误报为入选配置的留出结果。
#
# 回测哈希按设计涵盖所有会改变结果的输入。这里完全按 `18_holdout_backtest` 的方法重建预期规格，包括入选策略登记的规格、留出预测、含有策略声明预热期的留出价格表，以及该表的摘要值。然后要求登记回测的标识完全一致，不能仅仅近似。
_holdout_prices = load_backtest_prices_for(
    CASE_STUDY_ID,
    str(carrier["label"]),
    split="holdout",
    warmup_periods=strategy_warmup_periods(json.loads(selected_record["spec_json"])),
)
_expected_spec = ensure_backtest_spec(
    CASE_STUDY_ID,
    get_backtest_config(CASE_STUDY_ID),
    json.loads(selected_record["spec_json"]),
    prices=_holdout_prices,
    prediction_hash=holdout_prediction.hash,
    initial_cash=get_backtest_config(CASE_STUDY_ID).initial_cash,
)
_expected_spec["chapter"] = "ch20"
_expected_spec.setdefault("input_identity", {})["prices"] = value_digest(_holdout_prices)
_expected_spec["backtest_config"]["account"]["allow_short_selling"] = resolved_allow_short_selling(
    _expected_spec, None
)
EXPECTED_HOLDOUT_BACKTEST_HASH = backtest_run_status(
    CASE_STUDY_ID, holdout_prediction.hash, _expected_spec
).backtest_hash
if holdout_backtest.hash != EXPECTED_HOLDOUT_BACKTEST_HASH:
    raise ValueError(
        f"the registered holdout backtest is {holdout_backtest.hash}, but replaying the "
        f"carrier on the holdout produces {EXPECTED_HOLDOUT_BACKTEST_HASH}. The registered "
        "run is a different configuration, not this carrier's holdout - re-run "
        "18_holdout_backtest rather than reporting it."
    )

holdout_training = Result.open(study, holdout_prediction.registry_record()["training_hash"])

if not isinstance(holdout_training, TrainingResult) or not holdout_training.complete:
    raise ValueError("the holdout training result is incomplete")
if not isinstance(holdout_prediction, PredictionResult) or not holdout_prediction.complete:
    raise ValueError("the holdout prediction result is incomplete")
if not isinstance(holdout_backtest, BacktestResult) or not holdout_backtest.complete:
    raise ValueError("the holdout backtest result is incomplete")
if any(
    result.execution_tier != "canonical"
    for result in (holdout_training, holdout_prediction, holdout_backtest)
):
    raise ValueError("holdout lineage must use canonical execution")
# 留出训练标识若与验证标识相同，说明重建标识没有改变任何东西：模型只是把验证阶段的拟合向后外推，并未使用截至留出窗口前的数据重新训练。
if holdout_training.hash == selected_training.hash:
    raise ValueError(
        f"the holdout training identity equals the validation one ({selected_training.hash}), "
        "so the holdout model was not refitted"
    )
if not holdout_backtest.spec().get("input_identity", {}).get("prices"):
    raise ValueError("the holdout backtest lacks canonical price identity")

_holdout_fold = holdout_training.spec()["computation"]["cv"]["folds"][-1]
holdout_identity = pl.DataFrame(
    {
        "field": [
            "holdout training",
            "holdout prediction",
            "holdout backtest",
            "holdout train window",
            "holdout evaluation window",
        ],
        "value": [
            holdout_training.hash,
            holdout_prediction.hash,
            holdout_backtest.hash,
            f"{_holdout_fold['train_start']} to {_holdout_fold['train_end']}",
            f"{_holdout_fold['val_start']} to {_holdout_fold['val_end']}",
        ],
    }
)
holdout_identity

# %% [markdown]
# <a id="validation-and-holdout-evidence"></a>
#
# ## 验证期和留出期的表现证据
#
# 按入选运行的精确标识显示点估计与区间。统计比较使用已登记的配对证据。留出期可以推翻验证期看似支持的结论，但不会触发退回备选配置或重新选模。

# %% tags=["results"]
required_metrics = {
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
for period, result in (("validation", selected_validation), ("holdout", holdout_backtest)):
    metrics = _metric_row(result)
    if any(
        metrics.get(name) is None or not np.isfinite(metrics[name]) for name in required_metrics
    ):
        raise ValueError(f"{period} result lacks finite performance evidence")
    performance_rows.append(
        {
            "period": period,
            "backtest_hash": result.hash,
            **{name: metrics[name] for name in required_metrics},
        }
    )
selected_performance = pl.DataFrame(performance_rows)
selected_performance

# %% tags=["results"]
# 显示文字：入选外汇策略在验证窗口与留出窗口的夏普比率
performance_figure = px.bar(
    selected_performance,
    x="period",
    y="sharpe",
    error_y=selected_performance.get_column("sharpe_ci95_hi")
    - selected_performance.get_column("sharpe"),
    error_y_minus=selected_performance.get_column("sharpe")
    - selected_performance.get_column("sharpe_ci95_lo"),
    title="Selected FX strategy Sharpe in validation and holdout windows",
    labels={"period": "Window", "sharpe": "Sharpe"},
)
performance_figure.add_hline(y=0, line_dash="dot", line_color=COLORS["recede"])
performance_figure.show()

# %% [markdown]
# <a id="register-the-cohort-and-paired-evidence-this-section-reads"></a>
#
# ### 登记本节读取的组别与配对证据
#
# 自助法比较和基于有效秩的组别统计量直接在这里计算，不预设它们已经存在。读取这些结果的笔记本也负责生成它们，无需先到其他地方填充数据。
#
# 显式传入选中配置，不让填充函数自行决定。若把选择权交给它，它会按登记表的原始夏普排序，成为 `resolve_solvent_carrier` 和成本扫描旁边的第二个选择器。原始排名无法识别已经退役的批次，因而会对已被取代的 conformal-v2 回测配对，描述一个本案例不再报告的配置。

# %% tags=["results"]
_periods_per_year = int(
    yaml.safe_load((get_case_study_dir(CASE_STUDY_ID) / "config" / "setup.yaml").read_text())[
        "evaluation"
    ]["periods_per_year"]
)
# 对于领先者持仓恒定的每个组别，组别统计会按指标发出警告，因为折减夏普需要收益方差与相关矩阵，而这两者在此无法定义。这里只收集警告，不直接打印：每条都带有触发警告模块在本机的绝对路径，不应写进提交的笔记本。对读者有意义的是发生多少次，所以报告计数。
with warnings.catch_warnings(record=True) as _cohort_warnings:
    warnings.simplefilter("always")
    _cohort_counts = compute_and_register(CASE_STUDY_ID, prediction_hashes=ADMITTED_PREDICTIONS)
_undefined = Counter(str(entry.message).split(" for ")[0] for entry in _cohort_warnings)
# 上面对组别的调用将范围限定为 `ADMITTED_PREDICTIONS`，本调用则从全部已登记预测集中选择配对。这个范围是显式声明的；是否进一步缩小，属于另一个决定。
_paired_rows = populate_paired_metrics(
    CASE_STUDY_ID,
    periods_per_year=_periods_per_year,
    carrier=resolve_canonical_rank1_lineage(CASE_STUDY_ID, admitted=ADMITTED),
    replace_all=True,
    prediction_hashes=ENTIRE_REGISTRY,
)
# 显示文字：cohort_metrics：`{sum((_cohort_counts[k] for k in ('family', 'stagelabel', 'label')))}` 行；backtest_paired_metrics：`{sum((1 for row in _paired_rows if 'skip' not in row))}` 对
print(
    f"cohort_metrics: {sum(_cohort_counts[k] for k in ('family', 'stagelabel', 'label'))} rows; "
    f"backtest_paired_metrics: {sum(1 for row in _paired_rows if 'skip' not in row)} pairs"
)
for _metric, _count in sorted(_undefined.items()):
    # 显示文字：持仓恒定的组别上未定义：`{_metric}`，发生 `{_count}` 次
    print(f"  undefined on a constant-position cohort: {_metric} x{_count}")

# %% tags=["results"]
holdout_pairs = load_paired_metrics(
    CASE_STUDY_ID,
    challenger_hash=holdout_backtest.hash,
    case_dir=study.root,
)
validation_pairs = load_paired_metrics(
    CASE_STUDY_ID,
    challenger_hash=selected_validation.hash,
    case_dir=study.root,
)
if holdout_pairs.is_empty() or validation_pairs.is_empty():
    raise ValueError("required paired validation or holdout evidence is missing")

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
            **{name: values[name] for name in paired_required},
        }
    )
paired_evidence = pl.DataFrame(paired_rows)
paired_evidence

# %% [markdown]
# <a id="return-and-drawdown-paths"></a>
#
# ## 收益与回撤轨迹
#
# 每个窗口都从初始财富出发，按其自身的日收益复利累积。图上各自绘制时间并不连续的验证期与留出期。

# %% tags=["results"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for period, result in (("validation", selected_validation), ("holdout", holdout_backtest)):
    paths = [path for path in result.artifacts() if path.name == "daily_returns.parquet"]
    if len(paths) != 1:
        raise ValueError(f"{result.hash} must have one daily return artifact")
    returns = pl.read_parquet(paths[0]).select("timestamp", "daily_return").sort("timestamp")
    if returns.get_column("timestamp").n_unique() != returns.height:
        raise ValueError(f"{result.hash} repeats a return timestamp")
    values = returns.get_column("daily_return").to_numpy()
    wealth = np.cumprod(1.0 + values)
    drawdown = wealth / np.maximum.accumulate(wealth) - 1.0
    dates = returns.get_column("timestamp").to_list()
    axes[0].plot(dates, wealth, label=period)
    axes[1].plot(dates, drawdown, label=period)

# 显示文字：各评估窗口内的财富变化
axes[0].set_title("Wealth within each evaluation window")
# 显示文字：初始财富 1.0 的增长
axes[0].set_ylabel("Growth of 1.0")
# 显示文字：各评估窗口内的回撤
axes[1].set_title("Drawdown within each evaluation window")
# 显示文字：回撤
axes[1].set_ylabel("Drawdown")
for axis in axes:
    # 显示文字：日期
    axis.set_xlabel("Date")
    axis.legend(frameon=False)
# 这里不调用 `tight_layout`：matplotlibrc 已设置 `figure.constrained_layout.use`，图形已有布局引擎，再请求第二个引擎会触发警告。警告携带内核临时模块的本机路径，它会进入提交的笔记本，导致输出清洁检查失败。
fig.show()

# %% [markdown]
# <a id="result-interpretation"></a>
#
# ## 解读结果
#
# 下列陈述根据登记指标生成。若区间完全位于零的上方或下方，就据实报告；若区间跨零，不会据此声称结果为正或为负。

# %% tags=["results"]


def _interval_read(name: str, point: float, lower: float, upper: float) -> str:
    if lower > 0:
        status = "its interval is above zero"
    elif upper < 0:
        status = "its interval is below zero"
    else:
        status = "its interval includes zero"
    return f"{name}: {point:.3f} [{lower:.3f}, {upper:.3f}]; {status}."


validation_row = selected_performance.filter(pl.col("period") == "validation").row(0, named=True)
holdout_row = selected_performance.filter(pl.col("period") == "holdout").row(0, named=True)
decay_row = paired_evidence.filter(pl.col("comparison") == "holdout minus validation").row(
    0, named=True
)

interpretation = pl.DataFrame(
    {
        "evidence": ["validation", "holdout", "holdout change"],
        "reading": [
            _interval_read(
                "Validation Sharpe",
                validation_row["sharpe"],
                validation_row["sharpe_ci95_lo"],
                validation_row["sharpe_ci95_hi"],
            ),
            _interval_read(
                "Holdout Sharpe",
                holdout_row["sharpe"],
                holdout_row["sharpe_ci95_lo"],
                holdout_row["sharpe_ci95_hi"],
            ),
            _interval_read(
                "Holdout minus validation Sharpe",
                decay_row["sharpe_diff"],
                decay_row["sharpe_diff_ci95_lo"],
                decay_row["sharpe_diff_ci95_hi"],
            ),
        ],
    }
)
interpretation

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - 不可变候选集决定精确的入选配置；留出运行链由该选择推导，而非作为独立记录与其并排登记。
# - 成本与风险的受控对照每次仅改变一个策略字段。
# - 留出结果不能导致改选，因为选择已在上游完成并冻结。
# - 所有针对具体结果的解读都来自本笔记本解析出的登记文件。因此重新运行要么给出相同数字，要么报告失败。
