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
# <a id="holdout-backtest---fx-pairs"></a>
#
# # 留出期回测：外汇货币对
#
# 本笔记本使用入选配置自身的回测规格，对 `17_holdout_predictions` 登记的留出预测执行回测。信号、资产配置、风险控制、再平衡规则、成本和账户配置都沿用入选配置的登记规格。改变的是规格指向的输入：预测集，以及价格数据框的标识。后者应指向本次运行实际读取的留出价格表。
#
# 把回测与重新拟合分开，才能诊断留出期问题。两者曾在同一事务里执行：一旦回测失败，模型部分的结果也随之丢失；若想调查问题，就要重训，而重训恰好被原来的事务规则禁止。
#
# **学习目标**
#
# - 使用新的预测集重放一份已登记的策略规格。
# - 区分复现某项策略与重新选择一项策略。
# - 读取留出结果，同时避免它反过来影响任何上游决定。
#
# **书中位置**：第 16–20 章
#
# **先修条件**：`17_holdout_predictions`。

# %%
# 中文说明
# 使用入选配置已登记的策略，对相应留出预测执行回测。
"""Run the selected configuration's registered strategy against its holdout predictions."""

import json
import sqlite3

import polars as pl

from case_studies.research import open_study
from case_studies.research.comparison import CandidateSet
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.research.strategy import strategy_warmup_periods
from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.backtest_loaders import get_backtest_config, load_backtest_prices_for
from case_studies.utils.backtest_presets import ensure_backtest_spec
from case_studies.utils.backtest_runner import resolved_allow_short_selling, run_backtest
from case_studies.utils.conformal import (
    compute_holdout_conformal_widths,
    ensure_conformal_calibration_identity,
    holdout_conformal_embargo_steps,
)
from case_studies.utils.registry import (
    backtest_run_status,
    load_backtest_metrics,
    read_predictions,
)
from case_studies.utils.registry.specs import training_hash_from_spec
from case_studies.utils.strategy_analysis import resolve_solvent_carrier
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
CASE_STUDY_ID = "fx_pairs"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
CANDIDATE_SET_NAME = "fx_pairs:holdout-candidates"

# %% [markdown]
# <a id="resolve-the-same-configuration-and-require-its-holdout-predictions"></a>
#
# ## 重新确定同一配置，并检查其留出预测是否存在
#
# 这里重新查询选中配置，不从上一本笔记本接收结果。解析本身只是查询已登记的验证回测，自然会返回同一配置。如果通过文件或参数转交，两个笔记本即使各自操作无误，仍可能因为传递环节出现分歧。
#
# 重新拟合是否已经运行，无法由本笔记本自行推断。若尚未运行，将明确指出缺少哪个结果，不会只报告空查询。

# %% tags=["results"]
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)

# 使用 `17_holdout_predictions` 所用的同一冻结集合，并按同样的方式传入解析过程，而非事后核对答案。本笔记本自行重新解析，没有继承先前的结果，因此限定候选范围才能确保二者按设计得到同一答案。
holdout_candidates = CandidateSet.one(study, name=CANDIDATE_SET_NAME)
carrier = resolve_solvent_carrier(CASE_STUDY_ID, admitted=frozenset(holdout_candidates.members))
LABEL = str(carrier["label"])

validation_prediction = study.results.open(carrier["val_prediction_hash"])
validation_record = validation_prediction.registry_record()

# 这里先**推导**留出训练标识，再据此精确查询留出预测。不能仅按选中配置的模型族、配置名和标签来匹配，因为这三个名称无法唯一确定训练规格。早先使用其他折、特征或交叉验证划分方式的重训也可能同名，若恰好只有这一条记录，就会被悄然选中。按 `17` 的方法推导规格、计算哈希，才能确保这里只接受 `17` 会生成的那次运行。
observation_timeline = (
    pl.read_parquet(study.root / "labels" / f"{LABEL}.parquet")
    .get_column("timestamp")
    .unique()
    .sort()
    .to_list()
)
holdout_training_spec = build_holdout_training_spec(
    study,
    study.results.open(carrier["training_hash"]).spec(),
    timeline=observation_timeline,
    case_study=CASE_STUDY_ID,
)
EXPECTED_TRAINING_HASH = training_hash_from_spec(holdout_training_spec)

with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as _conn:
    _rows = _conn.execute(
        """
        SELECT prediction_hash
        FROM prediction_sets
        WHERE split = 'holdout'
          AND training_hash = ?
          AND checkpoint_kind IS ?
          AND checkpoint_value IS ?
        ORDER BY prediction_hash
        """,
        (
            EXPECTED_TRAINING_HASH,
            validation_record["checkpoint_kind"],
            validation_record["checkpoint_value"],
        ),
    ).fetchall()

if not _rows:
    raise RuntimeError(
        f"no holdout prediction set is registered for training run {EXPECTED_TRAINING_HASH} "
        f"at checkpoint {validation_record['checkpoint_kind']}="
        f"{validation_record['checkpoint_value']}; run 17_holdout_predictions first"
    )
if len(_rows) > 1:
    raise RuntimeError(
        f"training run {EXPECTED_TRAINING_HASH} registered {len(_rows)} holdout prediction sets "
        f"at one checkpoint: {sorted(row[0] for row in _rows)}. One checkpoint has one "
        "prediction generation; delete the superseded one rather than choosing between them here."
    )
HOLDOUT_PREDICTION_HASH = _rows[0][0]

pl.DataFrame(
    {
        "field": [
            "selected backtest",
            "selected stage",
            "family",
            "configuration",
            "label",
            "validation prediction",
            "holdout prediction",
        ],
        "value": [
            str(carrier["val_backtest_hash"]),
            str(carrier["val_stage"]),
            str(carrier["family"]),
            str(carrier["config_name"]),
            LABEL,
            str(carrier["val_prediction_hash"]),
            HOLDOUT_PREDICTION_HASH,
        ],
    }
)

# %% [markdown]
# <a id="run-the-selected-configuration-on-the-holdout"></a>
#
# ## 在留出期上运行入选配置
#
# 复用已登记的入选配置规格，仅将预测集改指留出预测，并更新章节标签。其他字段不根据本笔记本的默认值重建，因为只有在两次运行的差别限于覆盖区间时，留出结果才能与验证结果比较。
#
# 加载价格表时采用策略自身声明的预热期，从规格读取长度。正因如此，`run_backtest` 不会裁掉下界前的数据：它把本配置使用的 `mvo_ledoit_wolf` 列为需要调用者加载前置数据的滚动估计器之一。运行后再将收益表裁到评估窗口，从而扩大配置器可见的信息范围，而不会延长测量区间。
#
# 对这一配置，预热数据并未改变结果：有无 63 个前置观测，留出收益序列都逐位相同，所以下面的结果不依赖它。仍然加载预热数据，是因为规格明确要求。忽略已声明的预热即使得到正确答案，也只是侥幸。

# %% tags=["results"]
carrier_spec = json.loads(carrier["spec_json"])
WARMUP_PERIODS = strategy_warmup_periods(carrier_spec)
prices = load_backtest_prices_for(
    CASE_STUDY_ID, LABEL, split="holdout", warmup_periods=WARMUP_PERIODS
)
predictions = read_predictions(CASE_STUDY_ID, HOLDOUT_PREDICTION_HASH)
# 显示文字：价格：`{len(prices):,}` 行，`{prices['symbol'].n_unique()}` 个货币对
print(f"Prices: {len(prices):,} rows, {prices['symbol'].n_unique()} pairs")
# 显示文字：预热：留出期开始前 `{WARMUP_PERIODS}` 个观测
print(f"  warmup: {WARMUP_PERIODS} observation(s) before the holdout opens")
# 显示文字：预测：`{predictions.height:,}` 行，`{predictions['timestamp'].n_unique()}` 个交易日
print(f"Predictions: {predictions.height:,} rows, {predictions['timestamp'].n_unique()} sessions")

spec = ensure_backtest_spec(
    CASE_STUDY_ID,
    bt_config,
    carrier_spec,
    prices=prices,
    prediction_hash=HOLDOUT_PREDICTION_HASH,
    initial_cash=bt_config.initial_cash,
)
spec["chapter"] = "ch20"
# 如果传入的规格已经规范化，`ensure_backtest_spec` 只替换预测哈希，其余原样返回。这样入选配置的 `input_identity.prices` 会被带到留出运行中，登记来源就会把一个从未读取验证价格表的运行错误地指向该表。这里的摘要值根据本笔记本实际传给引擎的价格表计算。
spec.setdefault("input_identity", {})["prices"] = value_digest(prices)

# 当前外汇配置按 `mvo_ledoit_wolf` 分配仓位，因此这项检查此时不会触发。保留它是因为以后可能选中其他配置。`conformal_weighted` 配置根据由验证残差校准的区间宽度确定仓位；若留出预测旁没有这些宽度，运行器就会从留出期自身的结果生成它们，相当于让留出期用已知结局决定自己的仓位大小。
allocation = spec.get("strategy", {}).get("allocation", {})
NEEDS_CALIBRATION = allocation.get("method") == "conformal_weighted"
if NEEDS_CALIBRATION:
    embargo_steps = holdout_conformal_embargo_steps(CASE_STUDY_ID, LABEL)
    spec = ensure_conformal_calibration_identity(spec, holdout_embargo_steps=embargo_steps)

# 检查针对回测哈希，因为它按设计包含所有会改变结果的输入。如果逐字段检查，就必须确保一个也没漏。这项检查在任何运行之前完成，因此会先确定已登记什么，再对留出期进行评估。
spec["backtest_config"]["account"]["allow_short_selling"] = resolved_allow_short_selling(spec, None)
prospective_hash = backtest_run_status(CASE_STUDY_ID, HOLDOUT_PREDICTION_HASH, spec).backtest_hash
with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as _conn:
    _registered = {
        row[0]
        for row in _conn.execute(
            "SELECT backtest_hash FROM backtest_runs WHERE prediction_hash = ?",
            (HOLDOUT_PREDICTION_HASH,),
        ).fetchall()
    }
_superseded = sorted(_registered - {prospective_hash})
if _superseded:
    raise RuntimeError(
        "the holdout window already carries a backtest of a different configuration: "
        + ", ".join(_superseded)
        + f". This run would register {prospective_hash} and has not run. Delete the earlier "
        "one rather than leaving the window carrying two answers."
    )

if NEEDS_CALIBRATION:
    widths = compute_holdout_conformal_widths(
        CASE_STUDY_ID,
        carrier["val_prediction_hash"],
        HOLDOUT_PREDICTION_HASH,
        alpha=float(allocation.get("alpha", 0.2)),
        min_calibration_n=int(allocation["min_calibration_n"]),
        embargo_steps=embargo_steps,
        write=True,
    )
    # 显示文字：保形区间宽度：`{widths.height:,}` 行，隔离 `{embargo_steps}` 个观测
    print(f"Conformal widths: {widths.height:,} rows, embargo {embargo_steps} observation(s)")

result = run_backtest(
    CASE_STUDY_ID,
    HOLDOUT_PREDICTION_HASH,
    spec,
    prices=prices,
    predictions=predictions,
    label=LABEL,
    register=True,
    initial_cash=bt_config.initial_cash,
    calendar=bt_config.calendar,
)
if result.backtest_hash != prospective_hash:
    raise RuntimeError(
        f"the guard predicted {prospective_hash} and the runner registered "
        f"{result.backtest_hash}; a guard that has stopped predicting the hash lets "
        "everything through while looking correct"
    )
# 显示文字：留出期回测：`{result.backtest_hash}`
print(f"Holdout backtest: {result.backtest_hash}")

# %% [markdown]
# <a id="validation-and-holdout-side-by-side"></a>
#
# ## 并排查看验证期与留出期
#
# 这里只打印两行结果，暂不解读。差异是否构成证据由 `19_strategy_analysis` 研究，回答它需要候选分布与区间证据。只负责生成一项结果的本笔记本无需处理这两类材料。

# %% tags=["results"]
REPORTED = ("sharpe", "cagr", "volatility", "max_drawdown")


def _metrics(backtest_hash: str, split: str) -> dict[str, object]:
    metrics = load_backtest_metrics(CASE_STUDY_ID, backtest_hash=backtest_hash, case_dir=study.root)
    if metrics.height != 1:
        raise ValueError(f"backtest {backtest_hash} has {metrics.height} metric rows")
    row = metrics.row(0, named=True)
    return {
        "split": split,
        "backtest_hash": backtest_hash,
        **{name: row.get(name) for name in REPORTED},
    }


pl.DataFrame(
    [
        _metrics(str(carrier["val_backtest_hash"]), "validation"),
        _metrics(result.backtest_hash, "holdout"),
    ]
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - 这里运行的是入选配置已经登记的规格，没有用本笔记本的默认值重建策略。
# - 留出预测集按此处推导出的训练标识匹配；多个训练规格可能共享模型族与配置名，仅比较这些名称不足以区分。
# - 价格表含有策略声明的预热期。实测表明它不影响本配置的结果。
# - 此处不会改变选择结果。选择已在验证期作出并登记。
