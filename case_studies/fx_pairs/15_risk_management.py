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
# <a id="position-risk-controls---fx-pairs"></a>
#
# # 仓位风险控制：外汇货币对
#
# 前两个阶段决定持有什么、持有多少。仓位风险规则决定什么时候停止持有。这也是第一个由持有期内部价格路径决定效果的阶段。若一个仓位期末亏损百分之四，另一个仓位曾下探百分之九、随后回升到同样亏损百分之四，先前的阶段都无法区分它们，而止损规则可以。
#
# 在这里比较的规则已在 `config/setup.yaml` 声明：四种固定止损水平和五种跟踪止损。本外汇案例没有组合层面的控制，例如没有对整个组合施加回撤上限或每日亏损限额。因此本阶段逐仓位治理，对全部仓位合计后的风险没有另设限制。
#
# 本笔记本从等权和资产配置两个总体中为每个标签选出一个验证策略，然后只改变预先声明的仓位风险规则。排除成本敏感性结果有明确的统计理由：一次成本扫描会在多种假设下给同一策略重新计价；若这些行也参与排名，就可能选中在最宽松成本模型下测量的策略。比较看似揭示策略间的差距，实际揭示的却是成本假设间的差距。
#
# **学习目标**
#
# - 从固定的验证候选组中选取一个父策略。
# - 在保留上游标识的前提下比较已声明的仓位控制规则。
# - 在最终选择策略之前，冻结完整的风险总体。
# - 理解为什么报告改善幅度时，也要给出一共尝试了多少种变体。
#
# **书中位置**：第 19 章
#
# **先修条件**：`14_portfolio_management`。

# %%
# 中文说明
# 对每个标签运行已声明的外汇仓位风险控制。
"""Run the declared FX position-risk controls for each label."""

from copy import deepcopy
from typing import Any

import polars as pl
import yaml

from case_studies.research import (
    BacktestResult,
    CandidateSet,
    OfficialPopulation,
    Result,
    candidate_set_supersedes,
    open_study,
    plan_backtests,
    population_supersedes,
    research_name,
    reuse_disclosure,
    run_backtests,
    superseded_members,
)
from case_studies.utils.backtest_presets import EngineBacktestConfig
from case_studies.utils.strategy_analysis import selectable_validation_candidates
from case_studies.utils.sweep_config import (
    get_portfolio_risk_controls,
    get_position_risk_controls,
    get_top_n_predictions,
)
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds

# %% tags=["parameters"]
CASE_STUDY_ID = "fx_pairs"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
LABEL = ""
SPLIT = "validation"
TOP_K = 0
TOP_N_PREDICTIONS = None
MAX_RISK_VARIANTS = 0
# 指定每个标签的风险叠加网格要用于多少个父策略。`None` 读取 `backtest.sweep.top_n_predictions.risk_overlay`，各案例都声明为 1。如此收窄有意为之：风险叠加是在同一批验证折上进行第二次搜索，书中要问的是某项控制能否改善此前筛选流程已选定的配置。在 2026-09-20 以前，这个 1 是在下方写死的 `min(eligible, ...)`，没有从声明中读取，因此其他四个案例可以采用不同宽度，本案例却不能。扩大范围会改变这里发布的每个名称下的成员表，所以不论缩小还是扩大都需要 `POPULATION_NAME`，下文将用断言检查。
TOP_N_COMBOS = None
SEED = 42
RUN_SWEEP = True
FORCE_REBACKTEST = False
POPULATION_NAME = ""
# `POPULATION_NAME` 限定本笔记本*写出*结果的范围。它读取的等权基准由 `13_backtest` 写入，使用正式名称；如在查询输入时沿用输出的范围，就会查找从未有任何运行写过的总体，并报“在 0 份快照中解析出 0 个当前标识”。空字符串表示读取正式基准，而输出仍局限在指定范围内，这正是部分重跑所需要的。None 表示“与输出相同的范围”。`14_portfolio_management` 在 #1109 中增加了同一参数，此处是对应实现。
BASELINE_POPULATION_NAME: str | None = None
# 写下 `df20d72ab319` 时，它是 `fx_pairs:risk-overlay-backtests` 的最新版本，而 `create` 只接受最新版本。因此这个字面值只在本笔记本下一次发布前有效。`"live"` 指向来源链，由运行时查询该链的当前版本。
SUPERSEDES_RISK_BACKTESTS: str = "live"
# 与总体一样，同名候选集不可变，因此上游重建时必须说明新批次替代了哪个集合。使用完整集合名作键，因为拒绝写入的消息会输出这个名称，读者自然会将它复制回参数中，这种用法应当可行。先通过 `candidate_set_supersedes` 解析，再交给 `create`，是因为读者刚克隆的仓库没有需要替代的旧批次，而 `create` 会拒绝一个声称要替代旧版的首版。
#
# `"live"` 指定来源链，不锁定某个批次，因此不会再次过期。它替代的四个哈希中有三个早已失效：三个 `pre-risk-strategies` 集合在 2026-09-09 已更新（`d966caa61faf` → `669d50f0f525`、`fde7af05fff6` → `93b56a9dfb42`、`ff269dc95622` → `f70630285818`），旧值指向的版本都已被其后继替代。下一次更改成员时，就会在拟合后的冻结步骤遭到拒绝。`bf21ae4c9070` 当时仍是 `fx_pairs:holdout-candidates` 的最新版本，但在下次发布后同样会失效。见 `case_studies.research.population.SUPERSEDES_LIVE`。
SUPERSEDES_CANDIDATE_SETS: dict[str, str] = {
    "fx_pairs:fwd_ret_1d:pre-risk-strategies": "live",
    "fx_pairs:fwd_ret_5d:pre-risk-strategies": "live",
    "fx_pairs:fwd_ret_21d:pre-risk-strategies": "live",
    "fx_pairs:holdout-candidates": "live",
}

# %% [markdown]
# <a id="select-the-parent-strategy"></a>
#
# ## 选择父策略
#
# 正式运行使用与成本笔记本相同的信号加配置候选组。预览模式则从缩减后的预测目录中按确定性规则查出一项配置结果。
#
# 每个标签选择一个父策略，依据是冻结的风险控制之前的候选组中，谁的验证回测夏普比率最高。刻意与成本笔记本共享候选组，是因为两个阶段由同一策略分支而来，结果可以作为同一父策略的同源变体对读。如果各阶段各选自己的父策略，同一标签的成本结果与风险结果就可能描述两项不同策略，彼此比较也就没有意义。
#
# 候选组先封存，再排名，“最好”才指一个固定集合中的最好。若选后还允许新增成员，未来某次运行便有可能事后改变本笔记本所选的策略，却没有留下选择曾改变的记录。
#
# 下方的 `identity_status == "current"` 过滤条件有与 `13_backtest` 记录的问题相同的陷阱：它只说明该行写入时的模式版本，无法说明生成者是否仍发布这行结果。重训后，被替代的批次还在登记表中，状态仍为完整且当前有效。仅靠该过滤条件会让已退役预测集进入候选组，而且不会有任何错误，因为退役预测也能产出计算正确的回测。`superseded_members` 会查看真正记录退役信息的来源链。

# %% tags=["results"]
set_global_seeds(SEED)
universe_symbols = yaml.safe_load(
    (get_case_study_dir(CASE_STUDY_ID) / "config" / "setup.yaml").read_text()
)["universe"]["symbols"]
n_assets = len(universe_symbols)
if SPLIT != "validation":
    raise ValueError("risk comparison uses validation backtests")
if FORCE_REBACKTEST:
    raise ValueError("identical complete backtests are reused by identity")
if not RUN_SWEEP:
    raise ValueError("set RUN_SWEEP=True to execute the visible risk request")

study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
# 执行层级决定本次运行读写注册表中的哪个命名空间，
# 缩减参数只决定运行覆盖该命名空间的多大范围。此前根据缩减参数推断执行层级，
# 混淆了这两者，导致所有缩小范围的运行都会查找预览预测。
# 因此，当运行范围缩小而上游采用正式执行层级时（测试套件检验的正是这种情况），
# 就一行记录也查不到。
include_preview = EXECUTION_TIER == "preview"


def _resolve_baseline_scope(output_scope: str, input_scope: str | None) -> str:
    return output_scope if input_scope is None else input_scope


baseline_population_name = _resolve_baseline_scope(POPULATION_NAME, BASELINE_POPULATION_NAME)

# 执行层级决定命名空间，所以正式运行也可以合法缩小覆盖范围。但缩小后的运行声明的成员名单不同于完整正式总体，而且总体一经写入便不可变。此类运行必须使用自己的名称发布，不能把风险叠加扫描的局部快照登记在正式名称下。
if (
    (
        TOP_K
        or TOP_N_PREDICTIONS is not None
        or MAX_RISK_VARIANTS
        or LABEL
        or TOP_N_COMBOS is not None
    )
    and not include_preview
    and not POPULATION_NAME
):
    raise ValueError(
        "this run does not sweep the declared risk overlay population, so it cannot publish "
        "the canonical one; pass POPULATION_NAME to give it its own"
    )
if TOP_N_COMBOS is None:
    TOP_N_COMBOS = get_top_n_predictions(CASE_STUDY_ID, "risk_overlay")
if TOP_N_COMBOS < 1:
    raise ValueError("the risk overlay needs at least one parent per label")
catalog = study.predictions.table(include_preview=include_preview).filter(
    (pl.col("identity_status") == "current")
    & (pl.col("split") == SPLIT)
    & pl.col("complete")
    & (pl.col("execution_tier") == ("preview" if include_preview else "canonical"))
)
# `identity_status` 是该行写入时所用的模式版本，不能说明生产者当前发布哪个批次。重新拟合的模型笔记本会让旧批次继续保留在登记表内，状态仍为完整且当前有效。只靠这一过滤条件，就会让已退役预测集进入扫描。`superseded_members` 改查来源链，参见同样在冻结基准总体前剔除这些预测的 `13_backtest`。`SUPERSEDES_RISK_BACKTESTS` 是标记值 `"live"`，指明本次发布使用的来源链，`population_supersedes` 会在写入时解析当前有效批次。在该名称拥有首个批次之前，查不到任何值，读者全新克隆仓库时也是如此。此后，若上游重训改变了总体成员名单，登记表将拒绝未提供最新版本的写入。理由统一见 `13_backtest`。
retired = superseded_members(study, member_kind="prediction")
if retired:
    catalog = catalog.filter(~pl.col("prediction_hash").is_in(list(retired)))
if LABEL:
    catalog = catalog.filter(pl.col("label") == LABEL)
if TOP_N_PREDICTIONS is not None:
    catalog = catalog.sort("label", "family", "config_name", "checkpoint_value").head(
        TOP_N_PREDICTIONS
    )
if catalog.is_empty():
    raise RuntimeError("risk comparison resolved no complete prediction rows")


def _open_backtests(population: OfficialPopulation) -> list[BacktestResult]:
    population.require_complete()
    opened = [Result.open(study, value) for value in population.members]
    if any(not isinstance(result, BacktestResult) for result in opened):
        raise TypeError(f"population {population.name!r} contains a non-backtest result")
    return [result for result in opened if isinstance(result, BacktestResult)]


def _label(result: BacktestResult) -> str:
    return str(result.lineage()["training_spec"]["label"])


def _registered_preview_allocations() -> pl.DataFrame:
    # 中文说明
    # 上游预览已登记的配置回测。
    #
    # 同一判断条件只读取一次。若分两次表达，一次决定覆盖哪些标签、一次挑选标签内领先者，就必须永远保持两份条件一致。一旦只收紧其一，另一份可能接纳一个其回测随后会被拒绝的标签，恰好触发这里要防止的“没有已登记的预览配置回测”错误。
    """The allocation backtests an upstream preview registered.

    One predicate, read once. Stating it twice - once to decide which labels are covered
    and once to pick a label's leader - makes the two required to agree forever: tighten
    one and the other admits a label whose backtests it then rejects, which is exactly the
    "no preview allocation backtests are registered" failure this exists to prevent.
    """
    return study.backtests.table(include_preview=True).filter(
        (pl.col("stage") == "allocation")
        & (pl.col("execution_tier") == "preview")
        & (pl.col("identity_status") == "current")
        & pl.col("complete")
    )


def _preview_leader(rows: pl.DataFrame, registered_allocations: pl.DataFrame) -> BacktestResult:
    # 中文说明
    # 从 14 登记的结果中读取该标签的一项配置回测。
    #
    # 重新构造标识等于按本笔记本的默认值再次决定上游的两项选择：它的 `top_k` 以及哪个配置器排在第一位。预览会对各笔记本独立缩减，所以这些只是对另一次运行的参数猜测。猜错时会去寻找从未写入过的哈希，反而无法明确报告参数不一致。
    """One allocation backtest for this label, read from what 14 registered.

    Rebuilding the identity restated two of the upstream run's choices - its `top_k` and
    which allocator came first - from this notebook's own defaults. A preview reduces
    each notebook independently, so those are guesses about another run's parameters,
    and a guess that is wrong looks for a hash nothing wrote instead of reporting the
    disagreement.
    """
    registered = registered_allocations.filter(
        pl.col("prediction_hash").is_in(rows.get_column("prediction_hash").implode())
    )
    if registered.is_empty():
        raise RuntimeError(
            "no preview allocation backtests are registered for this prediction "
            "catalog; run 14_portfolio_management at the same reduction first"
        )
    row = registered.sort("family", "config_name", "checkpoint_value", "backtest_hash").row(
        0, named=True
    )
    result = Result.open(study, row["backtest_hash"], include_preview=True)
    if not isinstance(result, BacktestResult) or not result.complete:
        raise RuntimeError("the deterministic preview allocation result is not complete")
    return result


selected_by_label: dict[str, list[BacktestResult]] = {}
candidate_sets: dict[str, CandidateSet] = {}
if include_preview:
    # 标签来自上游预览实际登记的记录，与下方正式分支遵循同一规则。枚举本笔记本自己的目录，就可能要求 _preview_leader 为 14_portfolio_management 已配置为不分配资产的标签查询结果，逐个报出“没有已登记的预览配置回测”，把按要求进行的缩减误当作上游缺失。
    registered_allocations = _registered_preview_allocations()
    covered = catalog.filter(
        pl.col("prediction_hash").is_in(
            registered_allocations.get_column("prediction_hash").implode()
        )
    )
    if covered.is_empty():
        raise RuntimeError(
            "no preview allocation backtests cover this prediction catalog; "
            "run 14_portfolio_management at the same reduction first"
        )
    for label in sorted(covered.get_column("label").unique()):
        selected_by_label[label] = [
            _preview_leader(covered.filter(pl.col("label") == label), registered_allocations)
        ]
else:
    baselines = _open_backtests(
        OfficialPopulation.one(
            study,
            name=research_name(
                CASE_STUDY_ID, "equal-weight-baselines", scope=baseline_population_name
            ),
        )
    )
    allocations = _open_backtests(
        OfficialPopulation.one(
            study,
            name=research_name(CASE_STUDY_ID, "allocation-backtests", scope=POPULATION_NAME),
        )
    )
    # 标签取自本次解析到的上游总体。缩减后的上游覆盖标签少于本笔记本目录所列；若在本地重建名单，就只能凭约定复制上游的缩减方式。未限定范围时运行会发布正式名称，两个集合必须一致。
    upstream = [*baselines, *allocations]
    upstream_labels = sorted({_label(result) for result in upstream})
    if not upstream_labels:
        raise RuntimeError("the upstream populations carry no labels")
    if not POPULATION_NAME and upstream_labels != sorted(catalog.get_column("label").unique()):
        raise RuntimeError(
            "the canonical upstream populations do not cover every label in the catalog: "
            f"upstream {upstream_labels}, "
            f"catalog {sorted(catalog.get_column('label').unique())}"
        )
    # 资格和顺序均来自 `selectable_validation_candidates`，`resolve_solvent_carrier` 用它进行排名。先前在此自行推导二者，曾把风险变体扫描用到案例根本没有发布的策略上。上方读取的是完整总体，却没有对其执行退役预测检查，因此后来已被重训替代的一项预测所对应的回测，仍凭原始夏普胜出。`16_costs` 曾有同样的问题。
    _eligible_order = {
        row["backtest_hash"]: position
        for position, row in enumerate(
            selectable_validation_candidates(CASE_STUDY_ID, labels=[LABEL] if LABEL else None)
        )
    }
    for label in upstream_labels:
        members = [result for result in upstream if _label(result) == label]
        eligible = [result for result in members if result.hash in _eligible_order]
        if not eligible:
            raise RuntimeError(
                f"none of the {len(members)} upstream backtests for {label} is selectable: "
                "every one is retired on the backtest or the prediction side, or belongs to no "
                "population its producer publishes. Re-run the validation stages rather than "
                "sweeping risk controls over a strategy nothing reports."
            )
        _set_name = research_name(
            CASE_STUDY_ID, f"{label}:pre-risk-strategies", scope=POPULATION_NAME
        )
        # 冻结集合记录的是选择步骤实际看到的候选范围，所以其中只包含有资格被选的成员，不是三个总体列出的每一行。
        candidates = CandidateSet.create(
            study,
            name=_set_name,
            members=eligible,
            supersedes=candidate_set_supersedes(
                study, name=_set_name, declared=SUPERSEDES_CANDIDATE_SETS.get(_set_name)
            ),
        )
        candidate_sets[label] = candidates
        leaders = sorted(eligible, key=lambda result: _eligible_order[result.hash])[:TOP_N_COMBOS]
        if not all(isinstance(leader, BacktestResult) for leader in leaders):
            raise TypeError("strategy selection did not return a backtest")
        selected_by_label[label] = leaders

pl.DataFrame(
    [
        {
            "label": label,
            "backtest_hash": result.hash,
            "prediction_hash": result.registry_record()["prediction_hash"],
            "stage": result.registry_record()["stage"],
        }
        for label, results in selected_by_label.items()
        for result in results
    ]
)

# %% [markdown]
# <a id="plan-and-freeze-exact-risk-siblings"></a>
#
# ## 规划和冻结严格匹配的风险变体
#
# 每项仓位规则都在 `config/setup.yaml` 中声明，本案例没有组合层面的控制。标识审计只移除风险区块与章节标签，预测、信号、配置、已设定成本与执行约定均须一致。正式运行在写入首项回测前，先冻结全部预期风险标识。
#
# 审计使每项结果都成为可对照的同源变体。两项回测仅在止损上不同，结果可以相减解释；若止损和成本模型都不同，就无法这样解读，输出中不会有哪个字段主动告诉你属于何种情形。方法是恰好去掉风险区块与章节标签，然后要求其余内容匹配，从而实际验证可比性。
#
# 读结果前要知道止损如何判断。`ml4t.backtest.risk` 中的 `StopLoss` 和 `TrailingStop` 在价格数据包含区间时按行情柱的最低价或最高价触发，没有区间时退回收盘价。因此同一个阈值在不同数据条件下实际上对应不同规则。触发后的成交价格则单独配置：同一次止损若分别按止损价、柱内极值或收盘价成交，结果可能明显不同，而且恰恰在止损本想应对的高波动期，差异更大。因此止损的实测收益部分取决于成交模型，这是声明的假设，而非市场本身的固有性质。

# %% tags=["results"]
position_controls = get_position_risk_controls(CASE_STUDY_ID)
if get_portfolio_risk_controls(CASE_STUDY_ID):
    raise RuntimeError("FX declares position controls only")
if MAX_RISK_VARIANTS:
    position_controls = position_controls[:MAX_RISK_VARIANTS]
if not position_controls:
    raise RuntimeError("the position-risk grid is empty")


def _risk_payload(control: dict[str, Any]) -> dict[str, Any]:
    if control["type"] == "time_exit":
        rule = {"type": control["type"], "bars": int(control["bars"])}
    else:
        rule = {"type": control["type"], "threshold": float(control["threshold"])}
    return {"name": control["name"], "position_rules": [rule]}


def _catalog_row(result: BacktestResult) -> pl.DataFrame:
    prediction_hash = result.registry_record()["prediction_hash"]
    row = catalog.filter(pl.col("prediction_hash") == prediction_hash)
    if row.height != 1:
        raise RuntimeError(f"prediction {prediction_hash} resolved to {row.height} catalog rows")
    return row


def _strategy_arguments(result: BacktestResult) -> dict[str, Any]:
    strategy = result.spec()["strategy"]
    return {
        "signal": deepcopy(strategy["signal"]),
        "allocation": deepcopy(strategy.get("allocation")),
        "execution_mode": strategy.get("rebalance", {}).get("mode"),
    }


def _non_risk_projection(spec: dict[str, Any]) -> dict[str, Any]:
    projected = deepcopy(spec)
    projected.pop("chapter", None)
    projected.pop("_runtime_backtest_config", None)
    projected.get("strategy", {}).pop("risk", None)
    metadata = projected.get("backtest_config", {}).get("metadata")
    if isinstance(metadata, dict):
        metadata.pop("chapter", None)
        # 这是绝对文件路径，`_HASH_EXCLUDED_METADATA` 已因此将它排除在标识哈希之外。在此比较它，会导致笔记本拒绝所有在其他检出目录中生成的同源变体，即使实际配置与父策略一致。
        metadata.pop("preset_path", None)
    # 父配置行由登记时的引擎版本序列化，风险结果则由当前安装的版本序列化。因此 `BacktestConfig` 后来新增的字段可能一侧存在、另一侧缺失，双方实际仍描述同一策略。`ml4t-backtest` 从 0.1.3 到 0.1.6 新增 `account.lock_notional_update_mode` 和 `position_sizing.share_rounding`，把两个原先隐含的默认行为显式写入模式：`NEAREST` 是引擎原本就执行的舍入，`POSITION_LEGS` 则只在采用 `lock_notional` 空头现金策略时才起作用。所有 fx_pairs 父策略的登记都早于新增字段，因此检查会把同一行为的两种写法误报为策略字段有变化。
    #
    # 将两端都通过当前安装的模式反序列化后再序列化，就能用统一的字段体系比较本笔记本构造的策略，而不受登记旧行时所用引擎的影响；未来新增字段也无需逐一点名。`14_portfolio_management.py`、`16_costs.py` 和 `19_strategy_analysis.py` 已这样处理，唯独这里提取比较字段时曾有遗漏。`ensure_backtest_spec` 有意不做往返转换，因为它会对结果计算哈希，未知键一旦被丢弃就会改变标识；这里结果只供比较，随后即丢弃。元数据要合并回序列化后的视图，因为数据类的模式固定，会舍弃无法识别的键。
    config = projected.get("backtest_config", {})
    if EngineBacktestConfig is not None and config:
        original_metadata = dict(metadata) if isinstance(metadata, dict) else {}
        rebuilt = EngineBacktestConfig.from_dict(config).to_dict()
        rebuilt_metadata = dict(rebuilt.get("metadata") or {})
        rebuilt_metadata.update(original_metadata)
        rebuilt["metadata"] = rebuilt_metadata
        projected["backtest_config"] = rebuilt
    return projected


risk_jobs = []
for label, selected_results in selected_by_label.items():
    for selected in selected_results:
        arguments = _strategy_arguments(selected)
        for control in position_controls:
            risk = _risk_payload(control)
            plan = plan_backtests(
                study,
                predictions=_catalog_row(selected),
                signal=arguments["signal"],
                allocation=arguments["allocation"],
                risk=risk,
                chapter="19",
                execution_mode=arguments["execution_mode"],
            )
            if len(plan.members) != 1:
                raise RuntimeError("a risk plan must contain exactly one backtest")
            risk_jobs.append(
                {
                    "label": label,
                    "selected": selected,
                    "arguments": arguments,
                    "risk": risk,
                    "risk_name": control["name"],
                    "backtest_hash": plan.expected_hashes[0],
                }
            )

planned_hashes = [job["backtest_hash"] for job in risk_jobs]
if len(planned_hashes) != len(set(planned_hashes)):
    raise RuntimeError("two planned risk requests collapse to the same identity")

risk_population = None
if not include_preview:
    risks_name = research_name(CASE_STUDY_ID, "risk-overlay-backtests", scope=POPULATION_NAME)
    risk_population = OfficialPopulation.create(
        study,
        name=risks_name,
        member_kind="backtest",
        members=planned_hashes,
        supersedes=population_supersedes(
            study, name=risks_name, declared=SUPERSEDES_RISK_BACKTESTS
        ),
    )
    # 显示文字：已冻结的预期风险总体：`{risk_population.hash}`
    print(f"Frozen expected risk population: {risk_population.hash}")

# %% [markdown]
# <a id="execute-the-frozen-risk-grid-and-validate-what-was-frozen"></a>
#
# ## 执行冻结的风险网格，并核验已冻结的内容
#
# 在写入总体各成员结果的单元中校验总体。首个成员运行前已经写下预期集合，`require_complete` 将这份声明变为正式发布的结果。

# %% tags=["results"]
# 除非分别计数，全部重算与完全复用两种扫描会打印同样的摘要。对于标识已登记且完整的成员，`run_backtests` 会直接返回结果以避免重复运行，重跑因而负担得起。但只看总体成员数，无法知道本次到底做了多少计算。
#
# 运行器知道各成员的结果从何而来，会在 `execution.diagnostics` 中逐项以 `status` 记录为“reused”（已复用）或“completed”（已完成）。改用登记哈希比对会双向出错：已登记但不完整的回测也在哈希集合内，重算后会误报复用；而预览重跑所读的表默认排除预览行，又会把所有复用的成员都报成重新计算。
run_status: list[str] = []
risk_results: list[BacktestResult] = []
risk_rows = []
for job in risk_jobs:
    selected = job["selected"]
    arguments = job["arguments"]
    execution = run_backtests(
        study,
        predictions=_catalog_row(selected),
        signal=arguments["signal"],
        allocation=arguments["allocation"],
        risk=job["risk"],
        chapter="19",
        execution_mode=arguments["execution_mode"],
    )
    if len(execution.results) != 1:
        raise RuntimeError("a risk request must produce exactly one backtest")
    result = execution.results[0]
    if result.hash != job["backtest_hash"]:
        raise RuntimeError("a completed risk identity differs from the frozen plan")
    if _non_risk_projection(result.spec()) != _non_risk_projection(selected.spec()):
        raise RuntimeError("a risk sibling changed a non-risk strategy field")
    if result.registry_record()["stage"] != "risk_overlay" or not result.complete:
        raise RuntimeError("a risk result is incomplete or misclassified")
    risk_results.append(result)
    run_status.extend(entry["status"] for entry in execution.diagnostics)
    risk_rows.append(
        {
            "label": job["label"],
            "risk_name": job["risk_name"],
            "backtest_hash": result.hash,
            "prediction_hash": result.registry_record()["prediction_hash"],
        }
    )

served = run_status.count("reused")
# 显示文字：风险叠加变体：`{reuse_disclosure(len(risk_results) - served, served)}`，总体中共 `{len(risk_results)}` 项
print(
    f"Risk overlays: {reuse_disclosure(len(risk_results) - served, served)}, "
    f"{len(risk_results)} in the population"
)

if not include_preview:
    if risk_population is None:
        raise RuntimeError("the canonical risk population was not frozen before execution")
    risk_population.require_complete()
    # 显示文字：正式风险总体：`{risk_population.hash}`
    print(f"Official risk population: {risk_population.hash}")

pl.DataFrame(risk_rows).sort("label", "risk_name")

# %% [markdown]
# <a id="freeze-the-set-the-holdout-will-choose-from"></a>
#
# ## 冻结留出评估选择策略的候选范围
#
# 纳入本案例在验证期回测过的全部项目：等权基准、配置变体和风险叠加。比较约定列出所有成员必须一致的字段，因此使用不同标签、特征或折拟合出的候选，不能悄然加入留出评估的候选集。这里只打印标识；如何评价这次选择是 `19_strategy_analysis` 的任务。
#
# 上面的表都没有报告候选集规模，但下面的每个数字都与这一规模有关。对每个父策略，这里尝试了九种仓位规则；在此之前还尝试过不同的配置器，更早还尝试了不同模型配置。最优成员会领先其他成员，但领先幅度中有一部分只是同一验证期上多次尝试后取最大值的结果。单看结果无法识别这部分：胜出止损的夏普、回撤、命中率都是对该规则正确计算的。只看胜者的读者会以为发现了一项更好的策略，却不知道这是从多大集合中挑出的最大值。所以成员数与领先者同样重要，应冻结整个集合而不只留下冠军，并且要为整个候选集产生的最终选择使用一次留出评估，不能把它当作对一个孤立领先者的检验。
#
# 冻结而不裁剪，也保留了负面结果。某个止损水平使策略表现恶化，这同样是一项发现；只有落选者与胜者并存于集合中，读者才看得到。

# %%
if not include_preview:
    _holdout_set_name = research_name(CASE_STUDY_ID, "holdout-candidates", scope=POPULATION_NAME)
    holdout_candidates = CandidateSet.create(
        study,
        name=_holdout_set_name,
        members=[*baselines, *allocations, *risk_results],
        comparison_contract={"comparable_fields": ["label_artifact", "feature_artifacts", "cv"]},
        supersedes=candidate_set_supersedes(
            study,
            name=_holdout_set_name,
            declared=SUPERSEDES_CANDIDATE_SETS.get(_holdout_set_name),
        ),
    )
    selected = holdout_candidates.best_validation_sharpe()
    # 显示文字：已冻结的留出候选集：`{holdout_candidates.hash}`
    print(f"Frozen holdout candidate set: {holdout_candidates.hash}")
    # 显示文字：验证阶段选中的回测：`{selected.hash}`
    print(f"Validation-selected backtest: {selected.hash}")
else:
    # 显示文字：预览风险结果排除在正式总体与候选集之外。
    print("Preview risk results remain outside official populations and candidate sets.")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - 风险变体与成本变体都从同一个信号加配置候选组出发，因此同一标签的成本结果与风险结果描述相同的父策略。
# - 每项比较只改变一条已声明的仓位风险规则，由标识审计强制保证。若止损与其他条件同时不同，便不能通过结果相减解释原因，输出不会主动指出这一点。
# - 成本敏感性各行被排除在选择之外；否则获选的可能是在最宽松成本假设下评估的策略。
# - 止损会读取持有期内部的价格路径，此前各阶段都没有这么做。其实测收益取决于行情柱包含哪些价格以及所配置的成交模型。
# - 最终候选集包含所有标签上的信号、配置与风险结果，集合规模就是选出最终胜者前所做的尝试次数。
#
# 这里的止损改善幅度是在验证期测得，而止损水平也是查看这同一验证期后选出的。改善能否延续，是只在留出期检验一次的问题，答案完全可能是否定的。
