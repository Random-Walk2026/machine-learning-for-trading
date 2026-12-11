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
# <a id="transaction-cost-sensitivity---fx-pairs"></a>
#
# # 交易成本敏感性：外汇货币对
#
# 本笔记本从等权、资产配置和风险叠加三个总体中，为每个标签选出一项验证策略，随后只改变其按比例收取的交易成本。敏感性网格不参与后续的模型或策略选择。
#
# 成本扫描放在最后，因为成本曲线只有针对实际要交易的策略才有意义，而这项策略要等风险控制效果测定后才能确定。如果先扫描成本，再叠加风险控制，就可能把整个成本网格用在下一本笔记本会舍弃的配置上。
#
# 这里做的是扰动分析。它考察的是策略确定之后，如果成本模型有误，结果会怎样。选择交易哪项策略则是另一个问题。必须将两者分开，因为一旦允许每项策略带着自己的成本假设参与竞争，就可以靠假定成本为零而胜出。这样排在首位的将是最乐观的假设，排名无法说明哪项策略最好。
#
# **此处为什么用基点。** 外汇价差以点（pip）报价，表示汇率本身的一小部分，因此交易摩擦按比例计取，也没有可据以逐股或逐份合约收费的单位。名义价格稳定或依据报价数据测量价差的案例采用按股计费的方式。如果对汇率也按单位收取固定费用，就等于假设价差会随汇率水平成比例变化，而价差并不遵循这种关系。配置的网格按每一交易侧从 0 扫描到 50 个基点。实际报价区间中，主要货币对约为 1 至 3 个基点，交叉货币对约为 3 至 8 个基点，因此网格的大部分刻意超出现实中合理的范围。
#
# `config/setup.yaml` 将成本成分列为价差和掉期点。第 18 章的教学笔记本读取这份分类来说明交易摩擦的构成。回测对每一交易侧只收取一个综合费率，因此这条曲线改变的是总费率。持仓过夜产生的融资成本在说明中列出，回测未对其单独计价。
#
# **学习目标**
#
# - 按回测夏普比率从不可变的验证候选集中选取策略。
# - 在整条成本曲线上保持模型、检查点、信号、资产配置和执行标识一致。
# - 将成本敏感性结果排除在正式选择所用的候选组之外。
# - 通过成本曲线解读换手情况。
#
# **书中位置**：第 18 章
#
# **先修条件**：`15_risk_management`。

# %%
# 中文说明
# 为每个外汇预测标签生成一条成本敏感性曲线。
"""Run one cost-sensitivity curve per FX prediction label."""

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
    get_cost_grid_bps,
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
MAX_COST_POINTS = 0
SEED = 42
RUN_SWEEP = True
FORCE_REBACKTEST = False
POPULATION_NAME = ""
SUPERSEDES_COST_BACKTESTS: str = "live"
# 与各总体遵循同一规则：同名候选集不可更改，因此上游重建的批次必须指明替代了哪个集合。以拒绝写入时显示的完整集合名为键。具体原因统一见 `15_risk_management`。
SUPERSEDES_CANDIDATE_SETS: dict[str, str] = {
    "fx_pairs:fwd_ret_1d:pre-cost-strategies": "live",
    "fx_pairs:fwd_ret_5d:pre-cost-strategies": "live",
    "fx_pairs:fwd_ret_21d:pre-cost-strategies": "live",
}

# %% [markdown]
# <a id="select-one-strategy-for-each-label"></a>
#
# ## 为每个标签选择一项策略
#
# 正式选择会合并考虑信号、配置和风险叠加三个总体，与 `case_studies/utils/strategy_analysis.py:resolve_canonical_rank1_lineage` 选出正式验证第一名时涉及的阶段相同。它们都能参与竞争，因为每一阶段只是为前一阶段提供替代方案，并不保证改进。如果只考虑风险叠加，即使所有控制都比维持原有仓位规则差，成本网格也只能应用于某个风控配置。如果只考虑信号和配置，扫到的又可能是已经被风险阶段改进过的策略。下面会打印父策略实际来自哪个阶段，同时报告最佳叠加与最佳无叠加配置之差；负差表示风险控制没有改善该标签的结果。
#
# 成本变体是选中父策略的衍生结果，不能提高自身的入选机会。预览模式从缩减后的目录中按确定性规则选一条配置请求，且始终位于候选集之外。
#
# 选错父策略时，故障是静默的。成本曲线可能算得完全正确，总体也可以冻结、通过校验，每个数都没有算错，却全是关于本章并未报告的策略。因为对错误父策略做成本扫描在运算上完全合法，不会抛出异常。因此必须打印父策略来源阶段，并像 `resolve_canonical_rank1_lineage` 选择本章最终报告的策略一样，按同样的方法在相同三个阶段上作出选择。

# %% tags=["results"]
set_global_seeds(SEED)
universe_symbols = yaml.safe_load(
    (get_case_study_dir(CASE_STUDY_ID) / "config" / "setup.yaml").read_text()
)["universe"]["symbols"]
n_assets = len(universe_symbols)
if SPLIT != "validation":
    raise ValueError("cost sensitivity uses validation backtests")
if FORCE_REBACKTEST:
    raise ValueError("identical complete backtests are reused by identity")
if not RUN_SWEEP:
    raise ValueError("set RUN_SWEEP=True to execute the visible cost request")

study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
# 执行层级决定本次运行读写注册表中的哪个命名空间，
# 缩减参数只决定运行覆盖该命名空间的多大范围。此前根据缩减参数推断执行层级，
# 混淆了两者的作用，导致所有缩小范围的运行都会去查找预览预测结果。
# 因此，如果上游运行采用正式层级，缩小范围后就找不到任何记录。
# 测试套件覆盖的正是这种情况。
include_preview = EXECUTION_TIER == "preview"

# 执行层级决定命名空间，因此正式运行也可以合法地缩小覆盖范围。但缩小后的成员集合与完整正式总体不同，而总体一旦写入便不可变。缩减运行必须用自己的名称发布，不能以正式名称登记一份不完整的成本扫描快照。
if (
    (TOP_K or TOP_N_PREDICTIONS is not None or MAX_COST_POINTS or LABEL)
    and not include_preview
    and not POPULATION_NAME
):
    raise ValueError(
        "this run narrows the cost sweep, so it cannot publish the canonical "
        "population; pass POPULATION_NAME to give it its own"
    )
catalog = study.predictions.table(include_preview=include_preview).filter(
    (pl.col("identity_status") == "current")
    & (pl.col("split") == SPLIT)
    & pl.col("complete")
    & (pl.col("execution_tier") == ("preview" if include_preview else "canonical"))
)
# `identity_status` 是该行写入时的模式版本，无法说明生成它的程序当前发布哪个批次。模型笔记本重新拟合后，被替代的批次仍会保留在登记表中，状态显示完整且当前有效。因此只查此项会把已退役的预测集带入扫描。`superseded_members` 改查来源链，与 `13_backtest` 在冻结基准总体前剔除同一集合的做法一致。`SUPERSEDES_COST_BACKTESTS` 指明本次运行在所发布名称下替代的快照，并按同样规则通过 `population_supersedes` 提供。该名称首次生成之前，这里为空；此后，上游重训若改变成员名单，登记表在没有指定该值时会拒绝写入。理由统一见 `13_backtest`。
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
    raise RuntimeError("cost sensitivity resolved no complete prediction rows")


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


selected_by_label: dict[str, BacktestResult] = {}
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
        selected_by_label[label] = _preview_leader(
            covered.filter(pl.col("label") == label), registered_allocations
        )
else:
    baselines = _open_backtests(
        OfficialPopulation.one(
            study,
            name=research_name(CASE_STUDY_ID, "equal-weight-baselines", scope=POPULATION_NAME),
        )
    )
    allocations = _open_backtests(
        OfficialPopulation.one(
            study,
            name=research_name(CASE_STUDY_ID, "allocation-backtests", scope=POPULATION_NAME),
        )
    )
    risk_overlays = _open_backtests(
        OfficialPopulation.one(
            study,
            name=research_name(CASE_STUDY_ID, "risk-overlay-backtests", scope=POPULATION_NAME),
        )
    )
    # 标签取自本次解析到的上游总体。缩减后的上游覆盖标签少于本笔记本目录所列；若在本地重建名单，就只能凭约定复制上游的缩减方式。未限定范围时运行会发布正式名称，两个集合必须一致。
    upstream = [*baselines, *allocations, *risk_overlays]
    upstream_labels = sorted({_label(result) for result in upstream})
    if not upstream_labels:
        raise RuntimeError("the upstream populations carry no labels")
    if not POPULATION_NAME and upstream_labels != sorted(catalog.get_column("label").unique()):
        raise RuntimeError(
            "the canonical upstream populations do not cover every label in the catalog: "
            f"upstream {upstream_labels}, "
            f"catalog {sorted(catalog.get_column('label').unique())}"
        )
    # 资格与顺序都来自 `selectable_validation_candidates`，它也正是 `resolve_solvent_carrier` 用来排名的函数。先前在此自行推导两者，曾把成本曲线应用到错误的策略上：上面三个总体都是全量读取，而前几格的退役预测过滤器只作用于*目录*，从未作用于*这些总体*。`56070f34dff1` 是一项已发布的风险叠加回测，其预测 `9eb5f506a0ee` 已被重训替代，但该回测在此仍未被剔除，随后以原始夏普领先。结果是对本案例不报告的策略扫描了十一个成本点，而使用解析器查询的 `19_strategy_analysis` 报告的却是 `747e7e47abaa`。没有任何异常，因为对错误父策略做扫描依然是一次有效计算。
    #
    # 除资格外，排序也很重要。候选范围中若有保形方法，解析器就在所有成员都有价格的时间戳上为每个成员重排。因为保形校准在预热期可能不作决策，将这些决策的收益记为零；如果不统一时间，就会与测量区间更长的配置器比较。`best_validation_sharpe()` 只按已存数值排序，上述两步都没有执行。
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
                "sweeping costs over a strategy nothing reports."
            )
        _set_name = research_name(
            CASE_STUDY_ID, f"{label}:pre-cost-strategies", scope=POPULATION_NAME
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
        leader = min(eligible, key=lambda result: _eligible_order[result.hash])
        if not isinstance(leader, BacktestResult):
            raise TypeError("strategy selection did not return a backtest")
        selected_by_label[label] = leader


def _overlay_gap(label: str) -> dict[str, object]:
    # 中文说明
    # 以验证夏普比率衡量风险控制对 *label* 的价值。
    #
    # 父策略从三个阶段共同选出。只有在无叠加配置也参与竞争时，“叠加策略胜出”才能说明“叠加风控有帮助”。报告两侧的结果：最佳风险叠加、用来与之比较的最佳信号或资产配置策略，以及二者之差。如果差值为负，表明控制在此标签上的付出超过了收益，最终入选的父策略也就没有叠加风控。
    """What the risk controls were worth on *label*, in validation Sharpe.

    The parent is chosen across all three stages, so "the overlay won" and "the overlay
    helped" are the same statement only when an un-overlaid configuration was in the running.
    Both sides are reported: the best risk overlay, the best signal-or-allocation strategy it
    was measured against, and the difference. A negative difference is the finding that the
    controls cost more than they saved on this label, and the selected parent is then
    un-overlaid.
    """
    members = candidate_sets[label].members
    rows = study.backtests.table().filter(
        pl.col("backtest_hash").is_in(list(members))
        & (pl.col("split") == "validation")
        & pl.col("sharpe").is_not_null()
    )
    overlaid = rows.filter(pl.col("stage") == "risk_overlay")
    un_overlaid = rows.filter(pl.col("stage").is_in(["signal", "allocation"]))
    best_overlaid = overlaid.get_column("sharpe").max() if overlaid.height else None
    best_un_overlaid = un_overlaid.get_column("sharpe").max() if un_overlaid.height else None
    gap = (
        best_overlaid - best_un_overlaid
        if best_overlaid is not None and best_un_overlaid is not None
        else None
    )
    return {
        "best_overlaid_sharpe": best_overlaid,
        "best_un_overlaid_sharpe": best_un_overlaid,
        "overlay_gap": gap,
    }


pl.DataFrame(
    [
        {
            "label": label,
            "backtest_hash": result.hash,
            "prediction_hash": result.registry_record()["prediction_hash"],
            "stage": result.registry_record()["stage"],
            **(_overlay_gap(label) if label in candidate_sets else {}),
        }
        for label, result in selected_by_label.items()
    ]
)

# %% [markdown]
# <a id="plan-and-freeze-exact-cost-siblings"></a>
#
# ## 规划并冻结只改变成本的同源变体
#
# 成本网格以每一交易侧收取的总基点数表示。佣金与滑点各分一半。标识审计只去掉成本字段和章节标签，其余每个字段都须与入选验证策略一致。正式运行在写入第一项回测之前就冻结完整的敏感性集合。
#
# 将成本对半分给佣金和滑点，是建模约定，没有测量证据表明两项摩擦一样大。这样拆分是为了让一个配置费率可以填入回测引擎分别收费的两个字段。应解读总费率，不能将两个分量当作实际估计。
#
# 生成后，成本曲线衡量的是换手。每次再平衡时，成本通过 `|delta w|` 进入收益序列，所以策略对假设费率的敏感度由每次调整多少仓位、调整得多频繁决定，与预测质量本身不同。两项毛夏普相同的策略，其盈亏平衡费率可能相差一个数量级；只报告一个费率的数字看不出这一点，这正是画整条曲线的理由。读图时应看它在哪里越过零点，以及该位置与上述报价区间相距多远。若实际交易成本为 3 个基点的货币对，策略到 40 个基点仍能存活，就留有余地；若到 4 个基点就失效，所谓优势可能只相当于一个价差。

# %% tags=["results"]
cost_grid = get_cost_grid_bps(CASE_STUDY_ID)
if MAX_COST_POINTS:
    cost_grid = cost_grid[:MAX_COST_POINTS]
if not cost_grid:
    raise RuntimeError("the cost grid is empty")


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
        "risk": deepcopy(strategy.get("risk")),
        "execution_mode": strategy.get("rebalance", {}).get("mode"),
    }


def _non_cost_projection(spec: dict[str, Any]) -> dict[str, Any]:
    projected = deepcopy(spec)
    projected.pop("chapter", None)
    projected.pop("_runtime_backtest_config", None)
    config = projected.get("backtest_config", {})
    config.pop("commission", None)
    config.pop("slippage", None)
    metadata = config.get("metadata")
    if isinstance(metadata, dict):
        metadata.pop("chapter", None)
        # 这是绝对文件路径，`case_studies/utils/registry/specs.py` 也正因此将它排除在标识哈希之外。若在此比较，检查失败的原因就可能是笔记本在哪个位置运行，而不是它实际生成了什么。从一个工作树写出的变体绝不可能与另一工作树登记的父策略路径相同，即使没有任何策略字段改变，错误信息也会声称字段发生变化。
        metadata.pop("preset_path", None)
    # 父策略由最初登记它的引擎版本序列化，变体则由当前版本序列化。因此，`BacktestConfig` 后来新增的字段可能只在一侧出现，尽管两边描述同一策略。`ml4t-backtest` 从 0.1.3 到 0.1.6 新增了 `account.lock_notional_update_mode` 和 `position_sizing.share_rounding`，导致 2026-09-12 以前登记的所有 fx_pairs 和 crypto_perps_funding 父策略都报“策略字段发生变化”。让两边都通过当前安装的模式反序列化后再序列化，即可用同一套字段对照本笔记本构造的内容，无须比较写入两行的引擎版本，且能自动兼容未来新增字段。`ensure_backtest_spec` 有意不做这种转换，因为那里的结果用于计算哈希，丢弃未知键会改变标识；这里的结果只比较后便丢弃。还需把元数据合并回序列化视图，因为数据类的模式固定，无法识别的键都会被丢掉。
    if EngineBacktestConfig is not None and config:
        original_metadata = dict(metadata) if isinstance(metadata, dict) else {}
        rebuilt = EngineBacktestConfig.from_dict(config).to_dict()
        rebuilt.pop("commission", None)
        rebuilt.pop("slippage", None)
        rebuilt_metadata = dict(rebuilt.get("metadata") or {})
        rebuilt_metadata.update(original_metadata)
        rebuilt["metadata"] = rebuilt_metadata
        projected["backtest_config"] = rebuilt
    return projected


cost_jobs = []
for label, selected in selected_by_label.items():
    arguments = _strategy_arguments(selected)
    for total_bps in cost_grid:
        costs = {
            "commission_bps": total_bps / 2.0,
            "slippage_bps": total_bps / 2.0,
        }
        plan = plan_backtests(
            study,
            predictions=_catalog_row(selected),
            signal=arguments["signal"],
            allocation=arguments["allocation"],
            risk=arguments["risk"],
            costs=costs,
            chapter="ch18",
            execution_mode=arguments["execution_mode"],
        )
        if len(plan.members) != 1:
            raise RuntimeError("a cost plan must contain exactly one backtest")
        cost_jobs.append(
            {
                "label": label,
                "selected": selected,
                "arguments": arguments,
                "total_bps": total_bps,
                "costs": costs,
                "backtest_hash": plan.expected_hashes[0],
            }
        )

planned_hashes = [job["backtest_hash"] for job in cost_jobs]
if len(planned_hashes) != len(set(planned_hashes)):
    raise RuntimeError("two planned cost requests collapse to the same identity")

cost_population = None
if not include_preview:
    costs_name = research_name(CASE_STUDY_ID, "cost-sensitivity-backtests", scope=POPULATION_NAME)
    cost_population = OfficialPopulation.create(
        study,
        name=costs_name,
        member_kind="backtest",
        members=planned_hashes,
        supersedes=population_supersedes(
            study, name=costs_name, declared=SUPERSEDES_COST_BACKTESTS
        ),
    )
    # 显示文字：已冻结的预期成本总体：`{cost_population.hash}`
    print(f"Frozen expected cost population: {cost_population.hash}")

# %% [markdown]
# <a id="execute-the-frozen-cost-grid-and-validate-its-membership-without-making-it-selectable"></a>
#
# ## 执行冻结的成本扫描，验证成员资格并将其排除在选择之外
#
# 在填入总体结果的单元中校验总体。第一个成员运行之前就已写下预期集合，`require_complete` 将这一声明变为正式发布的结果。发布不意味着能够入选：成本敏感性曲线沿着一个并非由策略选择的参数变化，而后续选择读取的是资产配置总体。
#
# “已登记但不能入选”的两部分都是刻意设计的。与其他回测一样，这些行完整写入登记表并标记当前有效，从而将曲线作为读者可以查询和重新推导的正式结果发布。它们不能入选，是因为下游只读取指定名称的总体，不会从登记表中把一切已完成项悉数查出。成本变体因此不会进入任何参与排序的集合。两者的区分取决于阶段读取哪个总体，而不是某行上的标志字段。若某个阶段直接查询登记表，便会悄然多收同一策略的十一份副本，每份假设不同费率，而且全都会被排序。

# %% tags=["results"]
# 除非分别计数，全部重算与完全复用两种扫描会打印同样的摘要。对于标识已登记且完整的成员，`run_backtests` 会直接返回结果以避免重复运行，重跑因而负担得起。但只看总体成员数，无法知道本次到底做了多少计算。
#
# 运行器知道各成员的结果从何而来，会在 `execution.diagnostics` 中逐项以 `status` 记录为“reused”（已复用）或“completed”（已完成）。改用登记哈希比对会双向出错：已登记但不完整的回测也在哈希集合内，重算后会误报复用；而预览重跑所读的表默认排除预览行，又会把所有复用的成员都报成重新计算。
run_status: list[str] = []
cost_results: list[BacktestResult] = []
cost_rows = []
for job in cost_jobs:
    selected = job["selected"]
    arguments = job["arguments"]
    execution = run_backtests(
        study,
        predictions=_catalog_row(selected),
        signal=arguments["signal"],
        allocation=arguments["allocation"],
        risk=arguments["risk"],
        costs=job["costs"],
        chapter="ch18",
        execution_mode=arguments["execution_mode"],
    )
    if len(execution.results) != 1:
        raise RuntimeError("a cost request must produce exactly one backtest")
    result = execution.results[0]
    if result.hash != job["backtest_hash"]:
        raise RuntimeError("a completed cost identity differs from the frozen plan")
    if _non_cost_projection(result.spec()) != _non_cost_projection(selected.spec()):
        raise RuntimeError("a cost sibling changed a non-cost strategy field")
    if result.registry_record()["stage"] != "cost_sensitivity" or not result.complete:
        raise RuntimeError("a cost result is incomplete or misclassified")
    cost_results.append(result)
    run_status.extend(entry["status"] for entry in execution.diagnostics)
    cost_rows.append(
        {
            "label": job["label"],
            "total_cost_bps": job["total_bps"],
            "backtest_hash": result.hash,
            "prediction_hash": result.registry_record()["prediction_hash"],
        }
    )

served = run_status.count("reused")
# 显示文字：成本变体：`{reuse_disclosure(len(cost_results) - served, served)}`，总体内共 `{len(cost_results)}` 个
print(
    f"Cost siblings: {reuse_disclosure(len(cost_results) - served, served)}, "
    f"{len(cost_results)} in the population"
)

if not include_preview:
    if cost_population is None:
        raise RuntimeError("the canonical cost population was not frozen before execution")
    cost_population.require_complete()
    # 显示文字：正式成本敏感性总体：`{cost_population.hash}`
    print(f"Official cost-sensitivity population: {cost_population.hash}")
else:
    # 显示文字：预览成本曲线始终排除在正式总体和候选集之外。
    print("Preview cost curves remain outside official populations and candidate sets.")

pl.DataFrame(cost_rows).sort("label", "total_cost_bps")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - 每个标签都有一个由验证阶段选出的父策略。选择覆盖全部三个上游阶段，因此成本曲线估算的是本章所报告策略的成本，而不会误用它的某个同源变体。
# - 成本变体保留所有非成本标识字段。
# - 冻结成本敏感性集合以保证结果完整，后续选择排除这些结果。如果允许策略凭自身的成本假设参与竞争，它就可以靠假定成本为零而胜出。
# - 本外汇案例用基点表示交易成本，因为价差相对于汇率报价。配置中声明的成本成分用于说明分类，回测对每一交易侧收取一个综合费率。
# - 成本曲线衡量换手情况。应读出曲线穿过零点时的费率，并将其与市场报价区间比较。单看某一费率下的夏普比率无法得到这项信息。
#
# 由此得到的盈亏平衡费率仍是验证期的数值。换手情况会随市场状态而变化。在波动期交易更多的策略，恰好会在价差最宽时付出更多成本，按固定费率计算的曲线无法显示这种关系。这条曲线界定了问题的范围，尚不足以给出定论。
