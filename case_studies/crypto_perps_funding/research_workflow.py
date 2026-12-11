# 中文说明
# 供读者使用的加密货币永续合约资金费案例研究工作流辅助函数。
"""Reader-facing workflow helpers for the crypto perpetual-funding case study."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import polars as pl

from case_studies.research import (
    DecisionArtifact,
    ModelPlan,
    OfficialPopulation,
    StateTransitionPolicy,
    Study,
    plan_models,
)
from case_studies.research.contracts import ExecutionTier
from case_studies.research.execution import ModelExecution
from case_studies.research.models import ModelRequest
from utils.modeling import load_configs

CASE_STUDY = "crypto_perps_funding"
ALL_LABELS = ("fwd_ret_8h", "fwd_ret_24h", "fwd_dir_8h", "fwd_dir_8h_3c")
REGRESSION_LABELS = ("fwd_ret_8h", "fwd_ret_24h")
OFFICIAL_POPULATION = "crypto-validation-predictions-v1"

CLASSIFICATION_LABELS = tuple(label for label in ALL_LABELS if label not in REGRESSION_LABELS)


def open_study(*, execution_tier: str, workspace: str | Path | None = None) -> Study:
    # 中文说明
    # 打开研究，按正式流程重新生成结果，或供读者在独立工作区中预览。
    """Open canonical regeneration or an isolated reader preview."""
    if execution_tier == "canonical":
        if workspace is None:
            return Study.regenerate(CASE_STUDY)
    elif execution_tier == "preview":
        workspace = workspace or os.environ.get("ML4T_OUTPUT_DIR")
        if workspace is None:
            raise ValueError("preview execution requires an explicit workspace")
    else:
        raise ValueError("execution_tier must be canonical or preview")
    return Study.open(
        CASE_STUDY,
        workspace=Path(workspace).expanduser().resolve(),
    )


def model_request_catalog(
    family: str,
    *,
    labels: Iterable[str] = ALL_LABELS,
    config_prefix: str | tuple[str, ...] | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 以 Polars 目录表的形式返回所有已声明的标签与配置组合。
    #
    # 如果 ``config_prefix`` 没有匹配任何配置，就会抛出异常。过去只用
    # ``startswith`` 匹配前缀，因此当某个前缀与所有已声明的配置都不匹配时，得到的集合会悄然缩小，
    # 却不会报错。只有结果集合*完全*为空时，才会检测到问题。
    # 因此，如果某个前缀只在部分标签下匹配到配置，就只会拟合匹配到的子集，
    # 而不会给出任何提示。`load_model_configs` 对 `config_names` 也采用了这一检查尺度。
    """Return the declared label/config population as a Polars catalog.

    A ``config_prefix`` that matches nothing raises. It used to be applied with a bare
    ``startswith``, so a prefix naming no declared configuration quietly produced a smaller
    population instead of an error - and only a population that came out *entirely* empty was
    caught. A prefix that missed for some labels and hit for others therefore fitted a subset and
    reported nothing, which is the strictness `load_model_configs` adopted for `config_names`.
    """
    prefixes = (
        (config_prefix,)
        if isinstance(config_prefix, str)
        else tuple(config_prefix)
        if config_prefix is not None
        else ()
    )
    matched: set[str] = set()
    rows = []
    for label in labels:
        for config in load_configs(CASE_STUDY, label, family):
            name = str(config["config_name"])
            hit = next((p for p in prefixes if name.startswith(p)), None)
            if config_prefix is not None and hit is None:
                continue
            if hit is not None:
                matched.add(hit)
            rows.append(
                {
                    "family": family,
                    "label": label,
                    "config_name": name,
                }
            )
    unmatched = sorted(set(prefixes) - matched)
    if unmatched:
        raise ValueError(
            f"{family!r} configuration prefixes match nothing declared by "
            f"labels {list(labels)}: {unmatched}"
        )
    if not rows:
        raise ValueError(f"no declared requests for {family!r}")
    return pl.DataFrame(rows).unique(maintain_order=True)


def model_requests(
    study: Study,
    request_catalog: pl.DataFrame,
    *,
    execution_tier: str,
    overrides: dict[str, Any] | None = None,
    preview_reductions: dict[str, Any] | None = None,
) -> tuple[ModelRequest, ...]:
    # 中文说明
    # 将目录中的每个可见行转换为一个采用共用格式、尚待解析的模型请求。
    """Build every visible catalog row into a shared, still-unresolved model request."""
    required = {"family", "label", "config_name"}
    missing = required - set(request_catalog.columns)
    if missing:
        raise ValueError(f"model request catalog is missing {sorted(missing)}")
    return tuple(
        study.model(
            **row,
            execution_tier=execution_tier,
            overrides=dict(overrides or {}),
            preview_reductions=dict(preview_reductions or {}),
        )
        for row in request_catalog.select(*sorted(required)).iter_rows(named=True)
    )


def declared_menu() -> set[tuple[str, str, str]]:
    # 中文说明
    # 已发布的训练配置清单中声明的所有 `(family, label, config_name)` 组合。
    """Every `(family, label, config_name)` the published training menus declare."""
    return {
        (family, label, str(config["config_name"]))
        for family in ("linear", "gbm", "tabular_dl", "deep_learning")
        for label in ALL_LABELS
        for config in load_configs(CASE_STUDY, label, family)
    }


def unsupported_requests() -> set[tuple[str, str, str]]:
    # 中文说明
    # 共享执行器无法按原配置执行的已声明成员。
    #
    # 训练配置清单为方向标签列出了序列模型配置，但序列模型执行器一律将任务解析为回归任务，
    # 遇到方向标签时会抛出异常，提示“序列模型执行器目前仅支持回归标签”
    # （`case_studies/utils/deep_learning.py`）。根据这条规则确定排除项，无须逐一列出成员，
    # 即使清单变更，排除项也仍然准确。这样还可以明确看出哪些成员被排除，
    # 避免将排除逻辑藏在标签筛选条件中。
    """Declared members the shared runners cannot execute as written.

    The training menus list sequence configs for the direction labels, but the sequence runner
    resolves a regression task unconditionally and raises "sequence runner currently supports
    regression labels only" (`case_studies/utils/deep_learning.py`). Deriving the exclusion from
    that rule rather than listing members keeps it true when a menu changes, and keeps the
    omission visible instead of hidden inside a label filter.
    """
    return {
        member
        for member in declared_menu()
        if member[0] == "deep_learning" and member[1] in CLASSIFICATION_LABELS
    }


def official_model_requests(study: Study) -> tuple[ModelRequest, ...]:
    # 中文说明
    # 构建本案例研究声明的完整正式模型集合。
    """Build the complete canonical model population this case study declares."""
    declared = (
        (model_request_catalog("linear"), {}),
        (model_request_catalog("gbm"), {}),
        (
            model_request_catalog("tabular_dl", config_prefix="tabm"),
            {"class_weight": "balanced", "device": "cuda"},
        ),
        (
            model_request_catalog("deep_learning", labels=REGRESSION_LABELS),
            {"device": "cuda"},
        ),
    )
    requests = tuple(
        request
        for request_catalog, overrides in declared
        for request in model_requests(
            study,
            request_catalog,
            execution_tier="canonical",
            overrides=overrides,
        )
    )
    covered = {(request.family, request.label, request.config_name) for request in requests}
    omitted = declared_menu() - covered - unsupported_requests()
    if omitted:
        raise ValueError(
            f"the official crypto model population omits declared configurations: {sorted(omitted)}"
        )
    return requests


def plan_model_catalog(
    study: Study,
    request_catalog: pl.DataFrame,
    *,
    execution_tier: str,
    overrides: dict[str, Any] | None = None,
    preview_reductions: dict[str, Any] | None = None,
) -> ModelPlan:
    # 中文说明
    # 解析目录中每次训练运行和每个检查点的标识，无须拟合模型。
    """Resolve every training and checkpoint identity in the catalog without fitting."""
    return plan_models(
        study,
        requests=model_requests(
            study,
            request_catalog,
            execution_tier=execution_tier,
            overrides=overrides,
            preview_reductions=preview_reductions,
        ),
    )


def plan_official_models(study: Study) -> ModelPlan:
    # 中文说明
    # 解析每次正式训练运行和每个正式检查点的标识，无须拟合模型。
    """Resolve every canonical training and checkpoint identity without fitting."""
    return plan_models(study, requests=official_model_requests(study))


def plan_specs(plan: ModelPlan) -> tuple[dict[str, Any], ...]:
    # 中文说明
    # 按计划顺序返回每个已声明检查点对应的、已解析的计算规格。
    """Return the resolved computation behind every declared checkpoint, in plan order."""
    return tuple(json.loads(member.spec_json) for member in plan.members)


def declared_contracts(plan: ModelPlan) -> pl.DataFrame:
    # 中文说明
    # 将冻结的计划转换为表格，每个已声明的检查点显示为一行。
    """Project a frozen plan to one visible row per declared checkpoint."""
    rows = []
    for member, spec in zip(plan.members, plan_specs(plan), strict=True):
        computation = spec["computation"]
        task = computation.get("task") or {}
        rows.append(
            {
                "family": member.family,
                "label": member.label,
                "config_name": member.config_name,
                "task": task.get("type"),
                "continuous_eval_label": task.get("continuous_eval_label"),
                "checkpoint_kind": member.checkpoint_kind,
                "checkpoint_value": member.checkpoint_value,
                "eligible_rows": computation["expected_prediction_keys"]["n_rows"],
                "training_hash": member.training_hash,
                "prediction_hash": member.prediction_hash,
            }
        )
    # 列类型需显式声明，不能靠推断。continuous_eval_label 在回归行中为 null，在分类行中为标签名，
    # 而计划会先输出所有回归配置，再输出分类配置。
    # gbm 的第一个字符串出现在第 300 行，已超出 polars 用来推断类型的行范围，
    # 导致数据帧构建失败。linear 和 tabular_dl 的第一个字符串恰好出现在该范围内，
    # 因此能成功构建数据帧，但这依赖的是行顺序，并没有显式的类型声明作保证。
    return pl.DataFrame(
        rows,
        schema={
            "family": pl.String,
            "label": pl.String,
            "config_name": pl.String,
            "task": pl.String,
            "continuous_eval_label": pl.String,
            "checkpoint_kind": pl.String,
            # 对于只保存一次检查点的模型族（linear），该值为 null；对于在训练过程中多次保存检查点的模型族
            # （gbm、tabular_dl），该值为迭代次数。
            "checkpoint_value": pl.Int64,
            "eligible_rows": pl.Int64,
            "training_hash": pl.String,
            "prediction_hash": pl.String,
        },
    )


def freeze_official_model_population(
    study: Study, *, supersedes: str | None = None
) -> OfficialPopulation:
    # 中文说明
    # 在首次拟合开始前记录所有正式模型检查点。
    #
    # *supersedes* 指定本快照所替代的集合的哈希值。只要成员相较上次快照有所变化，
    # 例如新增检查点或模型标识发生变化，就必须提供此值，因为读者通过集合名称只能解析到一个快照，
    # 而注册表不允许两个快照同时作为当前版本。其他每个案例研究都从笔记本参数传入该值，
    # 唯独本案例原先没有这样做。因此，这里的检查一旦触发，调用方就无法提供所需的值，
    # 三个模型笔记本中的任何一个都无法重新运行。
    """Record every canonical model checkpoint before the first fit starts.

    *supersedes* names the population hash this snapshot replaces. It is required whenever
    the membership has moved since the last snapshot - a new checkpoint, a changed model
    identity - because a reader resolves the population name to exactly one snapshot, and
    the registry refuses to leave two current. Every other case study threads this through
    from a notebook parameter; this one did not, so the guard could be raised here and had
    no way to be answered, and re-running any of the three model notebooks was impossible.
    """
    return plan_official_models(study).create_population(
        name=OFFICIAL_POPULATION, supersedes=supersedes
    )


def preview_prediction_candidates(
    study: Study, *, labels: Iterable[str], limit: int
) -> pl.DataFrame:
    # 中文说明
    # 预览运行中待回测的验证集预测，每个标签分别设定数量上限。
    #
    # 预览运行不应读取已发布的集合。它应回测的是本轮运行中由自己的模型笔记本
    # 写入自身工作区的预测。这些预测在生成时就属于预览层级，
    # 因此应按执行层级筛选，无须依赖名称。
    #
    # 如果改读正式目录，变化的不仅是范围，还有运行类型。
    # `run_backtests` 根据所解析的预测确定计划的执行层级，因此若向预览研究传入正式预测，
    # 它就会构建正式计划，并尝试向共享注册表写入正式集合。
    # `OfficialPopulation.create` 会拒绝这一操作，说明防护检查正常起效。
    # 问题出在发起了这个请求。
    #
    # 数量上限按标签分别计算，并非对整个数据帧设一个总上限。如果先按标签排序，再只取整个数据帧的前几行，
    # 排在最前的标签就会占用名额，使后面的标签所得数量不足，甚至一行也没有。
    # 下面的检查可以发现数量降为零的标签；如果标签仍有结果，只是数量低于配额，
    # 检查便无法发现，问题也就无从察觉。
    """The preview validation predictions to backtest, capped per label.

    A preview run has no business reading the released population. The predictions it should
    backtest are the ones its own model notebooks wrote into its workspace on this pass, and
    they are preview-tier by construction - so the tier is what selects them, not a name.

    Reading the canonical catalog instead is not merely wider, it is a different kind of run:
    `run_backtests` takes the plan's tier from the PREDICTIONS it resolves, so a preview study
    handed canonical predictions builds a canonical plan and tries to write an official
    population into the shared registry. `OfficialPopulation.create` refuses it, which is the
    guard working; the defect is asking.

    The cap is per label and not over the whole frame. A single head across a label-sorted
    frame spends the budget on whichever label sorts first, leaving a later label short or
    empty. A label reduced to zero is caught below; one reduced merely below its budget is
    not, and that one is invisible.
    """
    labels = list(labels)
    if not labels:
        raise ValueError("preview prediction selection requires at least one label")
    if limit < 1:
        raise ValueError("preview prediction selection requires a positive limit")
    candidates = (
        study.predictions.table(include_preview=True)
        .filter(
            (pl.col("execution_tier") == "preview")
            & (pl.col("split") == "validation")
            & pl.col("complete")
            & pl.col("label").is_in(labels)
        )
        .sort("label", "family", "config_name", "checkpoint_kind", "checkpoint_value")
        .group_by("label", maintain_order=True)
        .head(limit)
    )
    starved = [label for label in labels if candidates.filter(pl.col("label") == label).is_empty()]
    if starved:
        raise RuntimeError(
            f"no complete preview validation predictions for {', '.join(starved)}; the model "
            "notebooks have to run in the same workspace before this one"
        )
    return candidates


def _preview_traded_backtests(
    study: Study, label: str, stages: tuple[str, ...] = ("signal", "allocation")
) -> pl.DataFrame:
    # 中文说明
    # 本工作区针对单个标签生成的基准和配置结果，剔除全程空仓的组合。
    #
    # 从未建仓的组合在每个交易时段的收益都恰为零，因而报告的夏普比率为 0.0。
    # 如果缩小后的测试数据使参评策略全都亏损，空仓组合就会胜过所有亏损策略。
    # `14_portfolio_management` 只接纳在每个已声明的验证折中都发生过交易的结果，从而将这种组合排除在正式筛选流程之外。
    # 预览运行没有可用的验证折时间表，因此只能执行这条规则中可检查的部分，剔除从未交易的组合。
    #
    # 实测中，缩小规模的 `conformal_weighted` 运行因历史数据太少，无法校准区间宽度，
    # 因而全程空仓，记录的交易笔数为 0。按夏普比率排名，它在所属标签中位居第一，
    # 但叠加任何风控措施后，结果的每一位数字都与原结果相同。于是 `15_risk_management`
    # 触发了用于检查引擎是否漏装风控措施的防护机制。对于空仓组合，风控措施确实无从发挥作用，
    # 但由此判定引擎漏装了风控措施就是误判。
    """This workspace's own baseline and allocation results for one label, minus the flat ones.

    A book that never opened a position books a return of exactly zero on every session, so it
    reports Sharpe 0.0 - which beats every losing strategy in a field where the reduced fixture
    makes them all lose. `14_portfolio_management` keeps that out of the canonical funnel by
    admitting only results that traded every declared fold; the preview has no fold calendar to
    apply, so it applies the part of the rule it can and drops what never traded at all.

    Measured: a reduced `conformal_weighted` run has too little history to calibrate a width, so
    it holds nothing for the whole span and registers 0 trades. Ranked on Sharpe it won its
    label, every overlay of it was identical to it in every digit, and `15_risk_management`
    raised the guard that exists to catch a control the engine never installed - which is a true
    statement about a book with no positions and a false one about the engine.
    """
    return study.backtests.table(include_preview=True).filter(
        (pl.col("label") == label)
        & (pl.col("split") == "validation")
        & (pl.col("execution_tier") == "preview")
        & pl.col("stage").is_in(list(stages))
        & pl.col("complete")
        & pl.col("sharpe").is_not_null()
        & (pl.col("num_trades") > 0)
    )


def allocation_pool(study: Study, *, label: str, canonical: bool) -> list[str]:
    # 中文说明
    # 针对单个标签，`crypto-signal-allocation-{label}` 接纳的回测标识。
    #
    # 在正式运行中，这些标识就是冻结集合的成员。预览运行没有冻结集合，因为候选集属于正式层级，
    # 而 `CandidateSet.create` 会拒绝预览成员。因此，预览运行使用的是本工作区生成的基准回测
    # 和组合配置回测的结果。
    #
    # `15_risk_management` 除了需要胜出结果，还需要整个候选池，因为它要将每项风控叠加结果
    # 与其对应的未加保护结果配对。如果配对时使用另一代运行的结果，算出的差值就成了
    # 两项不同研究之间的差异。
    """The backtest identities `crypto-signal-allocation-{label}` admits, for one label.

    On a canonical run that is the frozen set's own membership. On a preview run there is no
    frozen set - a candidate set is canonical, and `CandidateSet.create` refuses a preview
    member - so it is the baselines and allocation results this workspace produced.

    `15_risk_management` needs the pool as well as the winner: it pairs each overlay against
    the unprotected result it was run over, and a paired difference taken against a result from
    another generation is a difference between two studies.
    """
    from case_studies.research import CandidateSet

    if canonical:
        return list(CandidateSet.one(study, name=f"crypto-signal-allocation-{label}").members)
    rows = _preview_traded_backtests(study, label)
    if rows.is_empty():
        raise RuntimeError(
            f"no preview baseline or allocation backtest for {label} traded in this "
            "workspace; 13_backtest and 14_portfolio_management have to run in it first, "
            "and at least one of their results has to open a position"
        )
    return rows.get_column("backtest_hash").to_list()


def selected_final_result(study: Study, *, label: str, canonical: bool):
    # 中文说明
    # `16_costs` 针对单个标签测算成本的配置，即风险管理阶段的胜出配置。
    #
    # 筛选按阶段依次进行，因此应对上一阶段选出的配置评估成本敏感性。
    # 这里的上一阶段是风险管理阶段，而非组合配置阶段。如果改用组合配置阶段的胜出者，那么只要叠加风控措施
    # 改善了未加保护组合的表现，所测算的就是本案例最终没有采用的配置。这个错误不会显现，
    # 因为成本结果行不进入候选池，所以下游不会出现与现有排名相矛盾的结果。`cme_futures` 的实测结果中，
    # 两者确有差异：叠加风控前，胜出者的夏普比率为 1.209；经过风险管理后，排名第 1 的配置为 1.274。
    #
    # `crypto-final-validation-{label}` 是 `15_risk_management` 冻结的集合，同时包含
    # 基准结果、组合配置结果和风控叠加结果，因此其中表现最好的成员就是经过全部筛选阶段后胜出的配置。
    # **未加保护的组合也完全可以胜出**：集合也接纳未叠加风控措施的结果。
    # 如果某个标签下的最佳成员没有风控模块，说明没有哪项风控措施改善了表现，
    # 并不意味着这个标签失败了。
    #
    # 预览运行没有冻结集合。它使用本轮的 13、14 和 15 写入本工作区的结果作为等价集合，
    # 采用相同的排名方式，并在并列时按相同的标识确定先后。
    """The configuration `16_costs` prices, for one label: the winner out of risk management.

    The funnel is sequential, so cost sensitivity belongs on the configuration the stage before
    it selected - which is the risk stage, not the allocation stage. Reading the allocation
    winner instead prices a configuration the case study does not ship whenever an overlay
    improves on the unprotected book, and it does so silently: cost rows are excluded from the
    selection pool, so nothing downstream contradicts the ladder. Measured on `cme_futures`,
    where the two differ - pre-overlay winner at Sharpe 1.209 against post-risk rank-1 at 1.274.

    `crypto-final-validation-{label}` is the set `15_risk_management` freezes, and it holds the
    baseline, the allocation results and the overlays together, so its best member is the
    configuration that survives the whole funnel. **An unprotected book is a legitimate winner**:
    the set admits the no-overlay results too, and a label whose best member carries no risk
    block is a label where no control helped, not a label that failed.

    A preview run has no frozen set. Its equivalent is the results its own 13, 14 and 15 wrote
    into this workspace, ranked the same way and tie-broken on the same identity.
    """
    from case_studies.research import CandidateSet, Result

    if canonical:
        return CandidateSet.one(
            study, name=f"crypto-final-validation-{label}"
        ).best_validation_sharpe()
    rows = _preview_traded_backtests(
        study, label, stages=("signal", "allocation", "risk_overlay")
    ).sort("sharpe", "backtest_hash", descending=[True, False])
    if rows.is_empty():
        raise RuntimeError(
            f"no preview baseline, allocation or overlay backtest for {label} traded in this "
            "workspace; 13, 14 and 15 have to run in it first, and at least one of their "
            "results has to open a position"
        )
    return Result.open(study, rows.item(0, "backtest_hash"), include_preview=True)


def selected_allocation_results(
    study: Study, *, label: str, canonical: bool, top_n: int = 1
) -> tuple:
    # 中文说明
    # `15_risk_management` 针对单个标签叠加风控措施时使用的配置。
    #
    # ``top_n`` 对应 `backtest.sweep.top_n_predictions.risk_overlay`，本案例研究将其声明为 1。
    # 直到 2026-09-20，它才成为参数。此前，代码在这里写死了只取最优的一项，
    # 因此无法读取声明的筛选数量，也无法在启动运行时扩大搜索范围，
    # 尽管已有其他四个案例研究这样做。在 ``top_n=1`` 时，本函数与它所替代的单结果函数
    # ``selected_allocation_result`` 按同一排名返回相同的结果。
    #
    # 排序沿用冻结集合自身的验证集夏普比率排名，并列时按标识确定先后，因此增加选取数量
    # 只会在原有结果之后追加成员，原有成员的顺序不变。
    """The configurations `15_risk_management` puts its overlays on, for one label.

    ``top_n`` is `backtest.sweep.top_n_predictions.risk_overlay`, which this case study declares
    as 1. It was not a parameter until 2026-09-20: the single best was a literal here, so the
    declared width could not be read and a wider sweep was unreachable from a launch even though
    four other case studies took one. At ``top_n=1`` this returns what the singular
    ``selected_allocation_result`` it replaced returned, from the same ranking.

    Ordering is the frozen set's own validation-Sharpe ranking, ties broken by identity, so a
    wider slice extends the narrow one rather than reordering it.
    """
    from case_studies.research import CandidateSet, Result

    if top_n < 1:
        raise ValueError("the risk overlay needs at least one parent per label")
    if canonical:
        return CandidateSet.one(
            study, name=f"crypto-signal-allocation-{label}"
        ).ranked_validation_sharpe(limit=top_n)
    rows = _preview_traded_backtests(study, label).sort(
        "sharpe", "backtest_hash", descending=[True, False]
    )
    if rows.is_empty():
        raise RuntimeError(
            f"no preview baseline or allocation backtest for {label} traded in this "
            "workspace; 13_backtest and 14_portfolio_management have to run in it first, "
            "and at least one of their results has to open a position"
        )
    return tuple(
        Result.open(study, value, include_preview=True)
        for value in rows.get_column("backtest_hash").to_list()[:top_n]
    )


def run_model_plan(
    plan: ModelPlan,
    *,
    population_name: str | None = None,
    supersedes: str | None = None,
) -> ModelExecution:
    # 中文说明
    # 冻结计划中的检查点集合，然后严格按该集合执行。
    #
    # ``supersedes`` 指定本次运行将替代 ``population_name`` 的哪一代集合。如果已有同名集合但成员不同，
    # 除非本次运行明确声明替代关系，否则请求会被拒绝；拒绝时会打印应在此处传入的哈希值。
    # 替代关系须由调用方声明，不能靠推断。集合是在工作开始前作出的声明，
    # 因此本次运行必须事先明确声明要替代哪个集合，
    # 不能等到事后才发现这一关系。
    """Freeze the planned checkpoint population, then execute exactly that population.

    ``supersedes`` names the generation of ``population_name`` this run replaces. A name that
    already exists with different members is refused unless the run says so, and the refusal
    prints the hash to pass here. It is the caller's statement, not something to infer: a
    population is a declaration made before the work, so the run has to assert that it is
    replacing one rather than discovering it after the fact.
    """
    canonical = plan.execution_tier is ExecutionTier.CANONICAL
    population = None
    if canonical:
        if not population_name:
            raise ValueError("canonical model execution requires an official population name")
        population = plan.create_population(name=population_name, supersedes=supersedes)
    elif population_name is not None:
        raise ValueError("preview model execution cannot create an official population")
    execution = plan.run()
    if execution.catalog_rows.height != len(plan.expected_prediction_hashes):
        raise RuntimeError("model execution did not return every checkpoint catalog row")
    if execution.catalog_rows.filter(~pl.col("complete")).height:
        raise RuntimeError("model execution returned incomplete prediction rows")
    if population is not None:
        population.require_complete()
    return execution


def run_model_catalog(
    study: Study,
    request_catalog: pl.DataFrame,
    *,
    execution_tier: str,
    population_name: str | None = None,
    supersedes: str | None = None,
    overrides: dict[str, Any] | None = None,
    preview_reductions: dict[str, Any] | None = None,
) -> ModelExecution:
    # 中文说明
    # 为已声明的完整集合制订计划，将集合冻结，然后执行。
    """Plan a complete declared population, freeze it, then execute it."""
    return run_model_plan(
        plan_model_catalog(
            study,
            request_catalog,
            execution_tier=execution_tier,
            overrides=overrides,
            preview_reductions=preview_reductions,
        ),
        population_name=population_name,
        supersedes=supersedes,
    )


def target_positions(
    predictions: pl.DataFrame,
    *,
    long_count: int = 1,
    short_count: int = 1,
) -> pl.DataFrame:
    # 中文说明
    # 在每个决策时点，按确定性规则将评分映射为目标多头/空头头寸。
    """Map scores to deterministic long/short target positions at each decision time."""
    if long_count < 1 or short_count < 1:
        raise ValueError("long_count and short_count must be positive")
    required = {"symbol", "timestamp", "fold", "prediction"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"prediction frame is missing canonical columns: {sorted(missing)}")
    ranked = predictions.with_columns(
        pl.col("prediction").rank("ordinal").over("timestamp").alias("ascending_rank"),
        pl.col("prediction")
        .rank("ordinal", descending=True)
        .over("timestamp")
        .alias("descending_rank"),
    )
    result = (
        ranked.with_columns(
            pl.when(pl.col("descending_rank") <= long_count)
            .then(1.0)
            .when(pl.col("ascending_rank") <= short_count)
            .then(-1.0)
            .otherwise(0.0)
            .alias("position")
        )
        .select("symbol", "timestamp", "position", "fold")
        .sort("timestamp", "symbol")
    )
    return result


def publish_exploratory_positions(
    study: Study,
    prediction_hash: str,
    predictions: pl.DataFrame,
    *,
    long_count: int = 1,
    short_count: int = 1,
    cadence: str = "8h",
) -> DecisionArtifact:
    # 中文说明
    # 发布一项可立即回测的非正式 Python 交易决策。
    """Publish an immediately backtestable, non-canonical Python decision."""
    return DecisionArtifact.publish(
        study,
        kind="target_positions",
        decisions=target_positions(
            predictions,
            long_count=long_count,
            short_count=short_count,
        ),
        prediction_hashes=[prediction_hash],
        parameters={"long_count": long_count, "short_count": short_count, "cadence": cadence},
        state_transition_policy=StateTransitionPolicy(
            fold_boundary="liquidate",
            temporal_gap="reset",
        ),
        canonical=False,
    )


def target_positions_source_digest() -> str:
    # 中文说明
    # 返回该决策生成器在重放后升为正式版本时使用的摘要值。
    """Return the digest used when this decision generator is promoted after replay."""
    return hashlib.sha256(inspect.getsource(target_positions).encode()).hexdigest()
