from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import polars as pl

from case_studies.utils.backtest_presets import serializable_backtest_spec
from case_studies.utils.registry.specs import (
    backtest_hash_from_parts,
    canonical_json,
    compute_hash,
    prediction_hash_from_parts,
    training_hash_from_spec,
)
from case_studies.utils.registry.store import _open_registry, _utc_now

from .adapters import get_adapter
from .catalog import _resolve_authoritative_selection
from .contracts import ExecutionTier
from .model_planning import ModelPlan, plan_models
from .models import ModelRequest, ModelRun, ResolvedModelRequest
from .population import OfficialPopulation
from .results import BacktestResult, PredictionResult, Result
from .strategy import Strategy
from .workspace import Study

if TYPE_CHECKING:
    from .decisions import DecisionArtifact


@dataclass(frozen=True)
class ModelExecution:
    runs: tuple[ModelRun, ...]
    catalog_rows: pl.DataFrame
    diagnostics: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class PreviewPopulation:
    # 中文说明
    # 记录预览运行声明了哪些结果、实际又产生了哪些结果。这份声明经过核对，但不登记入库。
    #
    # 预览运行在临时工作区中对缩小后的资产范围进行拟合。:class:`~case_studies.research.population.OfficialPopulation` 不接受此类结果作为成员，以免下游工作依赖它们。不过，预先声明并事后核验仍有价值，因为这样能发现实际生成的预测集合是否偏离原先承诺。为此，预览运行返回这里的对象，笔记本读取的仍是相同的两个字段。
    """What a preview run declared and then produced, verified and not registered.

    A preview fits a reduced universe in a throwaway workspace, and
    :class:`~case_studies.research.population.OfficialPopulation` refuses such a result as a
    member so that nothing downstream can ever bind to one. The declaration is still worth making
    and checking - it is what catches a run that produced a different set of predictions than it
    said it would - so the preview gets this instead, with the same two fields a notebook reads.
    """

    name: str
    members: tuple[str, ...]


@dataclass(frozen=True)
class BacktestExecution:
    results: tuple[BacktestResult, ...]
    catalog_rows: pl.DataFrame
    diagnostics: tuple[dict[str, Any], ...]
    population: OfficialPopulation | None

    @property
    def population_hash(self) -> str | None:
        return self.population.hash if self.population is not None else None

    @property
    def n_computed(self) -> int:
        # 中文说明
        # 本次调用实际执行的回测数。
        #
        # `len(results)` 统计的是这轮扫描解析到了多少个回测，而非真正执行了多少个。如果再次扫描一个已有完整结果的注册库，所有成员都从缓存中读取，返回的仍然是全数。依据这个数字生成摘要，就无法区分从零开始的一轮扫描和一次完全复用旧结果的调用。数字看起来合理，却回答了错误的问题。`run_backtests` 已逐项记录本次是新算还是复用。此处统计实际计算的成员数，余下的是下方的 `n_reused`。
        """Backtests this call actually ran.

        `len(results)` counts what the sweep resolved, not what it did: a re-run against a
        populated registry serves every member from cache and still reports the full count.
        A summary built on that cannot distinguish a cold sweep from a no-op, which is the
        wrong number that reads exactly like the right one. `run_backtests` already records
        per member whether it was computed or reused; this is that count, and `n_reused`
        below is the rest of it.
        """
        return sum(1 for entry in self.diagnostics if entry["status"] == "completed")

    @property
    def n_reused(self) -> int:
        # 中文说明
        # 直接从注册库取出、没有重新执行的回测数。
        """Backtests served from the registry without being run."""
        return sum(1 for entry in self.diagnostics if entry["status"] == "reused")

    def disclosure(self, n_failed: int = 0) -> str:
        # 中文说明
        # 用一句话说明这次执行新计算了哪些结果，又复用了哪些结果。
        """One clause saying what this execution computed and what it reused."""
        return reuse_disclosure(self.n_computed, self.n_reused, n_failed)


def reuse_disclosure(n_computed: int, n_reused: int, n_failed: int = 0) -> str:
    # 中文说明
    # 用一句话说清本次实际计算了什么，以及注册库中已经有哪些结果。
    #
    # 如果笔记本从注册库取用结果却不解释，读者就不知道计算被跳过，因此必须说明复用情况。但别一开头就报零。注册库已有结果时，按两项数量并列的方式会显示 ``0 computed, 262 served from the registry``。阅读章节、而非追踪运行日志的人很容易把第一句理解成这部分没有做回测。实际上，此处复用了 262 项结果，正是重复运行时预期的幂等行为，绝不是毫无产出。
    #
    # 因此，全部复用时，先写已有哪些结果，并注明是谁生成的。全部新算时，先说明本次完成的工作。只有两者都有时，才并列给出两个数字。失败项另行附在后面，因为失败不属于复用的另一种形式。
    """What this execution computed and what the registry already held, in one clause.

    A notebook that serves results from the registry without saying so is a silent skip,
    so the disclosure itself is required. What it must not do is open on a zero: against a
    warm registry the count-pair phrasing rendered as ``0 computed, 262 served from the
    registry``, and a reader of the chapter rather than of the run reads that first clause
    as a backtest section that computed nothing. It reused 262, which is the intended
    idempotent behaviour and the opposite of doing nothing.

    So the all-reused case leads with what exists and names who produced it, the all-computed
    case leads with the work, and only the mixed case shows both counts. Failures are
    appended rather than folded in, because a failure is not a third kind of reuse.
    """
    total = n_computed + n_reused
    if total == 0:
        text = "nothing to compute"
    elif n_computed == 0:
        text = f"reused all {n_reused} from the registry, computed by an earlier run"
    elif n_reused == 0:
        text = f"computed all {n_computed}"
    else:
        text = f"computed {n_computed}, reused {n_reused} from the registry"
    if n_failed:
        text += f", {n_failed} failed"
    return text


@dataclass(frozen=True)
class PlannedBacktest:
    training_hash: str
    prediction_hash: str
    backtest_hash: str
    spec_json: str


@dataclass(frozen=True)
class BacktestPlan:
    members: tuple[PlannedBacktest, ...]
    execution_tier: ExecutionTier

    @property
    def expected_hashes(self) -> tuple[str, ...]:
        return tuple(member.backtest_hash for member in self.members)


@dataclass(frozen=True)
class _ResolvedBacktest:
    member: PlannedBacktest
    prediction: PredictionResult
    strategy: Strategy


def run_models(
    study: Study,
    *,
    requests: Iterable[ModelRequest | ResolvedModelRequest],
) -> ModelExecution:
    submitted = list(requests)
    if not submitted:
        raise ValueError("run_models requires at least one request")
    for request in submitted:
        if request.study != study:
            raise ValueError("model request belongs to another study")

    ordered_runs: list[ModelRun | None] = [None] * len(submitted)
    unresolved: dict[str, list[tuple[int, ModelRequest]]] = {}
    for index, request in enumerate(submitted):
        if isinstance(request, ModelRequest):
            unresolved.setdefault(request.family, []).append((index, request))
            continue
        study.activate(ExecutionTier(request.spec["execution_tier"]))
        ordered_runs[index] = request.run()

    for family, indexed_requests in unresolved.items():
        module = get_adapter("model", family)
        batch_runner = getattr(module, "run_model_requests", None)
        if callable(batch_runner):
            batch_runs = tuple(
                batch_runner(study, [request.as_dict() for _, request in indexed_requests])
            )
            if len(batch_runs) != len(indexed_requests):
                raise ValueError(
                    f"{family!r} batch runner returned {len(batch_runs)} results for "
                    f"{len(indexed_requests)} requests"
                )
            for (index, _), run in zip(indexed_requests, batch_runs, strict=True):
                ordered_runs[index] = run
            continue
        for index, request in indexed_requests:
            resolved = request.resolve()
            study.activate(ExecutionTier(resolved.spec["execution_tier"]))
            ordered_runs[index] = resolved.run()

    if any(run is None for run in ordered_runs):
        raise RuntimeError("model execution did not produce a result for every request")
    runs = tuple(run for run in ordered_runs if run is not None)
    hashes = [prediction.hash for run in runs for prediction in run.predictions]
    catalog_rows = study.predictions.table(include_preview=True).filter(
        pl.col("prediction_hash").is_in(hashes)
    )
    diagnostics = tuple(
        {"status": "completed", "training_hash": run.training.hash, **run.diagnostics}
        for run in runs
    )
    return ModelExecution(runs, catalog_rows, diagnostics)


def _copy_row(
    source: sqlite3.Connection,
    destination: sqlite3.Connection,
    table: str,
    where: str,
    params: tuple[Any, ...],
) -> None:
    def quoted(column: str) -> str:
        return '"' + column.replace('"', '""') + '"'

    source_tables = {
        row[0]
        for row in source.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    if table not in source_tables:
        return
    source_columns = [row[1] for row in source.execute(f"PRAGMA table_info({table})")]
    destination_columns = {row[1] for row in destination.execute(f"PRAGMA table_info({table})")}
    columns = [column for column in source_columns if column in destination_columns]
    rows = source.execute(
        f"SELECT {', '.join(quoted(column) for column in columns)} FROM {table} WHERE {where}",
        params,
    ).fetchall()
    if not rows:
        return
    destination.executemany(
        f"INSERT OR IGNORE INTO {table} ({', '.join(quoted(column) for column in columns)}) "
        f"VALUES ({', '.join('?' for _ in columns)})",
        rows,
    )


def _import_released_prediction(study: Study, prediction: PredictionResult) -> None:
    if prediction.origin != "released":
        return
    source_path = prediction.root / "run_log" / "registry.db"
    prediction_record = prediction.registry_record()
    training_hash = prediction_record["training_hash"]
    with closing(sqlite3.connect(f"file:{source_path}?mode=ro&immutable=1", uri=True)) as source:
        destination = _open_registry(study.root)
        try:
            destination.execute("BEGIN IMMEDIATE")
            _copy_row(source, destination, "training_runs", "training_hash = ?", (training_hash,))
            _copy_row(
                source,
                destination,
                "prediction_sets",
                "prediction_hash = ?",
                (prediction.hash,),
            )
            for table in ("prediction_coverage", "prediction_metrics", "fold_metrics"):
                _copy_row(
                    source,
                    destination,
                    table,
                    "prediction_hash = ?",
                    (prediction.hash,),
                )
            destination.executemany(
                "INSERT OR IGNORE INTO overlay_references "
                "(result_hash, result_kind, source_root, created_at) VALUES (?,?,?,?)",
                [
                    (training_hash, "training", str(prediction.root), _utc_now()),
                    (prediction.hash, "prediction", str(prediction.root), _utc_now()),
                ],
            )
            destination.commit()
        except Exception:
            destination.rollback()
            raise
        finally:
            destination.close()


def _validate_selection(study: Study, predictions: pl.DataFrame) -> list[PredictionResult]:
    resolved = _resolve_authoritative_selection(
        study,
        predictions,
        kind="prediction",
        canonical=False,
    )
    if not all(isinstance(result, PredictionResult) for result in resolved):
        raise RuntimeError("prediction selection resolved a non-prediction result")
    return list(resolved)


def _resolve_backtest_plan(
    study: Study,
    *,
    predictions: pl.DataFrame,
    signal: dict[str, Any],
    prices: pl.DataFrame | None,
    allocation: dict[str, Any] | None,
    risk: dict[str, Any] | None,
    costs: dict[str, Any] | None,
    chapter: str | None,
    execution_mode: str | None,
    decision: DecisionArtifact | None,
) -> tuple[BacktestPlan, tuple[_ResolvedBacktest, ...]]:
    resolved_predictions = _validate_selection(study, predictions)
    if decision is not None and len(resolved_predictions) != 1:
        raise ValueError("one decision artifact requires exactly one selected prediction")
    tiers = {ExecutionTier(prediction.execution_tier) for prediction in resolved_predictions}
    if len(tiers) != 1:
        raise ValueError("one backtest plan cannot mix canonical and preview predictions")
    tier = tiers.pop()
    resolved: list[_ResolvedBacktest] = []
    for prediction in resolved_predictions:
        strategy = study.strategy(
            prediction=prediction,
            signal=signal,
            decision=decision,
            allocation=allocation,
            risk=risk,
            costs=costs,
            chapter=chapter,
            execution_mode=execution_mode,
        )
        spec = strategy.resolve(prices=prices)
        serializable = serializable_backtest_spec(spec)
        backtest_hash = backtest_hash_from_parts(
            prediction.hash,
            serializable,
            identity_version=spec.get("identity_version"),
        )
        member = PlannedBacktest(
            training_hash=str(prediction.registry_record()["training_hash"]),
            prediction_hash=prediction.hash,
            backtest_hash=backtest_hash,
            spec_json=canonical_json(serializable),
        )
        resolved.append(_ResolvedBacktest(member, prediction, strategy))
    plan = BacktestPlan(tuple(item.member for item in resolved), tier)
    return plan, tuple(resolved)


def plan_backtests(
    study: Study,
    *,
    predictions: pl.DataFrame,
    signal: dict[str, Any],
    prices: pl.DataFrame | None = None,
    allocation: dict[str, Any] | None = None,
    risk: dict[str, Any] | None = None,
    costs: dict[str, Any] | None = None,
    chapter: str | None = None,
    execution_mode: str | None = None,
    decision: DecisionArtifact | None = None,
) -> BacktestPlan:
    # 中文说明
    # 解析每一项预期回测的标识，全程不执行回测，也不写入回测结果。
    """Resolve every expected backtest identity without executing or writing one."""
    plan, _ = _resolve_backtest_plan(
        study,
        predictions=predictions,
        signal=signal,
        prices=prices,
        allocation=allocation,
        risk=risk,
        costs=costs,
        chapter=chapter,
        execution_mode=execution_mode,
        decision=decision,
    )
    return plan


def run_backtests(
    study: Study,
    *,
    predictions: pl.DataFrame,
    signal: dict[str, Any],
    prices: pl.DataFrame | None = None,
    allocation: dict[str, Any] | None = None,
    risk: dict[str, Any] | None = None,
    costs: dict[str, Any] | None = None,
    chapter: str | None = None,
    execution_mode: str | None = None,
    decision: DecisionArtifact | None = None,
    population_name: str | None = None,
    supersedes: str | None = None,
) -> BacktestExecution:
    # 中文说明
    # ``supersedes`` 指明此次运行将取代 ``population_name`` 的哪一代。
    #
    # 如果名称已存在而成员名单不同，调用方必须指出要取代哪一代，否则请求会被拒绝，错误信息会给出相应的哈希。如果该名称的成员没有变化，传入这个参数不会产生影响，因为程序在检查前就已返回现有总体。如果名称尚不存在，传入该参数也会被拒绝，因为第一代没有可供取代的前代。
    """``supersedes`` names the generation of ``population_name`` this run replaces.

    A name that already exists with a different member list is refused unless the caller
    says which generation it is replacing, and the refusal prints the hash. Passing it for a
    name whose members have not changed is a no-op: the existing population is returned
    before the check. Passing it for a name that does not exist yet is refused, because a
    first generation supersedes nothing.
    """
    study.require_writable()
    if not isinstance(predictions, pl.DataFrame):
        raise TypeError("run_backtests requires a Polars prediction catalog selection")
    plan, resolved = _resolve_backtest_plan(
        study,
        predictions=predictions,
        signal=signal,
        prices=prices,
        allocation=allocation,
        risk=risk,
        costs=costs,
        chapter=chapter,
        execution_mode=execution_mode,
        decision=decision,
    )
    population = None
    canonical_decision = decision is None or decision.canonical
    if plan.execution_tier is ExecutionTier.CANONICAL and canonical_decision:
        ordered_hashes = tuple(sorted(plan.expected_hashes))
        if population_name is None:
            suffix = compute_hash(canonical_json({"members": list(ordered_hashes)}))
            population_name = f"backtests-{suffix}"
        population = OfficialPopulation.create(
            study,
            name=population_name,
            member_kind="backtest",
            members=ordered_hashes,
            supersedes=supersedes,
        )
    elif population_name is not None:
        ancestry = "preview" if plan.execution_tier is ExecutionTier.PREVIEW else "exploratory"
        raise ValueError(f"{ancestry} backtests cannot create an official population")
    for item in resolved:
        _import_released_prediction(study, item.prediction)

    results = []
    diagnostics = []
    for item in resolved:
        try:
            existing = Result.open(
                study,
                item.member.backtest_hash,
                include_preview=plan.execution_tier is ExecutionTier.PREVIEW,
            )
        except KeyError:
            existing = None
        if isinstance(existing, BacktestResult) and existing.complete:
            result = existing
            status = "reused"
        else:
            result = item.strategy.run(prices=prices)
            status = "completed"
        if result.hash != item.member.backtest_hash:
            raise RuntimeError(
                "backtest execution returned an identity different from its plan: "
                f"{item.member.backtest_hash} -> {result.hash}"
            )
        results.append(result)
        diagnostics.append(
            {
                "status": status,
                "prediction_hash": item.prediction.hash,
                "backtest_hash": result.hash,
            }
        )
    if population is not None:
        population.require_complete()
    result_hashes = [result.hash for result in results]
    catalog_rows = study.backtests.table(include_preview=True).filter(
        pl.col("backtest_hash").is_in(result_hashes)
    )
    return BacktestExecution(tuple(results), catalog_rows, tuple(diagnostics), population)


def prediction_hashes_from_specs(specs: Iterable[dict[str, Any]]) -> tuple[str, ...]:
    # 中文说明
    # 仅根据规格，将已经声明的检查点映射为预测标识。
    #
    # 这里只需规格。如果改为接收解析完毕的请求对象，就得让所有对象同时驻留内存；而已解析的线性模型请求又持有解析时用到的、准备完毕的分折集合。在 `us_equities_panel` 上，一套分折实测占用 90 GB，这个程序可用的机器都无法同时解析所声明的十六项配置。通过规划可以得到相同的规格，又不必保留这些数组。
    """Project declared checkpoints to prediction identities, from specifications alone.

    A specification is all this needs. Taking resolved request objects instead forces every one of
    them to exist at the same moment, and a resolved linear request holds the prepared folds it
    was resolved against: on `us_equities_panel` one fold set measures 90 GB, so the sixteen
    declared configurations cannot be resolved together on any machine this program runs on.
    Planning produces the same specifications without retaining the arrays.
    """
    hashes = []
    for spec in specs:
        computation = spec.get("computation", spec)
        identity = training_hash_from_spec(spec)
        for checkpoint in computation["checkpoint_schedule"]:
            hashes.append(
                prediction_hash_from_parts(
                    identity,
                    checkpoint["value"],
                    "validation",
                    checkpoint_kind=checkpoint["kind"],
                    identity_version=spec["identity_version"],
                )
            )
    if len(hashes) != len(set(hashes)):
        raise ValueError("declared request population contains duplicate prediction identities")
    return tuple(hashes)


def expected_prediction_hashes(
    resolved_requests: Iterable[ResolvedModelRequest],
) -> tuple[str, ...]:
    # 中文说明
    # 将已声明的检查点映射为它们将产生的验证集预测标识。
    #
    # 标识完全根据已解析的规格算出，因此可以在任何拟合发生*之前*求得。正式运行也就能够预先声明整个预期总体，完成后再按这份声明逐项核对。
    """Project declared checkpoints to the validation prediction identities they will produce.

    Computed from the resolved specification alone, so it can be evaluated *before* anything is
    fitted. That is what lets a canonical run state its whole expected population up front and be
    held to it afterwards.
    """
    return prediction_hashes_from_specs(request.spec for request in resolved_requests)


def require_resolved_requests_cover_the_catalog(
    request_catalog: pl.DataFrame,
    resolved: Iterable[ResolvedModelRequest],
) -> None:
    # 中文说明
    # 如果构建快照的已解析请求集合与预先声明的目录不一致，则拒绝该快照。
    #
    # 同时提供 ``resolved_requests`` 和 ``request_catalog`` 是为了避免重复解析。解析一个依赖数据的惩罚参数就要准备全部分折，大型面板无法承受在规划阶段做一遍、运行阶段再做一遍。这种传参方式不应被用来缩小总体。但仅看调用本身无法区分这两种用途，因为总体是按已解析的集合声明的。如果只传一部分，也会沿用完整目录的名称生成快照，随后报告为完整。
    #
    # ``require_complete`` 发现不了这一问题。它拿总体与刚声明的成员比对，部分集合当然完全符合自己的声明。总体决定了比较的范围，胜出的是其中验证集回测夏普比率最高的配置。因此，漏掉一个配置不仅意味着没有报告它，还意味着它被剔出了竞争，最终从剩余配置中挑选赢家。结果内部一致、成员齐全、哈希正确，但它回答的问题比名称所声称的范围要小。
    #
    # 应逐项比较两边的 ``family``/``label``/``config_name`` 三元组。只比较数量无法发现大小相同、标签却不同的目录，而它们定义的是两场不同的比较。
    """Refuse a snapshot built from a resolved set that is not the declared catalog.

    Supplying ``resolved_requests`` beside a ``request_catalog`` is how a caller avoids
    resolving twice - resolving a data-dependent penalty prepares every fold, so a large
    panel cannot afford to do it once for the plan and again for the run. It is not a way
    to narrow what the population contains, and nothing else distinguishes the two uses:
    the population is declared from the resolved set, so a partial one snapshots under the
    catalog's name and reports complete.

    ``require_complete`` cannot catch that. It measures the population against the members
    it just declared, which a partial set satisfies exactly. A population is the definition
    of a comparison - selection is best validation backtest Sharpe across it - so every
    configuration the resolved set omitted is not merely unreported, it is removed from the
    competition, and the winner is chosen from the survivors. The result is internally
    consistent, complete, correctly hashed, and the answer to a smaller question than its
    name claims.

    Both ``family``/``label``/``config_name`` triples are compared, not counts: a catalog of
    the same size drawn from different labels is a different comparison.
    """
    declared = set(request_catalog.select("family", "label", "config_name").unique().iter_rows())
    submitted = {
        (request.family, request.spec["label"], request.spec.get("config_name"))
        for request in resolved
    }
    if submitted != declared:
        missing = sorted(declared - submitted)
        extra = sorted(submitted - declared)
        raise ValueError(
            f"resolved requests do not match the declared catalog: missing={missing}, extra={extra}"
        )


def snapshot_official_models(
    study: Study,
    resolved_requests: Iterable[ResolvedModelRequest],
    *,
    population_name: str,
    supersedes: str | None = None,
) -> OfficialPopulation:
    # 中文说明
    # 在任何成员开始执行之前，先记录所有预期的正式预测标识。
    """Record every expected canonical prediction identity before any member executes."""
    resolved = tuple(resolved_requests)
    if any(request.spec["execution_tier"] != "canonical" for request in resolved):
        raise ValueError("official model populations require canonical requests")
    return OfficialPopulation.create(
        study,
        name=population_name,
        member_kind="prediction",
        members=expected_prediction_hashes(resolved),
        supersedes=supersedes,
    )


def run_official_model_subset(
    study: Study,
    resolved_requests: Iterable[ResolvedModelRequest | ModelRequest],
    *,
    population: OfficialPopulation | str,
    expected: Iterable[str] | None = None,
    require_population_complete: bool = False,
) -> tuple[ModelExecution, OfficialPopulation]:
    # 中文说明
    # 执行此前由整个案例的正式总体所声明的成员。
    #
    # `expected` 是预先声明的预测集合。请求已解析时，可以据此推导；尚未解析时，由调用方传入。未解析的请求必须先经过解析才能给出自己的标识，大型面板恰恰负担不起同时对每一项配置做这样的工作。
    """Execute members a case-wide official population already declared.

    `expected` is the declared prediction set. It is derived from the requests when they are
    resolved, and passed in when they are not - an unresolved request cannot state its identity
    without resolving, which is exactly what a large panel cannot afford to do for every
    configuration at once.
    """
    resolved = tuple(resolved_requests)
    tiers = {
        request.spec["execution_tier"]
        if isinstance(request, ResolvedModelRequest)
        else request.execution_tier.value
        for request in resolved
    }
    if tiers != {"canonical"}:
        raise ValueError("official model subsets require canonical requests")
    if isinstance(population, str):
        population = OfficialPopulation.one(study, name=population)
    elif population.study != study:
        raise ValueError("official model population belongs to another study")
    if expected is None:
        unresolved = [
            request for request in resolved if not isinstance(request, ResolvedModelRequest)
        ]
        if unresolved:
            # `expected_prediction_hashes` 会读取 `request.spec`，而只有已经解析的请求才有该属性。在此说明原因，比让程序深入三层调用后才抛出 AttributeError 更有帮助。
            raise ValueError(
                "unresolved model requests cannot state their expected predictions; "
                "pass `expected` or resolve the requests first"
            )
        expected = expected_prediction_hashes(resolved)
    expected = tuple(expected)
    undeclared = sorted(set(expected) - set(population.members))
    if undeclared:
        raise ValueError(f"model subset contains undeclared predictions: {undeclared}")
    execution = run_models(study, requests=resolved)
    actual = tuple(prediction.hash for run in execution.runs for prediction in run.predictions)
    if set(actual) != set(expected) or len(actual) != len(expected):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise RuntimeError(f"model population mismatch: missing={missing}, extra={extra}")
    if require_population_complete:
        population.require_complete()
    return execution, population


def run_official_models(
    study: Study,
    requests: ModelPlan | Iterable[ModelRequest | ResolvedModelRequest],
    *,
    population_name: str,
    supersedes: str | None = None,
) -> tuple[ModelExecution, OfficialPopulation]:
    # 中文说明
    # 为一个完整的正式模型总体建立快照，执行并验证结果。
    #
    # 在第一次拟合前就写入总体。如果某次运行产生的预测集合与声明不符，程序会报错，避免悄然发布碰巧算出的那组结果。这是模型执行笔记本用于正式运行的入口。
    #
    # 对于尚未解析的请求，先做规划，再以未解析状态交给批量运行器。在大型面板上，这样做的优势比从前更有条件。**只要一套分折能放进缓存预算**，预先解析每一个请求，既不会让各配置重复做共享计算，也不会让每个配置都持有一份数组副本。`_load_inputs` 保存当前标签的面板（`case_studies/utils/linear.py`），`prepare_standardized_folds` 保存已准备好的分折集合（`case_studies/utils/folds.py`）。这样，对同一标签遍历配置网格只需读取一次面板，每折也只构建一次，所有已解析请求引用相同的数组。在 `fx_pairs/fwd_ret_5d` 的冷缓存测试中，无论运行一个、两个还是六个配置，都只加载一次数据集、构建八个分折；所有配置引用的也确实是相同的分折对象。
    #
    # 在生产规模下，重要的限制正是这份预算。`holds_in_memory` 只会接受大小不超过 `memo_budget_bytes`（默认 8 GB）的分折集合。如果准备完毕的分折超出上限，每个配置都要重新构建一份，而且只要对应的已解析请求仍然存活，那份副本就不会释放。这种面板上的逐请求处理正是会将资源需求成倍放大的路径，也是批量运行器要解决的问题。此时采用规划路径是实际需要。
    #
    # 即使分折可以放进预算，两条路径在构建时机和驻留时间上仍有不同。规划用占位分折计算标识，实际准备留给运行器。运行器在外层遍历分折、内层遍历配置，因此每套分折只需驻留一轮，无须一直保留到所有已解析请求都被释放。无论怎样执行，运行前声明的都是相同的标识，之后进行的也是相同的拟合；`pre_run_gate.py` 会核对两条路径所得标识是否一致。
    #
    # 如果笔记本为展示即将拟合的内容已经建立了 :class:`ModelPlan`，则直接传入计划本身。若改为传入其请求，就要重复规划。大型面板的规划并非没有成本，例如，为了解析一个依赖数据的惩罚参数，就得准备全部分折。
    #
    # 两条路径均只根据 ``requests`` 声明总体，此处没有第二份独立声明说明该名称该包含什么。因此，两条路径本身都无法区分完整提交和部分提交。如果调用方已加载一个事先声明的目录，又另外传入一组已解析请求，就有了第二份依据。这时要在写快照前用 :func:`require_resolved_requests_cover_the_catalog` 核对两者。
    """Snapshot, execute and verify one complete canonical model population.

    The population is written before the first fit, so a run that produces a different set of
    predictions than it declared fails rather than quietly publishing the set it happened to
    produce. This is the canonical entry point for a model-execution notebook.

    Unresolved requests are planned rather than resolved, and then handed to the batch runner
    still unresolved. What that is worth on a large panel is narrower than it was. Resolving
    every request up front repeats neither the shared work nor a copy of it per configuration
    **while the fold set fits the memo budget**: `_load_inputs` holds the panel for the label
    being resolved (`case_studies/utils/linear.py`) and `prepare_standardized_folds` holds the
    prepared fold set (`case_studies/utils/folds.py`), so a grid of configurations over one
    label reads the panel once, builds each fold once, and every resolved request references
    the same arrays. Measured on `fx_pairs/fwd_ret_5d` with a cold cache: one dataset load and
    eight folds built, flat at one, two and six configurations, and the same fold objects
    behind all of them.

    The budget is the qualification that matters at production width. `holds_in_memory` admits
    a fold set only up to `memo_budget_bytes` (8 GB by default), so a panel whose prepared folds
    exceed it is rebuilt per configuration and each copy stays alive as long as the resolved
    request holding it. On such a panel the per-request path is the multiplier the batch runner
    exists to avoid, and the plan path is not a preference.

    What remains is when the folds are built and how long they stay alive: planning computes the
    identities from placeholder folds and leaves preparation to the runner, which walks folds on
    the outside and configurations on the inside, so a fold set is live for one pass rather than
    for as long as the resolved requests are held. The declaration is unchanged either way: the
    same identities are written down before the same fits happen, and `pre_run_gate.py` checks
    that the two paths agree on them.

    A notebook that already built a :class:`ModelPlan` to show what it is about to fit passes the
    plan itself. Passing its requests instead would plan a second time, and planning a large panel
    is not free: resolving a data-dependent penalty prepares every fold to do it.

    Both paths declare the population from ``requests`` and from nothing else, so neither can tell
    a complete submission from a partial one - there is no second statement here of what the name
    is supposed to contain. A caller that holds one, because it loaded a declared catalog and
    passes a separately resolved set beside it, checks the two against each other with
    :func:`require_resolved_requests_cover_the_catalog` before the snapshot is written.
    """
    if isinstance(requests, ModelPlan):
        if requests.study != study:
            raise ValueError("model plan belongs to another study")
        submitted = requests.requests
        plan: ModelPlan | None = requests
    else:
        submitted = tuple(requests)
        plan = None
    unresolved = tuple(request for request in submitted if isinstance(request, ModelRequest))
    if len(unresolved) == len(submitted):
        if plan is None:
            plan = plan_models(study, requests=list(unresolved))
        if plan.execution_tier is not ExecutionTier.CANONICAL:
            raise ValueError("official model populations require canonical requests")
        population = plan.create_population(name=population_name, supersedes=supersedes)
        return run_official_model_subset(
            study,
            submitted,
            population=population,
            expected=plan.expected_prediction_hashes,
            require_population_complete=True,
        )

    resolved = tuple(
        request.resolve() if isinstance(request, ModelRequest) else request for request in submitted
    )
    population = snapshot_official_models(
        study, resolved, population_name=population_name, supersedes=supersedes
    )
    return run_official_model_subset(
        study,
        resolved,
        population=population,
        require_population_complete=True,
    )


def run_model_population(
    study: Study,
    requests: ModelPlan | Iterable[ModelRequest | ResolvedModelRequest],
    *,
    population_name: str,
    supersedes: str | None = None,
) -> tuple[ModelExecution, OfficialPopulation | PreviewPopulation]:
    # 中文说明
    # 在请求所声明的执行层级中，运行一个模型总体。
    #
    # 两个层级都会在首次拟合前声明完整的预期预测集合。如果实际产出的集合不同，就判定运行失败。耗时很长的正式运行结束时，这项检查尤其可能发现错误，因此预览也必须演练同一项检查。
    #
    # 差别在于运行结束后这份声明有什么用途。正式运行会登记一个不可变的总体，供下游工作绑定。预览运行是在一次性工作区中针对缩小的范围算出的结果，:class:`OfficialPopulation` 按设计拒绝接纳这种成员。因此，预览仅用声明核验结果，之后随工作区一同丢弃。
    #
    # 所有执行模型的笔记本都调用此处，无须自己根据层级分支。既可以传入请求，也可以传入由这些请求建立的 :class:`ModelPlan`。如果笔记本会在运行前展示计划，就传入计划本身，使面板只需规划一次。
    #
    # ``supersedes`` 指明本次运行将取代哪个总体哈希。总体由预测标识组成。只要训练标识变化，无论是改动某个估计器参数，还是更改备选配置清单，都会在同一名称下产生不同的总体。如果不说明新快照取代哪一个，:class:`OfficialPopulation` 就会拒绝写入。按修正后的 ``max_bin`` 重新拟合九组 GBM 参数扫描，正是这种情况。成员所用的配置还是那些配置，预测已经不同，只有版本沿革记载了它们各属于哪一代。此参数仅用于正式层级。
    """Execute one model population in whichever tier its requests declare.

    Both tiers declare the whole expected set of predictions before the first fit and fail if the
    run produces a different one, which is the check most likely to catch a mistake at the end of
    a long canonical run and therefore the one a preview must rehearse.

    They differ in what the declaration is worth afterwards. A canonical run registers an
    immutable population that downstream work binds to. A preview's is a reduced result computed
    in a throwaway workspace, and :class:`OfficialPopulation` refuses such a member by design, so
    the preview gets a declaration that verifies and is then discarded with its workspace.

    Every model-execution notebook calls this rather than branching on the tier itself. It takes
    either the requests or the :class:`ModelPlan` built from them; a notebook that shows its plan
    before running passes the plan, so the panel is planned once rather than twice.

    ``supersedes`` names the population hash this run replaces. A population is the set of
    prediction identities, so anything that moves a training identity - a changed estimator
    parameter as much as a changed configuration menu - produces a different population under the
    same name, and :class:`OfficialPopulation` refuses to write it without being told which
    snapshot it supersedes. Refitting the nine GBM sweeps on a corrected ``max_bin`` is exactly
    that case: the members are the same configurations, the predictions are not, and the lineage
    is the only record of which is which. Canonical tier only.
    """
    if isinstance(requests, ModelPlan):
        if requests.study != study:
            raise ValueError("model plan belongs to another study")
        plan = requests
        submitted = requests.requests
    else:
        plan = None
        submitted = tuple(requests)
    if not submitted:
        raise ValueError("run_model_population requires at least one request")
    tiers = {
        ExecutionTier(
            request.spec["execution_tier"]
            if isinstance(request, ResolvedModelRequest)
            else request.execution_tier
        )
        for request in submitted
    }
    if len(tiers) != 1:
        raise ValueError(
            f"one population cannot mix execution tiers: {sorted(t.value for t in tiers)}"
        )
    tier = tiers.pop()

    if tier is ExecutionTier.CANONICAL:
        return run_official_models(
            study,
            requests if isinstance(requests, ModelPlan) else submitted,
            population_name=population_name,
            supersedes=supersedes,
        )

    if supersedes is not None:
        # 预览总体会随工作区一同丢弃，没有可供延伸的版本沿革。如果在这里接受该参数，调用方可能误以为某个快照已被取代，但实际上没有留下任何记录。
        raise ValueError("preview populations cannot supersede a snapshot")
    if study.output_root is None:
        raise ValueError("preview execution requires an isolated workspace")
    for request in submitted:
        if isinstance(request, ResolvedModelRequest):
            # 已解析的规格将缩减范围的设置放在 ``computation`` 中，使其参与标识计算。预览结果和正式结果绝不能得到相同的哈希。
            reductions = request.spec.get("computation", {}).get("preview_reductions")
        else:
            reductions = request.preview_reductions
        if not reductions:
            raise ValueError("preview execution requires every request to declare its reductions")

    if plan is not None:
        # 直接执行计划本身，而不是逐个执行计划中的请求。此前，在这里逐个解析请求会丢弃计划携带的数据，
        # 并为每个配置重新加载一次建模数据集。在 nasdaq100_microstructure 分钟级面板数据上，
        # 实测每次加载耗时 ~12.5s，一棵树都还没开始训练，就已耗尽预览的全部时间预算。
        # 此外，每个配置还要在内存中保留一套准备好的交叉验证折。
        # `run_official_models` 说明了正式执行分支为何将尚未解析的请求交给批处理执行器，
        # 其中既有重复加载的时间开销，也有逐配置保留数据的内存开销。
        # 预览分支虽与正式执行分支位于同一函数中，此前却已偏离了这一做法。
        declared = plan.expected_prediction_hashes
        execution = plan.run()
    else:
        resolved = tuple(
            request.resolve() if isinstance(request, ModelRequest) else request
            for request in submitted
        )
        declared = expected_prediction_hashes(resolved)
        execution = run_models(study, requests=resolved)
    produced = tuple(prediction.hash for run in execution.runs for prediction in run.predictions)
    if set(produced) != set(declared) or len(produced) != len(declared):
        missing = sorted(set(declared) - set(produced))
        extra = sorted(set(produced) - set(declared))
        raise RuntimeError(f"model population mismatch: missing={missing}, extra={extra}")
    return execution, PreviewPopulation(name=population_name, members=declared)
