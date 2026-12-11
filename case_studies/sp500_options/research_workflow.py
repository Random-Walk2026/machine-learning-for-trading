# 中文说明
# 供读者使用的标普 500 期权交易决策与回测流程。
"""Reader-facing S&P 500 option decision and backtest workflow."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from case_studies.research import (
    BacktestResult,
    DecisionArtifact,
    OfficialPopulation,
    PredictionResult,
    ResolvedModelRequest,
    Result,
    Study,
    plan_backtests,
    require_resolved_requests_cover_the_catalog,
    run_models,
)
from case_studies.research.execution import ModelExecution
from case_studies.research.strategy import strategy_warmup_periods
from case_studies.sp500_options._htm_backtest import (
    _apply_cohort_allocator,
    _select_cohorts,
    option_contract_source_identity,
    option_data_paths,
    option_source_identity,
    prime_option_lifecycle,
)
from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.backtest_loaders import load_backtest_prices_for
from case_studies.utils.backtest_runner import (
    apply_universe_filter,
    normalize_prediction_columns,
)
from case_studies.utils.registry import prediction_hash_from_parts
from case_studies.utils.runtime import source_commit
from utils.modeling import load_configs
from utils.paths import REPO_ROOT

CASE_STUDY = "sp500_options"
PRIMARY_LABEL = "ret_to_expiry"
ALL_LABELS = (PRIMARY_LABEL,)


@dataclass(frozen=True)
class OptionBacktestExecution:
    results: tuple[BacktestResult, ...]
    catalog_rows: pl.DataFrame
    population: OfficialPopulation | None


def _dl_config() -> dict[str, Any]:
    setup = yaml.safe_load(
        (REPO_ROOT / "case_studies" / CASE_STUDY / "config" / "setup.yaml").read_text()
    )
    return (setup.get("modeling") or {}).get("dl") or {}


def published_dl_device() -> str:
    # 中文说明
    # 已发布的深度学习模型集合在拟合时使用的设备。
    #
    # 从 `modeling.dl.device` 读取设备，不检查本机是否有该设备，因为这里要确认的是
    # 集合中模型的实际拟合设备，而非本机可用的设备。读者在 CPU 上重新拟合时，
    # 两者恰好不同，08、09、09a 和 09b 中的集合名称检查
    # 正是为了识别这种情况。
    """The device the published deep-learning populations were fitted on.

    Read from `modeling.dl.device` without checking whether that device is present, because
    this answers what the population holds rather than what this machine can run. The two
    differ exactly when a reader on a CPU refits, which is the case the population-name guard
    in 08, 09, 09a and 09b exists to catch.
    """
    declared = _dl_config().get("device")
    if not declared:
        raise ValueError(
            f"case_studies/{CASE_STUDY}/config/setup.yaml declares no modeling.dl.device, "
            "so there is no published device for the fitted populations to be checked against"
        )
    device = str(declared).lower()
    return "cuda" if device == "gpu" else device


def declared_dl_device(requested: str | None = None) -> str:
    # 中文说明
    # 按序列模型的共用约定确定本次拟合使用的设备。
    #
    # 从 `modeling.dl.device` 读取设备，避免在各笔记本中分别定义常量。08、
    # 09、09a 和 09b 的拟合共用同一标识空间，同一设备抄写四遍，
    # 就有四次引入不一致的机会。`requested` 是笔记本的 DEVICE 参数，留空
    # 表示“使用案例中声明的设备”。
    #
    # `resolve_dl_device` 会拒绝未声明的设备，也会在指定的 GPU 不存在时拒绝运行，
    # 而不会回退到 CPU。设备是训练标识的一部分，静默回退会把拟合结果
    # 登记在与实际训练不符的标识下。
    """The device this run fits on, resolved through the shared sequence contract.

    Reads `modeling.dl.device` rather than letting each notebook carry its own constant: 08,
    09, 09a and 09b fit into one identity space, and four transcriptions of one device are
    four chances for them to disagree. `requested` is the notebook's DEVICE parameter, empty
    meaning "use what the case study declared".

    `resolve_dl_device` refuses an undeclared device and refuses a GPU that is not present
    rather than falling back to CPU: the device is inside the training identity, so a silent
    fallback registers a fit under an identity it does not have.
    """
    # 在此处而非模块顶层导入，因为 `case_studies.utils.deep_learning` 会导入
    # torch，而不含 torch 的 `test-unit` 作业会导入本模块。该作业特意排除
    # torch，以免每次提交必做的检查都耗费数 GB。只有深度学习笔记本
    # 调用此函数，而这些笔记本都配有 torch。
    from case_studies.utils.deep_learning import resolve_dl_device

    return resolve_dl_device(_dl_config(), requested)


def open_study(*, execution_tier: str, workspace: str | Path | None = None) -> Study:
    # 中文说明
    # 启动标准重建、将结果写入工作区的标准运行，或供读者使用的预览。
    #
    # 过去只有预览分支会读取 ``workspace``，因此标准运行即使传入了工作区，
    # 也会调用 ``Study.regenerate``，将结果写入已发布的案例目录。程序既不抛出异常，
    # 也不发出警告。调用方从自己指定的工作区读取数据，回测却登记到了别处。
    # 2026-09-15，一次针对私有注册表的演练就这样在已发布的 ``sp500_options`` 存储区中留下了 60 条
    # 配置权重记录和 60 个产物目录。
    #
    # *指定了*工作区的标准运行会执行完全相同的计算，只是改为写入该工作区的根目录。
    # 如果检出的代码没有指向生成产物的符号链接，这也是唯一能执行的标准运行方式。
    # CI 会把测试数据放入工作区，没有可供原地重建的既有产物。
    """Open canonical regeneration, canonical execution into a workspace, or a reader preview.

    ``workspace`` used to be read on the preview branch only, so a canonical run that passed one
    was answered with ``Study.regenerate`` and wrote to the released case directory. It did not
    raise and it did not warn: the caller read from the workspace it asked for and registered its
    backtests somewhere else. On 2026-09-15 a rehearsal run against a private registry left 60
    allocation rows and 60 artifact directories in the published ``sp500_options`` store that way.

    Canonical *with* a workspace is the same full-fidelity computation writing to that root
    instead, which is also the only form a checkout without the generated-artifact symlinks can
    run - CI seeds its fixture into a workspace and has nothing to regenerate over.
    """
    if execution_tier == "canonical":
        if workspace is None:
            return Study.regenerate(CASE_STUDY)
        return Study.open(CASE_STUDY, workspace=Path(workspace).expanduser().resolve())
    if execution_tier != "preview":
        raise ValueError("execution_tier must be canonical or preview")
    if workspace is None:
        raise ValueError("preview execution requires an explicit workspace")
    workspace = Path(workspace).expanduser().resolve()
    generated = tuple(
        REPO_ROOT / "case_studies" / CASE_STUDY / name for name in ("features", "labels", "run_log")
    )
    if all(path.is_symlink() for path in generated):
        workspace.mkdir(parents=True, exist_ok=True)
        shared_config = workspace / "config"
        if not shared_config.exists():
            shared_config.symlink_to(
                REPO_ROOT / "case_studies" / "config", target_is_directory=True
            )
        study = Study(
            case_study=CASE_STUDY,
            root=REPO_ROOT / "case_studies" / CASE_STUDY,
            release_root=REPO_ROOT,
            output_root=workspace,
            read_only=False,
            manifest={
                "schema_version": 1,
                "case_study": CASE_STUDY,
                "baseline_source_commit": source_commit(REPO_ROOT),
                "preview_only": True,
            },
        )
        study.activate(execution_tier)
        return study
    return Study.open(CASE_STUDY, workspace=workspace)


def model_request_catalog(
    family: str,
    *,
    labels: Iterable[str] = ALL_LABELS,
    config_names: Iterable[str] | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 以可查看的 Polars 数据行返回已声明的模型集合。
    """Return the declared model population as visible Polars rows."""
    selected = set(config_names) if config_names is not None else None
    if selected is not None and not selected:
        # 选择列表是调用方传入的，因此应明确指出列表为空。此前继续执行会滤掉所有行，
        # 函数随后报出“<family> 没有已声明的请求”，把调用方传入空列表的问题
        # 错归于该模型族的可选配置。
        raise ValueError("config_names is empty; omit it to request every declared configuration")
    rows = []
    for label in labels:
        for config in load_configs(CASE_STUDY, label, family):
            name = str(config["config_name"])
            if selected is None or name in selected:
                rows.append({"family": family, "label": label, "config_name": name})
    if not rows:
        raise ValueError(f"no declared requests for {family!r}")
    return pl.DataFrame(rows).unique(maintain_order=True)


def resolve_model_requests(
    study: Study,
    request_catalog: pl.DataFrame,
    *,
    execution_tier: str,
    overrides: dict[str, Any] | None = None,
    preview_reductions: dict[str, Any] | None = None,
) -> tuple[ResolvedModelRequest, ...]:
    # 中文说明
    # 通过模型族共用的接口解析可查看的目录行。
    #
    # 三个调用方 `09_deep_learning`、`09a_lstm` 和 `09b_patchtst` 都属于
    # `deep_learning` 模型族，而 `case_studies/utils/deep_learning.py` 既未定义
    # `run_model_requests`，也未定义 `plan_model_requests`。因此 `run_models` 和 `plan_models` 最终都
    # 和本函数一样逐个请求调用 `resolve()`。这里没有可供调用方使用的批处理执行器，
    # 自然也不会漏用。将结果交给 `run_resolved_model_requests`，从调用形式上看像是绕过了
    # 批处理，实际并非如此。
    #
    # 实际使用批处理执行器的三个笔记本 `06_linear`、`07_gbm` 和 `08_tabular_dl`
    # 直接在笔记本内解析请求并调用共用的 `run_model_population`，不经过本函数。
    """Resolve visible catalog rows through the shared family boundary.

    Its three callers - `09_deep_learning`, `09a_lstm`, `09b_patchtst` - are all family
    `deep_learning`, and `case_studies/utils/deep_learning.py` defines neither
    `run_model_requests` nor `plan_model_requests`. So `run_models` and `plan_models` both fall
    through to the same per-request `resolve()` this does, and there is no batch runner for a
    caller here to reach or to miss. Handing the results to `run_resolved_model_requests` is not
    the batch bypass it looks like from the shape of the call.

    The three notebooks that do reach a batch runner - `06_linear`, `07_gbm`, `08_tabular_dl` -
    resolve inline and call the shared `run_model_population` rather than going through here.
    """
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
        ).resolve()
        for row in request_catalog.select(*sorted(required)).iter_rows(named=True)
    )


def run_resolved_model_requests(
    study: Study,
    resolved_requests: Iterable[ResolvedModelRequest],
) -> ModelExecution:
    # 中文说明
    # 执行已解析的请求，不再重新解析其输入。
    """Execute already-resolved requests without re-resolving their inputs."""
    resolved = tuple(resolved_requests)
    if not resolved:
        raise ValueError("resolved model requests cannot be empty")
    execution = run_models(study, requests=resolved)
    expected_rows = sum(len(run.predictions) for run in execution.runs)
    if execution.catalog_rows.height != expected_rows:
        raise RuntimeError("model execution did not return every checkpoint catalog row")
    if execution.catalog_rows.filter(~pl.col("complete")).height:
        raise RuntimeError("model execution returned incomplete prediction rows")
    return execution


def expected_prediction_hashes(
    resolved_requests: Iterable[ResolvedModelRequest],
) -> tuple[str, ...]:
    # 中文说明
    # 将已声明的检查点映射为不可变的验证集预测标识。
    """Project declared checkpoints to immutable validation prediction identities."""
    hashes = []
    for request in resolved_requests:
        computation = request.spec.get("computation", request.spec)
        for checkpoint in computation["checkpoint_schedule"]:
            hashes.append(
                prediction_hash_from_parts(
                    request.identity,
                    checkpoint["value"],
                    "validation",
                    checkpoint_kind=checkpoint["kind"],
                    identity_version=request.spec["identity_version"],
                )
            )
    if len(hashes) != len(set(hashes)):
        raise ValueError("declared request population contains duplicate prediction identities")
    return tuple(hashes)


def run_official_model_catalog(
    study: Study,
    request_catalog: pl.DataFrame,
    *,
    population_name: str,
    resolved_requests: Iterable[ResolvedModelRequest] | None = None,
    supersedes: str | None = None,
) -> tuple[ModelExecution, OfficialPopulation]:
    # 中文说明
    # 为一个完整的标准模型集合创建快照并执行该集合。
    #
    # ``supersedes`` 指定本次运行要替换的集合的哈希值。这个值需由人查阅注册表后
    # 设定，笔记本无法自行推导。它属于快照的一部分，
    # 因此传入它会改变集合标识。重新运行时若提供该值，就会登记一个新集合，
    # 记录它替换了哪个集合，而不会再次登记旧集合。如果同名集合
    # 已经存在且成员发生了变化，未提供该值时，``OfficialPopulation.create``
    # 会拒绝创建并指出所需的哈希值。
    """Snapshot and execute one complete canonical model population.

    ``supersedes`` names the population hash this run replaces, and it is a value a person sets
    after reading the registry rather than one the notebook can derive. It belongs in the
    snapshot, so passing it changes the population identity: a re-run that supplies it registers
    a new population recording what it replaced, not the old one again. Where a population
    already exists under this name and the membership has changed, ``OfficialPopulation.create``
    refuses without it and names the hash required.
    """
    resolved = tuple(resolved_requests or ())
    if not resolved:
        resolved = resolve_model_requests(study, request_catalog, execution_tier="canonical")
    population = snapshot_official_model_catalog(
        study,
        request_catalog,
        population_name=population_name,
        resolved_requests=resolved,
        supersedes=supersedes,
    )
    execution, population = run_official_model_subset(
        study,
        resolved,
        population=population,
        require_population_complete=True,
    )
    return execution, population


def snapshot_official_model_catalog(
    study: Study,
    request_catalog: pl.DataFrame,
    *,
    population_name: str,
    resolved_requests: Iterable[ResolvedModelRequest] | None = None,
    supersedes: str | None = None,
) -> OfficialPopulation:
    # 中文说明
    # 在任何成员开始执行前，为所有预期的标准预测创建快照。
    """Snapshot every expected canonical prediction before any member executes."""
    resolved = tuple(resolved_requests or ())
    if not resolved:
        resolved = resolve_model_requests(study, request_catalog, execution_tier="canonical")
    if any(request.spec["execution_tier"] != "canonical" for request in resolved):
        raise ValueError("official model populations require canonical requests")
    require_resolved_requests_cover_the_catalog(request_catalog, resolved)
    expected = expected_prediction_hashes(resolved)
    return OfficialPopulation.create(
        study,
        name=population_name,
        member_kind="prediction",
        members=expected,
        supersedes=supersedes,
    )


def run_official_model_subset(
    study: Study,
    resolved_requests: Iterable[ResolvedModelRequest],
    *,
    population: OfficialPopulation | str,
    require_population_complete: bool = False,
) -> tuple[ModelExecution, OfficialPopulation]:
    # 中文说明
    # 执行整个案例的正式集合中已声明的成员。
    """Execute members already declared by a case-wide official population."""
    resolved = tuple(resolved_requests)
    if any(request.spec["execution_tier"] != "canonical" for request in resolved):
        raise ValueError("official model subsets require canonical requests")
    if isinstance(population, str):
        population = OfficialPopulation.one(study, name=population)
    elif population.study != study:
        raise ValueError("official model population belongs to another study")
    expected = expected_prediction_hashes(resolved)
    undeclared = sorted(set(expected) - set(population.members))
    if undeclared:
        raise ValueError(f"model subset contains undeclared predictions: {undeclared}")
    execution = run_resolved_model_requests(study, resolved)
    actual = tuple(prediction.hash for run in execution.runs for prediction in run.predictions)
    if set(actual) != set(expected) or len(actual) != len(expected):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise RuntimeError(f"model population mismatch: missing={missing}, extra={extra}")
    if require_population_complete:
        population.require_complete()
    return execution, population


def resolved_model_plan(
    resolved_requests: Iterable[ResolvedModelRequest],
) -> pl.DataFrame:
    # 中文说明
    # 显示每个请求的数据、交叉验证折、检查点及符合条件的样本情况。
    """Show the data, folds, checkpoints, and eligibility for each request."""
    rows = []
    for request in resolved_requests:
        computation = request.spec.get("computation", request.spec)
        expected = request._context.expected_keys
        entity = next(
            (column for column in ("symbol", "product") if column in expected.columns), None
        )
        fold = next((column for column in ("fold", "fold_id") if column in expected.columns), None)
        if entity is None or fold is None:
            raise ValueError("resolved model eligibility has no entity or fold key")
        timestamps = expected.get_column("timestamp")
        rows.append(
            {
                "family": request.family,
                "label": request.spec["label"],
                "config_name": request.spec.get("config_name"),
                "task": (computation.get("task") or {}).get("type", "regression"),
                "feature_count": len(computation.get("feature_names") or []),
                "eligible_entities": expected.get_column(entity).n_unique(),
                "eligible_rows": expected.height,
                "folds": expected.get_column(fold).n_unique(),
                "validation_start": timestamps.min(),
                "validation_end": timestamps.max(),
                "checkpoints": len(computation["checkpoint_schedule"]),
                "execution_tier": request.spec["execution_tier"],
                "training_hash": request.identity,
            }
        )
    return pl.DataFrame(rows).sort("label", "family", "config_name")


def official_prediction_catalog(
    study: Study,
    population_names: Iterable[str],
) -> pl.DataFrame:
    # 中文说明
    # 按名称解析完整的预测集合，返回与其成员精确对应的 Polars 目录行。
    """Resolve named complete prediction populations to exact Polars catalog rows."""
    members = []
    for name in population_names:
        population = OfficialPopulation.one(study, name=name)
        if population.member_kind != "prediction":
            raise ValueError(f"official population {name!r} does not contain predictions")
        members.extend(population.require_complete())
    if len(members) != len(set(members)):
        raise ValueError("official prediction populations overlap")
    catalog = study.predictions.table().filter(pl.col("prediction_hash").is_in(members))
    if catalog.height != len(members) or catalog.filter(~pl.col("complete")).height:
        raise ValueError("official prediction catalog is incomplete")
    return catalog.sort(
        "label",
        "family",
        "config_name",
        "checkpoint_kind",
        "checkpoint_value",
    )


def preview_prediction_candidates(
    study: Study,
    *,
    labels: Iterable[str],
    limit: int,
) -> pl.DataFrame:
    # 中文说明
    # 待回测的预览版验证集预测，每个标签分别设定数量上限。
    #
    # 标准运行可以按名称解析集合，预览运行则不能，因为预览结果
    # 从不纳入这些集合。过去，预览运行会把预测集的哈希值直接写死，
    # 因此 `12_backtest` 只能在刚刚生成这些预测集的工作站上运行。
    # 哈希值取决于具体运行，无法预先声明，所以 CI 会跳过这个笔记本，
    # 不执行它。
    #
    # 现在改用声明式选择，只需指定标签，以及该标签下要用于交易的配置数。
    # 上限分别应用于每个标签，而非整张表，因此排在前面的标签
    # 不会挤占后续标签的名额。sp500_options 目前只声明了一个标签，
    # 如果再声明一个，这样分组仍能保证各标签都有自己的名额。
    #
    # 选择逻辑放在这里，没有直接写在笔记本中，以便笔记本及其测试调用
    # 同一段代码。
    """The preview validation predictions to backtest, capped per label.

    A canonical run resolves named populations, which a preview cannot: preview results
    never enter one. It used to name its prediction sets as literal hashes instead, and
    that is why `12_backtest` could not run anywhere but on the workstation that had just
    produced them - a hash is a property of the run, so nothing could declare one ahead
    of time and the notebook was skipped in CI rather than executed.

    The selection is declarative instead: the label, and how many configurations of it to
    trade. The cap is applied per label rather than to the whole frame, so a later label
    is not left short by whichever one sorts first; sp500_options declares a single label
    today and the grouping is what keeps that true if it declares another.

    This lives here rather than inline in the notebook so the notebook and its test call
    the same code.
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
            f"preview execution found no complete validation predictions for {starved}"
        )
    return candidates


def preview_baseline_candidates(
    study: Study,
    *,
    labels: Iterable[str],
    limit: int,
) -> pl.DataFrame:
    # 中文说明
    # 供下游阶段使用的预览基线回测，每个标签分别设定数量上限。
    #
    # 本函数在下一个阶段起到与 :func:`preview_prediction_candidates` 相应的作用。标准运行
    # 读取指定名称的基线集合，预览运行则读取预览基线阶段刚刚在同一工作区
    # 登记的结果。出于相同的原因，这里按标签选择，
    # 而不按哈希值选择。
    #
    # 上限按模型配置数计算，不按回测行数计算。基线阶段为每个持仓集中度与
    # 每个已保存检查点的组合各登记一行，因此若限制行数，第一个配置的参数网格
    # 就会用掉全部名额，下一阶段拿到的候选名单里就只有一个模型。
    # 这里返回每个入选配置的所有行，因为下游阶段先在配置内部排名，
    # 再跨配置排名。
    """The preview baseline backtests a downstream stage builds on, capped per label.

    The counterpart of :func:`preview_prediction_candidates` one stage on. A canonical run
    reads the named baseline population; a preview reads what the preview baseline stage
    just registered in the same workspace, selected by label rather than by hash for the
    same reason.

    The cap counts model configurations, not backtest rows: the baseline stage registers
    one row per concentration and per saved checkpoint, so a limit applied to rows would
    spend the whole budget on the first configuration's grid and hand the next stage a
    shortlist with one model in it. Every row of each selected configuration is returned,
    because a downstream stage ranks within a configuration before it ranks across them.
    """
    labels = list(labels)
    if not labels:
        raise ValueError("preview baseline selection requires at least one label")
    if limit < 1:
        raise ValueError("preview baseline selection requires a positive limit")
    baselines = (
        study.backtests.table(include_preview=True)
        .filter(
            (pl.col("execution_tier") == "preview")
            & (pl.col("stage") == "signal")
            & pl.col("complete")
            & pl.col("label").is_in(labels)
        )
        .sort("label", "family", "config_name", "backtest_hash")
    )
    selected = []
    for label in labels:
        rows = baselines.filter(pl.col("label") == label)
        if rows.is_empty():
            raise RuntimeError(
                f"preview execution found no complete baseline backtests for {label!r}"
            )
        keep = rows.select("family", "config_name").unique(maintain_order=True).head(limit)
        selected.append(rows.join(keep, on=["family", "config_name"], how="semi"))
    return pl.concat(selected)


def option_decision_dates(
    study: Study,
    prediction_hashes: Iterable[str],
    *,
    prices: pl.DataFrame,
    signal: dict[str, Any],
) -> pl.Series:
    # 中文说明
    # 返回引擎依据这些预测决定入场的每周决策日。
    #
    # 引擎根据传入的预测数据表确定日程，不从合约产物读取。``weekly_friday``
    # 指每个 ISO 周内*这些时间戳*中最后出现的交易日。
    # 因此，如果预测集缺少某个周五，引擎就会在该周周四调仓。
    # 如果从完整的合约产物读取日程，就会选出一个引擎无法交易的
    # 交易日。
    #
    # ``prices`` 和 ``signal`` 取自请求本身，因为引擎排序的是筛选后的数据表。
    # ``resolve_short_straddle_decisions`` 在排序前应用已声明的标的池筛选条件，
    # 该筛选会与价格数据行做半连接，因此可能滤掉某个决策日的全部记录，
    # 使该周最后一个可用交易日提前。
    #
    # 各预测集的日程并不相同。序列模型必须先积累够一个回看窗口的数据才能评分，
    # 因此其预测集缺少最初几周，日程也开始得更晚。
    # 返回的是这些日程的并集，即请求中至少有一个预测集决定入场的所有日期。
    """Return the weekly decision dates the engine will enter on, over these predictions.

    The engine resolves its schedule from the prediction frame it is handed, not from the
    contract artifact: ``weekly_friday`` means the last session present in each ISO week of
    *those* timestamps. A prediction set missing a Friday therefore rebalances on that
    week's Thursday, and a schedule read off the complete artifact would name a session the
    engine cannot trade.

    ``prices`` and ``signal`` are the ones the requests carry, because the frame the engine
    ranks is the filtered one: ``resolve_short_straddle_decisions`` applies the declared
    universe filter before ranking, and that filter is a semi-join against price rows, so it
    can empty a decision date and move that week's last session earlier.

    Prediction sets do not share one schedule. A sequence model needs its lookback window
    before it scores anything, so its first weeks are absent and its schedule starts later.
    The union is returned: every date on which some prediction set in the request enters.
    """
    from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

    schedules: list[pl.Series] = []
    for prediction_hash in prediction_hashes:
        result = Result.open(study, str(prediction_hash), include_preview=True)
        if not isinstance(result, PredictionResult):
            raise TypeError(f"{prediction_hash} is not a prediction result")
        predictions = apply_universe_filter(
            normalize_prediction_columns(result.load()),
            prices,
            CASE_STUDY,
            signal,
            prediction_hash=result.hash,
        )
        timestamps = predictions.get_column("timestamp").cast(pl.Date).unique().sort()
        schedules.append(resolve_rebalance_timestamps(timestamps, "weekly_friday"))
    if not schedules:
        raise ValueError("no prediction set was given to resolve a decision schedule from")
    return pl.concat(schedules).unique().sort()


def option_trade_calendar(decision_dates: pl.Series) -> pl.DataFrame:
    # 中文说明
    # 返回每个候选跨式组合的决策日、入场日和到期日。
    #
    # 在任何排序之前，策略用于选择合约的期权产物中，每个 ``(decision date, symbol)``
    # 组合对应一行。读者可以用这三个日期核对实际交易区间是否就是标签
    # 衡量的区间。决策使用截至决策日收盘的信息，头寸在下一个交易日
    # 收盘时建立，随后一直持有到
    # 合约到期。
    #
    # ``decision_dates`` 是引擎根据实际用于交易的预测确定的日程，
    # 由 :func:`option_decision_dates` 给出。产物为每个交易日都提供了候选组合，
    # 但如果引擎从不依据某个交易日的信号入场，就不会有任何头寸
    # 按该交易日对应的区间持有。
    """Return the decision, entry and expiration date of every candidate straddle.

    One row per ``(decision date, symbol)`` in the option artifact the strategy chooses
    from, before any ranking. The three dates are what a reader needs to check that the
    interval traded is the interval the label measures: the decision uses information up
    to its own session close, the position opens at the next session close, and it is held
    until the contracts expire.

    ``decision_dates`` is the schedule the engine resolved from the predictions it trades,
    from :func:`option_decision_dates`. The artifact carries a candidate for every session,
    and the intervals from the sessions the engine never enters on are not intervals
    anything can hold.
    """
    labels_dir, _raw_options_dir = option_data_paths()
    calendar = pl.read_parquet(labels_dir / "contract_returns.parquet").select(
        pl.col("feature_date").alias("decision_date"),
        "symbol",
        "entry_date",
        "expiration",
    )
    calendar = calendar.filter(
        pl.col("decision_date").is_in(decision_dates.cast(pl.Date).implode())
    )
    if calendar.is_empty():
        raise ValueError("no option candidate falls on a decision date the engine enters on")
    if calendar.n_unique(["decision_date", "symbol"]) != calendar.height:
        raise ValueError("option candidates are not unique by decision date and symbol")
    if calendar.filter(pl.col("entry_date") <= pl.col("decision_date")).height:
        raise ValueError("an option entry does not follow its own decision session")
    if calendar.filter(pl.col("expiration") < pl.col("entry_date")).height:
        raise ValueError("an option expires before it is entered")
    return calendar.sort("decision_date", "symbol")


def paired_sharpe_on_common_support(
    study: Study,
    pairs: pl.DataFrame,
    *,
    include_preview: bool = False,
) -> pl.DataFrame:
    # 中文说明
    # 对每一对回测，取双方实际交易日期的交集，重新计算各自的夏普比率。
    #
    # ``pairs`` 包含 ``baseline_hash`` 和 ``backtest_hash``。如果权重分配器需要
    # 仅用历史数据的校准窗口，那么在首个窗口就绪前的入场日，它没有可用权重，
    # 因此其收益率序列比它所依据的基线序列开始得晚。两者登记的夏普比率
    # 分别按各自的序列计算，直接比较这两个数值，就会把权重分配器的影响
    # 与样本期间的影响混在一起。这里在双方日期的交集上重新计算两个比率，
    # ``n_periods`` 表示比较保留了多少个基线观察期。
    #
    # ``include_preview`` 允许访问预览命名空间，预览运行的回测就保存在其中。
    """Recompute each pair's two Sharpe ratios over the dates both backtests actually traded.

    ``pairs`` carries ``baseline_hash`` and ``backtest_hash``. An allocator that needs a
    prior-only calibration window has no weight for the entry dates before its first one, so
    its return series starts later than the baseline it is built from. The registered Sharpe
    of each is computed over its own series, so comparing the two registered numbers mixes
    the allocator with the period. Both sides are recomputed here over the intersection of
    their dates, and ``n_periods`` says how much of the baseline the comparison kept.

    ``include_preview`` reaches the preview namespace, where a preview run's backtests live.
    """
    from case_studies.utils.backtest_runner import compute_portfolio_metrics

    def _returns(backtest_hash: str) -> pl.DataFrame:
        result = Result.open(study, backtest_hash, include_preview=include_preview)
        if not isinstance(result, BacktestResult):
            raise TypeError(f"{backtest_hash} is not a backtest result")
        frame = pl.read_parquet(
            result.root / "run_log" / "backtest" / backtest_hash / "daily_returns.parquet"
        )
        value = next(
            column for column in ("daily_return", "ret", "return") if column in frame.columns
        )
        return frame.select(
            pl.col("timestamp").cast(pl.Date).alias("timestamp"),
            pl.col(value).cast(pl.Float64).alias("ret"),
        ).unique(subset="timestamp", keep="first")

    cache: dict[str, pl.DataFrame] = {}
    rows = []
    for pair in pairs.iter_rows(named=True):
        baseline_hash, variant_hash = str(pair["baseline_hash"]), str(pair["backtest_hash"])
        for candidate in (baseline_hash, variant_hash):
            if candidate not in cache:
                cache[candidate] = _returns(candidate)
        common = cache[baseline_hash].join(
            cache[variant_hash], on="timestamp", how="inner", suffix="_variant"
        )
        if common.height < 2:
            raise ValueError(
                f"backtests {baseline_hash} and {variant_hash} share fewer than two dates"
            )
        rows.append(
            {
                "backtest_hash": variant_hash,
                "baseline_hash": baseline_hash,
                "baseline_sharpe": compute_portfolio_metrics(
                    common.get_column("ret").to_numpy(),
                    periods_per_year=252,
                    uncertainty=False,
                )["sharpe"],
                "allocation_sharpe": compute_portfolio_metrics(
                    common.get_column("ret_variant").to_numpy(),
                    periods_per_year=252,
                    uncertainty=False,
                )["sharpe"],
                "n_periods": common.height,
                "baseline_periods": cache[baseline_hash].height,
            }
        )
    return pl.DataFrame(rows)


def selected_prediction(study: Study, catalog_row: dict[str, Any]) -> PredictionResult:
    # 中文说明
    # 解析一条已选中的完整预测记录。
    """Resolve one complete selected prediction row."""
    result = Result.open(
        study,
        str(catalog_row["prediction_hash"]),
        include_preview=catalog_row.get("execution_tier") == "preview",
    )
    if not isinstance(result, PredictionResult) or not result.complete:
        raise ValueError("selected catalog row does not identify a complete prediction")
    return result


def resolve_short_straddle_decisions(
    prediction: PredictionResult,
    *,
    prices: pl.DataFrame,
    signal: dict[str, Any],
    allocation: dict[str, Any] | None = None,
    label: str | None = None,
    data_paths: tuple[Path, Path] | None = None,
    option_contract_returns: dict[str, Any] | None = None,
    option_sources: dict[str, Any] | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 根据预测排名确定具体的期权合约及各建仓批次的权重。
    #
    # ``data_paths`` 显式绑定已解析的 ``(labels_dir, raw_options_dir)``，使新进程
    # 重放时能以父进程的输入复现父进程的决策，而不会使用子进程
    # 自行解析出的路径。
    #
    # ``option_contract_returns`` 和 ``option_sources`` 是记录在决策产物
    # ``declared_inputs`` 中的期权产物标识。``research.holdout`` 在留出集预测上重放
    # 已锁定的决策时，会将每项已声明的输入传回本函数，因此本函数必须接受
    # 这些参数。它们只用于核验，不参与计算。期权产物不可变，
    # 因此，如果留出集重放解析出的摘要与锁定时记录的摘要不同，就说明读取了
    # 不同的数据。此时必须报错，不能悄然生成第二个集合。
    """Resolve ranked predictions to exact option contracts and cohort weights.

    ``data_paths`` binds the resolved ``(labels_dir, raw_options_dir)`` explicitly so a clean
    replay reproduces the parent's decisions from the parent's inputs rather than whatever the
    child process would resolve on its own.

    ``option_contract_returns`` and ``option_sources`` are the option-artifact identities recorded
    in the decision artifact's ``declared_inputs``. ``research.holdout`` injects every declared
    input back into this function when it replays a locked decision on the holdout prediction, so
    they must be accepted here. They are checked rather than consumed: the option artifacts are
    immutable, so a holdout replay that resolves a different digest than the lock recorded is
    reading different data and must fail instead of silently producing a second population.
    """
    if prediction.lineage()["training_spec"]["label"] != PRIMARY_LABEL:
        raise ValueError("short-straddle decisions require ret_to_expiry predictions")
    predictions = normalize_prediction_columns(prediction.load())
    predictions = apply_universe_filter(
        predictions,
        prices,
        CASE_STUDY,
        signal,
        prediction_hash=prediction.hash,
    )
    labels_dir, raw_options_dir = option_data_paths() if data_paths is None else data_paths
    if (
        option_contract_returns is not None
        and option_contract_source_identity(labels_dir) != option_contract_returns
    ):
        raise ValueError(
            "locked option contract-return identity does not match the resolved artifact"
        )
    if (
        option_sources is not None
        and option_source_identity(labels_dir, raw_options_dir) != option_sources
    ):
        raise ValueError("locked option source identity does not match the resolved artifacts")
    contract_returns = pl.read_parquet(labels_dir / "contract_returns.parquet")
    decisions = _select_cohorts(
        predictions,
        contract_returns,
        method=str(signal.get("method", "equal_weight_top_k")),
        top_k=int(signal.get("top_k", 20)),
        percentile=float(signal.get("percentile", 90.0)),
        raw_options_dir=raw_options_dir,
    )
    if allocation:
        # 标签随权重分配参数一同传入。共形权重分配器需要预测区间宽度，如果尚无宽度，
        # 生成时就需要标签提供的隔离期。缺少隔离期时，针对该预测集的首个共形
        # 分配请求就会被拒绝，无法进行校准。
        decisions = _apply_cohort_allocator(
            decisions,
            raw_options_dir,
            allocation,
            prediction_hash=prediction.hash,
            label=label,
        )
    fold_columns = [column for column in ("fold", "fold_id") if column in predictions.columns]
    if len(fold_columns) != 1:
        raise ValueError("option predictions require exactly one fold column")
    fold = fold_columns[0]
    fold_by_time = (
        predictions.select("timestamp", fold)
        .unique()
        .group_by("timestamp")
        .agg(pl.col(fold).n_unique().alias("n_folds"), pl.col(fold).first().alias("fold"))
    )
    if fold_by_time.filter(pl.col("n_folds") != 1).height:
        raise ValueError("each option decision timestamp must belong to exactly one fold")
    decisions = decisions.with_columns(
        pl.col("timestamp").cast(fold_by_time.schema["timestamp"])
    ).join(fold_by_time.select("timestamp", "fold"), on="timestamp", how="left")
    if decisions.get_column("fold").null_count():
        raise ValueError("option decisions contain timestamps outside prediction eligibility")
    return decisions.drop("y_score").sort("timestamp", "symbol")


def publish_short_straddle_decisions(
    prediction: PredictionResult,
    *,
    prices: pl.DataFrame,
    signal: dict[str, Any],
    allocation: dict[str, Any] | None = None,
    label: str | None = None,
    canonical: bool = False,
    clean_replay_digest: str | None = None,
) -> DecisionArtifact:
    # 中文说明
    # 发布卖出跨式组合的具体合约及其结算和对冲规则。
    """Publish exact short-straddle contracts with settlement and hedge policy."""
    if signal.get("exit_at_max_days") is not None:
        raise ValueError("short-straddle decisions are hold-to-expiry and cannot declare an exit")
    decisions = resolve_short_straddle_decisions(
        prediction,
        prices=prices,
        signal=signal,
        allocation=allocation,
        label=label,
    )
    return _publish_resolved_short_straddle_decisions(
        prediction,
        decisions=decisions,
        prices=prices,
        signal=signal,
        allocation=allocation,
        canonical=canonical,
        clean_replay_digest=clean_replay_digest,
    )


def _publish_resolved_short_straddle_decisions(
    prediction: PredictionResult,
    *,
    decisions: pl.DataFrame,
    prices: pl.DataFrame,
    signal: dict[str, Any],
    allocation: dict[str, Any] | None,
    canonical: bool,
    clean_replay_digest: str | None,
) -> DecisionArtifact:
    if canonical and clean_replay_digest is None:
        raise ValueError("canonical option decisions require a clean-process replay digest")
    labels_dir, raw_options_dir = option_data_paths()
    contract_identity = option_contract_source_identity(labels_dir)
    source_identity: dict[str, Any] | None = None
    if canonical:
        source_identity = {
            "module": "case_studies.sp500_options.research_workflow",
            "source_digest": hashlib.sha256(
                inspect.getsource(resolve_short_straddle_decisions).encode()
            ).hexdigest(),
            "holdout_replay": {
                "version": 1,
                "function": "resolve_short_straddle_decisions",
            },
            "declared_inputs": {
                "prediction_hashes": [prediction.hash],
                "prices": value_digest(prices),
                "option_contract_returns": contract_identity,
                "option_sources": option_source_identity(labels_dir, raw_options_dir),
                "signal": signal,
                "allocation": allocation,
            },
            "determinism": {"deterministic": True},
            "clean_replay_digest": clean_replay_digest,
        }
    return DecisionArtifact.publish(
        prediction.study,
        kind="short_straddles",
        decisions=decisions,
        prediction_hashes=[prediction.hash],
        parameters={
            "decision_cadence": "weekly_friday",
            "entry_policy": "next_session_close",
            "exit_policy": "hold_to_expiry",
            "settlement_policy": "cash_intrinsic_at_expiration",
            "hedge_policy": "retained_underlying_delta_with_threshold",
            "signal": signal,
            "allocation": allocation,
        },
        source_identity=source_identity,
        canonical=canonical,
    )


def _clean_replay_digests(
    study: Study,
    requests: list[dict[str, Any]],
    *,
    split: str,
) -> dict[str, str]:
    # 中文说明
    # 在新启动的解释器中重放完整的决策请求集。
    #
    # ``split`` 指定解析决策所用的价格窗口，必须传给重放进程，
    # 因为需要将重放返回的摘要与当前进程算出的摘要进行比较。
    # 如果重放总是加载验证窗口，每次留出集运行的摘要都会不匹配，
    # 并被报告为重放不一致。
    """Replay a complete decision request set in a fresh interpreter.

    ``split`` names the price window the decisions are resolved over and has to reach the
    replay, because the digest it returns is compared against the one this process computed.
    A replay that always loaded the validation window would disagree with every holdout run
    and report it as a dirty replay.
    """
    tiers = {str(request["execution_tier"]) for request in requests}
    if len(tiers) != 1:
        raise ValueError("clean option decision replay cannot mix execution tiers")
    labels_dir, raw_options_dir = option_data_paths()
    payload = {
        "data_paths": {"labels": str(labels_dir), "raw_options": str(raw_options_dir)},
        "study": {
            "case_study": study.case_study,
            "root": str(study.root),
            "release_root": str(study.release_root),
            "output_root": str(study.output_root) if study.output_root is not None else None,
            "manifest": study.manifest,
        },
        "execution_tier": tiers.pop(),
        "split": split,
        "requests": requests,
    }
    completed = subprocess.run(
        [sys.executable, "-m", "case_studies.sp500_options.research_workflow", "--replay"],
        cwd=REPO_ROOT,
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode:
        raise RuntimeError(
            "clean option decision replay failed: "
            + (completed.stderr.strip() or completed.stdout.strip())
        )
    marker = "OPTION_DECISION_REPLAY="
    lines = [line for line in completed.stdout.splitlines() if line.startswith(marker)]
    if len(lines) != 1:
        raise RuntimeError("clean option decision replay did not return one digest set")
    replayed = json.loads(lines[0].removeprefix(marker))
    return {str(row["request_name"]): str(row["decision_digest"]) for row in replayed}


def strategy_request_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    # 中文说明
    # 构建可查看的期权策略数据行，并保留请求中的嵌套字段。
    """Build visible option strategy rows while retaining nested request fields."""
    if not rows:
        raise ValueError("strategy request rows cannot be empty")
    nested = ("signal", "allocation", "risk", "costs")
    scalar_rows = [{key: value for key, value in row.items() if key not in nested} for row in rows]
    frame = pl.DataFrame(scalar_rows)
    return frame.with_columns(
        *(pl.Series(name, [row.get(name) for row in rows], dtype=pl.Object) for name in nested)
    )


def run_official_backtest_requests(
    study: Study,
    requests: pl.DataFrame,
    *,
    population_name: str | None,
    supersedes: str | None = None,
    split: str = "validation",
) -> OptionBacktestExecution:
    # 中文说明
    # 解析并执行带类型的期权请求，同时为标准运行的集合创建快照。
    #
    # ``split`` 指定决策和回测所用的价格窗口。本案例的每次参数扫描都
    # 在验证窗口上运行，因此默认使用该窗口。只有留出集笔记本
    # 会传入 ``"holdout"``。这里用参数选择窗口，无需另设执行路径，
    # 因为两个窗口的入场日程、对冲规则和结算方式都相同，
    # 只有价格不同。如果为留出集复制一份函数，日后它的实现就可能
    # 偏离生成所有验证结果的那份实现。
    #
    # ``supersedes`` 指定本次运行要替换 ``population_name`` 的哪一代。这里传递
    # 这个参数的原因与 ``run_backtests`` 接受它的原因相同。如果名称已存在，
    # 而成员列表不同，系统就会拒绝请求，除非调用方指明要替换哪一代。
    # 此前这条执行路径不接受该参数，因此任何导致回测标识变化的改动，无论是
    # 修正标签还是修改核算字段，都会导致请求被拒绝，而笔记本无从处理，
    # 基线参数扫描也就无法重新运行。如果成员列表未变，传入该参数
    # 没有任何效果。如果名称尚不存在，传入该参数则会被拒绝。
    """Resolve and execute typed option requests, snapshotting canonical populations.

    ``split`` is the price window the decisions and the backtest run over. Every sweep in
    this case study runs on the validation window, so that is the default; the holdout
    notebook passes ``"holdout"`` and is the only caller that does. It is a parameter rather
    than a second code path because the entry schedule, the hedge rule and the settlement are
    the same in both windows - only the prices differ - and a copy of this function for the
    holdout would be a copy that can drift from the one every validation number came from.

    ``supersedes`` names the generation of ``population_name`` this run replaces, and is
    threaded here for the same reason ``run_backtests`` takes it: a name that already exists
    with a different member list is refused unless the caller says which generation it is
    replacing. This path did not take it, so anything that moved a backtest identity - a
    corrected label, a changed accounting field - raised a refusal the notebook had no way to
    answer, and re-running the baseline sweep was impossible. Passing it for an unchanged
    member list is a no-op; passing it for a name that does not exist yet is refused.
    """
    required = {"request_name", "prediction_hash", "label", "signal"}
    missing = required - set(requests.columns)
    if missing:
        raise ValueError(f"strategy requests are missing columns: {sorted(missing)}")
    if (
        requests.is_empty()
        or requests.get_column("request_name").null_count()
        or requests.get_column("request_name").n_unique() != requests.height
        or any(not str(value).strip() for value in requests.get_column("request_name"))
    ):
        raise ValueError("strategy request names must be non-empty and unique")
    request_rows = list(requests.iter_rows(named=True))
    for row in request_rows:
        if row.get("risk") is not None:
            raise ValueError("the specialized option path does not support risk overlays")
        if row.get("costs") is not None:
            raise ValueError(
                "option cost variants use signal.option_spread_fraction; generic costs are unsupported"
            )
        if row["signal"].get("exit_at_max_days") is not None:
            raise ValueError("official short-straddle requests must hold to expiration")
    catalog = study.predictions.table(include_preview=True)
    price_cache: dict[tuple[str, int], pl.DataFrame] = {}
    resolved = []
    replay_requests = []
    execution_tiers = set()
    for row in request_rows:
        selected = catalog.filter(pl.col("prediction_hash") == row["prediction_hash"])
        if selected.height != 1 or not selected.item(0, "complete"):
            raise ValueError(
                f"prediction {row['prediction_hash']!r} is absent, ambiguous, or incomplete"
            )
        if selected.item(0, "label") != row["label"] or row["label"] != PRIMARY_LABEL:
            raise ValueError("option request label does not match its prediction catalog row")
        prediction = selected_prediction(study, selected.row(0, named=True))
        execution_tiers.add(prediction.execution_tier)
        allocation = row.get("allocation")
        warmup = strategy_warmup_periods({"strategy": {"allocation": allocation}})
        cache_key = (str(row["label"]), warmup)
        if cache_key not in price_cache:
            price_cache[cache_key] = load_backtest_prices_for(
                CASE_STUDY,
                str(row["label"]),
                split=split,
                warmup_periods=warmup,
            )
        prices = price_cache[cache_key]
        decisions = resolve_short_straddle_decisions(
            prediction,
            prices=prices,
            signal=row["signal"],
            allocation=allocation,
            label=row["label"],
        )
        resolved.append((row, prediction, prices, decisions))
        replay_requests.append(
            {
                "request_name": row["request_name"],
                "prediction_hash": prediction.hash,
                "label": row["label"],
                "signal": row["signal"],
                "allocation": allocation,
                "execution_tier": prediction.execution_tier,
            }
        )
    if len(execution_tiers) != 1:
        raise ValueError("one option request population cannot mix execution tiers")
    execution_tier = execution_tiers.pop()
    if execution_tier == "canonical" and population_name is None:
        raise ValueError("canonical option execution requires an official population name")
    if execution_tier == "preview" and population_name is not None:
        raise ValueError("preview option execution cannot create an official population")
    replay_digests = _clean_replay_digests(study, replay_requests, split=split)
    local_digests = {
        row["request_name"]: value_digest(decisions)
        for row, _prediction, _prices, decisions in resolved
    }
    if replay_digests != local_digests:
        raise RuntimeError("clean option decision replay differs from the prepared request set")

    prepared = []
    expected = []
    all_decisions = []
    for row, prediction, prices, decisions in resolved:
        allocation = row.get("allocation")
        decision = _publish_resolved_short_straddle_decisions(
            prediction,
            decisions=decisions,
            prices=prices,
            signal=row["signal"],
            allocation=allocation,
            canonical=execution_tier == "canonical",
            clean_replay_digest=replay_digests[row["request_name"]],
        )
        prediction_row = catalog.filter(pl.col("prediction_hash") == prediction.hash)
        if prediction_row.height != 1:
            raise RuntimeError("prepared option prediction no longer resolves uniquely")
        plan = plan_backtests(
            study,
            predictions=prediction_row,
            signal=row["signal"],
            # 在留出集上，`Strategy` 拒绝使用读者提供的价格，自行加载标准价格窗口，
            # 以防根据笔记本自行组装的数据表生成
            # 留出集结果。上面的决策使用同一窗口解析，
            # 数据划分和预热期都相同，因此这里省去的只是传入价格表这一步，
            # 价格窗口仍然相同。
            prices=None if split == "holdout" else prices,
            allocation=allocation,
            risk=row.get("risk"),
            costs=row.get("costs"),
            chapter=row.get("chapter"),
            decision=decision,
        )
        if len(plan.members) != 1:
            raise RuntimeError("one option strategy request must resolve to one backtest")
        expected_hash = plan.expected_hashes[0]
        expected.append(expected_hash)
        all_decisions.append(decision.load())
        prepared.append((row, prediction, prices, decision, expected_hash))
    if len(expected) != len(set(expected)):
        raise ValueError("strategy requests resolve to duplicate backtest identities")
    population = (
        OfficialPopulation.create(
            study,
            name=population_name,
            member_kind="backtest",
            members=expected,
            supersedes=supersedes,
        )
        if population_name is not None
        else None
    )
    _, raw_options_dir = option_data_paths()
    # 整次运行只读取一次期权链。`prime_option_lifecycle` 以所读文件的摘要为键保存
    # 构建的结果，接下来的每个请求都按自己声明的摘要查找，
    # 因此共享结果不会削弱可信性，也没有数据表跨越接口边界。
    #
    # 只保留加载器要读取的列，并采用宽松模式拼接。不同模型族发布的决策
    # 在 `fold` 列的位宽上并不一致，有的输出 Int32，
    # 有的输出 Int64。对完整数据表做严格拼接会因此失败，
    # 尽管这一差异与这里要合并的合约无关。
    lifecycle_columns = [
        "timestamp",
        "symbol",
        "strike",
        "expiration",
        "entry_date",
        "entry_call_mid",
        "entry_put_mid",
    ]
    prime_option_lifecycle(
        pl.concat(
            [decisions.select(lifecycle_columns) for decisions in all_decisions],
            how="vertical_relaxed",
        ),
        raw_options_dir,
    )
    results = []
    rows = []
    for row, prediction, prices, decision, expected_hash in prepared:
        strategy = study.strategy(
            prediction=prediction,
            signal=row["signal"],
            allocation=row.get("allocation"),
            risk=row.get("risk"),
            costs=row.get("costs"),
            chapter=row.get("chapter"),
            decision=decision,
        )
        result = strategy.run(prices=None if split == "holdout" else prices)
        if result.hash != expected_hash:
            raise RuntimeError(f"backtest identity changed: {expected_hash} -> {result.hash}")
        results.append(result)
        rows.append(
            {
                "request_name": row["request_name"],
                "label": row["label"],
                "prediction_hash": prediction.hash,
                "decision_hash": decision.hash,
                "backtest_hash": result.hash,
                "complete": result.complete,
            }
        )
    if tuple(result.hash for result in results) != tuple(expected):
        raise RuntimeError("backtest execution did not preserve declared request order")
    if population is not None:
        population.require_complete()
    return OptionBacktestExecution(tuple(results), pl.DataFrame(rows), population)


def _replay_from_stdin() -> None:
    payload = json.load(sys.stdin)
    descriptor = payload["study"]
    study = Study(
        case_study=str(descriptor["case_study"]),
        root=Path(descriptor["root"]),
        release_root=Path(descriptor["release_root"]),
        output_root=(
            Path(descriptor["output_root"]) if descriptor["output_root"] is not None else None
        ),
        read_only=False,
        manifest=descriptor["manifest"],
    )
    study.activate(payload["execution_tier"])
    data_paths = (
        Path(payload["data_paths"]["labels"]),
        Path(payload["data_paths"]["raw_options"]),
    )
    catalog = study.predictions.table(include_preview=True)
    split = str(payload["split"])
    price_cache: dict[tuple[str, int], pl.DataFrame] = {}
    replayed = []
    for row in payload["requests"]:
        selected = catalog.filter(pl.col("prediction_hash") == row["prediction_hash"])
        if selected.height != 1 or not selected.item(0, "complete"):
            raise ValueError("clean replay prediction is absent, ambiguous, or incomplete")
        prediction = selected_prediction(study, selected.row(0, named=True))
        allocation = row.get("allocation")
        warmup = strategy_warmup_periods({"strategy": {"allocation": allocation}})
        cache_key = (str(row["label"]), warmup)
        if cache_key not in price_cache:
            price_cache[cache_key] = load_backtest_prices_for(
                CASE_STUDY,
                str(row["label"]),
                split=split,
                warmup_periods=warmup,
            )
        decisions = resolve_short_straddle_decisions(
            prediction,
            prices=price_cache[cache_key],
            signal=row["signal"],
            allocation=allocation,
            label=row["label"],
            data_paths=data_paths,
        )
        replayed.append(
            {"request_name": row["request_name"], "decision_digest": value_digest(decisions)}
        )
    print("OPTION_DECISION_REPLAY=" + json.dumps(replayed, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true")
    arguments = parser.parse_args()
    if not arguments.replay:
        parser.error("--replay is required")
    _replay_from_stdin()
