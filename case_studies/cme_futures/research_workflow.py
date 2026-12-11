# 中文说明
# 供读者使用的 CME 期货建模与期货策略工作流。
"""Reader-facing model and futures-strategy workflow for CME futures."""

from __future__ import annotations

import hashlib
import inspect
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import polars as pl
import yaml

from case_studies.research import (
    BacktestResult,
    CandidateSet,
    DecisionArtifact,
    OfficialPopulation,
    PredictionResult,
    ResolvedModelRequest,
    Result,
    StateTransitionPolicy,
    Study,
    candidate_set_supersedes,
    plan_backtests,
    require_resolved_requests_cover_the_catalog,
    run_backtests,
    run_models,
)
from case_studies.research.contracts import ExecutionTier
from case_studies.research.execution import ModelExecution
from case_studies.research.strategy import strategy_warmup_periods
from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.backtest_loaders import get_backtest_config, load_backtest_prices_for
from case_studies.utils.backtest_runner import precompute_weights
from case_studies.utils.registry import prediction_hash_from_parts
from case_studies.utils.runtime import source_commit
from case_studies.utils.sweep_config import top_n_cap
from data import load_cme_futures
from utils.modeling import load_configs
from utils.paths import REPO_ROOT

CASE_STUDY = "cme_futures"


def _declared_sweep_labels() -> tuple[str, ...]:
    # 中文说明
    # ``config/setup.yaml`` 为本次扫描声明的标签，主标签排在首位。
    #
    # 直接从声明中读取标签，避免在别处重复列出。如果在这里写死一个元组，
    # 就等于复制了一份 ``setup.yaml`` 的内容，却没有任何机制核对两者是否一致。
    # 这样一来，给扫描新增一个变体后，各个笔记本仍会按旧标签集拟合模型，
    # 发布的总体也会少一个标签，而且不会有任何提示。其他案例中，``PRIMARY_LABEL``
    # 默认值也会导致同样的故障，只是成因不同。
    #
    # 路径以 ``REPO_ROOT`` 为基准，不使用遵循 ``ML4T_OUTPUT_DIR`` 设置的
    # ``get_case_study_dir``。扫描声明属于已提交的源文件，并非运行输出，因此预览工作区
    # 或测试中的路径重定向都不应改变声明的标签。标签沿用 ``sweep_labels`` 的顺序：
    # 先是主标签，再按书写顺序列出变体。总体的哈希值按有序成员列表计算，
    # 更改顺序会让每个已发布的总体都获得新的标识。
    """The labels ``config/setup.yaml`` declares for the sweep, primary first.

    Read from the declaration rather than restated beside it. A literal tuple here is a
    second copy of what ``setup.yaml`` says, and nothing compares the two: adding a
    variant to the sweep would leave every notebook fitting the old set and publishing a
    population one label short, silently. That is the failure a ``PRIMARY_LABEL`` default
    causes in other case studies, reached by a different route.

    Anchored at ``REPO_ROOT`` rather than ``get_case_study_dir``, which honours
    ``ML4T_OUTPUT_DIR``. The sweep declaration is committed source, not an output, so a
    preview workspace or a test redirect must not be able to change which labels are
    declared. The order is ``sweep_labels``' order - primary, then variants as written -
    because a population hashes its members as an ordered list, and re-ordering would give
    every published population a new identity.
    """
    setup = yaml.safe_load(
        (REPO_ROOT / "case_studies" / CASE_STUDY / "config" / "setup.yaml").read_text()
    )
    labels = (setup or {}).get("labels") or {}
    primary = labels.get("primary")
    if not primary:
        raise ValueError(f"{CASE_STUDY}: setup.yaml declares no labels.primary")
    ordered = [str(primary)]
    ordered += [str(name) for name in (labels.get("variants") or []) if str(name) != str(primary)]
    return tuple(ordered)


ALL_LABELS = _declared_sweep_labels()
FRONT_CONTRACT_POSITION = 0
ROLL_POLICY = "volume_rolled_multiplicative_back_adjustment"
EXPIRY_POLICY = "continuous_front_contract_rolls_before_delivery"
# 两个收益期对应的结果协议中取值不同的字段，
# 也是最终跨收益期比较所涉及的维度。
HORIZON_DEPENDENT_PROTOCOL_FIELDS = ("cv", "feature_artifacts", "label_artifact")
# 这里的每个名称都必须由某个笔记本实际注册。`official_prediction_catalog`
# 通过 `OfficialPopulation.one` 逐个解析名称，遇到不存在的名称就会抛出异常。
# 因此，只声明却从未写入的名称会使 `12_model_analysis` 停止运行。现在这六个名称都采用
# `<case study>-<what the producer publishes>-validation-v1` 格式，与其他八个案例一致。
# 前四个名称标明训练所用的模型族。10a 和 10b 分别在两个笔记本中处理同一模型族，
# 因此各自使用模型名。
MODEL_POPULATION_NAMES = (
    "cme_futures-linear-validation-v1",
    "cme_futures-gbm-validation-v1",
    "cme_futures-tabular_dl-validation-v1",
    "cme_futures-deep_learning-validation-v1",
    "cme_futures-pca-validation-v1",
    "cme_futures-sdf-validation-v1",
)


@dataclass(frozen=True)
class FuturesPricePath:
    # 中文说明
    # 供读者使用的价格数据，以及可用于追溯其换月过程的数据行。
    """Reader-facing prices and the rows that establish their roll lineage."""

    prices: pl.DataFrame
    audit: pl.DataFrame
    roll_transitions: pl.DataFrame
    expiry_rules: pl.DataFrame


@dataclass(frozen=True)
class FuturesBacktestExecution:
    results: tuple[BacktestResult, ...]
    catalog_rows: pl.DataFrame
    # 预览运行时为 None。按定义，总体属于正式运行，
    # `OfficialPopulation.create` 会直接拒绝预览成员
    # （research/population.py:101-103），因此缩小规模后重新运行不会发布快照。
    population: OfficialPopulation | None


def open_study(
    *,
    execution_tier: str,
    workspace: str | Path | None = None,
    entry_point: str | None = None,
) -> Study:
    # 中文说明
    # 启动正式重建、将结果写入工作区的正式运行，或供读者使用的预览。
    #
    # 未指定工作区时，正式运行会就地重新生成案例产物。这是生产运行方式，
    # 需要维护者工作树中指向生成产物目录的符号链接。正式运行*指定了*工作区时，
    # 执行相同的计算，但将结果写入该工作区的根目录。缺少上述符号链接的检出副本只能采用这种正式运行方式。
    # CI 将测试数据放入 ``ML4T_OUTPUT_DIR``，没有 `features`、`labels` 或 `run_log`
    # 符号链接可供就地重建，因此 `Study.regenerate` 此前会拒绝在该环境中执行，
    # 导致笔记本 13 至 17 每次运行都失败。
    #
    # 返回的研究对象会显式记录 ``execution_tier`` 和 ``entry_point``，不再沿用默认值。
    # 底层库原本会设置这两个字段，但这里曾将它们遗漏。这正是私有封装的风险：
    # 这个封装重复实现了库的对象构造逻辑，在两个字段上都已偏离原实现。
    # 构造研究对象时若未指定执行层级，无论其实际用途是什么，它都会报告 ``canonical``。
    # `OfficialPopulation.create` 恰好依据这个字段拒绝预览成员，因此通过这个封装运行预览时，
    # 可能会发布本应被底层库拒绝的总体。
    """Open canonical regeneration, canonical execution into a workspace, or a reader preview.

    Canonical with no workspace regenerates the case study's artifacts in place, which is the
    production path and needs the generated-artifact directory symlinks a maintainer worktree
    carries. Canonical *with* a workspace is the same computation writing to that root instead,
    which is the only form a checkout without those symlinks can run: CI seeds its fixture into
    ``ML4T_OUTPUT_DIR`` and has no `features`, `labels` or `run_log` symlink to regenerate over,
    so `Study.regenerate` refused there and took notebooks 13 through 17 red on every run.

    ``execution_tier`` and ``entry_point`` are stamped on the returned study rather than left to
    their defaults. Both were dropped here while the library set them, which is the hazard a
    private wrapper carries: this one restates the library's construction and had drifted from it
    on both fields. A study built with no tier reports ``canonical`` whatever it was opened for,
    and `OfficialPopulation.create` refuses a preview member by reading exactly that field, so a
    preview through this wrapper could publish a population the library would have refused.
    """
    if execution_tier == "canonical":
        if workspace is None:
            return Study.regenerate(CASE_STUDY, entry_point=entry_point)
        return Study.open(
            CASE_STUDY,
            workspace=Path(workspace).expanduser().resolve(),
            entry_point=entry_point,
        )
    if execution_tier != "preview":
        raise ValueError("execution_tier must be canonical or preview")
    if workspace is None:
        raise ValueError("preview execution requires an explicit workspace")
    workspace = Path(workspace).expanduser().resolve()
    try:
        return Study.open(
            CASE_STUDY,
            workspace=workspace,
            entry_point=entry_point,
            execution_tier=ExecutionTier.PREVIEW,
        )
    except ValueError as error:
        generated = tuple(
            REPO_ROOT / "case_studies" / CASE_STUDY / name
            for name in ("features", "labels", "run_log")
        )
        if "artifact bundle" not in str(error) or not all(path.is_symlink() for path in generated):
            raise
        workspace.mkdir(parents=True, exist_ok=True)
        shared_config = workspace / "config"
        if not shared_config.exists():
            shared_config.symlink_to(
                REPO_ROOT / "case_studies" / "config", target_is_directory=True
            )
        return Study(
            case_study=CASE_STUDY,
            root=REPO_ROOT / "case_studies" / CASE_STUDY,
            release_root=REPO_ROOT,
            output_root=workspace,
            read_only=False,
            entry_point=entry_point,
            execution_tier=ExecutionTier.PREVIEW,
            manifest={
                "schema_version": 1,
                "case_study": CASE_STUDY,
                "baseline_source_commit": source_commit(REPO_ROOT),
                "preview_only": True,
            },
        )


def model_request_catalog(
    family: str,
    *,
    labels: Iterable[str] = ALL_LABELS,
    config_names: Iterable[str] | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 以可查看的 Polars 数据行返回已声明的模型总体。
    """Return the declared model population as visible Polars rows."""
    selected = set(config_names) if config_names is not None else None
    if selected is not None and not selected:
        # 如果调用方传入空列表，应明确指出这一点。此前程序会继续执行，过滤掉所有行，
        # 然后报告“未声明 <family> 的任何请求”，把原因归到了该模型族的可选配置上，
        # 尽管真正的原因是调用方传入了空列表。
        raise ValueError("config_names is empty; omit it to request every declared configuration")
    rows = []
    missing_by_label = {}
    for label in labels:
        configs = load_configs(CASE_STUDY, label, family)
        available = {str(config["config_name"]) for config in configs}
        missing = sorted((selected or set()) - available)
        if missing:
            missing_by_label[label] = missing
        for config in configs:
            name = str(config["config_name"])
            if selected is None or name in selected:
                rows.append({"family": family, "label": label, "config_name": name})
    if missing_by_label:
        raise ValueError(f"unknown {family!r} configurations by label: {missing_by_label}")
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
    # 通过各模型族共用的接口解析可查看的目录行。
    """Resolve visible catalog rows through the shared family boundary."""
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


def run_model_catalog(
    study: Study,
    request_catalog: pl.DataFrame,
    *,
    execution_tier: str,
    overrides: dict[str, Any] | None = None,
    preview_reductions: dict[str, Any] | None = None,
) -> ModelExecution:
    # 中文说明
    # 执行列出的每个模型请求，并要求输出完整的目录记录。
    """Execute every visible model request and require complete catalog output."""
    resolved = resolve_model_requests(
        study,
        request_catalog,
        execution_tier=execution_tier,
        overrides=overrides,
        preview_reductions=preview_reductions,
    )
    return run_resolved_model_requests(study, resolved)


def run_resolved_model_requests(
    study: Study,
    resolved_requests: Iterable[ResolvedModelRequest],
) -> ModelExecution:
    # 中文说明
    # 执行已解析的请求，无需重新加载其输入产物。
    """Execute already-resolved requests without loading their input artifacts again."""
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


def run_official_model_catalog(
    study: Study,
    request_catalog: pl.DataFrame,
    *,
    population_name: str,
    resolved_requests: Iterable[ResolvedModelRequest] | None = None,
    supersedes: str | None = None,
) -> tuple[ModelExecution, OfficialPopulation]:
    # 中文说明
    # 为一个完整的正式模型总体创建快照，并执行其中的请求。
    #
    # ``supersedes`` 指定本次运行要替换的总体的哈希值。这个值须由人查阅注册表后设置，
    # 笔记本无法自行推导。它是快照的一部分，因此传入它会改变总体的标识：
    # 重新运行时若提供该值，注册的就是一个新总体，其中会记录它替换了哪个总体，
    # 而非再次注册旧总体。如果该名称下已经存在一个总体，且成员已有变化，
    # 则必须提供该值，否则 ``OfficialPopulation.create`` 会拒绝创建总体，
    # 并指出所需的哈希值。
    """Snapshot and execute one complete canonical model population.

    ``supersedes`` names the population hash this run replaces, and it is a value a person
    sets after reading the registry rather than one the notebook can derive. It belongs in
    the snapshot, so passing it changes the population identity: a re-run that supplies it
    is registering a new population that records what it replaced, not re-registering the
    old one. Where a population already exists under this name and the membership has
    changed, ``OfficialPopulation.create`` refuses without it and names the hash required.
    """
    resolved = tuple(resolved_requests or ())
    if not resolved:
        resolved = resolve_model_requests(study, request_catalog, execution_tier="canonical")
    if any(request.spec["execution_tier"] != "canonical" for request in resolved):
        raise ValueError("official model populations require canonical requests")
    require_resolved_requests_cover_the_catalog(request_catalog, resolved)
    expected = expected_prediction_hashes(resolved)
    population = OfficialPopulation.create(
        study,
        name=population_name,
        member_kind="prediction",
        members=expected,
        supersedes=supersedes,
    )
    execution = run_resolved_model_requests(study, resolved)
    actual = tuple(prediction.hash for run in execution.runs for prediction in run.predictions)
    if set(actual) != set(expected) or len(actual) != len(expected):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise RuntimeError(f"model population mismatch: missing={missing}, extra={extra}")
    population.require_complete()
    return execution, population


def resolved_model_plan(resolved_requests: Iterable[ResolvedModelRequest]) -> pl.DataFrame:
    # 中文说明
    # 显示每个请求将使用的数据、交叉验证折、检查点以及符合条件的实体和数据行。
    """Show the data, folds, checkpoints, and eligibility each request will use."""
    rows = []
    for request in resolved_requests:
        computation = request.spec.get("computation", request.spec)
        expected = request._context.expected_keys
        entity = next(
            (column for column in ("product", "symbol") if column in expected.columns),
            None,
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


def product_universe_table() -> pl.DataFrame:
    # 中文说明
    # 返回配置中定义的 CME 品种分组及其到期规则信息。
    """Return the configured CME product groups with expiry references."""
    setup = yaml.safe_load(
        (REPO_ROOT / "case_studies" / CASE_STUDY / "config" / "setup.yaml").read_text()
    )
    rows = [
        {"sector": sector, "product": product}
        for sector, products in setup["universe"]["product_groups"].items()
        for product in products
    ]
    universe = pl.DataFrame(rows)
    return universe.join(
        _expiry_rules(universe.get_column("product").to_list()),
        on="product",
        how="left",
    ).sort("sector", "product")


def official_prediction_catalog(
    study: Study,
    population_names: Iterable[str],
) -> pl.DataFrame:
    # 中文说明
    # 返回与已声明的官方总体成员精确对应的所有完整目录行。
    """Return the exact complete catalog rows from declared official populations."""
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
    return catalog.sort("label", "family", "config_name", "checkpoint_kind", "checkpoint_value")


def expected_prediction_hashes(resolved_requests) -> tuple[str, ...]:
    # 中文说明
    # 将已声明的检查点总体映射为不可变的预测标识。
    """Project the declared checkpoint population to immutable prediction identities."""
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


def _expiry_rules(products: list[str]) -> pl.DataFrame:
    path = REPO_ROOT / "data" / "futures" / "market" / "futures_specs.yaml"
    configured = yaml.safe_load(path.read_text())["products"]
    missing = sorted(set(products) - set(configured))
    if missing:
        raise ValueError(f"products have no contract specification: {missing}")
    rows = []
    for product in products:
        spec = configured[product]
        if not spec.get("expiry_rule") or not spec.get("contract_months"):
            raise ValueError(f"{product} has an incomplete expiry specification")
        rows.append(
            {
                "product": product,
                "expiry_rule": str(spec["expiry_rule"]),
                "contract_months": ",".join(str(value) for value in spec["contract_months"]),
            }
        )
    return pl.DataFrame(rows).sort("product")


def load_futures_price_path(
    label: str,
    *,
    split: Literal["validation", "holdout"] = "validation",
    max_products: int = 0,
    products: Iterable[str] | None = None,
    warmup_periods: int = 0,
) -> FuturesPricePath:
    # 中文说明
    # 加载近月合约价格，并保留可核实每次换月的数据行。
    """Load front-contract prices while retaining the rows that prove each roll."""
    selected_products = sorted(set(products or ()))
    if max_products and selected_products:
        raise ValueError("select CME prices by max_products or products, not both")
    engine_prices = load_backtest_prices_for(
        CASE_STUDY,
        label,
        split=split,
        max_symbols=max_products,
        warmup_periods=warmup_periods,
    ).rename({"symbol": "product"})
    if selected_products:
        engine_prices = engine_prices.filter(pl.col("product").is_in(selected_products))
        loaded_products = set(engine_prices.get_column("product"))
        missing_products = sorted(set(selected_products) - loaded_products)
        if missing_products:
            raise ValueError(f"selected CME products have no backtest prices: {missing_products}")
    resolved_products = sorted(engine_prices.get_column("product").unique().to_list())
    if not resolved_products:
        raise ValueError(f"CME backtest prices for {label!r} resolved to no products")
    price_keys = engine_prices.select("product", "timestamp").unique()
    start = str(price_keys.get_column("timestamp").min())[:10]
    end = str(price_keys.get_column("timestamp").max())[:10]
    loaded_audit = load_cme_futures(
        products=resolved_products,
        start_date=start,
        end_date=end,
    )
    audit = (
        cast(pl.DataFrame, loaded_audit.collect())
        if isinstance(loaded_audit, pl.LazyFrame)
        else loaded_audit
    )
    audit = audit.rename({"session_date": "timestamp", "tenor": "position"})
    required = {
        "product",
        "position",
        "timestamp",
        "adj_open",
        "adj_high",
        "adj_low",
        "adj_close",
        "raw_close",
        "cum_ratio",
    }
    missing = required - set(audit.columns)
    if missing:
        raise ValueError(f"CME price source is missing columns: {sorted(missing)}")
    audit = audit.filter(pl.col("position") == FRONT_CONTRACT_POSITION).with_columns(
        pl.col("timestamp").cast(price_keys.schema["timestamp"]),
        pl.col("product").cast(price_keys.schema["product"]),
    )
    audit = audit.join(price_keys, on=["product", "timestamp"], how="semi").sort(
        "product", "timestamp"
    )
    if audit.n_unique(["product", "position", "timestamp"]) != audit.height:
        raise ValueError("front-contract roll audit contains duplicate keys")
    missing_audit = price_keys.join(
        audit.select("product", "timestamp"), on=["product", "timestamp"], how="anti"
    )
    if not missing_audit.is_empty():
        raise ValueError("backtest price keys are missing from the front-contract roll audit")
    ratio = pl.col("cum_ratio").cast(pl.Float64)
    invalid_ratio = audit.filter(
        ratio.is_null() | ratio.is_nan() | ratio.is_infinite() | (ratio <= 0)
    )
    if not invalid_ratio.is_empty():
        raise ValueError("front-contract roll ratios must be finite positive values")
    scale = pl.max_horizontal(pl.col("adj_close").abs(), pl.lit(1.0))
    inconsistent = audit.filter(
        (pl.col("adj_close") - pl.col("raw_close") * pl.col("cum_ratio")).abs() > scale * 1e-10
    )
    if not inconsistent.is_empty():
        raise ValueError("roll-adjusted prices do not equal raw prices times the roll ratio")
    previous_ratio = pl.col("cum_ratio").shift(1).over("product")
    audit = audit.with_columns(
        previous_ratio.alias("previous_cum_ratio"),
        (previous_ratio.is_not_null() & (pl.col("cum_ratio") != previous_ratio)).alias(
            "roll_transition"
        ),
    )
    transitions = audit.filter(pl.col("roll_transition")).select(
        "product",
        "timestamp",
        "raw_close",
        "adj_close",
        "previous_cum_ratio",
        "cum_ratio",
        (pl.col("cum_ratio") / pl.col("previous_cum_ratio")).alias("roll_adjustment_factor"),
    )
    return FuturesPricePath(
        prices=engine_prices.sort("timestamp", "product"),
        audit=audit,
        roll_transitions=transitions,
        expiry_rules=_expiry_rules(resolved_products),
    )


def _resolved_signal(signal: dict[str, Any]) -> dict[str, Any]:
    resolved = dict(signal)
    resolved.setdefault("long_short", get_backtest_config(CASE_STUDY).long_short)
    return resolved


def _resolved_allocation(allocation: dict[str, Any] | None) -> dict[str, Any] | None:
    if allocation is None:
        return None
    resolved = dict(allocation)
    resolved.setdefault("long_short", get_backtest_config(CASE_STUDY).long_short)
    return resolved


def resolve_product_weights(
    prediction: PredictionResult,
    *,
    prices: pl.DataFrame,
    signal: dict[str, Any],
    allocation: dict[str, Any] | None = None,
    risk: dict[str, Any] | None = None,
    costs: dict[str, Any] | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 解析内置研究决策，返回各品种的正式权重。
    """Resolve built-in research decisions and return canonical product weights."""
    if "product" not in prices.columns or "symbol" in prices.columns:
        raise ValueError("reader-facing CME prices require product and cannot contain symbol")
    study = prediction.study
    signal = _resolved_signal(signal)
    allocation = _resolved_allocation(allocation)
    unresolved = study.strategy(
        prediction=prediction,
        signal=signal,
        allocation=allocation,
        risk=risk,
        costs=costs,
    )
    spec = unresolved.resolve(prices=prices)
    engine_prices = prices.rename({"product": "symbol"})
    weights = precompute_weights(
        prediction.load(),
        spec,
        engine_prices,
        label=unresolved.label,
        case_study=CASE_STUDY,
        prediction_hash=prediction.hash,
    ).rename({"symbol": "product"})
    prediction_frame = prediction.load()
    entity_columns = [
        column for column in ("symbol", "product") if column in prediction_frame.columns
    ]
    if len(entity_columns) != 1:
        raise ValueError("CME predictions require exactly one entity key: symbol or product")
    fold_columns = [column for column in ("fold", "fold_id") if column in prediction_frame.columns]
    if len(fold_columns) != 1:
        raise ValueError("CME predictions require exactly one fold key: fold or fold_id")
    entity = entity_columns[0]
    fold = fold_columns[0]
    if entity == "symbol":
        prediction_frame = prediction_frame.rename({"symbol": "product"})
    prediction_frame = prediction_frame.with_columns(
        pl.col("product").cast(weights.schema["product"]),
        pl.col("timestamp").cast(weights.schema["timestamp"]),
    )
    fold_by_time = (
        prediction_frame.select("timestamp", fold)
        .unique()
        .group_by("timestamp")
        .agg(pl.col(fold).n_unique().alias("n_folds"), pl.col(fold).first().alias("fold"))
    )
    if fold_by_time.filter(pl.col("n_folds") != 1).height:
        raise ValueError("each CME decision timestamp must belong to exactly one fold")
    eligible = prediction_frame.select("product", "timestamp").unique()
    missing = weights.select("product", "timestamp").join(
        eligible, on=["product", "timestamp"], how="anti"
    )
    if not missing.is_empty():
        raise ValueError("resolved CME decisions contain keys outside prediction eligibility")
    return (
        weights.join(fold_by_time.select("timestamp", "fold"), on="timestamp", how="left")
        .select("product", "timestamp", "weight", "fold")
        .sort("timestamp", "product")
    )


def publish_product_weights(
    prediction: PredictionResult,
    *,
    prices: pl.DataFrame,
    signal: dict[str, Any],
    allocation: dict[str, Any] | None = None,
    risk: dict[str, Any] | None = None,
    costs: dict[str, Any] | None = None,
    canonical: bool = False,
) -> DecisionArtifact:
    # 中文说明
    # 发布已验证的 CME 品种权重，并附上品种、换月、到期和交叉验证折的溯源信息。
    """Publish validated CME weights with product, roll, expiry, and fold lineage."""
    signal = _resolved_signal(signal)
    allocation = _resolved_allocation(allocation)
    weights = resolve_product_weights(
        prediction,
        prices=prices,
        signal=signal,
        allocation=allocation,
        risk=risk,
        costs=costs,
    )
    source_identity: dict[str, Any] | None = None
    if canonical:
        replay = resolve_product_weights(
            prediction,
            prices=prices,
            signal=signal,
            allocation=allocation,
            risk=risk,
            costs=costs,
        )
        if value_digest(replay) != value_digest(weights):
            raise RuntimeError("canonical CME decision replay was not deterministic")
        source_identity = {
            "module": "case_studies.cme_futures.research_workflow",
            "source_digest": hashlib.sha256(
                inspect.getsource(resolve_product_weights).encode()
            ).hexdigest(),
            "declared_inputs": {
                "prediction_hashes": [prediction.hash],
                "prices": value_digest(prices),
            },
            "determinism": {"deterministic": True},
            "clean_replay_digest": value_digest(replay),
        }
    return DecisionArtifact.publish(
        prediction.study,
        kind="target_weights",
        decisions=weights,
        prediction_hashes=[prediction.hash],
        parameters={
            "signal": signal,
            "allocation": allocation,
            "risk": risk,
            "costs": costs,
            "cadence": "7d",
            "contract_position": FRONT_CONTRACT_POSITION,
            "roll_policy": ROLL_POLICY,
            "expiry_policy": EXPIRY_POLICY,
        },
        source_identity=source_identity,
        # 头寸跨折延续，在折的边界处不平仓。
        #
        # 五个扩展窗口折在日历上首尾相接，分隔它们的四个日期也没有特殊市场事件，
        # 因此在这些日期清仓只会是评估索引人为造成的结果，并非策略本身的特性。
        # 而且这里实际上也无法执行清仓：
        # 按配置，从 weekly_friday_close -> monday_open 存在执行延迟，
        # 引擎在边界处没有可供重置头寸的权重行，
        # 而 research/strategy.py:128-149 也不允许将重置顺延至后续权重行，
        # 因为那样会先把旧状态带过边界，再付出一次往返交易的成本，
        # 却没有改变风险敞口。
        #
        # 这样做的代价是，各折指标不再从空仓起点计算，
        # 每一折最多会从上一折承接一周的风险敞口。
        # 大约 260 次周度决策中有四处分折边界，约占 1.5%。
        # 凡是报告分折结果的笔记本，都必须说明这一点，
        # 不能声称每一折都从空仓开始。
        state_transition_policy=StateTransitionPolicy(
            fold_boundary="continue",
            temporal_gap="continue",
        ),
        canonical=canonical,
    )


def selected_prediction(study: Study, catalog_row: dict[str, Any]) -> PredictionResult:
    # 中文说明
    # 解析一条选中的目录记录，无需在笔记本的控制流程中直接处理其哈希值。
    """Resolve one selected catalog row without exposing its hash to notebook control flow."""
    result = Result.open(
        study,
        str(catalog_row["prediction_hash"]),
        include_preview=catalog_row.get("execution_tier") == "preview",
    )
    if not isinstance(result, PredictionResult):
        raise ValueError("selected catalog row does not identify a prediction")
    return result


def strategy_request_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    # 中文说明
    # 构建可查看的请求行，并保留各个嵌套的策略字典。
    """Build visible request rows while preserving each nested strategy dictionary."""
    if not rows:
        raise ValueError("strategy request rows cannot be empty")
    nested = ("signal", "allocation", "risk", "costs")
    scalar_rows = [{key: value for key, value in row.items() if key not in nested} for row in rows]
    frame = pl.DataFrame(scalar_rows)
    return frame.with_columns(
        *(pl.Series(name, [row.get(name) for row in rows], dtype=pl.Object) for name in nested)
    )


def supersedes_declaration(execution_tier: str, declared: str) -> str | None:
    # 中文说明
    # `06_linear` 和 `07_gbm` 可为各自总体的 `supersedes` 提供的值。
    #
    # `population_supersedes` 读取 `study.root`，回答一个有关注册表的问题：
    # 该名称当前对应的版本是否与声明一致？在维护者的工作树中运行预览时，问题本身是对的，
    # 但读取的根目录不对。只有当案例的生成目录是实际目录时，`open_study` 才会为预览分配
    # 独立的根目录。如果这些目录是指向共享产物的符号链接，`create_experiment` 无法复制它们，
    # 因此预览会就地读取产物，只重定向写入操作。此时 `root` 仍指向正式案例目录，
    # 查询会找到正式版本，于是辅助函数正确返回了一个本次运行不能使用的哈希值：
    # `run_model_population` 会拒绝带有此类哈希值的预览，导致预览在第一次拟合前就失败。
    # 只有维护者会遇到这种故障，
    # 因为 CI 的检出副本没有符号链接。
    #
    # 因此，应先确定执行层级，再查询注册表。预览总体会随其工作区一同丢弃，
    # 没有需要延续的版本沿革，因此该声明仅在正式执行层级
    # 才有意义。
    #
    # 将这段逻辑放在这里而非分别写入两个笔记本，可以让两者传入相同的表达式，也便于测试它。
    # 这里有意不封装 `population_supersedes`：该函数所做的判断属于注册表的职责，
    # 其测试使用真实的注册表。
    """What `06_linear` and `07_gbm` may offer as their population's `supersedes`.

    `population_supersedes` answers a registry question - does the name's current generation
    match this declaration - and answers it by reading `study.root`. That is the right question
    and the wrong root for a preview in a maintainer worktree. `open_study` gives a preview its
    own root only when the case study's generated directories are real; where they are symlinks
    to shared artifacts, which `create_experiment` cannot copy, it reads them in place and
    redirects only the writes. `root` stays the canonical case directory, the lookup finds the
    canonical generation, and the helper correctly returns a hash that this run must not use:
    `run_model_population` refuses a preview carrying one, so the preview fails before its first
    fit. It fails only for the maintainer, because a CI checkout has no symlinks.

    The tier is therefore decided before the registry is consulted, not after. A preview
    population is discarded with its workspace and has no lineage to extend, so there is no tier
    other than canonical in which the declaration means anything.

    This lives here rather than inline in each notebook so that both pass the same expression and
    a test can exercise it. It deliberately does not wrap `population_supersedes`: what that
    function decides is the registry's business and is tested against real registries.
    """
    return declared if execution_tier == "canonical" else None


def preview_prediction_candidates(
    study: Study,
    *,
    labels: Iterable[str],
    limit: int,
) -> pl.DataFrame:
    # 中文说明
    # 选取要回测的预览验证集预测，按标签分别限制数量。
    #
    # 数量上限作用于各个标签，而非整张表。如果先按标签排序，再对全表只取一次开头若干行，
    # 就会先用掉排在首位的标签所占的名额，导致后续标签拿到的行数
    # 少于各自的配额。如果第一个标签就用完全部名额，
    # 后续标签甚至一行也拿不到。
    #
    # 下游只能发现后一种情况：如果某个标签一行也没有，下面的判空检查就会报错；
    # 如果行数仅仅*低于*配额，检查就不会报错，这种情况也就无从察觉。
    # 两种情况都会在没有提示的情况下缩小扫描范围，而扫描约定正是为了防止这种情况，
    # 因此应在每个分组内应用上限，而非事后补救。
    #
    # 将这段逻辑放在这里而非直接写入 `13_backtest`，可以让笔记本与测试调用同一段代码。
    # 如果测试自行重写表达式，验证的就只是 Polars 的语义，
    # 即使笔记本出现回归，测试仍会通过。
    """The preview validation predictions to backtest, capped per label.

    The cap is per label and not over the whole frame. A single head across a label-sorted
    frame spends the budget on whichever label sorts first, so a later label is left with
    fewer rows than it was allotted - or with none at all when the first label alone fills
    the budget.

    Only the second of those is caught downstream: a label reduced to zero is refused by the
    emptiness check below, while a label reduced merely *below* its budget is not, and that
    one is invisible. Both are the silent narrowing the sweep contracts exist to prevent, so
    the cap is applied per group rather than repaired afterwards.

    This lives here rather than inline in `13_backtest` so the notebook and its test call the
    same code. A test that rebuilds the expression asserts Polars' semantics and keeps passing
    when the notebook regresses.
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


def run_official_backtest_requests(
    study: Study,
    requests: pl.DataFrame,
    *,
    population_name: str | None,
    supersedes: str | None = None,
) -> FuturesBacktestExecution:
    # 中文说明
    # 解析列出的期货策略请求，为其创建快照并执行。
    #
    # 预览运行的 ``population_name`` 为 None，不发布快照。回测的执行层级
    # 继承自它读取的预测（research/execution.py:364），官方总体不接纳预览结果，
    # 而存放这些结果的工作区随后也会丢弃。其余要求对两个层级都适用：
    # 在引擎运行前记录预期标识的快照、
    # 检查顺序，以及逐一检查请求的完整性。
    #
    # ``supersedes`` 指定本次运行要替换的是 ``population_name`` 的哪个版本。
    # 任何会改变回测标识的操作，例如更正标签、修改核算字段或在重置注册表后重新运行，
    # 都会在同一名称下产生不同的成员列表。如果没有指定新快照替换的是哪个旧快照，
    # ``OfficialPopulation.create`` 就会拒绝写入。
    # 笔记本将它声明为参数，因此无需修改本模块
    # 即可重新运行扫描。
    """Resolve, snapshot, and execute visible futures strategy requests.

    ``population_name`` is None for a preview run, which publishes no snapshot: a backtest
    inherits its tier from the predictions it reads (research/execution.py:364), preview
    results are refused entry to an official population, and the workspace holding them is
    discarded afterwards. Everything else - the expected-identity snapshot before the engine
    runs, the order check, the per-request completeness - applies to both tiers.

    ``supersedes`` names the generation of ``population_name`` this run retires. Anything that
    moves a backtest identity - a corrected label, a changed accounting field, a re-run after a
    registry reset - produces a different member list under the same name, and
    ``OfficialPopulation.create`` refuses to write it without being told which snapshot it
    replaces. The notebooks declare it as a parameter, so the sweep can be re-run without
    editing this module.
    """
    required = {"request_name", "prediction_hash", "label", "signal"}
    missing = required - set(requests.columns)
    if missing:
        raise ValueError(f"strategy requests are missing columns: {sorted(missing)}")
    if requests.is_empty() or requests.get_column("request_name").n_unique() != requests.height:
        raise ValueError("strategy request names must be non-empty and unique")
    catalog = study.predictions.table(include_preview=True)
    price_cache: dict[tuple[str, int], FuturesPricePath] = {}
    prepared = []
    expected = []
    for row in requests.iter_rows(named=True):
        selected = catalog.filter(pl.col("prediction_hash") == row["prediction_hash"])
        if selected.height != 1 or not selected.item(0, "complete"):
            raise ValueError(
                f"prediction {row['prediction_hash']!r} is absent, ambiguous, or incomplete"
            )
        if selected.item(0, "label") != row["label"]:
            raise ValueError("strategy request label does not match its prediction catalog row")
        prediction = selected_prediction(study, selected.row(0, named=True))
        allocation = _resolved_allocation(row.get("allocation"))
        risk = row.get("risk")
        costs = row.get("costs")
        warmup = strategy_warmup_periods({"strategy": {"allocation": allocation}})
        cache_key = (str(row["label"]), warmup)
        if cache_key not in price_cache:
            price_cache[cache_key] = load_futures_price_path(
                str(row["label"]),
                split="validation",
                warmup_periods=warmup,
            )
        price_path = price_cache[cache_key]
        signal = _resolved_signal(row["signal"])
        decision = publish_product_weights(
            prediction,
            prices=price_path.prices,
            signal=signal,
            allocation=allocation,
            risk=risk,
            costs=costs,
            # 决策产物是否属于正式层级取决于决策依据的预测，不能单凭声明指定。
            # `DecisionArtifact.publish` 使用
            # `include_preview=not canonical`（research/decisions.py:192）解析其溯源信息，
            # 因此将基于预览预测的产物声明为正式产物，会导致查询访问错误的注册表，
            # 发布操作因找不到自身的输入而失败，报错为 `Unknown result hash`。
            canonical=prediction.execution_tier == "canonical",
        )
        plan = plan_backtests(
            study,
            predictions=selected,
            signal=signal,
            decision=decision,
            prices=price_path.prices,
            allocation=allocation,
            risk=risk,
            costs=costs,
            chapter=row.get("chapter"),
        )
        if len(plan.members) != 1:
            raise RuntimeError("one futures strategy request must resolve to one backtest")
        expected_hash = plan.expected_hashes[0]
        expected.append(expected_hash)
        prepared.append((row, selected, price_path, signal, allocation, decision, expected_hash))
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
    results = []
    rows = []
    for row, selected, price_path, signal, allocation, decision, expected_hash in prepared:
        # `run_backtests` 会逐个成员说明，本次是实际执行了回测，还是从注册表中复用了相同的回测。
        # 这里保留这一区别。
        # 否则，重新执行已注册的扫描时，显示的表与首次计算时完全相同，都有 N 行完整记录，
        # 读者无法区分一次从头计算的扫描和一次没有进行任何新计算的重跑。
        # 这样一来，错误的解读和正确的解读看起来毫无区别，
        # 而且扫描重跑的次数越多，误导性就越强。
        executed = run_backtests(
            study,
            predictions=selected,
            signal=signal,
            prices=price_path.prices,
            allocation=allocation,
            risk=row.get("risk"),
            costs=row.get("costs"),
            chapter=row.get("chapter"),
            decision=decision,
        )
        result = executed.results[0]
        source = "computed" if executed.diagnostics[0]["status"] == "completed" else "reused"
        if result.hash != expected_hash:
            raise RuntimeError(f"backtest identity changed: {expected_hash} -> {result.hash}")
        results.append(result)
        rows.append(
            {
                "request_name": row["request_name"],
                "label": row["label"],
                "prediction_hash": row["prediction_hash"],
                "decision_hash": decision.hash,
                "backtest_hash": result.hash,
                "complete": result.complete,
                "source": source,
            }
        )
    if tuple(result.hash for result in results) != tuple(expected):
        raise RuntimeError("backtest execution did not preserve declared request order")
    if population is not None:
        population.require_complete()
    elif not all(result.complete for result in results):
        raise RuntimeError("a preview backtest did not complete")
    return FuturesBacktestExecution(tuple(results), pl.DataFrame(rows), population)


CANDIDATE_SET_STAGES = ("signal", "allocation", "risk", "pre-overlay", "final-validation")


def candidate_set_name(stage: str, label: str) -> str:
    # 中文说明
    # 为单个标签的候选集生成名称。
    #
    # 凡是读写某个标签的候选集，都要经过这个函数。如果筛选流程没有定义某个阶段，
    # 函数会在此拒绝它，以免另造一个读者查不到内容的命名空间。
    # 如果按一个从未写入过的名称打开候选集，系统不会明确报错，
    # 却会把缺失或过时的候选池传给下游笔记本。
    """Name one per-label candidate set.

    Every writer and every reader of a per-label set goes through this function. A stage the
    funnel does not define is refused here rather than minting a second namespace a reader
    would then find empty: a candidate set opened under a name nothing wrote does not fail
    loudly, it carries an absent or stale pool into the notebooks downstream.
    """
    if stage not in CANDIDATE_SET_STAGES:
        raise ValueError(
            f"unknown candidate set stage {stage!r}, expected one of {CANDIDATE_SET_STAGES}"
        )
    return f"cme_futures-{stage}-{label}-v1"


# `setup` 是案例配置的摘要，不属于特征输入。潜在因子适配器将它与特征产物一同记录，
# 其他模型族则不记录它，因此比较前要将其排除，
# 以免把记录方式的差异误判为成员训练时所用输入的差异。
NON_FEATURE_ARTIFACT_ROLES = frozenset({"setup"})
_NORMALIZED_FEATURE_ARTIFACT_CONTRACT = {"comparable_fields": ["feature_artifacts"]}


def _feature_artifact_digests(result: Result) -> dict[str, str]:
    # 中文说明
    # 无论采用何种记录形式，都为特征输入返回 ``{role: digest}``。
    #
    # 同一信息在注册表中有三种表示形式。表格模型族记录为
    # ``{role: {"sha256": <hex>, "size": int}}``，潜在因子适配器记录为
    # ``[{"role": ..., "sha256": "sha256:<hex>"}]``，而某个角色的值也可以直接是摘要字符串。
    # 因此，直接检查记录字段是否相等，会仅因同一批摘要的写法不同，
    # 就拒绝包含不同模型族的集合。先统一格式，就能保留协议检查原本要提供的保证：
    # 可比集合的每个成员都读取了相同的特征，无需把该字段判定为不可比，
    # 从而放弃这项保证。
    """Return ``{role: digest}`` for the feature inputs, from any recorded shape.

    Three shapes reach the registry for the same information. The tabular families record
    ``{role: {"sha256": <hex>, "size": int}}``, the latent-factor adapter records
    ``[{"role": ..., "sha256": "sha256:<hex>"}]``, and a role may carry a bare digest string.
    Comparing the recorded field by equality therefore refuses a mixed-family set over how the
    same digests were written down. Normalizing first keeps the guarantee the protocol check
    exists to give - every member of a comparable set read the same features - instead of
    declaring the field uncomparable and giving it up.
    """
    recorded = result.protocol()["feature_artifacts"]
    if isinstance(recorded, dict):
        entries = recorded.items()
    else:
        entries = [(entry["role"], entry) for entry in recorded or ()]
    digests = {}
    for role, value in entries:
        if role in NON_FEATURE_ARTIFACT_ROLES:
            continue
        digest = value.get("sha256") if isinstance(value, dict) else value
        if not digest:
            raise ValueError(f"result {result.hash} records no digest for {role!r}")
        digests[role] = str(digest).removeprefix("sha256:")
    return digests


def _require_agreeing_feature_artifacts(members: Iterable[Result]) -> None:
    # 中文说明
    # 如果成员读取的特征产物不一致，则拒绝该候选集。
    """Refuse a candidate set whose members did not read the same feature artifacts."""
    baseline = None
    for member in members:
        digests = _feature_artifact_digests(member)
        if baseline is None:
            baseline = digests
            continue
        if digests != baseline:
            differing = sorted(set(baseline) ^ set(digests)) or sorted(
                role for role in baseline if baseline[role] != digests[role]
            )
            raise ValueError(f"candidate set members read different feature artifacts: {differing}")


def _create_comparable_set(
    study: Study,
    name: str,
    members: list[Result],
    *,
    supersedes_by_set: Mapping[str, str] | None = None,
) -> CandidateSet:
    # 中文说明
    # 创建一个集合，并核实其成员使用相同的特征产物。
    #
    # ``supersedes_by_set`` 将集合名称映射到本次运行要替换的版本。之所以按名称指定，
    # 而不只传入一个值，是因为一个笔记本要冻结多个集合，而
    # ``scripts/check_supersedes_literals.py`` 中的检查器会按声明中的名称将其归入对应集合。
    # 声明须通过 :func:`case_studies.research.candidate_set_supersedes` 解析后再传入，
    # 这样，在读者新克隆的副本中，即使没有可替换的版本，甚至通常连 ``candidate_sets`` 表都没有，
    # 也能发布第一代集合，不会遭到拒绝。
    #
    # 过去没有任何值传到这个参数，而同一名称下的候选集不可变，因此只要成员发生变化，
    # 运行就会在这里停止，报错为 ``a changed candidate set named '...' must
    # explicitly supersedes <hash>``，也没有参数可用来提供所需的值。扩大扫描范围必然会改变成员，
    # 所以此前任何扩大范围的扫描都无法继续执行。
    """Create one set whose members are checked to share their feature artifacts.

    ``supersedes_by_set`` maps a set name to the generation this run retires, keyed by name
    rather than passed as one value because a notebook freezes several sets and the checker in
    ``scripts/check_supersedes_literals.py`` places a declaration by the name it states. The
    declaration is resolved through :func:`case_studies.research.candidate_set_supersedes` rather
    than offered straight, so a reader's clean clone - which has no generation to replace, and
    often no ``candidate_sets`` table at all - publishes generation one instead of being refused.

    Nothing reached this argument before, and a candidate set is immutable under its name, so any
    run whose membership moved stopped here with ``a changed candidate set named '...' must
    explicitly supersedes <hash>`` and no parameter could answer it. Widening the sweep changes
    the members by construction, which made every wider run unreachable.
    """
    _require_agreeing_feature_artifacts(members)
    return CandidateSet.create(
        study,
        name,
        members,
        comparison_contract=dict(_NORMALIZED_FEATURE_ARTIFACT_CONTRACT),
        supersedes=candidate_set_supersedes(
            study, name=name, declared=(supersedes_by_set or {}).get(name)
        ),
    )


def create_label_candidate_sets(
    study: Study,
    execution: FuturesBacktestExecution,
    *,
    stage: str,
    supersedes_by_set: Mapping[str, str] | None = None,
) -> dict[str, CandidateSet]:
    # 中文说明
    # 为每个标签创建一个不可变的集合，其中的回测结果可相互比较。
    #
    # ``supersedes_by_set`` 以集合自身的名称为键，因此一份声明即可涵盖
    # 本阶段冻结的所有标签。
    """Create one immutable comparable backtest set per label.

    ``supersedes_by_set`` is keyed by the set's own name, so one declaration covers every label
    this stage freezes.
    """
    labels = execution.catalog_rows.get_column("label").unique().sort().to_list()
    output = {}
    for label in labels:
        hashes = execution.catalog_rows.filter(pl.col("label") == label).get_column("backtest_hash")
        members_by_hash = {result.hash: result for result in execution.results}
        members = [members_by_hash[value] for value in hashes]
        output[label] = _create_comparable_set(
            study,
            candidate_set_name(stage, label),
            members,
            supersedes_by_set=supersedes_by_set,
        )
    return output


# 候选集的阶段名称与注册表中 ``backtest_runs.stage`` 的取值采用两套名称。
# 集合按其冻结的筛选步骤命名，记录行按生成它的计算步骤命名。
# 只有三个实际执行的步骤同时出现在两者中。`pre-overlay`
# 和 `final-validation` 表示并集，没有回测行使用这两个名称。
REGISTRY_STAGE_BY_SET_STAGE = {
    "signal": "signal",
    "allocation": "allocation",
    "risk": "risk_overlay",
}


def stage_backtest_results(
    study: Study,
    *,
    stage: str,
    label: str,
    execution_tier: str,
) -> tuple[BacktestResult, ...]:
    # 中文说明
    # 从产生结果的执行层级中，获取指定标签在某个筛选步骤中符合条件的结果。
    #
    # 正式运行读取按标签冻结的不可变候选集，因此仅凭注册表就能复现选择结果：
    # 在任何排序开始之前，候选池就已确定。预览运行没有可读的候选集，
    # 因为 `CandidateSet.create` 会直接拒绝预览成员
    # （research/comparison.py:50-51），所以它从自己的工作区读取同一步骤的记录。
    # 因此两个层级提供的保证不同，笔记本也明确说明了这点：正式运行从冻结的候选池中选择，
    # 预览运行从自身缩小规模后实际产生的结果中选择。
    """The eligible results of one funnel step for one label, at the tier that produced them.

    Canonical reads the immutable per-label candidate set, which is what makes a selection
    reproducible from the registry alone: the pool is fixed before anything ranks it. A preview
    has no set to read, because `CandidateSet.create` refuses a preview member outright
    (research/comparison.py:50-51), so it reads its own workspace rows for the same step. The
    guarantee therefore differs by tier and the notebooks say so: canonical selects from a
    frozen pool, preview selects from whatever its reduced run produced.
    """
    if execution_tier == "canonical":
        members = CandidateSet.one(study, name=candidate_set_name(stage, label)).members
        return tuple(Result.open(study, value) for value in members)
    if execution_tier != "preview":
        raise ValueError("execution_tier must be canonical or preview")
    registry_stage = REGISTRY_STAGE_BY_SET_STAGE.get(stage)
    if registry_stage is None:
        raise ValueError(f"{stage!r} names a union of steps, which no backtest row carries")
    rows = study.backtests.table(include_preview=True).filter(
        (pl.col("execution_tier") == "preview")
        & (pl.col("split") == "validation")
        & (pl.col("stage") == registry_stage)
        & (pl.col("label") == label)
        & pl.col("complete")
    )
    return tuple(
        Result.open(study, value, include_preview=True)
        for value in rows.get_column("backtest_hash")
    )


def rank_by_validation_sharpe(
    study: Study,
    results: Iterable[Result],
) -> tuple[BacktestResult, ...]:
    # 中文说明
    # 按验证集夏普比率对回测结果排序，比率相同时按标识排序。
    #
    # `CandidateSet._ranked_validation_hashes` 采用同一规则，因此预览排名与正式排名的唯一区别
    # 在于纳入了哪些记录。如果成员没有夏普比率，就会被拒绝参与排名，
    # 否则空值会在没有提示的情况下被排到一端。
    #
    # 破产成员是个例外。过去，夏普比率为空只有一种含义：这次运行没有测算该指标，
    # 因此直接拒绝就是正确处理方式。现在空值有两种含义，因为一条回测路径的净值一旦归零，复利计算就会停止，
    # 并有意将 `sharpe`、`sortino`、`calmar`、`omega`、`stability` 和 `tail_ratio` 记为空值。
    # 相关问题要防止的正是给破产路径评定名次。`ruin` 列可以区分这两种情况，
    # 因此这里会读取该列，而不只检查夏普比率：
    #
    # * ``ruin = 1.0`` 表示破产。该成员排在最后，不领先于任何成员，也绝不会入选。
    #   整个集合仍可参与排名，因为即使一次扫描产生了一个破产成员和十一个未破产成员，
    #   仍然可以对这十一个成员作出有效排名。
    # * 夏普比率为空且没有破产标记，表示未测算。和以往一样，拒绝参与排名。
    #
    # 遇到同样情况时，`strategy_analysis.rank_returns_on_common_support` 也会将成员排在最后而非删除，
    # 因此读者对照两处时，看到的是同一条规则。
    #
    # 在引入破产停止机制之前写入的注册表中，根本没有 `ruin` 列，但这并不表示没有破产成员。
    # 对于这样的注册表，检查会退回到当时唯一的规则，即检查夏普比率是否为空。
    """Order backtest results by validation Sharpe, ties broken by identity.

    The same rule `CandidateSet._ranked_validation_hashes` applies, so a preview ranking and a
    canonical one differ in which rows they see and in nothing else. A member with no Sharpe is
    refused rather than sorted to an end, which is what a null would otherwise do silently.

    Unless it is bankrupt. A null Sharpe used to mean exactly one thing - the run was not
    measured - and refusing was the whole of the right answer. It now means two, because a path whose equity reaches zero stops compounding and registers
    `sharpe`, `sortino`, `calmar`, `omega`, `stability` and `tail_ratio` as null on purpose:
    ranking a bankrupt path is the thing that issue exists to prevent. The `ruin` column is what
    separates the two, so this reads it rather than testing the Sharpe alone:

    * ``ruin = 1.0`` - bankrupt. It sorts last, ahead of nothing, and is never selected. It does
      not disqualify the set, because a sweep that produced one bankrupt member and eleven
      solvent ones has a perfectly good ranking of the eleven.
    * null Sharpe, no ruin flag - not measured. Refused, as before.

    Sorting last rather than dropping is what `strategy_analysis.rank_returns_on_common_support`
    already does for the same condition, so a reader comparing the two sees one rule.

    A registry written before the ruin stop has no `ruin` column at all, which is not the same as no
    bankrupt member; there the check falls back to the null test that was the whole rule then.
    """
    members = {result.hash: result for result in results}
    if not members:
        raise ValueError("ranking by validation Sharpe requires at least one result")
    table = study.backtests.table(include_preview=True)
    ruined = (
        (pl.col("ruin") == 1.0).fill_null(False) if "ruin" in table.columns else pl.lit(False)  # noqa: FBT003
    )
    rows = (
        table.filter(
            pl.col("backtest_hash").is_in(list(members)) & (pl.col("sharpe").is_not_null() | ruined)
        )
        .with_columns(ruined.alias("_ruined"))
        .sort(
            "_ruined", "sharpe", "backtest_hash", descending=[False, True, False], nulls_last=True
        )
    )
    if rows.height != len(members):
        raise ValueError("a result being ranked has no validation Sharpe recorded")
    return tuple(members[value] for value in rows.get_column("backtest_hash"))


def pre_overlay_results(
    study: Study,
    *,
    label: str,
    execution_tier: str,
    supersedes_by_set: Mapping[str, str] | None = None,
) -> tuple[BacktestResult, ...]:
    # 中文说明
    # 从产生结果的执行层级中，获取单个标签的信号与配置候选池。
    #
    # ``supersedes_by_set`` 会传给这里构建的集合。缺少它时，调用方即使为
    # `cme_futures-pre-overlay-<label>-v1` 声明了要替换的版本，仍可能被拒绝，
    # 因为正式运行分支在这里创建集合，却没有收到声明。这个问题在
    # 2026-09-19 得到了验证：周末风险流程为全部六个集合名称都传入了 ``live``，
    # 却在处理由本函数负责的那个名称时停止。
    """The signal and allocation pool for one label, at the tier that produced it.

    ``supersedes_by_set`` is forwarded to the set this builds. Without it a caller could declare
    a generation for `cme_futures-pre-overlay-<label>-v1` and still be refused, because the
    canonical branch creates that set here and the declaration never arrived: measured
    2026-09-19, when the weekend risk lane passed all six set names as ``live`` and stopped on
    the one name this function owns.
    """
    if execution_tier == "canonical":
        pool = pre_overlay_candidate_set(study, label=label, supersedes_by_set=supersedes_by_set)
        return tuple(Result.open(study, value) for value in pool.members)
    return (
        *stage_backtest_results(study, stage="signal", label=label, execution_tier=execution_tier),
        *stage_backtest_results(
            study, stage="allocation", label=label, execution_tier=execution_tier
        ),
    )


def final_validation_results(
    study: Study,
    *,
    label: str,
    execution_tier: str,
    supersedes_by_set: Mapping[str, str] | None = None,
) -> tuple[BacktestResult, ...]:
    # 中文说明
    # 单个标签的完整候选池，涵盖信号、资产配置和风险叠加三个阶段。
    """The full selection pool for one label: signal, allocation and the risk overlay."""
    if execution_tier == "canonical":
        pool = final_validation_candidate_set(
            study, label=label, supersedes_by_set=supersedes_by_set
        )
        return tuple(Result.open(study, value) for value in pool.members)
    return (
        *pre_overlay_results(
            study,
            label=label,
            execution_tier=execution_tier,
            supersedes_by_set=supersedes_by_set,
        ),
        *stage_backtest_results(study, stage="risk", label=label, execution_tier=execution_tier),
    )


def shortlist_signal_configurations(
    study: Study,
    *,
    label: str,
    limit: int,
    execution_tier: str = "canonical",
) -> tuple[BacktestResult, ...]:
    # 中文说明
    # 为每种不同的模型配置选出表现最好的信号结果。
    #
    # ``limit`` 指定必须返回的数量，而不只是上限。若其为正数且总体中没有足够的配置，函数就会抛出异常。
    # 如果调用方要求 20 种配置却只得到 8 种，就说明总体规模异常；
    # 只对这 8 种配置排序而不提示，会掩盖问题。``limit=0`` 表示请求所有不同的配置，
    # 每个 ``setup.yaml`` 中的 ``top_n_predictions.signal`` 都已采用这种写法。
    # 如果事先不知道共有多少种配置，这是请求全部配置的唯一方式，而确定这个数量
    # 恰恰是本函数要做的事。为了确保涵盖全部配置而传入足够大的数值，
    # 例如对只有 50 种配置的总体请求 999 种，则与总体规模异常的情形无法区分，同样会抛出异常。
    """Select the strongest signal result for each distinct model configuration.

    ``limit`` is a promise, not a cap: a positive one that the population cannot fill raises,
    because a caller that asked for 20 and got 8 is looking at a degenerate population and
    silently ranking the 8 would hide it. ``limit=0`` asks for every distinct configuration,
    the spelling ``top_n_predictions.signal`` already uses in every ``setup.yaml``, and is the
    only way to ask for all of them without first knowing how many there are - which is the
    one thing this function exists to compute. Asking with a number large enough to be sure,
    999 against a population of 50, is indistinguishable from the degenerate case and raises.
    """
    cap = top_n_cap(limit)
    pool = stage_backtest_results(study, stage="signal", label=label, execution_tier=execution_tier)
    selected = []
    configurations = set()
    for result in rank_by_validation_sharpe(study, pool):
        assert isinstance(result, BacktestResult)
        training = result.lineage()["training_spec"]
        key = (training["family"], training.get("config_name"))
        if key in configurations:
            continue
        configurations.add(key)
        selected.append(result)
        if len(selected) == cap:
            break
    if cap is None:
        if not selected:
            raise ValueError("signal population holds no distinct configurations")
    elif len(selected) != cap:
        raise ValueError(
            f"signal population has {len(selected)} distinct configurations, expected {limit}"
        )
    return tuple(selected)


def _union_members(study: Study, *pools: Iterable[str]) -> list[Result]:
    # 中文说明
    # 合并多个阶段的候选池，按首次出现的顺序返回不重复的结果。
    #
    # 回测由其预测和策略规格共同标识，两者都不包含筛选阶段。
    # 因此，如果后一个阶段没有改变某项配置，两个阶段注册的就是同一行。
    # 例如，若资产配置解析出的策略规格与信号阶段已经运行过的完全相同，
    # 两个阶段的候选池就会重叠。`CandidateSet.create`
    # 会拒绝重复成员，所以过去直接拼接候选池来构造并集时，恰好会在两个阶段给出相同结果时抛出异常，
    # 而这正是求并集所要处理的情形。
    """The distinct results across several stage pools, in first-seen order.

    A backtest is identified by its prediction and its strategy spec, and the funnel stage is
    not part of either. So two stages register one row whenever the later stage changed nothing
    about a configuration - an allocation that resolves to the same spec the signal stage
    already ran is exactly that - and the stages' pools then overlap. `CandidateSet.create`
    refuses a repeated member, so concatenating the pools produced a union that raised precisely
    when two stages agreed, which is the case the union exists to describe.
    """
    seen: dict[str, None] = {}
    for pool in pools:
        for value in pool:
            seen.setdefault(value, None)
    return [Result.open(study, value) for value in seen]


def pre_overlay_candidate_set(
    study: Study, *, label: str, supersedes_by_set: Mapping[str, str] | None = None
) -> CandidateSet:
    # 中文说明
    # 返回信号阶段与资产配置阶段验证结果的不可变并集。
    """Return the immutable union of signal and allocation validation results."""
    signal = CandidateSet.one(study, name=candidate_set_name("signal", label))
    allocation = CandidateSet.one(study, name=candidate_set_name("allocation", label))
    members = _union_members(study, signal.members, allocation.members)
    return _create_comparable_set(
        study,
        candidate_set_name("pre-overlay", label),
        members,
        supersedes_by_set=supersedes_by_set,
    )


def final_validation_candidate_set(
    study: Study, *, label: str, supersedes_by_set: Mapping[str, str] | None = None
) -> CandidateSet:
    # 中文说明
    # 返回涵盖信号、资产配置和风险叠加阶段的候选池。
    """Return the selection pool across signal, allocation, and risk-overlay stages."""
    pre_overlay = pre_overlay_candidate_set(study, label=label, supersedes_by_set=supersedes_by_set)
    risk = CandidateSet.one(study, name=candidate_set_name("risk", label))
    members = _union_members(study, pre_overlay.members, risk.members)
    return _create_comparable_set(
        study,
        candidate_set_name("final-validation", label),
        members,
        supersedes_by_set=supersedes_by_set,
    )


def final_selection_candidate_set(
    study: Study, *, supersedes_by_set: Mapping[str, str] | None = None
) -> CandidateSet:
    # 中文说明
    # 返回用于选定本案例配置的唯一不可变候选池。
    #
    # 直到风险叠加阶段结束，筛选流程都按标签分别运行。最终要选出的是一个案例配置，
    # 因此需要把各标签的候选池合成一个集合进行比较，
    # 标签由胜出的记录决定，无需预先固定。
    #
    # 这项比较跨越的是收益期。明确这个维度，才能理解比较的含义：
    # 两个候选池使用不同的标签产物、不同的衍生特征，
    # 以及不同的样本剔除间隔。其他条件都必须一致；如果某个成员的数据划分
    # 或执行层级与其他成员不同，候选集就会拒绝它。
    """Return the one immutable pool the case-study configuration is selected from.

    The funnel runs per label through the risk overlay. The object of selection is one
    case-study configuration, so the per-label pools are compared as a single set and the
    label comes from the row that wins rather than being fixed in advance.

    The return horizon is the axis the comparison spans, and naming it is what makes the
    comparison legible: the two pools carry different label artifacts, different derived
    features and a different purge interval. Everything else must match, and the candidate
    set refuses a member whose split or execution tier disagrees.
    """
    members = []
    for label in ALL_LABELS:
        pool = final_validation_candidate_set(
            study, label=label, supersedes_by_set=supersedes_by_set
        )
        members.extend(Result.open(study, value) for value in pool.members)
    name = "cme_futures-final-selection-v1"
    return CandidateSet.create(
        study,
        name,
        members,
        comparison_contract={"comparable_fields": list(HORIZON_DEPENDENT_PROTOCOL_FIELDS)},
        supersedes=candidate_set_supersedes(
            study, name=name, declared=(supersedes_by_set or {}).get(name)
        ),
    )


def selection_catalog(study: Study, members: Iterable[str]) -> pl.DataFrame:
    # 中文说明
    # 根据候选池中各成员的哈希值，返回已注册的相应目录行。
    #
    # 这里接收哈希值而非 `CandidateSet`，因为只有正式运行的候选池才是这种集合。
    # 预览候选池由自身缩小规模后产生的记录行组成，没有可供传入的不可变对象。
    # 两种情况下都要检查目录是否记录了每个成员。
    """Return the registered catalog rows for one selection pool, given its member hashes.

    Takes the hashes rather than a `CandidateSet` because only a canonical pool is a set: a
    preview pool is the rows its own reduced run produced, and there is no immutable object to
    pass. The check that every member is described by the catalog applies to both.
    """
    members = list(members)
    table = study.backtests.table(include_preview=True).filter(
        pl.col("backtest_hash").is_in(members)
    )
    if table.height != len(members):
        raise ValueError("the backtest catalog does not describe every candidate")
    return table.select(
        "label",
        "family",
        "config_name",
        "checkpoint_kind",
        "checkpoint_value",
        "stage",
        "signal_method",
        "allocation_method",
        "risk_method",
        "sharpe",
        "max_drawdown",
        "num_trades",
        "avg_turnover",
        "complete",
        "training_hash",
        "prediction_hash",
        "backtest_hash",
    ).sort("sharpe", "backtest_hash", descending=[True, False])
