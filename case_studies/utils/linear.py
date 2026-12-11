from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import joblib
import numpy as np
import polars as pl
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from threadpoolctl import threadpool_limits

from case_studies.research.contracts import ExecutionTier
from case_studies.research.cv import (
    require_fold_scoped_temporal_compatibility,
    require_fold_scoped_temporal_holdout_coverage,
)
from case_studies.research.identity import ResolvedSpec
from case_studies.research.models import ModelRun
from case_studies.research.recovery import ExecutionAttempt, ExecutionLedger
from case_studies.research.results import PredictionResult, Result, TrainingResult
from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.derived_params import (
    DERIVED_PARAM_SIGNIFICANT_DIGITS as _DERIVED_PARAM_SIGNIFICANT_DIGITS,
)
from case_studies.utils.derived_params import (
    quantize_derived as _quantize_shared,
)
from case_studies.utils.folds import (
    FOLD_PREPARATION_VERSION,
    PREPROCESSING_ID,
    folds_built,
    prepare_standardized_folds,
)
from case_studies.utils.registry import prediction_hash_from_parts, training_hash_from_spec
from case_studies.utils.registry.registration import _with_prediction_label
from case_studies.utils.registry.specs import canonical_json
from case_studies.utils.registry.store import _timestamps_as_utc
from case_studies.utils.runtime import cpu_seconds, resource_measurement, source_commit
from utils.modeling import (
    load_modeling_dataset,
    resolve_linear_params,
)

if TYPE_CHECKING:
    from case_studies.research.workspace import Study


# 坐标下降算法及这些拟合所用的底层 BLAS 内核按线程顺序执行归约，因此拟合结果由数据和线程池配置共同决定。在 crypto_perps_funding 的 lasso_f0.08 上实测，两组的 training_hash 均为 51c3b31a83a2，但不限制线程数时（线程池大小为 16/24），预测摘要为 37352b2ff14a4b6a，限制线程数后则为 c81ca6b5302e1dc2。这里采用固定的线程数上限，因为 -1 这样的值对应的线程数随主机而异，同一训练标识在不同读者的硬件上可能产生不同的拟合结果。
LINEAR_THREAD_LIMIT = 1

_MODEL_CLASSES = {
    "LinearRegression": LinearRegression,
    "Ridge": Ridge,
    "Lasso": Lasso,
    "ElasticNet": ElasticNet,
    "LogisticRegression": LogisticRegression,
}
from case_studies.utils.preview_fields import LINEAR_PREVIEW_FIELDS as _PREVIEW_FIELDS

# 此版本号声明运行器的行为。如果改动会改变拟合结果，就递增版本号，例如更改
# 运行器调用的模型类、超参数的推导方式、拟合过程或预测对象。
# 日志、注释、重构以及仅涉及运行记录的改动都不应导致版本号递增。
LINEAR_RUNNER_VERSION = 1

# 在这里重新导出，使运行器的调用方和测试都能沿用同一条导入语句。规则及其依据的测量结果
# 见 case_studies/utils/derived_params.py。出于同样的原因，GBM 运行器也用该模块
# 处理 Huber 损失的 delta 参数。
DERIVED_PARAM_SIGNIFICANT_DIGITS = _DERIVED_PARAM_SIGNIFICANT_DIGITS


@dataclass(frozen=True)
class LinearContext:
    folds: tuple[dict[str, Any], ...]
    fold_ids: tuple[int, ...]
    feature_names: tuple[str, ...]
    label_col: str
    eval_label_col: str | None
    date_col: str
    entity_col: str
    task_type: str
    class_values: tuple[Any, ...]
    expected_keys: pl.DataFrame
    runtime_provenance: dict[str, Any]
    prediction_split: str = "validation"
    checkpoint_kind: str = "final"
    checkpoint_value: int | None = None
    immutable_recovery: bool = False


@dataclass
class _BatchCandidate:
    index: int
    request: dict[str, Any]
    config: dict[str, Any]
    effective_params: dict[str, dict[str, Any]]
    spec: dict[str, Any] | None = None
    context: LinearContext | None = None
    training: TrainingResult | None = None
    ledger: ExecutionLedger | None = None
    attempt: ExecutionAttempt | None = None
    shards: list[Path] = field(default_factory=list)
    reused_folds: list[int] = field(default_factory=list)
    fitted_folds: list[int] = field(default_factory=list)
    fit_elapsed_s: float = 0.0
    started_at_s: float = 0.0
    started_cpu_s: float = 0.0
    result: ModelRun | None = None
    error: Exception | None = None


def _sha256(path: Path) -> str:
    # 中文说明
    # 计算拟合状态文件的摘要。恢复时会比较这些摘要，生成标识时不使用它们。
    """Digest a fitted-state artefact. Recovery compares these; identity does not use them."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_identity() -> dict[str, int | str]:
    # 中文说明
    # 通过显式声明描述此运行器的行为，无需计算源码指纹。
    #
    # 此前使用的是 ``linear.py`` 和 ``utils/modeling.py`` 的 SHA-256 摘要。这样一来，
    # 只要修改任一文件，哪怕只改一条注释、一行日志，或在重构时原样移动代码，
    # 以往登记的所有线性模型结果都会失效。这种做法无法满足一条要求：
    # 不改变结果的修复不应迫使模型重新拟合。这也解释了为什么修改相邻函数时，
    # 即使改动与当前配置无关，同一配置的结果也无法沿用。
    #
    # 现在改用显式声明。如果本模块的改动会改变拟合结果，就递增 ``LINEAR_RUNNER_VERSION``。
    # ``FOLD_PREPARATION_VERSION`` 以同样的方式跟踪各运行器共用的折准备过程。
    # ``tests/test_linear_identity.py`` 为这些版本所描述的模型系数
    # 设定了基准值。如果系数变化而版本号没有递增，测试就会失败，
    # 从而检验版本声明是否准确。
    """The behaviour of this runner, declared rather than fingerprinted.

    This used to be the SHA-256 of ``linear.py`` and ``utils/modeling.py``, which made every
    edit to either file - a comment, a log line, a refactoring that moved code without changing
    it - invalidate every linear result ever registered. That is unworkable against the rule
    that a fix which does not change a result must not force a refit, and it is why the same
    configuration could not survive an unrelated change to a neighbouring function.

    What replaces it is a declaration. ``LINEAR_RUNNER_VERSION`` is bumped when a change to this
    module would change a fitted result; ``FOLD_PREPARATION_VERSION`` covers the shared fold
    preparation the same way. ``tests/test_linear_identity.py`` pins the coefficients these
    versions claim to describe and fails when they move without a bump, so the declaration is
    checked rather than trusted.
    """
    return {
        "linear_runner": LINEAR_RUNNER_VERSION,
        "fold_preparation": FOLD_PREPARATION_VERSION,
        "preprocessing": PREPROCESSING_ID,
    }


def _runtime_identity() -> dict[str, str]:
    return {
        "joblib": importlib.metadata.version("joblib"),
        "numpy": importlib.metadata.version("numpy"),
        "scikit-learn": importlib.metadata.version("scikit-learn"),
    }


def _runtime_provenance(study: Study, *, notebook: str | None = None) -> dict[str, Any]:
    commit = source_commit(study.release_root)
    record: dict[str, Any] = {
        "entry_point": "case_studies.utils.linear",
        "packages": _runtime_identity(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "source_commit": commit,
    }
    # `notebook_path` 指明哪份笔记本生成了这条记录，`entry_point` 指明运行了哪个模块。
    # 两者回答的问题不同。多份笔记本共用这个模块是合理的，
    # 所以 `entry_point` 既无法也不应指明笔记本名称。两个字段都列在
    # `registry/specs.py:_V2_PROVENANCE_FIELDS` 中，因此都不参与生成训练标识。
    # 如果调用方没有指定笔记本，就省略笔记本路径：重建留出集请求并未运行笔记本，
    # 填错笔记本名称比留空更糟。
    if notebook:
        record["notebook_path"] = notebook
    return record


def _normalize_folds(splits: list[dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    fields = ("fold", "train_start", "train_end", "val_start", "val_end")
    return tuple(
        {
            key: int(split[key]) if key == "fold" else str(split[key])
            for key in fields
            if split.get(key) is not None
        }
        for split in splits
    )


def _select_splits(
    mds,
    request: dict[str, Any],
    label_timeline: pl.DataFrame,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cv = request.get("cv")
    if cv is None:
        splits = list(mds.splits)
        normalized = _normalize_folds(splits)
        cv_record = {
            "request": {"source": "case_study_default"},
            "folds": list(normalized),
            "identity": value_digest(pl.DataFrame(list(normalized))),
        }
    else:
        resolved = cv.resolve(label_timeline, date_col=mds.date_col)
        splits = [dict(fold) for fold in resolved.normalized_folds]
        cv_record = resolved.as_dict()

    reductions = request["preview_reductions"]
    requested_folds = reductions.get("folds")
    if requested_folds is not None:
        selected = {int(fold) for fold in requested_folds}
        splits = [split for split in splits if int(split["fold"]) in selected]
        if {int(split["fold"]) for split in splits} != selected:
            raise ValueError("preview fold reduction refers to an unavailable fold")
        cv_record = {**cv_record, "preview_folds": sorted(selected)}
    if not splits:
        raise ValueError("model request resolved no cross-validation folds")
    return splits, cv_record


def _expected_keys(folds: list[dict[str, Any]], entity_col: str, date_col: str) -> pl.DataFrame:
    frames = [
        pl.from_pandas(fold["meta"][[entity_col, date_col]])
        .with_columns(pl.lit(int(fold["fold"]), dtype=pl.Int64).alias("fold"))
        .rename({entity_col: "symbol", date_col: "timestamp"})
        .select("symbol", "timestamp", "fold")
        for fold in folds
    ]
    expected = pl.concat(frames).sort("symbol", "timestamp", "fold")
    if expected.n_unique(["symbol", "timestamp", "fold"]) != expected.height:
        raise ValueError("linear request produced duplicate expected prediction keys")
    return expected


def _load_preset(config_name: str) -> dict[str, Any]:
    from case_studies.utils.registry.specs import load_preset

    config = load_preset("linear", config_name)
    if config.get("family") != "linear":
        raise ValueError(f"preset {config_name!r} belongs to {config.get('family')!r}")
    model_class = config.get("model_class")
    if model_class not in _MODEL_CLASSES:
        raise ValueError(
            f"unsupported linear model class {model_class!r}; expected {sorted(_MODEL_CLASSES)}"
        )
    return config


def _quantize_derived(value: Any) -> Any:
    # 中文说明
    # 对由数据推导出的浮点数进行舍入，只保留有意义的有效数字。
    #
    # 参见 :mod:`case_studies.utils.derived_params`。先舍入，再记录该值并将其传给估计器，
    # 这样标识所描述的始终是实际拟合的模型。
    """Round a data-derived float to the digits that carry information.

    See :mod:`case_studies.utils.derived_params`. Applied before the value is recorded and before
    it is passed to the estimator, so the identity always describes the fitted model.
    """
    return _quantize_shared(value)


def _effective_params(config: dict[str, Any], overrides: dict[str, Any], folds) -> dict[str, dict]:
    merged = {**dict(config.get("params") or {}), **overrides}
    cls = _MODEL_CLASSES[config["model_class"]]
    supported = cls().get_params(deep=True)
    if "random_state" in supported and "random_state" not in merged:
        merged["random_state"] = 42
    candidate = {**config, "params": merged}
    effective = {}
    for fold in folds:
        resolved = resolve_linear_params(candidate, fold["X_train"], fold["y_train"])
        resolved = {key: _quantize_derived(value) for key, value in resolved.items()}
        try:
            model = cls(**resolved)
        except TypeError as exc:
            raise ValueError(
                f"invalid parameters for {config['model_class']}: {sorted(resolved)}"
            ) from exc
        effective[str(int(fold["fold"]))] = model.get_params(deep=True)
    return effective


def _fixed_effective_params(
    config: dict[str, Any],
    overrides: dict[str, Any],
    fold_ids: tuple[int, ...],
) -> dict[str, dict[str, Any]] | None:
    merged = {**dict(config.get("params") or {}), **overrides}
    if "alpha_frac" in merged:
        return None
    cls = _MODEL_CLASSES[config["model_class"]]
    supported = cls().get_params(deep=True)
    if "random_state" in supported and "random_state" not in merged:
        merged["random_state"] = 42
    try:
        resolved = cls(**merged).get_params(deep=True)
    except TypeError as exc:
        raise ValueError(
            f"invalid parameters for {config['model_class']}: {sorted(merged)}"
        ) from exc
    return {str(fold_id): dict(resolved) for fold_id in fold_ids}


def _boundary_literal(dtype: pl.DataType, value: Any) -> pl.Expr:
    raw = str(value)
    if dtype == pl.Date:
        return pl.lit(datetime.fromisoformat(raw[:10]).date())
    if dtype.base_type() == pl.Datetime:
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError:
            parsed = datetime.fromisoformat(f"{raw[:10]}T00:00:00")
        return pl.lit(parsed).cast(dtype)
    return pl.lit(value).cast(dtype)


def _expected_keys_from_dataset(
    dataset: pl.DataFrame,
    splits: list[dict[str, Any]],
    *,
    entity_col: str,
    date_col: str,
    label_col: str,
) -> pl.DataFrame:
    dtype = dataset.schema[date_col]
    label_valid = pl.col(label_col).is_not_null()
    if dataset.schema[label_col] in {pl.Float32, pl.Float64}:
        label_valid &= pl.col(label_col).is_not_nan()
    frames = []
    for split in splits:
        val_start = split.get("val_start", split.get("test_start"))
        val_end = split.get("val_end", split.get("test_end"))
        frame = (
            dataset.filter(
                (pl.col(date_col) >= _boundary_literal(dtype, val_start))
                & (pl.col(date_col) <= _boundary_literal(dtype, val_end))
                & label_valid
            )
            .select(entity_col, date_col)
            .with_columns(pl.lit(int(split["fold"]), dtype=pl.Int64).alias("fold"))
            .rename({entity_col: "symbol", date_col: "timestamp"})
            .select("symbol", "timestamp", "fold")
        )
        if frame.is_empty():
            raise ValueError(f"linear request produced no validation keys for fold {split['fold']}")
        frames.append(frame)
    expected = pl.concat(frames).sort("symbol", "timestamp", "fold")
    if expected.n_unique(["symbol", "timestamp", "fold"]) != expected.height:
        raise ValueError("linear request produced duplicate expected prediction keys")
    return expected


def _build_resolved_request(
    study: Study,
    request: dict[str, Any],
    *,
    label_ref,
    mds,
    splits: list[dict[str, Any]],
    cv_record: dict[str, Any],
    config: dict[str, Any],
    effective: dict[str, dict[str, Any]],
    expected: pl.DataFrame,
    folds: tuple[dict[str, Any], ...],
    runtime_provenance: dict[str, Any],
) -> tuple[dict[str, Any], LinearContext]:
    tier = ExecutionTier(request["execution_tier"])
    reductions = dict(request["preview_reductions"])
    max_symbols = int(reductions.get("max_symbols", 0))
    train_sample_frac = float(reductions.get("train_sample_frac", 1.0))
    entity_col = mds.entity_cols[0]
    input_lineage = mds.input_lineage
    computation = {
        "label_artifact": {"digest": label_ref.digest, "name": label_ref.name},
        "feature_artifacts": input_lineage["artifacts"],
        "feature_names": list(mds.feature_names),
        "task": {
            "type": mds.task_type,
            "class_values": list(mds.class_values),
            "continuous_eval_label": label_ref.definition.continuous_eval_label,
        },
        "cv": cv_record,
        "model": {
            "class": config["model_class"],
            "implementation": "scikit-learn",
            "objective": "classification" if mds.task_type == "classification" else "regression",
            "effective_params_by_fold": effective,
        },
        "preprocessing": {
            "imputer": {"class": "SimpleImputer", "strategy": "median"},
            "scaler": {"class": "StandardScaler", "with_mean": True, "with_std": True},
        },
        "numerics": {
            "thread_limit": LINEAR_THREAD_LIMIT,
            "deterministic_reduction": True,
        },
        "checkpoint_schedule": [{"kind": "final", "value": None}],
        "expected_prediction_keys": {
            "digest": value_digest(expected, ("symbol", "timestamp", "fold")),
            "n_rows": expected.height,
            "n_folds": expected.get_column("fold").n_unique(),
        },
        "input_data_spec": input_lineage,
        "sampling": {"train_sample_frac": train_sample_frac, "max_symbols": max_symbols},
        "source_identity": _source_identity(),
        "runtime_identity": _runtime_identity(),
    }
    if tier is ExecutionTier.PREVIEW:
        computation["preview_reductions"] = reductions
    spec = ResolvedSpec.create(
        family="linear",
        label=label_ref.name,
        seed=42,
        computation=computation,
        provenance=runtime_provenance,
        config_name=request["config_name"],
        execution_tier=tier.value,
    ).as_dict()
    context = LinearContext(
        folds=folds,
        fold_ids=tuple(int(split["fold"]) for split in splits),
        feature_names=tuple(mds.feature_names),
        label_col=mds.label_col,
        eval_label_col=mds.eval_label_col,
        date_col=mds.date_col,
        entity_col=entity_col,
        task_type=mds.task_type,
        class_values=tuple(mds.class_values),
        expected_keys=expected,
        runtime_provenance=runtime_provenance,
    )
    return spec, context


# 这是当前正在解析的各个配置所用的、已完成联接的数据集。同一标签的所有配置都读取同一个数据集。
# 如果为每个配置重新读取一次，在 etfs 上每次耗时 0.8s，在面板数据上则慢得多，
# 因为两个面板的特征 parquet 文件分别为 4.2 GB 和 6.8 GB，而 etfs 的文件只有 140 MB。
#
# 缓存只保留一个条目，每次复用前都重新验证。只有决定加载器返回值的所有因素都未改变，
# 复用加载器先前返回的结果才是安全的。因此，条目记录了生成它的加载器
# 及当时输入文件的状态。即使命中缓存，只要无法确认这两者都未改变，
# 就丢弃该条目。跳过这项检查，会导致运行过程读到
# 已被此次运行替换掉的旧数据集。
_INPUT_MEMO: dict[tuple[str, str, str, int], tuple[Any, Any, Any, tuple]] = {}


def _artifact_stamp(mds: Any) -> tuple:
    # 中文说明
    # 用于构建数据集的每个文件的大小和修改时间。
    """Size and modification time of every file the dataset was built from."""
    artifacts = (getattr(mds, "lineage_inputs", None) or {}).get("artifacts") or {}
    stamp = []
    for name, path in sorted(artifacts.items()):
        try:
            info = Path(path).stat()
            stamp.append((name, info.st_size, info.st_mtime_ns))
        except OSError:
            stamp.append((name, None, None))
    return tuple(stamp)


def _config_stamp(study: Study) -> str:
    # 中文说明
    # 计算用于划分滚动前推验证各折的配置摘要。
    #
    # 产物标记涵盖特征文件和标签文件。各折的边界另有来源：
    # `setup.yaml` 保存滚动前推验证的参数。修改其中一个参数就会改变 `mds.splits`，
    # 无需改动任何 parquet 文件。这里根据文件内容生成标记，因为有实质影响的修改往往不改变内容长度，
    # 例如将 `train_size: 4D` 改为
    # `train_size: 3D`，文件大小和修改时间都保持不变。
    """Digest of the configuration the walk-forward folds are derived from.

    The artifact stamp covers the feature and label files. The fold boundaries do not come from
    those: `setup.yaml` holds the walk-forward parameters, and editing one changes `mds.splits`
    without touching a parquet file. Stamping by content rather than by size and modification
    time because the edits that matter are often the same length - `train_size: 4D` to
    `train_size: 3D` leaves both unchanged.
    """
    root = Path(study.root) / "config"
    if not root.is_dir():
        return ""
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.yaml")):
        digest.update(str(path.relative_to(root)).encode())
        try:
            digest.update(path.read_bytes())
        except OSError:
            digest.update(b"\x00unreadable")
    return digest.hexdigest()


def _load_inputs(study: Study, request: dict[str, Any], tier, max_symbols: int):
    key = (study.case_study, request["label"], str(tier.value), max_symbols)
    cached = _INPUT_MEMO.get(key)
    if cached is not None:
        label_ref, mds, loader, stamp = cached
        if loader is load_modeling_dataset and stamp == (
            _artifact_stamp(mds),
            _config_stamp(study),
        ):
            return label_ref, mds
        _INPUT_MEMO.clear()
    label_ref = study.labels.get(request["label"], execution_tier=tier)
    mds = load_modeling_dataset(study.case_study, label_ref.name, max_symbols=max_symbols)
    _INPUT_MEMO.clear()
    _INPUT_MEMO[key] = (
        label_ref,
        mds,
        load_modeling_dataset,
        (_artifact_stamp(mds), _config_stamp(study)),
    )
    return label_ref, mds


def clear_input_memo() -> None:
    # 中文说明
    # 释放当前缓存的数据集。用于测试，也用于在切换标签时释放内存。
    """Drop the held dataset. For tests, and for freeing memory between labels."""
    _INPUT_MEMO.clear()


def _load_batch_base(
    study: Study,
    request: dict[str, Any],
    *,
    inputs: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    tier = ExecutionTier(request["execution_tier"])
    reductions = dict(request["preview_reductions"])
    unknown_reductions = set(reductions) - _PREVIEW_FIELDS
    if unknown_reductions:
        raise ValueError(f"unsupported linear preview reductions: {sorted(unknown_reductions)}")
    study.require_writable()
    study.activate(tier)
    max_symbols = int(reductions.get("max_symbols", 0))
    train_sample_frac = float(reductions.get("train_sample_frac", 1.0))
    if not 0 < train_sample_frac <= 1:
        raise ValueError("train_sample_frac must be in (0, 1]")
    if inputs is None:
        label_ref, mds = _load_inputs(study, request, tier, max_symbols)
    else:
        label_ref, mds = inputs
    if mds.date_col != "timestamp" or not mds.entity_cols:
        raise ValueError("linear runner requires timestamp and an entity key")
    entity_col = mds.entity_cols[0]
    if entity_col not in {"product", "symbol"}:
        raise ValueError(f"linear runner does not support entity key {entity_col!r}")
    label_timeline = label_ref.load().select(mds.date_col).unique()
    splits, cv_record = _select_splits(mds, request, label_timeline)
    if (
        request.get("cv") is not None
        and mds.temporal_by_fold is not None
        and mds.temporal_keys
        and mds.temporal_feature_names
    ):
        require_fold_scoped_temporal_compatibility(splits, mds.temporal_artifact_splits)
    expected = _expected_keys_from_dataset(
        mds.dataset,
        splits,
        entity_col=entity_col,
        date_col=mds.date_col,
        label_col=mds.label_col,
    )
    return {
        "train_sample_frac": train_sample_frac,
        "label_ref": label_ref,
        "mds": mds,
        "splits": splits,
        "cv_record": cv_record,
        "expected": expected,
        "runtime_provenance": _runtime_provenance(study, notebook=request.get("notebook")),
    }


def _input_compatibility_key(request: dict[str, Any]) -> tuple[str, str, int]:
    reductions = request["preview_reductions"]
    return (
        request["label"],
        request["execution_tier"],
        int(reductions.get("max_symbols", 0)),
    )


def _compatibility_key(request: dict[str, Any]) -> str:
    cv = request.get("cv")
    cv_value = asdict(cv) if cv is not None else None
    reductions = request["preview_reductions"]
    return canonical_json(
        {
            "label": request["label"],
            "execution_tier": request["execution_tier"],
            "cv": cv_value,
            "folds": reductions.get("folds"),
            "max_symbols": reductions.get("max_symbols", 0),
            "train_sample_frac": reductions.get("train_sample_frac", 1.0),
            "preprocessing": "median-imputer-standard-scaler/v1",
        }
    )


def resolve_model_request(study: Study, request: dict[str, Any]):
    base = _load_batch_base(study, request)
    mds = base["mds"]
    # 与批处理规划器使用同一套数据准备流程。此前两套实现得到的标准化设计矩阵
    # 相差 1.4e-11，这足以改变每一个由数据推导出的 alpha 值，
    # 使同一份配置声明产生两个训练标识。
    folds = prepare_standardized_folds(
        mds, base["splits"], train_sample_frac=base["train_sample_frac"]
    )
    if len(folds) != len(base["splits"]):
        raise ValueError("linear request did not prepare every declared fold")

    config = _load_preset(request["config_name"])
    effective = _effective_params(config, request["overrides"], folds)
    return _build_resolved_request(
        study,
        request,
        label_ref=base["label_ref"],
        mds=mds,
        splits=base["splits"],
        cv_record=base["cv_record"],
        config=config,
        effective=effective,
        expected=base["expected"],
        folds=tuple(folds),
        runtime_provenance=base["runtime_provenance"],
    )


def _require_holdout_temporal_features(mds, split: dict[str, Any]) -> None:
    # 中文说明
    # 如果按折生成的时序特征产物未覆盖留出集折，就拒绝按该折重新生成键。
    #
    # 阶段 04 为每个验证折分别写入基于模型的特征。`locked_holdout_split` 从规格的交叉验证定义中
    # 取得留出集折的 ID，默认值为 0。以下两种错误
    # 都不会报错：
    #
    # - 如果产物中没有留出集折的 ID，联接就匹配不到任何时序数据行，模型拟合时使用的特征
    #   将全部为空，与选出模型时使用的特征不同。
    # - 如果留出集折的 ID 与验证折的 ID 相同（默认 ID 为 0，而每个案例研究都有折 0），
    #   联接就会成功匹配到用该验证折的训练窗口拟合出的特征，
    #   而这个窗口在留出区间开始前就已结束。整个过程不会抛出异常，
    #   留出集评估结果却是用错误时期的特征算出来的。
    #
    # 这里要检查的是覆盖范围，无需检查折边界是否兼容。
    # `gbm.py` 和 `latent_factors/adapter.py:603` 也走这个分支。兼容性检查询问产物中
    # 是否声明了边界相同的折。留出集折总是在阶段 04 运行结束后才推导出来，因此产物中从未声明过该折。
    # 若为补上声明而重建产物，就会改变模型选择时所依据的
    # sha256。在这里检查兼容性，曾导致采用按折生成的模型特征、且由线性模型承担留出集评估的案例
    # 一律无法在留出集划分上重新拟合。特征按
    # (entity, date) 联接，因此运行所需的是覆盖训练和评估日期的数据行。
    #
    # `reconstruct_locked_request` 也执行同一项检查。这里再检查一次，
    # 可以在构建留出集规格时就拒绝不符合要求的请求，
    # 无需等到规格登记之后。
    """Refuse to re-key onto a holdout fold the fold-scoped temporal artifact does not cover.

    Stage 04 writes model-based features per validation fold, and `locked_holdout_split` takes
    the holdout fold's id from the spec's CV, defaulting to 0. Both ways of getting this wrong
    are silent:

    - a holdout id absent from the artifact joins no temporal rows, and the model fits on
      all-null features rather than the ones it was selected with;
    - a holdout id that collides with a validation id - id 0 is the default, and every case
      study has a fold 0 - joins successfully against features fitted on that validation
      fold's training window, which ends before the holdout interval begins. Nothing raises;
      the holdout number is simply computed from the wrong feature vintage.

    The question asked is COVERAGE, not fold-boundary compatibility, and this is the same branch
    `gbm.py` and `latent_factors/adapter.py:603` take. Compatibility asks whether the artifact
    declares a fold with this geometry; for a holdout it never does, because the fold is derived
    after stage 04 ran and the artifact cannot be rebuilt to declare it without changing the
    sha256 the selection was made under. Asking it here refused every holdout refit on a
    linear-carried case study with fold-scoped model-based features. The features are joined by
    (entity, date), so what the run needs is rows spanning the dates it trains and evaluates on.

    `reconstruct_locked_request` runs the same check. Checking here as well means the refusal
    happens while the holdout specification is still being built, rather than after it is
    registered.
    """
    if mds.temporal_by_fold is None or not mds.temporal_keys or not mds.temporal_feature_names:
        return
    try:
        require_fold_scoped_temporal_holdout_coverage(
            split,
            mds.temporal_by_fold,
            source_timeline=mds.dataset.get_column(mds.date_col),
            declared_folds=mds.temporal_artifact_splits,
            date_col=mds.date_col,
        )
    except ValueError as exc:
        raise ValueError(
            f"holdout fold {int(split['fold'])} "
            f"({split['train_start']}..{split['train_end']} train, "
            f"{split['val_start']}..{split['val_end']} evaluation) is not covered by the "
            f"fold-scoped temporal artifact. The {len(mds.temporal_feature_names)} model-based "
            "features would be joined from the wrong rows or from none at all, so the holdout "
            "would not evaluate the configuration selection ranked. Check that stage 04 emitted "
            "model-based feature rows spanning the holdout window; do NOT regenerate the "
            "artifact to add a fold declaration, which moves a digest the selection was made "
            "under and buys nothing this check reads."
        ) from exc


def rekey_holdout_spec(
    study: Study,
    spec: dict[str, Any],
    *,
    validation_spec: dict[str, Any],
) -> None:
    # 中文说明
    # 锁定前，根据留出集折就地重新计算由折推导出的字段。
    #
    # 传入 ``spec`` 时，其交叉验证划分已替换为推导出的单个留出集折，但
    # ``expected_prediction_keys`` 和 ``effective_params_by_fold`` 描述的仍是验证折。
    # 锁定后，``validate_locked_expected_keys`` 和
    # ``reconstruct_locked_request`` 会检查这两个字段。如果沿用原值，锁定的规格会在执行时失败；
    # 如果删去这两个字段，又会因其他原因失败。因此必须重新计算。
    #
    # 重新计算不能用复制代替。凡是采用 ``alpha_frac`` 的配置，其惩罚参数都由数据推导，
    # 具体取值取决于本折的训练样本。因此，留出集折的 alpha 值与每个验证折的值都不同，
    # 沿用任一验证折的值，锁定的模型就会与模型选择时选出的模型不同。
    # 在 ``fx_pairs`` 上实测，84 个线性模型规格中有 48 个的参数随折变化，
    # ``lasso_f0.85`` 就是其中之一。
    #
    # 参数的推导规则保存在预设中，规格里只记录推导出的值。
    # 因此，先通过 ``config_name`` 加载预设，再**用一个已有记录的验证折核验，
    # 通过后才采用该预设**。如果重新应用规则无法复现规格中记录的参数，
    # 说明预设在验证运行之后发生了变化。此时用它推导留出集参数，
    # 就会在没有任何提示的情况下锁定另一套配置。一个折就足以查明这种情况，
    # 检查八个折则需要做八次折准备。
    """Recompute the fold-derived fields against the holdout fold, in place, before a lock.

    ``spec`` arrives with its CV already replaced by the single derived holdout fold, and with
    ``expected_prediction_keys`` and ``effective_params_by_fold`` still describing the VALIDATION
    folds. Both are checked after the lock by ``validate_locked_expected_keys`` and by
    ``reconstruct_locked_request``, so carrying them forward produces a lock that fails at
    execution and dropping them produces one that fails differently. They have to be recomputed.

    Recomputing is not copying. A data-derived penalty - any ``alpha_frac`` configuration - is
    resolved from the training rows of its own fold, so the holdout fold's alpha is a different
    number from every validation fold's, and carrying one forward would lock a model that is not
    the model selection chose. Measured on ``fx_pairs``: 48 of 84 linear specs vary their
    parameters across folds, ``lasso_f0.85`` among them.

    The rule that derives them lives in the preset, not in the spec, which records only the
    resolved values. So the preset is loaded by ``config_name`` and **verified against a recorded
    validation fold before it is trusted**: if replaying the rule does not reproduce the
    parameters the spec already carries, the preset has changed since the validation run and
    deriving the holdout parameters from it would silently lock a different configuration. One
    fold is enough to establish that, and eight would cost eight fold preparations.
    """
    from case_studies.research.models import locked_holdout_split

    computation = spec["computation"]
    label_ref = study.labels.get(spec["label"], execution_tier=ExecutionTier.CANONICAL)
    mds = load_modeling_dataset(study.case_study, label_ref.name, max_symbols=0)
    if mds.date_col != "timestamp" or not mds.entity_cols:
        raise ValueError("locked linear runner requires timestamp and an entity key")
    entity_col = mds.entity_cols[0]

    split = locked_holdout_split(spec, mds.dataset, mds.date_col, study.case_study)
    _require_holdout_temporal_features(mds, split)
    expected = _expected_keys_from_dataset(
        mds.dataset,
        [split],
        entity_col=entity_col,
        date_col=mds.date_col,
        label_col=mds.label_col,
    )
    computation["expected_prediction_keys"] = {
        "digest": value_digest(expected, ("symbol", "timestamp", "fold")),
        "n_rows": expected.height,
        "n_folds": expected.get_column("fold").n_unique(),
    }

    model = computation.get("model")
    if not isinstance(model, dict) or "effective_params_by_fold" not in model:
        return
    recorded = model["effective_params_by_fold"]
    if not isinstance(recorded, dict) or not recorded:
        raise ValueError("locked linear spec records no effective parameters to re-key")

    config = _load_preset(spec["config_name"])
    validation_folds = _normalize_folds(validation_spec["computation"]["cv"]["folds"])
    witness = next((fold for fold in validation_folds if str(int(fold["fold"])) in recorded), None)
    if witness is None:
        raise ValueError(
            "locked linear spec records parameters for no fold the validation CV declares"
        )
    witness_id = str(int(witness["fold"]))
    replayed = _effective_params(
        config, {}, prepare_standardized_folds(mds, [dict(witness)], train_sample_frac=1.0)
    )
    if replayed.get(witness_id) != recorded[witness_id]:
        raise ValueError(
            f"preset {spec['config_name']!r} no longer reproduces the recorded parameters for "
            f"validation fold {witness_id}: {replayed.get(witness_id)!r} != "
            f"{recorded[witness_id]!r}. The holdout parameters are derived from this preset, so "
            "locking now would evaluate a configuration other than the one selection ranked."
        )

    holdout_folds = prepare_standardized_folds(mds, [split], train_sample_frac=1.0)
    if not holdout_folds:
        raise ValueError("locked linear holdout fold could not be prepared")
    model["effective_params_by_fold"] = _effective_params(config, {}, holdout_folds)


def reconstruct_locked_request(
    study: Study,
    spec: dict[str, Any],
    *,
    checkpoint_kind: str,
    checkpoint_value: int | None,
):
    # 中文说明
    # 在不查阅可变预设的情况下，重建线性模型在留出集划分上的拟合过程。
    """Reconstruct a linear holdout fit without consulting a mutable preset."""
    from case_studies.research.models import (
        ResolvedModelRequest,
        locked_holdout_split,
        validate_locked_expected_keys,
    )

    study.require_writable()
    study.activate(ExecutionTier.CANONICAL)
    if spec.get("seed") != 42:
        raise ValueError("locked linear seed cannot be reproduced")
    computation = spec["computation"]
    sampling = computation.get("sampling")
    if sampling != {"train_sample_frac": 1.0, "max_symbols": 0}:
        raise ValueError("locked linear holdout requires an unreduced canonical dataset")
    label_ref = study.labels.get(spec["label"], execution_tier=ExecutionTier.CANONICAL)
    mds = load_modeling_dataset(study.case_study, label_ref.name, max_symbols=0)
    if mds.date_col != "timestamp" or not mds.entity_cols:
        raise ValueError("locked linear runner requires timestamp and an entity key")
    entity_col = mds.entity_cols[0]
    if entity_col not in {"product", "symbol"}:
        raise ValueError(f"locked linear runner does not support entity key {entity_col!r}")

    expected_inputs = {
        "label_artifact": {"digest": label_ref.digest, "name": label_ref.name},
        "feature_artifacts": mds.input_lineage["artifacts"],
        "feature_names": list(mds.feature_names),
        "input_data_spec": mds.input_lineage,
        "source_identity": _source_identity(),
        "runtime_identity": _runtime_identity(),
        "task": {
            "type": mds.task_type,
            "class_values": list(mds.class_values),
            "continuous_eval_label": label_ref.definition.continuous_eval_label,
        },
        "preprocessing": {
            "imputer": {"class": "SimpleImputer", "strategy": "median"},
            "scaler": {"class": "StandardScaler", "with_mean": True, "with_std": True},
        },
        "checkpoint_schedule": [{"kind": "final", "value": None}],
    }
    for name, expected_value in expected_inputs.items():
        if computation.get(name) != expected_value:
            raise ValueError(f"locked linear {name} does not match the available computation")
    if (checkpoint_kind, checkpoint_value) != ("final", None):
        raise ValueError("linear holdout supports only the final checkpoint")

    split = locked_holdout_split(spec, mds.dataset, mds.date_col, study.case_study)
    if mds.temporal_by_fold is not None and mds.temporal_keys and mds.temporal_feature_names:
        # 这里检查覆盖范围，无需检查折边界是否兼容。出于同样的原因，`latent_factors/adapter.py:603`
        # 和 `gbm.py` 已经采用这一分支。兼容性检查询问阶段 04 的产物
        # 是否声明了边界相同的折。对于留出集，这个问题没有合适的答案：
        # 留出集折在阶段 04 运行结束后才推导出来，因此产物没有声明该折，
        # 而为了补上声明重建产物又会改变模型选择时所依据的 sha256。
        # 特征按 (entity, date) 联接，因此运行所需的是覆盖训练和评估日期的数据行，
        # 无需专门为留出集标记一个折。
        require_fold_scoped_temporal_holdout_coverage(
            split,
            mds.temporal_by_fold,
            source_timeline=mds.dataset.get_column(mds.date_col),
            declared_folds=mds.temporal_artifact_splits,
            date_col=mds.date_col,
        )
    expected = _expected_keys_from_dataset(
        mds.dataset,
        [split],
        entity_col=entity_col,
        date_col=mds.date_col,
        label_col=mds.label_col,
    )
    validate_locked_expected_keys(spec, expected)
    # 留出集拟合的数据准备方式必须与交叉验证拟合时完全一致，
    # 否则留出集评估的模型就与选出的模型不同。
    folds = prepare_standardized_folds(mds, [split], train_sample_frac=1.0)
    if not folds:
        raise ValueError("locked linear holdout fold could not be prepared")
    fold = folds[0]

    model = computation.get("model")
    if not isinstance(model, dict) or model.get("class") not in _MODEL_CLASSES:
        raise ValueError("locked linear model class cannot be reconstructed")
    fold_id = str(split["fold"])
    effective = model.get("effective_params_by_fold")
    if not isinstance(effective, dict) or set(effective) != {fold_id}:
        raise ValueError("locked linear model must declare parameters for the holdout fold")
    params = effective[fold_id]
    try:
        reconstructed = _MODEL_CLASSES[model["class"]](**params).get_params(deep=True)
    except TypeError as exc:
        raise ValueError("locked linear model parameters cannot be reconstructed") from exc
    if reconstructed != params:
        raise ValueError("locked linear model parameters do not reproduce exactly")
    expected_model = {
        "class": model["class"],
        "implementation": "scikit-learn",
        "objective": "classification" if mds.task_type == "classification" else "regression",
        "effective_params_by_fold": effective,
    }
    if model != expected_model:
        raise ValueError("locked linear model specification is unsupported")

    context = LinearContext(
        folds=(fold,),
        fold_ids=(int(split["fold"]),),
        feature_names=tuple(mds.feature_names),
        label_col=mds.label_col,
        eval_label_col=mds.eval_label_col,
        date_col=mds.date_col,
        entity_col=entity_col,
        task_type=mds.task_type,
        class_values=tuple(mds.class_values),
        expected_keys=expected,
        runtime_provenance=_runtime_provenance(study),
        prediction_split="holdout",
        checkpoint_kind=checkpoint_kind,
        checkpoint_value=checkpoint_value,
        immutable_recovery=True,
    )
    return ResolvedModelRequest(study, "linear", spec, context)


def _cached_run(study: Study, spec: dict[str, Any], context: LinearContext) -> ModelRun | None:
    training_hash = training_hash_from_spec(spec)
    prediction_hash = prediction_hash_from_parts(
        training_hash,
        context.checkpoint_value,
        context.prediction_split,
        checkpoint_kind=context.checkpoint_kind,
        identity_version=spec["identity_version"],
    )
    try:
        training = Result.open(
            study,
            training_hash,
            include_preview=spec["execution_tier"] == "preview",
        )
        prediction = Result.open(
            study,
            prediction_hash,
            include_preview=spec["execution_tier"] == "preview",
        )
    except KeyError:
        return None
    if not isinstance(training, TrainingResult) or not isinstance(prediction, PredictionResult):
        return None
    model_dir = training.root / "run_log" / "training" / training.hash / "models"
    if not prediction.complete:
        return None
    manifest = model_dir / "manifest.json"
    expected_files = {f"fold_{fold_id}.joblib" for fold_id in context.fold_ids}
    if not manifest.is_file():
        return None
    record = json.loads(manifest.read_text())
    if set(record.get("files") or {}) != expected_files:
        return None
    if any(_sha256(model_dir / name) != digest for name, digest in record["files"].items()):
        return None
    if context.immutable_recovery:
        ledger = ExecutionLedger(study, training.root)
        shard_dir = training.root / "run_log" / "training" / training.hash / "prediction_folds"
        for fold_id in context.fold_ids:
            params = spec["computation"]["model"]["effective_params_by_fold"][str(fold_id)]
            if not ledger.reusable_fold(
                training_hash=training.hash,
                candidate_identity=training.hash,
                fold_id=fold_id,
                fitted_state=model_dir / f"fold_{fold_id}.joblib",
                prediction_shard=shard_dir / f"fold_{fold_id}.parquet",
                resolved_settings=params,
            ):
                return None
    return ModelRun(
        training=training,
        predictions=(prediction,),
        diagnostics={
            "cache_hit": True,
            "reused_folds": sorted(context.fold_ids),
            "fitted_folds": [],
        },
    )


def _fold_predictions(model: Any, fold: dict[str, Any], context: LinearContext) -> np.ndarray:
    if context.task_type == "classification":
        predict_proba = getattr(model, "predict_proba", None)
        if not callable(predict_proba):
            raise ValueError("classification linear model must expose predict_proba")
        probabilities = predict_proba(fold["X_val"])
        predictions = probabilities @ np.asarray(sorted(context.class_values), dtype=np.float64)
    else:
        predictions = np.asarray(model.predict(fold["X_val"]), dtype=np.float64)
    fold_id = int(fold["fold"])
    # 预测值中出现非有限值表明数值计算失败，运行随即终止。预测值恒定则不属于这种情况：
    # 如果某个配置的惩罚项使某一折的所有系数都变为零，那么该折每个样本的预测值都会等于截距。
    # 这是遍历惩罚强度时可能出现的正常结果，
    # 网格搜索的目的之一就是揭示这种情况。评分层已对此作了处理：
    # 如果某一折的预测值在横截面上没有差异，该折就没有 IC。总体指标只汇总得到 IC 的折，
    # 并列显示的 `n_folds_ic` 和 `n_folds` 可以看出少算了多少折
    # （`registry/metrics.py`）。过去在这里抛出异常，会因为一个配置退化而终止整批配置的运行。
    # 某个二分类标签就曾因为其中一个配置退化而损失了 28 个配置的结果。
    if not np.isfinite(predictions).all():
        raise ValueError(f"linear fold {fold_id} produced non-finite predictions")
    return predictions


def _prediction_frame(
    fold: dict[str, Any], predictions: np.ndarray, context: LinearContext
) -> pl.DataFrame:
    fold_id = int(fold["fold"])
    metadata = fold.get("meta_pl")
    if metadata is not None:
        frame = metadata.select(context.entity_col, context.date_col)
    else:
        frame = pl.from_pandas(fold["meta"][[context.entity_col, context.date_col]])
    frame = frame.with_columns(
        pl.lit(fold_id, dtype=pl.Int64).alias("fold"),
        pl.Series("prediction", predictions),
        pl.Series("actual", fold["y_val"]),
    )
    if fold.get("y_eval") is not None:
        frame = frame.with_columns(pl.Series("eval_actual", fold["y_eval"]))
    return frame.rename({context.entity_col: "symbol", context.date_col: "timestamp"}).with_columns(
        pl.col("timestamp").cast(context.expected_keys.schema["timestamp"])
    )


def _record_runtime(
    study: Study,
    training: TrainingResult,
    *,
    elapsed_s: float,
    cpu_s: float | None = None,
    fit_s: float | None = None,
) -> None:
    # 中文说明
    # 在注册表的对应行中记录本次训练运行的资源开销。
    #
    # 单看实际耗时，无法区分一次运行是用满了机器资源，还是把时间花在了等待上。
    # 因此还要记录 CPU 秒数及其与实际耗时的比值。两份笔记本能否共用一台机器，
    # 则取决于峰值常驻内存。这些测量值会写入注册表，不只保存在本次运行的
    # ``runtime.json`` 中，因为再次登记同一标识时会逐字节比对该文件，
    # 而调度下一次运行的查询会读取注册表中的
    # 对应列。
    """Record what this training run cost, against its registry row.

    Wall time on its own cannot tell a run that saturated the machine from one that spent the
    time waiting, so CPU seconds and the ratio between them go with it, and peak resident memory
    decides whether two notebooks can share the machine. The measurement lands in the registry
    rather than only in the run's ``runtime.json``: the artifact is compared byte for byte when
    the same identity is registered again, and the query that schedules the next run reads the
    column.
    """
    from case_studies.utils.registry.registration import record_training_runtime

    record_training_runtime(
        study.case_study,
        training.hash,
        case_dir=training.root,
        measured=resource_measurement(elapsed_s=elapsed_s, cpu_s=cpu_s, fit_s=fit_s),
    )


def _fit_or_reuse_fold(
    spec: dict[str, Any],
    context: LinearContext,
    training: TrainingResult,
    ledger: ExecutionLedger,
    fold: dict[str, Any],
) -> tuple[Path, bool, float]:
    # 中文说明
    # 在一个折上拟合一种配置，并返回保存该折结果的分片路径。
    #
    # 返回路径而非数据帧，可以限制每个兼容组的内存占用。按折优先执行时，
    # 组内所有配置依次使用同一个准备好的折进行拟合。如果返回数据帧，
    # 它就会一直保留到相应配置处理完毕，而所有配置都要等到最后一折结束后
    # 才会同时完成。
    """Fit one fold of one configuration, and return the shard it is persisted in.

    Returning the path rather than the frame is what bounds a compatibility group. Fold-major
    execution fits every configuration in the group against one prepared fold, so a returned
    frame is retained until that configuration finishes - which is after the last fold, for
    every configuration at once.
    """
    fold_id = int(fold["fold"])
    params = spec["computation"]["model"]["effective_params_by_fold"][str(fold_id)]
    model_dir = training.root / "run_log" / "training" / training.hash / "models"
    shard_dir = training.root / "run_log" / "training" / training.hash / "prediction_folds"
    model_dir.mkdir(parents=True, exist_ok=True)
    shard_dir.mkdir(parents=True, exist_ok=True)
    artifact = model_dir / f"fold_{fold_id}.joblib"
    shard = shard_dir / f"fold_{fold_id}.parquet"
    if ledger.reusable_fold(
        training_hash=training.hash,
        candidate_identity=training.hash,
        fold_id=fold_id,
        fitted_state=artifact,
        prediction_shard=shard,
        resolved_settings=params,
    ):
        return shard, True, 0.0
    completed = ledger.fold_completion_exists(
        training_hash=training.hash,
        candidate_identity=training.hash,
        fold_id=fold_id,
    )
    if context.immutable_recovery and completed:
        raise ValueError(f"locked linear fold {fold_id} has conflicting persisted artifacts")
    if context.immutable_recovery and artifact.is_file() and shard.is_file():
        try:
            persisted = joblib.load(artifact)
            if persisted.get("feature_names") != context.feature_names:
                raise ValueError("feature identity changed")
            recovered = _prediction_frame(
                fold,
                _fold_predictions(persisted["model"], fold, context),
                context,
            )
            if not pl.read_parquet(shard).equals(recovered):
                raise ValueError("prediction shard changed")
            del recovered
            ledger.complete_fold(
                training_hash=training.hash,
                candidate_identity=training.hash,
                fold_id=fold_id,
                fitted_state=artifact,
                prediction_shard=shard,
                resolved_settings=params,
            )
            return shard, True, 0.0
        except Exception as exc:
            raise ValueError(
                f"locked linear fold {fold_id} has conflicting uncommitted artifacts"
            ) from exc
    if context.immutable_recovery and (artifact.exists() or shard.exists()):
        incomplete = (
            training.root
            / "run_log"
            / "training"
            / training.hash
            / "incomplete_folds"
            / f"fold_{fold_id}.{uuid.uuid4().hex}"
        )
        incomplete.mkdir(parents=True)
        for path in (artifact, shard):
            if path.exists():
                os.replace(path, incomplete / path.name)

    started = time.perf_counter()
    cls = _MODEL_CLASSES[spec["computation"]["model"]["class"]]
    model = cls(**params)
    thread_limit = int(
        spec["computation"].get("numerics", {}).get("thread_limit", LINEAR_THREAD_LIMIT)
    )
    with threadpool_limits(limits=thread_limit):
        model.fit(fold["X_train"], fold["y_train"])
        predictions = _fold_predictions(model, fold, context)
    frame = _prediction_frame(fold, predictions, context)
    artifact_temp = model_dir / f".{artifact.name}.{uuid.uuid4().hex}.tmp"
    shard_temp = shard_dir / f".{shard.name}.{uuid.uuid4().hex}.tmp"
    try:
        joblib.dump(
            {
                "feature_names": context.feature_names,
                "model": model,
                "preprocessor": fold["preprocessor"],
            },
            artifact_temp,
        )
        frame.write_parquet(shard_temp)
        os.replace(artifact_temp, artifact)
        os.replace(shard_temp, shard)
        ledger.complete_fold(
            training_hash=training.hash,
            candidate_identity=training.hash,
            fold_id=fold_id,
            fitted_state=artifact,
            prediction_shard=shard,
            resolved_settings=params,
        )
    finally:
        artifact_temp.unlink(missing_ok=True)
        shard_temp.unlink(missing_ok=True)
    return shard, False, time.perf_counter() - started


def _write_model_manifest(training: TrainingResult, *, immutable: bool = False) -> None:
    model_dir = training.root / "run_log" / "training" / training.hash / "models"
    files = {path.name: _sha256(path) for path in sorted(model_dir.glob("fold_*.joblib"))}
    manifest = model_dir / "manifest.json"
    record = {"files": files, "schema_version": 1}
    if immutable and manifest.exists():
        if json.loads(manifest.read_text()) != record:
            raise ValueError("locked linear fitted-state manifest conflict")
        return
    manifest_temp = model_dir / f".manifest.{uuid.uuid4().hex}.tmp"
    try:
        manifest_temp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        os.replace(manifest_temp, manifest)
    finally:
        manifest_temp.unlink(missing_ok=True)


def _fit_or_reuse_predictions(
    spec: dict[str, Any],
    context: LinearContext,
    training: TrainingResult,
    ledger: ExecutionLedger,
) -> tuple[pl.DataFrame, list[int], list[int]]:
    shards = []
    reused_folds = []
    fitted_folds = []
    for fold in context.folds:
        fold_id = int(fold["fold"])
        shard, reused, _ = _fit_or_reuse_fold(spec, context, training, ledger, fold)
        shards.append(shard)
        if reused:
            reused_folds.append(fold_id)
        else:
            fitted_folds.append(fold_id)

    _write_model_manifest(training, immutable=context.immutable_recovery)
    predictions = pl.scan_parquet(shards).sort("symbol", "timestamp", "fold").collect()
    return predictions, reused_folds, fitted_folds


def _prepare_batch_fold(base: dict[str, Any], split: dict[str, Any]) -> dict[str, Any]:
    # 中文说明
    # 只构建所需的那一折，返回准备好的数据。
    #
    # 批处理在外层循环逐折处理，无需同时保留整组折。此前在这里请求整组折再取出其中一折，
    # 抵消了这一好处。如果整组折能放进缓存，就只需构建一次并共享；如果超出缓存容量，
    # 就不会保留任何一折。例如，`us_equities_panel` 有
    # 16 折，每折有 9.97 百万行、71 个特征，共占 90 GB。此前每次调用都要重新构建全部十六折，
    # 却只返回其中一折。每次只请求一个划分，既能限制内存占用，也能让总工作量随折数线性增长。
    # 各折的准备过程相互独立，因此单独构建某一折，
    # 与将它和相邻折一起构建的结果相同。
    """One prepared fold, built as one fold.

    The batch path walks folds on the outside so that a fold set never has to be held whole, and
    asking for the whole set here and picking one out of it gave that back: when the set fits the
    memoisation budget it is built once and shared, but when it does not - `us_equities_panel` is
    16 folds of 9.97 million rows by 71 features, 90 GB in total - nothing is retained, so every
    call rebuilt all sixteen folds to return one of them. Requesting the single split is both
    bounded and linear. Preparation is per-fold independent, so a fold built alone is the same
    fold built alongside its neighbours.
    """
    folds = prepare_standardized_folds(
        base["mds"], [split], train_sample_frac=base["train_sample_frac"]
    )
    if len(folds) != 1 or int(folds[0]["fold"]) != int(split["fold"]):
        raise ValueError(f"linear request could not prepare fold {split['fold']}")
    return folds[0]


def _resolve_batch_candidate(
    study: Study,
    candidate: _BatchCandidate,
    base: dict[str, Any],
) -> None:
    placeholder_folds = tuple({"fold": int(split["fold"])} for split in base["splits"])
    spec, context = _build_resolved_request(
        study,
        candidate.request,
        label_ref=base["label_ref"],
        mds=base["mds"],
        splits=base["splits"],
        cv_record=base["cv_record"],
        config=candidate.config,
        effective=candidate.effective_params,
        expected=base["expected"],
        folds=placeholder_folds,
        runtime_provenance=base["runtime_provenance"],
    )
    candidate.spec = spec
    candidate.context = context
    cached = _cached_run(study, spec, context)
    if cached is not None:
        candidate.result = cached
        return
    candidate.started_at_s = time.perf_counter()
    candidate.started_cpu_s = cpu_seconds()
    training = study.results.register_training(
        spec,
        execution_tier=spec["execution_tier"],
        runtime_provenance=context.runtime_provenance,
    )
    candidate.training = training
    candidate.ledger = ExecutionLedger(study, training.root)
    candidate.attempt = candidate.ledger.start(training.hash)


def _fail_batch_candidate(candidate: _BatchCandidate, error: Exception) -> None:
    if candidate.error is not None:
        return
    candidate.error = error
    if candidate.attempt is not None:
        candidate.attempt.finish(
            "failed",
            {
                "error_type": type(error).__name__,
                "error": str(error),
                "reused_folds": candidate.reused_folds,
                "fitted_folds": candidate.fitted_folds,
            },
        )
        candidate.attempt = None


def _progress(message: str) -> None:
    # 中文说明
    # 每完成一个工作单元，就输出一行带时间戳的记录，并立即刷新输出缓冲区。
    #
    # 这里有意不用 tqdm 进度条。人们通过两种途径查看运行器的输出，两种都不适合用进度条：
    # papermill 将输出捕获到笔记本单元格中，`nb-run.sh` 同时将输出写入日志，
    # 供人们在几小时后用 grep 查看运行是否仍在推进。进度条用回车符反复改写同一行，
    # 日志文件会将这些更新记成难以阅读的一长行，而捕获输出的单元格只显示最后一帧。
    # 因此到了 07:30，要判断运行是否仍在推进，进度条能提供的信息
    # 和完全没有输出一样少。
    #
    # 逐行记录能保留进度条无法保留的信息：每个工作单元完成的时间。
    # 这样一来，“四个小时没有新行”就清楚地说明了进展情况，
    # 这正是这段代码要回答的问题。
    """One timestamped line per unit of work, flushed.

    Deliberately not a tqdm bar. This runner's output is read two ways and neither favours
    one: papermill captures it into a notebook cell, and `nb-run.sh` tees it to a log that
    someone greps hours later to ask whether the run is moving. A bar rewrites one line with
    carriage returns, which a log file records as an unreadable single line and a captured
    cell renders as the final frame only - so at 07:30 it says exactly as little as no output
    at all.

    Discrete lines carry the thing a bar cannot: when each unit finished. That is what makes
    "no new line for four hours" a legible statement, which is the question this exists to
    answer.
    """
    print(f"[{datetime.now(UTC).strftime('%H:%M:%S')}] {message}", flush=True)


def _run_batch_candidate_fold(candidate: _BatchCandidate, fold: dict[str, Any]) -> None:
    if candidate.result is not None or candidate.error is not None:
        return
    assert candidate.spec is not None
    assert candidate.context is not None
    assert candidate.training is not None
    assert candidate.ledger is not None
    fold_id = int(fold["fold"])
    if fold_id in candidate.reused_folds or fold_id in candidate.fitted_folds:
        return
    try:
        shard, reused, elapsed = _fit_or_reuse_fold(
            candidate.spec,
            candidate.context,
            candidate.training,
            candidate.ledger,
            fold,
        )
    except Exception as exc:
        _fail_batch_candidate(candidate, exc)
        return
    candidate.shards.append(shard)
    candidate.fit_elapsed_s += elapsed
    _progress(
        f"  fold {fold_id} {'reused' if reused else 'fitted'} for "
        f"{candidate.request.get('config_name', '?')} "
        f"in {elapsed:6.1f}s (config total {candidate.fit_elapsed_s:7.1f}s)"
    )
    (candidate.reused_folds if reused else candidate.fitted_folds).append(fold_id)


def _reuse_batch_candidate_fold(candidate: _BatchCandidate, fold_id: int) -> bool:
    if candidate.result is not None or candidate.error is not None:
        return True
    assert candidate.spec is not None
    assert candidate.training is not None
    assert candidate.ledger is not None
    params = candidate.spec["computation"]["model"]["effective_params_by_fold"][str(fold_id)]
    training_dir = candidate.training.root / "run_log" / "training" / candidate.training.hash
    artifact = training_dir / "models" / f"fold_{fold_id}.joblib"
    shard = training_dir / "prediction_folds" / f"fold_{fold_id}.parquet"
    if not candidate.ledger.reusable_fold(
        training_hash=candidate.training.hash,
        candidate_identity=candidate.training.hash,
        fold_id=fold_id,
        fitted_state=artifact,
        prediction_shard=shard,
        resolved_settings=params,
    ):
        return False
    candidate.shards.append(shard)
    candidate.reused_folds.append(fold_id)
    return True


def _finish_batch_candidate(study: Study, candidate: _BatchCandidate) -> None:
    if candidate.result is not None or candidate.error is not None:
        return
    assert candidate.spec is not None
    assert candidate.context is not None
    assert candidate.training is not None
    assert candidate.attempt is not None
    try:
        if len(candidate.shards) != len(candidate.context.fold_ids):
            raise RuntimeError(
                f"linear candidate produced {len(candidate.shards)} of "
                f"{len(candidate.context.fold_ids)} fold shards"
            )
        _write_model_manifest(candidate.training)
        predictions = (
            pl.scan_parquet(candidate.shards).sort("symbol", "timestamp", "fold").collect()
        )
        prediction = study.results.publish_predictions(
            candidate.training,
            checkpoint_kind="final",
            checkpoint_value=None,
            split="validation",
            predictions=predictions,
            expected_keys=candidate.context.expected_keys,
            task_type=candidate.context.task_type,
            class_values=list(candidate.context.class_values) or None,
            eval_col="eval_actual" if candidate.context.eval_label_col else None,
            label=candidate.context.label_col,
        )
        diagnostics = {
            "cache_hit": False,
            "reused_folds": candidate.reused_folds,
            "fitted_folds": candidate.fitted_folds,
        }
        candidate.attempt.finish("completed", diagnostics)
        candidate.attempt = None
        _record_runtime(
            study,
            candidate.training,
            elapsed_s=time.perf_counter() - candidate.started_at_s,
            cpu_s=cpu_seconds() - candidate.started_cpu_s,
            fit_s=candidate.fit_elapsed_s,
        )
        candidate.result = ModelRun(candidate.training, (prediction,), diagnostics)
    except Exception as exc:
        _fail_batch_candidate(candidate, exc)


def _run_batch_group(
    study: Study,
    indexed_requests: list[tuple[int, dict[str, Any]]],
    compatibility_key: str,
    base: dict[str, Any],
    *,
    report_batch: bool,
    planned_effective: dict[int, dict[str, dict[str, Any]]] | None = None,
) -> list[_BatchCandidate]:
    fold_ids = tuple(int(split["fold"]) for split in base["splits"])
    candidates = []
    dependent = []
    for index, request in indexed_requests:
        config = _load_preset(request["config_name"])
        effective = (
            planned_effective[index]
            if planned_effective is not None
            else _fixed_effective_params(config, request["overrides"], fold_ids)
        )
        candidate = _BatchCandidate(index, request, config, effective or {})
        candidates.append(candidate)
        if effective is None:
            dependent.append(candidate)
            continue
        _resolve_batch_candidate(study, candidate, base)
    dependent_indices = {candidate.index for candidate in dependent}

    preparation_elapsed_s = 0.0
    # 统计本组实际构建的折。所有配置共享准备好的折，而且不同运行之间有缓存，
    # 因此按请求次数统计会把实际没有做的工作也算进去。
    built_before = folds_built()
    first_pass_needed = bool(dependent) or any(
        candidate.result is None and candidate.error is None for candidate in candidates
    )
    if first_pass_needed:
        _progress(
            f"linear group {compatibility_key[:12]}: {len(candidates)} configurations x "
            f"{len(fold_ids)} folds, fold-major"
        )
        for split in base["splits"]:
            fold_id = int(split["fold"])
            fixed_pending = [
                candidate
                for candidate in candidates
                if candidate.index not in dependent_indices
                and not _reuse_batch_candidate_fold(candidate, fold_id)
            ]
            if not dependent and not fixed_pending:
                continue
            started = time.perf_counter()
            try:
                fold = _prepare_batch_fold(base, split)
            except Exception as exc:
                for candidate in candidates:
                    _fail_batch_candidate(candidate, exc)
                break
            preparation_elapsed_s += time.perf_counter() - started
            _progress(
                f"fold {fold_id} of {len(fold_ids)} prepared in "
                f"{time.perf_counter() - started:.1f}s; {len(fixed_pending)} configurations "
                f"to fit on it"
            )
            for candidate in dependent:
                if candidate.error is not None:
                    continue
                try:
                    candidate.effective_params.update(
                        _effective_params(candidate.config, candidate.request["overrides"], [fold])
                    )
                except Exception as exc:
                    _fail_batch_candidate(candidate, exc)
            for candidate in fixed_pending:
                _run_batch_candidate_fold(candidate, fold)
            del fold

    for candidate in candidates:
        if candidate.index not in dependent_indices:
            _finish_batch_candidate(study, candidate)

    active_dependent = []
    for candidate in dependent:
        if candidate.error is not None:
            continue
        if set(candidate.effective_params) != {str(fold_id) for fold_id in fold_ids}:
            _fail_batch_candidate(
                candidate,
                RuntimeError("linear candidate did not resolve parameters for every fold"),
            )
            continue
        try:
            _resolve_batch_candidate(study, candidate, base)
        except Exception as exc:
            _fail_batch_candidate(candidate, exc)
            continue
        if candidate.result is None:
            active_dependent.append(candidate)

    if active_dependent:
        for split in base["splits"]:
            fold_id = int(split["fold"])
            pending = [
                candidate
                for candidate in active_dependent
                if not _reuse_batch_candidate_fold(candidate, fold_id)
            ]
            if not pending:
                continue
            started = time.perf_counter()
            try:
                fold = _prepare_batch_fold(base, split)
            except Exception as exc:
                for candidate in active_dependent:
                    _fail_batch_candidate(candidate, exc)
                break
            preparation_elapsed_s += time.perf_counter() - started
            for candidate in pending:
                _run_batch_candidate_fold(candidate, fold)
            del fold
        for candidate in active_dependent:
            _finish_batch_candidate(study, candidate)

    group_digest = hashlib.sha256(compatibility_key.encode()).hexdigest()[:12]
    fit_elapsed_s = sum(candidate.fit_elapsed_s for candidate in candidates)
    measured_s = preparation_elapsed_s + fit_elapsed_s
    for candidate in candidates:
        if candidate.result is None or not report_batch:
            continue
        candidate.result.diagnostics.update(
            {
                "execution_order": "fold_major",
                "compatibility_group": group_digest,
                "compatibility_group_size": len(candidates),
                "base_fold_preparations": folds_built() - built_before,
                "base_fold_preparation_s": preparation_elapsed_s,
                "candidate_fit_s": candidate.fit_elapsed_s,
                "preparation_fraction": (preparation_elapsed_s / measured_s if measured_s else 0.0),
                "disk_fold_cache": False,
            }
        )
    return candidates


def plan_model_requests(
    study: Study,
    requests: list[dict[str, Any]],
) -> tuple[tuple[dict[str, Any], ...], tuple[Any, ...]]:
    # 中文说明
    # 一次性解析一批请求，不执行拟合，也不写入结果记录。
    """Resolve a request batch once without fitting or writing result rows."""
    if not requests:
        raise ValueError("linear batch planner requires at least one request")
    groups: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for index, request in enumerate(requests):
        groups.setdefault(_compatibility_key(request), []).append((index, request))

    ordered: list[dict[str, Any] | None] = [None] * len(requests)
    planned_groups = []
    # 缓存只保留一个条目，避免字典不断增长。这样，使用相同输入的两个兼容组只需读取一次面板数据。
    # 此前保留每个组的面板，使多标签计划不得不为每个标签保留一个建模数据集，
    # 直到运行结束。2026-09-10 在
    # nasdaq100_microstructure 上实测，每个标签调用一次 `load_modeling_dataset`，期间不释放数据，
    # 尚未开始任何拟合，常驻内存就依次达到 6.71、12.65、18.41、22.53 GiB，峰值为 35.79 GiB。
    # 该案例的 06_linear 一次调用要拟合四个标签，处理第三个标签时，内存达到 48.6 GB，运行随之终止。
    cached_input_key: tuple[str, str, int] | None = None
    cached_inputs: tuple[Any, Any] | None = None
    for key, indexed_requests in groups.items():
        input_key = _input_compatibility_key(indexed_requests[0][1])
        if cached_input_key != input_key:
            # 先释放当前面板，再读取下一个，避免两个面板同时驻留内存。
            cached_input_key, cached_inputs = None, None
        base = _load_batch_base(
            study,
            indexed_requests[0][1],
            inputs=cached_inputs,
        )
        cached_input_key, cached_inputs = input_key, (base["label_ref"], base["mds"])
        fold_ids = tuple(int(split["fold"]) for split in base["splits"])
        candidates = []
        dependent = []
        for index, request in indexed_requests:
            config = _load_preset(request["config_name"])
            effective = _fixed_effective_params(config, request["overrides"], fold_ids)
            candidate = _BatchCandidate(index, request, config, effective or {})
            candidates.append(candidate)
            if effective is None:
                dependent.append(candidate)

        if dependent:
            for split in base["splits"]:
                fold = _prepare_batch_fold(base, split)
                try:
                    for candidate in dependent:
                        candidate.effective_params.update(
                            _effective_params(
                                candidate.config,
                                candidate.request["overrides"],
                                [fold],
                            )
                        )
                finally:
                    del fold

        placeholder_folds = tuple({"fold": fold_id} for fold_id in fold_ids)
        for candidate in candidates:
            if set(candidate.effective_params) != {str(fold_id) for fold_id in fold_ids}:
                raise RuntimeError(
                    f"linear planner did not resolve every fold for "
                    f"{candidate.request['config_name']}"
                )
            spec, _ = _build_resolved_request(
                study,
                candidate.request,
                label_ref=base["label_ref"],
                mds=base["mds"],
                splits=base["splits"],
                cv_record=base["cv_record"],
                config=candidate.config,
                effective=candidate.effective_params,
                expected=base["expected"],
                folds=placeholder_folds,
                runtime_provenance=base["runtime_provenance"],
            )
            ordered[candidate.index] = spec
        planned_groups.append(
            (
                key,
                indexed_requests,
                base,
                {candidate.index: candidate.effective_params for candidate in candidates},
            )
        )
        # 规划结束后，计划数据仍会保留到整个运行结束，而 `mds` 是 `base` 中占用空间
        # 最多的一项。`run_model_plan` 开始处理某组时重新加载该组的面板，
        # 处理完便将其释放，因此同一时间只有一个面板驻留内存，无需为每个组各保留一个。
        # 规划阶段推导出的其他内容均无需重建：`base` 中的数据划分、预期键和
        # 来源信息都沿用规划时的值，因此各项标识都不会改变。
        base["mds"] = None
    cached_input_key, cached_inputs = None, None
    # `_INPUT_MEMO` 保留最后一组的面板，此时不清空。这个缓存只有一个条目，
    # 下次未命中时会自行清空，因此只占用一个面板的内存，无需为每组各保留一个。
    # 这样，只有一个组的计划进入执行阶段时就无需再次读取面板。
    if any(spec is None for spec in ordered):
        raise RuntimeError("linear batch planner did not resolve every request")
    return tuple(spec for spec in ordered if spec is not None), tuple(planned_groups)


def run_model_plan(study: Study, payload: tuple[Any, ...]) -> tuple[ModelRun, ...]:
    ordered: list[ModelRun | None] = [
        None for _ in range(sum(len(indexed) for _, indexed, _, _ in payload))
    ]
    failures = []
    for key, indexed_requests, base, planned_effective in payload:
        if base.get("mds") is None:
            # 规划阶段已释放面板，以免将每个组的面板都保留到运行结束。
            # 每组重新加载一次，只需扫描一遍，在 nasdaq100_microstructure 分钟级面板上耗时 ~18 s，
            # 否则一次处理四个标签的调用将全程占用 22.53 GiB 内存。
            request = indexed_requests[0][1]
            tier = ExecutionTier(request["execution_tier"])
            study.require_writable()
            study.activate(tier)
            _, base["mds"] = _load_inputs(
                study,
                request,
                tier,
                int(dict(request["preview_reductions"]).get("max_symbols", 0)),
            )
        try:
            candidates = _run_batch_group(
                study,
                indexed_requests,
                key,
                base,
                report_batch=len(ordered) > 1,
                planned_effective=planned_effective,
            )
        except Exception as error:
            failures.append(error)
            continue
        finally:
            # 无论本组执行结果如何，此时都释放其面板，下一组将加载自己的面板。
            base["mds"] = None
            clear_input_memo()
        for candidate in candidates:
            if candidate.error is not None:
                failures.append(candidate.error)
            elif candidate.result is not None:
                ordered[candidate.index] = candidate.result
    if failures:
        raise failures[0]
    if any(result is None for result in ordered):
        raise RuntimeError("linear planned batch did not produce every requested result")
    return tuple(result for result in ordered if result is not None)


def run_model_requests(study: Study, requests: list[dict[str, Any]]) -> tuple[ModelRun, ...]:
    if not requests:
        raise ValueError("linear batch runner requires at least one request")
    groups: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for index, request in enumerate(requests):
        groups.setdefault(_compatibility_key(request), []).append((index, request))

    ordered: list[ModelRun | None] = [None] * len(requests)
    failures: list[Exception] = []
    # 只保留一个缓存条目，避免字典不断增长，见 `plan_model_requests`。以输入为键的字典会把
    # 每个标签的面板都保留到调用结束。在
    # nasdaq100_microstructure 上实测，尚未开始任何拟合，四个标签就已占用 22.53 GiB 内存。
    cached_input_key: tuple[str, str, int] | None = None
    cached_inputs: tuple[Any, Any] | None = None
    for key, indexed_requests in groups.items():
        input_key = _input_compatibility_key(indexed_requests[0][1])
        if cached_input_key != input_key:
            cached_input_key, cached_inputs = None, None
        base = _load_batch_base(
            study,
            indexed_requests[0][1],
            inputs=cached_inputs,
        )
        cached_input_key, cached_inputs = input_key, (base["label_ref"], base["mds"])
        candidates = _run_batch_group(
            study,
            indexed_requests,
            key,
            base,
            report_batch=len(requests) > 1,
        )
        for candidate in candidates:
            if candidate.error is not None:
                failures.append(candidate.error)
            elif candidate.result is not None:
                ordered[candidate.index] = candidate.result
    if failures:
        raise failures[0]
    if any(result is None for result in ordered):
        raise RuntimeError("linear batch did not produce every requested result")
    return tuple(result for result in ordered if result is not None)


def run_resolved_request(
    study: Study,
    spec: dict[str, Any],
    context: LinearContext,
) -> ModelRun:
    cached = _cached_run(study, spec, context)
    if cached is not None:
        return cached

    started = time.perf_counter()
    started_cpu = cpu_seconds()
    training = study.results.register_training(
        spec,
        execution_tier=spec["execution_tier"],
        runtime_provenance=context.runtime_provenance,
    )
    ledger = ExecutionLedger(study, training.root)
    attempt = ledger.start(training.hash)
    try:
        predictions, reused_folds, fitted_folds = _fit_or_reuse_predictions(
            spec, context, training, ledger
        )
        prediction = study.results.publish_predictions(
            training,
            checkpoint_kind=context.checkpoint_kind,
            checkpoint_value=context.checkpoint_value,
            split=context.prediction_split,
            predictions=predictions,
            expected_keys=context.expected_keys,
            task_type=context.task_type,
            class_values=list(context.class_values) or None,
            eval_col="eval_actual" if context.eval_label_col else None,
            label=context.label_col,
        )
        diagnostics = {
            "cache_hit": False,
            "reused_folds": reused_folds,
            "fitted_folds": fitted_folds,
        }
        attempt.finish("completed", diagnostics)
    except Exception as exc:
        attempt.finish("failed", {"error_type": type(exc).__name__, "error": str(exc)})
        raise
    _record_runtime(
        study,
        training,
        elapsed_s=time.perf_counter() - started,
        cpu_s=cpu_seconds() - started_cpu,
    )
    return ModelRun(training=training, predictions=(prediction,), diagnostics=diagnostics)


def validate_locked_run(
    study: Study,
    spec: dict[str, Any],
    context: LinearContext,
    run: ModelRun,
) -> str:
    # 中文说明
    # 验证已保存的拟合结果、预测分片和选定的预测结果。
    """Validate the persisted fit, prediction shard, and selected prediction."""
    if run.training.hash != training_hash_from_spec(spec) or len(run.predictions) != 1:
        raise ValueError("locked linear run has the wrong training or prediction identity")
    prediction = run.predictions[0]
    record = prediction.registry_record()
    expected_checkpoint = (
        context.prediction_split,
        context.checkpoint_kind,
        context.checkpoint_value,
    )
    if (
        record["split"],
        record["checkpoint_kind"],
        record["checkpoint_value"],
    ) != expected_checkpoint:
        raise ValueError("locked linear run published the wrong checkpoint")
    published = prediction.load().sort("symbol", "timestamp", "fold")

    training_dir = run.training.root / "run_log" / "training" / run.training.hash
    model_dir = training_dir / "models"
    manifest = model_dir / "manifest.json"
    if not manifest.is_file():
        raise ValueError("locked linear run has no fitted-state manifest")
    manifest_record = json.loads(manifest.read_text())
    expected_files = {f"fold_{fold_id}.joblib" for fold_id in context.fold_ids}
    if set(manifest_record.get("files") or {}) != expected_files:
        raise ValueError("locked linear fitted-state manifest has the wrong fold population")
    ledger = ExecutionLedger(study, run.training.root)
    shards = []
    for fold_id in context.fold_ids:
        params = spec["computation"]["model"]["effective_params_by_fold"][str(fold_id)]
        artifact = model_dir / f"fold_{fold_id}.joblib"
        shard = training_dir / "prediction_folds" / f"fold_{fold_id}.parquet"
        if manifest_record["files"][artifact.name] != _sha256(artifact):
            raise ValueError("locked linear fitted-state digest does not validate")
        if not ledger.reusable_fold(
            training_hash=run.training.hash,
            candidate_identity=run.training.hash,
            fold_id=fold_id,
            fitted_state=artifact,
            prediction_shard=shard,
            resolved_settings=params,
        ):
            raise ValueError("locked linear completed-fold record does not validate")
        shards.append(pl.read_parquet(shard))
    # 发布时会为每个缺少标签的预测数据帧补上标签
    # （四个模型族发布时都通过 `_with_prediction_label` 这一唯一路径），
    # 而各折的分片在此之前就已写入磁盘。因此，要比较两个数据帧，
    # 必须先用同样的方式为重建的数据帧补上标签。过去没有这一步，检查时总是拿
    # 五列的数据帧与六列的数据帧比较，永远无法通过。直到首次由线性配置承担留出集评估时，
    # 程序才会执行到这项检查。fx_pairs 在修正了用于留出集评估的配置选择逻辑后，
    # 就遇到了这种情况。这里选择补上标签而非删去标签列，因为重建结果
    # 也必须与已发布的标签一致。
    # 分片保留的是拟合时写入的数据帧原貌，而 `published` 是通过
    # `PredictionResult.load` 读回的。为了让各模型族的结果能相互联接，该方法将 `Date` 类型的决策时间列扩展为
    # `Datetime(us, 'UTC')`。`equals` 也会比较数据类型，因此
    # 重建的数据帧必须作相同的类型扩展，否则即使实际值相同，检查也会因为表示方式不同而失败，
    # 无法达到比较实际值的目的。
    reconstructed = _timestamps_as_utc(
        _with_prediction_label(
            pl.concat(shards).sort("symbol", "timestamp", "fold"), str(spec["label"])
        ),
        widen_dates=True,
    )
    if not reconstructed.equals(published):
        raise ValueError("locked linear fitted state does not reproduce published predictions")
    return hashlib.sha256(canonical_json(manifest_record).encode()).hexdigest()
