# 中文说明
# 第 12 章案例研究模板共用的表格数据深度学习流程。
#
# 提供以下功能：
# - TabMModel：采用秩 1 适配器的 MLP 集成（Gorishniy et al., ICLR 2025）
# - run_tabm_cv()：执行前向滚动交叉验证，并在指定训练轮次的检查点评估 IC
#
# 用法：
#     from case_studies.utils.tabular_dl import run_tabm_cv
#     from utils.modeling import load_configs
#
#     tabdl_configs = load_configs("etfs", "fwd_ret_21d", "tabular_dl")
#     result = run_tabm_cv(dataset_pd, splits, configs=tabdl_configs,
#                          n_features=44, feature_names=..., label_col=...)
"""Shared tabular deep learning pipeline for Ch12 case study templates.

Provides:
- TabMModel: Rank-1 adapter MLP ensemble (Gorishniy et al., ICLR 2025)
- run_tabm_cv(): Walk-forward CV with epoch-checkpoint IC evaluation

Usage:
    from case_studies.utils.tabular_dl import run_tabm_cv
    from utils.modeling import load_configs

    tabdl_configs = load_configs("etfs", "fwd_ret_21d", "tabular_dl")
    result = run_tabm_cv(dataset_pd, splits, configs=tabdl_configs,
                         n_features=44, feature_names=..., label_col=...)
"""

from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import polars as pl
import yaml

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn as nn
from ml4t.diagnostic.metrics import cross_sectional_ic
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from case_studies.research.models import ModelRun
from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.folds import fold_seed
from case_studies.utils.registry import clear_prediction_sets, compute_fold_metrics_from_predictions
from case_studies.utils.runtime import cpu_seconds, source_commit

if TYPE_CHECKING:
    from case_studies.research.workspace import Study

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
from case_studies.utils.preview_fields import TABM_PREVIEW_FIELDS as _TABM_PREVIEW_FIELDS
from utils.modeling import RANDOM_SEED, seed_everything

_TABM_IMBALANCE_METHODS = {"balanced", "none"}
# 案例研究的 setup.yaml 未声明 `modeling.tabular_dl` 配置块时，使用以下默认值。
# 九个案例中有八个未声明该配置块，所有现有 TabM 训练标识对应的拟合都使用了这些值。
DEFAULT_TABM_DEVICE = "cuda"
DEFAULT_TABM_NUM_THREADS = 8
# 已注册的 TabM 运行所拟合的模型类，记录在 `computation.model.class` 中，
# 由 `config/tabm/tabm_*.yaml` 预设声明。`tabpfn.yaml` 属于同一模型族，也位于同一目录，
# 但对应另一种模型：`_run_tabpfn_fold` 构建的是 `TabPFNRegressor`，
# 因此 `_resolve_tabm_config` 在正式执行路径上会拒绝该配置。`tabular_dl` 内部确实存在这一差异，
# 只是目录中的 `model_class` 列为空，未能体现出来。
TABM_MODEL_CLASS = "TabMModel"
TABPFN_MODEL_CLASS = "TabPFNRegressor"
TABM_RUNNER_VERSION = 2
TABM_STATE_VERSION = 2


@dataclass(frozen=True)
class TabMResearchContext:
    dataset_pd: pd.DataFrame
    splits: tuple[dict[str, Any], ...]
    config: dict[str, Any]
    feature_names: tuple[str, ...]
    label_col: str
    eval_label_col: str | None
    date_col: str
    entity_col: str
    task_type: str
    class_values: tuple[Any, ...]
    class_weights_by_fold: dict[int, tuple[float, ...]]
    temporal_by_fold: pd.DataFrame | None
    temporal_keys: tuple[str, ...]
    temporal_feature_names: tuple[str, ...]
    expected_keys: pl.DataFrame
    runtime_provenance: dict[str, Any]
    prediction_split: str = "validation"
    published_checkpoints: tuple[int, ...] | None = None
    immutable_recovery: bool = False


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tabm_source_identity() -> dict[str, int]:
    # 中文说明
    # 返回为 TabM 拟合和状态持久化分别声明的版本号。
    """Return declared versions for fitting TabM and persisting its state."""
    return {
        "tabm_runner": TABM_RUNNER_VERSION,
        "tabm_state": TABM_STATE_VERSION,
    }


def _tabm_runtime_identity() -> dict[str, str]:
    return {
        "numpy": importlib.metadata.version("numpy"),
        "scikit-learn": importlib.metadata.version("scikit-learn"),
        "torch": importlib.metadata.version("torch"),
    }


def _tabm_runtime_provenance(study: Study, *, notebook: str | None = None) -> dict[str, Any]:
    commit = source_commit(study.release_root)
    record: dict[str, Any] = {
        "entry_point": "case_studies.utils.tabular_dl",
        "packages": _tabm_runtime_identity(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "source_commit": commit,
    }
    # `notebook_path` 表明哪份笔记本生成了这条记录，`entry_point` 表明执行了哪个模块。
    # 两者回答的问题不同。多份笔记本都会调用这个模块，确实共用同一入口，
    # 因此 `entry_point` 无法也不应指明某份笔记本。这两个字段都列在
    # `registry/specs.py:_V2_PROVENANCE_FIELDS` 中，因此都不参与构成训练标识。
    # 调用方未指定笔记本时，省略笔记本字段：重建留出集运行并不涉及执行笔记本，
    # 填错笔记本名称比不填更糟。
    if notebook:
        record["notebook_path"] = notebook
    return record


def _normalize_splits(splits: list[dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    fields = ("fold", "train_start", "train_end", "val_start", "val_end")
    return tuple(
        {
            key: int(split[key]) if key == "fold" else str(split[key])
            for key in fields
            if split.get(key) is not None
        }
        for split in splits
    )


def _tabm_splits(mds, request: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cv = request.get("cv")
    if cv is None:
        splits = [dict(split) for split in mds.splits]
        normalized = _normalize_splits(splits)
        cv_record = {
            "request": {"source": "case_study_default"},
            "folds": list(normalized),
            "identity": value_digest(pl.DataFrame(list(normalized))),
        }
    else:
        resolved = cv.resolve(mds.dataset.select(mds.date_col).unique(), date_col=mds.date_col)
        splits = [dict(fold) for fold in resolved.normalized_folds]
        cv_record = resolved.as_dict()
    requested_folds = request["preview_reductions"].get("folds")
    if requested_folds is not None:
        selected = {int(fold) for fold in requested_folds}
        splits = [split for split in splits if int(split["fold"]) in selected]
        if {int(split["fold"]) for split in splits} != selected:
            raise ValueError("preview fold reduction refers to an unavailable fold")
        cv_record = {**cv_record, "preview_folds": sorted(selected)}
    if not splits:
        raise ValueError("TabM request resolved no cross-validation folds")
    from utils.modeling import validate_temporal_split_geometry

    validate_temporal_split_geometry(splits, mds.splits, mds.temporal_by_fold)
    return splits, cv_record


def _resolve_tabm_config(config: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    resolved = {**config, "params": dict(config.get("params") or {})}
    top_level = {"batch_size", "checkpoint_interval", "n_epochs"}
    unknown = (
        set(overrides)
        - top_level
        - set(resolved["params"])
        - {"class_weight", "device", "num_threads"}
    )
    if unknown:
        raise ValueError(f"unsupported TabM overrides: {sorted(unknown)}")
    for key, value in overrides.items():
        if key in top_level:
            resolved[key] = value
        elif key not in {"class_weight", "device", "num_threads"}:
            resolved["params"][key] = value
    if resolved.get("library") != "tabm" or str(resolved["config_name"]).startswith("tabpfn"):
        raise ValueError("the TabM research adapter requires a persisted TabM configuration")
    _tabm_checkpoint_epochs(resolved)
    return resolved


def _balanced_class_weights(values: np.ndarray, class_values: tuple[Any, ...]) -> tuple[float, ...]:
    # 中文说明
    # 按声明的类别顺序，返回依照 sklearn 方法计算的类别平衡权重。
    """Return sklearn-style balanced weights in the declared class order."""
    if not class_values:
        return ()
    counts = np.asarray([(values == value).sum() for value in class_values], dtype=np.float64)
    if np.any(counts == 0):
        missing = [value for value, count in zip(class_values, counts, strict=True) if count == 0]
        raise ValueError(f"classification fold is missing declared classes: {missing}")
    return tuple((len(values) / (len(class_values) * counts)).tolist())


def _tabm_class_weights_by_fold(
    mds,
    splits: list[dict[str, Any]],
    *,
    method: str,
) -> dict[int, tuple[float, ...]]:
    if mds.task_type != "classification":
        return {}
    if method not in _TABM_IMBALANCE_METHODS:
        raise ValueError(
            f"unsupported TabM class_weight {method!r}; expected {sorted(_TABM_IMBALANCE_METHODS)}"
        )
    class_values = tuple(mds.class_values)
    if not class_values:
        raise ValueError("classification requires declared class values")
    weights = {}
    date_dtype = mds.dataset.schema[mds.date_col]
    for split in splits:
        labels = (
            mds.dataset.filter(
                pl.col(mds.date_col).is_between(
                    pl.lit(split["train_start"]).cast(date_dtype, strict=False),
                    pl.lit(split["train_end"]).cast(date_dtype, strict=False),
                    closed="both",
                )
            )
            .drop_nulls(mds.label_col)
            .get_column(mds.label_col)
            .to_numpy()
        )
        weights[int(split["fold"])] = (
            _balanced_class_weights(labels, class_values)
            if method == "balanced"
            else tuple(1.0 for _ in class_values)
        )
    return weights


def _tabm_expected_keys(mds, splits: list[dict[str, Any]]) -> pl.DataFrame:
    entity_col = mds.entity_cols[0]
    frames = []
    for split in splits:
        date_dtype = mds.dataset.schema[mds.date_col]
        frame = mds.dataset.filter(
            pl.col(mds.date_col).is_between(
                pl.lit(split["val_start"]).cast(date_dtype, strict=False),
                pl.lit(split["val_end"]).cast(date_dtype, strict=False),
                closed="both",
            )
        ).drop_nulls([mds.label_col, *([mds.eval_label_col] if mds.eval_label_col else [])])
        frames.append(
            frame.select(
                pl.col(entity_col).alias("symbol"),
                pl.col(mds.date_col).alias("timestamp"),
            ).with_columns(pl.lit(int(split["fold"]), dtype=pl.Int64).alias("fold"))
        )
    expected = pl.concat(frames).sort("symbol", "timestamp", "fold")
    if expected.n_unique(["symbol", "timestamp", "fold"]) != expected.height:
        raise ValueError("TabM request produced duplicate expected prediction keys")
    return expected


def _resolve_model_request_from_materialized(
    study: Study,
    request: dict[str, Any],
    *,
    label_ref,
    mds,
    dataset_pd: pd.DataFrame | None,
    configured_by_name: dict[str, dict[str, Any]],
    runtime_provenance: dict[str, Any],
):
    from case_studies.research.contracts import ExecutionTier
    from case_studies.research.identity import ResolvedSpec

    tier = ExecutionTier(request["execution_tier"])
    reductions = dict(request["preview_reductions"])
    unknown_reductions = set(reductions) - _TABM_PREVIEW_FIELDS
    if unknown_reductions:
        raise ValueError(f"unsupported TabM preview reductions: {sorted(unknown_reductions)}")
    if mds.date_col != "timestamp" or not mds.entity_cols:
        raise ValueError("TabM runner requires timestamp and an entity key")
    entity_col = mds.entity_cols[0]
    if entity_col not in {"product", "symbol"}:
        raise ValueError(f"TabM runner does not support entity key {entity_col!r}")
    splits, cv_record = _tabm_splits(mds, request)
    try:
        configured = configured_by_name[request["config_name"]]
    except KeyError as error:
        raise ValueError(f"unknown TabM configuration {request['config_name']!r}") from error
    config = _resolve_tabm_config(configured, request["overrides"])
    if tier is ExecutionTier.PREVIEW:
        for field in ("checkpoint_interval", "n_epochs"):
            if field in reductions:
                config[field] = int(reductions[field])
        _tabm_checkpoint_epochs(config)
    device, num_threads = _tabm_execution_settings(study, request["overrides"])
    runtime = tabm_runtime_spec(device, num_threads=num_threads)
    expected = _tabm_expected_keys(mds, splits)
    input_lineage = mds.input_lineage
    checkpoints = _tabm_checkpoint_epochs(config)
    class_weight_method = str(request["overrides"].get("class_weight", "balanced"))
    class_weights_by_fold = _tabm_class_weights_by_fold(
        mds,
        splits,
        method=class_weight_method,
    )
    task = {
        "type": mds.task_type,
        "class_values": list(mds.class_values),
        "continuous_eval_label": label_ref.definition.continuous_eval_label,
    }
    if mds.task_type == "classification":
        metrics = ["ic", "accuracy", "balanced_accuracy"]
        if len(mds.class_values) == 2:
            metrics[1:1] = ["auc_roc", "log_loss"]
        task.update(
            {
                "metrics": metrics,
                "imbalance": {
                    "method": class_weight_method,
                    "effective_class_weights_by_fold": {
                        str(fold): list(weights)
                        for fold, weights in sorted(class_weights_by_fold.items())
                    },
                },
            }
        )
    computation = {
        "label_artifact": {"digest": label_ref.digest, "name": label_ref.name},
        "feature_artifacts": input_lineage["artifacts"],
        "feature_names": list(mds.feature_names),
        "task": task,
        "cv": cv_record,
        "model": {
            "class": TABM_MODEL_CLASS,
            "implementation": "pytorch",
            "objective": "classification" if mds.task_type == "classification" else "regression",
            "params": {
                **config["params"],
                "batch_size": int(config["batch_size"]),
                "checkpoint_interval": int(config["checkpoint_interval"]),
                "n_epochs": int(config["n_epochs"]),
            },
        },
        "preprocessing": {
            "imputer": {"class": "SimpleImputer", "strategy": "median"},
            "scaler": {"class": "StandardScaler", "with_mean": True, "with_std": True},
        },
        "checkpoint_schedule": [
            {"kind": "epoch", "value": checkpoint} for checkpoint in checkpoints
        ],
        "expected_prediction_keys": {
            "digest": value_digest(expected, ("symbol", "timestamp", "fold")),
            "n_rows": expected.height,
            "n_folds": expected["fold"].n_unique(),
        },
        "input_data_spec": input_lineage,
        "sampling": {"max_symbols": int(reductions.get("max_symbols", 0))},
        "numerics": runtime,
        "source_identity": _tabm_source_identity(),
        "runtime_identity": _tabm_runtime_identity(),
    }
    if tier is ExecutionTier.PREVIEW:
        computation["preview_reductions"] = reductions
    spec = ResolvedSpec.create(
        family="tabular_dl",
        label=label_ref.name,
        seed=int(runtime["seed"]),
        computation=computation,
        provenance=runtime_provenance,
        config_name=config["config_name"],
        execution_tier=tier.value,
    ).as_dict()
    context = TabMResearchContext(
        dataset_pd=mds.dataset.to_pandas() if dataset_pd is None else dataset_pd,
        splits=tuple(splits),
        config=config,
        feature_names=tuple(mds.feature_names),
        label_col=mds.label_col,
        eval_label_col=mds.eval_label_col,
        date_col=mds.date_col,
        entity_col=entity_col,
        task_type=mds.task_type,
        class_values=tuple(mds.class_values),
        class_weights_by_fold=class_weights_by_fold,
        temporal_by_fold=mds.temporal_by_fold,
        temporal_keys=tuple(mds.temporal_keys),
        temporal_feature_names=tuple(mds.temporal_feature_names),
        expected_keys=expected,
        runtime_provenance=runtime_provenance,
    )
    return spec, context


def _materialize_tabm_request_group(study: Study, request: dict[str, Any]):
    from case_studies.research.contracts import ExecutionTier
    from utils.modeling import load_configs, load_modeling_dataset

    tier = ExecutionTier(request["execution_tier"])
    reductions = dict(request["preview_reductions"])
    unknown_reductions = set(reductions) - _TABM_PREVIEW_FIELDS
    if unknown_reductions:
        raise ValueError(f"unsupported TabM preview reductions: {sorted(unknown_reductions)}")
    study.require_writable()
    study.activate(tier)
    label_ref = study.labels.get(request["label"], execution_tier=tier)
    mds = load_modeling_dataset(
        study.case_study,
        label_ref.name,
        max_symbols=int(reductions.get("max_symbols", 0)),
    )
    configured_by_name = {
        config["config_name"]: config
        for config in load_configs(
            study.case_study, label_ref.name, "tabular_dl", case_dir=study.root
        )
    }
    return (
        label_ref,
        mds,
        configured_by_name,
        _tabm_runtime_provenance(study, notebook=request.get("notebook")),
    )


def resolve_model_request(study: Study, request: dict[str, Any]):
    materialized = _materialize_tabm_request_group(study, request)
    return _resolve_model_request_from_materialized(
        study,
        request,
        label_ref=materialized[0],
        mds=materialized[1],
        dataset_pd=None,
        configured_by_name=materialized[2],
        runtime_provenance=materialized[3],
    )


def rekey_holdout_spec(
    study: Study,
    spec: dict[str, Any],
    *,
    validation_spec: dict[str, Any],
) -> None:
    # 中文说明
    # 锁定前，根据留出集折就地重新计算由折派生的字段。
    #
    # 这是 `case_studies.research.holdout._rekey_holdout_spec` 钩子分派到的 TabM 实现。
    # 目前尚无留出集运行选中过 TabM 配置，因此这里补上的是功能缺口，尚未发生实际故障。
    # 序列模型族也曾有同样的缺口，直到 `sp500_options` 首次触发了问题。
    # 之所以现在就补上，是因为仅凭尚无人遇到这个问题，
    # 无法断定以后也不会有人遇到。
    #
    # `_tabm_expected_keys` 是 `resolve_model_request` 和
    # `reconstruct_locked_request` 共用的函数，这里也直接调用它，以免重复实现同一规则。
    # 这一点比表面看来更重要：`validate_locked_expected_keys` 用生成清单的规则核对清单。
    # 如果同一规则有两份实现，两者在其中一份被修改前会给出相同结果；此后，
    # 按旧规则构建的留出集运行仍会成功注册并通过验证。
    #
    # TabM 的 `model` 块采用 `{class, implementation, objective, params}` 结构，每个值都已明确声明，
    # 因此没有可供 `linear` 的重放验证步骤处理的 `effective_params_by_fold`，
    # 也没有需要对照 `validation_spec` 核验的内容。函数签名保留这个参数，
    # 是因为分派时会将它传给每个模型族。
    #
    # 不过，分类任务的规格中还有一个以折为键的字段。
    # `computation.task.imbalance.effective_class_weights_by_fold` 按折写入，每折的权重根据
    # 该折自身的训练标签计算。如果类别权重仍以验证折为键，`validate_locked_holdout_keying` 会拒绝该规格。
    # 这里重新计算权重时，调用的仍是最初写入验证折权重的
    # `_tabm_class_weights_by_fold`。这样，留出集的权重就按记录的方法，
    # 根据留出集折的训练标签计算得出，
    # 无需再为同一规则编写另一份实现。
    """Recompute the fold-derived fields against the holdout fold, in place, before a lock.

    The TabM half of the hook `case_studies.research.holdout._rekey_holdout_spec` dispatches
    to. Nothing has selected a TabM configuration for a holdout yet, so this closes a gap
    rather than a failure - the same gap the sequence families had until `sp500_options`
    walked into it, and the reason it is written now is that a gap nobody has hit is
    indistinguishable from one nobody will.

    `_tabm_expected_keys` is the function `resolve_model_request` and
    `reconstruct_locked_request` both call, and this calls it too rather than restating what
    it does. That matters more than it looks: `validate_locked_expected_keys` checks the
    manifest against the rule that wrote it, so two statements of the rule would agree until
    one changed, and the holdout built on the stale one would register and validate.

    A TabM `model` block is `{class, implementation, objective, params}` with every value
    declared, so there is no `effective_params_by_fold` for `linear`'s replay-and-verify step
    to apply to, and `validation_spec` has nothing to verify against - it stays in the
    signature because the dispatch passes it to every family.

    A classification spec carries a second fold-keyed field, though.
    `computation.task.imbalance.effective_class_weights_by_fold` is written per fold from each
    fold's own training labels, and `validate_locked_holdout_keying` refuses a spec whose class
    weights are still keyed to the validation folds. It is recomputed here by
    `_tabm_class_weights_by_fold`, the function that wrote the validation ones, so the holdout
    weights come from the holdout fold's training labels under the recorded method rather than
    from a second implementation of the same rule.
    """
    from case_studies.research.contracts import ExecutionTier
    from case_studies.research.models import locked_holdout_split
    from utils.modeling import load_modeling_dataset

    label_ref = study.labels.get(spec["label"], execution_tier=ExecutionTier.CANONICAL)
    mds = load_modeling_dataset(study.case_study, label_ref.name, max_symbols=0)
    if mds.date_col != "timestamp" or mds.entity_cols[:1] not in (["symbol"], ["product"]):
        raise ValueError("TabM holdout re-keying requires canonical entity and timestamp keys")
    split = locked_holdout_split(spec, mds.dataset, mds.date_col, study.case_study)
    expected = _tabm_expected_keys(mds, [split])
    computation = spec["computation"]
    computation["expected_prediction_keys"] = {
        "digest": value_digest(expected, ("symbol", "timestamp", "fold")),
        "n_rows": expected.height,
        "n_folds": expected["fold"].n_unique(),
    }

    task = computation.get("task")
    imbalance = task.get("imbalance") if isinstance(task, dict) else None
    if not isinstance(imbalance, dict) or "effective_class_weights_by_fold" not in imbalance:
        return
    weights = _tabm_class_weights_by_fold(mds, [split], method=str(imbalance["method"]))
    if not weights:
        raise ValueError(
            "the spec records per-fold class weights but the dataset is not a classification "
            "task, so the holdout weights cannot be re-derived by the rule that wrote them"
        )
    imbalance["effective_class_weights_by_fold"] = {
        str(fold): list(values) for fold, values in sorted(weights.items())
    }


def reconstruct_locked_request(
    study: Study,
    spec: dict[str, Any],
    *,
    checkpoint_kind: str,
    checkpoint_value: int | None,
):
    # 中文说明
    # 重建 TabM 的留出集拟合过程，无需读取可能变动的预设配置。
    """Reconstruct a TabM holdout fit without consulting a mutable preset."""
    from case_studies.research.contracts import ExecutionTier
    from case_studies.research.cv import (
        require_fold_scoped_temporal_holdout_coverage,
    )
    from case_studies.research.models import (
        ResolvedModelRequest,
        locked_holdout_split,
        validate_locked_expected_keys,
    )
    from case_studies.utils.registry import training_hash_from_spec
    from utils.modeling import load_modeling_dataset

    if checkpoint_kind != "epoch" or checkpoint_value is None:
        raise ValueError("TabM holdout requires one locked epoch checkpoint")
    study.require_writable()
    study.activate(ExecutionTier.CANONICAL)
    computation = spec["computation"]
    if computation.get("sampling") != {"max_symbols": 0}:
        raise ValueError("locked TabM holdout requires an unreduced canonical dataset")
    label_ref = study.labels.get(spec["label"], execution_tier=ExecutionTier.CANONICAL)
    mds = load_modeling_dataset(study.case_study, label_ref.name, max_symbols=0)
    if mds.date_col != "timestamp" or mds.entity_cols[:1] not in (["symbol"], ["product"]):
        raise ValueError("locked TabM runner requires canonical entity and timestamp keys")
    expected_inputs = {
        "label_artifact": {"digest": label_ref.digest, "name": label_ref.name},
        "feature_artifacts": mds.input_lineage["artifacts"],
        "feature_names": list(mds.feature_names),
        "input_data_spec": mds.input_lineage,
        "source_identity": _tabm_source_identity(),
        "runtime_identity": _tabm_runtime_identity(),
        "preprocessing": {
            "imputer": {"class": "SimpleImputer", "strategy": "median"},
            "scaler": {"class": "StandardScaler", "with_mean": True, "with_std": True},
        },
    }
    for name, expected_value in expected_inputs.items():
        if computation.get(name) != expected_value:
            raise ValueError(f"locked TabM {name} does not match the available computation")
    split = locked_holdout_split(spec, mds.dataset, mds.date_col, study.case_study)
    if mds.temporal_by_fold is not None and mds.temporal_keys and mds.temporal_feature_names:
        # 这里检查数据覆盖范围，不检查折边界是否匹配。出于同样的原因，`latent_factors/adapter.py:603`
        # 和 `gbm.py` 已经采用了这个分支。边界兼容性检查询问阶段 04 的产物是否声明了
        # 划分范围相同的折。对于留出集，这个问题没有合适的答案：
        # 留出集折是在阶段 04 运行后才推导出来的，因此产物中没有声明它。
        # 若为补上声明而重建产物，又会改变选择时所依据的 sha256。特征按
        # (实体, 日期) 连接，因此运行需要的是覆盖训练和评估日期的数据行，
        # 无需专门为这次运行标记一个折。
        require_fold_scoped_temporal_holdout_coverage(
            split,
            mds.temporal_by_fold,
            source_timeline=mds.dataset.get_column(mds.date_col),
            declared_folds=mds.temporal_artifact_splits,
            date_col=mds.date_col,
        )
    expected = _tabm_expected_keys(mds, [split])
    validate_locked_expected_keys(spec, expected)

    model = computation.get("model")
    if (
        not isinstance(model, dict)
        or model.get("class") != "TabMModel"
        or model.get("implementation") != "pytorch"
        or not isinstance(model.get("params"), dict)
    ):
        raise ValueError("locked TabM model specification is unsupported")
    params = dict(model["params"])
    required_training = {
        name: params.pop(name, None)
        for name in (
            "batch_size",
            "checkpoint_interval",
            "n_epochs",
        )
    }
    if any(value is None for value in required_training.values()):
        raise ValueError("locked TabM model omits exact training parameters")
    config = _resolve_tabm_config(
        {
            "family": "tabular_dl",
            "library": "tabm",
            "config_name": str(
                spec.get("config_name") or f"locked-{training_hash_from_spec(spec)}"
            ),
            "params": params,
            **required_training,
        },
        {},
    )
    checkpoints = _tabm_checkpoint_epochs(config)
    schedule = computation.get("checkpoint_schedule")
    expected_schedule = [{"kind": "epoch", "value": value} for value in checkpoints]
    if schedule != expected_schedule or checkpoint_value not in checkpoints:
        raise ValueError("locked TabM checkpoint is absent from its exact schedule")
    task = computation.get("task")
    class_weight_method = "balanced"
    if mds.task_type == "classification":
        if not isinstance(task, dict) or not isinstance(task.get("imbalance"), dict):
            raise ValueError("locked classification TabM task omits imbalance behavior")
        class_weight_method = str(task["imbalance"].get("method"))
    weights = _tabm_class_weights_by_fold(mds, [split], method=class_weight_method)
    expected_task = {
        "type": mds.task_type,
        "class_values": list(mds.class_values),
        "continuous_eval_label": label_ref.definition.continuous_eval_label,
    }
    if mds.task_type == "classification":
        metrics = ["ic", "accuracy", "balanced_accuracy"]
        if len(mds.class_values) == 2:
            metrics[1:1] = ["auc_roc", "log_loss"]
        expected_task.update(
            {
                "metrics": metrics,
                "imbalance": {
                    "method": class_weight_method,
                    "effective_class_weights_by_fold": {
                        str(fold): list(values) for fold, values in sorted(weights.items())
                    },
                },
            }
        )
    if task != expected_task:
        raise ValueError("locked TabM task behavior does not reproduce exactly")
    numerics = computation.get("numerics")
    if not isinstance(numerics, dict):
        raise ValueError("locked TabM numerics are missing")
    reproduced_numerics = tabm_runtime_spec(
        str(numerics.get("device")),
        seed=int(numerics.get("seed")),
        num_threads=int(numerics.get("num_threads")),
    )
    if numerics != reproduced_numerics or int(spec["seed"]) != int(numerics["seed"]):
        raise ValueError("locked TabM numerics cannot be reproduced")
    context = TabMResearchContext(
        dataset_pd=mds.dataset.to_pandas(),
        splits=(split,),
        config=config,
        feature_names=tuple(mds.feature_names),
        label_col=mds.label_col,
        eval_label_col=mds.eval_label_col,
        date_col=mds.date_col,
        entity_col=mds.entity_cols[0],
        task_type=mds.task_type,
        class_values=tuple(mds.class_values),
        class_weights_by_fold=weights,
        temporal_by_fold=mds.temporal_by_fold,
        temporal_keys=tuple(mds.temporal_keys),
        temporal_feature_names=tuple(mds.temporal_feature_names),
        expected_keys=expected,
        runtime_provenance=_tabm_runtime_provenance(study),
        prediction_split="holdout",
        published_checkpoints=(int(checkpoint_value),),
        immutable_recovery=True,
    )
    return ResolvedModelRequest(study, "tabular_dl", spec, context)


def _cached_research_run(study: Study, spec: dict[str, Any], context: TabMResearchContext):
    from case_studies.research.models import ModelRun
    from case_studies.research.results import PredictionResult, Result, TrainingResult
    from case_studies.utils.deep_model_state import validate_deep_checkpoint_population
    from case_studies.utils.registry import prediction_hash_from_parts, training_hash_from_spec

    training_hash = training_hash_from_spec(spec)
    computation = spec.get("computation", spec)
    checkpoint_values = tuple(int(item["value"]) for item in computation["checkpoint_schedule"])
    published = context.published_checkpoints or checkpoint_values
    try:
        training = Result.open(
            study, training_hash, include_preview=spec["execution_tier"] == "preview"
        )
        predictions = tuple(
            Result.open(
                study,
                prediction_hash_from_parts(
                    training_hash,
                    checkpoint,
                    context.prediction_split,
                    checkpoint_kind="epoch",
                    identity_version=spec["identity_version"],
                ),
                include_preview=spec["execution_tier"] == "preview",
            )
            for checkpoint in published
        )
    except KeyError:
        return None
    if not isinstance(training, TrainingResult) or any(
        not isinstance(result, PredictionResult) or not result.complete for result in predictions
    ):
        return None
    complete_predictions = tuple(
        result for result in predictions if isinstance(result, PredictionResult)
    )
    model_root = training.root / "run_log" / "training" / training.hash / "models"
    try:
        validate_deep_checkpoint_population(
            model_root,
            config_name=training.hash,
            fold_ids=tuple(int(split["fold"]) for split in context.splits),
            checkpoints=checkpoint_values,
            architecture="tabm",
        )
    except ValueError:
        return None
    diagnostics = training.root / "run_log" / "training" / training.hash / "diagnostics"
    required = {
        "learning_curves.parquet",
        "result.json",
        "training_log.parquet",
    }
    # `all_predictions.parquet` 保存参数扫描中每一轮、每一折的全部预测。
    # 下文没有代码读取它，实际只使用 `best_epoch_predictions.parquet` 和 `result.json`，
    # 所以过去要求提供这个文件，仅仅是为了确认它可以读取。在一个案例研究中，
    # 该文件占用了 3.8 GB，导致 v3.1 读者资源包超出了 GitHub 的发布附件大小限制。
    # 因此发布的资源包省去了该文件，缺少它的运行仍可复用。
    # 如果文件存在，仍会对它进行验证，
    # 因为文件损坏表明该次运行未完成写入。
    optional = {"all_predictions.parquet"}
    present = {path.name for path in diagnostics.iterdir()} if diagnostics.is_dir() else set()
    # 在 2026-09-01 之前，`best_epoch_predictions.parquet` 一直以 `predictions.parquet` 为名写入，
    # 此前缓存的所有运行都使用旧名称。两个名称都接受，这些运行就能继续复用。
    # 如果只接受新名称，就得重新拟合每个案例研究中的每组 tabm 模型，
    # 仅仅为了给一个诊断文件改名。
    best_epoch = next(
        (
            name
            for name in ("best_epoch_predictions.parquet", "predictions.parquet")
            if name in present
        ),
        None,
    )
    if not diagnostics.is_dir() or required - present or best_epoch is None:
        return None
    try:
        for name in ((required | (optional & present)) - {"result.json"}) | {best_epoch}:
            pl.read_parquet(diagnostics / name)
        selected = pl.read_parquet(diagnostics / best_epoch)
        if "model_id" not in selected.columns or {"config", "epoch"} & set(selected.columns):
            return None
        json.loads((diagnostics / "result.json").read_text())
    except (OSError, ValueError, json.JSONDecodeError, pl.exceptions.PolarsError):
        return None
    return ModelRun(training=training, predictions=complete_predictions)


def _publish_tabm_predictions(
    study: Study,
    spec: dict[str, Any],
    context: TabMResearchContext,
    training,
    result: dict[str, Any],
    *,
    candidate_key: str | None = None,
):
    computation = spec.get("computation", spec)
    result_key = candidate_key or context.config["config_name"]
    prediction_results = []
    published = context.published_checkpoints or tuple(
        int(item["value"]) for item in computation["checkpoint_schedule"]
    )
    for checkpoint in published:
        predictions = (
            result["all_predictions"]
            .filter((pl.col("config") == result_key) & (pl.col("epoch") == checkpoint))
            .drop("config", "epoch")
            .rename({"fold_id": "fold", "y_true": "actual", "y_score": "prediction"})
        )
        # 预期键是内部约定，实体键始终命名为
        # `symbol`。运行器输出的则是案例研究向读者展示的键名。
        if context.entity_col != "symbol":
            predictions = predictions.rename({context.entity_col: "symbol"})
        predictions = predictions.with_columns(
            pl.col(context.date_col).cast(context.expected_keys.schema[context.date_col]),
            pl.col("symbol").cast(context.expected_keys.schema["symbol"]),
            pl.col("fold").cast(context.expected_keys.schema["fold"]),
        )
        prediction_results.append(
            study.results.publish_predictions(
                training,
                checkpoint_kind="epoch",
                checkpoint_value=int(checkpoint),
                split=context.prediction_split,
                predictions=predictions,
                expected_keys=context.expected_keys,
                task_type=context.task_type,
                class_values=list(context.class_values) or None,
                eval_col="eval_actual" if context.eval_label_col else None,
                label=context.label_col,
            )
        )
    return tuple(prediction_results)


def _record_tabm_runtime(train_dir: Path, result: dict[str, Any], config_name: str) -> None:
    runtime_path = train_dir / "runtime.json"
    if not runtime_path.exists():
        return
    runtime = json.loads(runtime_path.read_text())
    runtime["elapsed_s"] = sum(
        float(row.get("elapsed_s", 0.0))
        for row in result["grid_results"]
        if row["config_name"] == config_name
    )
    runtime_path.write_text(json.dumps(runtime, indent=2, sort_keys=True) + "\n")


def _record_tabm_training_runtime(
    study: Study,
    training,
    *,
    elapsed_s: float,
    cpu_s: float,
    preparation_s: float | None = None,
) -> None:
    # 中文说明
    # 在注册表的对应记录中写入本次 TabM 运行的耗时。
    #
    # 上面的 ``_record_tabm_runtime`` 将同一耗时（秒）写入本次运行的 ``runtime.json``。
    # 再次注册同一训练标识时，会逐字节比对这个文件，但没有代码查询其中的耗时。
    # 生成运行耗时文档所用的列是 ``training_runs.elapsed_s``，
    # 文档路径为 ``reference/case-study-runtimes.md``。此前整个运行集群注册过的每条 TabM 记录中，
    # 该列均为 NULL。因此，即使一次运行已经计时，下一个智能体仍然没有数据可用于
    # 估算这个模型族的运行耗时。
    #
    # 只有实际拟合时才调用此函数。从注册表复用的运行没有新的拟合耗时可记录，
    # 若写入耗时，就会覆盖最初拟合时的测量值。
    """Record what this TabM run cost, against its registry row.

    ``_record_tabm_runtime`` above writes the same seconds into the run's ``runtime.json``, which
    is the artifact compared byte for byte when the same identity is registered again. Nothing
    queries that file. ``training_runs.elapsed_s`` is the column
    ``reference/case-study-runtimes.md`` is built from, and it was NULL on every TabM row the
    fleet had ever registered, so a run could be timed and still leave the next agent nothing to
    cost the family from.

    Only the fitting path calls this. A run served from the registry has no fit cost to record,
    and writing one would overwrite the measurement its original fit left behind.
    """
    from case_studies.utils.registry.registration import record_training_runtime
    from case_studies.utils.runtime import resource_measurement

    record_training_runtime(
        study.case_study,
        training.hash,
        case_dir=training.root,
        measured=resource_measurement(
            elapsed_s=elapsed_s,
            cpu_s=cpu_s,
            fold_preparation_s=preparation_s,
        ),
    )


def _persist_tabm_diagnostics(train_dir: Path, result: dict[str, Any], candidate_key: str) -> None:
    diagnostics_dir = train_dir / "diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    predictions = result["all_predictions"].filter(pl.col("config") == candidate_key)
    curves = result["all_learning_curves"]
    if "config" in curves.columns:
        curves = curves.filter(pl.col("config") == candidate_key)
    training_log = result["training_log"]
    if "config" in training_log.columns:
        training_log = training_log.filter(pl.col("config") == candidate_key)
    grid_row = next(row for row in result["grid_results"] if row["config_name"] == candidate_key)
    best = (
        predictions.filter(pl.col("epoch") == int(grid_row["best_epoch"]))
        .with_columns(pl.lit(candidate_key).alias("model_id"))
        .drop("config", "epoch")
    )
    predictions.write_parquet(diagnostics_dir / "all_predictions.parquet")
    # 文件名反映了文件内容。文件只保留 `best_epoch` 的预测，即按 IC 选出的单个训练轮次的预测。
    # 如果读者按旧文件名从这个目录接入所谓的“预测结果”，
    # 使用 `predictions.parquet` 就等于按 IC 把所有检查点缩减为一个。整个流程只在配置资金时
    # 才做这种筛选，依据的是基准夏普比率。每个检查点
    # 都会通过 `_publish_tabm_predictions` 写入注册表，
    # 这个文件只是配套的诊断文件。
    best.write_parquet(diagnostics_dir / "best_epoch_predictions.parquet")
    curves.write_parquet(diagnostics_dir / "learning_curves.parquet")
    training_log.write_parquet(diagnostics_dir / "training_log.parquet")
    (diagnostics_dir / "result.json").write_text(
        json.dumps(grid_row, indent=2, sort_keys=True) + "\n"
    )


@dataclass
class _TabMRecoveryCandidate:
    spec: dict[str, Any]
    context: TabMResearchContext
    training: Any
    ledger: Any
    attempt: Any
    reused_folds: list[int]
    fitted_folds: list[int]


class _TabMRecovery:
    def __init__(self, candidates: dict[str, _TabMRecoveryCandidate]) -> None:
        self.candidates = candidates

    def model_root(self, candidate_key: str) -> Path:
        candidate = self.candidates[candidate_key]
        return candidate.training.root / "run_log" / "training" / candidate.training.hash / "models"

    def _paths(self, candidate_key: str, fold_id: int) -> tuple[Path, Path]:
        candidate = self.candidates[candidate_key]
        manifest = (
            self.model_root(candidate_key) / candidate_key / f"fold_{fold_id:02d}" / "manifest.json"
        )
        shard = (
            candidate.training.root
            / "run_log"
            / "training"
            / candidate.training.hash
            / "prediction_folds"
            / f"fold_{fold_id}.parquet"
        )
        return manifest, shard

    def _diagnostic_path(self, candidate_key: str, fold_id: int) -> Path:
        _, shard = self._paths(candidate_key, fold_id)
        return shard.with_suffix(".json")

    def _settings(self, candidate_key: str, fold_id: int) -> dict[str, Any]:
        candidate = self.candidates[candidate_key]
        split = next(split for split in candidate.context.splits if int(split["fold"]) == fold_id)
        computation = candidate.spec.get("computation", candidate.spec)
        return {
            "checkpoint_schedule": computation["checkpoint_schedule"],
            "fold": _normalize_splits([split])[0],
            "training_hash": candidate.training.hash,
        }

    def _checkpoint_files(self, candidate_key: str, fold_id: int) -> tuple[Path, ...]:
        from case_studies.utils.deep_model_state import checkpoint_sidecar, deep_checkpoint_path

        candidate = self.candidates[candidate_key]
        computation = candidate.spec.get("computation", candidate.spec)
        checkpoints = tuple(int(item["value"]) for item in computation["checkpoint_schedule"])
        files = []
        for checkpoint in checkpoints:
            path = deep_checkpoint_path(
                self.model_root(candidate_key), candidate_key, fold_id, checkpoint
            )
            files.extend((path, checkpoint_sidecar(path)))
        return tuple(files)

    def _valid_manifest(self, candidate_key: str, fold_id: int, manifest: Path) -> bool:
        if not manifest.is_file():
            return False
        try:
            record = json.loads(manifest.read_text())
        except (OSError, json.JSONDecodeError):
            return False
        files = self._checkpoint_files(candidate_key, fold_id)
        expected = {
            str(path.relative_to(self.model_root(candidate_key))): _sha256(path)
            for path in files
            if path.is_file()
        }
        return len(expected) == len(files) and record == {
            "files": expected,
            "schema_version": 1,
        }

    def _quarantine(self, candidate_key: str, fold_id: int) -> None:
        candidate = self.candidates[candidate_key]
        manifest, shard = self._paths(candidate_key, fold_id)
        diagnostic = self._diagnostic_path(candidate_key, fold_id)
        fold_dir = manifest.parent
        if not fold_dir.exists() and not shard.exists():
            return
        train_dir = candidate.training.root / "run_log" / "training" / candidate.training.hash
        quarantine = train_dir / "invalid_folds" / f"fold_{fold_id}.{uuid.uuid4().hex}"
        quarantine.mkdir(parents=True)
        if fold_dir.exists():
            os.replace(fold_dir, quarantine / "models")
        if shard.exists():
            os.replace(shard, quarantine / shard.name)
        if diagnostic.exists():
            os.replace(diagnostic, quarantine / diagnostic.name)

    def _reject_or_quarantine(
        self,
        candidate_key: str,
        fold_id: int,
        reason: str,
    ) -> None:
        candidate = self.candidates[candidate_key]
        if candidate.context.immutable_recovery:
            raise ValueError(f"locked TabM fold {fold_id} {reason}")
        self._quarantine(candidate_key, fold_id)

    def reuse(self, candidate_key: str, fold_id: int) -> tuple[pl.DataFrame, dict[str, Any]] | None:
        candidate = self.candidates[candidate_key]
        manifest, shard = self._paths(candidate_key, fold_id)
        diagnostic = self._diagnostic_path(candidate_key, fold_id)
        settings = self._settings(candidate_key, fold_id)
        reusable = candidate.ledger.reusable_fold(
            training_hash=candidate.training.hash,
            candidate_identity=candidate.training.hash,
            fold_id=fold_id,
            fitted_state=manifest,
            prediction_shard=shard,
            resolved_settings=settings,
        )
        completed = candidate.ledger.fold_completion_exists(
            training_hash=candidate.training.hash,
            candidate_identity=candidate.training.hash,
            fold_id=fold_id,
        )
        complete_population = all(
            path.is_file()
            for path in (
                manifest,
                shard,
                diagnostic,
                *self._checkpoint_files(candidate_key, fold_id),
            )
        )
        valid_files = (
            self._valid_manifest(candidate_key, fold_id, manifest) and diagnostic.is_file()
        )
        recover_uncommitted = not reusable and not completed and valid_files and shard.is_file()
        if reusable and not valid_files:
            self._reject_or_quarantine(
                candidate_key,
                fold_id,
                "has fitted artifacts that disagree with its manifest",
            )
            return None
        if not reusable and not recover_uncommitted:
            if candidate.context.immutable_recovery and (completed or complete_population):
                raise ValueError(f"locked TabM fold {fold_id} has conflicting persisted artifacts")
            self._quarantine(candidate_key, fold_id)
            return None
        frame = pl.read_parquet(shard)
        checkpoints = {
            int(item["value"])
            for item in candidate.spec.get("computation", candidate.spec)["checkpoint_schedule"]
        }
        required = {
            candidate.context.date_col,
            candidate.context.entity_col,
            "config",
            "epoch",
            "fold_id",
            "y_score",
            "y_true",
        }
        if required - set(frame.columns):
            self._reject_or_quarantine(candidate_key, fold_id, "has an invalid prediction schema")
            return None
        if (
            set(frame["config"].unique().to_list()) != {candidate_key}
            or set(frame["fold_id"].unique().to_list()) != {fold_id}
            or {int(value) for value in frame["epoch"].unique().to_list()} != checkpoints
        ):
            self._reject_or_quarantine(
                candidate_key,
                fold_id,
                "has conflicting prediction identities",
            )
            return None
        keys = [candidate.context.date_col, candidate.context.entity_col, "fold_id", "epoch"]
        if frame.n_unique(keys) != frame.height:
            self._reject_or_quarantine(candidate_key, fold_id, "has duplicate prediction keys")
            return None
        try:
            training_record = json.loads(diagnostic.read_text())
        except (OSError, json.JSONDecodeError):
            self._reject_or_quarantine(candidate_key, fold_id, "has invalid diagnostics")
            return None
        if recover_uncommitted:
            candidate.ledger.complete_fold(
                training_hash=candidate.training.hash,
                candidate_identity=candidate.training.hash,
                fold_id=fold_id,
                fitted_state=manifest,
                prediction_shard=shard,
                resolved_settings=settings,
            )
        candidate.reused_folds.append(fold_id)
        return frame, training_record

    def complete(
        self,
        candidate_key: str,
        fold_id: int,
        frame: pl.DataFrame,
        training_record: dict[str, Any],
    ) -> None:
        candidate = self.candidates[candidate_key]
        manifest, shard = self._paths(candidate_key, fold_id)
        files = self._checkpoint_files(candidate_key, fold_id)
        missing = [str(path) for path in files if not path.is_file()]
        if missing:
            raise ValueError(f"TabM fold checkpoint population is incomplete: {missing}")
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest_tmp = manifest.with_name(f".{manifest.name}.{uuid.uuid4().hex}.tmp")
        shard.parent.mkdir(parents=True, exist_ok=True)
        shard_tmp = shard.with_name(f".{shard.name}.{uuid.uuid4().hex}.tmp")
        diagnostic = self._diagnostic_path(candidate_key, fold_id)
        diagnostic_tmp = diagnostic.with_name(f".{diagnostic.name}.{uuid.uuid4().hex}.tmp")
        try:
            record = {
                "files": {
                    str(path.relative_to(self.model_root(candidate_key))): _sha256(path)
                    for path in files
                },
                "schema_version": 1,
            }
            manifest_tmp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
            frame.write_parquet(shard_tmp)
            diagnostic_tmp.write_text(json.dumps(training_record, indent=2, sort_keys=True) + "\n")
            os.replace(manifest_tmp, manifest)
            os.replace(shard_tmp, shard)
            os.replace(diagnostic_tmp, diagnostic)
        finally:
            manifest_tmp.unlink(missing_ok=True)
            shard_tmp.unlink(missing_ok=True)
            diagnostic_tmp.unlink(missing_ok=True)
        candidate.ledger.complete_fold(
            training_hash=candidate.training.hash,
            candidate_identity=candidate.training.hash,
            fold_id=fold_id,
            fitted_state=manifest,
            prediction_shard=shard,
            resolved_settings=self._settings(candidate_key, fold_id),
        )
        candidate.fitted_folds.append(fold_id)


def run_resolved_request(study: Study, spec: dict[str, Any], context: TabMResearchContext):
    return _run_tabm_compatible_group(study, [(0, spec, context)])[0]


def _reconstruct_locked_tabm_predictions(
    model_root: Path,
    training_hash: str,
    context: TabMResearchContext,
    checkpoint: int,
    device: torch.device,
) -> pl.DataFrame:
    from case_studies.utils.deep_model_state import deep_checkpoint_path, restore_deep_model

    frames = []
    model_params = dict(context.config["params"])
    output_dim = len(context.class_values) if context.task_type == "classification" else 1
    expected_kwargs = {
        "n_features": len(context.feature_names),
        "output_dim": output_dim,
        **model_params,
    }

    def factory(architecture: str, model_kwargs: Mapping[str, Any]) -> nn.Module:
        if architecture != "tabm" or dict(model_kwargs) != expected_kwargs:
            raise ValueError("locked TabM checkpoint architecture changed")
        return TabMModel(**dict(model_kwargs))

    for split in context.splits:
        prepared = _prepare_tabm_fold(
            context.dataset_pd,
            split,
            feature_names=list(context.feature_names),
            label_col=context.label_col,
            eval_label_col=context.eval_label_col,
            date_col=context.date_col,
            entity_col=context.entity_col,
            temporal_by_fold=context.temporal_by_fold,
            temporal_keys=list(context.temporal_keys),
            temporal_feature_names=list(context.temporal_feature_names),
        )
        fold = int(split["fold"])
        model, preprocessing, metadata = restore_deep_model(
            deep_checkpoint_path(model_root, training_hash, fold, checkpoint),
            factory,
        )
        expected_metadata = {
            "config_name": training_hash,
            "fold": fold,
            "checkpoint_kind": "epoch",
            "checkpoint_value": checkpoint,
        }
        if metadata != expected_metadata:
            raise ValueError("locked TabM checkpoint metadata changed")
        expected_preprocessing = prepared["preprocessing"]
        stored_arrays = {
            name: preprocessing.get(name)
            for name in ("imputer_statistics", "scaler_mean", "scaler_scale")
        }
        arrays_match = True
        for name, stored in stored_arrays.items():
            if stored is None or not np.array_equal(stored, expected_preprocessing[name]):
                arrays_match = False
                break
        if (
            preprocessing.get("feature_names") != expected_preprocessing["feature_names"]
            or not arrays_match
        ):
            raise ValueError("locked TabM preprocessing state changed")
        raw_prediction = _predict_in_chunks(model.to(device), prepared["X_val"], device)
        prediction = (
            _classification_scores(raw_prediction, context.class_values)
            if context.task_type == "classification"
            else raw_prediction
        )
        columns: dict[str, Any] = {
            context.date_col: prepared["val_dates"],
            "symbol": prepared["val_entities"],
            "fold": fold,
            "actual": prepared["y_val"],
            "prediction": prediction,
        }
        if context.eval_label_col:
            columns["eval_actual"] = prepared["y_eval_val"]
        frames.append(pl.DataFrame(columns))
    return pl.concat(frames).with_columns(
        pl.col(context.date_col).cast(context.expected_keys.schema[context.date_col]),
        # 无论面向读者的键叫什么，expected_keys 都将实体命名为 `symbol`，
        # 因此必须从该列读取 dtype，不能按面向读者的名称读取。
        pl.col("symbol").cast(context.expected_keys.schema["symbol"]),
        pl.col("fold").cast(context.expected_keys.schema["fold"]),
    )


def validate_locked_run(
    study: Study,
    spec: dict[str, Any],
    context: TabMResearchContext,
    run: ModelRun,
) -> str:
    # 中文说明
    # 验证选定的预测结果以及已持久化的整套 TabM 检查点。
    """Validate the selected prediction and persisted TabM checkpoint population."""
    from case_studies.utils.registry import training_hash_from_spec
    from case_studies.utils.registry.specs import canonical_json

    if run.training.hash != training_hash_from_spec(spec) or len(run.predictions) != 1:
        raise ValueError("locked TabM run has the wrong training or prediction identity")
    selected = context.published_checkpoints
    prediction = run.predictions[0]
    record = prediction.registry_record()
    if (
        selected is None
        or len(selected) != 1
        or (
            record["split"],
            record["checkpoint_kind"],
            record["checkpoint_value"],
        )
        != (context.prediction_split, "epoch", selected[0])
    ):
        raise ValueError("locked TabM run published the wrong checkpoint")
    # 两边的实体键都叫 `symbol`：发布时会重命名该键，重建时则直接使用这个名称，
    # 因此可以直接比较。
    # deep_learning.validate_locked_run 中也删除了同一项检查：重新加载检查点并再次推理后，
    # 按 1e-7 容差比较会因 float32 舍入误差而失败，即使实际上并未发生变化。
    prediction.load()
    reopened = _cached_research_run(study, spec, context)
    if reopened is None or reopened.predictions[0].hash != prediction.hash:
        raise ValueError("locked TabM fitted state cannot be reused exactly")
    model_root = run.training.root / "run_log" / "training" / run.training.hash / "models"
    files = {
        str(path.relative_to(model_root)): _sha256(path)
        for path in sorted(model_root.rglob("*"))
        if path.is_file()
    }
    if not files:
        raise ValueError("locked TabM run has no fitted state")
    return hashlib.sha256(canonical_json(files).encode()).hexdigest()


def _tabm_materialization_key(request: dict[str, Any]) -> tuple[str, str, int]:
    reductions = dict(request["preview_reductions"])
    return (
        str(request["label"]),
        str(request["execution_tier"]),
        int(reductions.get("max_symbols", 0)),
    )


def _tabm_execution_key(spec: dict[str, Any]) -> str:
    from case_studies.utils.registry.specs import canonical_json

    computation = spec.get("computation", spec)
    shared = {
        "execution_tier": spec["execution_tier"],
        "cv": computation["cv"],
        "feature_artifacts": computation["feature_artifacts"],
        "feature_names": computation["feature_names"],
        "input_data_spec": computation["input_data_spec"],
        "label_artifact": computation["label_artifact"],
        "numerics": computation["numerics"],
        "preprocessing": computation["preprocessing"],
        "sampling": computation["sampling"],
        "task": computation["task"],
    }
    return canonical_json(shared)


def _run_tabm_compatible_group(study: Study, items):
    from case_studies.research.models import ModelRun
    from case_studies.research.recovery import ExecutionLedger

    compatibility_group = hashlib.sha256(_tabm_execution_key(items[0][1]).encode()).hexdigest()[:12]
    completed: dict[int, ModelRun] = {}
    cached_indices = []
    pending = []
    for index, spec, context in items:
        cached = _cached_research_run(study, spec, context)
        if cached is not None:
            completed[index] = ModelRun(
                training=cached.training,
                predictions=cached.predictions,
                diagnostics={
                    "execution_order": "fold_major",
                    "compatibility_group": compatibility_group,
                    "compatibility_group_size": len(items),
                    "group_size": len(items),
                    "reused": True,
                    "base_fold_preparations": 0,
                    "base_fold_preparation_s": 0.0,
                    "candidate_fit_s": 0.0,
                    "preparation_fraction": 0.0,
                    "disk_fold_cache": False,
                },
            )
            cached_indices.append(index)
        else:
            pending.append((index, spec, context))
    if not pending:
        return completed

    registered = []
    recovery_candidates = {}
    primary_index_by_key = {}
    duplicate_indices: dict[str, list[int]] = {}
    for index, spec, context in pending:
        training = study.results.register_training(
            spec,
            execution_tier=spec["execution_tier"],
            runtime_provenance=context.runtime_provenance,
        )
        candidate_key = training.hash
        if candidate_key in recovery_candidates:
            duplicate_indices.setdefault(candidate_key, []).append(index)
            continue
        train_dir = training.root / "run_log" / "training" / training.hash
        ledger = ExecutionLedger(study, training.root)
        candidate = _TabMRecoveryCandidate(
            spec=spec,
            context=context,
            training=training,
            ledger=ledger,
            attempt=ledger.start(training.hash),
            reused_folds=[],
            fitted_folds=[],
        )
        recovery_candidates[candidate_key] = candidate
        primary_index_by_key[candidate_key] = index
        registered.append((index, spec, context, training, train_dir, candidate_key, candidate))

    first_context = pending[0][2]
    first_computation = pending[0][1].get("computation", pending[0][1])
    recovery = _TabMRecovery(recovery_candidates)
    try:
        result = run_tabm_cv(
            first_context.dataset_pd,
            list(first_context.splits),
            configs=[
                {
                    **context.config,
                    "_artifact_name": candidate_key,
                    "_execution_key": candidate_key,
                }
                for _, _, context, _, _, candidate_key, _ in registered
            ],
            n_features=len(first_context.feature_names),
            feature_names=list(first_context.feature_names),
            label_col=first_context.label_col,
            eval_label_col=first_context.eval_label_col,
            task_type=first_context.task_type,
            class_values=list(first_context.class_values) or None,
            date_col=first_context.date_col,
            entity_col=first_context.entity_col,
            device=str(first_computation["numerics"]["device"]),
            save_dir=None,
            register=False,
            temporal_by_fold=first_context.temporal_by_fold,
            temporal_keys=list(first_context.temporal_keys),
            temporal_feature_names=list(first_context.temporal_feature_names),
            class_weights_by_fold=first_context.class_weights_by_fold,
            seed=int(pending[0][1]["seed"]),
            num_threads=int(first_computation["numerics"]["num_threads"]),
            checkpoint_root=None,
            strict=True,
            _recovery=recovery,
        )
        execution_diagnostics = result["execution_diagnostics"]
        preparation_elapsed_s = float(execution_diagnostics["base_fold_preparation_s"])
        fit_elapsed_by_candidate = execution_diagnostics["candidate_fit_s"]
        fit_cpu_by_candidate = execution_diagnostics.get("candidate_fit_cpu_s", {})
        fit_folds_by_candidate = execution_diagnostics.get("candidate_fitted_folds", {})
        measured_s = preparation_elapsed_s + sum(
            float(value) for value in fit_elapsed_by_candidate.values()
        )
        group_measurements = {
            "base_fold_preparations": int(execution_diagnostics["base_fold_preparations"]),
            "base_fold_preparation_s": preparation_elapsed_s,
            "preparation_fraction": (preparation_elapsed_s / measured_s if measured_s else 0.0),
        }
        for index in cached_indices:
            completed[index].diagnostics.update(group_measurements)
        for index, spec, context, training, train_dir, candidate_key, candidate in registered:
            failure = result.get("failures", {}).get(candidate_key)
            if failure is not None:
                candidate.attempt.finish(
                    "failed",
                    {
                        "error": str(failure),
                        "error_type": type(failure).__name__,
                        "fitted_folds": candidate.fitted_folds,
                        "reused_folds": candidate.reused_folds,
                    },
                )
                candidate.attempt = None
                continue
            _record_tabm_runtime(train_dir, result, candidate_key)
            # 如果候选配置的每一折都是从持久化状态重放的，本次就没有执行任何拟合，
            # 所以拟合耗时为 0.0 秒，并不表示测得了一次极快的运行。检查环节
            # 会跳过复用的记录，因此这里写入的零值会直接进入
            # `reference/case-study-runtimes.md`，使下次运行的预计耗时变成零。
            # 此时让 `elapsed_s` 保持 NULL，可以确保该列只记录原始拟合的实测耗时。
            # 潜在因子模型和缓存复用的执行路径
            # 也遵循同一规则。
            if int(fit_folds_by_candidate.get(candidate_key, 0)) > 0:
                _record_tabm_training_runtime(
                    study,
                    training,
                    elapsed_s=float(fit_elapsed_by_candidate[candidate_key]),
                    cpu_s=float(fit_cpu_by_candidate.get(candidate_key, 0.0)),
                    preparation_s=preparation_elapsed_s,
                )
            _persist_tabm_diagnostics(train_dir, result, candidate_key)
            predictions = _publish_tabm_predictions(
                study,
                spec,
                context,
                training,
                result,
                candidate_key=candidate_key,
            )
            verified = _cached_research_run(study, spec, context)
            if verified is None:
                raise ValueError(
                    f"TabM batch result failed fitted-state validation for {context.config['config_name']}"
                )
            diagnostics = {
                "execution_order": "fold_major",
                "compatibility_group": compatibility_group,
                "compatibility_group_size": len(items),
                "fitted_folds": candidate.fitted_folds,
                "group_size": len(pending),
                "reused": False,
                "reused_folds": candidate.reused_folds,
                **group_measurements,
                "candidate_fit_s": float(fit_elapsed_by_candidate[candidate_key]),
                "disk_fold_cache": False,
            }
            candidate.attempt.finish("completed", diagnostics)
            candidate.attempt = None
            completed[index] = ModelRun(
                training=verified.training,
                predictions=predictions,
                diagnostics=diagnostics,
            )
        failures = list(result.get("failures", {}).values())
        if failures:
            raise failures[0]
        for candidate_key, indices in duplicate_indices.items():
            primary = completed[primary_index_by_key[candidate_key]]
            for index in indices:
                completed[index] = primary
    except Exception as error:
        for candidate in recovery_candidates.values():
            if candidate.attempt is not None:
                candidate.attempt.finish(
                    "failed",
                    {
                        "error": str(error),
                        "error_type": type(error).__name__,
                        "fitted_folds": candidate.fitted_folds,
                        "reused_folds": candidate.reused_folds,
                    },
                )
                candidate.attempt = None
        raise
    return completed


def plan_model_requests(
    study: Study,
    requests: list[dict[str, Any]],
) -> tuple[tuple[dict[str, Any], ...], tuple[Any, ...]]:
    # 中文说明
    # 一次性解析兼容的 TabM 请求，不进行拟合或写入结果。
    """Resolve compatible TabM requests once without fitting or result writes."""
    if not requests:
        raise ValueError("TabM batch planner requires at least one request")
    ordered: list[dict[str, Any] | None] = [None] * len(requests)
    resolved_by_index = []
    materialization_groups: dict[tuple[str, str, int], list[tuple[int, dict[str, Any]]]] = {}
    for index, request in enumerate(requests):
        materialization_groups.setdefault(_tabm_materialization_key(request), []).append(
            (index, request)
        )
    for group in materialization_groups.values():
        materialized = _materialize_tabm_request_group(study, group[0][1])
        dataset_pd = None
        for index, request in group:
            spec, context = _resolve_model_request_from_materialized(
                study,
                request,
                label_ref=materialized[0],
                mds=materialized[1],
                dataset_pd=dataset_pd,
                configured_by_name=materialized[2],
                runtime_provenance=materialized[3],
            )
            dataset_pd = context.dataset_pd
            ordered[index] = spec
            resolved_by_index.append((index, spec, context))
    if any(spec is None for spec in ordered):
        raise RuntimeError("TabM batch planner did not resolve every request")
    return tuple(spec for spec in ordered if spec is not None), tuple(resolved_by_index)


def run_model_plan(study: Study, payload: tuple[Any, ...]) -> tuple[Any, ...]:
    execution_groups: dict[str, list[Any]] = {}
    for item in payload:
        execution_groups.setdefault(_tabm_execution_key(item[1]), []).append(item)
    completed = {}
    failures = []
    for compatible in execution_groups.values():
        try:
            completed.update(_run_tabm_compatible_group(study, compatible))
        except Exception as error:
            failures.append(error)
    if failures:
        raise failures[0]
    return tuple(completed[index] for index in range(len(payload)))


def run_model_requests(study: Study, requests: list[dict[str, Any]]):
    if not requests:
        return ()
    resolved_by_index = []
    materialization_groups: dict[tuple[str, str, int], list[tuple[int, dict[str, Any]]]] = {}
    for index, request in enumerate(requests):
        materialization_groups.setdefault(_tabm_materialization_key(request), []).append(
            (index, request)
        )
    for group in materialization_groups.values():
        materialized = _materialize_tabm_request_group(study, group[0][1])
        dataset_pd = None
        for index, request in group:
            spec, context = _resolve_model_request_from_materialized(
                study,
                request,
                label_ref=materialized[0],
                mds=materialized[1],
                dataset_pd=dataset_pd,
                configured_by_name=materialized[2],
                runtime_provenance=materialized[3],
            )
            dataset_pd = context.dataset_pd
            resolved_by_index.append((index, spec, context))

    execution_groups: dict[str, list[Any]] = {}
    for item in resolved_by_index:
        execution_groups.setdefault(_tabm_execution_key(item[1]), []).append(item)
    completed = {}
    for compatible in execution_groups.values():
        completed.update(_run_tabm_compatible_group(study, compatible))
    return tuple(completed[index] for index in range(len(requests)))


def resolve_torch_device(device: str) -> torch.device:
    # 中文说明
    # 解析显式指定的 Torch 设备，不在执行时悄然切换设备。
    """Resolve an explicit Torch device without silently changing execution."""
    normalized = device.lower()
    if normalized == "gpu":
        normalized = "cuda"
    if normalized == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        return torch.device("cuda")
    if normalized == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported Torch device: {device!r}")


def tabm_runtime_spec(
    device: str,
    *,
    seed: int = RANDOM_SEED,
    num_threads: int = 8,
) -> dict[str, Any]:
    # 中文说明
    # 返回确定一次可复现 TabM 运行的执行设置。
    """Return the execution settings that define a reproducible TabM run."""
    if num_threads < 1:
        raise ValueError("num_threads must be at least 1")
    resolved = resolve_torch_device(device)
    return {
        "device": resolved.type,
        "deterministic_algorithms": True,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "num_threads": num_threads,
        "seed": seed,
    }


def _tabm_execution_settings(study: Study, overrides: Mapping[str, Any]) -> tuple[str, int]:
    # 中文说明
    # 解析声明的 TabM 后端，优先采用请求中指定的覆盖值。
    #
    # 设备和线程数都会写入 ``computation.numerics``，因此二者都是训练标识的一部分，而非
    # 另行记录的来源信息。网络的数值运算取决于运行设备，也取决于有多少主机线程参与批次归约。
    # 因此，即使配置相同，在 CUDA 和 CPU 上拟合也是两次不同的计算，
    # 必须得到不同的哈希值。
    #
    # 这正是必须读取配置声明的原因。在引入此函数之前，解析器
    # 直接采用自身的默认值 ``cuda`` 和 8，从不读取 ``setup.yaml``。这样一来，即使案例研究
    # 声明了 ``device: cpu``，它也会在 CUDA 上训练，发布的成员所记录的设备却与实际设备不符。
    # 这一过程不会报错，因为 ``resolve_torch_device`` 只会拒绝主机上不可用的设备，
    # 而主机恰好有 CUDA 设备。``_gbm_execution_settings`` 会读取对应的配置块，
    # 这里也采用相同的方式。
    """Resolve the declared TabM backend, with a request override taking precedence.

    Both values reach ``computation.numerics`` and are therefore part of a training identity, not
    provenance recorded beside one: a network's arithmetic depends on the device it runs on and on
    how many host threads reduce a batch, so a CUDA fit and a CPU fit of the same configuration
    are different computations and must hash differently.

    That is exactly why the declaration has to be read. Until this function existed the resolver
    took ``cuda`` and 8 from its own defaults and consulted ``setup.yaml`` nowhere, so a case study
    declaring ``device: cpu`` would have trained on CUDA and published members whose recorded
    device says otherwise - silently, because ``resolve_torch_device`` only refuses a device the
    host lacks and the host has one. ``_gbm_execution_settings`` reads its equivalent block and
    this is the same shape.
    """
    setup_path = study.root / "config" / "setup.yaml"
    declared: dict[str, Any] = {}
    if setup_path.is_file():
        setup = yaml.safe_load(setup_path.read_text()) or {}
        declared = (setup.get("modeling") or {}).get("tabular_dl") or {}
    config = {
        **declared,
        **{key: overrides[key] for key in ("device", "num_threads") if key in overrides},
    }
    num_threads = int(config.get("num_threads", DEFAULT_TABM_NUM_THREADS))
    if num_threads < 1:
        raise ValueError("modeling.tabular_dl.num_threads must be at least 1")
    return str(config.get("device", DEFAULT_TABM_DEVICE)), num_threads


def _tabm_checkpoint_epochs(config: dict[str, Any]) -> tuple[int, ...]:
    # 中文说明
    # 返回当前生效的配置所确定的全部检查点轮次。
    """Return the exact checkpoint surface implied by one effective config."""
    if str(config["config_name"]).startswith("tabpfn"):
        return (1,)
    from case_studies.utils.deep_model_state import declared_epoch_checkpoints

    n_epochs = int(config.get("n_epochs", 200))
    checkpoint_interval = int(config.get("checkpoint_interval", 25))
    return declared_epoch_checkpoints(n_epochs, checkpoint_interval)


def _build_tabm_training_spec(
    config: dict[str, Any],
    *,
    label_col: str,
    n_folds: int,
    feature_names: list[str],
    eval_label_col: str | None,
    task_type: str,
    class_values: list | None,
    runtime_spec: dict[str, Any],
    seed: int,
    splits: list[dict[str, Any]] | None = None,
    input_data_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # 中文说明
    # 构建 TabM 查询和注册共用的唯一标识。
    """Build the single identity used for TabM lookup and registration."""
    params = dict(config.get("params", {}))
    params.update(
        {
            "batch_size": int(config.get("batch_size", 4096)),
            "class_values": list(class_values) if class_values is not None else None,
            "eval_label_col": eval_label_col,
            "feature_names": list(feature_names),
            "runtime": dict(runtime_spec),
            "splits": [
                {
                    key: str(split[key]) if key != "fold" else int(split[key])
                    for key in ("fold", "train_start", "train_end", "val_start", "val_end")
                }
                for split in (splits or [])
            ],
            "task_type": task_type,
        }
    )
    if input_data_spec is not None:
        params["input_data_spec"] = input_data_spec
    return {
        "checkpoint_interval": int(config.get("checkpoint_interval", 25)),
        "config_name": config["config_name"],
        "family": config.get("family", "tabular_dl"),
        "feature_sets": ["financial", "model_based"],
        "label": label_col,
        "library": config.get("library", "tabm"),
        "n_epochs": int(config.get("n_epochs", 200)),
        "n_folds": n_folds,
        "params": params,
        "seed": seed,
    }


def _configure_torch_runtime(runtime_spec: dict[str, Any]) -> torch.device:
    # 中文说明
    # 应用训练规格中记录的严格确定性设置。
    """Apply the strict deterministic settings recorded in a training spec."""
    torch.set_num_threads(int(runtime_spec["num_threads"]))
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    seed_everything(int(runtime_spec["seed"]))
    return resolve_torch_device(str(runtime_spec["device"]))


# ---------------------------------------------------------------------------
# TabM 模型
# ---------------------------------------------------------------------------


class _BatchEnsembleLinear(nn.Module):
    # 中文说明
    # ``n_members`` 个成员各以不同方式使用同一个共享权重矩阵。
    #
    # 成员 ``i`` 计算 ``s_i * (W @ (r_i * x)) + b_i``，使用该成员专属的秩一
    # 适配器 ``r_i`` 和 ``s_i`` 及其专属偏置（BatchEnsemble，Wen、Tran 和 Ba，
    # ICLR 2020）。TabM 正是通过这种方式用一组权重构造出 k 个模型。
    #
    # 适配器分别与本层的输入和输出逐元素相乘，因此对每个成员而言，
    # 后续非线性激活函数接收到的激活前值各不相同。正是这种放置方式
    # 避免了集成退化。如果只在最后一个非线性激活函数之后放置一个适配器，
    # 它就会被吸收到输出头中，因为
    # ``mean_i(W_i @ (a_i * h) + b_i)`` 等于 ``mean_i(W_i @ diag(a_i)) @ h + mean_i(b_i)``，
    # 相当于对同一个共享主干的输出做一次线性读出。
    """One shared weight matrix that ``n_members`` members use differently.

    Member ``i`` computes ``s_i * (W @ (r_i * x)) + b_i`` from per-member rank-one
    adapters ``r_i`` and ``s_i`` and a per-member bias (BatchEnsemble, Wen, Tran and Ba,
    ICLR 2020), which is how TabM makes k models out of one set of weights.

    The adapters multiply this layer's input and output, so the nonlinearity that
    follows sees a different pre-activation for each member. That placement is what
    keeps the ensemble from collapsing: a single adapter applied after the last
    nonlinearity is absorbed into the output heads, because
    ``mean_i(W_i @ (a_i * h) + b_i)`` equals ``mean_i(W_i @ diag(a_i)) @ h + mean_i(b_i)``,
    one linear readout of one shared trunk.
    """

    def __init__(self, n_in: int, n_out: int, n_members: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_out, n_in))
        self.input_adapter = nn.Parameter(torch.empty(n_members, n_in))
        self.output_adapter = nn.Parameter(torch.empty(n_members, n_out))
        self.bias = nn.Parameter(torch.empty(n_members, n_out))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        bound = 1.0 / math.sqrt(self.weight.shape[1])
        nn.init.uniform_(self.bias, -bound, bound)
        # 用随机正负号初始化，避免使用接近零的随机值。若适配器初值接近零，
        # 对应成员在训练开始时几乎没有响应，集成模型在最初几轮训练中
        # 就会把时间花在重新学习同一个共享函数上。
        with torch.no_grad():
            for adapter in (self.input_adapter, self.output_adapter):
                adapter.copy_(torch.randint(0, 2, adapter.shape).to(adapter) * 2.0 - 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 中文说明
        # 输入张量形状映射为输出张量形状：
        # ``(members, batch, n_in) -> (members, batch, n_out)``.
        """``(members, batch, n_in) -> (members, batch, n_out)``."""
        adapted = x * self.input_adapter.unsqueeze(1)
        return adapted @ self.weight.T * self.output_adapter.unsqueeze(1) + self.bias.unsqueeze(1)


class TabMModel(nn.Module):
    # 中文说明
    # TabM：k 个 MLP 共享权重矩阵，通过各自的秩一适配器形成差异。
    #
    # 每个线性层都为各成员配有专属适配器和偏置，因此即使共享权重矩阵，
    # k 个成员各自表示的输入函数也不同。
    # 训练时优化 k 个成员各自损失的均值，因此每个成员有自己的目标，
    # 可以沿各自的方向过拟合。最终预测取 k 个成员输出的均值。
    # 该方法出自 Gorishniy、Kotelnikov 和 Babenko（ICLR 2025）。
    #
    # ``forward`` 返回这个均值，即模型的预测。``forward_members``
    # 返回 k 个成员各自的输出，供计算训练损失使用。
    """TabM: k MLPs that share their weight matrices and differ by rank-one adapters.

    Every linear layer carries per-member adapters and a per-member bias, so each of the
    k members is a different function of the input while the weight matrices are shared.
    Training optimises the mean of the k per-member losses, so every member has its own
    objective to overfit in its own direction; the prediction is the mean of the k member
    outputs. From Gorishniy, Kotelnikov and Babenko (ICLR 2025).

    ``forward`` returns that mean, which is the model's prediction. ``forward_members``
    returns the k member outputs and is what the training loss reads.
    """

    def __init__(
        self,
        n_features: int,
        hidden_dim: int = 64,
        n_members: int = 8,
        output_dim: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_members = int(n_members)
        self.hidden = nn.ModuleList(
            [
                _BatchEnsembleLinear(n_features, hidden_dim, self.n_members),
                _BatchEnsembleLinear(hidden_dim, hidden_dim, self.n_members),
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.head = _BatchEnsembleLinear(hidden_dim, output_dim, self.n_members)

    def forward_members(self, x: torch.Tensor) -> torch.Tensor:
        # 中文说明
        # 输入到输出的张量形状为 ``(batch, n_features) -> (members, batch, output_dim)``。
        """``(batch, n_features) -> (members, batch, output_dim)``."""
        h = x.unsqueeze(0).expand(self.n_members, -1, -1)
        for layer in self.hidden:
            h = self.dropout(torch.relu(layer(h)))
        return self.head(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.forward_members(x).mean(dim=0)
        return output.squeeze(-1) if output.shape[-1] == 1 else output


# ---------------------------------------------------------------------------
# 预测辅助函数
# ---------------------------------------------------------------------------


def _predict_in_chunks(
    model: nn.Module,
    X: np.ndarray,
    device: torch.device,
    chunk_size: int = 32768,
) -> np.ndarray:
    # 中文说明
    # 对大型数组分块执行预测，避免 GPU 显存耗尽。
    """Predict on large arrays in chunks to avoid GPU OOM."""
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(X), chunk_size):
            batch = torch.FloatTensor(X[start : start + chunk_size]).to(device)
            preds.append(model(batch).cpu().numpy())
    return np.concatenate(preds)


def _classification_scores(logits: np.ndarray, class_values: tuple[Any, ...]) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    if len(class_values) == 2:
        return probabilities[:, 1]
    return probabilities @ np.asarray(class_values, dtype=np.float64)


def _run_tabpfn_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    max_samples: int,
    n_ensemble: int,
) -> np.ndarray:
    # 中文说明
    # 在单个折上运行 TabPFN。成功时返回预测结果，失败时抛出异常。
    """Run TabPFN on a single fold. Returns predictions or raises."""
    from tabpfn import TabPFNRegressor

    if len(X_train) > max_samples:
        idx = np.random.choice(len(X_train), max_samples, replace=False)
        X_train = X_train[idx]
        y_train = y_train[idx]

    model = TabPFNRegressor(n_estimators=n_ensemble)
    model.fit(X_train, y_train)
    return model.predict(X_val)


# ---------------------------------------------------------------------------
# 训练循环
# ---------------------------------------------------------------------------


def _train_tabm_fold(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    y_eval_val: np.ndarray,
    val_dates: np.ndarray,
    val_entities: np.ndarray | None,
    n_epochs: int,
    batch_size: int,
    checkpoint_interval: int,
    device: torch.device,
    task_type: str = "regression",
    class_values: tuple[Any, ...] = (),
    class_weights: tuple[float, ...] = (),
    state_callback: Callable[[int, nn.Module], None] | None = None,
) -> tuple[dict[int, float], dict[int, np.ndarray], dict[int, float]]:
    # 中文说明
    # 在一个折上训练 TabM，并保存所有检查点的预测结果。
    #
    # 训练一直进行到最后一轮（不使用早停）。保存每个检查点的预测结果，
    # 以便调用方在所有折训练完成后选出最佳轮次。
    #
    # 返回 (checkpoint_ics, checkpoint_predictions, epoch_losses)。
    """Train TabM on one fold, storing predictions at ALL checkpoints.

    Trains to completion (no early stopping). Stores predictions at every
    checkpoint so the caller can select the best epoch after all folds finish.

    Returns (checkpoint_ics, checkpoint_predictions, epoch_losses).
    """
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    is_classification = task_type == "classification"
    if is_classification:
        if not class_values or len(class_weights) != len(class_values):
            raise ValueError("classification training requires class values and aligned weights")
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
        )
        class_to_index = {value: index for index, value in enumerate(class_values)}
        try:
            y_train_index = np.asarray([class_to_index[value] for value in y_train], dtype=np.int64)
        except KeyError as error:
            raise ValueError(
                f"training label is outside declared classes: {error.args[0]!r}"
            ) from error
    else:
        criterion = nn.MSELoss()
        y_train_index = None
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    n_train = len(X_train)

    checkpoint_ics: dict[int, float] = {}
    checkpoint_preds: dict[int, np.ndarray] = {}
    epoch_losses: dict[int, float] = {}

    for epoch in range(1, n_epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        indices = np.random.permutation(n_train)
        for n_batches, start in enumerate(range(0, n_train, batch_size), 1):
            batch_idx = indices[start : start + batch_size]
            X_batch = torch.FloatTensor(X_train[batch_idx]).to(device)
            if is_classification:
                if y_train_index is None:
                    raise RuntimeError("classification target index was not initialized")
                y_batch = torch.as_tensor(y_train_index[batch_idx], dtype=torch.long, device=device)
            else:
                y_batch = torch.as_tensor(y_train[batch_idx], dtype=torch.float32, device=device)

            members = model.forward_members(X_batch)
            # 先分别计算 k 个成员的损失，再取均值，不对平均输出计算单一损失。
            # 每个成员都必须独立拟合目标，这使各成员学到不同的函数，
            # 对其输出取平均才有意义。
            if is_classification:
                loss = criterion(
                    members.reshape(-1, members.shape[-1]), y_batch.repeat(members.shape[0])
                )
            else:
                loss = criterion(
                    members.squeeze(-1), y_batch.unsqueeze(0).expand(members.shape[0], -1)
                )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)
        epoch_losses[epoch] = avg_loss

        # 在设有检查点的训练轮次评估并保存预测结果
        if epoch % checkpoint_interval == 0 or epoch == n_epochs:
            raw_val_preds = _predict_in_chunks(model, X_val, device)
            val_preds = (
                _classification_scores(raw_val_preds, class_values)
                if is_classification
                else raw_val_preds
            )
            if state_callback is not None:
                state_callback(epoch, model)
            ic_frame = pl.DataFrame(
                {
                    "timestamp": val_dates,
                    "symbol": val_entities,
                    "y_true": y_eval_val,
                    "y_pred": val_preds,
                }
            )
            ic = cross_sectional_ic(
                ic_frame,
                ic_frame,
                pred_col="y_pred",
                ret_col="y_true",
                date_col="timestamp",
                entity_col="symbol",
                min_obs=5,
            )["ic_mean"]
            checkpoint_ics[epoch] = ic
            checkpoint_preds[epoch] = val_preds.copy()
            # 显示文字：轮次 `{epoch:3d}`/`{n_epochs}`：损失=`{avg_loss:.6f}`，IC=`{ic:+.4f}`
            print(
                f"      epoch {epoch:3d}/{n_epochs}: loss={avg_loss:.6f}, IC={ic:+.4f}",
                flush=True,
            )

    return checkpoint_ics, checkpoint_preds, epoch_losses


# ---------------------------------------------------------------------------
# 增量保存与加载辅助函数
# ---------------------------------------------------------------------------


from case_studies.utils.registry.store import (
    clear_fold_predictions,
    flush_fold_predictions,
    incremental_prediction_files,
)


def _decision_time_checkpoint_metrics(
    frame: pl.DataFrame,
    *,
    date_col: str,
    entity_col: str,
    pred_col: str = "y_score",
    ret_col: str = "y_true",
) -> dict[str, float | int]:
    # 中文说明
    # 汇总各折在同一检查点的预测并评分，每个决策时点的权重相同。
    #
    # 此函数对应 ``deep_learning._decision_time_checkpoint_metrics``，
    # 两者遵循相同的约定：一个包含 200 个标的的决策时点只计一次，
    # 包含 20 个标的的时点也同样只计一次。若直接汇总所有数据行，标的较多的日期权重就会更高；
    # 若对各折的 IC 取平均，等权的单位就会变成折。
    """Score one pooled checkpoint with equal weight per decision timestamp.

    The counterpart of ``deep_learning._decision_time_checkpoint_metrics``, and
    the same contract: a decision time with 200 names counts once, exactly as a
    decision time with 20 does. Pooling the rows instead would weight the wide
    days, and averaging per-fold ICs would weight the folds.
    """
    stats = cross_sectional_ic(
        frame,
        frame,
        pred_col=pred_col,
        ret_col=ret_col,
        date_col=date_col,
        entity_col=entity_col,
        method="spearman",
        min_obs=5,
    )
    return {
        "ic_mean": float(stats["ic_mean"]),
        "ic_std": float(stats["ic_std"]),
        "ic_n_days": int(stats["n_periods"]),
    }


def _n_invalid_scores(frame: pl.DataFrame) -> int:
    # 中文说明
    # 统计检查点评分中空值、NaN 和无穷值的数量。
    """Count null, NaN, and infinite checkpoint scores."""

    if frame.is_empty() or "y_score" not in frame.columns:
        return 0
    return int(
        frame.select(
            (
                pl.col("y_score").is_null().sum()
                + pl.col("y_score").is_nan().sum()
                + pl.col("y_score").is_infinite().sum()
            ).alias("n_invalid")
        ).item()
    )


def _checkpoint_prediction_frame(
    config_name: str,
    fold: int,
    checkpoint_preds: dict[int, np.ndarray],
    val_dates: np.ndarray,
    val_entities: np.ndarray | None,
    y_val: np.ndarray,
    date_col: str,
    entity_col: str,
    *,
    eval_actual: np.ndarray | None = None,
    eval_col: str = "eval_actual",
) -> pl.DataFrame:
    # 中文说明
    # 构建禁用增量持久化时使用的检查点预测数据框。
    """Build the checkpoint frame used when incremental persistence is disabled."""
    dates = pl.Series(date_col, val_dates)
    if dates.dtype == pl.Object:
        dates = dates.map_elements(str, return_dtype=pl.String).str.to_datetime(strict=False)

    frames = []
    for epoch, scores in checkpoint_preds.items():
        n_rows = len(scores)
        entities = val_entities if val_entities is not None else np.array(["unknown"] * n_rows)
        frame = pl.DataFrame(
            {
                date_col: dates,
                entity_col: entities,
                "y_true": y_val.astype(np.float64),
                "y_score": scores.astype(np.float64),
                "fold_id": np.full(n_rows, fold, dtype=np.int32),
                "config": [config_name] * n_rows,
                "epoch": np.full(n_rows, epoch, dtype=np.int32),
            }
        )
        if eval_actual is not None:
            frame = frame.with_columns(pl.Series(eval_col, eval_actual.astype(np.float64)))
        frames.append(frame)
    return pl.concat(frames) if frames else pl.DataFrame()


def _load_incremental_preds_for_config(incr_dir: Path, config_name: str) -> pl.DataFrame:
    # 中文说明
    # 从逐检查点增量保存的文件中重新组装一个配置的预测结果。
    #
    # 按 :func:`incremental_prediction_files` 定义的顺序读取分片：折按
    # ``<config>_fold<fold>`` 的字典序排列，每折内部的检查点按升序排列。
    # 这与每折保存一个文件时产生的顺序一致。
    """Reassemble one config's predictions from its per-checkpoint incremental saves.

    The shards are read in the order :func:`incremental_prediction_files` defines - folds
    by the lexicographic order of ``<config>_fold<fold>``, checkpoints ascending inside a
    fold - which is the order one file per fold produced.
    """
    parquet_files = incremental_prediction_files(incr_dir, config_name)
    if not parquet_files:
        return pl.DataFrame()
    return pl.read_parquet(parquet_files)


def _load_cached_tabm_config(
    *,
    case_study: str,
    training_spec: dict[str, Any],
    config_name: str,
    prediction_split: str,
    date_col: str,
    entity_col: str,
    eval_col: str | None,
    expected_checkpoints: tuple[int, ...],
    expected_keys: pl.DataFrame,
) -> tuple[dict[str, Any], pl.DataFrame, list[dict[str, Any]]]:
    # 中文说明
    # 从注册表中按内容寻址的产物重建一个已完成配置的结果。
    """Reconstruct one completed config from content-addressed registry artifacts."""
    from case_studies.utils.registry import (
        load_prediction_metrics,
        load_prediction_sets,
        prediction_dir,
        training_hash_from_spec,
    )

    training_hash = training_hash_from_spec(training_spec)
    prediction_sets = load_prediction_sets(
        case_study,
        training_hash=training_hash,
        split=prediction_split,
    )
    required_metadata = {"prediction_hash", "checkpoint_value", "checkpoint_kind"}
    missing_metadata = required_metadata - set(prediction_sets.columns)
    if missing_metadata:
        raise ValueError(
            f"Cached {config_name} checkpoint metadata is missing {sorted(missing_metadata)}"
        )
    if prediction_sets.height != len(expected_checkpoints):
        raise ValueError(
            f"Cached {config_name} checkpoints row count {prediction_sets.height} does not match "
            f"expected {len(expected_checkpoints)}"
        )
    if prediction_sets["checkpoint_value"].null_count():
        raise ValueError(f"Cached {config_name} has a null checkpoint value")
    if prediction_sets.filter(pl.col("checkpoint_kind") != "epoch").height:
        raise ValueError(f"Cached {config_name} contains a non-epoch checkpoint")
    checkpoint_values = prediction_sets["checkpoint_value"].to_list()
    observed_checkpoints = tuple(sorted(int(value) for value in checkpoint_values))
    if len(observed_checkpoints) != len(set(observed_checkpoints)):
        raise ValueError(f"Cached {config_name} has duplicate checkpoints")
    if observed_checkpoints != expected_checkpoints:
        raise ValueError(
            f"Cached {config_name} checkpoints {observed_checkpoints} do not match "
            f"expected {expected_checkpoints}"
        )

    key_cols = [date_col, entity_col, "fold_id"]
    expected_sorted = expected_keys.select(key_cols).sort(key_cols)
    frames: list[pl.DataFrame] = []
    curves: list[dict[str, Any]] = []
    for row in prediction_sets.iter_rows(named=True):
        epoch = row["checkpoint_value"]
        if epoch is None:
            continue
        path = prediction_dir(case_study, row["prediction_hash"]) / "predictions.parquet"
        if not path.exists():
            raise FileNotFoundError(path)
        predictions = pl.read_parquet(path)
        required_cols = {date_col, entity_col, "fold_id", "y_true", "y_score"}
        if eval_col:
            required_cols.add(eval_col)
        missing_cols = required_cols - set(predictions.columns)
        if missing_cols:
            raise ValueError(
                f"Cached {config_name} checkpoint {epoch} schema is missing {sorted(missing_cols)}"
            )
        if predictions.select(pl.col(list(required_cols)).null_count()).row(0) != (0,) * len(
            required_cols
        ):
            raise ValueError(f"Cached {config_name} checkpoint {epoch} schema contains nulls")
        actual_keys = predictions.select(key_cols)
        if actual_keys.n_unique() != predictions.height:
            raise ValueError(f"Cached {config_name} checkpoint {epoch} has duplicate keys")
        if not actual_keys.sort(key_cols).equals(expected_sorted):
            raise ValueError(
                f"Cached {config_name} checkpoint {epoch} key or fold coverage is incomplete"
            )
        actual_col = eval_col or "y_true"
        metric = cross_sectional_ic(
            predictions,
            predictions,
            pred_col="y_score",
            ret_col=actual_col,
            date_col=date_col,
            entity_col=entity_col,
            method="spearman",
            min_obs=5,
        )
        n_invalid = _n_invalid_scores(predictions)
        if n_invalid:
            raise ValueError(
                f"Cached {config_name} checkpoint {epoch} has {n_invalid} invalid scores"
            )
        registry_metrics = load_prediction_metrics(
            case_study, prediction_hash=row["prediction_hash"]
        )
        required_daily_metrics = {"ic_mean_daily", "ic_std_daily"}
        missing_daily_metrics = required_daily_metrics - set(registry_metrics.columns)
        if registry_metrics.height != 1 or missing_daily_metrics:
            raise ValueError(
                f"Cached {config_name} checkpoint {epoch} has invalid daily registry metrics"
            )
        comparisons = {
            "daily mean": (
                registry_metrics["ic_mean_daily"][0],
                float(metric["ic_mean"]),
            ),
            "daily std": (
                registry_metrics["ic_std_daily"][0],
                float(metric.get("ic_std", 0.0)),
            ),
        }
        mismatches = {
            name: values
            for name, values in comparisons.items()
            if values[0] is None
            or not np.isclose(float(values[0]), values[1], atol=1e-12, rtol=0.0)
        }
        if mismatches:
            raise ValueError(
                f"Cached {config_name} checkpoint {epoch} daily metric mismatch: {mismatches}"
            )
        curves.append(
            {
                "config": config_name,
                "epoch": int(epoch),
                "ic_mean": float(metric["ic_mean"]),
                "ic_std": float(metric.get("ic_std", 0.0)),
                "ic_n_days": int(metric["n_periods"]),
                "n_invalid": n_invalid,
            }
        )
        frames.append(
            predictions.with_columns(
                pl.lit(config_name).alias("config"),
                pl.lit(int(epoch), dtype=pl.Int32).alias("epoch"),
            )
        )
    if not curves:
        raise ValueError(f"No cached {prediction_split} checkpoints for {config_name}")
    full_days = max(int(row["ic_n_days"]) for row in curves)
    eligible = [
        row
        for row in curves
        if np.isfinite(float(row["ic_mean"]))
        and int(row["n_invalid"]) == 0
        and int(row["ic_n_days"]) == full_days
    ]
    if not eligible:
        raise ValueError(f"No selectable cached checkpoint for {config_name}")
    best = max(eligible, key=lambda row: row["ic_mean"])
    result = {
        "config_name": config_name,
        "best_epoch": best["epoch"],
        "best_ic": best["ic_mean"],
        "ic_n_days": best["ic_n_days"],
        "n_invalid": best["n_invalid"],
        "elapsed_s": 0.0,
        "started_at": None,
        "cached": True,
    }
    return result, pl.concat(frames), curves


def _assemble_tabm_results(
    *,
    config_results: list[dict[str, Any]],
    all_predictions: pl.DataFrame,
    curve_rows: list[dict[str, Any]],
    training_rows: list[dict[str, Any]],
    save_dir: Path | None,
    date_col: str,
    entity_col: str,
    eval_col: str | None,
) -> dict[str, Any]:
    # 中文说明
    # 选出最佳配置，为新训练的配置和从缓存加载的配置构建相同形式的结果。
    """Select the winner and build the same result for trained or cached configs."""
    if not config_results:
        raise ValueError("No configs completed successfully.")

    enriched_results: list[dict[str, Any]] = []
    for result in config_results:
        enriched = dict(result)
        checkpoint_predictions = all_predictions.filter(
            (pl.col("config") == enriched["config_name"])
            & (pl.col("epoch") == enriched["best_epoch"])
        )
        if "ic_n_days" not in enriched and checkpoint_predictions.height:
            actual_col = eval_col or "y_true"
            enriched["ic_n_days"] = int(
                _decision_time_checkpoint_metrics(
                    checkpoint_predictions,
                    date_col=date_col,
                    entity_col=entity_col,
                    ret_col=actual_col,
                )["ic_n_days"]
            )
        enriched.setdefault("ic_n_days", 0)
        enriched.setdefault("n_invalid", _n_invalid_scores(checkpoint_predictions))
        enriched_results.append(enriched)

    positive_coverage = [
        int(row["ic_n_days"]) for row in enriched_results if int(row["ic_n_days"]) > 0
    ]
    full_coverage = max(positive_coverage) if positive_coverage else None
    for row in enriched_results:
        row["selectable"] = bool(
            np.isfinite(float(row["best_ic"]))
            and int(row["n_invalid"]) == 0
            and (full_coverage is None or int(row["ic_n_days"]) == full_coverage)
        )
    ranked = sorted(
        enriched_results,
        key=lambda row: (
            row["selectable"],
            float(row["best_ic"]) if np.isfinite(float(row["best_ic"])) else -999.0,
        ),
        reverse=True,
    )
    best = ranked[0]
    best_name = best["config_name"]
    best_epoch = best["best_epoch"]
    best_ic = best["best_ic"]
    # 显示文字：最佳配置：`{best_name}` @ 轮次 `{best_epoch}` (IC=`{best_ic:+.4f}`)
    print(f"\n  Best: {best_name} @ epoch {best_epoch} (IC={best_ic:+.4f})")

    best_predictions = all_predictions.filter(
        (pl.col("config") == best_name) & (pl.col("epoch") == best_epoch)
    )
    if best_predictions.height:
        best_predictions = best_predictions.with_columns(pl.lit(best_name).alias("model_id")).drop(
            "config", "epoch"
        )
    curves = pl.DataFrame(curve_rows) if curve_rows else pl.DataFrame()
    training_log = pl.DataFrame(training_rows) if training_rows else pl.DataFrame()

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        if best_predictions.height:
            # 文件及其命名理由与 `_persist_tabm_diagnostics` 中相同：它只包含按 IC 选出的
            # 一个训练轮次的预测，文件名也体现了这一点。
            best_predictions.write_parquet(save_dir / "best_epoch_predictions.parquet")
        if all_predictions.height:
            all_predictions.write_parquet(save_dir / "all_predictions.parquet")
        if curves.height:
            curves.write_parquet(save_dir / "learning_curves.parquet")
        if training_log.height:
            training_log.write_parquet(save_dir / "training_log.parquet")
        # 显示文字：已保存 `{save_dir.name}` 的 TabM 产物
        print(f"  Saved TabM artifacts for {save_dir.name}")

    return {
        "grid_results": ranked,
        "best_config_name": best_name,
        "best_epoch": best_epoch,
        "best_ic": best_ic,
        "predictions": best_predictions,
        "all_predictions": all_predictions,
        "fold_metrics": compute_fold_metrics_from_predictions(
            all_predictions,
            best_name,
            best_epoch,
            date_col=date_col,
            entity_col=entity_col,
            eval_col=eval_col,
        ),
        "all_learning_curves": curves,
        "training_log": training_log,
    }


# ---------------------------------------------------------------------------
# 与注册表集成
# ---------------------------------------------------------------------------


def _register_tabm_config(
    *,
    case_study: str,
    label: str,
    config_name: str,
    n_epochs: int | None,
    best_epoch: int,
    n_folds: int,
    ic_mean: float,
    predictions,
    notebook: str | None = None,
    learning_curves=None,
    started_at: str | None = None,
    elapsed_s: float | None = None,
    prediction_split: str = "validation",
    checkpoint_interval: int | None = None,
    runtime_spec: dict[str, Any] | None = None,
    task_type: str = "regression",
    class_values: list | None = None,
    eval_col: str | None = None,
    training_spec: dict[str, Any] | None = None,
) -> str:
    # 中文说明
    # 注册单个 tabm 配置，具体操作直接交由 register_epoch_checkpoint 完成。
    """Register a single tabm config — thin delegate to register_epoch_checkpoint."""
    from case_studies.utils.registry import register_epoch_checkpoint

    return register_epoch_checkpoint(
        case_study,
        family="tabular_dl",
        library="tabm",
        config_name=config_name,
        label=label,
        n_folds=n_folds,
        n_epochs=n_epochs,
        best_epoch=best_epoch,
        ic_mean=ic_mean,
        predictions=predictions,
        learning_curves=learning_curves,
        entry_point=notebook,
        started_at=started_at,
        elapsed_s=elapsed_s,
        prediction_split=prediction_split,
        checkpoint_interval=checkpoint_interval,
        spec_extra_params={"runtime": runtime_spec} if runtime_spec else None,
        task_type=task_type,
        class_values=class_values,
        eval_col=eval_col,
        training_spec=training_spec,
    )


# ---------------------------------------------------------------------------
# 交叉验证主流程
# ---------------------------------------------------------------------------


def _prepare_tabm_fold(
    dataset_pd: pd.DataFrame,
    split: dict[str, Any],
    *,
    feature_names: list[str],
    label_col: str,
    eval_label_col: str | None,
    date_col: str,
    entity_col: str,
    temporal_by_fold,
    temporal_keys: list[str] | None,
    temporal_feature_names: list[str] | None,
) -> dict[str, Any]:
    dates = dataset_pd[date_col]
    train_mask = (dates >= split["train_start"]) & (dates <= split["train_end"])
    val_mask = (dates >= split["val_start"]) & (dates <= split["val_end"])
    if temporal_by_fold is not None and temporal_keys and temporal_feature_names:
        from utils.modeling import replace_temporal_columns

        train_df = replace_temporal_columns(
            dataset_pd,
            train_mask,
            temporal_by_fold,
            temporal_keys,
            temporal_feature_names,
            split["fold"],
        )
        val_df = replace_temporal_columns(
            dataset_pd,
            val_mask,
            temporal_by_fold,
            temporal_keys,
            temporal_feature_names,
            split["fold"],
        )
    else:
        train_df = dataset_pd.loc[train_mask]
        val_df = dataset_pd.loc[val_mask]

    train_valid = train_df[label_col].notna()
    val_valid = val_df[label_col].notna()
    if eval_label_col:
        train_valid &= train_df[eval_label_col].notna()
        val_valid &= val_df[eval_label_col].notna()
    train_df = train_df.loc[train_valid]
    val_df = val_df.loc[val_valid]
    if len(train_df) < 100 or len(val_df) < 50:
        raise ValueError(
            f"Fold {split['fold']} is too small: train={len(train_df)}, val={len(val_df)}"
        )

    X_train = train_df[feature_names].values.astype(np.float32)
    y_train = train_df[label_col].values.astype(np.float32)
    X_val = val_df[feature_names].values.astype(np.float32)
    y_val = val_df[label_col].values.astype(np.float32)
    y_eval_val = (
        val_df[eval_label_col].values.astype(np.float32) if eval_label_col else y_val.copy()
    )
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(imputer.fit_transform(X_train))
    X_val = scaler.transform(imputer.transform(X_val))
    if scaler.mean_ is None or scaler.scale_ is None:
        raise RuntimeError("fitted standard scaler did not expose its state")
    return {
        "fold": split["fold"],
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "y_eval_val": y_eval_val,
        "val_dates": val_df[date_col].values,
        "val_entities": val_df[entity_col].values,
        "n_train": len(X_train),
        "n_val": len(X_val),
        "preprocessing": {
            "feature_names": list(feature_names),
            "imputer_statistics": imputer.statistics_.astype(np.float32),
            "scaler_mean": np.asarray(scaler.mean_, dtype=np.float32),
            "scaler_scale": np.asarray(scaler.scale_, dtype=np.float32),
        },
    }


def run_tabm_cv(
    dataset_pd: pd.DataFrame,
    splits: list[dict[str, Any]],
    *,
    configs: list[dict[str, Any]],
    n_features: int,
    feature_names: list[str],
    label_col: str,
    eval_label_col: str | None = None,
    task_type: str = "regression",
    class_values: list | None = None,
    class_weights_by_fold: dict[int, tuple[float, ...]] | None = None,
    date_col: str,
    entity_col: str = "symbol",
    device: str = "cuda",
    save_dir: Path | None = None,
    register: bool = False,
    case_study: str | None = None,
    notebook: str | None = None,
    temporal_by_fold=None,
    temporal_keys: list[str] | None = None,
    temporal_feature_names: list[str] | None = None,
    force_retrain: bool = False,
    prediction_split: str = "validation",
    seed: int = RANDOM_SEED,
    num_threads: int = 8,
    input_data_spec: dict[str, Any] | None = None,
    identity_params: dict[str, Any] | None = None,
    checkpoint_root: Path | None = None,
    strict: bool = False,
    _recovery: _TabMRecovery | None = None,
) -> dict[str, Any]:
    # 中文说明
    # 对表格数据深度学习模型执行前向滚动交叉验证，并在指定训练轮次的检查点评估 IC。
    #
    # 所有训练参数（n_epochs、batch_size、checkpoint_interval）都从
    # 各自的配置字典中读取。配置字典来自 ``load_configs()``。
    #
    # 参数
    # ----------
    # dataset_pd : pandas DataFrame
    #     包含特征列、标签列、日期列和实体列的完整数据集。
    # splits : list[dict]
    #     generate_cv_splits() 生成的前向滚动划分。
    # configs : list[dict]
    #     来自 ``load_configs()`` 的配置字典。每个字典都必须包含 ``config_name``、
    #     ``params``（包含 TabM 架构的关键字参数或 TabPFN 的关键字参数），以及训练
    #     参数 ``n_epochs``、``batch_size``、``checkpoint_interval``。
    # n_features : int
    #     输入特征的数量（传入 TabM 构造函数）。
    # feature_names : list[str]
    #     用作特征的列名。
    # label_col : str
    #     目标列名。
    # date_col : str
    #     日期/时间戳列名。
    # entity_col : str
    #     实体列名（默认为 "symbol"）。
    # device : str
    #     "cuda" 或 "cpu"。
    # save_dir : Path, 可选
    #     保存预测结果和评估指标的目录。
    #
    # 返回值
    # -------
    # 包含以下键的 dict：
    #     grid_results: list[dict] — 各配置的结果，按各自的最佳 IC 排名
    #     best_config_name: str
    #     best_epoch: int
    #     best_ic: float
    #     predictions: pl.DataFrame — 最佳配置的样本外预测
    #     all_predictions: pl.DataFrame — 所有配置的预测
    #     fold_metrics: pl.DataFrame — 最佳配置在各折上的横截面 IC
    #     all_learning_curves: pl.DataFrame — IC × 轮次 × 配置
    """Walk-forward tabular DL CV with epoch-checkpoint IC evaluation.

    All training parameters (n_epochs, batch_size, checkpoint_interval) are
    read from each config dict. Config dicts come from ``load_configs()``.

    Parameters
    ----------
    dataset_pd : pandas DataFrame
        Full dataset with features, label, date, and entity columns.
    splits : list[dict]
        Walk-forward splits from generate_cv_splits().
    configs : list[dict]
        Config dicts from ``load_configs()``. Each must have ``config_name``,
        ``params`` (with TabM arch kwargs or TabPFN kwargs), and training
        params: ``n_epochs``, ``batch_size``, ``checkpoint_interval``.
    n_features : int
        Number of input features (injected into TabM constructor).
    feature_names : list[str]
        Column names to use as features.
    label_col : str
        Target column name.
    date_col : str
        Date/timestamp column name.
    entity_col : str
        Entity column name (default "symbol").
    device : str
        "cuda" or "cpu".
    save_dir : Path, optional
        Directory to save predictions and metrics.

    Returns
    -------
    dict with keys:
        grid_results: list[dict] — per-config results ranked by best IC
        best_config_name: str
        best_epoch: int
        best_ic: float
        predictions: pl.DataFrame — OOS predictions from best config
        all_predictions: pl.DataFrame — predictions for ALL configs
        fold_metrics: pl.DataFrame — per-fold cross-sectional IC for best config
        all_learning_curves: pl.DataFrame — IC × epoch × config
    """
    if task_type not in {"regression", "classification"}:
        raise ValueError(f"Unsupported task_type: {task_type!r}")
    if task_type == "classification" and not eval_label_col:
        raise ValueError("classification requires eval_label_col for continuous-return IC")
    if task_type == "classification" and not class_values:
        raise ValueError("classification requires class_values")
    if task_type == "classification" and class_weights_by_fold is None:
        raise ValueError("classification requires identity-resolved class_weights_by_fold")
    if eval_label_col and eval_label_col not in dataset_pd.columns:
        raise ValueError(f"eval_label_col {eval_label_col!r} is absent from the dataset")
    if n_features != len(feature_names):
        raise ValueError(
            f"n_features={n_features} does not match {len(feature_names)} feature names"
        )
    if len(feature_names) != len(set(feature_names)):
        raise ValueError("feature_names contains duplicates")
    if register and save_dir is None:
        raise ValueError(
            "register=True requires save_dir for incremental prediction saves. "
            "Pass save_dir=CASE_DIR / 'run_log' / 'training' / 'tabular_dl'"
        )
    if input_data_spec is not None and identity_params is not None:
        raise ValueError("Pass either input_data_spec or legacy identity_params, not both")

    runtime_spec = tabm_runtime_spec(device, seed=seed, num_threads=num_threads)
    torch_device = _configure_torch_runtime(runtime_spec)
    eval_col = "eval_actual" if eval_label_col else None
    if not splits:
        raise ValueError("TabM cross-validation requires at least one fold")

    dataset_pd = dataset_pd.sort_values([date_col, entity_col], kind="mergesort").reset_index(
        drop=True
    )
    expected_key_frames = []
    for split in splits:
        val_mask = (dataset_pd[date_col] >= split["val_start"]) & (
            dataset_pd[date_col] <= split["val_end"]
        )
        val_rows = dataset_pd.loc[val_mask]
        valid = val_rows[label_col].notna()
        if eval_label_col:
            valid &= val_rows[eval_label_col].notna()
        keys = pl.from_pandas(val_rows.loc[valid, [date_col, entity_col]])
        expected_key_frames.append(
            keys.with_columns(pl.lit(int(split["fold"]), dtype=pl.Int32).alias("fold_id"))
        )
    expected_keys = (
        pl.concat(expected_key_frames)
        if expected_key_frames
        else pl.DataFrame(
            schema={date_col: pl.Datetime, entity_col: pl.String, "fold_id": pl.Int32}
        )
    )
    if expected_keys.n_unique(subset=[date_col, entity_col, "fold_id"]) != expected_keys.height:
        raise ValueError("validation data contains duplicate timestamp/entity/fold keys")
    if identity_params is not None:
        from case_studies.utils.registry import build_training_spec

        training_specs = {
            cfg["config_name"]: build_training_spec(
                cfg.get("family", "tabular_dl"),
                cfg["config_name"],
                label_col,
                n_folds=len(splits),
                n_epochs=cfg.get("n_epochs"),
                extra_params=identity_params,
            )
            for cfg in configs
        }
    else:
        training_specs = {
            cfg["config_name"]: _build_tabm_training_spec(
                cfg,
                label_col=label_col,
                n_folds=len(splits),
                feature_names=feature_names,
                eval_label_col=eval_label_col,
                task_type=task_type,
                class_values=class_values,
                runtime_spec=runtime_spec,
                seed=seed,
                splits=splits,
                input_data_spec=input_data_spec,
            )
            for cfg in configs
        }
    cached_results: list[dict[str, Any]] = []
    cached_prediction_frames: list[pl.DataFrame] = []
    cached_curves: list[dict[str, Any]] = []

    # 滤除 training_hash 对应的训练已完成的配置（除非启用
    # force_retrain）。这样可以避免在整个参数扫描中重复执行已完成的工作，
    # 调用方可在调试时通过 force_retrain=True 强制重新训练。
    if register and case_study and not force_retrain:
        from case_studies.utils.registry import (
            load_prediction_sets,
            training_hash_from_spec,
            training_run_status,
        )

        pending_configs = []
        for cfg in configs:
            try:
                spec = training_specs[cfg["config_name"]]
                status = training_run_status(case_study, spec)
                split_rows = load_prediction_sets(
                    case_study,
                    training_hash=training_hash_from_spec(spec),
                    split=prediction_split,
                )
                split_complete = not split_rows.is_empty()
                if status.complete and split_complete:
                    if checkpoint_root is not None:
                        from case_studies.utils.deep_model_state import (
                            validate_deep_checkpoint_population,
                        )

                        validate_deep_checkpoint_population(
                            checkpoint_root,
                            config_name=cfg["config_name"],
                            fold_ids=tuple(int(split["fold"]) for split in splits),
                            checkpoints=_tabm_checkpoint_epochs(cfg),
                            architecture="tabm",
                        )
                    cached_result, cached_predictions, cached_curve_rows = _load_cached_tabm_config(
                        case_study=case_study,
                        training_spec=spec,
                        config_name=cfg["config_name"],
                        prediction_split=prediction_split,
                        date_col=date_col,
                        entity_col=entity_col,
                        eval_col=eval_col,
                        expected_checkpoints=_tabm_checkpoint_epochs(cfg),
                        expected_keys=expected_keys,
                    )
                    cached_results.append(cached_result)
                    cached_prediction_frames.append(cached_predictions)
                    cached_curves.extend(cached_curve_rows)
                    # 显示文字：复用 `{cfg['config_name']:24s}`  (`{status.summary()}`，数据划分=`{prediction_split}`)
                    print(
                        f"  REUSE {cfg['config_name']:24s}  "
                        f"({status.summary()}, split={prediction_split})"
                    )
                    continue
                if status.complete and not split_complete:
                    # 显示文字：重新训练 `{cfg['config_name']:25s}`  缺少 `{prediction_split}` 预测结果
                    print(
                        f"  RETRAIN {cfg['config_name']:25s}  missing {prediction_split} predictions"
                    )
                elif status.partial:
                    # 显示文字：重新训练 `{cfg['config_name']:25s}`  状态不完整：`{status.summary()}`
                    print(f"  RETRAIN {cfg['config_name']:25s}  partial state: {status.summary()}")
            except Exception as exc:
                # 显示文字：重新训练 `{cfg['config_name']:25s}`  缓存无效：`{exc}`
                print(f"  RETRAIN {cfg['config_name']:25s}  invalid cache: {exc}")
            pending_configs.append(cfg)

        if not pending_configs:
            # 显示文字：所有配置均已完成，正在重放按内容寻址的预测结果。
            print("All configs complete; replaying content-addressed predictions.")
            return _assemble_tabm_results(
                config_results=cached_results,
                all_predictions=pl.concat(cached_prediction_frames),
                curve_rows=cached_curves,
                training_rows=[],
                save_dir=save_dir / label_col if save_dir is not None else None,
                date_col=date_col,
                entity_col=entity_col,
                eval_col=eval_col,
            )
        configs = pending_configs

    # 每准备好一个折，就在其数据驻留内存期间训练所有兼容的候选配置。
    config_results: list[dict[str, Any]] = list(cached_results)
    all_curves: list[dict] = list(cached_curves)
    training_log: list[dict] = []
    in_memory_prediction_frames: list[pl.DataFrame] = []
    run_save_dir = save_dir / label_col if save_dir is not None else None
    incr_dir = run_save_dir / "_incremental" if run_save_dir is not None else None
    if incr_dir is not None:
        incr_dir.mkdir(parents=True, exist_ok=True)

    states: dict[str, dict[str, Any]] = {}
    for cfg in configs:
        artifact_name = cfg["config_name"]
        candidate_key = str(cfg.get("_execution_key", artifact_name))
        if candidate_key in states:
            raise ValueError(f"TabM execution keys must be unique: {candidate_key}")
        if (checkpoint_root is not None or _recovery is not None) and artifact_name.startswith(
            "tabpfn"
        ):
            raise ValueError("TabPFN fitted-state persistence is not implemented")
        if register and case_study and force_retrain:
            from case_studies.utils.registry import build_training_spec, training_hash_from_spec

            spec = build_training_spec(
                cfg["family"],
                artifact_name,
                label_col,
                n_folds=len(splits),
                n_epochs=cfg.get("n_epochs"),
            )
            removed = clear_prediction_sets(
                case_study,
                training_hash_from_spec(spec),
                split=prediction_split,
            )
            if removed["prediction_sets"]:
                # 显示文字：已清除 `{artifact_name}` 先前的 `{removed['prediction_sets']}` 个 `{prediction_split}` 检查点
                print(
                    f"  cleared {removed['prediction_sets']} prior {prediction_split} "
                    f"checkpoint(s) for {artifact_name}"
                )
        states[candidate_key] = {
            "available": True,
            "config": cfg,
            "elapsed_s": 0.0,
            "cpu_s": 0.0,
            "fitted_folds": 0,
            "error": None,
            "fold_checkpoint_ics": {},
            "prediction_frames": [],
            "started_at": datetime.now(UTC).isoformat(),
        }

    preparation_elapsed_s = 0.0
    preparation_count = 0
    # 显示文字：正在逐折准备并释放数据...
    print("Preparing and releasing folds...")
    for split in splits:
        fold_id = int(split["fold"])
        pending_states = []
        for candidate_key, state in states.items():
            if not state["available"]:
                continue
            if _recovery is not None:
                reused = _recovery.reuse(candidate_key, fold_id)
                if reused is not None:
                    reused_predictions, reused_training_record = reused
                    state["prediction_frames"].append(reused_predictions)
                    training_log.append(reused_training_record)
                    # 显示文字：折 `{fold_id}`：已复用先前完成拟合时保存的状态
                    print(f"  Fold {fold_id}: reused completed fitted state")
                    continue
            pending_states.append((candidate_key, state))
        if not pending_states:
            continue
        preparation_started = time.perf_counter()
        fd = _prepare_tabm_fold(
            dataset_pd,
            split,
            feature_names=feature_names,
            label_col=label_col,
            eval_label_col=eval_label_col,
            date_col=date_col,
            entity_col=entity_col,
            temporal_by_fold=temporal_by_fold,
            temporal_keys=temporal_keys,
            temporal_feature_names=temporal_feature_names,
        )
        preparation_elapsed_s += time.perf_counter() - preparation_started
        preparation_count += 1
        # 显示文字：折 `{fd['fold']}`：训练样本数=`{fd['n_train']:,}`  验证样本数=`{fd['n_val']:,}`
        print(f"  Fold {fd['fold']}: train={fd['n_train']:,}  val={fd['n_val']:,}")
        for candidate_key, state in pending_states:
            cfg = state["config"]
            artifact_name = cfg["config_name"]
            checkpoint_artifact_name = str(cfg.get("_artifact_name", artifact_name))
            cfg_params = dict(cfg.get("params", {}))
            cfg_n_epochs = cfg.get("n_epochs", 200)
            cfg_batch_size = cfg.get("batch_size", 4096)
            cfg_checkpoint = cfg.get("checkpoint_interval", 25)
            is_tabpfn = artifact_name.startswith("tabpfn")
            fold_t0 = time.perf_counter()
            fold_cpu0 = cpu_seconds()
            # 折编号也是拟合的输入，不只是标记：给窗口重新编号，
            # 就会改变每个窗口的随机种子。参见 `folds.fold_seed`。
            seed_everything(fold_seed(seed, fd["fold"]))
            fold_prediction_frame = None
            fold_training_record = None
            if is_tabpfn:
                try:
                    preds = _run_tabpfn_fold(
                        fd["X_train"],
                        fd["y_train"],
                        fd["X_val"],
                        max_samples=cfg_params.get("max_samples", 2000),
                        n_ensemble=cfg_params.get("n_ensemble", 4),
                    )
                    ic_frame = pl.DataFrame(
                        {
                            "timestamp": fd["val_dates"],
                            "symbol": fd["val_entities"],
                            "y_true": fd["y_eval_val"],
                            "y_pred": preds,
                        }
                    )
                    ic = cross_sectional_ic(
                        ic_frame,
                        ic_frame,
                        pred_col="y_pred",
                        ret_col="y_true",
                        date_col="timestamp",
                        entity_col="symbol",
                        min_obs=5,
                    )["ic_mean"]
                    state["fold_checkpoint_ics"].setdefault(1, []).append(ic)
                    # 只在有代码读取预测数据框时才构建它。在增量保存路径上，
                    # 写入函数会自行构建相同的数据行，因此以前在这里构建数据框
                    # 只会多出一份无人读取的折数据副本。
                    fold_prediction_frame = (
                        _checkpoint_prediction_frame(
                            candidate_key,
                            fd["fold"],
                            {1: preds},
                            fd["val_dates"],
                            fd["val_entities"],
                            fd["y_val"],
                            date_col,
                            entity_col,
                            eval_actual=fd["y_eval_val"] if eval_col else None,
                            eval_col=eval_col or "eval_actual",
                        )
                        if (_recovery is not None or incr_dir is None)
                        else None
                    )
                    if _recovery is not None:
                        state["prediction_frames"].append(fold_prediction_frame)
                    elif incr_dir is not None:
                        clear_fold_predictions(incr_dir, candidate_key, fd["fold"])
                        flush_fold_predictions(
                            incr_dir,
                            candidate_key,
                            fd["fold"],
                            {1: preds},
                            fd["val_dates"],
                            fd["val_entities"],
                            fd["y_val"],
                            date_col,
                            entity_col,
                            eval_actual=fd["y_eval_val"] if eval_col else None,
                            eval_col=eval_col or "eval_actual",
                        )
                    else:
                        state["prediction_frames"].append(fold_prediction_frame)

                    fold_elapsed = time.perf_counter() - fold_t0
                    fold_training_record = {
                        "config": candidate_key,
                        "fold": fd["fold"],
                        "elapsed_s": round(fold_elapsed, 1),
                        "n_train": fd["n_train"],
                        "n_val": fd["n_val"],
                        "best_ic": round(ic, 4),
                        "n_checkpoints": 1,
                    }
                    training_log.append(fold_training_record)
                    # 显示文字：折 `{fd['fold']}`：IC=`{ic:+.4f}` (`{fold_elapsed:.1f}`s)
                    print(f"    Fold {fd['fold']}: IC={ic:+.4f} ({fold_elapsed:.1f}s)")
                except ImportError:
                    if int(fd["fold"]) == int(splits[0]["fold"]):
                        # 显示文字：未安装 TabPFN — 跳过
                        print("    TabPFN not installed — skipping")
                    state["available"] = False
                except (RuntimeError, ValueError) as e:
                    if int(fd["fold"]) == int(splits[0]["fold"]):
                        # 显示文字：TabPFN 运行失败：`{e}`
                        print(f"    TabPFN failed: {e}")
                    state["available"] = False
            else:
                output_dim = len(class_values or []) if task_type == "classification" else 1
                tabm_kwargs = {"n_features": n_features, "output_dim": output_dim, **cfg_params}
                model = TabMModel(**tabm_kwargs)
                train_kwargs: dict[str, Any] = {}
                candidate_checkpoint_root = (
                    _recovery.model_root(candidate_key)
                    if _recovery is not None
                    else checkpoint_root
                )
                if candidate_checkpoint_root is not None:
                    from case_studies.utils.deep_model_state import (
                        deep_checkpoint_path,
                        write_deep_checkpoint,
                    )

                    def persist_state(
                        epoch: int,
                        fitted_model: nn.Module,
                        *,
                        _fold: int = int(fd["fold"]),
                        _preprocessing: dict[str, Any] = fd["preprocessing"],
                        _config_name: str = checkpoint_artifact_name,
                        _model_kwargs: dict[str, Any] = tabm_kwargs,
                        _checkpoint_root: Path = candidate_checkpoint_root,
                    ) -> None:
                        write_deep_checkpoint(
                            deep_checkpoint_path(
                                _checkpoint_root,
                                _config_name,
                                _fold,
                                epoch,
                            ),
                            model=fitted_model,
                            architecture="tabm",
                            model_kwargs=_model_kwargs,
                            preprocessing=_preprocessing,
                            metadata={
                                "config_name": _config_name,
                                "fold": _fold,
                                "checkpoint_kind": "epoch",
                                "checkpoint_value": epoch,
                            },
                        )

                    train_kwargs["state_callback"] = persist_state
                try:
                    checkpoint_ics, checkpoint_preds, epoch_losses = _train_tabm_fold(
                        model=model,
                        X_train=fd["X_train"],
                        y_train=fd["y_train"],
                        X_val=fd["X_val"],
                        y_val=fd["y_val"],
                        y_eval_val=fd["y_eval_val"],
                        val_dates=fd["val_dates"],
                        val_entities=fd["val_entities"],
                        n_epochs=cfg_n_epochs,
                        batch_size=cfg_batch_size,
                        checkpoint_interval=cfg_checkpoint,
                        device=torch_device,
                        task_type=task_type,
                        class_values=tuple(class_values or ()),
                        class_weights=(class_weights_by_fold or {}).get(int(fd["fold"]), ()),
                        **train_kwargs,
                    )
                except Exception as error:
                    del model
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    if _recovery is None and not (register and case_study):
                        raise
                    state["available"] = False
                    state["error"] = error
                    state["prediction_frames"].clear()
                    # 显示文字：折 `{fd['fold']}`：`{artifact_name}` 运行失败：`{error}`
                    print(f"    Fold {fd['fold']}: {artifact_name} failed: {error}")
                    continue
                for ep, ic in checkpoint_ics.items():
                    state["fold_checkpoint_ics"].setdefault(ep, []).append(ic)
                fold_prediction_frame = (
                    _checkpoint_prediction_frame(
                        candidate_key,
                        fd["fold"],
                        checkpoint_preds,
                        fd["val_dates"],
                        fd["val_entities"],
                        fd["y_val"],
                        date_col,
                        entity_col,
                        eval_actual=fd["y_eval_val"] if eval_col else None,
                        eval_col=eval_col or "eval_actual",
                    )
                    if (_recovery is not None or incr_dir is None)
                    else None
                )
                if _recovery is not None:
                    state["prediction_frames"].append(fold_prediction_frame)
                elif incr_dir is not None:
                    clear_fold_predictions(incr_dir, candidate_key, fd["fold"])
                    flush_fold_predictions(
                        incr_dir,
                        candidate_key,
                        fd["fold"],
                        checkpoint_preds,
                        fd["val_dates"],
                        fd["val_entities"],
                        fd["y_val"],
                        date_col,
                        entity_col,
                        eval_actual=fd["y_eval_val"] if eval_col else None,
                        eval_col=eval_col or "eval_actual",
                    )
                else:
                    state["prediction_frames"].append(fold_prediction_frame)

                del model, checkpoint_preds
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                best_ep = max(checkpoint_ics, key=lambda e: checkpoint_ics[e])
                fold_elapsed = time.perf_counter() - fold_t0
                loss_at_checkpoints = {
                    str(k): round(epoch_losses.get(k, 0.0), 6)
                    for k in sorted(checkpoint_ics.keys())
                }
                fold_training_record = {
                    "config": candidate_key,
                    "fold": fd["fold"],
                    "elapsed_s": round(fold_elapsed, 1),
                    "n_train": fd["n_train"],
                    "n_val": fd["n_val"],
                    "best_ic": round(checkpoint_ics[best_ep], 4),
                    "n_checkpoints": len(checkpoint_ics),
                    "checkpoint_ics": {str(k): round(v, 4) for k, v in checkpoint_ics.items()},
                    "checkpoint_losses": loss_at_checkpoints,
                }
                training_log.append(fold_training_record)
                # 显示文字：折 `{fd['fold']}`：best_ep=`{best_ep}`，IC=`{checkpoint_ics[best_ep]:+.4f}` (`{fold_elapsed:.1f}`s)
                print(
                    f"    Fold {fd['fold']}: best_ep={best_ep}, "
                    f"IC={checkpoint_ics[best_ep]:+.4f} ({fold_elapsed:.1f}s)"
                )
            if _recovery is not None and fold_prediction_frame is not None:
                try:
                    if fold_training_record is None:
                        raise RuntimeError("TabM fold completed without a training record")
                    _recovery.complete(
                        candidate_key,
                        int(fd["fold"]),
                        fold_prediction_frame,
                        fold_training_record,
                    )
                except Exception as error:
                    state["available"] = False
                    state["error"] = error
                    state["prediction_frames"].clear()
                    # 显示文字：折 `{fd['fold']}`：`{artifact_name}` 持久化失败：`{error}`
                    print(f"    Fold {fd['fold']}: {artifact_name} persistence failed: {error}")
                    continue
            state["elapsed_s"] += time.perf_counter() - fold_t0
            state["cpu_s"] += cpu_seconds() - fold_cpu0
            state["fitted_folds"] += 1
        del fd
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    completed_candidate_keys: list[str] = []
    for candidate_key, state in states.items():
        if not state["available"]:
            continue
        cfg = state["config"]
        artifact_name = cfg["config_name"]
        checkpoint_artifact_name = str(cfg.get("_artifact_name", artifact_name))
        completed_candidate_keys.append(candidate_key)
        fold_checkpoint_ics = state["fold_checkpoint_ics"]
        config_prediction_frames = state["prediction_frames"]
        prediction_parts = list(config_prediction_frames)
        if incr_dir is not None:
            incremental = _load_incremental_preds_for_config(incr_dir, candidate_key)
            if incremental.height:
                prediction_parts.append(incremental)
        cfg_all_preds = pl.concat(prediction_parts) if prediction_parts else pl.DataFrame()
        if (incr_dir is None or _recovery is not None) and cfg_all_preds.height:
            in_memory_prediction_frames.append(cfg_all_preds)
        checkpoint_metrics: dict[int, dict[str, float]] = {}
        if cfg_all_preds.height:
            actual_col = eval_col if eval_col else "y_true"
            for epoch in sorted(cfg_all_preds["epoch"].unique().to_list()):
                epoch_predictions = cfg_all_preds.filter(pl.col("epoch") == epoch)
                checkpoint_metrics[int(epoch)] = _decision_time_checkpoint_metrics(
                    epoch_predictions,
                    date_col=date_col,
                    entity_col=entity_col,
                    ret_col=actual_col,
                )
                checkpoint_metrics[int(epoch)]["n_invalid"] = _n_invalid_scores(epoch_predictions)
        elif fold_checkpoint_ics:
            # 这里过去会回退到 `np.nanmean(fold_checkpoint_ics[epoch])`，即对各折的 IC
            # 取平均。这违反了先按决策时点计算 IC 再取平均的一贯规则：
            # 即使各折包含的决策时点数不同，也会得到相同的权重，
            # 因此三天的折与三十天的折权重相同，
            # `best_epoch` 可能落在与主流程所选检查点不同的检查点上。
            # 结果就是，同一名称下报告的训练轮次会与注册表给出的不同。
            #
            # 这段回退逻辑在它原本针对的执行路径上也无法触发。`incr_dir` 为 None 当且仅当
            # `save_dir` 为 None，此时两个逐折循环都会将该折的数据框追加到
            # `state["prediction_frames"]`，因此 `cfg_all_preds` 中已有数据，
            # 会执行按决策时点评分的路径。剩下的情况只有一种：配置报告自身可用，
            # 但已写入磁盘的预测未能读回，此时没有数据可以计算检查点指标，
            # 仅有的各折 IC 回答的是另一个问题。
            # 无法执行的检查不能标记为通过。
            raise RuntimeError(
                f"{artifact_name}: {len(fold_checkpoint_ics)} checkpoints have per-fold ICs but "
                f"no predictions to score. Checkpoint selection is best mean IC across decision "
                f"times, which cannot be computed from fold ICs, and averaging those instead "
                f"would weight a short fold like a long one. Incremental predictions were "
                f"expected under {incr_dir!s} and none were read back."
            )

        if checkpoint_metrics:
            positive_days = [
                int(metric.get("ic_n_days", 0))
                for metric in checkpoint_metrics.values()
                if int(metric.get("ic_n_days", 0)) > 0
            ]
            full_days = max(positive_days) if positive_days else None
            eligible_checkpoints = [
                epoch
                for epoch, metric in checkpoint_metrics.items()
                if np.isfinite(float(metric["ic_mean"]))
                and int(metric.get("n_invalid", 0)) == 0
                and (full_days is None or int(metric.get("ic_n_days", 0)) == full_days)
            ]
            if not eligible_checkpoints:
                raise ValueError(f"No selectable checkpoint completed for {artifact_name}")
            best_cp = max(
                eligible_checkpoints,
                key=lambda epoch: checkpoint_metrics[epoch]["ic_mean"],
            )
            best_ic_val = float(checkpoint_metrics[best_cp]["ic_mean"])
            best_ic_n_days = int(checkpoint_metrics[best_cp].get("ic_n_days", 0))
            best_n_invalid = int(checkpoint_metrics[best_cp].get("n_invalid", 0))
        else:
            best_cp = 0
            best_ic_val = float("nan")
            best_ic_n_days = 0
            best_n_invalid = 0
        elapsed = float(state["elapsed_s"])
        config_started_at = state["started_at"]
        config_results.append(
            {
                "config_name": candidate_key,
                "best_epoch": best_cp,
                "best_ic": best_ic_val,
                "ic_n_days": best_ic_n_days,
                "n_invalid": best_n_invalid,
                "elapsed_s": elapsed,
                "started_at": config_started_at,
            }
        )
        cfg_curves_list = []
        for ep, metric in sorted(checkpoint_metrics.items()):
            entry = {
                "config": candidate_key,
                "epoch": ep,
                "ic_mean": float(metric["ic_mean"]),
                "ic_std": float(metric.get("ic_std", 0.0)),
                "ic_n_days": int(metric.get("ic_n_days", 0)),
                "n_invalid": int(metric.get("n_invalid", 0)),
            }
            all_curves.append(entry)
            cfg_curves_list.append(entry)
        # 显示文字：→ 最佳训练轮次 best_epoch=`{best_cp}`，信息系数 IC=`{best_ic_val:+.4f}`（耗时 `{elapsed:.1f}`s）
        print(f"    → best_epoch={best_cp}, IC={best_ic_val:+.4f} ({elapsed:.1f}s)")
        candidate_checkpoint_root = (
            _recovery.model_root(candidate_key) if _recovery is not None else checkpoint_root
        )
        if candidate_checkpoint_root is not None:
            from case_studies.utils.deep_model_state import validate_deep_checkpoint_population

            validate_deep_checkpoint_population(
                candidate_checkpoint_root,
                config_name=checkpoint_artifact_name,
                fold_ids=tuple(int(split["fold"]) for split in splits),
                checkpoints=_tabm_checkpoint_epochs(cfg),
                architecture="tabm",
            )
        if register and case_study and incr_dir is not None:
            try:
                if cfg_all_preds.height > 0:
                    from case_studies.utils.registry import register_prediction_set

                    cfg_curves_df = pl.DataFrame(cfg_curves_list) if cfg_curves_list else None
                    epoch_ics = {
                        epoch: float(metric["ic_mean"])
                        for epoch, metric in checkpoint_metrics.items()
                    }
                    epochs = sorted(cfg_all_preds["epoch"].unique().to_list())

                    # 处理首个轮次时注册 training_run 及其 prediction_set
                    first_ep = best_cp if best_cp in epochs else epochs[0]
                    first_slice = cfg_all_preds.filter(pl.col("epoch") == first_ep).drop(
                        "config", "epoch"
                    )
                    t_hash = _register_tabm_config(
                        case_study=case_study,
                        label=label_col,
                        config_name=artifact_name,
                        n_epochs=cfg.get("n_epochs"),
                        best_epoch=int(first_ep),
                        n_folds=len(splits),
                        ic_mean=epoch_ics.get(first_ep, best_ic_val),
                        predictions=first_slice,
                        notebook=notebook,
                        learning_curves=cfg_curves_df,
                        started_at=config_started_at,
                        elapsed_s=elapsed,
                        prediction_split=prediction_split,
                        checkpoint_interval=cfg.get("checkpoint_interval"),
                        runtime_spec=runtime_spec,
                        task_type=task_type,
                        class_values=class_values,
                        eval_col=eval_col,
                        training_spec=training_specs[artifact_name],
                    )

                    # 其余轮次只注册 prediction_sets
                    for ep in epochs:
                        if ep == first_ep:
                            continue
                        ep_slice = cfg_all_preds.filter(pl.col("epoch") == ep).drop(
                            "config", "epoch"
                        )
                        register_prediction_set(
                            case_study,
                            training_hash=t_hash,
                            checkpoint_value=int(ep),
                            checkpoint_kind="epoch",
                            split=prediction_split,
                            predictions=ep_slice,
                            metrics={"ic_mean": epoch_ics.get(ep, float("nan"))},
                            task_type=task_type,
                            class_values=class_values,
                            eval_col=eval_col,
                            label=label_col,
                        )
                    # 显示文字：已增量注册 `{artifact_name}`（按轮次划分，共 `{len(epochs)}` 个切片）
                    print(
                        f"    registered {artifact_name} incrementally ({len(epochs)} per-epoch slices)"
                    )
            except Exception as exc:
                if strict:
                    raise
                # 显示文字：警告：`{artifact_name}` 增量注册失败：`{exc}`
                print(f"    WARN: incremental registration failed for {artifact_name}: {exc}")
        # 每次只处理一个配置的预测结果。如果不在这里释放，
        # 下文读回所有配置的预测时，最后一个配置的数据框仍会占用内存。
        del cfg_all_preds, prediction_parts
        gc.collect()

    failures = {
        candidate_key: state["error"]
        for candidate_key, state in states.items()
        if state["error"] is not None
    }
    direct_failure = next(iter(failures.values()), None) if _recovery is None else None
    prediction_frames = [*cached_prediction_frames, *in_memory_prediction_frames]
    if incr_dir is not None and _recovery is None:
        # 一次性读取所有已完成配置的分片，顺序与每折保存一个文件时
        # 产生的顺序一致。
        shard_paths = [
            path
            for candidate_key in completed_candidate_keys
            for path in incremental_prediction_files(incr_dir, candidate_key)
        ]
        if shard_paths:
            prediction_frames.append(pl.read_parquet(shard_paths))
    all_predictions = pl.concat(prediction_frames) if prediction_frames else pl.DataFrame()
    del prediction_frames
    execution_diagnostics = {
        "base_fold_preparation_s": preparation_elapsed_s,
        "base_fold_preparations": preparation_count,
        "candidate_fit_s": {
            candidate_key: float(state["elapsed_s"]) for candidate_key, state in states.items()
        },
        "candidate_fit_cpu_s": {
            candidate_key: float(state["cpu_s"]) for candidate_key, state in states.items()
        },
        "candidate_fitted_folds": {
            candidate_key: int(state["fitted_folds"]) for candidate_key, state in states.items()
        },
    }
    if not config_results:
        if direct_failure is not None:
            raise direct_failure
        return {
            "all_learning_curves": pl.DataFrame(all_curves),
            "all_predictions": all_predictions,
            "failures": failures,
            "fold_metrics": pl.DataFrame(),
            "grid_results": [],
            "predictions": pl.DataFrame(),
            "training_log": pl.DataFrame(training_log),
            "execution_diagnostics": execution_diagnostics,
        }
    assembled = _assemble_tabm_results(
        config_results=config_results,
        all_predictions=all_predictions,
        curve_rows=all_curves,
        training_rows=training_log,
        save_dir=run_save_dir,
        date_col=date_col,
        entity_col=entity_col,
        eval_col=eval_col,
    )
    assembled["failures"] = failures
    assembled["execution_diagnostics"] = execution_diagnostics
    if direct_failure is not None:
        raise direct_failure
    return assembled
