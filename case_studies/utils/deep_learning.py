# 中文说明
# 第 13 章案例研究模板共用的深度学习流水线基础设施。
#
# 提供以下功能：
# - create_model()：用于创建 PyTorch 深度学习模型的工厂函数（nlinear、lstm、patchtst、tcn）
# - run_dl_cv()：执行步进式交叉验证，并在指定训练轮次的检查点评估 IC
#
# 截面 IC 由
# ``ml4t.diagnostic.metrics.cross_sectional_ic`` 计算，输入为包含以下列的 Polars 数据帧：
# (date, symbol, y_true, y_pred)。
#
# 用法：
#     from case_studies.utils.deep_learning import run_dl_cv
#     from utils.modeling import load_configs
#
#     dl_configs = load_configs("etfs", "fwd_ret_21d", "deep_learning")
#     result = run_dl_cv(dataset_pd, splits, configs=dl_configs,
#                        n_features=44, feature_names=..., label_col=...)
"""Shared deep learning pipeline infrastructure for Ch13 case study templates.

Provides:
- create_model(): Factory for PyTorch DL architectures (nlinear, lstm, patchtst, tcn)
- run_dl_cv(): Walk-forward CV with epoch-checkpoint IC evaluation

Cross-sectional IC computation is delegated to
``ml4t.diagnostic.metrics.cross_sectional_ic`` against polars frames of
(date, symbol, y_true, y_pred).

Usage:
    from case_studies.utils.deep_learning import run_dl_cv
    from utils.modeling import load_configs

    dl_configs = load_configs("etfs", "fwd_ret_21d", "deep_learning")
    result = run_dl_cv(dataset_pd, splits, configs=dl_configs,
                       n_features=44, feature_names=..., label_col=...)
"""

from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
import yaml
from ml4t.diagnostic.metrics import cross_sectional_ic
from torch.utils.data import DataLoader

from case_studies.research.identity import ResolvedSpec
from case_studies.research.models import ModelRun
from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.cv_results import (
    assemble_cv_result,
    combine_cv_results,
    rebuild_cv_result_from_registry,
)
from case_studies.utils.folds import fold_seed
from case_studies.utils.registry.store import (
    _save_parquet,
    clear_fold_predictions,
    flush_fold_predictions,
    flush_fold_training_log,
    incremental_prediction_shards,
)
from case_studies.utils.runtime import cpu_seconds, source_commit
from case_studies.utils.sequence_dataset import (
    GAP_MASK_FEATURES,
    GAP_POLICY_ID,
    FoldSequenceDataset,
    collate_sequences,
    collate_with_metadata,
    materialize_store_metadata,
    prepare_fold_sequence_stores,
    sequence_validation_keys,
)

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
from utils.artifact_specs import resolve_label_horizon
from utils.modeling import RANDOM_SEED, seed_everything

if TYPE_CHECKING:
    from case_studies.research.workspace import Study

from case_studies.utils.preview_fields import (
    SEQUENCE_PREVIEW_FIELDS as _SEQUENCE_PREVIEW_FIELDS,
)

SEQUENCE_RUNNER_VERSION = 1
# 2：#767 (174154ad) 改变了序列模型族用于拟合的数据。过去，`np.nan_to_num(..., nan=0.0)`
# 在 `_build_symbol_arrays` 中先于 `_compute_feature_stats` 执行，因此缺失的特征值
# 会先被填为原始值零，参与均值和标准差的计算，再像真实观测值一样进行标准化。
# 在 seoa 的 `garch_cond_vol` 上，缺失值因此落在均值以下 -1.64 个标准差的位置，比所有实测值都低，
# 也使其他每个标的的归一化结果产生偏差。现在用训练集的特征均值
# 填补缺失值。这一改动改变了设计矩阵，并非简单更名，因此版本 1 的运行与采用
# 修正后填补方式的运行必须使用不同的训练标识。
# 3：现在按面板的预期时段排列窗口，不再按标的自身的数据行顺序排列。因此，即使某个时段
# 没有该标的的数据行，窗口中也会保留相应位置，并通过模型读取的两个通道描述其状态：
# `__observed__` 和 `__periods_since_observation__`。窗口的入选条件也随之改变：
# 有观测值的位置占比须达到 `min_observed_fraction`，且连续缺失长度不得超过
# `max_consecutive_gap`，而以前要求每个位置都有观测值。窗口的内容和入选的窗口集合
# 都变了，因此设计矩阵再次发生变化。直接调用 `run_dl_cv` 的代码
# 通过 `sequence_identity_params` 注册，只能通过这个版本号识别所用策略。
SEQUENCE_PREPARATION_VERSION = 3
SEQUENCE_STATE_VERSION = 1
SEQUENCE_BACKEND_VERSIONS = {"darts": 1, "pytorch": 1}
SEQUENCE_ARCHITECTURE_VERSIONS = {
    "lstm": 1,
    "nbeats": 1,
    "nlinear": 1,
    "patchtst": 1,
    "tcn": 1,
    "tsmixer": 1,
}


@dataclass(frozen=True)
class SequenceResearchContext:
    dataset_pd: pd.DataFrame
    splits: tuple[dict[str, Any], ...]
    config: dict[str, Any]
    feature_names: tuple[str, ...]
    label_col: str
    date_col: str
    entity_col: str
    task_type: str
    class_values: tuple[Any, ...]
    temporal_by_fold: pd.DataFrame | None
    temporal_keys: tuple[str, ...]
    temporal_feature_names: tuple[str, ...]
    expected_keys: pl.DataFrame
    max_train_sequences: int
    runtime_provenance: dict[str, Any]
    prediction_split: str = "validation"
    published_checkpoints: tuple[int, ...] | None = None
    # 仅用于预览，特意未纳入 `sequence_identity_params`：限制参与评分的验证窗口数量
    # 只会改变运行的评估范围，不会改变拟合所用的数据。
    max_predict_sequences: int = 0
    # 相邻训练窗口之间相隔的观测数。取零时保留所有窗口。
    train_sequence_stride: int = 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sequence_source_identity(config: dict[str, Any]) -> dict[str, int | str]:
    # 中文说明
    # 返回已声明的、可能影响序列模型结果的各项实现版本。
    """Return the declared implementation versions that can change sequence results."""
    architecture = str(config["params"]["architecture"])
    library = "darts" if config.get("library") == "darts" else "pytorch"
    try:
        architecture_version = SEQUENCE_ARCHITECTURE_VERSIONS[architecture]
        backend_version = SEQUENCE_BACKEND_VERSIONS[library]
    except KeyError as exc:
        raise ValueError(f"no implementation version declared for {exc.args[0]!r}") from exc
    return {
        "sequence_runner": SEQUENCE_RUNNER_VERSION,
        "sequence_preparation": SEQUENCE_PREPARATION_VERSION,
        "sequence_state": SEQUENCE_STATE_VERSION,
        "backend": f"{library}/v{backend_version}",
        "architecture": f"{architecture}/v{architecture_version}",
    }


def _sequence_runtime_identity(config: dict[str, Any]) -> dict[str, str]:
    packages = {
        "numpy": importlib.metadata.version("numpy"),
        "torch": importlib.metadata.version("torch"),
    }
    if config.get("library") == "darts":
        packages.update(
            {
                "darts": importlib.metadata.version("darts"),
                "pytorch-lightning": importlib.metadata.version("pytorch-lightning"),
            }
        )
    return packages


def _sequence_runtime_provenance(study: Study, config: dict[str, Any]) -> dict[str, Any]:
    commit = source_commit(study.release_root)
    return {
        "entry_point": "case_studies.utils.deep_learning",
        "packages": _sequence_runtime_identity(config),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "source_commit": commit,
    }


def _normalize_sequence_splits(
    splits: list[dict[str, Any]],
) -> tuple[dict[str, Any], ...]:
    fields = ("fold", "train_start", "train_end", "val_start", "val_end")
    return tuple(
        {
            key: int(split[key]) if key == "fold" else str(split[key])
            for key in fields
            if split.get(key) is not None
        }
        for split in splits
    )


def _select_sequence_observations(
    frame: pl.DataFrame | pd.DataFrame,
    *,
    date_col: str,
    cadence: str | None,
    calendar: str | None,
) -> pl.DataFrame | pd.DataFrame:
    if cadence is None:
        return frame
    from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

    supported = {"monthly_month_end", "weekly", "weekly_friday", "weekly_friday_close"}
    if cadence not in supported:
        raise ValueError(f"unsupported sequence decision cadence {cadence!r}")
    if date_col not in frame.columns:
        raise ValueError(f"decision cadence requires timestamp column {date_col!r}")
    timestamps = (
        frame.get_column(date_col).unique()
        if isinstance(frame, pl.DataFrame)
        else pl.Series(date_col, frame[date_col].unique().to_numpy())
    )
    selected = resolve_rebalance_timestamps(
        timestamps,
        cadence,
        calendar or "NYSE",
    )
    if selected.is_empty():
        raise ValueError(f"decision cadence {cadence!r} selected no observations")
    if isinstance(frame, pl.DataFrame):
        return frame.join(pl.DataFrame({date_col: selected}), on=date_col, how="semi")
    return frame.loc[frame[date_col].isin(selected.to_pandas())].copy()


def _sequence_splits(mds, request: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from case_studies.utils.artifact_digest import value_digest

    cv = request.get("cv")
    if cv is None:
        splits = [dict(split) for split in mds.splits]
        normalized = _normalize_sequence_splits(splits)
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
        raise ValueError("sequence request resolved no cross-validation folds")
    from utils.modeling import validate_temporal_split_geometry

    validate_temporal_split_geometry(splits, mds.splits, mds.temporal_by_fold)
    return splits, cv_record


def _resolve_sequence_config(config: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    resolved: dict[str, Any] = {**config, "params": dict(config.get("params") or {})}
    top_level = {"batch_size", "checkpoint_interval", "n_epochs", "seed"}
    runtime_fields = {"device", "num_threads"}
    unknown = set(overrides) - top_level - runtime_fields - set(resolved["params"])
    if unknown:
        raise ValueError(f"unsupported sequence overrides: {sorted(unknown)}")
    for key, value in overrides.items():
        if key in top_level:
            resolved[key] = value
        elif key not in runtime_fields:
            resolved["params"][key] = value
    architecture = str(resolved["params"].get("architecture", ""))
    library = resolved.get("library", "pytorch")
    if library == "darts":
        from case_studies.utils.darts_forecasting import SUPPORTED_DARTS_ARCHITECTURES

        if architecture not in SUPPORTED_DARTS_ARCHITECTURES:
            raise ValueError(f"unsupported Darts sequence architecture {architecture!r}")
    elif library != "pytorch" or architecture not in _get_model_registry():
        raise ValueError(f"unsupported PyTorch sequence architecture {architecture!r}")
    from case_studies.utils.deep_model_state import declared_epoch_checkpoints

    declared_epoch_checkpoints(
        int(resolved.get("n_epochs", 100)),
        int(resolved.get("checkpoint_interval", 5)),
    )
    return resolved


def resolve_dl_device(config: Mapping[str, Any] | None, requested: str | None = None) -> str:
    # 中文说明
    # 将案例研究声明的序列训练后端解析为 torch 设备。
    #
    # ``config`` 是案例研究中的 ``modeling.dl`` 配置块，``requested`` 是运行时
    # 覆盖值，为空时表示“使用案例研究声明的设备”。必须明确指定设备：
    # 如果未声明设备时笔记本默认使用 ``gpu``，缺少配置块就变成了
    # 一项无人写明的硬件要求，导致笔记本在没有 CUDA 的环境中
    # 运行失败。
    #
    # 解析出的设备是运行注册标识的一部分，因此如果加速器不可用，
    # 此处就会抛出异常，以免运行改在 CPU 上重新训练，却仍将结果登记为
    # 使用了加速器。传入 ``requested="cpu"`` 即可明确请求在 CPU 上运行，
    # 并将其记录为一次 CPU 运行。
    """Resolve the sequence-training backend a case study declares, into a torch device.

    ``config`` is a case study's ``modeling.dl`` block and ``requested`` is a runtime
    override, empty meaning "use what the case study declared". The declaration is
    required: a notebook that falls back to ``gpu`` when nothing declares one turns a
    missing config section into a hardware requirement nobody wrote down, and a
    CUDA-free environment then fails on it.

    The resolved device is part of what a run is registered under, so an unavailable
    accelerator raises here rather than letting the run retrain on CPU and register the
    result as though it had the accelerator. Passing ``requested="cpu"`` is how a CPU run
    is asked for and recorded as one.
    """
    declared = (config or {}).get("device")
    source = "the DEVICE override"
    if requested:
        device = str(requested).lower()
    elif declared:
        device, source = str(declared).lower(), "modeling.dl.device"
    else:
        raise ValueError(
            "modeling.dl.device must be declared explicitly in config/setup.yaml, "
            "or supplied as the DEVICE parameter"
        )
    if device == "gpu":
        device = "cuda"
    if device not in {"cpu", "cuda"}:
        raise ValueError(f"unsupported sequence device {device!r} (from {source})")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"{source} requests a GPU and no CUDA device is visible. Make the GPU "
            f"available, or set DEVICE='cpu' so the change is recorded with the run."
        )
    return device


def resolve_dl_max_train_sequences(
    config: Mapping[str, Any] | None, reduction: int = 0
) -> tuple[int, int]:
    # 中文说明
    # 确定序列模型配置在每一折中抽取的训练窗口数量。
    #
    # 返回 ``(effective, reduction)``。``config`` 是案例研究的 ``modeling.dl``
    # 配置块，``reduction`` 是预览请求的上限，0 表示未请求缩减。
    #
    # **上限是模型的属性，与执行层级无关。** 面板的每一行都是一个窗口的起点，
    # 因此在分钟级面板上，不设上限的一折会生成数千万个几乎相同的重叠序列：
    # 相邻窗口只有一个观测值不同。
    # 因此，抽取的窗口数量会改变拟合得到的模型，同一个具名配置
    # 在预览和正式运行时必须代表同一个模型。
    # 这与另一个配置项 `modeling.gbm.max_bin` 的情况相同：
    # 该值过去取决于当时可见的设备，后来正是出于同样的原因，
    # 改为要求显式声明。
    #
    # 在引入此配置项之前，``preview_reductions`` 是上限的唯一来源，因此正式运行
    # 必然不设上限，配置中也没有地方可以声明它。
    #
    # 省略此项表示不设上限，这符合日频面板的需要，也与所有已转换案例研究
    # 注册时的行为一致，因此引入这个键不会改变任何既有标识。预览
    # 只能降低实际生效的上限：提高上限会让缩减版运行用于拟合的窗口数
    # 多于它所预演的正式运行。
    """Resolve how many training windows a sequence configuration draws per fold.

    Returns ``(effective, reduction)``. ``config`` is a case study's ``modeling.dl``
    block; ``reduction`` is what a preview asked for, 0 meaning it asked for nothing.

    **The cap is a property of the model, not of the execution tier.** Every row of a
    panel starts a window, so on a minute panel an uncapped fold builds tens of millions
    of near-identical overlapping sequences - consecutive windows share all but one
    observation. How many windows are drawn therefore changes what is fitted, and the
    same named configuration must not mean one model when someone previews it and a
    different one when it runs for real. This is `modeling.gbm.max_bin` one axis over:
    that value used to be read off whichever device was visible until it was made an
    explicit declaration, for exactly this reason.

    Until this existed the only source was ``preview_reductions``, so a canonical run was
    necessarily uncapped and the declaration had nowhere to live.

    Absent means uncapped, which is what the daily panels want and what every converted
    case study already registers, so adding the key moves no existing identity. A preview
    may only lower the effective cap: raising it would let a reduced run fit on more
    windows than the canonical one it is rehearsing.
    """
    declared_raw = (config or {}).get("max_train_sequences")
    declared = 0 if declared_raw is None else int(declared_raw)
    if declared < 0:
        raise ValueError(
            f"modeling.dl.max_train_sequences must be zero (uncapped) or positive, not {declared}"
        )
    reduction = int(reduction or 0)
    if reduction < 0:
        raise ValueError(
            f"the max_train_sequences preview reduction must be zero or positive, not {reduction}"
        )
    if declared and reduction:
        if reduction > declared:
            raise ValueError(
                f"a preview asked for {reduction} training sequences where "
                f"modeling.dl.max_train_sequences declares {declared}. A preview "
                "rehearses the canonical run and cannot fit on more windows than it."
            )
        return reduction, reduction
    return (reduction or declared), reduction


def resolve_dl_train_sequence_stride(
    config: Mapping[str, Any] | None,
    *,
    horizon: str | None,
    dates: Any,
) -> int:
    # 中文说明
    # 解析 ``modeling.dl`` 声明的训练窗口步长，以面板观测数为单位。
    #
    # 未声明时返回 0，保留该折中的所有有效窗口。
    #
    # ``train_sequence_stride_horizons`` 指定相邻训练窗口之间相隔多少个标签预测期。
    # 因此，取 ``1`` 时，每个预测期抽取一个窗口，同一标的的任意两个相邻
    # 窗口所对应的标签期间都不会重叠。以预测期而非观测数为单位，
    # 只需一行声明就能适用于案例研究训练时使用的所有标签：在分钟级面板上，
    # 同一项声明对五分钟标签给出的步长为五个观测，
    # 对六十分钟标签则为六十个观测。
    #
    # 观测网格的间隔根据时间戳实测，不用声明的决策间隔来换算，
    # 因为二者未必一致。例如，nasdaq100 声明每十五分钟决策一次，
    # 训练时却使用构建特征所用的一分钟网格。
    #
    # 此项与 ``max_train_sequences`` 互斥。一项指定窗口间距，
    # 另一项指定窗口数量，一次运行无法同时遵从两者。需要重叠窗口的案例研究
    # 应改为声明窗口数量。
    """Resolve the training-window stride, in panel observations, that ``modeling.dl`` declares.

    Returns 0 when nothing is declared, which leaves every valid window in the fold.

    ``train_sequence_stride_horizons`` says how many label horizons separate one training
    window from the next, so ``1`` draws one window per horizon and no two consecutive
    windows of a symbol carry overlapping labels. It is stated in horizons rather than in
    observations because one line then covers every label the case study trains: on a minute
    panel a five-minute label strides five observations and a sixty-minute label sixty, from
    the same declaration.

    The observation grid is measured from the timestamps rather than divided out of a declared
    cadence, because the two need not agree - nasdaq100 declares a fifteen-minute decision
    cadence and trains on the one-minute grid its features are built on.

    Mutually exclusive with ``max_train_sequences``. One says how far apart windows sit and the
    other how many there are; a run cannot honour both, and a count is what a case study that
    wants overlapping windows declares instead.
    """
    from case_studies.utils.registry.metrics import horizon_in_observations

    declared_raw = (config or {}).get("train_sequence_stride_horizons")
    if declared_raw is None:
        return 0
    declared = int(declared_raw)
    if declared <= 0:
        raise ValueError(
            "modeling.dl.train_sequence_stride_horizons must be a positive number of label "
            f"horizons, not {declared}"
        )
    if (config or {}).get("max_train_sequences") is not None:
        raise ValueError(
            "modeling.dl declares both train_sequence_stride_horizons and max_train_sequences. "
            "The first spaces training windows and the second counts them; declare one."
        )
    periods = horizon_in_observations(horizon, dates)
    if periods is None:
        raise ValueError(
            f"train_sequence_stride_horizons needs a sub-daily label horizon to measure "
            f"against the observation grid, and {horizon!r} does not resolve to one. A daily, "
            "weekly or monthly horizon has no fixed length in seconds on a trading calendar."
        )
    return declared * int(periods)


def _sequence_runtime_spec(
    device: str,
    *,
    seed: int,
    num_threads: int,
) -> dict[str, Any]:
    if num_threads < 1:
        raise ValueError("num_threads must be at least 1")
    normalized = device.lower().replace("gpu", "cuda")
    if normalized == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for sequence training, but CUDA is unavailable")
    if normalized not in {"cpu", "cuda"}:
        raise ValueError(f"unsupported sequence device {device!r}")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    return {
        "device": normalized,
        "deterministic_algorithms": True,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "num_threads": num_threads,
        "seed": seed,
    }


def _configure_sequence_runtime(spec: dict[str, Any]) -> None:
    torch.set_num_threads(int(spec["num_threads"]))
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    seed_everything(int(spec["seed"]))


def resolve_model_request(study: Study, request: dict[str, Any]):
    from case_studies.research.contracts import ExecutionTier
    from case_studies.utils.deep_model_state import declared_epoch_checkpoints
    from utils.cv_splits import make_walk_forward_config
    from utils.modeling import load_configs, load_modeling_dataset

    tier = ExecutionTier(request["execution_tier"])
    reductions = dict(request["preview_reductions"])
    unknown_reductions = set(reductions) - _SEQUENCE_PREVIEW_FIELDS
    if unknown_reductions:
        raise ValueError(f"unsupported sequence preview reductions: {sorted(unknown_reductions)}")
    study.require_writable()
    study.activate(tier)
    label_ref = study.labels.get(request["label"], execution_tier=tier)
    mds = load_modeling_dataset(
        study.case_study,
        label_ref.name,
        max_symbols=int(reductions.get("max_symbols", 0)),
    )
    if mds.date_col != "timestamp" or not mds.entity_cols:
        raise ValueError("sequence runner requires timestamp and an entity key")
    entity_col = mds.entity_cols[0]
    if entity_col not in {"product", "symbol"}:
        raise ValueError(f"sequence runner does not support entity key {entity_col!r}")
    if mds.task_type != "regression":
        raise ValueError("sequence runner currently supports regression labels only")
    cv = request.get("cv")
    splits, cv_record = _sequence_splits(mds, request)
    configs = {
        config["config_name"]: config
        for config in load_configs(
            study.case_study, label_ref.name, "deep_learning", case_dir=study.root
        )
    }
    try:
        configured = configs[request["config_name"]]
    except KeyError as error:
        raise ValueError(f"unknown sequence configuration {request['config_name']!r}") from error
    config = _resolve_sequence_config(configured, request["overrides"])
    if config.get("family") != "deep_learning":
        raise ValueError(f"sequence preset belongs to unsupported family {config.get('family')!r}")
    preset_cadence = config["params"].get("decision_cadence")
    requested_cadence = cv.decision_cadence if cv is not None else None
    if preset_cadence and requested_cadence and preset_cadence != requested_cadence:
        raise ValueError(
            f"sequence preset requires decision cadence {preset_cadence!r}, "
            f"not {requested_cadence!r}"
        )
    decision_cadence = requested_cadence or preset_cadence
    if decision_cadence is not None:
        config["params"]["decision_cadence"] = decision_cadence
    dataset = _select_sequence_observations(
        mds.dataset,
        date_col=mds.date_col,
        cadence=decision_cadence,
        calendar=cv.calendar if cv is not None else None,
    )
    seed = int(config.get("seed", RANDOM_SEED))
    runtime = _sequence_runtime_spec(
        str(request["overrides"].get("device", "cuda")),
        seed=seed,
        num_threads=int(request["overrides"].get("num_threads", 8)),
    )
    setup = yaml.safe_load((study.root / "config" / "setup.yaml").read_text()) or {}
    dl_setup = (setup.get("modeling") or {}).get("dl") or {}
    max_train_sequences, sequence_reduction = resolve_dl_max_train_sequences(
        dl_setup,
        int(reductions.get("max_train_sequences", 0)),
    )
    # 按本次运行实际用于训练的观测来计算步长，即使用
    # `_select_sequence_observations` 刚刚返回的数据，而非传给它的原始面板。
    train_sequence_stride = resolve_dl_train_sequence_stride(
        dl_setup,
        horizon=resolve_label_horizon(study.case_study, label_ref.name, setup),
        dates=dataset.get_column(mds.date_col)
        if isinstance(dataset, pl.DataFrame)
        else pl.Series(mds.date_col, dataset[mds.date_col].to_numpy()),
    )
    # 仅用于预览，`modeling.dl` 下没有对应项：声明的训练样本上限
    # 是模型的属性，而限制参与评分的验证样本数量
    # 只会缩小评估范围。模型配置在这里没有需要声明的内容，
    # 因此该值只从预览参数中读取。
    predict_reduction = int(reductions.get("max_predict_sequences", 0))
    if predict_reduction < 0:
        raise ValueError(
            "the max_predict_sequences preview reduction must be zero or positive, "
            f"not {predict_reduction}"
        )
    calendar_id = make_walk_forward_config(study.case_study, date_col=mds.date_col).calendar_id
    lookback = int(config["params"].get("lookback", 60))
    dataset_pd = dataset.to_pandas()
    if config.get("library") == "darts":
        from case_studies.utils.darts_forecasting import (
            darts_training_identity,
            darts_validation_keys,
        )

        # darts_validation_keys 按实体列名命名键，面板中有 `position` 列时
        # 还会将其加入键中，这与输出 `symbol` 的另外三个键构建函数不同。
        # 以 product 为键的案例研究都没有配置 Darts 预设，
        # 因此这一组合从未实际运行过。这里直接拒绝该组合，
        # 以免稍后因摘要中缺少键而失败。
        if entity_col != "symbol":
            raise ValueError(f"Darts presets require the symbol entity key, not {entity_col!r}")
        # 明确拒绝这一设置，而不默默忽略。Darts 对整条序列进行预测，因此缩减键集合
        # 无法缩短前向传播时间，只会使发布的键少于模型实际生成的键。
        # 缩减选项悄悄失效比明确不支持更糟，
        # 因为预览看起来仍像是缩减过的。
        if predict_reduction:
            raise ValueError(
                "max_predict_sequences is not supported for Darts presets: they forecast "
                "whole series, so capping prediction keys saves no work"
            )

        expected = darts_validation_keys(
            dataset_pd,
            splits,
            config=config,
            feature_names=list(mds.feature_names),
            label_col=mds.label_col,
            date_col=mds.date_col,
            entity_col=entity_col,
            case_study=study.case_study,
            calendar_id=calendar_id,
            temporal_by_fold=mds.temporal_by_fold,
            temporal_keys=list(mds.temporal_keys),
            temporal_feature_names=list(mds.temporal_feature_names),
        )
        sequence_identity = darts_training_identity(
            config,
            mds.label_col,
            case_study=study.case_study,
            input_data_spec=mds.input_lineage,
            max_train_sequences=max_train_sequences,
            train_sequence_stride=train_sequence_stride,
        )
        preprocessing = {
            "class": "fold_train_standardization",
            "base_target": sequence_identity["base_target_data_spec"],
            "calendar_id": calendar_id,
            "decision_cadence": decision_cadence,
            "input_chunk_length": sequence_identity["input_chunk_length"],
            "output_chunk_length": sequence_identity["output_chunk_length"],
        }
        sequence_feature_names = tuple(mds.feature_names)
    else:
        expected = sequence_validation_keys(
            dataset_pd,
            splits,
            label_col=mds.label_col,
            date_col=mds.date_col,
            entity_col=entity_col,
            lookback=lookback,
            calendar_id=calendar_id,
            max_predict_sequences=predict_reduction,
        )
        sequence_identity = {
            "input_data_spec": mds.input_lineage,
            "lookback": lookback,
            "max_train_sequences": max_train_sequences,
            # 仅在声明时写入。哈希计算针对整个 `computation`，因此
            # 无条件写入零会改变所有已注册序列运行的 training_hash，
            # 尽管这些运行都未按步长抽取窗口。
            **({"train_sequence_stride": train_sequence_stride} if train_sequence_stride else {}),
        }
        preprocessing = {
            "class": "fold_train_standardization",
            "calendar_id": calendar_id,
            "gap_policy": GAP_POLICY_ID,
            "lookback": lookback,
        }
        # 观测掩码和距上次观测的期数都是模型读取的输入，
        # 因此要与它们所描述的特征一同声明，
        # 而非在加载器内部追加。Darts 预设使用自己的窗口划分方式
        # 预测整条序列，始终不会读取这两项输入。
        sequence_feature_names = (*mds.feature_names, *GAP_MASK_FEATURES)
    checkpoints = declared_epoch_checkpoints(
        int(config.get("n_epochs", 100)), int(config.get("checkpoint_interval", 5))
    )
    computation = {
        "label_artifact": {"digest": label_ref.digest, "name": label_ref.name},
        "feature_artifacts": mds.input_lineage["artifacts"],
        "feature_names": list(sequence_feature_names),
        "task": {
            "type": "regression",
            "class_values": [],
            "continuous_eval_label": label_ref.definition.continuous_eval_label,
        },
        "cv": cv_record,
        "model": {
            "class": config["params"]["architecture"],
            "implementation": config.get("library", "pytorch"),
            "objective": "regression",
            "params": {
                **config["params"],
                "batch_size": int(config["batch_size"]),
                "checkpoint_interval": int(config["checkpoint_interval"]),
                "n_epochs": int(config["n_epochs"]),
            },
        },
        "preprocessing": preprocessing,
        "checkpoint_schedule": [
            {"kind": "epoch", "value": checkpoint} for checkpoint in checkpoints
        ],
        "expected_prediction_keys": {
            "digest": value_digest(expected, ("symbol", "timestamp", "fold")),
            "n_rows": expected.height,
            "n_folds": expected["fold"].n_unique(),
        },
        "input_data_spec": sequence_identity,
        # `sampling` 记录预览实际缩减了什么，不记录模型配置
        # 声明的上限。锁定的留出集运行器用它判断“此次运行是否经过缩减”，
        # 并拒绝任何非零值。因此，声明的上限是模型的一部分，
        # 也适用于留出集重拟合，另存于 `input_data_spec`。
        # 不使用该键时直接省略，不写入零：哈希计算针对整个 `computation`，
        # 因此无条件加入第三个键会改变所有已注册序列运行的
        # training_hash。预览一旦设置该键，生成的规格就会被锁定的
        # 留出集运行器按现有规则拒绝，这正是预期行为。
        "sampling": {
            "max_symbols": int(reductions.get("max_symbols", 0)),
            "max_train_sequences": sequence_reduction,
            **({"max_predict_sequences": predict_reduction} if predict_reduction else {}),
        },
        "numerics": runtime,
        "source_identity": _sequence_source_identity(config),
        "runtime_identity": _sequence_runtime_identity(config),
    }
    if tier is ExecutionTier.PREVIEW:
        computation["preview_reductions"] = reductions
    runtime_provenance = _sequence_runtime_provenance(study, config)
    spec = ResolvedSpec.create(
        family="deep_learning",
        label=label_ref.name,
        seed=seed,
        computation=computation,
        provenance=runtime_provenance,
        config_name=config["config_name"],
        execution_tier=tier.value,
    ).as_dict()
    context = SequenceResearchContext(
        dataset_pd=dataset_pd,
        splits=tuple(splits),
        config=config,
        feature_names=tuple(sequence_feature_names),
        label_col=mds.label_col,
        date_col=mds.date_col,
        entity_col=entity_col,
        task_type=mds.task_type,
        class_values=tuple(mds.class_values),
        temporal_by_fold=mds.temporal_by_fold,
        temporal_keys=tuple(mds.temporal_keys),
        temporal_feature_names=tuple(mds.temporal_feature_names),
        expected_keys=expected,
        max_train_sequences=max_train_sequences,
        max_predict_sequences=predict_reduction,
        train_sequence_stride=train_sequence_stride,
        runtime_provenance=runtime_provenance,
    )
    return spec, context


@dataclass(frozen=True)
class LockedSequenceInputs:
    # 中文说明
    # 锁定的序列模型规格所确定的全部输入信息。
    #
    # 这些信息只从规格推导，不从预设推导，因此运行后修改预设
    # 不会改变重建结果。下面两个调用方需要的恰好都是这组信息，而且
    # 两者所用的信息必须完全一致：`rekey_holdout_spec` 写入符合条件的键清单，
    # `reconstruct_locked_request` 检查该清单。如果另写一套推导逻辑，同一条规则就有了
    # 两种实现，起初可能一致，日后却可能出现分歧。
    """Everything a locked sequence specification determines about its own inputs.

    Derived from the spec and never from a preset, so an edit to a preset since the run
    cannot change what is reconstructed. Both callers below need exactly this set, and they
    need it to be the SAME set: `rekey_holdout_spec` writes the eligibility manifest and
    `reconstruct_locked_request` checks it, so a second derivation is two statements of one
    rule that agree until they do not.
    """

    label_ref: Any
    mds: Any
    split: dict[str, Any]
    config: dict[str, Any]
    dataset_pd: Any
    lookback: int
    decision_cadence: str | None
    preprocessing: dict[str, Any]


def locked_sequence_inputs(study: Study, spec: dict[str, Any]) -> LockedSequenceInputs:
    # 中文说明
    # 根据锁定的序列模型运行自身的规格重建其输入。
    #
    # 从已记录的模型配置块读取配置，而非调用
    # `load_configs`。原因正如 `reconstruct_locked_request` 一直说明的那样：预设可改，
    # 规格不可改。如果读取预设，模型选定后的修改就能悄然改变重拟合的内容，
    # 而读者能看到的信息却毫无变化。
    #
    # 在构建任何窗口之前，先按锁定的决策频率筛选数据集，
    # 因为 `resolve_model_request` 也在这一步进行筛选。若锁定的是周频配置，却按
    # 每个交易日重建，得到的就是另一个模型，谈不上节省重拟合成本。
    """Rebuild a locked sequence run's inputs from its own specification.

    The configuration comes out of the recorded model block rather than out of
    `load_configs`, for the reason `reconstruct_locked_request` has always given: a preset is
    mutable and the spec is not, so reading the preset would let an edit since selection
    change what is refitted without changing anything a reader can see.

    The dataset is thinned to the locked decision cadence before any window is built,
    because `resolve_model_request` thins it there too. A weekly-cadence lock reconstructed
    on every session is not a cheaper refit, it is a different model.
    """
    from case_studies.research.contracts import ExecutionTier
    from case_studies.research.models import locked_holdout_split
    from case_studies.utils.registry import training_hash_from_spec
    from utils.modeling import load_modeling_dataset

    computation = spec["computation"]
    label_ref = study.labels.get(spec["label"], execution_tier=ExecutionTier.CANONICAL)
    mds = load_modeling_dataset(study.case_study, label_ref.name, max_symbols=0)
    if mds.date_col != "timestamp" or mds.entity_cols[:1] not in (["symbol"], ["product"]):
        raise ValueError("locked sequence runner requires canonical entity and timestamp keys")
    if mds.task_type != "regression":
        raise ValueError("locked sequence runner currently supports regression labels only")
    split = locked_holdout_split(spec, mds.dataset, mds.date_col, study.case_study)

    model = computation.get("model")
    if not isinstance(model, dict) or not isinstance(model.get("params"), dict):
        raise ValueError("locked sequence model specification is missing")
    model_params = dict(model["params"])
    required_training = {
        name: model_params.pop(name, None)
        for name in ("batch_size", "checkpoint_interval", "n_epochs")
    }
    if any(value is None for value in required_training.values()):
        raise ValueError("locked sequence model omits exact training parameters")
    config = _resolve_sequence_config(
        {
            "family": "deep_learning",
            "library": model.get("implementation"),
            "config_name": str(
                spec.get("config_name") or f"locked-{training_hash_from_spec(spec)}"
            ),
            "params": model_params,
            **required_training,
            "seed": int(spec["seed"]),
        },
        {},
    )

    preprocessing = computation.get("preprocessing")
    if not isinstance(preprocessing, dict) or not preprocessing.get("calendar_id"):
        raise ValueError("locked sequence preprocessing omits the exact calendar")
    decision_cadence = config["params"].get("decision_cadence")
    locked_cv = computation.get("cv") or {}
    locked_cv_request = locked_cv.get("request") or {}
    # 检查键是否存在，不检查其值的真假。未设置时，CVSpec.calendar 为 None，而
    # 解析后的交叉验证记录仍会写入该键，因此 None 是可以精确复现的选项，
    # 并不表示信息缺失。若拒绝 None，就会拒绝一次仅仅没有指定日历的
    # 正式周频运行。只有配置块根本未提及该键时，才没有可供复现的记录。
    # 如果此时采用默认值，一旦 resolve_rebalance_timestamps 开始使用传入的日历，
    # 就可能悄然按不同于拟合时的日历筛选观测。
    for block in (locked_cv, locked_cv_request):
        if "calendar" in block:
            cadence_calendar = block["calendar"]
            break
    else:
        if decision_cadence is not None:
            raise ValueError(
                "locked cadence-selected sequence training does not record its calendar, "
                "so its observation selection cannot be reproduced"
            )
        cadence_calendar = None
    dataset_pd = _select_sequence_observations(
        mds.dataset,
        date_col=mds.date_col,
        cadence=decision_cadence,
        calendar=cadence_calendar,
    ).to_pandas()
    return LockedSequenceInputs(
        label_ref=label_ref,
        mds=mds,
        split=split,
        config=config,
        dataset_pd=dataset_pd,
        lookback=int(config["params"].get("lookback", 60)),
        decision_cadence=decision_cadence,
        preprocessing=dict(preprocessing),
    )


def locked_sequence_expected_keys(
    study: Study,
    inputs: LockedSequenceInputs,
    *,
    splits: list[dict[str, Any]],
):
    # 中文说明
    # 按锁定配置指定的分支，为 ``splits`` 生成符合条件的键清单。
    #
    # 让两个调用方共用一个函数，正是设计此函数的目的。`rekey_holdout_spec` 将
    # 返回结果写入规格，`reconstruct_locked_request` 用返回结果核对
    # 规格。若将同一规则实现两遍，两者只会在其中一处被单独修改之前保持一致，
    # 而且出现分歧也不会报错：`validate_locked_expected_keys` 使用生成清单的规则来核对
    # 清单，因此按另一套规则构建的留出集即使有误，仍能完成注册并通过验证，
    # 错误恰好落在无人检查之处。
    #
    # 序列模型只在历史数据覆盖完整回看期、且窗口内观测足够密集而可作为有效窗口
    # 使用的位置生成预测，因此这些键并不涵盖该折中的每一个
    # (entity, date)。这条规则已在 `sequence_validation_keys` 和
    # `darts_validation_keys` 中实现，验证流程会调用这两个函数。这里也直接调用它们，
    # 以免重复实现同一规则。
    """The eligibility manifest for ``splits``, by the branch the locked configuration names.

    One function, two callers, and that is the whole point of it. `rekey_holdout_spec` writes
    what this returns into the spec; `reconstruct_locked_request` checks the spec against what
    this returns. Stated twice they would agree until a change touched one of them, and the
    disagreement would not surface as a failure - `validate_locked_expected_keys` compares the
    manifest against the rule that wrote it, so a holdout built on a second version of the rule
    registers, validates, and is wrong where nothing looks.

    A sequence model predicts only where a full lookback of history exists and the window
    is observed densely enough to be read as a window, so these keys are not every
    (entity, date) in the fold. That rule lives in `sequence_validation_keys` and
    `darts_validation_keys`, which the validation path calls, and this calls them rather
    than restating what they do.
    """
    config = inputs.config
    mds = inputs.mds
    calendar_id = str(inputs.preprocessing["calendar_id"])
    if config.get("library") == "darts":
        from case_studies.utils.darts_forecasting import darts_validation_keys

        return darts_validation_keys(
            inputs.dataset_pd,
            splits,
            config=config,
            feature_names=list(mds.feature_names),
            label_col=mds.label_col,
            date_col=mds.date_col,
            entity_col=mds.entity_cols[0],
            case_study=study.case_study,
            calendar_id=calendar_id,
            temporal_by_fold=mds.temporal_by_fold,
            temporal_keys=list(mds.temporal_keys),
            temporal_feature_names=list(mds.temporal_feature_names),
        )
    return sequence_validation_keys(
        inputs.dataset_pd,
        splits,
        label_col=mds.label_col,
        date_col=mds.date_col,
        entity_col=mds.entity_cols[0],
        lookback=inputs.lookback,
        calendar_id=calendar_id,
    )


def rekey_holdout_spec(
    study: Study,
    spec: dict[str, Any],
    *,
    validation_spec: dict[str, Any],
) -> None:
    # 中文说明
    # 在锁定前，按留出集所在的折就地重算由折推导的字段。
    #
    # 这是 `case_studies.research.holdout._rekey_holdout_spec` 分派调用的钩子中
    # 负责序列模型的部分。在此实现出现之前，所有序列模型的留出集运行都会抛出
    # `NotImplementedError`。当标签缓冲区得到修正、`sp500_options` 选中的模型
    # 从 `linear/lasso_f0.7` 变为 `deep_learning/patchtst` 时，正是这个异常中断了运行。
    #
    # 有且只有一个字段需要重新确定键。传入时，`expected_prediction_keys` 描述的是验证折，
    # 现在必须改为描述推导出的留出集折：原样沿用会锁定一份 `validate_locked_run` 会拒绝的清单，
    # 删除该字段则会锁定一份因另一原因被拒绝的清单。
    # 没有第二个字段需要处理。序列模型没有任何参数是从某一折自己的训练行推导出来的：
    # 其 `model` 块为 `{class, implementation, objective,
    # params}`，各项都已声明。因此，它没有 `effective_params_by_fold` 可供
    # `linear` 的重放与核验步骤使用。
    #
    # 此处未使用 `validation_spec`，原因与潜在因子钩子相同：保留它是为了让
    # 分派逻辑能把它传给每个模型族，只有参数由数据推导的模型族
    # 才有内容需要据此核验。
    """Recompute the fold-derived fields against the holdout fold, in place, before a lock.

    The sequence half of the hook `case_studies.research.holdout._rekey_holdout_spec`
    dispatches to. Until this existed every sequence holdout refused with
    `NotImplementedError`, which is what stopped `sp500_options` the day a corrected label
    buffer moved its selection from `linear/lasso_f0.7` to `deep_learning/patchtst`.

    One field is re-keyed, and only one. `expected_prediction_keys` describes the validation
    folds on arrival and has to describe the derived holdout fold instead: carrying it forward
    locks a manifest `validate_locked_run` rejects, and dropping it locks one it rejects
    differently. There is no second field. A sequence model resolves no parameter from a
    fold's own training rows - its `model` block is `{class, implementation, objective,
    params}` and every one of those is declared - so it carries no `effective_params_by_fold`
    for `linear`'s replay-and-verify step to apply to.

    `validation_spec` is unused for the same reason it is unused in the latent-factor hook: it
    exists so the dispatch can pass it to every family, and only a family with data-derived
    parameters has anything to verify against it.
    """
    inputs = locked_sequence_inputs(study, spec)
    expected = locked_sequence_expected_keys(study, inputs, splits=[inputs.split])
    spec["computation"]["expected_prediction_keys"] = {
        "digest": value_digest(expected, ("symbol", "timestamp", "fold")),
        "n_rows": expected.height,
        "n_folds": expected["fold"].n_unique(),
    }


def reconstruct_locked_request(
    study: Study,
    spec: dict[str, Any],
    *,
    checkpoint_kind: str,
    checkpoint_value: int | None,
):
    # 中文说明
    # 重建序列模型的留出集拟合过程，无需查阅可变的预设。
    """Reconstruct a sequence holdout fit without consulting a mutable preset."""
    from case_studies.research.contracts import ExecutionTier
    from case_studies.research.cv import (
        require_fold_scoped_temporal_holdout_coverage,
    )
    from case_studies.research.models import (
        ResolvedModelRequest,
        validate_locked_expected_keys,
    )
    from case_studies.utils.deep_model_state import declared_epoch_checkpoints

    if checkpoint_kind != "epoch" or checkpoint_value is None:
        raise ValueError("sequence holdout requires one locked epoch checkpoint")
    study.require_writable()
    study.activate(ExecutionTier.CANONICAL)
    computation = spec["computation"]
    if computation.get("sampling") != {"max_symbols": 0, "max_train_sequences": 0}:
        raise ValueError("locked sequence holdout requires unreduced canonical inputs")
    # 上面的 `sampling` 证明此次运行未经预览缩减。配置中明确声明的上限
    # 性质不同，重拟合时必须沿用：它是模型的一部分，
    # 因此如果留出集运行抽取的窗口数与验证阶段拟合时不同，就不能视为
    # 一次成本较低的运行，实际在留出集上接受评估的是另一个模型，而输出中
    # 看不出这种变化。此处从已存储的规格中取值，不重新读取
    # setup.yaml，以免模型选定后的修改悄然改变重拟合的内容。
    locked_max_train_sequences = int(
        (computation.get("input_data_spec") or {}).get("max_train_sequences", 0)
    )
    # 同一规则也适用于窗口间距：如果训练时按一定间距抽取窗口，留出集运行也必须
    # 沿用相同间距，否则重拟合得到的将是另一个模型。
    locked_train_sequence_stride = int(
        (computation.get("input_data_spec") or {}).get("train_sequence_stride", 0)
    )
    inputs = locked_sequence_inputs(study, spec)
    label_ref = inputs.label_ref
    mds = inputs.mds
    split = inputs.split
    config = inputs.config
    model = spec["computation"].get("model")
    if mds.temporal_by_fold is not None and mds.temporal_keys and mds.temporal_feature_names:
        # 这里检查覆盖范围，不检查折边界兼容性。出于同样的原因，`latent_factors/adapter.py:603`
        # 和 `gbm.py` 已采用这一分支。兼容性检查询问第 04 阶段的产物是否声明了
        # 具有这些边界的折，对留出集而言，这个问题没有合适的答案：
        # 留出集折是在第 04 阶段运行后才推导出来的，因此该产物没有声明它，而
        # 为补上声明而重建产物，又会改变模型选择时依据的 sha256。特征按
        # (entity, date) 连接，因此运行需要的是覆盖训练和评估日期的行，
        # 无需专门为这次运行标记一个折。
        require_fold_scoped_temporal_holdout_coverage(
            split,
            mds.temporal_by_fold,
            source_timeline=mds.dataset.get_column(mds.date_col),
            declared_folds=mds.temporal_artifact_splits,
            date_col=mds.date_col,
        )

    expected_model = {
        "class": config["params"]["architecture"],
        "implementation": config.get("library", "pytorch"),
        "objective": "regression",
        "params": {
            **config["params"],
            "batch_size": int(config["batch_size"]),
            "checkpoint_interval": int(config["checkpoint_interval"]),
            "n_epochs": int(config["n_epochs"]),
        },
    }
    if model != expected_model:
        raise ValueError("locked sequence model specification does not reproduce exactly")
    checkpoints = declared_epoch_checkpoints(
        int(config["n_epochs"]), int(config["checkpoint_interval"])
    )
    expected_schedule = [{"kind": "epoch", "value": value} for value in checkpoints]
    if (
        computation.get("checkpoint_schedule") != expected_schedule
        or checkpoint_value not in checkpoints
    ):
        raise ValueError("locked sequence checkpoint is absent from its exact schedule")
    numerics = computation.get("numerics")
    if not isinstance(numerics, dict):
        raise ValueError("locked sequence numerics are missing")
    reproduced_numerics = _sequence_runtime_spec(
        str(numerics.get("device")),
        seed=int(numerics.get("seed")),
        num_threads=int(numerics.get("num_threads")),
    )
    if numerics != reproduced_numerics or int(spec["seed"]) != int(numerics["seed"]):
        raise ValueError("locked sequence numerics cannot be reproduced")

    preprocessing = inputs.preprocessing
    decision_cadence = inputs.decision_cadence
    dataset_pd = inputs.dataset_pd
    lookback = inputs.lookback
    expected = locked_sequence_expected_keys(study, inputs, splits=[split])
    if config.get("library") == "darts":
        from case_studies.utils.darts_forecasting import darts_training_identity

        input_data_spec = darts_training_identity(
            config,
            mds.label_col,
            case_study=study.case_study,
            input_data_spec=mds.input_lineage,
            max_train_sequences=locked_max_train_sequences,
            train_sequence_stride=locked_train_sequence_stride,
        )
        expected_preprocessing = {
            "class": "fold_train_standardization",
            "base_target": input_data_spec["base_target_data_spec"],
            "calendar_id": preprocessing["calendar_id"],
            "decision_cadence": decision_cadence,
            "input_chunk_length": input_data_spec["input_chunk_length"],
            "output_chunk_length": input_data_spec["output_chunk_length"],
        }
        sequence_feature_names = tuple(mds.feature_names)
    else:
        input_data_spec = {
            "input_data_spec": mds.input_lineage,
            "lookback": lookback,
            "max_train_sequences": locked_max_train_sequences,
            **(
                {"train_sequence_stride": locked_train_sequence_stride}
                if locked_train_sequence_stride
                else {}
            ),
        }
        expected_preprocessing = {
            "class": "fold_train_standardization",
            "calendar_id": preprocessing["calendar_id"],
            "gap_policy": GAP_POLICY_ID,
            "lookback": lookback,
        }
        sequence_feature_names = (*mds.feature_names, *GAP_MASK_FEATURES)
    validate_locked_expected_keys(spec, expected)
    expected_inputs = {
        "label_artifact": {"digest": label_ref.digest, "name": label_ref.name},
        "feature_artifacts": mds.input_lineage["artifacts"],
        "feature_names": list(sequence_feature_names),
        "task": {
            "type": "regression",
            "class_values": [],
            "continuous_eval_label": label_ref.definition.continuous_eval_label,
        },
        "preprocessing": expected_preprocessing,
        "input_data_spec": input_data_spec,
        "source_identity": _sequence_source_identity(config),
        "runtime_identity": _sequence_runtime_identity(config),
    }
    for name, expected_value in expected_inputs.items():
        if computation.get(name) != expected_value:
            raise ValueError(f"locked sequence {name} does not match the available computation")
    context = SequenceResearchContext(
        dataset_pd=dataset_pd,
        splits=(split,),
        config=config,
        feature_names=tuple(sequence_feature_names),
        label_col=mds.label_col,
        date_col=mds.date_col,
        entity_col=mds.entity_cols[0],
        task_type=mds.task_type,
        class_values=tuple(mds.class_values),
        temporal_by_fold=mds.temporal_by_fold,
        temporal_keys=tuple(mds.temporal_keys),
        temporal_feature_names=tuple(mds.temporal_feature_names),
        expected_keys=expected,
        max_train_sequences=locked_max_train_sequences,
        train_sequence_stride=locked_train_sequence_stride,
        runtime_provenance=_sequence_runtime_provenance(study, config),
        prediction_split="holdout",
        published_checkpoints=(int(checkpoint_value),),
    )
    return ResolvedModelRequest(study, "deep_learning", spec, context)


def _cached_sequence_run(study: Study, spec: dict[str, Any], context: SequenceResearchContext):
    from case_studies.research.models import ModelRun
    from case_studies.research.results import PredictionResult, Result, TrainingResult
    from case_studies.utils.registry import prediction_hash_from_parts, training_hash_from_spec

    training_hash = training_hash_from_spec(spec)
    computation = spec["computation"]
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
    model_root = training.root / "run_log" / "training" / training.hash / "models"
    fold_ids = tuple(int(split["fold"]) for split in context.splits)
    try:
        if context.config.get("library") == "darts":
            from case_studies.utils.darts_forecasting import (
                validate_darts_checkpoint_population,
            )

            validate_darts_checkpoint_population(
                model_root,
                config_name=context.config["config_name"],
                fold_ids=fold_ids,
                checkpoints=checkpoint_values,
                architecture=context.config["params"]["architecture"],
            )
        else:
            from case_studies.utils.deep_model_state import validate_deep_checkpoint_population

            validate_deep_checkpoint_population(
                model_root,
                config_name=context.config["config_name"],
                fold_ids=fold_ids,
                checkpoints=checkpoint_values,
                architecture=context.config["params"]["architecture"],
            )
    except ValueError:
        return None
    complete_predictions = tuple(
        result for result in predictions if isinstance(result, PredictionResult)
    )
    return ModelRun(
        training=training,
        predictions=complete_predictions,
        diagnostics={"reused": True},
    )


def _predict_reconstructed_sequence(
    model: nn.Module,
    sequences: np.ndarray,
    device: torch.device,
    *,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    parts = []
    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            batch = torch.as_tensor(
                sequences[start : start + batch_size], dtype=torch.float32, device=device
            )
            parts.append(model(batch).detach().cpu().numpy())
    if not parts:
        raise ValueError("locked sequence checkpoint produced no predictions")
    return np.concatenate(parts)


def _sorted_by_checkpoint(
    frames: dict[int, list[pl.DataFrame]],
    context: SequenceResearchContext,
) -> pl.DataFrame:
    # 中文说明
    # 逐个检查点拼接各折重建的结果，并在每个检查点内排序。
    #
    # 以前会按 (entity, date, fold, checkpoint) 对整个数据帧一次性排序。唯一读取它的
    # `_publish_sequence_predictions` 每次只取出一个检查点的数据，而在同一
    # 检查点内第四个键是常量，因此按前三个键对该检查点的行排序，
    # 每个发布切片包含的行及其顺序都与以前相同。这样就无需
    # 一次性对 160 百万行排序：排序所需的额外内存约为输入大小的三倍
    # （实测输入 0.69 GB，内存增加 2.13 GB，流式引擎也不更省）。
    # 重建 nasdaq 结果时，两个折各有四百万行验证数据，共有二十个检查点，
    # 生成一个 7 GB 的数据帧约需额外占用 21 GB 内存。
    """Concatenate reconstructed folds, each checkpoint sorted, one checkpoint at a time.

    The whole frame used to be sorted at once by (entity, date, fold, checkpoint). Its only
    reader is `_publish_sequence_predictions`, which cuts one checkpoint out of it, and
    inside one checkpoint the fourth key is a constant - so sorting each checkpoint's rows
    by the first three gives every published slice the same rows in the same order. What it
    does not do is sort 160 million rows in one go: a sort costs about three times its input
    (measured 0.69 GB in, 2.13 GB of growth, and the streaming engine is no cheaper), which
    on a nasdaq reconstruction - twenty checkpoints over two folds of four million
    validation rows - is around 21 GB to produce a 7 GB frame.
    """
    ordered: list[pl.DataFrame] = []
    for checkpoint in sorted(frames):
        parts = frames[checkpoint]
        ordered.append(pl.concat(parts).sort(context.entity_col, context.date_col, "fold_id"))
        parts.clear()
    return pl.concat(ordered)


def _reconstruct_pytorch_predictions(
    model_root: Path,
    context: SequenceResearchContext,
    computation: dict[str, Any],
) -> pl.DataFrame:
    from case_studies.utils.deep_model_state import deep_checkpoint_path, restore_deep_model
    from case_studies.utils.sequence_dataset import materialize_sequences

    frames: dict[int, list[pl.DataFrame]] = {}
    lookback = int(context.config["params"].get("lookback", 60))
    calendar_id = str(computation["preprocessing"]["calendar_id"])
    device = torch.device(str(computation["numerics"]["device"]))

    def model_factory(name: str, config: Mapping[str, Any]) -> nn.Module:
        return create_model(name, dict(config))

    dates = context.dataset_pd[context.date_col]
    for split in context.splits:
        train_mask = (dates >= split["train_start"]) & (dates <= split["train_end"])
        val_mask = (dates >= split["val_start"]) & (dates <= split["val_end"])
        train_store, val_store, _ = prepare_fold_sequence_stores(
            context.dataset_pd,
            train_mask=train_mask,
            val_mask=val_mask,
            feature_names=list(context.feature_names),
            label_col=context.label_col,
            date_col=context.date_col,
            entity_col=context.entity_col,
            lookback=lookback,
            # 重建时只需确认训练数据存储存在；所核验的标准化参数来自已保存的检查点，
            # 并非从这些行中取得。抽取窗口时采用此次运行声明的上限，
            # 而不抽取全部窗口，可以避免仅为这项检查就在分钟级面板上
            # 将数百万条序列实际载入内存。
            max_train_sequences=int(
                (computation.get("input_data_spec") or {}).get("max_train_sequences", 0)
            ),
            train_sequence_stride=int(
                (computation.get("input_data_spec") or {}).get("train_sequence_stride", 0)
            ),
            temporal_by_fold=context.temporal_by_fold,
            temporal_keys=list(context.temporal_keys),
            temporal_feature_names=list(context.temporal_feature_names),
            fold_id=int(split["fold"]),
            val_start=split["val_start"],
            calendar_id=calendar_id,
        )
        if not train_store.n_sequences or not val_store.n_sequences:
            raise ValueError(f"locked sequence fold {split['fold']} cannot be reconstructed")
        sequences, actual, timestamps, entities = materialize_sequences(val_store)
        for checkpoint in computation["checkpoint_schedule"]:
            value = int(checkpoint["value"])
            model, preprocessing, metadata = restore_deep_model(
                deep_checkpoint_path(
                    model_root,
                    context.config["config_name"],
                    int(split["fold"]),
                    value,
                ),
                model_factory,
            )
            expected_metadata = {
                "config_name": context.config["config_name"],
                "fold": int(split["fold"]),
                "checkpoint_kind": "epoch",
                "checkpoint_value": value,
            }
            if metadata != expected_metadata:
                raise ValueError("locked sequence checkpoint metadata changed")
            stored_mean = preprocessing.get("mean")
            stored_scale = preprocessing.get("scale")
            if (
                preprocessing.get("feature_names") != list(context.feature_names)
                or int(preprocessing.get("lookback", -1)) != lookback
                or stored_mean is None
                or stored_scale is None
                or train_store.feature_mean is None
                or train_store.feature_scale is None
                or not np.array_equal(stored_mean, train_store.feature_mean)
                or not np.array_equal(stored_scale, train_store.feature_scale)
            ):
                raise ValueError("locked sequence preprocessing state changed")
            model = model.to(device)
            prediction = _predict_reconstructed_sequence(
                model,
                sequences,
                device,
                batch_size=int(context.config["batch_size"]),
            )
            frames.setdefault(int(value), []).append(
                pl.DataFrame(
                    {
                        context.date_col: timestamps,
                        context.entity_col: entities,
                        "fold_id": int(split["fold"]),
                        "y_score": prediction,
                        "y_true": actual,
                        "config": context.config["config_name"],
                        "epoch": value,
                    }
                )
            )
    if not frames:
        raise ValueError("locked sequence fitted state produced no predictions")
    return _sorted_by_checkpoint(frames, context)


def _reconstruct_darts_predictions(
    model_root: Path,
    context: SequenceResearchContext,
    computation: dict[str, Any],
    case_study: str,
) -> pl.DataFrame:
    from case_studies.utils.darts_forecasting import (
        _attach_darts_target,
        _attach_expected_periods,
        _overlay_fold_temporal_features,
        _parse_label_horizon,
        _predict_fold,
        _prepare_fold_series,
        _resolve_chunk_lengths,
        darts_checkpoint_path,
        darts_forecast_reduction,
        load_darts_checkpoint,
    )

    config = context.config
    input_chunk_length, output_chunk_length = _resolve_chunk_lengths(
        config, _parse_label_horizon(context.label_col)
    )
    # 流程及顺序与 darts_validation_keys 相同：先附加预期时段，
    # 因为滞后标签目标是据此构建的，然后调用 _attach_darts_target，
    # 由它根据 params.darts_target 选择相应的处理逻辑。过去直接调用 _attach_base_target
    # 会为每种配置都构建单期目标，因此重放滞后标签检查点时，
    # 评估所用的目标与拟合时所用的目标不同。
    dataset = _attach_expected_periods(
        context.dataset_pd.copy(),
        date_col=context.date_col,
        calendar_id=str(computation["preprocessing"]["calendar_id"]),
        case_study=case_study,
    )
    dataset = _attach_darts_target(
        dataset,
        case_study=case_study,
        date_col=context.date_col,
        entity_col=context.entity_col,
        label_col=context.label_col,
        config=config,
    )
    frames: dict[int, list[pl.DataFrame]] = {}
    has_temporal = bool(
        context.temporal_by_fold is not None
        and context.temporal_keys
        and context.temporal_feature_names
    )
    for split in context.splits:
        fold_dataset = (
            _overlay_fold_temporal_features(
                dataset,
                split,
                context.date_col,
                context.temporal_by_fold,
                list(context.temporal_keys),
                list(context.temporal_feature_names),
            )
            if has_temporal
            else dataset
        )
        fold_series = _prepare_fold_series(
            fold_dataset,
            split,
            list(context.feature_names),
            context.label_col,
            context.date_col,
            context.entity_col,
            input_chunk_length,
            output_chunk_length,
        )
        for checkpoint in computation["checkpoint_schedule"]:
            value = int(checkpoint["value"])
            model, metadata = load_darts_checkpoint(
                darts_checkpoint_path(
                    model_root,
                    config["config_name"],
                    int(split["fold"]),
                    value,
                ),
                device=str(computation["numerics"]["device"]),
            )
            expected_metadata = {
                "config_name": config["config_name"],
                "fold": int(split["fold"]),
                "checkpoint_kind": "epoch",
                "checkpoint_value": value,
            }
            if metadata != expected_metadata:
                raise ValueError("locked Darts checkpoint metadata changed")
            frame = _predict_fold(
                model,
                fold_series,
                int(split["fold"]),
                context.date_col,
                context.entity_col,
                output_chunk_length,
                forecast_reduction=darts_forecast_reduction(config.get("params", {})),
            ).with_columns(
                pl.lit(config["config_name"]).alias("config"),
                pl.lit(value).alias("epoch"),
            )
            frames.setdefault(int(value), []).append(frame)
    if not frames or any(part.is_empty() for parts in frames.values() for part in parts):
        raise ValueError("locked Darts fitted state produced incomplete predictions")
    return _sorted_by_checkpoint(frames, context)


def _reconstruct_sequence_predictions(
    model_root: Path,
    context: SequenceResearchContext,
    computation: dict[str, Any],
    case_study: str,
) -> dict[str, Any]:
    _configure_sequence_runtime(computation["numerics"])
    checkpoints = tuple(int(item["value"]) for item in computation["checkpoint_schedule"])
    fold_ids = tuple(int(split["fold"]) for split in context.splits)
    if context.config.get("library") == "darts":
        from case_studies.utils.darts_forecasting import validate_darts_checkpoint_population

        validate_darts_checkpoint_population(
            model_root,
            config_name=context.config["config_name"],
            fold_ids=fold_ids,
            checkpoints=checkpoints,
            architecture=context.config["params"]["architecture"],
        )
        predictions = _reconstruct_darts_predictions(model_root, context, computation, case_study)
    else:
        from case_studies.utils.deep_model_state import validate_deep_checkpoint_population

        validate_deep_checkpoint_population(
            model_root,
            config_name=context.config["config_name"],
            fold_ids=fold_ids,
            checkpoints=checkpoints,
            architecture=context.config["params"]["architecture"],
        )
        predictions = _reconstruct_pytorch_predictions(model_root, context, computation)
    return {"all_predictions": predictions, "grid_results": []}


def _publish_sequence_predictions(
    study: Study,
    computation: dict[str, Any],
    context: SequenceResearchContext,
    training,
    result: dict[str, Any],
) -> tuple:
    # 中文说明
    # 使用预期的键名，为每个发布的检查点注册一个预测集。
    """Register one prediction set per published checkpoint under the expected key names."""
    prediction_results = []
    # 锁定的留出集运行仅发布锁定时选中的检查点在留出集上的预测。
    # 其他运行则将计划中声明的所有检查点的预测作为验证集结果发布，
    # 这就是 published_checkpoints 为 None 的含义。
    published = context.published_checkpoints or tuple(
        int(item["value"]) for item in computation["checkpoint_schedule"]
    )
    for checkpoint in published:
        predictions = (
            result["all_predictions"]
            .filter(
                (pl.col("config") == context.config["config_name"])
                & (pl.col("epoch") == checkpoint)
            )
            .drop("config", "epoch")
            .rename({"fold_id": "fold", "y_true": "actual", "y_score": "prediction"})
        )
        # 预期键遵循内部约定，实体键一律命名为
        # `symbol`；运行器输出的是案例研究向读者展示的键名。
        if context.entity_col != "symbol":
            predictions = predictions.rename({context.entity_col: "symbol"})
        prediction_results.append(
            study.results.publish_predictions(
                training,
                checkpoint_kind="epoch",
                checkpoint_value=int(checkpoint),
                split=context.prediction_split,
                predictions=predictions,
                expected_keys=context.expected_keys,
                task_type="regression",
                class_values=None,
                label=context.label_col,
            )
        )
    return tuple(prediction_results)


def _claim_staging_tree(train_dir: Path) -> tuple[Path, Any]:
    # 中文说明
    # 接管 `train_dir` 下已终止运行留下的暂存目录树，或新建一棵。
    #
    # 同一训练哈希对应的两次运行可以同时进行：
    # `nb-run.sh` 只占用运行槽位，不按哈希加锁。因此，只有确认之前的写入进程
    # 已终止，才能接管目录树。接管时对目录树旁的锁文件加 `flock` 锁：
    # 无论持锁进程如何终止，内核都会释放锁，因此锁空闲就表明没有存活的写入进程，
    # 锁仍被持有则跳过该目录树。
    # 遗留的锁文件不能证明运行仍在进行，缺少锁文件也不能证明运行已终止；
    # 判断只取决于锁本身。
    #
    # 锁文件与目录树同级，不在树内，因此 `os.replace` 将目录树移至正式位置时，
    # 不会把锁文件带入 `models/`。
    #
    # 返回暂存目录和已打开的锁文件。调用方必须保持锁文件打开，
    # 直到将目录树移至正式位置或放弃使用它。
    """Adopt a dead attempt's staging tree under `train_dir`, or open a fresh one.

    Nothing prevents two runs of one training hash from being in flight at once -
    `nb-run.sh` holds slots, not per-hash locks - so a tree can only be adopted once
    the previous writer is known to be gone. The claim is an `flock` on a lock file
    beside the tree: the kernel drops it when the holder dies, however it died, so a
    tree whose lock is free has no live writer and one whose lock is held is skipped.
    A stale claim file is not evidence of a live run and a missing one is not evidence
    of a dead one; only the lock decides.

    The lock file sits beside the tree rather than inside it, so `os.replace` promotes
    the tree without carrying a lock file into `models/`.

    Returns the staging directory and the open lock file, which the caller must hold
    until the tree is promoted or abandoned.
    """
    import fcntl

    train_dir.mkdir(parents=True, exist_ok=True)
    for candidate in sorted(train_dir.glob(".models.*.tmp")):
        if not candidate.is_dir():
            continue
        handle = (train_dir / f"{candidate.name}.lock").open("a+")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            # 显示文字：暂存目录树 `{candidate.name}` 正由其他运行占用，跳过接管
            print(f"  staging tree {candidate.name} is held by a live run - not adopting it")
            continue
        return candidate, handle
    staging = train_dir / f".models.{uuid.uuid4().hex}.tmp"
    staging.mkdir(parents=True)
    handle = (train_dir / f"{staging.name}.lock").open("a+")
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    return staging, handle


def _folds_already_fitted(
    staging: Path,
    context: SequenceResearchContext,
    computation: dict[str, Any],
) -> tuple[int, ...]:
    # 中文说明
    # 按声明顺序返回暂存目录树中已具备全部检查点的已声明折。
    """Declared folds the staging tree already holds in full, in declared order."""
    checkpoints = tuple(int(item["value"]) for item in computation["checkpoint_schedule"])
    fold_ids = tuple(int(split["fold"]) for split in context.splits)
    config_name = context.config["config_name"]
    architecture = context.config["params"]["architecture"]
    if context.config.get("library") == "darts":
        from case_studies.utils.darts_forecasting import complete_darts_checkpoint_folds

        return complete_darts_checkpoint_folds(
            staging,
            config_name=config_name,
            fold_ids=fold_ids,
            checkpoints=checkpoints,
            architecture=architecture,
        )
    from case_studies.utils.deep_model_state import complete_deep_checkpoint_folds

    return complete_deep_checkpoint_folds(
        staging,
        config_name=config_name,
        fold_ids=fold_ids,
        checkpoints=checkpoints,
        architecture=architecture,
    )


def _folds_with_prediction_shards(
    save_dir: Path | None,
    configs: list[dict[str, Any]],
    folds: set[int],
) -> set[int]:
    # 中文说明
    # 筛选 `folds`，仅保留磁盘上仍有增量预测分片的折。
    """Narrow `folds` to those whose incremental prediction shards are still on disk."""
    if save_dir is None:
        return set()
    incr_dir = Path(save_dir) / "_incremental"
    if not incr_dir.exists():
        return set()
    present: set[int] = set()
    for cfg in configs:
        for stem, _checkpoint, _path in incremental_prediction_shards(incr_dir, cfg["config_name"]):
            _, _, fold = stem.rpartition("_fold")
            if fold.isdigit():
                present.add(int(fold))
    dropped = folds - present
    if dropped:
        # 显示文字：折 `{sorted(dropped)}` 缺少预测分片，正在重新拟合这些折
        print(f"  no prediction shards for fold(s) {sorted(dropped)} - refitting them")
    return folds & present


def _clear_partial_folds(staging: Path, config_name: str, folds: Sequence[int]) -> int:
    # 中文说明
    # 删除即将重新拟合的各折的检查点，并报告删除的文件数。
    #
    # 检查点不可变：若已有检查点的内容不同，`write_deep_checkpoint` 会抛出 `FileExistsError`，
    # 不会将其覆盖。恢复运行到达该折时，随机数生成器的状态与中断前不同，
    # 因此重新拟合得到的权重也会不同。
    # 所以，重新拟合前必须删除运行中断时该折留下的不完整结果。
    #
    # 只处理本次运行即将重写的折，且仅限于本次运行已取得写入权的暂存目录树。
    # 已经完整的折绝不会传到这里。
    """Drop the checkpoints of folds about to be refit, and report how many files went.

    Checkpoints are immutable: `write_deep_checkpoint` raises `FileExistsError` rather
    than overwrite one whose content differs, and a refit's weights differ from the
    interrupted attempt's because the resumed run reaches that fold from a different
    RNG state. So the partial fold a run died inside has to go before it can be refit.

    Only folds this run is about to rewrite, and only inside the staging tree it has
    claimed. A fold that is already complete is never passed here.
    """
    import shutil

    removed = 0
    for fold in folds:
        fold_dir = Path(staging) / config_name / f"fold_{int(fold):02d}"
        if not fold_dir.is_dir():
            continue
        removed += sum(1 for path in fold_dir.rglob("*") if path.is_file())
        shutil.rmtree(fold_dir)
    return removed


def run_resolved_request(
    study: Study,
    spec: dict[str, Any],
    context: SequenceResearchContext,
):
    from case_studies.research.models import ModelRun

    cached = _cached_sequence_run(study, spec, context)
    if cached is not None:
        return cached
    computation = spec["computation"]
    training = study.results.register_training(
        spec,
        execution_tier=spec["execution_tier"],
        runtime_provenance=context.runtime_provenance,
    )
    train_dir = training.root / "run_log" / "training" / training.hash
    model_dir = train_dir / "models"
    reused_fitted_state = model_dir.exists()
    if reused_fitted_state:
        result = _reconstruct_sequence_predictions(
            model_dir, context, computation, study.case_study
        )
    else:
        # 如有已终止运行留下的目录树就接管它，否则新建 `.models.<uuid>.tmp`。
        # 每次尝试仍使用独立名称：同一训练哈希的两次运行可以同时进行，
        # 因为 `nb-run.sh` 只占用运行槽位，不按哈希加锁。如果共用路径，
        # 两个进程就会交错写入同一棵目录树，导致它移至正式位置时成为已损坏的
        # `models/`，却仍能通过验证。`_claim_staging_tree` 只接管
        # `flock` 锁空闲的目录树，也就是写入进程已经终止的目录树。
        staging, staging_lock = _claim_staging_tree(train_dir)
        already_fitted = _folds_already_fitted(staging, context, computation)
        declared_folds = [int(split["fold"]) for split in context.splits]
        missing_folds = [fold for fold in declared_folds if fold not in already_fitted]
        if already_fitted:
            dropped = _clear_partial_folds(staging, context.config["config_name"], missing_folds)
            # 显示文字：正在恢复 `{staging.name}`：已拟合 `{len(already_fitted)}` 折，共 `{len(declared_folds)}` 折，正在重新拟合 `{missing_folds}`
            # 显示文字：（已删除 `{dropped}` 个未完成折的检查点文件）
            print(
                f"Resuming {staging.name}: {len(already_fitted)} of {len(declared_folds)} "
                f"folds already fitted, refitting {missing_folds}"
                + (f" ({dropped} partial checkpoint file(s) dropped)" if dropped else "")
            )
        _configure_sequence_runtime(computation["numerics"])
        fit_wall_t0 = time.perf_counter()
        fit_cpu_t0 = cpu_seconds()
        try:
            if missing_folds:
                result = run_dl_cv(
                    context.dataset_pd,
                    list(context.splits),
                    configs=[context.config],
                    n_features=len(context.feature_names),
                    feature_names=list(context.feature_names),
                    label_col=context.label_col,
                    date_col=context.date_col,
                    entity_col=context.entity_col,
                    device=computation["numerics"]["device"],
                    save_dir=train_dir / "diagnostics",
                    max_train_sequences=context.max_train_sequences,
                    max_predict_sequences=context.max_predict_sequences,
                    train_sequence_stride=context.train_sequence_stride,
                    register=False,
                    case_study=study.case_study,
                    already_fitted_folds=already_fitted,
                    temporal_by_fold=context.temporal_by_fold,
                    temporal_keys=list(context.temporal_keys),
                    temporal_feature_names=list(context.temporal_feature_names),
                    checkpoint_root=staging,
                    strict=True,
                    seed=int(spec["seed"]),
                    num_threads=int(computation["numerics"]["num_threads"]),
                )
            os.replace(staging, model_dir)
            # 只有当 `train_dir` 下已找不到原暂存名称对应的目录树时，才能删除锁文件。
            # 若目录树仍可被接管，删除锁文件就会破坏已有的独占权：
            # 后续运行会在同一路径新建文件，转而锁住这个新文件，
            # 继而接管另一运行仍在写入的目录树。
            (train_dir / f"{staging.name}.lock").unlink(missing_ok=True)
        except Exception:
            # 保留目录树。它保存了运行中已经写出的全部检查点。以
            # 2026-09-13 的崩溃为例，139 个检查点覆盖 16 折中的 7 折，占用 39 MB，最后一次写入距机器宕机仅 90
            # 秒。正是因为过去会删除目录树，中断的序列模型运行才不得不从头拟合，
            # 而无法只为尚未完成的折付出拟合成本。
            #
            # 保留目录树不会让部分拟合看起来像已完成。复用已有状态的路径以上面的
            # `model_dir.exists()` 为进入条件，只有前面那行 `os.replace` 才能创建 `models/`。
            # 若已有完整目录，这次移动会抛出 `OSError: Directory not empty`，
            # 不会覆盖它。按此设计，这里的所有读取方都看不到
            # `.models.*.tmp` 目录树。
            #
            # 这样也不会再像旧的异常处理逻辑那样，出现未捕获的终止反倒比已捕获的异常
            # 更容易恢复的情况：`SIGKILL` 会跳过此代码块，留下无人占用的目录树，
            # 因此过去，凡是被 papermill 转换成 Python 异常的故障，都会销毁
            # 即使断电也能保留下来的状态。
            #
            # 代价只是少量磁盘空间：整个产物根目录下，由此遗留的 11 棵目录树
            # 总共占用 63 MB。
            raise
        finally:
            # 关闭文件即释放 `flock` 锁，因此本次运行未能移至正式位置的目录树
            # 可由下次运行接管。锁文件本身保留在原处。
            staging_lock.close()
        fit_wall_s = time.perf_counter() - fit_wall_t0
        fit_cpu_s = cpu_seconds() - fit_cpu_t0
        if already_fitted or not missing_folds:
            # 本次运行拟合了 `missing_folds`，其余折从磁盘读取，因此 `result` 只包含
            # 本次实际拟合的折。从已移至正式位置的目录树重建结果，走的是复用已有状态的
            # 路径；它会返回并验证声明范围内的全部预测。
            # 这些预测与运行未中断时应发布的预测相同，恢复后的运行
            # 不得缩小发布范围。
            result = _reconstruct_sequence_predictions(
                model_dir, context, computation, study.case_study
            )

    prediction_results = _publish_sequence_predictions(
        study, computation, context, training, result
    )
    runtime_path = train_dir / "runtime.json"
    if runtime_path.exists() and not reused_fitted_state:
        runtime = json.loads(runtime_path.read_text())
        if result["grid_results"]:
            runtime["elapsed_s"] = sum(
                float(row.get("elapsed_s", 0.0)) for row in result["grid_results"]
            )
        runtime_path.write_text(json.dumps(runtime, indent=2, sort_keys=True) + "\n")
    if result["grid_results"] and not reused_fitted_state:
        # 上述耗时以秒为单位写入 runtime.json。再次注册相同标识时会逐字节比对这份产物，
        # 但没有查询会读取它。
        # `reference/case-study-runtimes.md` 的数据取自 `training_runs.elapsed_s` 列，
        # 而此前整个机群注册的每条序列模型记录中，该列都是 NULL。仅在实际拟合时
        # 记录耗时：复用已保存状态的运行没有拟合开销，若写入耗时，
        # 就会覆盖最初拟合时的实测值。
        from case_studies.utils.registry.registration import record_training_runtime
        from case_studies.utils.runtime import resource_measurement

        record_training_runtime(
            study.case_study,
            training.hash,
            case_dir=training.root,
            # 两个数值都取自同一时间区间，即拟合代码块的执行期间，因为
            # `cores_used` 是二者之比。如果用一个区间内的 CPU 总耗时除以
            # 另一区间内的实际经过时间，所得比值就不能表示使用的核心数。各折耗时之和仍
            # 写入上面的 runtime.json，注册表中的成本则根据这里的测量值计算。
            measured=resource_measurement(
                elapsed_s=fit_wall_s,
                cpu_s=fit_cpu_s,
            ),
        )
    return ModelRun(
        training=training,
        predictions=prediction_results,
        diagnostics={"reused": reused_fitted_state},
    )


def validate_locked_run(
    study: Study,
    spec: dict[str, Any],
    context: SequenceResearchContext,
    run: ModelRun,
) -> str:
    # 中文说明
    # 验证所选预测结果以及已持久化的整套序列模型检查点。
    """Validate selected predictions and the persisted sequence checkpoint population."""
    from case_studies.utils.registry import training_hash_from_spec
    from case_studies.utils.registry.specs import canonical_json

    if run.training.hash != training_hash_from_spec(spec) or len(run.predictions) != 1:
        raise ValueError("locked sequence run has the wrong training or prediction identity")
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
        raise ValueError("locked sequence run published the wrong checkpoint")
    # 以前这里会重新加载检查点，再次运行推理，并以 rtol=atol=1e-7 为容差与已发布的
    # 预测进行比较。Torch 使用 float32 计算（eps 为 1.19e-7），而 cuDNN 在再次运行时可能选择
    # 不同的算法，因此舍入误差就足以使比较失败。运行实际记录的是检查点标识
    # 和下方计算的拟合状态摘要。
    prediction.load()
    reopened = _cached_sequence_run(study, spec, context)
    if reopened is None or reopened.predictions[0].hash != prediction.hash:
        raise ValueError("locked sequence fitted state cannot be reused exactly")
    model_root = run.training.root / "run_log" / "training" / run.training.hash / "models"
    files = {
        str(path.relative_to(model_root)): _sha256(path)
        for path in sorted(model_root.rglob("*"))
        if path.is_file()
    }
    if not files:
        raise ValueError("locked sequence run has no fitted state")
    return hashlib.sha256(canonical_json(files).encode()).hexdigest()


# ---------------------------------------------------------------------------
# 模型工厂（延迟导入，因为 models 包可能尚未部署）
# ---------------------------------------------------------------------------


def _get_model_registry() -> dict[str, type[nn.Module]]:
    # 中文说明
    # 按需从 case_studies/config/{model_type}/ 加载模型类。
    """Lazy-load model classes from case_studies/config/{model_type}/."""
    from case_studies.config.lstm.lstm import LSTMRegressor
    from case_studies.config.nlinear.nlinear import NLinear
    from case_studies.config.patchtst.patchtst import PatchTST
    from case_studies.config.tcn.tcn import TCNRegressor

    # 此处不含 tsmixer：`_CONFIG_LIBRARY_OVERRIDES` 将该配置名路由到 Darts，因此
    # 其原生实现过去无法被调用，也从未生成过已注册的运行。
    return {
        "nlinear": NLinear,
        "lstm": LSTMRegressor,
        "patchtst": PatchTST,
        "tcn": TCNRegressor,
    }


def create_model(
    name: str,
    config: dict[str, Any],
) -> nn.Module:
    # 中文说明
    # 按名称创建深度学习模型。
    #
    # 参数
    # ----------
    # name : str
    #     架构名称："nlinear"、"lstm"、"patchtst"、"tcn"、"tsmixer"。
    # config : dict
    #     传给构造函数的架构专用关键字参数。
    #
    # 返回值
    # -------
    # nn.Module
    """Create a DL model by name.

    Parameters
    ----------
    name : str
        Architecture name: "nlinear", "lstm", "patchtst", "tcn", "tsmixer".
    config : dict
        Architecture-specific kwargs passed to constructor.

    Returns
    -------
    nn.Module
    """
    registry = _get_model_registry()
    if name not in registry:
        raise ValueError(f"Unknown model: {name!r}. Available: {list(registry.keys())}")
    return registry[name](**config)


# ---------------------------------------------------------------------------
# 配置 → 架构构造函数的关键字参数
# ---------------------------------------------------------------------------

# 架构 → 构造函数的维度参数（运行时注入）
_DIM_INJECT: dict[str, dict[str, str]] = {
    "lstm": {"input_size": "n_features"},
    "nlinear": {"n_features": "n_features", "lookback": "lookback"},
    "patchtst": {"n_features": "n_features", "lookback": "lookback"},
    "tcn": {"n_features": "n_features"},
    "tsmixer": {"n_features": "n_features", "seq_len": "lookback"},
}


def build_arch_kwargs(cfg: dict[str, Any], n_features: int, lookback: int) -> dict[str, Any]:
    # 中文说明
    # 从配置字典中提取架构构造函数的关键字参数。
    #
    # 读取 YAML 的 ``params`` 字典，移除 ``architecture`` 和 ``lookback``
    # （元数据或训练字段），并按架构构造函数所需的参数名注入运行时维度（n_features、
    # lookback）。
    """Extract architecture constructor kwargs from a config dict.

    Takes the YAML ``params`` dict, removes ``architecture`` and ``lookback``
    (metadata/training fields), and injects runtime dimensions (n_features,
    lookback) as the architecture's constructor expects them.
    """
    params = dict(cfg.get("params", {}))
    params.pop("architecture", None)
    params.pop("decision_cadence", None)
    params.pop("lookback", None)

    dim_vals = {"n_features": n_features, "lookback": lookback}
    arch = cfg["params"].get("architecture", resolve_arch_name(cfg["config_name"]))
    for param_name, source_key in _DIM_INJECT.get(arch, {}).items():
        params[param_name] = dim_vals[source_key]

    return params


# ---------------------------------------------------------------------------
# 蒙特卡洛 Dropout 推理
# ---------------------------------------------------------------------------


def mc_dropout_predict(
    model: nn.Module,
    X: torch.Tensor,
    n_samples: int = 50,
    batch_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    # 中文说明
    # 蒙特卡洛 Dropout：推理时保持 dropout 启用，执行 N 次前向传播。
    #
    # 参数
    # ----------
    # model : nn.Module
    #     已训练的模型，含 dropout 层。
    # X : torch.Tensor
    #     目标设备上的输入张量。
    # n_samples : int
    #     随机前向传播的次数。
    # batch_size : int
    #     推理时的批大小。
    #
    # 返回值
    # -------
    # mean_pred : np.ndarray
    #     各蒙特卡洛样本预测值的均值。
    # std_pred : np.ndarray
    #     预测值的标准差（用于估计认知不确定性）。
    """MC Dropout: keep dropout active during inference, run N forward passes.

    Parameters
    ----------
    model : nn.Module
        Trained model with dropout layers.
    X : torch.Tensor
        Input tensor on the target device.
    n_samples : int
        Number of stochastic forward passes.
    batch_size : int
        Batch size for inference.

    Returns
    -------
    mean_pred : np.ndarray
        Mean prediction across MC samples.
    std_pred : np.ndarray
        Standard deviation (epistemic uncertainty estimate).
    """
    # 在推理时启用 dropout
    model.train()
    for m in model.modules():
        if not isinstance(m, nn.Dropout):
            m.eval()

    device = next(model.parameters()).device
    all_preds = []

    with torch.no_grad():
        for _ in range(n_samples):
            preds = []
            for start in range(0, len(X), batch_size):
                batch = X[start : start + batch_size].to(device)
                preds.append(model(batch).cpu().numpy())
            all_preds.append(np.concatenate(preds))

    model.eval()
    all_preds_arr = np.stack(all_preds, axis=0)  # (n_samples, n_obs)
    return all_preds_arr.mean(axis=0), all_preds_arr.std(axis=0)


# ---------------------------------------------------------------------------
# 训练循环
# ---------------------------------------------------------------------------


def _read_prediction_shards(paths: Sequence[Path]) -> pl.DataFrame:
    # 中文说明
    # 按给定顺序将增量预测分片读入同一个数据框。
    #
    # 一次读取全部分片比逐文件读取更快，而且
    # 后续筛选只需处理一个数据块。不同折的分片可能采用不同的
    # 时间戳精度，多文件读取不接受这种差异。此时会回退到
    # 逐文件读取，以便逐个转换精度。两条路径都会转换精度，因为
    # 计算已注册预测集的哈希值时也会计入时间戳精度。
    """Read incremental prediction shards as one frame, in the order given.

    One read across the whole set, which is both faster than a read per file and leaves a
    single chunk for the filters downstream. Shards from different folds can disagree on
    timestamp precision, which a multi-file read rejects; that case falls back to the
    per-file read the precision cast needs. Both paths cast, because the precision is
    part of what a registered prediction set hashes.
    """
    paths = list(paths)
    if not paths:
        return pl.DataFrame()
    try:
        frame = pl.read_parquet(paths)
    except pl.exceptions.PolarsError:
        return pl.concat(
            [
                pl.read_parquet(path).cast({"timestamp": pl.Datetime("us")}, strict=False)
                for path in paths
            ],
            how="diagonal_relaxed",
        )
    return frame.cast({"timestamp": pl.Datetime("us")}, strict=False)


def _train_one_config(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    n_epochs: int,
    checkpoint_interval: int,
    device: torch.device,
    checkpoint_callback: Callable[[dict[int, np.ndarray], np.ndarray, np.ndarray, np.ndarray], None]
    | None = None,
    epoch_callback: Callable[[dict[str, Any]], None] | None = None,
    state_callback: Callable[[int, nn.Module], None] | None = None,
) -> tuple[dict[int, float], dict[int, float]]:
    # 中文说明
    # 按单个模型配置训练，并将每个检查点的预测结果交给调用方。
    #
    # 训练一直进行到结束（不提前停止）。每到一个检查点，``checkpoint_callback`` 就会收到
    # 该检查点的预测结果，并负责全部后续处理。
    # 过去，此函数还会累积并返回所有检查点的验证集预测，
    # 却没有任何代码读取它们：唯一的调用方通过回调持久化每个检查点的预测，
    # 随后就在下一行删除返回的字典。在 nasdaq 的一折中，
    # 四百万行验证数据对应二十个检查点，这个字典白白占用了 640 MB 内存，
    # 直到该折结束才释放。
    #
    # 返回值
    # -------
    # checkpoint_ics : dict[epoch, ic]
    # epoch_losses : dict[epoch, avg_loss]
    """Train a single model config, handing each checkpoint's predictions to the caller.

    Trains to completion (no early stopping). ``checkpoint_callback`` receives one
    checkpoint at a time, as it is reached, and owns everything that happens to it.
    This used to also accumulate every checkpoint's validation predictions and return
    them, which nothing read: the one caller persists each checkpoint through the
    callback and deleted the returned dict on the next line. On a nasdaq fold - four
    million validation rows over a twenty-checkpoint schedule - that dict was 640 MB
    held to the end of the fold for nothing.

    Returns
    -------
    checkpoint_ics : dict[epoch, ic]
    epoch_losses : dict[epoch, avg_loss]
    """
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    checkpoint_ics: dict[int, float] = {}
    epoch_losses: dict[int, float] = {}

    for epoch in range(1, n_epochs + 1):
        epoch_start = time.time()
        # 小批量训练
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for n_batches, (X_batch, y_batch) in enumerate(train_loader, 1):
            X_batch = X_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)

            pred = model(X_batch)
            loss = criterion(pred, y_batch)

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
            model.eval()
            y_parts: list[np.ndarray] = []
            pred_parts: list[np.ndarray] = []
            date_parts: list[np.ndarray] = []
            entity_parts: list[np.ndarray] = []
            val_loss = 0.0
            val_batches = 0
            with torch.no_grad():
                for X_batch, y_batch, timestamps, entities in val_loader:
                    X_batch = X_batch.to(device, non_blocking=True)
                    y_batch_dev = y_batch.to(device, non_blocking=True)
                    pred_batch = model(X_batch)
                    pred_parts.append(pred_batch.cpu().numpy())
                    y_parts.append(y_batch.cpu().numpy())
                    date_parts.append(timestamps)
                    entity_parts.append(entities)
                    val_loss += criterion(pred_batch, y_batch_dev).item()
                    val_batches += 1

            val_preds = np.concatenate(pred_parts)
            y_val = np.concatenate(y_parts)
            val_dates = np.concatenate(date_parts)
            val_entities = np.concatenate(entity_parts)
            avg_val_loss = val_loss / max(val_batches, 1)

            ic_frame = pl.DataFrame(
                {
                    "date": val_dates,
                    "symbol": val_entities,
                    "y_true": y_val,
                    "y_pred": val_preds,
                }
            )
            ic = cross_sectional_ic(
                ic_frame,
                ic_frame,
                pred_col="y_pred",
                ret_col="y_true",
                date_col="date",
                entity_col="symbol",
                min_obs=5,
            )["ic_mean"]
            checkpoint_ics[epoch] = ic
            if state_callback is not None:
                state_callback(epoch, model)
            if checkpoint_callback is not None:
                checkpoint_callback({epoch: val_preds}, y_val, val_dates, val_entities)
            if epoch_callback is not None:
                epoch_callback(
                    {
                        "epoch": epoch,
                        "train_loss": avg_loss,
                        "val_loss": avg_val_loss,
                        "ic": ic,
                        "epoch_s": time.time() - epoch_start,
                    }
                )
            # 显示文字：训练轮次 `{epoch:3d}`/`{n_epochs}`：train_loss=`{avg_loss:.6f}`, val_loss=`{avg_val_loss:.6f}`, IC=`{ic:+.4f}`
            print(
                "      epoch "
                f"{epoch:3d}/{n_epochs}: "
                f"train_loss={avg_loss:.6f}, val_loss={avg_val_loss:.6f}, IC={ic:+.4f}",
                flush=True,
            )
        else:
            if epoch_callback is not None:
                epoch_callback(
                    {
                        "epoch": epoch,
                        "train_loss": avg_loss,
                        "val_loss": None,
                        "ic": None,
                        "epoch_s": time.time() - epoch_start,
                    }
                )
            print(f"      epoch {epoch:3d}/{n_epochs}: train_loss={avg_loss:.6f}", flush=True)

    return checkpoint_ics, epoch_losses


# ---------------------------------------------------------------------------
# 增量保存辅助函数
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 配置名称 → 架构解析
# ---------------------------------------------------------------------------

# 将网格搜索的配置名称映射到模型注册表的键
_CONFIG_ARCH_MAP: dict[str, str] = {
    "nlinear": "nlinear",
    "lstm_h64": "lstm",
    "lstm_h128": "lstm",
    "patchtst": "patchtst",
    "tcn": "tcn",
    "tsmixer": "tsmixer",
}


def resolve_arch_name(config_name: str) -> str:
    # 中文说明
    # 将网格搜索的配置名称（如 'lstm_h64'）映射到模型注册表的键（'lstm'）。
    """Map a grid config name (e.g., 'lstm_h64') to a model registry key ('lstm')."""
    if config_name in _CONFIG_ARCH_MAP:
        return _CONFIG_ARCH_MAP[config_name]
    # 回退处理：尝试按前缀匹配
    for prefix in _get_model_registry():
        if config_name.startswith(prefix):
            return prefix
    raise ValueError(f"Cannot resolve architecture for config: {config_name!r}")


# ---------------------------------------------------------------------------
# 注册表集成
# ---------------------------------------------------------------------------


def _register_dl_config(
    *,
    case_study: str,
    label: str,
    config_name: str,
    architecture: str,
    n_epochs: int | None,
    best_epoch: int,
    lookback: int,
    n_folds: int,
    ic_mean: float,
    predictions,
    notebook: str | None = None,
    learning_curves=None,
    started_at: str | None = None,
    elapsed_s: float | None = None,
    prediction_split: str = "validation",
    identity_params: dict[str, Any] | None = None,
) -> str:
    # 中文说明
    # 注册单个深度学习配置——此函数仅将注册工作转交给 register_epoch_checkpoint。
    """Register a single DL config — thin delegate to register_epoch_checkpoint."""
    from case_studies.utils.registry import register_epoch_checkpoint

    return register_epoch_checkpoint(
        case_study,
        family="deep_learning",
        library="pytorch",
        config_name=config_name,
        label=label,
        n_folds=n_folds,
        n_epochs=n_epochs,
        best_epoch=best_epoch,
        ic_mean=ic_mean,
        predictions=predictions,
        extra_params={"architecture": architecture, "lookback": lookback},
        learning_curves=learning_curves,
        entry_point=notebook,
        started_at=started_at,
        elapsed_s=elapsed_s,
        prediction_split=prediction_split,
        spec_extra_params=identity_params,
    )


def _decision_time_checkpoint_metrics(
    frame: pl.DataFrame,
    *,
    date_col: str,
    entity_col: str,
) -> dict[str, float | int]:
    # 中文说明
    # 汇总各折在同一检查点的预测结果，按决策时间戳等权评分。
    """Score one pooled checkpoint with equal weight per decision timestamp."""
    stats = cross_sectional_ic(
        frame,
        frame,
        pred_col="y_score",
        ret_col="y_true",
        date_col=date_col,
        entity_col=entity_col,
        min_obs=5,
    )
    return {
        "ic_mean": float(stats["ic_mean"]),
        "ic_std": float(stats["ic_std"]),
        "ic_n_days": int(stats["n_periods"]),
    }


# ---------------------------------------------------------------------------
# 交叉验证主流程
# ---------------------------------------------------------------------------


def sequence_identity_params(
    config: dict[str, Any],
    *,
    identity_params: dict[str, Any] | None,
    input_data_spec: dict[str, Any] | None,
    label_col: str,
    case_study: str | None,
    max_train_sequences: int,
    device: str,
    train_sequence_stride: int = 0,
) -> dict[str, Any] | None:
    # 中文说明
    # 用于标识一次序列模型训练运行的字段。
    #
    # ``device`` 是其中之一。同一配置分别在 CPU 和 GPU 上拟合，属于两次不同的拟合：
    # 两者使用的计算内核和归约顺序不同，
    # 非确定性特征也不同（``reference/gpu-reproducibility.md``），因此不能
    # 共用同一个 ``training_hash``。若标识中缺少设备字段，已完成的 CPU 运行就会通过
    # 用于判定 GPU 拟合已完成的检查，导致 GPU 拟合被跳过，运行结果也就登记在
    # 实际未使用的设备名下。设备索引会被去掉：``cuda:0`` 和 ``cuda:1`` 表示
    # 数值结果来自同一类设备。
    """The identity-bearing fields of one sequence training run.

    ``device`` is one of them. Two fits of the same configuration on CPU and on GPU are
    not the same fit - different kernels, different reduction orders, a different
    nondeterminism profile (``reference/gpu-reproducibility.md``) - so they must not
    share a ``training_hash``. Without it a completed CPU run satisfies the
    already-complete check that skips a GPU fit, and a run registers under a device it
    did not have. The device index is dropped: ``cuda:0`` and ``cuda:1`` are the same
    claim about what the numbers came from.
    """
    from case_studies.utils.darts_forecasting import darts_training_identity, uses_darts_backend

    params = dict(identity_params or {})
    params["device"] = torch.device(str(device).lower().replace("gpu", "cuda")).type
    # 每个序列训练标识都应包含数据准备版本，包括那些未经运行器自身规格构建的标识。
    # `us_equities_panel/12_dl_weekly.py` 直接通过此函数注册。
    # 如果省略该版本，即使 #767 已经改变了拟合使用的设计矩阵，
    # 该笔记本仍会沿用版本 1 的标识。表 13.5 引用的正是这个笔记本，
    # 因此过时的标识会被当作本次拟合的结果。
    params["sequence_preparation"] = SEQUENCE_PREPARATION_VERSION
    if input_data_spec is not None:
        if uses_darts_backend([config]):
            if case_study is None:
                raise ValueError("Darts identity requires case_study")
            params.update(
                darts_training_identity(
                    config,
                    label_col,
                    case_study=case_study,
                    input_data_spec=input_data_spec,
                    max_train_sequences=max_train_sequences,
                    train_sequence_stride=train_sequence_stride,
                )
            )
        else:
            params.update(
                {
                    "batch_size": config.get("batch_size", 2048),
                    "input_data_spec": input_data_spec,
                    "lookback": config.get("params", {}).get("lookback", 60),
                    "max_train_sequences": max_train_sequences,
                    # 仅在显式声明步长时写入：`computation` 整体参与哈希计算，且已注册的
                    # 序列模型运行均未按指定步长抽取窗口。
                    **(
                        {"train_sequence_stride": train_sequence_stride}
                        if train_sequence_stride
                        else {}
                    ),
                }
            )
    return params or None


def run_dl_cv(
    dataset_pd: pd.DataFrame,
    splits: list[dict[str, Any]],
    *,
    configs: list[dict[str, Any]],
    n_features: int,
    feature_names: list[str],
    label_col: str,
    date_col: str,
    entity_col: str = "symbol",
    device: str = "cuda",
    save_dir: Path | None = None,
    max_train_sequences: int = 0,
    max_predict_sequences: int = 0,
    train_sequence_stride: int = 0,
    register: bool = False,
    case_study: str | None = None,
    notebook: str | None = None,
    selected_folds: list[int] | None = None,
    already_fitted_folds: Sequence[int] | None = None,
    temporal_by_fold=None,
    temporal_keys: list[str] | None = None,
    temporal_feature_names: list[str] | None = None,
    force_retrain: bool = False,
    prediction_split: str = "validation",
    identity_params: dict[str, Any] | None = None,
    input_data_spec: dict[str, Any] | None = None,
    checkpoint_root: Path | None = None,
    strict: bool = False,
    seed: int = RANDOM_SEED,
    num_threads: int = 8,
) -> dict[str, Any]:
    # 中文说明
    # 对深度学习模型进行前向滚动交叉验证，并在设有检查点的训练轮次评估 IC。
    #
    # 所有训练参数（n_epochs、batch_size、lookback、checkpoint_interval）
    # 均从各自的配置字典读取。配置字典由 ``load_configs()`` 提供。
    #
    # 参数
    # ----------
    # dataset_pd : pandas DataFrame
    #     完整的数据集，包含特征列、标签列、日期列和实体列。
    # splits : list[dict]
    #     generate_cv_splits() 生成的前向滚动划分。
    # configs : list[dict]
    #     ``load_configs()`` 提供的配置字典。每个字典都必须包含 ``config_name``、
    #     ``params``（含 ``architecture`` 和该架构专用的关键字参数），
    #     以及训练参数 ``n_epochs``、``batch_size``、``checkpoint_interval``。
    #     ``params.lookback`` 控制序列长度。
    # n_features : int
    #     输入特征数（用于传入模型架构的构造函数）。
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
    #     保存模型检查点和预测结果的目录。
    #
    # 返回值
    # -------
    # 包含以下键的字典：
    #     grid_results: list[dict] — 各配置的结果，按各自的最佳 IC 排名
    #     best_config_name: str
    #     best_epoch: int
    #     best_ic: float
    #     predictions: pl.DataFrame — 最佳配置的样本外预测
    #     all_predictions: pl.DataFrame — 所有配置 × 训练轮次检查点的预测结果
    #     fold_metrics: pl.DataFrame — 最佳配置在各折的横截面 IC
    #     all_learning_curves: pl.DataFrame — IC × 训练轮次 × 配置
    """Walk-forward DL CV with epoch-checkpoint IC evaluation.

    All training parameters (n_epochs, batch_size, lookback, checkpoint_interval)
    are read from each config dict. Config dicts come from ``load_configs()``.

    Parameters
    ----------
    dataset_pd : pandas DataFrame
        Full dataset with features, label, date, and entity columns.
    splits : list[dict]
        Walk-forward splits from generate_cv_splits().
    configs : list[dict]
        Config dicts from ``load_configs()``. Each must have ``config_name``,
        ``params`` (with ``architecture`` and architecture-specific kwargs),
        and training params: ``n_epochs``, ``batch_size``, ``checkpoint_interval``.
        ``params.lookback`` controls sequence length.
    n_features : int
        Number of input features (for architecture constructor injection).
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
        Directory to save model checkpoints and predictions.

    Returns
    -------
    dict with keys:
        grid_results: list[dict] — per-config results ranked by best IC
        best_config_name: str
        best_epoch: int
        best_ic: float
        predictions: pl.DataFrame — OOS predictions from best config
        all_predictions: pl.DataFrame — predictions for ALL configs × epoch checkpoints
        fold_metrics: pl.DataFrame — per-fold cross-sectional IC for best config
        all_learning_curves: pl.DataFrame — IC × epoch × config
    """
    from case_studies.utils.darts_forecasting import (
        run_darts_cv,
        uses_darts_backend,
    )

    _configure_sequence_runtime(
        _sequence_runtime_spec(device, seed=int(seed), num_threads=int(num_threads))
    )

    cadences = {cfg.get("params", {}).get("decision_cadence") for cfg in configs}
    if len(cadences) > 1:
        raise ValueError("sequence configurations with different decision cadences must run apart")
    decision_cadence = next(iter(cadences), None)
    dataset_pd = _select_sequence_observations(
        dataset_pd,
        date_col=date_col,
        cadence=decision_cadence,
        calendar=None,
    )
    assert isinstance(dataset_pd, pd.DataFrame)

    if register and save_dir is None:
        raise ValueError(
            "register=True requires save_dir for incremental prediction saves. "
            "Pass save_dir=CASE_DIR / 'run_log' / 'training' / 'deep_learning'"
        )

    cached_result = None

    def _config_identity_params(cfg: dict[str, Any]) -> dict[str, Any] | None:
        return sequence_identity_params(
            cfg,
            identity_params=identity_params,
            input_data_spec=input_data_spec,
            label_col=label_col,
            case_study=case_study,
            max_train_sequences=max_train_sequences,
            train_sequence_stride=train_sequence_stride,
            device=device,
        )

    from case_studies.utils.registry import build_training_spec

    training_specs = {
        cfg["config_name"]: build_training_spec(
            cfg["family"],
            cfg["config_name"],
            label_col,
            n_folds=len(splits),
            n_epochs=cfg.get("n_epochs"),
            extra_params=_config_identity_params(cfg),
        )
        for cfg in configs
    }

    # 过滤掉 training_hash 对应的训练已完成的配置（除非启用
    # force_retrain）。逐折训练无法在一折中途跳过个别配置，
    # 因此必须在逐折循环开始前完成筛选。
    if register and case_study and not force_retrain:
        from case_studies.utils.registry import (
            load_prediction_sets,
            training_hash_from_spec,
            training_run_status,
        )

        pending_configs = []
        cached_configs = []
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
                        from case_studies.utils.deep_model_state import declared_epoch_checkpoints

                        checkpoint_values = declared_epoch_checkpoints(
                            int(cfg.get("n_epochs", 100)),
                            int(cfg.get("checkpoint_interval", 5)),
                        )
                        fold_ids = tuple(int(split["fold"]) for split in splits)
                        if uses_darts_backend([cfg]):
                            from case_studies.utils.darts_forecasting import (
                                validate_darts_checkpoint_population,
                            )

                            validate_darts_checkpoint_population(
                                checkpoint_root,
                                config_name=cfg["config_name"],
                                fold_ids=fold_ids,
                                checkpoints=checkpoint_values,
                                architecture=cfg["params"]["architecture"],
                            )
                        else:
                            from case_studies.utils.deep_model_state import (
                                validate_deep_checkpoint_population,
                            )

                            validate_deep_checkpoint_population(
                                checkpoint_root,
                                config_name=cfg["config_name"],
                                fold_ids=fold_ids,
                                checkpoints=checkpoint_values,
                                architecture=resolve_arch_name(cfg["config_name"]),
                            )
                    # 显示文字：跳过 `{cfg['config_name']:25s}`  (`{status.summary()}`, 数据划分=`{prediction_split}`)
                    print(
                        f"  SKIP {cfg['config_name']:25s}  ({status.summary()}, split={prediction_split})"
                    )
                    cached_configs.append(cfg)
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
                # 显示文字：警告：检查是否可跳过 `{cfg['config_name']}` 时失败：`{exc}`
                print(f"  WARN: skip-check failed for {cfg['config_name']}: {exc}")
            pending_configs.append(cfg)

        if cached_configs:
            cached_result = rebuild_cv_result_from_registry(
                case_study,
                cached_configs,
                label_col=label_col,
                n_folds=len(splits),
                prediction_split=prediction_split,
                date_col=date_col,
                entity_col=entity_col,
                training_specs=training_specs,
            )
        if not pending_configs:
            # 显示文字：所有配置均已完成，已从注册表重建结果。
            print("All configs already complete - rebuilt results from the registry.")
            assert cached_result is not None
            return cached_result
        configs = pending_configs

    if register and case_study and force_retrain:
        from case_studies.utils.registry import clear_prediction_sets, training_hash_from_spec

        for cfg in configs:
            # 此处使用本次运行注册时的规格，不能仅取其中部分字段
            # 另建一份规格。过去在此处重建规格时漏掉了 `extra_params`，导致清理操作针对的是
            # 一个从未写入任何结果的哈希值。因此，所有过时的预测集在重新训练后
            # 仍与新预测集并存。以前，如果调用方既不传入 `identity_params`，
            # 也不传入 `input_data_spec`，两份规格就会一致，所以这个问题
            # 一直未被发现。`sequence_identity_params` 始终会输出 `device`，因此从现在起，
            # 无论谁调用，两份规格都不可能再一致。
            removed = clear_prediction_sets(
                case_study,
                training_hash_from_spec(training_specs[cfg["config_name"]]),
                split=prediction_split,
            )
            if removed["prediction_sets"]:
                # 显示文字：已清除 `{cfg['config_name']}` 的 `{removed['prediction_sets']}` 个既有 `{prediction_split}` 检查点
                print(
                    f"  cleared {removed['prediction_sets']} prior {prediction_split} "
                    f"checkpoint(s) for {cfg['config_name']}"
                )

    # 在调用任一后端之前执行此步骤。过去这段代码位于 `run_darts_cv` 的调用之后，
    # 导致该函数收到全部数据划分。因此，Darts 恢复运行时会重新拟合已接管的折，
    # 并在第一折就因检查点不可覆盖而发生冲突。
    adopted = {int(fold) for fold in (already_fitted_folds or [])}
    if adopted and not uses_darts_backend(configs):
        # 原生后端恢复运行时，使用
        # `save_dir/_incremental` 下的预测分片汇总结果。这些分片由已接管的折在上次运行
        # 中断前写入，此后一直保留。`clear_fold_predictions` 只在开始处理某折时删除
        # 匹配该 `(config, fold)` 模式的文件，因此只有重新拟合的折会失去原有分片。
        # 若某折的分片已丢失，就无法用该折计算检查点指标。
        # 如果仍然接管该折，每个检查点都会因未覆盖所有预期折而被跳过，
        # 最终没有结果可供汇总。此时应重新拟合该折，代价仅为一折的训练，
        # 否则即使已花费资源拟合其余各折，
        # 整个恢复运行仍会失败。
        adopted = _folds_with_prediction_shards(save_dir, configs, adopted)
    if selected_folds:
        selected = {int(fold) for fold in selected_folds}
        splits = [split for split in splits if int(split["fold"]) in selected]
        # 显示文字：选定的折：`{sorted(selected)}`
        print(f"Selected folds: {sorted(selected)}")
        if not splits:
            raise ValueError(f"No splits matched selected_folds={selected_folds}")
    if adopted:
        splits = [split for split in splits if int(split["fold"]) not in adopted]
        # 显示文字：以下折已拟合，跳过重新拟合：`{sorted(adopted)}`
        print(f"Already fitted, not refitting: {sorted(adopted)}")
        if not splits:
            raise ValueError("every declared fold is already fitted; nothing to run")

    if uses_darts_backend(configs):
        fresh_result = run_darts_cv(
            dataset_pd,
            splits,
            configs=configs,
            feature_names=feature_names,
            label_col=label_col,
            date_col=date_col,
            entity_col=entity_col,
            device=device,
            save_dir=save_dir,
            max_train_sequences=max_train_sequences,
            train_sequence_stride=train_sequence_stride,
            register=register,
            case_study=case_study,
            notebook=notebook,
            prediction_split=prediction_split,
            identity_params=identity_params,
            input_data_spec=input_data_spec,
            temporal_by_fold=temporal_by_fold,
            temporal_keys=temporal_keys,
            temporal_feature_names=temporal_feature_names,
            checkpoint_root=checkpoint_root,
            strict=strict,
            already_fitted_folds=sorted(adopted),
        )
        if cached_result is not None:
            return combine_cv_results(
                [cached_result, fresh_result],
                date_col=date_col,
                entity_col=entity_col,
            )
        return fresh_result

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for deep learning, but CUDA is unavailable")
    torch_device = torch.device(device)

    seed_everything(seed)

    # 从配置中提取回看长度（逐折构建序列时，各配置的回看长度必须一致）
    lookback = configs[0].get("params", {}).get("lookback", 60)
    calendar_id = None
    if case_study:
        from utils.cv_splits import make_walk_forward_config

        calendar_id = make_walk_forward_config(case_study, date_col=date_col).calendar_id

    dates_series = dataset_pd[date_col]

    # 逐折网格搜索：每次为一折创建序列，在该折上训练所有
    # 配置，释放数据后再处理下一折。
    # 这样，内存中一次只需保留一折的张量，这对大型数据集至关重要
    # （例如 us_equities_panel：9M+ 行 × 16 折）。
    # 显示文字：逐折交叉验证：`{len(splits)}` 折 × `{len(configs)}` 个配置 × 回看长度 `{lookback}`
    print(f"Fold-major CV: {len(splits)} folds × {len(configs)} configs × {lookback} lookback")

    # 各配置的累加器（轻量，仅保存预测结果和 IC）
    config_acc: dict[str, dict[str, Any]] = {}
    for cfg in configs:
        config_acc[cfg["config_name"]] = {
            "fold_checkpoint_ics": {},  # {epoch: [ic_per_fold]}
            "preds": [],
            "elapsed_s": 0.0,
            "started_at": None,
        }

    n_valid_folds = 0
    # 这里应计入已接管的折。上面的代码会读回这些折的分片，其检查点也已位于
    # 暂存目录树中，因此逐检查点核对覆盖范围时，以及验证目录树时，
    # 都必须将这些折计入预期范围。否则，前一项检查会跳过
    # 所有检查点，后一项检查会将这些折的检查点视为未声明的产物。
    expected_fold_ids: list[int] = sorted(adopted)

    _has_fold_temporal = temporal_by_fold is not None and temporal_keys and temporal_feature_names

    for split in splits:
        # 折编号是拟合过程的输入，并非仅用于标记结果：对窗口重新编号会改变
        # 每个窗口的随机种子。见 `folds.fold_seed`。
        seed_everything(fold_seed(seed, split["fold"]))

        train_mask = (dates_series >= split["train_start"]) & (dates_series <= split["train_end"])
        val_mask = (dates_series >= split["val_start"]) & (dates_series <= split["val_end"])

        # 显示文字：第 `{split['fold']}` 折：正在创建序列...
        print(f"\n  Fold {split['fold']}: creating sequences...")
        train_store, val_store, fold_info = prepare_fold_sequence_stores(
            dataset_pd,
            train_mask=train_mask,
            val_mask=val_mask,
            feature_names=feature_names,
            label_col=label_col,
            date_col=date_col,
            entity_col=entity_col,
            lookback=lookback,
            max_train_sequences=max_train_sequences,
            max_predict_sequences=max_predict_sequences,
            train_sequence_stride=train_sequence_stride,
            temporal_by_fold=temporal_by_fold if _has_fold_temporal else None,
            temporal_keys=temporal_keys,
            temporal_feature_names=temporal_feature_names,
            fold_id=split["fold"],
            val_start=split["val_start"],
            calendar_id=calendar_id,
        )

        if fold_info["train_sequences"] < 100 or fold_info["val_sequences"] < 50:
            if strict:
                raise ValueError(
                    f"Fold {split['fold']} is too small: "
                    f"train={fold_info['train_sequences']}, val={fold_info['val_sequences']}"
                )
            # 显示文字：已跳过（训练序列数=`{fold_info['train_sequences']}`, 验证序列数=`{fold_info['val_sequences']}`）
            print(
                "    Skipped "
                f"(train={fold_info['train_sequences']}, val={fold_info['val_sequences']})"
            )
            continue

        # 显示文字：训练集=`{fold_info['train_sequences']:,}` 个序列，覆盖 `{fold_info['train_symbols']}` 个标的
        print(
            f"    train={fold_info['train_sequences']:,} seq across "
            f"{fold_info['train_symbols']} symbols"
        )
        # 显示文字：验证集=`{fold_info['val_sequences']:,}` 个序列，覆盖 `{fold_info['val_symbols']}` 个标的
        print(
            f"    val={fold_info['val_sequences']:,} seq across {fold_info['val_symbols']} symbols"
        )
        print("    creating datasets...")

        train_ds = FoldSequenceDataset(train_store, device=torch_device)
        val_ds = FoldSequenceDataset(val_store, include_metadata=True, device=torch_device)

        # 模型架构的输入宽度取决于数据加载器实际输出的特征数，
        # 不能只看调用方声明的数量。序列存储会在数据特征之后追加
        # 观测掩码和距上次观测的期数。
        # 如果调用方只统计数据特征，构建的模型就会比传入的批次
        # 少几个输入维度，第一次前向传播便会因形状不匹配而失败，
        # 而报错信息既不会提到掩码，也不会指出问题来自调用方。
        store_width = int(train_store.features[0].shape[1])
        if n_features != store_width:
            declared = [name for name in feature_names if name not in GAP_MASK_FEATURES]
            if n_features != len(declared):
                raise ValueError(
                    f"n_features={n_features} matches neither the declared data features "
                    f"({len(declared)}) nor the sequence store's width ({store_width})"
                )
            n_features = store_width

        n_train_seq = len(train_ds)
        n_val_seq = len(val_ds)
        n_valid_folds += 1
        expected_fold_ids.append(int(split["fold"]))
        # 显示文字：数据集已就绪
        print("    datasets ready")

        # 先在该折上训练所有配置，再释放该折的数据
        for cfg in configs:
            config_name = cfg["config_name"]
            cfg_n_epochs = cfg.get("n_epochs", 100)
            cfg_batch_size = cfg.get("batch_size", 2048)
            cfg_checkpoint = cfg.get("checkpoint_interval", 5)
            arch_name = cfg["params"].get("architecture", resolve_arch_name(config_name))
            arch_kwargs = build_arch_kwargs(cfg, n_features, lookback)

            if config_acc[config_name]["started_at"] is None:
                config_acc[config_name]["started_at"] = datetime.now(UTC).isoformat()
            t0 = time.perf_counter()
            print(f"    {config_name}:")

            # num_workers 保持为 0，采样器和随机种子也完全沿用原设置：
            # 后两者共同决定哪些序列分到哪个批次，已注册的结果
            # 正是在这些设置下得到的。改变的只是批次数据的提取方式，
            # 现在由数据集的 __getitems__ 通过一次索引操作完成。
            # 固定内存用于存放等待复制到显卡的主机张量。如果数据集
            # 直接在显卡上提取批次，就无需这次复制，也没有内存需要固定。
            train_loader = DataLoader(
                train_ds,
                batch_size=cfg_batch_size,
                shuffle=True,
                num_workers=0,
                pin_memory=torch_device.type == "cuda" and not train_ds.returns_device_tensors,
                collate_fn=collate_sequences,
            )
            val_loader = DataLoader(
                val_ds,
                batch_size=cfg_batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=torch_device.type == "cuda" and not val_ds.returns_device_tensors,
                collate_fn=collate_with_metadata,
            )

            model = create_model(arch_name, arch_kwargs)

            epoch_rows: list[dict[str, Any]] = []
            incr_dir = save_dir / "_incremental" if save_dir is not None else None
            log_dir = save_dir / "_incremental_logs" if save_dir is not None else None
            y_val_store = val_dates_store = val_entities_store = None
            if incr_dir is not None:
                incr_dir.mkdir(parents=True, exist_ok=True)
                clear_fold_predictions(incr_dir, config_name, split["fold"])
                y_val_store, val_dates_store, val_entities_store = materialize_store_metadata(
                    val_store
                )
            if log_dir is not None:
                log_dir.mkdir(parents=True, exist_ok=True)

            def _on_checkpoint(
                checkpoint_preds_so_far: dict[int, np.ndarray],
                y_val_full: np.ndarray,
                val_dates_full: np.ndarray,
                val_entities_full: np.ndarray,
                *,
                _incr_dir: Path | None = incr_dir,
                _config_name: str = config_name,
                _fold: int = split["fold"],
            ) -> None:
                if _incr_dir is None:
                    return
                flush_fold_predictions(
                    _incr_dir,
                    _config_name,
                    _fold,
                    checkpoint_preds_so_far,
                    val_dates_full,
                    val_entities_full,
                    y_val_full,
                    date_col,
                    entity_col,
                )

            def _on_epoch(
                epoch_row: dict[str, Any],
                *,
                _config_name: str = config_name,
                _fold: int = split["fold"],
                _n_train_seq: int = n_train_seq,
                _n_val_seq: int = n_val_seq,
                _epoch_rows: list[dict[str, Any]] = epoch_rows,
                _log_dir: Path | None = log_dir,
            ) -> None:
                row = {
                    "config": _config_name,
                    "fold": _fold,
                    "epoch": int(epoch_row["epoch"]),
                    "train_loss": float(epoch_row["train_loss"]),
                    "val_loss": (
                        float(epoch_row["val_loss"]) if epoch_row["val_loss"] is not None else None
                    ),
                    "ic": float(epoch_row["ic"]) if epoch_row["ic"] is not None else None,
                    "epoch_s": float(epoch_row["epoch_s"]),
                    "n_train": _n_train_seq,
                    "n_val": _n_val_seq,
                }
                _epoch_rows.append(row)
                if _log_dir is not None:
                    flush_fold_training_log(_log_dir, _config_name, _fold, _epoch_rows)

            train_kwargs: dict[str, Any] = {}
            if checkpoint_root is not None:
                from case_studies.utils.deep_model_state import (
                    deep_checkpoint_path,
                    write_deep_checkpoint,
                )

                if train_store.feature_mean is None or train_store.feature_scale is None:
                    raise ValueError("sequence fold has no fitted preprocessing state")
                preprocessing = {
                    "feature_names": list(feature_names),
                    "mean": train_store.feature_mean.copy(),
                    "scale": train_store.feature_scale.copy(),
                    "lookback": int(lookback),
                }

                def persist_state(
                    epoch: int,
                    fitted_model: nn.Module,
                    *,
                    _fold: int = int(split["fold"]),
                    _config_name: str = config_name,
                    _architecture: str = arch_name,
                    _model_kwargs: dict[str, Any] = arch_kwargs,
                    _preprocessing: dict[str, Any] = preprocessing,
                ) -> None:
                    write_deep_checkpoint(
                        deep_checkpoint_path(checkpoint_root, _config_name, _fold, epoch),
                        model=fitted_model,
                        architecture=_architecture,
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

            checkpoint_ics, epoch_losses = _train_one_config(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                n_epochs=cfg_n_epochs,
                checkpoint_interval=cfg_checkpoint,
                device=torch_device,
                checkpoint_callback=_on_checkpoint,
                epoch_callback=_on_epoch,
                **train_kwargs,
            )

            elapsed = time.perf_counter() - t0
            acc = config_acc[config_name]
            acc["elapsed_s"] += elapsed

            # 按检查点汇集各折的 IC
            for ep, ic in checkpoint_ics.items():
                acc["fold_checkpoint_ics"].setdefault(ep, []).append(ic)

            best_ep = max(checkpoint_ics, key=lambda e: checkpoint_ics[e])
            for row in epoch_rows:
                row["elapsed_s"] = round(elapsed, 1)
                row["best_epoch"] = best_ep
                row["best_ic"] = float(checkpoint_ics[best_ep])
            acc.setdefault("training_log", []).extend(epoch_rows)

            del model, train_loader, val_loader
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # 显示文字：best_ep=`{best_ep}`, IC=`{checkpoint_ics[best_ep]:+.4f}` (`{elapsed:.1f}`s, `{len(checkpoint_ics)}` 个检查点)
            print(
                f"      best_ep={best_ep}, "
                f"IC={checkpoint_ics[best_ep]:+.4f} "
                f"({elapsed:.1f}s, {len(checkpoint_ics)} checkpoints)"
            )

        # 在创建下一折的序列前，先释放当前折的数据。数据集可能将
        # 当前折的特征保存在显卡上，因此要释放这些显存块供机器上的其他任务使用，
        # 以免一直占用到进程退出。
        del train_ds, val_ds, train_store, val_store
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if n_valid_folds == 0:
        raise ValueError("No valid folds created. Check data size vs lookback.")

    # 后处理每次读回一个 (config, checkpoint) 切片，用完即释放。
    # 过去会先将所有增量保存的结果重新组装成一个数据框，再从中提取
    # 切片。因此，当每个配置和每个训练轮次的副本占用内存时，整套预测结果
    # 仍常驻内存，组装出的结果又成了第四份。一个序列模型配置
    # 涵盖每一折的每个检查点：两折上有二十个检查点，而梯度提升只有十个。
    # nasdaq 的一折就有四百万行验证数据，因此
    # 每份副本都很大。
    incr_dir = save_dir / "_incremental" if save_dir is not None else None
    shards_by_config: dict[str, dict[int, list[Path]]] = {}
    if incr_dir is not None and incr_dir.exists():
        for shard_cfg in configs:
            by_epoch: dict[int, list[Path]] = {}
            for _stem, shard_epoch, shard_path in incremental_prediction_shards(
                incr_dir, shard_cfg["config_name"]
            ):
                by_epoch.setdefault(shard_epoch, []).append(shard_path)
            shards_by_config[shard_cfg["config_name"]] = by_epoch

    # --- 按配置汇总结果（后处理） ---
    config_results: list[dict[str, Any]] = []
    all_curves: list[dict] = []
    training_log: list[dict] = []
    # 按循环查找到的顺序，记录每个覆盖全部折的检查点对应的 (config, epoch)。
    # 组装结果时按此顺序读回分片。
    complete_slices: list[tuple[str, int]] = []
    log_dir = save_dir / "_incremental_logs" if save_dir is not None else None
    incremental_logs = pl.DataFrame()
    if log_dir is not None and log_dir.exists():
        log_files = sorted(log_dir.glob("*.parquet"))
        if log_files:
            incremental_logs = pl.concat(
                [pl.read_parquet(f) for f in log_files], how="diagonal_relaxed"
            )

    for cfg in configs:
        config_name = cfg["config_name"]
        acc = config_acc[config_name]
        cfg_shards = shards_by_config.get(config_name, {})

        epoch_scores: list[tuple[int, float, float, int]] = []
        for epoch in sorted(cfg_shards):
            ep_df = _read_prediction_shards(cfg_shards[epoch])
            fold_ids = sorted(ep_df["fold_id"].unique().to_list())
            if fold_ids != sorted(expected_fold_ids):
                del ep_df
                continue
            metrics = _decision_time_checkpoint_metrics(
                ep_df,
                date_col=date_col,
                entity_col=entity_col,
            )
            del ep_df
            ic_mean = float(metrics["ic_mean"])
            ic_std = float(metrics["ic_std"])
            ic_n_days = int(metrics["ic_n_days"])
            all_curves.append(
                {
                    "config": config_name,
                    "epoch": epoch,
                    "ic_mean": ic_mean,
                    "ic_std": ic_std,
                    "ic_n_days": ic_n_days,
                }
            )
            complete_slices.append((config_name, int(epoch)))
            epoch_scores.append((epoch, ic_mean, ic_std, ic_n_days))

        if epoch_scores:
            full_coverage = max(item[3] for item in epoch_scores)
            eligible_scores = [item for item in epoch_scores if item[3] == full_coverage]
            best_cp, best_ic_val, _best_ic_std, best_ic_n_days = max(
                eligible_scores, key=lambda item: item[1]
            )
        else:
            best_cp = 0
            best_ic_val = float("nan")
            best_ic_n_days = 0

        config_results.append(
            {
                "config_name": config_name,
                "best_epoch": best_cp,
                "best_ic": best_ic_val,
                "ic_n_days": best_ic_n_days,
                "elapsed_s": acc["elapsed_s"],
                "started_at": acc["started_at"],
            }
        )

        if incremental_logs.height > 0:
            cfg_logs = incremental_logs.filter(pl.col("config") == config_name)
            if cfg_logs.height > 0:
                training_log.extend(cfg_logs.to_dicts())
        else:
            for entry in acc.get("training_log", []):
                training_log.append({"config": config_name, **entry})

        # 显示文字：`{config_name}`：最佳训练轮次 best_epoch=`{best_cp}`，信息系数 IC=`{best_ic_val:+.4f}`（耗时 `{acc['elapsed_s']:.1f}` 秒）
        print(
            f"  {config_name}: best_epoch={best_cp}, IC={best_ic_val:+.4f} ({acc['elapsed_s']:.1f}s)"
        )

        if checkpoint_root is not None:
            from case_studies.utils.deep_model_state import (
                declared_epoch_checkpoints,
                validate_deep_checkpoint_population,
            )

            validate_deep_checkpoint_population(
                checkpoint_root,
                config_name=config_name,
                fold_ids=tuple(sorted(set(expected_fold_ids) | adopted)),
                checkpoints=declared_epoch_checkpoints(
                    int(cfg.get("n_epochs", 100)),
                    int(cfg.get("checkpoint_interval", 5)),
                ),
                architecture=resolve_arch_name(config_name),
            )

        # 增量注册：汇总完成后立即持久化每个完整检查点的结果。
        # 如果只注册原始 IC 最高的检查点，而该检查点在部分验证日期的
        # 日度 IC 又无定义，读取结果的一方就无法
        # 按检查点应用覆盖范围检查。
        if register and case_study and epoch_scores:
            try:
                from case_studies.utils.registry import register_prediction_set

                arch = resolve_arch_name(config_name)
                cfg_curves_df = pl.DataFrame([c for c in all_curves if c["config"] == config_name])
                epoch_ic = {epoch: ic for epoch, ic, _std, _days in epoch_scores}
                epochs = sorted(cfg_shards)
                first_ep = best_cp if best_cp in epochs else epochs[0]
                first_slice = _read_prediction_shards(cfg_shards[first_ep]).drop("config", "epoch")
                t_hash = _register_dl_config(
                    case_study=case_study,
                    label=label_col,
                    config_name=config_name,
                    architecture=arch,
                    n_epochs=cfg.get("n_epochs"),
                    best_epoch=int(first_ep),
                    lookback=lookback,
                    n_folds=len(splits),
                    ic_mean=epoch_ic.get(first_ep, best_ic_val),
                    predictions=first_slice,
                    notebook=notebook,
                    learning_curves=cfg_curves_df if cfg_curves_df.height > 0 else None,
                    started_at=acc.get("started_at"),
                    elapsed_s=acc.get("elapsed_s"),
                    prediction_split=prediction_split,
                    identity_params=_config_identity_params(cfg),
                )
                del first_slice
                for epoch, _ic, _epoch_std, _days in epoch_scores:
                    if epoch == first_ep:
                        continue
                    epoch_preds = _read_prediction_shards(cfg_shards[epoch]).drop("config", "epoch")
                    register_prediction_set(
                        case_study,
                        training_hash=t_hash,
                        checkpoint_value=int(epoch),
                        checkpoint_kind="epoch",
                        split=prediction_split,
                        predictions=epoch_preds,
                        metrics={"ic_mean": epoch_ic[epoch]},
                    )
                    del epoch_preds
                # 显示文字：已增量注册 `{config_name}`（共 `{len(epoch_scores)}` 个按训练轮次划分的切片）
                print(
                    f"    registered {config_name} incrementally "
                    f"({len(epoch_scores)} per-epoch slices)"
                )
            except Exception as exc:
                if strict:
                    raise
                # 显示文字：警告：`{config_name}` 增量注册失败：`{exc}`
                print(f"    WARN: incremental registration failed for {config_name}: {exc}")

    del config_acc
    gc.collect()

    # 按循环记录的顺序读取，这与对单个数据框按
    # (config, checkpoint) 切片所得的顺序一致：先按配置，再按检查点，最后按折。
    complete_predictions = _read_prediction_shards(
        [
            shard
            for slice_config, slice_epoch in complete_slices
            for shard in shards_by_config[slice_config][slice_epoch]
        ]
    )
    gc.collect()

    learning_curves = pl.DataFrame(all_curves) if all_curves else pl.DataFrame()
    training_log_df = pl.DataFrame(training_log) if training_log else pl.DataFrame()
    fresh_result = assemble_cv_result(
        learning_curves,
        complete_predictions,
        date_col=date_col,
        entity_col=entity_col,
        metadata={row["config_name"]: row for row in config_results},
        training_log=training_log_df,
    )
    predictions = fresh_result["predictions"]

    # 显示文字：最佳配置：`{fresh_result['best_config_name']}` @ 第 `{fresh_result['best_epoch']}` 轮 (IC=`{fresh_result['best_ic']:+.4f}`)
    print(
        f"\n  Best: {fresh_result['best_config_name']} @ epoch "
        f"{fresh_result['best_epoch']} (IC={fresh_result['best_ic']:+.4f})"
    )

    # 保存最终输出
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        if predictions.height > 0:
            _save_parquet(save_dir / "predictions.parquet", predictions)
        if complete_predictions.height > 0:
            _save_parquet(save_dir / "all_predictions.parquet", complete_predictions)
        if learning_curves.height > 0:
            _save_parquet(save_dir / "learning_curves.parquet", learning_curves)
        if training_log_df.height > 0:
            _save_parquet(save_dir / "training_log.parquet", training_log_df)
        # 显示文字：已保存到 `{save_dir}`
        print(f"  Saved to {save_dir}")

    # 注意：上方的逐配置汇总循环会增量注册每个配置
    # （在算出该配置的 best_epoch 后立即注册）。
    # 为避免重复写入，旧的批量注册代码块已移除。

    if cached_result is not None:
        return combine_cv_results(
            [cached_result, fresh_result],
            date_col=date_col,
            entity_col=entity_col,
        )
    return fresh_result


# 已弃用的私有别名。三十个笔记本单元格仍导入这些带前导下划线的名称，
# 也正是这个下划线让它们看起来像私有接口。它们其实都是
# 跨模块接口，现已公开。在各个笔记本改用公开名称并重新执行之前，
# 这些别名可让原有调用继续工作，待最后一个笔记本完成迁移后再移除。
_resolve_arch_name = resolve_arch_name
_build_arch_kwargs = build_arch_kwargs
