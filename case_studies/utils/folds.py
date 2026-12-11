# 中文说明
# 各折数据只准备一次，供所有模型族共享。
#
# 准备一折数据的开销很大，却与随后要用这折数据拟合的模型无关。
# 按滚动前推窗口切片、用该折自己的特征值替换基于模型生成的特征列、
# 删除标签缺失的行，以及对训练行进行子采样，这些操作都只取决于
# 案例研究、标签、划分集合、特征列表和采样比例。只要这五项相同，
# 任何模型族的任何配置所需的数组都完全相同。
#
# 在引入本模块之前，各模型族都各自实现了这套流程，每种配置都要重新执行一遍。
# 在 ``etfs`` 上，加载连接后的数据集耗时 1.9s，准备八折数据耗时 10.1s。
# 仅线性模型的笔记本就把这项耗时 10.1s 的工作重复了二十八次，每种配置一次，
# 输出却完全相同。各模型族的区别只在于随后如何处理数组：线性模型填补缺失值，
# 并将数据标准化为 float64 数组；梯度提升模型将数组转换为 float32，并把缺失值
# 交给 LightGBM 处理。这部分的开销很小。
#
# 因此，准备工作分为两部分。:func:`prepare_raw_folds` 只执行一次开销较大且与模型族无关的
# 部分，并缓存其结果。下面的适配器 :func:`standardized_fold` 和 :func:`gbm_fold`
# 在此基础上完成开销较小、因模型族而异的部分。
#
# 数值计算方式在这里统一确定，不由调用方决定。在执行任何归约运算前，先将数组转换为 C 连续布局，
# 因为即使对同一组值求和，内存布局不同，结果的最低几位也会不同。
# 仅这一点就使旧实现中的 polars 和 pandas 两条路径算出的标准化设计矩阵相差
# 1.4e-11。这个差异足以改变一个由数据推导出的超参数，
# 使同一次训练产生两个不同的标识。
#
# ``FOLD_PREPARATION_VERSION`` 声明本模块的行为版本。如果这里的改动会改变拟合结果，
# 就应递增版本号。训练标识采用该版本号，取代本文件字节内容的哈希值。
# 这样，重构、日志和注释的改动不会使已登记的结果失效，而准备行为的实质性变化会使其失效。
# ``tests/test_folds.py`` 固定了准备所得数组的预期摘要，准备结果一变，测试就会失败。
# 这样便能通过测试落实版本约定，
# 无需单靠人记得更新版本号。
"""Fold preparation, done once and shared by every model family.

Preparing a fold is expensive and has nothing to do with the model that will be fitted on it.
Slicing the walk-forward window, replacing the model-based feature columns with that fold's own
values, dropping rows whose label is missing and subsampling the training rows depend only on the
case study, the label, the split set, the feature list and the sampling fraction. Every
configuration of every family that shares those five things wants exactly the same arrays.

Before this module each family carried its own copy of that procedure and each configuration ran
it again. On ``etfs`` the joined dataset loads in 1.9s and the eight folds take 10.1s to prepare;
the linear notebook alone repeated those 10.1s twenty-eight times, once per configuration, for
identical output. The families differed only in what they did to the arrays afterwards - linear
imputes and standardises to float64, gradient boosting casts to float32 and hands the missing
values to LightGBM - which is the cheap part.

So preparation splits in two. :func:`prepare_raw_folds` does the expensive, family-independent
half once and caches it. The adapters below - :func:`standardized_fold`, :func:`gbm_fold` - do the
cheap, family-specific half on top of it.

Numerics are pinned here rather than left to the caller. Arrays are made C-contiguous before any
reduction runs over them, because a sum over the same values in a different memory layout does not
give the same last bits: the polars and pandas paths of the previous implementation disagreed by
1.4e-11 in the standardised design matrix for that reason alone, which was enough to move a
data-derived hyperparameter and fork a training identity.

``FOLD_PREPARATION_VERSION`` is the declared behaviour of this module. Bump it when a change here
would change a fitted result. It enters the training identity in place of a hash of this file's
bytes, so refactoring, logging and comments do not invalidate registered results while a real
change to preparation does. ``tests/test_folds.py`` pins the digest of the prepared arrays and
fails when preparation changes, which is what makes the declared version enforceable rather than
a promise to remember.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

__all__ = [
    "FOLD_PREPARATION_VERSION",
    "PREPROCESSING_ID",
    "RawFold",
    "clear_fold_cache",
    "clear_memo",
    "fold_cache_key",
    "fold_set_bytes",
    "folds_built",
    "holds_in_memory",
    "gbm_fold",
    "prepare_gbm_folds_from_mds",
    "iter_raw_folds",
    "prepare_raw_folds",
    "prepare_standardized_folds",
    "split_frames",
    "standardized_fold",
    "training_labels_for_split",
]

# 声明下方准备流程的行为版本。参见模块文档字符串。
FOLD_PREPARATION_VERSION = 1

# 声明 :func:`standardized_fold` 的行为。执行标准化的模型族会记录此字符串。
PREPROCESSING_ID = "median-imputer-standard-scaler/v1"

_CACHE_ENV = "ML4T_FOLD_CACHE"
_DISABLE_ENV = "ML4T_FOLD_CACHE_DISABLED"

# 在进程生命周期内保留准备好的折集合，通过 :func:`fold_cache_key` 寻址。
#
# 这样，每个笔记本只需承担一次准备开销，无需按配置重复准备。所有调用方都能受益，
# 并非只有先前为共享一次加载结果而重构的那个调用方才能受益。
# 只保留两个条目：笔记本每次处理一个标签，除了当前和上一组折，
# 再多保留一组就要耗费数 GB 内存，却没有调用方会查询它。
_MEMO_LIMIT = 2
_RAW_MEMO: dict[str, list[RawFold]] = {}
_STANDARDIZED_MEMO: dict[str, list[dict[str, Any]]] = {}
_GBM_MEMO: dict[str, list[dict[str, Any]]] = {}

# 在内存中保留一组折，每折需要行数 x 特征数 x 8 字节。不同案例研究的内存用量
# 相差超过一个数量级：etfs 的八折占 0.9 GB，us_equities_panel 的八折占 24.5 GB，
# nasdaq100_microstructure 的八折占 44.1 GB，而机器的 125 GB 内存最多由三个
# 笔记本共享。因此，是否保留整组折由策略决定，并非默认保留。超出预算时不缓存任何折，
# 而是逐折准备、使用和释放，这也是运行器以折为外层循环时原有的处理方式。
# 低于预算时则共享整组折，各配置都无需重建任何一折。
_MEMO_BUDGET_ENV = "ML4T_FOLD_MEMO_BUDGET_BYTES"
_DEFAULT_MEMO_BUDGET = 8 * 1024**3


def _memoize(store: dict[str, Any], key: str, value: Any) -> Any:
    store[key] = value
    while len(store) > _MEMO_LIMIT:
        store.pop(next(iter(store)))
    return value


def clear_memo() -> None:
    # 中文说明
    # 清除进程中的所有折集合。用于测试，也用于在切换标签时释放内存。
    """Drop every in-process fold set. For tests, and for freeing memory between labels."""
    _RAW_MEMO.clear()
    _STANDARDIZED_MEMO.clear()
    _GBM_MEMO.clear()


# 统计实际从数据集构建的折数，不计从进程内缓存获取或从磁盘读取的折。
# 运行器报告这个数值，使诊断信息反映本次运行实际完成的准备工作量，而非
# 请求折的次数。这两个数现在可能不同。
_BUILT = 0


def folds_built() -> int:
    # 中文说明
    # 本进程已从数据集准备的折数。
    """How many folds this process has prepared from the dataset."""
    return _BUILT


def memo_budget_bytes() -> int:
    override = os.environ.get(_MEMO_BUDGET_ENV)
    return int(override) if override else _DEFAULT_MEMO_BUDGET


def fold_set_bytes(mds: Any, splits: Sequence[dict[str, Any]]) -> int:
    # 中文说明
    # 在构建这组折之前，估算保留整组折所需内存的上限。
    #
    # 每折的训练行都是数据集的子集，因此按数据集的全部行数估算每折的用量会偏高。
    # 据此决定是否保留数据比较稳妥，估算开销也足够小，
    # 可以在第一折构建之前完成。
    #
    # 按声明的特征精度估算。对于声明 `features.storage_dtype: float32` 的案例研究，
    # 一律按八字节计算曾使估算值翻倍，超出了预算，导致进程内缓存被禁用，
    # 而整组折只准备一次原本正是为了通过这一缓存复用。
    """An upper bound on what holding this fold set would cost, before building it.

    Each fold's training rows are a subset of the dataset, so the full height per fold is an
    over-estimate - which is the safe direction for a memory decision, and cheap enough to make
    before the first fold exists.

    Sized at the declared feature precision. Assuming eight bytes everywhere doubled the estimate
    for a case study declaring `features.storage_dtype: float32`, which pushed it past the budget
    and turned off the memo the fold set was prepared once to enable.
    """
    height = getattr(getattr(mds, "dataset", None), "height", 0) or 0
    bytes_per_value = 4 if str(getattr(mds, "feature_dtype", "float64")) == "float32" else 8
    return int(height) * len(mds.feature_names) * bytes_per_value * max(1, len(splits))


def holds_in_memory(mds: Any, splits: Sequence[dict[str, Any]]) -> bool:
    # 中文说明
    # 是否可以在内存中保留这一大小的折集合以供复用。
    """Whether a fold set this size may be held for reuse."""
    return fold_set_bytes(mds, splits) <= memo_budget_bytes()


# ---------------------------------------------------------------------------
# 准备好的单折数据
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RawFold:
    # 中文说明
    # 滚动前推的一折数据，已切片并清洗，尚未针对具体模型进行变换。
    #
    # ``X_train`` 和 ``X_val`` 保留缺失值。缺失值应由无法处理它们的模型族
    # 自行填补，不应在准备阶段填补。LightGBM 会让 NaN 沿专门的分支下行，
    # 若提前填补，它收到的就会是一个它并不需要的中位数。
    """One walk-forward fold, sliced and cleaned but not yet transformed for a model.

    ``X_train`` and ``X_val`` keep their missing values. Imputation belongs to the family that
    cannot handle them, not to preparation: LightGBM routes NaN down its own branch and would be
    given a median it never asked for.
    """

    fold: int
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    y_eval: np.ndarray | None
    meta: pl.DataFrame
    dates: np.ndarray
    entities: np.ndarray | None

    @property
    def n_train(self) -> int:
        return int(self.X_train.shape[0])

    @property
    def n_val(self) -> int:
        return int(self.X_val.shape[0])


# ---------------------------------------------------------------------------
# 缓存寻址
# ---------------------------------------------------------------------------


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def fold_cache_key(
    *,
    case_study: str,
    label_col: str,
    eval_label_col: str | None,
    feature_names: Sequence[str],
    splits: Sequence[dict[str, Any]],
    input_lineage: dict[str, Any] | None,
    train_sample_frac: float,
    seed: int,
    design_dtype: str = "float64",
) -> str:
    # 中文说明
    # 根据准备流程实际依赖的全部输入，为准备好的折集合确定缓存地址。
    #
    # 这里有意排除了模型、模型族及其超参数。只要这些准备输入相同，两种配置就必须
    # 共享数组，这正是这样设计的目的。
    #
    # 设计矩阵的浮点类型也是地址的一部分。若不包含该类型，案例研究切换精度后，
    # 就会读回以另一种精度写入的缓存，按未声明的精度拟合，
    # 而且不会报错。只有类型不是 ``float64`` 时才将其写入地址，因此，
    # 未声明精度的八个案例研究仍沿用原地址。
    # ``FOLD_PREPARATION_VERSION`` 仍是主动使所有这些地址一并失效的唯一途径。
    """Address a prepared fold set by everything preparation actually depends on.

    The model, its family and its hyperparameters are deliberately absent: two configurations that
    agree on these inputs must share the arrays, which is the whole point.

    The design matrix's float type is part of the address. Without it a case study that switches
    precision reads back the cache written in the other one and fits at a precision it did not
    declare, which no error would report. It is written only when it is not ``float64``, so the
    eight case studies that declared no precision keep the addresses they already have;
    ``FOLD_PREPARATION_VERSION`` stays the one deliberate way to invalidate all of them.
    """
    payload = {
        "version": FOLD_PREPARATION_VERSION,
        "case_study": case_study,
        "label_col": label_col,
        "eval_label_col": eval_label_col,
        "feature_names": list(feature_names),
        "splits": [
            {
                "fold": int(split["fold"]),
                "train_start": str(split["train_start"]),
                "train_end": str(split["train_end"]),
                "val_start": str(split.get("val_start", split.get("test_start"))),
                "val_end": str(split.get("val_end", split.get("test_end"))),
            }
            for split in splits
        ],
        "input_lineage": input_lineage,
        "train_sample_frac": float(train_sample_frac),
        "seed": int(seed),
    }
    if design_dtype != "float64":
        payload["design_dtype"] = design_dtype
    return hashlib.sha256(_canonical(payload).encode()).hexdigest()[:16]


def _fold_key(
    mds: Any,
    splits: Sequence[dict[str, Any]],
    *,
    train_sample_frac: float,
    seed: int,
) -> str:
    try:
        lineage = mds.input_lineage
    except (AttributeError, ValueError):
        # 手动组装而非加载的数据集不带数据来源记录。仍可在本进程内定位它的折集合，
        # 只是无法将其与另一个按同样方式构建的数据集区分开，
        # 因此不会把这组折写入磁盘。
        lineage = None
    return fold_cache_key(
        case_study=getattr(mds, "case_study_id", ""),
        label_col=mds.label_col,
        eval_label_col=mds.eval_label_col,
        feature_names=mds.feature_names,
        splits=splits,
        input_lineage=lineage,
        train_sample_frac=train_sample_frac,
        seed=seed,
        design_dtype=getattr(mds, "feature_dtype", "float64"),
    )


def _cache_root(case_study: str) -> Path | None:
    if os.environ.get(_DISABLE_ENV):
        return None
    override = os.environ.get(_CACHE_ENV)
    if override:
        return Path(override) / case_study
    from utils.paths import get_case_study_dir

    return get_case_study_dir(case_study) / "folds"


def clear_fold_cache(case_study: str) -> int:
    # 中文说明
    # 删除 *case_study* 的所有已缓存折集合。返回删除的集合数。
    """Delete every cached fold set for *case_study*. Returns the number removed."""
    root = _cache_root(case_study)
    if root is None or not root.exists():
        return 0
    import shutil

    removed = 0
    for entry in sorted(root.iterdir()):
        if entry.is_dir():
            shutil.rmtree(entry)
            removed += 1
    return removed


# ---------------------------------------------------------------------------
# 缓存持久化
# ---------------------------------------------------------------------------


def _fold_paths(directory: Path, fold_id: int) -> dict[str, Path]:
    stem = f"fold_{fold_id:03d}"
    return {
        "design": directory / f"{stem}.npz",
        "train": directory / f"{stem}_train.parquet",
        "val": directory / f"{stem}_val.parquet",
        "meta": directory / f"{stem}_meta.parquet",
    }


def _write_cache(directory: Path, key: str, folds: list[RawFold]) -> None:
    # 中文说明
    # 持久化准备好的折集合，要么保存整组，要么一折也不保存。
    #
    # 只有设计矩阵使用 ``npz`` 格式。标签、时间戳和实体标识符各有其数据类型，
    # 例如整数类别、带时区的时间戳和字符串形式的证券代码。列式格式可以在写入后
    # 原样读回这些类型，而不启用 pickle 就根本无法重新加载
    # NumPy 对象数组。
    """Persist a prepared fold set, completed set or nothing.

    Only the design matrices go through ``npz``. Labels, timestamps and entity identifiers carry
    their own dtypes - an integral class, a timezone-aware timestamp, a string symbol - and a
    columnar format round-trips those exactly where a numpy object array cannot be loaded back
    at all without enabling pickle.
    """
    staging = _open_staging(directory)
    records = [_write_fold(staging, raw) for raw in folds]
    _close_staging(staging, directory, key, records)


def _open_staging(directory: Path) -> Path:
    # 中文说明
    # 用于写入一组折的空暂存目录。
    """A clean partial directory to write a fold set into."""
    import shutil

    staging = directory.with_name(f".{directory.name}.partial")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    return staging


def _write_fold(staging: Path, raw: RawFold) -> dict[str, int]:
    # 中文说明
    # 持久化一折数据，仅返回清单中需要记录的该折信息。
    #
    # 返回计数而非折本身，使流式写入器可以每写完一折就释放它。
    # 如果根据折列表构建清单，就会一直在内存中保留整组折，直到最后一折
    # 写入完毕。这里要避免的正是这项开销。
    """Persist one fold and return only what the manifest needs to record about it.

    Returning the counts rather than the fold is what lets a streaming writer forget each fold
    as it goes: a manifest built from a list of folds pins the whole set in memory until the
    last one is written, which is the cost this exists to avoid.
    """
    paths = _fold_paths(staging, raw.fold)
    np.savez(paths["design"], X_train=raw.X_train, X_val=raw.X_val)
    pl.DataFrame({"y": raw.y_train}).write_parquet(paths["train"])
    val = {"y": raw.y_val, "date": raw.dates}
    if raw.y_eval is not None:
        val["y_eval"] = raw.y_eval
    if raw.entities is not None:
        val["entity"] = raw.entities
    pl.DataFrame(val).write_parquet(paths["val"])
    raw.meta.write_parquet(paths["meta"])
    return {"fold": int(raw.fold), "n_train": raw.n_train, "n_val": raw.n_val}


def _close_staging(staging: Path, directory: Path, key: str, records: list[dict[str, int]]) -> None:
    manifest = {
        "key": key,
        "version": FOLD_PREPARATION_VERSION,
        "folds": [record["fold"] for record in records],
        "n_train": {str(record["fold"]): record["n_train"] for record in records},
        "n_val": {str(record["fold"]): record["n_val"] for record in records},
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    # 最后才重命名目录，这样读取方要么看到完整的折集合，要么根本看不到该目录。
    staging.rename(directory)


def _cached_fold_ids(directory: Path) -> list[int] | None:
    # 中文说明
    # 返回完整缓存条目中的折标识符；如果条目不可用，则返回 ``None``。
    #
    # 读取任何一折之前先检查所有路径，因此即便调用方逐折读取，也能保证
    # 要么全部可读，要么一折也不返回。写入不完整的条目一开始就会被拒绝，
    # 不会等到部分折已经交给调用方才发现问题。
    """The fold ids a complete cache entry holds, or ``None`` if it is unusable.

    Every path is checked before any fold is read, so a caller that reads them one at a time
    still gets all-or-nothing: a half-written entry is rejected up front rather than part way
    through, when some folds have already been handed out.
    """
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text())
    except json.JSONDecodeError:
        return None
    if manifest.get("version") != FOLD_PREPARATION_VERSION:
        return None
    fold_ids = [int(fold_id) for fold_id in manifest["folds"]]
    for fold_id in fold_ids:
        if not all(path.exists() for path in _fold_paths(directory, fold_id).values()):
            return None
    return fold_ids


def _read_fold(directory: Path, fold_id: int) -> RawFold:
    paths = _fold_paths(directory, fold_id)
    val = pl.read_parquet(paths["val"])
    with np.load(paths["design"], allow_pickle=False) as design:
        return RawFold(
            fold=fold_id,
            X_train=design["X_train"],
            y_train=pl.read_parquet(paths["train"])["y"].to_numpy(),
            X_val=design["X_val"],
            y_val=val["y"].to_numpy(),
            y_eval=val["y_eval"].to_numpy() if "y_eval" in val.columns else None,
            meta=pl.read_parquet(paths["meta"]),
            dates=val["date"].to_numpy(),
            entities=val["entity"].to_numpy() if "entity" in val.columns else None,
        )


def _read_cache(directory: Path) -> list[RawFold] | None:
    fold_ids = _cached_fold_ids(directory)
    if fold_ids is None:
        return None
    return [_read_fold(directory, fold_id) for fold_id in fold_ids]


# ---------------------------------------------------------------------------
# 数据准备
# ---------------------------------------------------------------------------


def _boundary(dtype: pl.DataType, value: Any) -> pl.Expr:
    import datetime

    raw = str(value)
    if dtype == pl.Date:
        return pl.lit(datetime.date.fromisoformat(raw[:10]))
    if dtype.base_type() == pl.Datetime:
        try:
            parsed = datetime.datetime.fromisoformat(raw)
        except ValueError:
            parsed = datetime.datetime.fromisoformat(f"{raw[:10]}T00:00:00")
        return pl.lit(parsed).cast(dtype)
    return pl.lit(value).cast(dtype)


def _contiguous(array: np.ndarray, dtype: Any = np.float64) -> np.ndarray:
    # 中文说明
    # 固定数据类型和内存布局，使对这些值的归约结果不依赖数组的构建路径。
    #
    # NumPy 的成对求和按内存顺序遍历数组，因此对同一组值求均值和标准差时，
    # C 连续副本与 F 连续副本所得结果的最低几位会有差异。
    # 在这里固定布局，可使下游根据数据推导出的超参数
    # 不受数组具体构建方式的影响。
    """Fix dtype and memory layout so a reduction over these values is path-independent.

    numpy's pairwise summation walks the array in memory order, so the mean and standard
    deviation of the same values differ in their last bits between a C- and an F-contiguous
    copy. Pinning the layout here is what stops a downstream data-derived hyperparameter from
    depending on how the array happened to be built.
    """
    return np.ascontiguousarray(array, dtype=dtype)


def split_frames(mds: Any, split: dict[str, Any]) -> tuple[pl.DataFrame, pl.DataFrame]:
    # 中文说明
    # 一折中的训练行和验证行，此时尚未将任何数据转换为数组。
    #
    # 每折包含哪些行，只在这里定义。凡是需要确定这些行的地方，无论是构建设计矩阵、
    # 提取标签，还是根据标签推导超参数，都通过这里选行。
    # 如果分别实现两套选行逻辑，两者一致也只是碰巧。GBM 运行器过去会用 pandas
    # 自行重选训练行来推导 Huber 阈值。起初它选出的行与这里一致，
    # 后来两者出现了偏差，导致同一个声明的配置有了两个训练标识。
    """The training and validation rows of one fold, before anything is turned into an array.

    This is the single definition of which rows a fold contains. Anything that needs to know
    that - the design matrix, the labels, a hyperparameter derived from the labels - comes
    through here, because two implementations of it agree only by luck. The GBM runner used to
    derive Huber's threshold from its own pandas re-selection of the training rows, which matched
    this one until it did not, and gave one declared configuration two training identities.
    """
    dataset: pl.DataFrame = mds.dataset
    if not isinstance(dataset, pl.DataFrame):
        raise TypeError("fold preparation requires a polars dataset")

    fold_id = int(split["fold"])
    date_col = mds.date_col
    label_col = mds.label_col
    date_dtype = dataset.schema[date_col]
    val_start = split.get("val_start", split.get("test_start"))
    val_end = split.get("val_end", split.get("test_end"))

    train_df = dataset.filter(
        (pl.col(date_col) >= _boundary(date_dtype, split["train_start"]))
        & (pl.col(date_col) <= _boundary(date_dtype, split["train_end"]))
    )
    val_df = dataset.filter(
        (pl.col(date_col) >= _boundary(date_dtype, val_start))
        & (pl.col(date_col) <= _boundary(date_dtype, val_end))
    )
    if train_df.height == 0 or val_df.height == 0:
        raise ValueError(f"fold {fold_id} is empty (train={train_df.height}, val={val_df.height})")

    has_temporal = (
        mds.temporal_by_fold is not None and mds.temporal_keys and mds.temporal_feature_names
    )
    if has_temporal:
        from utils.modeling import fold_temporal_frame

        fold_temporal = fold_temporal_frame(
            mds.temporal_by_fold,
            fold_id,
            temporal_keys=mds.temporal_keys,
            schema=train_df.schema,
        )
        train_df = train_df.drop(mds.temporal_feature_names).join(
            fold_temporal, on=list(mds.temporal_keys), how="left"
        )
        val_df = val_df.drop(mds.temporal_feature_names).join(
            fold_temporal, on=list(mds.temporal_keys), how="left"
        )

    label_present = pl.col(label_col).is_not_null()
    if dataset.schema[label_col] in {pl.Float32, pl.Float64}:
        label_present = label_present & pl.col(label_col).is_not_nan()
    train_df = train_df.filter(label_present)
    val_df = val_df.filter(label_present)
    if train_df.height == 0 or val_df.height == 0:
        raise ValueError(
            f"fold {fold_id} has no labelled rows (train={train_df.height}, val={val_df.height})"
        )
    return train_df, val_df


def fold_seed(seed: int, fold_id: int) -> int:
    # 中文说明
    # 在一个滚动前推窗口上拟合时使用的随机种子。
    #
    # 在这里，折的*索引*参与拟合计算，并非仅用于标记拟合结果。共有六处按这种方式推导
    # 随机种子，全部使用这一定义，使种子与折索引的依赖关系只在一处维护，
    # 避免六处实现逐渐产生偏差：
    #
    # * ``tabular_dl.py`` - 每次运行的每一折
    # * ``latent_factors/cv.py`` - 每次运行的每一折
    # * ``deep_learning.py`` - 每次运行的每一折
    # * ``darts_forecasting.py`` - 每次运行的每一折，该值除了用于进程全局随机数生成器，
    #   还会传给模型自身的 ``random_state``
    # * ``gbm.py`` 和下方的 ``_subsample_index`` - 仅当 ``0.0 < train_sample_frac < 1.0`` 时
    #
    # **因此，给折重新编号意味着必须重新拟合，不能只改标签**。这一点适用于 `tabular_dl`、
    # `latent_factors`、`deep_learning`、`darts_forecasting` 以及任何对训练行进行子采样的运行。
    # ``ml4t-diagnostic`` 0.1.4 就做过这样的编号调整：它按时间先后输出窗口，
    # 使第 0 折从最近的窗口变成最早的窗口。这六处都不会在任何产物中留下相应记录，
    # 因为折编号对种子的贡献在使用后便被丢弃。因此，如果迁移时只给已存储的结果改标签，
    # 这些结果就会被归入一套新编号，而按这套编号重新运行时使用的种子会有所不同。
    # 注册表于是会为新的训练标识返回旧产物，
    # 整个过程都无法察觉这一错配。
    #
    # 改用窗口边界推导种子，就能使重新编号不再改变计算结果，这是合理的设计。
    # 但它也会改变每个案例研究中上述所有模型族的拟合值，
    # 因此这一取舍已于
    # 2026-09-06 被否决。目前保留了这一依赖关系，并对其加以记录和检查：
    # ``tests/test_fold_seed_coupling.py`` 固定了种子的推导方式，
    # ``utils/cv_splits.py::_assert_chronological`` 则会拒绝未从最早窗口开始
    # 编号的折集合。这两项检查就是为了发现有人改动其中任何一项，
    # 却未声明要重新拟合这些模型族的情况。参见 #1056。
    """The seed one walk-forward window is fitted under.

    A fold's *index* is an input to the fit here, not a label on it. Six sites derive a
    seed this way, and they come through this one definition so the coupling has a single
    address rather than six that drift:

    * ``tabular_dl.py`` - every fold, every run
    * ``latent_factors/cv.py`` - every fold, every run
    * ``deep_learning.py`` - every fold, every run
    * ``darts_forecasting.py`` - every fold, every run, and the value also lands in the
      model's own ``random_state`` rather than only in the process-global RNG
    * ``gbm.py`` and ``_subsample_index`` below - only when ``0.0 < train_sample_frac < 1.0``

    **Renumbering the folds is therefore a refit, not a relabel**, for `tabular_dl`,
    `latent_factors`, `deep_learning`, `darts_forecasting` and any reduced run.
    ``ml4t-diagnostic`` 0.1.4 did exactly that, emitting the windows chronologically so
    fold 0 became the earliest rather than the most recent. None of the six leaves a
    signal in any artifact - the fold's contribution to the seed is consumed and
    discarded - so a migration that relabels stored results claims a numbering under
    which a fresh run would seed differently, and the registry serves the old artifact
    for the new identity without anything noticing.

    Seeding from the window boundaries instead would make a renumber stop being a
    computation change, and it is the right design. It also moves fitted values for
    every one of those families in every case study, and that trade was declined on
    2026-09-06. This is recorded and guarded, not fixed:
    ``tests/test_fold_seed_coupling.py`` pins the derivation, and
    ``utils/cv_splits.py::_assert_chronological`` refuses a fold set that is not numbered
    oldest first. Changing either without a declared refit of those families is the
    failure both exist to catch. See #1056.
    """
    return int(seed) + int(fold_id)


def _subsample_index(n_rows: int, fold_id: int, train_sample_frac: float, seed: int) -> np.ndarray:
    # 中文说明
    # 确定子采样运行保留哪些训练行。选行规则只定义一次，使所有调用方保留相同的行。
    """Which training rows a reduced run keeps. One definition, so every caller keeps the same."""
    keep = max(1, int(n_rows * train_sample_frac))
    # 子采样运行保留哪些行取决于折编号，因此给窗口重新编号会导致
    # 重新采样。参见 `fold_seed`。
    rng = np.random.default_rng(fold_seed(seed, fold_id))
    return np.sort(rng.choice(n_rows, size=keep, replace=False))


def training_labels_for_split(
    mds: Any,
    split: dict[str, Any],
    *,
    train_sample_frac: float = 1.0,
    seed: int | None = None,
) -> np.ndarray:
    # 中文说明
    # 无需构建设计矩阵，即可取得一折在拟合时实际使用的全部训练标签。
    #
    # 用于根据标签推导超参数，目前用到的是 Huber 阈值。如果为了读取标签而把所有特征
    # 加载到内存中，就会为了计算一个标准差而占用数 GB 内存。
    """The exact training labels one fold will be fitted on, without building its design matrix.

    For hyperparameters derived from the labels - Huber's threshold is the one in use - where
    materializing the features to read the labels would cost gigabytes for a standard deviation.
    """
    from utils.modeling import RANDOM_SEED

    if seed is None:
        seed = RANDOM_SEED
    train_df, _ = split_frames(mds, split)
    labels = np.ascontiguousarray(train_df[mds.label_col].to_numpy())
    if train_sample_frac < 1.0:
        labels = np.ascontiguousarray(
            labels[_subsample_index(labels.shape[0], int(split["fold"]), train_sample_frac, seed)]
        )
    return labels


def prepare_raw_folds(
    mds: Any,
    splits: Sequence[dict[str, Any]],
    *,
    train_sample_frac: float = 1.0,
    seed: int | None = None,
    use_cache: bool = True,
) -> list[RawFold]:
    # 中文说明
    # 对 *splits* 中的每一折切片，替换该折的时序特征，清洗数据并进行子采样。
    #
    # 准备过程与模型族无关，结果会被缓存。如果声明的任何一折在准备后为空，就抛出异常。
    # 悄然缺少一折会改变结果的含义，这种情况绝不能被忽略。
    #
    # 本函数将 :func:`iter_raw_folds` 的输出收集到列表中，因此必然会在内存中保留整组折。
    # 如果调用方每次只处理一折，用完即释放，就应直接调用生成器，
    # 这样才能限制处理大型面板数据时的内存峰值。
    """Slice, temporal-replace, clean and subsample every fold in *splits*.

    Family-independent and cached. Raises if any declared fold comes out empty: a silently
    missing fold changes what a result means and must never pass unnoticed.

    This is :func:`iter_raw_folds` collected into a list, and holds the whole set by
    definition. A caller that consumes folds one at a time and drops each as it goes should
    call the generator instead - that is what bounds the peak on a large panel.
    """
    from utils.modeling import RANDOM_SEED

    key = _fold_key(
        mds, splits, train_sample_frac=train_sample_frac, seed=RANDOM_SEED if seed is None else seed
    )
    if key in _RAW_MEMO:
        return _RAW_MEMO[key]
    folds = list(
        iter_raw_folds(
            mds, splits, train_sample_frac=train_sample_frac, seed=seed, use_cache=use_cache
        )
    )
    return _memoize(_RAW_MEMO, key, folds) if holds_in_memory(mds, splits) else folds


def iter_raw_folds(
    mds: Any,
    splits: Sequence[dict[str, Any]],
    *,
    train_sample_frac: float = 1.0,
    seed: int | None = None,
    use_cache: bool = True,
):
    # 中文说明
    # 每准备好一折就将其产出，一次只保留一折。
    #
    # 准备过程与 :func:`prepare_raw_folds` 相同，后者只是将这里的输出收集到列表中。
    #
    # 为什么使用生成器？每个模型族在变换原始折时，都会再生成一份完整的设计矩阵：
    # 线性模型族生成标准化矩阵，GBM 生成 float32 矩阵。这两类使用方原本就会在
    # 转换完一折后释放该原始折。这只能限制*转换后*保留的内存，无法降低峰值，
    # 因为在第一次转换之前，整组原始折就已构建完毕。
    # 2026-08-18 在 us_equities_panel 07_gbm 上实测：数据集占 20.10 GB，float64 原始折集合占 31.03 GB，
    # 内存峰值为 52.56 GB，待折集合只剩 15.52 GB 的 float32 版本时，内存用量稳定在 35.56 GB。
    # 逐折向使用方提供数据，就无需在峰值时保留整组原始折。
    #
    # 磁盘缓存也逐折写入暂存目录，直到清单写入后才重命名目录，因此即便运行中断，
    # 后续运行也不会读到不完整的折集合。如果提前停止使用生成器，暂存目录会保留下来，
    # 下次写入时会将其删除。
    """Yield each prepared fold as it is built, holding one at a time.

    The same preparation as :func:`prepare_raw_folds`, which is this collected into a list.

    Why it is a generator. Every family transforms a raw fold into a second full copy of the
    design matrix - standardised for the linear families, float32 for GBM - and both consumers
    already drop each raw fold as they cast it. That bounds what is held *afterwards* and does
    nothing about the peak, because the whole raw set was built before the first cast. Measured
    on us_equities_panel 07_gbm, 2026-08-18: a 20.10 GB dataset, a 31.03 GB float64 raw set and
    a 52.56 GB peak, settling to 35.56 GB once only the 15.52 GB float32 set remained. Feeding
    the consumer fold by fold removes the raw set from that peak.

    The disk cache is written the same way, one fold at a time into a staging directory that is
    renamed only after the manifest lands, so an interrupted run leaves no half-set a later run
    could read. Abandoning the generator early leaves that staging directory behind; the next
    write removes it.
    """
    from utils.modeling import ID_COLS, RANDOM_SEED

    if seed is None:
        seed = RANDOM_SEED
    if not 0.0 < train_sample_frac <= 1.0:
        raise ValueError("train_sample_frac must be in (0, 1]")

    key = _fold_key(mds, splits, train_sample_frac=train_sample_frac, seed=seed)
    if key in _RAW_MEMO:
        yield from _RAW_MEMO[key]
        return

    case_study = getattr(mds, "case_study_id", "")
    # 没有指定案例研究，就无法确定产物的存放位置，也无法使其失效，
    # 因此这类数据集只在内存中准备。
    directory = None
    if use_cache and case_study:
        root = _cache_root(case_study)
        directory = (root / key) if root is not None else None
    stale = False
    if directory is not None and directory.exists():
        cached_ids = _cached_fold_ids(directory)
        if cached_ids is not None and len(cached_ids) == len(splits):
            # 逐折读取，原因与逐折构建相同。
            for fold_id in cached_ids:
                yield _read_fold(directory, fold_id)
            return
        # 修复按旧布局写入或未写完整的条目，以免后续每次运行都在
        # 没有任何提示的情况下无法命中缓存。
        stale = True

    dataset: pl.DataFrame = mds.dataset
    if not isinstance(dataset, pl.DataFrame):
        raise TypeError("fold preparation requires a polars dataset")

    feature_names = list(mds.feature_names)
    label_col = mds.label_col
    eval_label_col = mds.eval_label_col
    date_col = mds.date_col
    entity_col = mds.entity_cols[0] if mds.entity_cols else None
    date_dtype = dataset.schema[date_col]

    has_temporal = (
        mds.temporal_by_fold is not None and mds.temporal_keys and mds.temporal_feature_names
    )
    id_cols = [column for column in dataset.columns if column in ID_COLS]

    # 构建设计矩阵所用的精度由案例研究指定。过去在这里一律使用 float64，
    # 导致声明 float32 的案例研究先为较宽的表示分配内存，随后又转回较低精度。
    # 在 nasdaq100_microstructure 上，这意味着每折都要先构建占 2.9 GB 的矩阵，再把它缩小一半。
    design_dtype = (
        np.float32 if getattr(mds, "feature_dtype", "float64") == "float32" else np.float64
    )

    staging = None
    records: list[dict[str, int]] = []
    if directory is not None and (stale or not directory.exists()):
        try:
            if stale:
                import shutil

                shutil.rmtree(directory)
            staging = _open_staging(directory)
        except OSError:
            # 缓存无法写入时，运行仍应继续。
            staging = None

    for split in splits:
        fold_id = int(split["fold"])
        train_df, val_df = split_frames(mds, split)

        # 只有设计矩阵的数据类型是固定的。分类标签是整数，
        # 将其强制转换为浮点数会改变要求模型族拟合的目标。
        #
        # 直接指定 `order="c"`，无需事后调整。polars 默认采用 Fortran 顺序，
        # 因此过去 `_contiguous` 会再分配一份完整的设计矩阵，两份矩阵同时驻留内存，
        # 直到 F 顺序的原矩阵离开作用域。在一个 4,000,000 x 88 的 float32 数据帧上实测，
        # 生成一个 1.31 GB 的矩阵会临时占用 2.63 GB，而直接向 polars 指定布局只需
        # 1.31 GB。两种方式所得的值逐位相同，已用含空值的 float32 数据帧、float64 数据帧
        # 以及分别按两种方式转换的混合精度数据帧验证。因此，准备行为没有改变，
        # `FOLD_PREPARATION_VERSION` 无需递增。
        X_train = _contiguous(train_df.select(feature_names).to_numpy(order="c"), design_dtype)
        X_val = _contiguous(val_df.select(feature_names).to_numpy(order="c"), design_dtype)
        y_train = np.ascontiguousarray(train_df[label_col].to_numpy())
        y_val = np.ascontiguousarray(val_df[label_col].to_numpy())
        y_eval = np.ascontiguousarray(val_df[eval_label_col].to_numpy()) if eval_label_col else None

        # 只对训练行进行子采样。验证行从不采样：样本外 IC 始终在完整的验证切片上计算，
        # 因此缩减训练数据只会改变开销，不会改变衡量的内容。
        if train_sample_frac < 1.0:
            index = _subsample_index(X_train.shape[0], fold_id, train_sample_frac, seed)
            X_train = _contiguous(X_train[index], design_dtype)
            y_train = np.ascontiguousarray(y_train[index])

        global _BUILT
        _BUILT += 1
        raw = RawFold(
            fold=fold_id,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            y_eval=y_eval,
            meta=val_df.select(id_cols),
            dates=val_df[date_col].to_numpy(),
            entities=val_df[entity_col].to_numpy() if entity_col else None,
        )
        if staging is not None:
            try:
                records.append(_write_fold(staging, raw))
            except OSError:
                staging = None
        # 在产出该折之前，先删除所有引用该折数组的局部变量。这样，如果使用方不保留已处理的折，
        # 内存中就只会留有一折，而不会同时留有两折。
        del X_train, y_train, X_val, y_val, y_eval, train_df, val_df
        yield raw
        del raw

    if staging is not None and len(records) == len(splits):
        try:
            _close_staging(staging, directory, directory.name, records)
        except OSError:
            pass


def prepare_standardized_folds(
    mds: Any,
    splits: Sequence[dict[str, Any]],
    *,
    train_sample_frac: float = 1.0,
    seed: int | None = None,
    use_cache: bool = True,
) -> list[dict[str, Any]]:
    # 中文说明
    # 返回已填补缺失值并完成标准化的各折数据，供需要这种形式的模型族使用。
    #
    # 每组折在进程内只保留一份。执行标准化的模型族，其每种配置使用的都是
    # 相同的数组。这样既正确又节省开销：变换只取决于训练行，与模型无关，
    # 按配置重复计算只会增加结果不一致的可能。
    """Prepared folds, imputed and standardised, for the families that need that form.

    Held in process once per fold set. Every configuration of a standardising family sees the
    same arrays, which is correct as well as cheap: the transform depends on the training rows
    and not on the model, so computing it per configuration only invited them to disagree.
    """
    from utils.modeling import RANDOM_SEED

    key = _fold_key(
        mds, splits, train_sample_frac=train_sample_frac, seed=RANDOM_SEED if seed is None else seed
    )
    if key in _STANDARDIZED_MEMO:
        return _STANDARDIZED_MEMO[key]
    may_hold = holds_in_memory(mds, splits)
    # 标准化数组是设计矩阵的第二份完整副本，对于大型面板数据，一份副本就可占用数十 GB。
    # 从生成器逐折取得原始数据，使得从接收到处理完毕，一次都只需保留一个原始折。
    # 如果使用 `prepare_raw_folds`，就会先构建整组原始折，
    # 而在内存峰值时，整组原始折占了较大的那部分。
    # 先删除进程内缓存条目，否则它会让原始折列表在整个循环期间一直驻留内存。
    _RAW_MEMO.pop(key, None)
    standardized = [
        standardized_fold(raw)
        for raw in iter_raw_folds(
            mds, splits, train_sample_frac=train_sample_frac, seed=seed, use_cache=use_cache
        )
    ]
    return _memoize(_STANDARDIZED_MEMO, key, standardized) if may_hold else standardized


def prepare_gbm_folds_from_mds(
    mds: Any,
    splits: Sequence[dict[str, Any]],
    *,
    train_sample_frac: float = 1.0,
    seed: int | None = None,
    use_cache: bool = True,
) -> list[dict[str, Any]]:
    # 中文说明
    # 在共享的原始折准备结果上，将各折的设计矩阵转换为 LightGBM 的原生精度。
    #
    # 开销较大的部分包括切片、替换时序特征、清洗和子采样，由
    # :func:`prepare_raw_folds` 完成。执行标准化的模型族也使用同一函数，因此无论拟合
    # 多少个模型族，每个案例研究都只承担一次这部分开销。GBM 专用的部分由 :func:`gbm_fold`
    # 完成，只需转换类型。
    #
    # 只有整组折能放入进程内缓存预算时才会保留它。对于折集合达到数十 GB 的面板数据，
    # 这限制了以折为外层循环时的内存用量：超过预算时不予缓存，
    # 构建下一折时即可释放上一折。
    """Prepared folds cast to LightGBM's native precision, off the shared raw preparation.

    The expensive half - slicing, temporal replacement, cleaning, subsampling - is
    :func:`prepare_raw_folds`, the same one the standardising families use, so a case study pays
    for it once however many families it fits. The GBM-specific half is :func:`gbm_fold`, which
    is a cast.

    Held in process only when the whole set fits the memo budget, which is what bounds a
    fold-major run on a panel whose fold set runs to tens of gigabytes: there the memo declines
    and each fold is released as the next is built.
    """
    from utils.modeling import RANDOM_SEED

    key = _fold_key(
        mds, splits, train_sample_frac=train_sample_frac, seed=RANDOM_SEED if seed is None else seed
    )
    if key in _GBM_MEMO:
        return _GBM_MEMO[key]
    may_hold = holds_in_memory(mds, splits)
    task_type = getattr(mds, "task_type", "regression")
    class_values = getattr(mds, "class_values", None)
    # float32 矩阵是设计矩阵的第二份副本，因此每次只取一个原始折，
    # 转换后就将其释放。从生成器逐折取数据，才能限制内存峰值，而不只是限制转换后
    # 保留的内存。过去 `prepare_raw_folds` 会在第一次转换前构建好每一折，
    # 因此整组原始折会与不断增大的已转换折集合同时驻留内存。在 us_equities_panel
    # 07_gbm 上，2026-08-18 对旧方案的实测结果为：数据集占 20.10 GB，float64 原始折集合占 31.03 GB，
    # 内存峰值为 52.56 GB，待折集合只剩 15.52 GB 的 float32 版本时，内存用量稳定在 35.56 GB。
    # 先删除进程内缓存条目，否则它会让原始折列表在整个循环期间一直驻留内存。
    _RAW_MEMO.pop(key, None)
    cast = [
        gbm_fold(raw, task_type=task_type, class_values=class_values)
        for raw in iter_raw_folds(
            mds, splits, train_sample_frac=train_sample_frac, seed=seed, use_cache=use_cache
        )
    ]
    return _memoize(_GBM_MEMO, key, cast) if may_hold else cast


# ---------------------------------------------------------------------------
# 模型族适配器 - 开销较小的部分
# ---------------------------------------------------------------------------


def standardized_fold(raw: RawFold) -> dict[str, Any]:
    # 中文说明
    # 为无法处理缺失值的模型族用中位数填补缺失值，并进行标准化。
    #
    # 此处理方式声明为 :data:`PREPROCESSING_ID`。填补器和标准化器仅在训练行上拟合，
    # 再应用于验证行，因此拟合过程不会使用任何验证数据的统计量。
    """Median-impute and standardise, for families that cannot take a missing value.

    Declared as :data:`PREPROCESSING_ID`. The imputer and the scaler are fitted on the training
    rows only and applied to validation, so no validation statistic reaches the fit.
    """
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    preprocessor = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    # 标准化矩阵保留构建原始折时使用的精度。过去在这里固定使用 float64，
    # 会立即把单精度设计矩阵转回双精度，导致声明 float32 的案例研究
    # 既损失了精度，又不得不在整个拟合过程中保留占用更多内存的数组。
    design_dtype = raw.X_train.dtype if raw.X_train.dtype == np.float32 else np.float64
    X_train = _contiguous(preprocessor.fit_transform(raw.X_train), design_dtype)
    X_val = _contiguous(preprocessor.transform(raw.X_val), design_dtype)
    # 如果某个特征在所有训练行中都缺失，SimpleImputer 会将它删除。这样一来，
    # 设计矩阵悄然减少了一列，记录的特征列表却仍包含全部特征。
    # 如果拟合实际使用的列与结果中声明的列不同，后果比运行失败更糟。
    if X_train.shape[1] != raw.X_train.shape[1]:
        raise ValueError(
            f"fold {raw.fold}: imputation dropped "
            f"{raw.X_train.shape[1] - X_train.shape[1]} feature column(s) that are entirely "
            "missing in this fold's training rows; the declared feature list no longer "
            "describes the design matrix"
        )
    # 如果某列在训练数据中取值恒定或全部缺失，缩放后就会得到非有限值。
    # 标准化后的均值为零，用零替换非有限值，既能保留该列，又能使其不起作用。
    X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
    X_val = np.nan_to_num(X_val, nan=0.0, posinf=0.0, neginf=0.0)
    return {
        "fold": raw.fold,
        "X_train": X_train,
        "X_val": X_val,
        "y_train": raw.y_train,
        "y_val": raw.y_val,
        "y_eval": raw.y_eval,
        "meta_pl": raw.meta,
        "meta": None,
        "dates": raw.dates,
        "entities": raw.entities,
        "n_train": raw.n_train,
        "n_val": raw.n_val,
        "preprocessor": preprocessor,
    }


def gbm_fold(
    raw: RawFold,
    *,
    task_type: str = "regression",
    class_values: Sequence[Any] | None = None,
) -> dict[str, Any]:
    # 中文说明
    # 转换为 LightGBM 的原生精度，并保留缺失值。
    #
    # 不填补缺失值，也不缩放：提升树根据特征值的次序进行分裂，而标准化不会改变
    # 这一次序。树会让缺失值沿专门的分支下行，若用中位数填补，
    # 就会用一个人为构造的观测值代替缺失值。
    #
    # 只转换设计矩阵。标签保留为 float64，这是与先前被替换的 pandas 折准备流程
    # 不同之处。LightGBM 无论如何都会将标签转换为自身使用的精度，
    # 因此两种方式的拟合结果完全相同（实测平方误差损失和 Huber 损失的结果差异
    # 均为零）。而 ``y_eval`` 是计算 IC 时使用的目标，执行标准化的模型族
    # 将其保留为 float64。如果在这里转换它，GBM 和线性模型的 IC 就会以略有差异的方式
    # 衡量同一个量。
    """Cast to LightGBM's native precision and leave missing values in place.

    No imputation and no scaling: a boosted tree splits on the ordering of a feature, which
    standardising does not change, and it routes a missing value down its own branch, which
    imputing a median would replace with a fabricated observation.

    Only the design matrix is cast. The labels stay float64, which is where this differs from the
    pandas fold preparation it replaced: LightGBM converts a label to its own precision anyway,
    so the fit is identical either way (measured, squared error and huber alike, to zero
    difference), while ``y_eval`` is the target IC is measured against and the standardising
    families keep it float64. Casting it here would have made a GBM IC and a linear IC two
    slightly different measurements of the same quantity.
    """
    fold = {
        "fold": raw.fold,
        "X_train": np.ascontiguousarray(raw.X_train, dtype=np.float32),
        "X_val": np.ascontiguousarray(raw.X_val, dtype=np.float32),
        "y_train": raw.y_train,
        "y_val": raw.y_val,
        "y_eval": raw.y_eval,
        "meta_pl": raw.meta,
        "meta": None,
        "dates": raw.dates,
        "entities": raw.entities,
        "n_train": raw.n_train,
        "n_val": raw.n_val,
    }
    if task_type == "classification" and class_values:
        # LightGBM 要求类别从 0 开始连续编号，原始值保留在 y_* 中。
        lookup = {value: index for index, value in enumerate(class_values)}
        fold["y_train_lgb"] = np.array([lookup[value] for value in raw.y_train], dtype=np.int32)
        fold["y_val_lgb"] = np.array([lookup[value] for value in raw.y_val], dtype=np.int32)
    else:
        # 该字段始终存在，因此调用方可以直接将 fold["y_train_lgb"] 传给提升模型，
        # 无需判断任务类型。回归任务不需要重新映射，该字段的值就是标签本身。
        fold["y_train_lgb"] = raw.y_train
        fold["y_val_lgb"] = raw.y_val
    return fold
