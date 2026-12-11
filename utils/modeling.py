# 中文说明
# 供第 11 章及后续章节的 notebook 共用的建模基础设施。
#
# 提供以下功能：
# - load_modeling_dataset()：加载特征、时序特征和标签，连接数据并识别表结构
# - load_configs()：从标签 YAML 文件和预设中加载指定标签的模型配置
# - prepare_cv_folds()：预处理数据，得到各折的训练集和验证集（填补缺失值、缩放特征）
# - ModelingDataset：存放连接后的数据及已识别表结构的容器
#
# 截面 IC 由库本身计算。直接对包含
# (date, symbol, y_true, y_pred) 的 Polars 数据帧调用
# ``ml4t.diagnostic.metrics.cross_sectional_ic`` 即可。下文的 ``cross_sectional_ic_mean()``
# 为持有已对齐 NumPy 数组的调用方提供适配接口。scikit-learn 或 Optuna 的目标函数
# 在每一折中拿到的就是这样的数组。
#
# 用法：
#     from utils.modeling import load_modeling_dataset, load_configs, prepare_cv_folds
#
#     mds = load_modeling_dataset("etfs", "fwd_ret_21d")
#     configs = load_configs("etfs", "fwd_ret_21d", family="linear")
#     folds = prepare_cv_folds(mds.dataset.to_pandas(), mds.splits, ...)
"""Shared modeling infrastructure for Ch11+ notebooks.

Provides:
- load_modeling_dataset(): Load features + temporal + labels, join, detect schema
- load_configs(): Load model configs for a label from label YAML + presets
- prepare_cv_folds(): Preprocess data into train/val folds (impute, scale)
- ModelingDataset: Container for joined data with detected schema

The cross-sectional IC itself is the library's: call
``ml4t.diagnostic.metrics.cross_sectional_ic`` against a polars frame of
(date, symbol, y_true, y_pred) directly. ``cross_sectional_ic_mean()`` below is
the adapter for callers holding aligned numpy arrays instead, which is what a
scikit-learn or Optuna objective has in hand inside a fold.

Usage:
    from utils.modeling import load_modeling_dataset, load_configs, prepare_cv_folds

    mds = load_modeling_dataset("etfs", "fwd_ret_21d")
    configs = load_configs("etfs", "fwd_ret_21d", family="linear")
    folds = prepare_cv_folds(mds.dataset.to_pandas(), mds.splits, ...)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import polars as pl
import yaml

from utils.artifact_specs import (
    load_feature_spec,
    load_label_spec,
    resolve_label_buffer,
    resolve_label_buffer_unit,
    resolve_label_horizon,
    resolve_market_semantics,
    resolve_storage_path,
)
from utils.cv_splits import generate_cv_splits, make_wf_config

RANDOM_SEED = 42
MIN_TEMPORAL_DATE_COVERAGE = 0.95  # 允许日历边界处有短暂缺口，但不允许整个窗口缺失。
# 时序模型在预热期内无法输出值，仅训练窗口开头允许出现这种缺口。
# 在 crypto_perps_funding 上进行了实测，其 GARCH 和 HMM 特征采用基于 90 根 K 线的滚动 z 分数：
# 第 0 折的预热期占 97/2024 个日期（4.8%），第 1 折占 119/1935 个日期
# （6.1%）。如果旧产物的折编号发生错位，窗口开头就会出现约占半个窗口的缺口，
# 因此这一上限仍能排除该产物。
MAX_TEMPORAL_WARMUP_FRACTION = 0.10


def file_sha256(path: Path) -> str:
    # 中文说明
    # 计算输入产物的 SHA-256 摘要，供缓存键标识其输入。
    """The SHA-256 digest of an input artifact, for a cache key that names its inputs."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def array_sha256(array: np.ndarray) -> str:
    # 中文说明
    # 对数组的形状、dtype 和连续存储的值计算哈希。
    #
    # 这样可涵盖文件摘要无法反映的因素：筛选、标的数量限制、行顺序、特征顺序和数据清洗规则。
    # 这些都在读取源文件后才生效。
    """Hash an array's shape, dtype and contiguous values.

    Covers what a file digest cannot: filtering, symbol limits, row order, feature
    order and cleaning semantics, all applied after the source files were read.
    """
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode())
    digest.update(repr(contiguous.shape).encode())
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def canonical_sha256(payload: Mapping) -> str:
    # 中文说明
    # 按稳定的键顺序和日期序列化方式，对嵌套的数据约定计算哈希。
    """Hash a nested contract with stable key ordering and date serialization."""
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def notebook_cache_signature(
    notebook_py: Path,
    *,
    inputs: Mapping[str, str],
    settings: Mapping[str, object],
) -> dict:
    # 中文说明
    # notebook 将此签名与缓存的拟合结果一同保存，以识别过期结果。
    #
    # 仅凭文件是否存在来决定是否使用缓存，看似方便，却可能导致结果错误：
    # 一旦修改生成缓存的代码，notebook 就会在新源码下悄然重新发布上次运行的数值。
    # 发布的页面于是把这些结果归于实际上并未算出它们的代码，
    # 而溯源标记也发现不了问题，因为它关联的是 .py 和 .ipynb，
    # 两者都是新版。
    #
    # 因此，签名除了包含输入摘要和影响拟合结果的设置，还包含 notebook 自身的源码摘要。
    # 对 notebook 的任何编辑都会使签名失效。这种做法有意采用比跟踪相关函数
    # 更粗的粒度：多跑一次只会耗费时间，
    # 少跑一次却会让书中出现错误的数值。
    """The signature a notebook stores beside cached fit results, so a stale one is caught.

    A cache keyed on nothing but the file's existence is a correctness hazard, not a
    convenience: change the code that produced it and the notebook silently republishes
    the previous run's numbers under the new source. The published page then claims
    results its own code did not compute, and nothing in the provenance stamp catches
    it - that stamp binds the .py to the .ipynb, and both are the new ones.

    So the signature carries the notebook's own source digest alongside the input
    digests and the settings that change a fit. Any edit to the notebook invalidates
    it, which is deliberately coarser than tracking the functions that matter: a
    needless re-run costs time, and a missed one costs a wrong number in the book.
    """
    return {
        "notebook_source_sha256": file_sha256(notebook_py),
        "inputs": dict(inputs),
        "settings": dict(settings),
    }


def conformal_quantile(scores: np.ndarray, coverage: float) -> float:
    # 中文说明
    # 根据校准分数计算覆盖率为 ``coverage`` 的分割共形预测区间半宽。
    #
    # 分割共形预测通过选取从小到大排在第 ``ceil((n + 1) * coverage)`` 位的
    # 校准分数，获得有限样本覆盖率保证。这里必须严格向上取整。
    # 取值必须是校准集中实际存在、
    # 且恰好排在该位置的分数。
    #
    # ``np.quantile`` 的两种直观写法都无法实现这一点。
    # 默认方法在两个相邻分数之间插值，所得区间比指定秩对应的区间更窄，
    # 少掉的恰好是向上取整为有限样本补足的余量。
    # ``method="higher"`` 虽然向上取到实际存在的分数，
    # 却仍将分位水平映射到 ``n - 1`` 个间隔，而非 ``n`` 个秩。
    # 因此，对每个 ``k < n``，传入 ``k / n`` 都会选中秩 ``k + 1``。
    # 实测 n=100 时，k=91 选中秩 92；n=1000 时，k=901 选中秩 902。
    # 这种偏差使区间变宽，不会破坏覆盖率保证，但所得区间既不符合
    # 该方法的定义，也不符合上下文的表述。
    #
    # 当 ``k > n`` 时，没有任何校准分数能达到所要求的覆盖率，区间因此无界。
    # 例如，仅有 5 个样本的校准集无法保证 90% 的覆盖率。
    # ``method="higher"`` 此时会悄然返回最大分数，
    # 相当于给出了数据无法支持的保证。
    #
    # 本函数在这种情况下返回 ``inf``，因此所得区间无界，
    # 这一点从返回值就能看出。
    #
    # 无穷大的分数会保留并参与排序。它是有效的不符合度分数，
    # 排在所有有限分数之上。如果将它滤除，``n`` 就会减小，
    # 返回的区间会比校准集所支持的区间*更窄*。
    # NaN 分数根本没有秩，因此遇到它时会报错，
    # 而不会直接丢弃。原因相同：悄然删除它会改变
    # 计算覆盖率保证所用的分母。
    """The split-conformal interval half-width for ``coverage``, from calibration scores.

    Split conformal prediction earns its finite-sample coverage guarantee by taking
    the ``ceil((n + 1) * coverage)``-th smallest calibration score, and the ceiling
    has to be taken literally. The value must be a score that is actually in the
    calibration set, at that rank.

    ``np.quantile`` cannot express this, at either of its two obvious spellings.
    Its default interpolates between the two neighbouring scores, returning
    something narrower than the rank by exactly the finite-sample margin the
    ceiling exists to supply. ``method="higher"`` rounds up to a real score but
    still maps the level onto ``n - 1`` intervals rather than ``n`` ranks, so
    passing ``k / n`` selects rank ``k + 1`` for every ``k < n`` - measured on
    n=100 (rank 92 for k=91) and n=1000 (rank 902 for k=901). That errs wide
    rather than narrow, so it does not break the guarantee, but it is not the
    interval the method defines and it is not what the surrounding prose claims.

    When ``k > n`` no calibration score attains the requested coverage - a
    calibration set of 5 cannot certify 90% - and the interval is unbounded.
    ``method="higher"`` silently returns the largest score there, which asserts a
    guarantee the data cannot support.

    Returns ``inf`` in that case, so the interval it produces is unbounded and
    obviously so.

    An infinite score is kept and ranked, not filtered: it is a real
    nonconformity score, it orders above every finite one, and dropping it would
    shrink ``n`` and hand back a *narrower* interval than the calibration set
    supports. A NaN score has no rank at all, so it is refused rather than
    dropped, for the same reason: silently removing it changes the denominator
    the guarantee is computed from.
    """
    if not 0 < coverage < 1:
        raise ValueError(f"coverage must lie strictly between 0 and 1, got {coverage}")
    ranked = np.asarray(scores, dtype=float)
    n_nan = int(np.isnan(ranked).sum())
    if n_nan:
        raise ValueError(
            f"{n_nan} of {ranked.size} calibration scores are NaN and cannot be ranked. "
            "A conformal quantile is a rank in the calibration set, so dropping them would "
            "change the sample size the coverage guarantee is computed from."
        )
    n = ranked.size
    if n == 0:
        return float("inf")
    rank = math.ceil((n + 1) * coverage)
    if rank > n:
        return float("inf")
    return float(np.partition(ranked, rank - 1)[rank - 1])


def seed_everything(seed: int = RANDOM_SEED) -> None:
    # 中文说明
    # 设置所有随机种子，以确保结果完全可复现（CPU + GPU）。
    #
    # 必须在执行任何随机操作前调用。要使每一折的结果都可复现，
    # 请在每折开始时再次调用
    # ``seed_everything(RANDOM_SEED + fold_id)``。
    """Set all random seeds for full reproducibility (CPU + GPU).

    Must be called before any stochastic operation. For per-fold
    reproducibility, call again at the start of each fold with
    ``seed_everything(RANDOM_SEED + fold_id)``.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass  # 仅使用 sklearn/numpy 的模型（PCA、IPCA）无需 torch


from utils.paths import get_case_study_dir

# 仅用作标识符、不作为特征的列
ID_COLS = {
    "date",
    "timestamp",
    "asset",
    "symbol",
    "stock_id",
    "product",
    "position",
    "instrument_id",
}

# 可能造成信息泄漏或由其他列组合而成的元数据列（不属于独立特征）
META_LEAK = {
    "underlying_price",
    "instr_mid",
    "instr_bid",
    "instr_ask",
    "ls_signal",
    "risk_adj_score",
}


@dataclass
class ModelingDataset:
    # 中文说明
    # 存放已完成全部连接的建模数据集及其已识别表结构的容器。
    """Container for a fully-joined modeling dataset with detected schema."""

    dataset: pl.DataFrame
    feature_names: list[str]
    label_col: str
    date_col: str
    entity_cols: list[str]
    join_cols: list[str]
    splits: list[dict[str, Any]]
    label_buffer: str
    # 标识数据集来自哪个案例研究。调用方在持久化或缓存数据集的任何衍生结果时都需要这个标识，
    # 而仅凭数据帧无法还原它。
    case_study_id: str = ""
    cv_config: Any = None  # WalkForwardConfig（可选，避免强制导入依赖）
    task_type: str = "regression"  # "regression" 或 "classification"
    num_classes: int = 0  # 回归为 0，分类为 2+
    class_values: list = field(default_factory=list)  # 分类标签去重并排序后的取值
    # 各折的时序特征，带有 'fold' 列。加载器尽可能采用惰性加载：
    # 在 us_equities_panel 中，该产物有 68.7M 行。每个调用方都只需要一折，
    # 将其全部物化却使整个运行过程占用了 8.7 GB 内存。请通过
    # ``fold_temporal_frame`` 访问，切勿直接对其使用索引。
    temporal_by_fold: pl.LazyFrame | pl.DataFrame | pd.DataFrame | None = None
    temporal_keys: list[str] = field(default_factory=list)  # 时序特征的连接键
    temporal_feature_names: list[str] = field(default_factory=list)  # 时序特征列名
    temporal_artifact_splits: list[dict[str, Any]] = field(default_factory=list)
    # 构建设计矩阵所用的浮点类型。从案例研究的
    # ``features.storage_dtype`` 读取；准备各折数据时采用该类型，不固定为 float64。
    feature_dtype: str = "float64"
    # 用于评估分类预测的连续收益率标签。
    # 对于回归标签，此项为 None。设置后，该列位于 ``dataset`` 中，
    # 下游计算 IC 时必须使用该列，不能使用二元标签 ``label_col``。
    eval_label_col: str | None = None
    # 面板自身包含的特征列表，与加载时请求的 ``columns`` 列投影无关。
    # ``feature_names`` 描述 ``dataset`` 中的数据帧，会随列投影缩小；
    # 本列表描述的是产物本身，不会随投影缩小。记录标识时必须读取本列表，
    # 这样调用方缩小自身的加载范围时，就不会改变它从未触及的运行记录的键。
    # 未做列投影时，本列表等于 ``feature_names``。仅当 ``ModelingDataset``
    # 是手动构造、而非通过 ``load_modeling_dataset`` 构造时，本列表才为空。
    # 此时 ``input_lineage`` 回退到 ``feature_names``，行为与之前完全相同。
    panel_feature_names: list[str] = field(default_factory=list)
    # 用于推导 ``input_lineage`` 的输入：产物路径和标的范围缩减设置。
    # 无法通过该对象的其他信息还原这些输入。
    lineage_inputs: dict[str, Any] = field(default_factory=dict, repr=False)
    _input_lineage: dict[str, Any] | None = field(default=None, init=False, repr=False)

    @property
    def input_lineage(self) -> dict[str, Any]:
        # 中文说明
        # 用于确定标识的输入溯源信息，在首次使用时计算。
        #
        # 持久化训练结果的训练规格包含这组信息，以免产物或交叉验证窗口变化后
        # 仍复用旧的训练哈希。计算时需为每个输入产物生成摘要，而这些产物可达数 GB：
        # 仅 nasdaq100 的特征 parquet 文件就有 7 GB，计算哈希耗时 ~12 s。
        # 只有将这组信息传给 ``build_training_spec`` 的 notebook 才需要它。
        # 在这里计算，而不在 ``load_modeling_dataset`` 中计算，
        # 其他调用方就无需承担这项开销。
        """Identity-defining input lineage, computed on first use.

        A training spec that persists results includes this payload so changed
        artifacts or CV windows cannot reuse an old training hash. It digests
        every input artifact, and those run to gigabytes - nasdaq100's feature
        parquet alone is 7 GB and takes ~12 s to hash - while only the notebooks
        that pass it to ``build_training_spec`` need it. Computing it here rather
        than in ``load_modeling_dataset`` keeps that cost off every other caller.
        """
        if self._input_lineage is None:
            if not self.lineage_inputs:
                raise ValueError(
                    "input_lineage is unavailable: this ModelingDataset was built without "
                    "lineage_inputs. Construct it via load_modeling_dataset()."
                )
            self._input_lineage = build_modeling_input_lineage(
                artifacts=self.lineage_inputs["artifacts"],
                feature_names=self.panel_feature_names or self.feature_names,
                splits=self.splits,
                label_buffer=self.label_buffer,
                task_type=self.task_type,
                eval_label_col=self.eval_label_col,
                max_symbols=self.lineage_inputs["max_symbols"],
                symbols=self.lineage_inputs["symbols"],
                feature_dtype=self.feature_dtype,
            )
        return self._input_lineage


def _sha256_file(path: Path) -> str:
    # 中文说明
    # 按字节计算输入产物的摘要，用于确定标识。
    #
    # 重复写入时摘要保持稳定，但改变编码后就不再稳定。两个 parquet 文件即使数据完全相同，
    # 只要写入时采用不同的压缩编码或行组大小，哈希就会不同。
    # 此摘要包含在 `computation.feature_artifacts` 和
    # `computation.input_data_spec.artifacts` 中，而这两项都在参与哈希计算的 `computation`
    # 块内。因此，更换压缩编码会让读取该产物的每次运行都得到不同的 `training_hash`。
    #
    # 两项措施防止了这种分化。`artifact_digest._PARQUET_WRITE_SETTINGS` 显式指定这些产物的
    # 写入编码，避免沿用库的默认值。
    # `tests/test_artifact_digest_encoding.py` 记录固定数据帧按此设置写入后生成的字节，
    # 因此一旦编码变化，测试就会失败，避免注册表为同一项工作
    # 生成两个标识。
    #
    # `artifact_digest.value_digest` 根据列的*值*计算摘要，新版标识应在此处采用它。
    # 如果现在切换，九个在用注册表中的全部 1,305 次已登记训练运行都要重新生成键。
    # 这相当于重新推导所有标识，超出了修复的范围。
    """Digest an identity-defining input artifact's bytes.

    Stable across repeated writes, not across encodings. Two parquet files holding
    identical data hash differently if they were written with a different compression
    codec or row-group size, and this digest is inside `computation.feature_artifacts` and
    `computation.input_data_spec.artifacts`, which are inside the hashed `computation`
    block - so a codec change forks the `training_hash` of every run reading that artifact.

    Two things hold that shut. `artifact_digest._PARQUET_WRITE_SETTINGS` states the
    encoding these artifacts are written under rather than inheriting a library default,
    and `tests/test_artifact_digest_encoding.py` records the bytes a fixed frame produces
    under it, so a change arrives as a failing test rather than as a registry that has
    grown two identities for one piece of work.

    `artifact_digest.value_digest` digests column *values* and is what a new identity
    version should use here; changing it now would re-key all 1,305 registered training
    runs across the nine live registries, which is a re-derivation rather than a fix.
    """
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_modeling_input_lineage(
    *,
    artifacts: dict[str, Path],
    feature_names: list[str],
    splits: list[dict[str, Any]],
    label_buffer: str,
    task_type: str,
    eval_label_col: str | None,
    max_symbols: int,
    symbols: list[str] | None,
    feature_dtype: str = "float64",
) -> dict[str, Any]:
    # 中文说明
    # 构建随训练运行记录一同持久化的可移植输入标识。
    #
    # 标识中包含 ``feature_dtype``，因为产物本身无法反映精度声明。声明精度不会改变
    # 案例研究读取的 parquet 文件。如果不将精度纳入标识，双精度和单精度拟合结果
    # 就会得到相同的训练标识，注册表也会在训练规格要求其中一种精度时，
    # 返回较早的另一种精度的结果。
    #
    # 只有取值不是 ``float64`` 时，才将其写入标识数据。无条件添加这个键会改变
    # 所有案例研究的指纹，包括未声明精度的八个案例，并使这些案例的所有已登记训练运行失效。
    # 省略默认值可使原有指纹保持不变，只有显式声明其他精度的案例研究
    # 才会获得新指纹。出于同样的原因，今后添加任何默认值时
    # 都必须采用相同的做法。
    """Build the portable input identity carried by persisted training runs.

    ``feature_dtype`` is part of the identity because the artifacts are not. The parquet files
    a case study reads are unchanged by a precision declaration, so without this a result fitted
    in double precision and one fitted in single resolve to the same training identity, and the
    registry serves the older one for a spec that asked for the other.

    It is written into the payload only when it is not ``float64``. A key added unconditionally
    changes the fingerprint of every case study, including the eight that declared nothing, and
    would invalidate every training run already registered against them. Omitting the default
    keeps those fingerprints exactly as they were and gives only the declaring case study a new
    one. Any future default must be added the same way, for the same reason.
    """
    split_fields = ("fold", "train_start", "train_end", "val_start", "val_end")

    def _normalize(key: str, value: Any) -> str:
        # 对 pd.Timestamp 调用 str() 会得到 "2019-01-07 00:00:00" 或 "...+00:00"，
        # 具体取决于调用方的窗口边界是否带有时区信息。因此，以这两种方式读取同一个
        # 窗口会得到不同的指纹。
        if key == "fold":
            return str(value)
        return pd.Timestamp(value).tz_localize(None).isoformat()

    normalized_splits = [
        {key: _normalize(key, split[key]) for key in split_fields if split.get(key) is not None}
        for split in splits
    ]
    payload: dict[str, Any] = {
        "schema_version": 1,
        "artifacts": {
            name: {"sha256": _sha256_file(path), "size": path.stat().st_size}
            for name, path in sorted(artifacts.items())
        },
        "feature_names": list(feature_names),
        "splits": normalized_splits,
        "label_buffer": label_buffer,
        "task_type": task_type,
        "eval_label_col": eval_label_col,
        "max_symbols": int(max_symbols),
        "symbols": sorted(symbols) if symbols else None,
    }
    if feature_dtype != "float64":
        payload["feature_dtype"] = feature_dtype
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["fingerprint"] = hashlib.sha256(canonical.encode()).hexdigest()
    return payload


# ---------------------------------------------------------------------------
# 交叉验证 / 评估协议配置
# ---------------------------------------------------------------------------


@dataclass
class WalkForwardConfig:
    # 中文说明
    # 前向滚动交叉验证配置。
    #
    # 兼容 ml4t.diagnostic.splitters.WalkForwardCV。
    """Config for walk-forward cross-validation.

    Compatible with ml4t.diagnostic.splitters.WalkForwardCV.
    """

    n_splits: int
    train_size: str
    test_size: str
    embargo_td: str
    label_horizon: str
    timestamp_col: str = "timestamp"
    calendar_id: str | None = None
    test_start: str | None = None
    test_end: str | None = None

    def model_dump(self) -> dict:
        # 中文说明
        # 以字典形式返回各字段（兼容 Pydantic 的 API）。
        """Return fields as a dict (Pydantic-compatible API)."""
        from dataclasses import asdict

        return asdict(self)

    def to_json(self, path: str | Path) -> None:
        # 中文说明
        # 将配置序列化为 JSON 文件（兼容 Pydantic 的 API）。
        """Serialize config to a JSON file (Pydantic-compatible API)."""
        import json

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.model_dump(), f, indent=2)

    @classmethod
    def from_json(cls, path: str | Path) -> WalkForwardConfig:
        # 中文说明
        # 从 JSON 文件反序列化配置。
        """Deserialize config from a JSON file."""
        import json

        with open(path) as f:
            data = json.load(f)
        return cls(**data)


# `labels.buffer` 指定一段时长，其单位决定将该值存入哪个防泄漏字段。
# 这里保留单位别名，不通过 pandas 将其规范化，因为 `8H` 和 `15T`
# 都是已弃用的写法。pandas 2.3 仍接受这两种写法并发出 FutureWarning，
# pandas 3 则不再支持，而 `crypto_perps_funding`
# 声明的正是 `8H`。
_BUFFER_UNITS = {
    "d": "days",
    "day": "days",
    "days": "days",
    "h": "hours",
    "hour": "hours",
    "hours": "hours",
    "t": "minutes",
    "m": "minutes",
    "min": "minutes",
    "mins": "minutes",
    "minute": "minutes",
    "minutes": "minutes",
    "w": "weeks",
    "week": "weeks",
    "weeks": "weeks",
}
# 每个月的时长并不固定。划分器接受 Timedelta，因此声明的一个月按 30 天计算。
# `us_firm_characteristics` 声明了 `1M`，一直以来使用的就是这个值。
# 在查询上表之前，先区分大小写匹配 `M`，
# 因为小写 `m` 表示分钟。
_CALENDAR_MONTH_DAYS = 30
_BUFFER_RE = re.compile(r"^(\d+)\s*([A-Za-z]+)$")
_BUFFER_ACCEPTED = (
    "a whole number and a unit (`21D`, `8H`, `16min`, `5W`, `1M` for a 30-day "
    "month), or an ISO 8601 duration (`P21D`, `PT16M`)"
)


def _label_horizon_guards(buffer: str) -> dict[str, int]:
    # 中文说明
    # 将 ``labels.buffer`` 字符串转换为防泄漏字段。
    #
    # 遇到无法解析的值时抛出 ``ValueError``。绝不能在解析失败时返回空字典：
    # ``_label_horizon_to_iso`` 过去会将空字典转换为 ``"P0D"``，所以本函数
    # 无法识别的缓冲期会变成*完全没有隔离期*，
    # 既不抛出异常，也不记录日志。``nasdaq100_microstructure`` 就曾处于这种状态，
    # 因为 ``16min`` 不匹配任何单字符单位分支。
    """Turn a ``labels.buffer`` string into the leakage-guard fields.

    Raises ``ValueError`` on anything it cannot read. It must never fall through
    to an empty dict: ``_label_horizon_to_iso`` turned that into ``"P0D"``, so a
    buffer this function did not recognize became *no embargo at all* with
    nothing raised and nothing logged. ``nasdaq100_microstructure`` sat in that
    state, because ``16min`` matched none of the single-character branches.
    """
    text = str(buffer).strip()
    if not text:
        msg = f"labels.buffer is empty; expected {_BUFFER_ACCEPTED}"
        raise ValueError(msg)

    match = _BUFFER_RE.match(text)
    if match and match.group(2) == "M":
        return {"label_horizon_days": int(match.group(1)) * _CALENDAR_MONTH_DAYS}
    if match and match.group(2).lower() in _BUFFER_UNITS:
        value, unit = int(match.group(1)), _BUFFER_UNITS[match.group(2).lower()]
        if unit == "weeks":
            return {"label_horizon_days": value * 7}
        return {f"label_horizon_{unit}": value}

    # 其他写法，如 ISO 8601 时长或 `2h30min` 这样的复合时长，均交给 pandas 解析。
    # 划分器自身的配置也采用这种做法。
    try:
        delta = pd.Timedelta(text)
    except ValueError as exc:
        msg = f"Cannot read labels.buffer {text!r}; expected {_BUFFER_ACCEPTED}"
        raise ValueError(msg) from exc
    if delta < pd.Timedelta(0):
        msg = f"labels.buffer {text!r} is negative; an embargo cannot run backwards"
        raise ValueError(msg)
    total = delta.total_seconds()
    if total != int(total):
        # int() 会截断小数，因此不足一秒的缓冲期会变成 0 秒，通过下面的整天数检查，
        # 并被解析为 `P0D`。这样就会从另一条路径悄然取消隔离期，
        # 而本函数正是为了排除这种情况。
        msg = (
            f"labels.buffer {text!r} is {delta}, which carries a fraction of a second; "
            f"the leakage guards carry whole days, hours or minutes"
        )
        raise ValueError(msg)
    seconds = int(total)
    if seconds % 86400 == 0:
        return {"label_horizon_days": seconds // 86400}
    if seconds % 3600 == 0:
        return {"label_horizon_hours": seconds // 3600}
    if seconds % 60 == 0:
        return {"label_horizon_minutes": seconds // 60}
    msg = (
        f"labels.buffer {text!r} is {delta}, which is not a whole number of "
        f"minutes; the leakage guards carry days, hours or minutes"
    )
    raise ValueError(msg)


def _buffer_guards(buffer: str, setup_path: Path) -> dict[str, int]:
    # 中文说明
    # 调用 ``_label_horizon_guards``，并在错误信息中注明声明该值的文件。
    #
    # 最终用户看到 `Cannot read labels.buffer '5 weeks'` 时，需要知道这个值出自九个配置文件中的哪一个。
    # 仅凭解析器无法确定其来源。
    """``_label_horizon_guards``, with the file that declared the value in the error.

    An end user reading `Cannot read labels.buffer '5 weeks'` has to find which of
    the nine setups said it; the parser alone does not know.
    """
    try:
        return _label_horizon_guards(buffer)
    except ValueError as exc:
        msg = f"{exc} (declared in {setup_path})"
        raise ValueError(msg) from exc


def load_protocol(case_study_id: str) -> dict:
    # 中文说明
    # 从 config/setup.yaml 加载评估协议。
    #
    # 返回包含 n_splits、train_size、test_size、holdout、
    # leakage_guards 和 calendar 的字典。
    """Load evaluation protocol from config/setup.yaml.

    Returns dict with n_splits, train_size, test_size, holdout,
    leakage_guards, calendar.
    """
    path = get_case_study_dir(case_study_id) / "config" / "setup.yaml"
    if not path.exists():
        msg = f"Setup not found: {path}"
        raise FileNotFoundError(msg)

    with open(path) as f:
        setup = yaml.safe_load(f)

    ev = setup.get("evaluation", {})
    labels = setup.get("labels", {})
    market_semantics = resolve_market_semantics(case_study_id, setup)

    protocol = {
        "n_splits": ev.get("n_splits", 5),
        "train_size": ev.get("train_size", "5Y"),
        "test_size": ev.get("val_size", "1Y"),
        "step_size": ev.get("step_size", "1Y"),
        "calendar": market_semantics.get("calendar") or ev.get("calendar", "NYSE"),
        "holdout": {
            "start": ev.get("holdout_start"),
            "end": ev.get("holdout_end"),
        },
        # "21D", "8h", "15T", "60m", "16min", "1M"——参见 _label_horizon_guards。
        "leakage_guards": _buffer_guards(labels.get("buffer", "21D"), path),
    }

    return protocol


def _label_horizon_to_iso(leakage_guards: dict) -> str:
    # 中文说明
    # 将标签期限转换为 ISO 8601 时长字符串。
    #
    # 如果防泄漏字段不含标签期限，则抛出异常。过去返回的 ``"P0D"`` 表示合法的零时长隔离期，
    # 因此无法解析的缓冲期和有意取消隔离期的声明
    # 会生成完全相同的配置，二者无从区分。
    # 如需取消隔离期，请显式声明为 ``0D``。
    """Convert label horizon to ISO 8601 duration string.

    Raises on guards that carry no horizon. The ``"P0D"`` this used to return is
    a valid embargo of zero, so an unreadable buffer and a deliberate
    no-embargo declaration produced the same config and nothing distinguished
    them. Declare no embargo as ``0D`` to get it.
    """
    if "label_horizon_days" in leakage_guards:
        return f"P{leakage_guards['label_horizon_days']}D"
    if "label_horizon_hours" in leakage_guards:
        return f"PT{leakage_guards['label_horizon_hours']}H"
    if "label_horizon_minutes" in leakage_guards:
        return f"PT{leakage_guards['label_horizon_minutes']}M"
    msg = (
        f"Leakage guards {leakage_guards!r} carry no label horizon, so there is no "
        f"embargo to apply. Declare `labels.buffer: 0D` for no embargo."
    )
    raise ValueError(msg)


def get_cv_config(case_study_id: str) -> WalkForwardConfig:
    # 中文说明
    # 从案例研究的 setup.yaml 加载前向滚动交叉验证配置。
    #
    # 这是交叉验证配置的唯一入口。配置读取自
    # ``case_studies/{id}/config/setup.yaml``。
    """Load walk-forward CV config from case study setup.yaml.

    This is the single entry point for CV configuration. Reads
    from ``case_studies/{id}/config/setup.yaml``.
    """
    protocol = load_protocol(case_study_id)
    embargo = _label_horizon_to_iso(protocol.get("leakage_guards", {}))
    holdout = protocol.get("holdout", {})

    return WalkForwardConfig(
        n_splits=protocol["n_splits"],
        train_size=protocol["train_size"],
        test_size=protocol["test_size"],
        embargo_td=embargo,
        label_horizon=embargo,
        calendar_id=protocol.get("calendar", "NYSE"),
        test_start=str(holdout["start"]) if holdout.get("start") else None,
        test_end=str(holdout["end"]) if holdout.get("end") else None,
    )


# 分类标签前缀
_CLASSIFICATION_PREFIXES = ("fwd_dir_", "fwd_class_", "fwd_tb_", "fwd_carry_")


def detect_label_type(label_col: str, label_series: pl.Series) -> tuple[str, int, list]:
    # 中文说明
    # 根据标签名称和取值判断任务是回归还是分类。
    #
    # 返回 (task_type, num_classes, class_values)。
    # - task_type："regression" 或 "classification"
    # - num_classes：回归为 0，分类为 2+
    # - class_values：分类时为去重并排序后的标签值，回归时为 []
    """Detect regression vs classification from label name and values.

    Returns (task_type, num_classes, class_values).
    - task_type: "regression" or "classification"
    - num_classes: 0 for regression, 2+ for classification
    - class_values: sorted unique values for classification, [] for regression
    """
    is_classification = any(label_col.startswith(p) for p in _CLASSIFICATION_PREFIXES)

    # 如果标签为整数类型且不同取值较少，也判定为分类任务
    if not is_classification and label_series.dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64):
        if label_series.drop_nulls().n_unique() <= 10:
            is_classification = True

    if not is_classification:
        return "regression", 0, []

    unique_vals = sorted(label_series.drop_nulls().unique().to_list())
    return "classification", len(unique_vals), unique_vals


def get_classification_eval_label(case_study_id: str, label: str) -> str:
    # 中文说明
    # 返回生成指定分类标签所依据的连续收益率标签。
    #
    # 分类预测（概率或类别取值的期望）必须以原始连续收益率为基准进行评估，
    # 不能用二元或类别标签本身评估。
    # ``Spearman(score, fwd_continuous_return)`` 才是相应的 IC，
    # 而 ``Spearman(score, binary_label)`` 会退化为 ``2·(AUC − 0.5)``。
    #
    # 每个案例研究都在 ``config/setup.yaml`` 的
    # ``labels.classification_eval_label`` 下声明此映射。运行时不进行推断，
    # 每个分类标签都必须
    # 显式登记。
    #
    # 参数
    # ----------
    # case_study_id : str
    #     案例研究标识符（例如 ``"us_firm_characteristics"``）。
    # label : str
    #     分类标签名称（例如 ``"fwd_class_1m"``）。
    #
    # 返回值
    # -------
    # str
    #     连续收益率标签名称（例如 ``"fwd_ret_1m"``）。
    #
    # 异常
    # ------
    # KeyError
    #     如果 ``setup.yaml`` 中缺少
    #     ``labels.classification_eval_label[label]``，则抛出此异常。
    """Return the continuous return that a classification label is derived from.

    Classification predictions (probabilities or class-expected-values) must be
    scored against the underlying continuous return, not the binary/categorical
    label itself: ``Spearman(score, fwd_continuous_return)`` is the proper IC,
    while ``Spearman(score, binary_label)`` collapses to ``2·(AUC − 0.5)``.

    The mapping is declared per-case-study under
    ``labels.classification_eval_label`` in ``config/setup.yaml``. There is no
    runtime inference — every classification label must be registered
    explicitly.

    Parameters
    ----------
    case_study_id : str
        Case study identifier (e.g., ``"us_firm_characteristics"``).
    label : str
        Classification label name (e.g., ``"fwd_class_1m"``).

    Returns
    -------
    str
        Continuous-return label name (e.g., ``"fwd_ret_1m"``).

    Raises
    ------
    KeyError
        If ``labels.classification_eval_label[label]`` is missing from
        ``setup.yaml``.
    """
    from utils import CASE_STUDIES_DIR

    setup_path = CASE_STUDIES_DIR / case_study_id / "config" / "setup.yaml"
    setup = yaml.safe_load(setup_path.read_text())
    mapping = (setup.get("labels") or {}).get("classification_eval_label") or {}
    if label not in mapping:
        raise KeyError(
            f"labels.classification_eval_label[{label!r}] not declared in "
            f"case_studies/{case_study_id}/config/setup.yaml. Add an entry mapping "
            f"the binary/categorical label to its source continuous-return label "
            f"(e.g., {label}: fwd_ret_1m). IC for classification predictions is "
            f"computed against the continuous return — there is no silent fallback."
        )
    return str(mapping[label])


def get_direction_labels(case_study_id: str, label: str) -> tuple[str, ...]:
    # 中文说明
    # 返回由给定连续收益率标签划分出的分类标签。
    #
    # 反向查询 ``labels.classification_eval_label``。该映射声明每个分类标签源自哪个连续收益率标签。
    # 反向查询即可得知某个收益率对应哪些方向标签，
    # 而用 AUC 评估回归模型时正需要这些标签。无需为反向查询单独声明映射，
    # 因为共用一个映射就不会出现正反向声明互相矛盾的情况。
    #
    # 如果案例研究没有为该收益率声明分类标签，则返回空元组。
    # 九个案例研究中有五个属于这种情况。
    """Return the classification labels cut from a given continuous-return label.

    ``labels.classification_eval_label`` read backwards. It declares which continuous return
    each classification label was derived from; inverting it says which direction labels exist
    for a return, which is what scoring a regression model by AUC needs. No separate
    declaration is added for the inverse - one mapping cannot disagree with itself.

    Returns an empty tuple when the case study declares no classification label for this
    return, which is the case for five of the nine.
    """
    from utils import CASE_STUDIES_DIR

    setup_path = CASE_STUDIES_DIR / case_study_id / "config" / "setup.yaml"
    setup = yaml.safe_load(setup_path.read_text())
    mapping = (setup.get("labels") or {}).get("classification_eval_label") or {}
    return tuple(sorted(k for k, v in mapping.items() if v == label))


def verify_artifact_sidecars(
    artifacts: Mapping[str, Path],
    *,
    require_sidecar: bool = True,
    values: bool = True,
) -> dict[str, str]:
    # 中文说明
    # 根据生成方写入的摘要伴随文件，核验每个输入产物。
    #
    # ``case_studies/utils/artifact_digest.py`` 在每个产物旁写入 ``<artifact>.digest.json``，
    # 记录内容哈希、行数和键列。
    # 在引入本函数之前，阶段 02 和阶段 03 写出这些文件后就没有任何代码读取它们，
    # 溯源链到此中断，上游数值的变化也就无法反映在下游标识中。
    # 本函数弥补的是一个具体的缺口：
    # 注册表记录了特征集的*名称*，却没有记录特征*值*的摘要。
    # 因此，除非读取特征值，否则用修正后的特征训练的模型，
    # 与用修正前存在信息泄漏的特征训练的模型，
    # 会得到完全相同的 training_hash。
    #
    # 摘要与文件不符时抛出异常。伴随文件*缺失*时是否也抛出异常，由调用方决定，
    # 因为这两种情况说明的问题不同。摘要不符说明数值已变，
    # 记录却没有随之更新，这本身就是缺陷，任何情况下都不能接受。
    # 伴随文件缺失仅说明生成方没有留下记录。
    # 这种情况与未经记录的改动无法区分，但在引入伴随文件之前写出的
    # 所有产物也都处于这种状态。
    #
    # 返回每个产物经核验的摘要，以便调用方将其纳入训练规格。
    # 映射中不包含因 ``require_sidecar=False`` 而跳过的产物；
    # 当 ``values=False`` 时，所有产物都不包含在映射中。
    # 这两种情况都不会以空值占位。
    #
    # ``values`` 决定检查的开销，两种设置回答的问题不同。
    # 启用时，读取 parquet 文件并为每一行计算哈希，据此生成记录中的内容摘要。
    # 摘要与行顺序无关，当且仅当数值变化时才会变化。
    # 禁用时，仅比较行数，从 parquet 元数据即可取得行数，无需读取任何列。
    # 这种低开销检查无法发现行数不变的数值改动，
    # 但能发现程序崩溃造成的典型问题：``write_artifact`` 先写 parquet 文件，再写伴随文件，
    # 所以重新生成产物时一旦中断，就会留下新数据和旧记录，
    # 而新数据的行数几乎总是与旧记录不同。
    #
    # ``load_modeling_dataset`` 每次加载时都执行低开销检查，启用 ``verify_input_digests`` 时执行完整检查。
    # ``scripts/verify_artifact_sidecars.py`` 则在重新生成产物后，对所有案例研究执行一次完整检查。
    # 这样分工是出于开销考虑：对 us_equities_panel 的特征矩阵计算哈希，
    # 需要读取数 GB 数据，还要对 68M 个行哈希排序。
    #
    # 伴随文件*缺失*时是否抛出异常，由调用方决定，因为检查文件是否存在和检查摘要是否一致，
    # 得到的证据不同。缺少伴随文件说明生成方没有留下记录；
    # 在引入伴随文件之前写出的所有产物都是如此。如果在重新生成这些产物之前
    # 就强制要求提供伴随文件，检查会仅因文件缺失而失败，而非因为数值发生了变化。
    # 实测结果如下：截至 2026-08-09，51 个生产产物中有 49 个带有伴随文件，
    # 两处缺失都在 sp500_options 中，而
    # ``ml4t/third-edition-test-data/intermediates`` 下的 CI 测试数据**一个伴随文件也没有**：
    # cme_futures 的 7 个中有 0 个，etfs 的 5 个中有 0 个，fx_pairs 的 6 个中有 0 个，us_equities_panel 的 6 个中有 0 个。
    """Check each input artifact against the digest sidecar its producer wrote.

    ``case_studies/utils/artifact_digest.py`` writes ``<artifact>.digest.json``
    beside every artifact, recording the content hash, the row count and the key
    columns. Until this function existed nothing read one: stage 02 and stage 03
    wrote them and the chain stopped, so an upstream value change could not reach
    a downstream identity. What it closes is narrow and worth stating exactly - the
    registry records feature-set *names* and no digest of feature *values*, so a
    model trained on corrected features and one trained on the leaky version it
    replaced produce the identical training_hash unless something reads the values.

    Raises on a digest that disagrees with the file. Whether a *missing* sidecar
    also raises is the caller's to choose, because the two carry different
    evidence. A disagreeing sidecar is a value that moved without its record
    moving with it, which is the defect itself, and it is never acceptable. A
    missing sidecar means the producer recorded nothing, which cannot be told
    apart from a silent change but is also the state of every artifact written
    before the sidecar existed.

    Returns the verified digest per artifact, so the caller can carry it into the
    training spec. Artifacts skipped under ``require_sidecar=False``, and every
    artifact under ``values=False``, are absent from the mapping rather than
    present with a null.

    ``values`` chooses what the check costs, and the two settings answer different
    questions. With it, the parquet is read and every row hashed, which is what the
    recorded content digest is - order-independent, so it moves when and only when
    a value moves. Without it, only the row count is compared, which parquet
    metadata answers without reading a column. The cheap check cannot see a value
    change that preserves the row count, and it does see the case that a crash
    creates: ``write_artifact`` writes the parquet before its sidecar, so an
    interrupted regeneration leaves new data beside the previous record, and new
    data almost always has a different number of rows.

    ``load_modeling_dataset`` runs the cheap check on every load and the full one
    under ``verify_input_digests``; ``scripts/verify_artifact_sidecars.py`` runs the
    full one over every case study, once, after a regeneration. That split is about
    cost: hashing us_equities_panel's feature matrix is a multi-GB read plus a sort
    over 68M row hashes.

    Whether a *missing* sidecar raises is the caller's to choose, because presence
    and disagreement carry different evidence. A missing sidecar means the producer
    recorded nothing, which is the state of every artifact written before the
    sidecar existed, and requiring presence before those are regenerated fails for
    absence rather than for a changed value. Measured rather than assumed: on
    2026-08-09 the production artifacts carried 49 sidecars out of 51, both gaps in
    sp500_options, while the CI fixtures under
    ``ml4t/third-edition-test-data/intermediates`` carried **none** - 0 of 7 for
    cme_futures, 0 of 5 for etfs, 0 of 6 for fx_pairs, 0 of 6 for us_equities_panel.
    """
    from case_studies.utils.artifact_digest import read_digest, sidecar_path, value_digest

    verified: dict[str, str] = {}
    problems: list[str] = []
    for name, path in sorted(artifacts.items()):
        side = sidecar_path(path)
        if not side.exists():
            if require_sidecar:
                problems.append(f"{name}: no digest sidecar beside {path.name}")
            continue
        try:
            record = read_digest(path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            problems.append(f"{name}: sidecar unreadable ({exc})")
            continue
        recorded = record.get("digest")
        if not recorded:
            problems.append(f"{name}: sidecar records no digest")
            continue

        rows = record.get("n_rows")
        if not values:
            if rows is None:
                continue
            try:
                actual_rows = cast(
                    pl.DataFrame,
                    pl.scan_parquet(path).select(pl.len()).collect(),
                ).item()
            except (OSError, pl.exceptions.PolarsError) as exc:
                problems.append(f"{name}: {path.name} unreadable ({exc})")
                continue
            if int(rows) != int(actual_rows):
                problems.append(
                    f"{name}: {path.name} holds {actual_rows} rows, its sidecar records {rows}"
                )
            continue

        try:
            frame = pl.read_parquet(path)
        except (OSError, pl.exceptions.PolarsError) as exc:
            problems.append(f"{name}: {path.name} unreadable ({exc})")
            continue
        actual = value_digest(frame)
        if actual != recorded:
            problems.append(f"{name}: {path.name} hashes {actual}, its sidecar records {recorded}")
            continue
        if rows is not None and int(rows) != frame.height:
            problems.append(
                f"{name}: {path.name} holds {frame.height} rows, its sidecar records {rows}"
            )
            continue
        verified[name] = recorded

    if problems:
        raise ValueError(
            "input artifacts do not match the digests their producers recorded, so a "
            "training run built on them would carry an identity that does not describe "
            "its inputs: " + "; ".join(problems)
        )
    return verified


def feature_storage_dtype(case_study_id: str) -> pl.DataType:
    # 中文说明
    # 案例研究存储特征矩阵并用其拟合模型时采用的浮点类型。
    #
    # 除非案例研究的 ``setup.yaml`` 中通过 ``features.storage_dtype`` 另行指定，否则使用 ``float64``。
    # 按案例研究分别声明，是因为只有大型面板才需要较窄的类型：
    # ``nasdaq100_microstructure`` 有 16,098,877 行 x 88 个特征，其建模数据集使用双精度时占 10.9 GB，
    # 使用单精度时占 5.6 GB。小型案例研究采用任一精度都能轻松完成拟合，
    # 降低精度只会改变数值结果，并无收益。
    """The float type a case study stores and fits its feature matrices in.

    ``float64`` unless ``features.storage_dtype`` in the case study's ``setup.yaml`` says
    otherwise. Declared per case study because only the large panels need the narrower type:
    ``nasdaq100_microstructure`` is 16,098,877 rows x 88 features, which is 10.9 GB of modeling
    dataset in double precision against 5.6 GB in single, while the small case studies fit
    comfortably either way and narrowing them would move their numbers for no gain.
    """
    # 直接从仓库读取。若通过 ``get_case_study_dir`` 读取，就会重定向到
    # ``ML4T_OUTPUT_DIR``。每个 CI 作业都将其指向不含 ``config/`` 的临时目录，
    # 因此经过重定向后，每个案例研究都会取默认值。这样一来，查询案例研究声明了什么，
    # 得到的都会是“未声明”，且没有任何提示。
    from utils import CASE_STUDIES_DIR

    setup_path = CASE_STUDIES_DIR / case_study_id / "config" / "setup.yaml"
    if not setup_path.exists():
        return pl.Float64
    declared = (yaml.safe_load(setup_path.read_text()) or {}).get("features", {})
    name = (declared or {}).get("storage_dtype", "float64")
    if name not in {"float32", "float64"}:
        raise ValueError(
            f"{case_study_id}: features.storage_dtype must be float32 or float64, got {name!r}"
        )
    return pl.Float32 if name == "float32" else pl.Float64


def load_modeling_dataset(
    case_study_id: str,
    primary_label: str,
    max_symbols: int = 0,
    symbols: list[str] | None = None,
    verify_input_digests: bool = False,
    columns: Sequence[str] | None = None,
) -> ModelingDataset:
    # 中文说明
    # 加载并连接案例研究的特征、时序特征和标签。
    #
    # 这是第 11 章及后续章节所有建模 notebook 的标准数据加载函数。
    # 它负责识别表结构（区分 date 与 timestamp，以及 asset、
    # stock_id 与 product）、转换时序特征连接键的类型，并缩小标的范围。
    #
    # 参数
    # ----------
    # case_study_id : str
    #     案例研究标识符（例如 "etfs"、"crypto_perps_funding"）。
    # primary_label : str
    #     不含扩展名的标签文件名（例如 "fwd_ret_21d"）。
    # max_symbols : int，默认值为 0
    #     缩小标的范围以加快开发。0 = 全部标的。
    # symbols : str 列表，可选
    #     显式指定要保留的标的代码。若提供此列表，标的范围将限定为
    #     所列代码与可用代码的交集，
    #     并忽略 ``max_symbols``。测试用它来固定一个小型标的集合，
    #     确保其中的标的在精简测试数据中存在（例如 Darts 的基础收益率序列）。
    #     相比之下，``max_symbols`` 会优先选择历史记录最多的标的，
    #     而抽样数据集中可能没有这些标的。
    # columns : str 序列，可选
    #     要保留的特征列。列投影下推到扫描阶段，因此无需将面板的全部列物化。
    #     ``max_symbols`` 缩减行数，此参数缩减列数，
    #     因此需要完整标的范围的调用方仍可使用此参数。连接键、
    #     识别出的日期列和实体列以及标签列始终会纳入结果，所以返回的数据帧既包含请求的列，
    #     也包含连接和确定各折窗口所需的列。如果请求的列名在三个产物中都不存在，
    #     则抛出异常，不会悄然将其丢弃。
    #     不传此参数时保留全部列。
    #
    # 返回值
    # -------
    # ModelingDataset
    #     包含连接后的数据集、已识别的表结构及交叉验证划分的容器。
    """Load and join features + temporal + labels for a case study.

    This is the canonical data loading function for ALL Ch11+ modeling
    notebooks. It handles schema detection (date vs timestamp, asset vs
    stock_id vs product), temporal join-key casting, and universe reduction.

    Parameters
    ----------
    case_study_id : str
        Case study identifier (e.g., "etfs", "crypto_perps_funding").
    primary_label : str
        Label file stem (e.g., "fwd_ret_21d").
    max_symbols : int, default 0
        Universe reduction for fast development. 0 = all symbols.
    symbols : list of str, optional
        Explicit symbol whitelist. When given, the universe is restricted to
        exactly these symbols (intersected with what is available) and
        ``max_symbols`` is ignored. Used by tests to pin a small universe that
        is guaranteed to exist in the reduced test-data (e.g. the Darts base
        return series), rather than the top-by-history selection ``max_symbols``
        makes — which can pick symbols absent from a sampled data set.
    columns : sequence of str, optional
        Feature columns to keep, projected into the scans so the panel is never
        materialized at full width. ``max_symbols`` narrows the row axis and this
        narrows the column axis; a caller that needs the whole universe can still
        use this one. The join keys, the detected date and entity columns and the
        label are always added, so the returned frame is the requested columns
        plus what the join and the fold geometry need. A name that is in none of
        the three artifacts raises rather than being dropped silently. Passing
        nothing keeps the full width.

    Returns
    -------
    ModelingDataset
        Container with joined dataset, detected schema, and CV splits.
    """
    case_dir = get_case_study_dir(case_study_id)
    financial_spec = load_feature_spec(case_study_id, "financial")
    temporal_spec = load_feature_spec(case_study_id, "model_based")
    label_spec = load_label_spec(case_study_id, primary_label)

    # 加载前检查所需文件是否存在
    features_path = resolve_storage_path(
        case_study_id, financial_spec, "features/financial.parquet"
    )
    label_path = resolve_storage_path(case_study_id, label_spec, f"labels/{primary_label}.parquet")

    missing = []
    if not features_path.exists():
        missing.append(("features/financial.parquet", "03_financial_features"))
    if not label_path.exists():
        missing.append((f"labels/{primary_label}.parquet", "02_labels"))
    if not (case_dir / "config" / "setup.yaml").exists():
        missing.append(("config/setup.yaml", None))

    if missing:
        # 显示文字：'`{case_study_id}`' 建模缺少以下必需文件：
        print(f"\n  Missing prerequisites for '{case_study_id}' modeling:\n")
        for path, producer in missing:
            if producer is None:
                # 显示文字：`{path}`  （人工维护的权威文件，请确保已提交）
                print(f"    {path}  (canonical hand-curated file — ensure committed)")
            else:
                # 显示文字：`{path}`  （请先运行 `{producer}`.py）
                print(f"    {path}  (run {producer}.py first)")
        first_producer = next((p for _, p in missing if p is not None), None)
        if first_producer is not None:
            print("\n  Example:")
            # 显示文字：运行命令：uv run python case_studies/`{case_study_id}`/`{first_producer}`.py
            print(f"    uv run python case_studies/{case_study_id}/{first_producer}.py\n")
        raise FileNotFoundError(
            f"Missing prerequisites for '{case_study_id}': " + ", ".join(p for p, _ in missing)
        )

    # 加载产物。在扫描阶段就应用声明的存储类型，因此采用单精度拟合的案例研究
    # 在加载过程中无需物化双精度数据。
    storage_dtype = feature_storage_dtype(case_study_id)

    def _narrow(frame: pl.LazyFrame) -> pl.LazyFrame:
        if storage_dtype != pl.Float64:
            narrow = [n for n, t in frame.collect_schema().items() if t == pl.Float64]
            if narrow:
                frame = frame.with_columns([pl.col(c).cast(storage_dtype) for c in narrow])
        return frame

    # 先惰性扫描，不立即读取。缩小规模的运行必须在面板物化*之前*缩小实体范围，
    # 而只有知道连接键后才能选择要保留的实体，
    # 因此要等这两项都确定后才执行 collect，见下文“缩小标的范围”。
    features_lazy = _narrow(pl.scan_parquet(features_path))

    temporal_path = resolve_storage_path(
        case_study_id, temporal_spec, "features/model_based.parquet"
    )
    # 先惰性扫描，不立即读取。该产物按折存储，因此行数是特征表的数倍：
    # 在 us_equities_panel 中，该产物有 68.7M 行，面板则有 9.9M 行。每个调用方只需要一折，
    # 因此将折筛选条件下推到扫描阶段，无需将整个产物载入内存。
    temporal = pl.scan_parquet(temporal_path) if temporal_path.exists() else None
    if temporal is not None and storage_dtype != pl.Float64:
        narrow = [n for n, t in temporal.collect_schema().items() if t == pl.Float64]
        if narrow:
            temporal = temporal.with_columns([pl.col(c).cast(storage_dtype) for c in narrow])
    temporal_columns = temporal.collect_schema().names() if temporal is not None else []

    # 这里有意保留标签精度。``features.storage_dtype`` 适用于设计矩阵；
    # 标签是计算 IC 和所有评估指标时使用的目标值。
    # ``gbm_fold`` 规定，无论设计矩阵转换为何种类型，标签都保持 float64。
    labels_lazy = pl.scan_parquet(label_path)

    label_columns = labels_lazy.collect_schema().names()
    feature_columns = features_lazy.collect_schema().names()

    # 自动识别标签列（标签文件中的非 ID 列）
    label_col = [c for c in label_columns if c not in ID_COLS][0]

    # 从特征表中识别日期列
    feature_keys = sorted(set(feature_columns) & ID_COLS)
    date_col = "timestamp" if "timestamp" in feature_keys else "date"
    alt_date = "timestamp" if date_col == "date" else "date"

    # 统一各数据帧的日期列名
    if alt_date in label_columns and date_col not in label_columns:
        labels_lazy = labels_lazy.rename({alt_date: date_col})
        label_columns = [date_col if c == alt_date else c for c in label_columns]
    if temporal is not None and alt_date in temporal_columns and date_col not in temporal_columns:
        temporal = temporal.rename({alt_date: date_col})
        temporal_columns = [date_col if c == alt_date else c for c in temporal_columns]

    # 识别连接列
    label_keys = sorted(set(label_columns) & ID_COLS)
    join_cols = sorted(set(feature_keys) & set(label_keys))
    entity_cols = [c for c in join_cols if c != date_col]

    # 一次扫描即可满足下文两处用途。以前排序时会在排序键函数中调用 ``n_unique``，
    # 导致每次比较都重新统计该列的不同取值数。
    cardinality: dict[str, int] = {}
    if entity_cols:
        cardinality = (
            features_lazy.select([pl.col(c).n_unique().alias(c) for c in entity_cols])
            .collect()
            .row(0, named=True)
        )

    # 滤除取值恒定的实体列（例如 instrument_id='straddle_30d_atm'），
    # 这类列会把所有实体归入同一组，导致无法计算截面 IC。
    # 注意：join_cols 保留所有共有的 ID 列，以确保连接时的数据完整性。
    # 仅在计算 IC 时单独筛选 entity_cols。
    entity_cols = [c for c in entity_cols if cardinality[c] > 1]

    # 按基数降序排列，让主实体列（不同取值最多的列）排在首位。
    # 下游代码使用 entity_cols[0] 计算 IC 时，这一顺序很重要
    # （例如，CME 期货的 'product' 有 30 个不同取值，'position' 有 3 个）。
    entity_cols = sorted(entity_cols, key=lambda c: cardinality[c], reverse=True)

    # 将列投影下推到扫描阶段，原因与下文缩小标的范围相同：
    # 如果调用方拿到数据框才选择列，读取全部列的开销就已经发生了。
    # ``us_equities_panel`` 的 DML 估计目标只用到连接结果中 74 列里的 7 列，
    # 但内存占用峰值曾达 17.6 GiB，而这七列仅占 0.47 GB。
    #
    # 实际保留的列是请求列与连接、折划分所需列的并集。
    # 缺少连接键就无法连接数据框，缺少标签就没有建模目标，
    # 缺少 ``fold`` 就无法按键选出每一折要替换进去的值。
    # 正因为需要取并集，这个参数才由此处统一处理，无须各调用方分别处理。
    #
    # 列投影不得影响所记录的运行标识。下文的 ``feature_names`` 来自
    # 连接后的数据框，每次登记运行时，它都会两次参与哈希计算：一次直接作为
    # ``computation.feature_names``，另一次作为 ``input_data_spec`` 的一部分。因此，缩减加载列
    # 会使每个传入 ``columns`` 的调用方为相应运行生成新的键，尽管读取的产物相同，
    # 保留的值也完全相同。``build_modeling_input_lineage`` 已经从相反方向说明了同一条规则：
    # 添加 ``feature_dtype`` 时，如果案例的声明未变，指纹却因这项改动而改变，
    # 那么该案例下登记的所有运行都会失效。
    # 因此，这里先记录面板自身的特征列表，再通过投影缩减列清单。
    # 下文生成标识时读取的是 ``panel_feature_names``。
    # 调用方请求哪些列，只影响加载范围。
    panel_feature_columns = list(feature_columns)
    panel_temporal_columns = list(temporal_columns)

    if columns is not None:
        requested = list(dict.fromkeys(columns))
        known = set(feature_columns) | set(temporal_columns) | set(label_columns)
        unknown = [c for c in requested if c not in known]
        if unknown:
            raise ValueError(
                f"load_modeling_dataset({case_study_id!r}, {primary_label!r}) was asked for "
                f"columns no artifact carries: {unknown}. The three artifacts carry "
                f"{sorted(known)}."
            )
        keep_cols = set(requested) | set(join_cols) | set(feature_keys) | set(entity_cols)
        keep_cols |= {date_col, label_col}
        feature_columns = [c for c in feature_columns if c in keep_cols]
        features_lazy = features_lazy.select(feature_columns)
        if temporal is not None:
            temporal_columns = [c for c in temporal_columns if c in keep_cols | {"fold"}]
            temporal = temporal.select(temporal_columns)

    # 将缩小标的范围的操作下推到扫描阶段，无须等到面板构建完成后再筛选。
    #
    # 以前这一步在函数末尾执行，此时特征和标签都已完整读入并完成连接，
    # 缩小范围几乎省不了内存：在 nasdaq100_microstructure 的 115 个标的中只选五个，
    # 仅占标的总数的 4.3%，内存峰值仍达 39.98 GB，
    # 全量运行则为 51.5 GB。预览就要耗用生产运行 78% 的内存，已经失去了预览的意义。
    # 正因如此，在两个最大的案例上，先做冒烟测试再全量运行的流程
    # 根本无法执行。
    #
    # 选出的标的集合与以往相同。``top_entities`` 按实体在最终面板中的行数排名，
    # 因此这里仅用两次扫描所得的键列做内连接，并在结果上计数。
    # 内连接结果与最终面板的行完全对应：时序特征表先按键去重，再作为右表参与左连接，
    # 这一步和删除 META_LEAK 列都不会增减任何行。
    #
    # 生产运行传入 ``max_symbols=0`` 且不传 ``symbols``，因此两个分支都不会执行。
    #
    # 在筛选前保留对标签表的引用，因为下文要从标签表推导各折的边界，
    # 而缩小标的范围会改变时间轴。``generate_cv_splits`` 读取传入数据框中所有不同的
    # 时间戳，因此从 cme_futures 的 30 个产品中删去 25 个，就会少掉四个交易日，
    # 每个折边界都会提前两个交易日。
    # 2026-09-06 的实测结果显示，同样的调用在全部标的上得到的第 0 折验证窗口为
    # 2019-01-03..2020-01-02，在五个产品的预览中则为 2018-12-31..2019-12-30。
    # 下游各环节不会随之移动窗口，因为 ``canonical_window`` 始终读取完整的标签 parquet 文件。
    # 因此回测加载的是标准窗口内的价格，而预览预测包含两个窗口外的交易日，
    # ``Strategy._decision_weights`` 会因决策产物的键超出价格网格而拒绝该产物。
    # 在 #780 之前，先完整读入两个数据框，再缩小标的范围，因此这次调用原本就能看到
    # 完整时间轴。将筛选下推到扫描阶段后，这里拿到的才是
    # 缩减后的数据框。
    unreduced_labels_lazy = labels_lazy
    if entity_cols:
        primary_entity = entity_cols[0]
        keep: list | None = None
        if symbols:
            keep = list(symbols)
        elif max_symbols > 0:
            from utils.data_quality import top_entities

            keep = top_entities(
                features_lazy.select(join_cols).join(
                    labels_lazy.select(join_cols), on=join_cols, how="inner"
                ),
                max_symbols,
                primary_entity,
            )
        if keep is not None:
            # implode：直接向 is_in 传入相同 dtype 的 Series 有歧义，polars 已弃用这种写法。
            # 这里要判断的是元素是否属于该值集合。
            keep_values = pl.Series(primary_entity, keep).implode()
            features_lazy = features_lazy.filter(pl.col(primary_entity).is_in(keep_values))
            labels_lazy = labels_lazy.filter(pl.col(primary_entity).is_in(keep_values))
            if temporal is not None and primary_entity in temporal_columns:
                temporal = temporal.filter(pl.col(primary_entity).is_in(keep_values))

    features = features_lazy.collect()
    labels = labels_lazy.collect()

    # 连接常规特征与时序特征（使用左连接保留所有特征行）
    temporal_by_fold_pd = None
    _temporal_keys = []
    _temporal_feature_names = []

    if temporal is not None:
        temporal_schema = temporal.collect_schema()
        _temporal_keys = sorted(set(temporal_columns) & set(feature_keys))
        casts = {
            k: features.schema[k]
            for k in _temporal_keys
            if temporal_schema[k] != features.schema[k]
        }
        if casts:
            temporal = temporal.cast(casts)

        if "fold" in temporal_columns:
            # 按折生成的时序特征。数据集用一折的数据占位，以保持表结构完整。
            # 准备各折数据时，``fold_temporal_frame`` 会替换为对应折的实际值，
            # 每次只读取请求的那一折。
            _temporal_feature_names = [
                c for c in temporal_columns if c not in set(_temporal_keys) | {"fold"}
            ]
            fold_ids = sorted(temporal.select(pl.col("fold").unique()).collect()["fold"].to_list())
            placeholder_dedup = (
                temporal.filter(pl.col("fold") == fold_ids[0])
                .drop("fold")
                .unique(subset=_temporal_keys, keep="last")
                .collect()
            )
            dataset = features.join(placeholder_dedup, on=_temporal_keys, how="left", suffix="_t")
            del placeholder_dedup

            # 保留惰性求值。在这里物化数据，曾导致一次运行同时将所有折驻留在内存中。
            temporal_by_fold_pd = temporal
        else:
            # 不分折：每个键对应一个值，可直接按键连接。按计划重新拟合会产生这种结构，
            # 任何不按折拟合的阶段也会产生这种结构。
            #
            # 这里记录列名的原因与按折处理的分支相同：
            # 列名指明面板中哪些列来自模型生成的特征产物。
            # 以前没有记录这些名称，因此不分折的产物报告自己没有任何模型生成的特征，
            # 而对应的列其实就在 `dataset` 中。这些特征实际参与了计算，
            # 却无法查出具体用了哪些特征。所有使用这份列表的代码
            # 还要求提供 `temporal_by_fold`，而此处该值仍为 None，
            # 因此补全列表不会影响任何按折替换操作。
            _temporal_feature_names = [c for c in temporal_columns if c not in set(_temporal_keys)]
            temporal_dedup = temporal.unique(subset=_temporal_keys, keep="last").collect()
            dataset = features.join(temporal_dedup, on=_temporal_keys, how="left", suffix="_t")
            del temporal_dedup
    else:
        dataset = features

    # 与标签表做内连接（删除没有标签的行）
    dataset = dataset.join(labels, on=join_cols, how="inner")
    # 连接的两个输入此后都不会再用到。以前没有在这里释放它们，函数返回时仍占用三份面板的内存：
    # 连接后的数据集、构建该数据集的特征面板，以及标签面板。
    # 对于完整的 nasdaq100_microstructure 面板，仅特征面板就占 5.6 GB。
    del features, labels

    # 删除混入的所有元数据列
    drop_cols = [c for c in dataset.columns if c in META_LEAK]
    if drop_cols:
        dataset = dataset.drop(drop_cols)

    # 特征列 = 除 ID 列和标签列以外的所有列
    feature_names = [c for c in dataset.columns if c not in ID_COLS and c != label_col]

    # 根据投影前保存的各份列清单，重建与未投影加载完全相同的特征列表。
    # 连接时先排列左表各列，再排列右表的非键列，各自保持源表顺序。
    # 因此，只需依次拼接三份源列清单，再应用与上文 ``feature_names``
    # 相同的筛选条件，即可还原未投影时的顺序。
    #
    # 这种重建方法唯一处理不了的情况，是金融特征产物与模型特征产物含有同名列：
    # polars 会给第二个同名列添加 ``_t`` 后缀，而仅凭源列清单
    # 无法还原加后缀后的列名所在的位置。2026-09-11 已检查全部八个案例，均无此情况。
    # 因此一旦遇到重名就报错，不猜测顺序，而且只在实际使用投影时检查，
    # 因为未投影的加载路径直接使用 ``feature_names`` 本身，
    # 所得顺序必然准确。
    if columns is None:
        panel_feature_names = list(feature_names)
    else:
        collisions = sorted(
            (set(panel_feature_columns) & set(panel_temporal_columns)) - set(_temporal_keys)
        )
        if collisions:
            raise ValueError(
                f"{case_study_id}: the financial and model-based artifacts both carry "
                f"{collisions}, so a projected load cannot reconstruct the panel's feature "
                "order and would register an identity that differs from the unprojected "
                "load's. Rename the duplicate column in one artifact, or load without "
                "`columns`."
            )
        ordered = [
            *panel_feature_columns,
            *[c for c in panel_temporal_columns if c not in set(_temporal_keys) | {"fold"}],
            *[c for c in label_columns if c not in set(join_cols)],
        ]
        seen: set[str] = set()
        panel_feature_names = [
            c
            for c in ordered
            if c not in ID_COLS
            and c not in META_LEAK
            and c != label_col
            and not (c in seen or seen.add(c))
        ]

    # 交叉验证划分——从 setup.yaml 读取显式声明的缓冲期，可处理非标准标签
    setup = yaml.safe_load((case_dir / "config" / "setup.yaml").read_text())
    label_buffer = resolve_label_buffer(case_study_id, primary_label, setup)
    # 时长按交易日还是按日历时间计算，应由标签声明，不能让各调用方自行猜测。
    # 例如，距期权到期的 `35D` 按日历日计算，股票日频面板中的 `21D` 则指
    # 21 个交易日。仅凭时长本身无法区分这两种含义。
    buffer_unit = resolve_label_buffer_unit(case_study_id, primary_label, setup)
    if not label_buffer:
        raise ValueError(
            f"No explicit label buffer found for '{primary_label}' in "
            f"case_studies/{case_study_id}/config/setup.yaml. "
            f"Add buffer to labels.buffer (primary) or labels.variant_buffers (variants)."
        )
    # 折的划分由标签约定决定。如果从已连接特征的数据框推导边界，
    # 预热期的空值或特征的可用情况就可能改变交易日历，
    # 导致模型选择使用的窗口与 canonical_window() 不一致。
    splits = generate_cv_splits(
        unreduced_labels_lazy.select(date_col).unique().collect(),
        case_study_id=case_study_id,
        label_buffer=label_buffer,
        outcome_horizon=resolve_label_horizon(case_study_id, primary_label, setup),
        date_col=date_col,
        buffer_unit=buffer_unit,
    )
    temporal_artifact_splits: list[dict[str, Any]] = []
    if temporal_by_fold_pd is not None:
        assert temporal is not None
        validate_temporal_fold_coverage(
            dataset,
            temporal,
            splits,
            date_col=date_col,
        )
        # 产物只含一组按主标签窗口划分的折，上文已根据 ``fold`` 标识
        # 从中选出相应的行。因此，本次加载为折 F 返回的特征值，
        # 使用了截至*主标签* train_end 的数据进行拟合。
        # 如果另一标签的验证窗口开始得更早，评分就会用到拟合特征时已经见过的交易日。
        # 覆盖率检查发现不了这个问题：产物可以覆盖变体标签参与评分的每个日期，
        # 而拟合时使用的数据仍可能越过该验证窗口的起点。
        # 之所以在这里检查，是因为所有建模笔记本都通过这次调用获取数据。
        # 每次只检查当前加载的标签，因此只需处理一条标签时间轴，
        # 无须遍历所有标签的时间轴。
        from case_studies.utils.cv_window import (
            assert_variant_folds_are_out_of_sample,
            configured_labels,
            temporal_artifact_fold_boundaries,
        )

        configured = configured_labels(case_study_id)
        artifact_label = configured[0] if configured else primary_label
        temporal_artifact_splits = temporal_artifact_fold_boundaries(
            case_study_id,
            artifact_label,
            temporal_path,
        )
        if configured and primary_label != configured[0]:
            assert_variant_folds_are_out_of_sample(
                case_study_id, configured[0], variants=[primary_label]
            )

    # 用于对接库的 WalkForwardConfig
    # 将以月为单位的缓冲期换算为天数（pd.Timedelta 因 'M' 含义不明确而拒绝它）
    wf_horizon = label_buffer
    if wf_horizon and wf_horizon.endswith("M") and wf_horizon[:-1].isdigit():
        wf_horizon = f"{int(wf_horizon[:-1]) * 30}D"
    try:
        cv_config = make_wf_config(
            case_study_id,
            label_horizon=wf_horizon,
            date_col=date_col,
            buffer_unit=buffer_unit,
        )
    except Exception as exc:
        warnings.warn(f"WalkForwardConfig creation failed for {case_study_id}: {exc}", stacklevel=2)
        cv_config = None

    # 检测标签类型（回归或分类）
    task_type, num_classes, class_values = detect_label_type(label_col, dataset[label_col])

    # 对于分类标签，加载用于生成它们的连续收益率标签
    # from so IC can be computed against returns rather than the binary target.
    eval_label_col: str | None = None
    eval_label_path: Path | None = None
    if task_type == "classification":
        eval_label_col = get_classification_eval_label(case_study_id, label_col)
        eval_label_path = resolve_storage_path(
            case_study_id,
            load_label_spec(case_study_id, eval_label_col),
            f"labels/{eval_label_col}.parquet",
        )
        if not eval_label_path.exists():
            raise FileNotFoundError(
                f"Eval label parquet missing for classification label {label_col!r}: "
                f"expected {eval_label_path}. Generate it via 02_labels.py or update "
                f"labels.classification_eval_label[{label_col}] in setup.yaml."
            )
        eval_labels = pl.read_parquet(eval_label_path)
        # 必要时统一日期列名
        if alt_date in eval_labels.columns and date_col not in eval_labels.columns:
            eval_labels = eval_labels.rename({alt_date: date_col})
        # 使用相同的 join_cols 内连接评估列（删除缺少评估值的行）
        eval_join_cols = sorted(set(eval_labels.columns) & set(dataset.columns) & ID_COLS)
        eval_labels = eval_labels.select([*eval_join_cols, eval_label_col])
        dataset = dataset.join(eval_labels, on=eval_join_cols, how="left")
        # 更新 feature_names，避免将评估标签列用作特征
        feature_names = [
            c for c in dataset.columns if c not in ID_COLS and c not in {label_col, eval_label_col}
        ]
        panel_feature_names = [c for c in panel_feature_names if c != eval_label_col]

    input_artifacts = {
        "financial": features_path,
        "label": label_path,
    }
    if temporal_path.exists():
        input_artifacts["model_based"] = temporal_path
    if eval_label_path is not None:
        input_artifacts["eval_label"] = eval_label_path
    # 检查分为两个深度，标志位只决定检查到哪一层，
    # 两种设置都会执行检查。比较行数只需读取 parquet 元数据，无须读取任何列，因此每次都执行。
    # write_artifact 先写 parquet 文件，再写配套的摘要文件，
    # 所以重新生成过程一旦中断，新数据就会与旧记录并存，
    # 两者的行数几乎总是不同。要发现行数不变但数值发生变化的情况，
    # 就需要比较内容摘要，这意味着要对每一行计算哈希。
    # 对于 us_equities_panel，每次加载都要读取数 GB 数据，再对 68M 个行哈希值
    # 排序。scripts/verify_artifact_sidecars.py 在数据重新生成后
    # 会对全部产物统一执行一次同样的检查。
    # 批量运行时，这项开销应在那一次统一检查中承担。
    verify_artifact_sidecars(
        input_artifacts,
        require_sidecar=verify_input_digests,
        values=verify_input_digests,
    )
    return ModelingDataset(
        dataset=dataset,
        feature_names=feature_names,
        panel_feature_names=panel_feature_names,
        label_col=label_col,
        date_col=date_col,
        entity_cols=entity_cols,
        join_cols=join_cols,
        splits=splits,
        label_buffer=label_buffer,
        case_study_id=case_study_id,
        cv_config=cv_config,
        task_type=task_type,
        num_classes=num_classes,
        class_values=class_values,
        temporal_by_fold=temporal_by_fold_pd,
        temporal_keys=_temporal_keys,
        temporal_feature_names=_temporal_feature_names,
        temporal_artifact_splits=temporal_artifact_splits,
        feature_dtype="float32" if storage_dtype == pl.Float32 else "float64",
        eval_label_col=eval_label_col,
        lineage_inputs={
            "artifacts": input_artifacts,
            "max_symbols": max_symbols,
            "symbols": symbols,
        },
    )


def reduce_to_top_entities(
    dataset: pl.DataFrame,
    primary_entity: str,
    max_symbols: int,
) -> pl.DataFrame:
    # 中文说明
    # 保留行数最多的 ``max_symbols`` 个实体，行数相同时按名称排序。
    #
    # 这是建模端调用 :func:`utils.data_quality.top_entities` 的入口，实体筛选规则由该函数统一定义。
    # 加载器通过 ``apply_max_symbols`` 调用同一规则。
    # 两个调用方将同一数据集缩减至相同规模时，必须得到相同的标的集合。
    # 否则，只被一方选中的标的会缺失时序特征，
    # 程序虽然正常运行，结果却是错的。
    #
    # 生产运行设置 ``max_symbols=0``，不会执行到这里。
    """Keep the ``max_symbols`` entities with the most rows, ties broken by name.

    The modelling-side entry point to :func:`utils.data_quality.top_entities`, which
    is the one rule; the loaders reach the same one through ``apply_max_symbols``.
    Two callers reducing the same dataset to the same size have to get the same
    universe, or the ones only a single side chose carry null temporal features - a
    wrong answer that runs clean rather than a failure.

    Production runs set ``max_symbols=0`` and never reach this.
    """
    from utils.data_quality import top_entities

    selected = top_entities(dataset, max_symbols, primary_entity)
    # implode：直接向 is_in 传入相同 dtype 的 Series 有歧义，
    # polars 已弃用这种写法。这里要判断的是元素是否属于该值集合。
    return dataset.filter(
        pl.col(primary_entity).is_in(pl.Series(primary_entity, selected).implode())
    )


def _inclusive_end_of(boundary: str) -> pd.Timestamp:
    # 中文说明
    # 扩展配置的结束*日期*，使其覆盖该交易日的每根 K 线。
    #
    # ``setup.yaml`` 将 ``holdout_end`` 配置为日期，解析后得到的是当天零点。
    # 本模块每一折的筛选条件都是 ``timestamp <= val_end``。
    # 在日频面板上，K 线的时间戳本来就在零点，两者一致。在日内面板上，
    # 最后一个交易日的所有 K 线都排在零点*之后*，因此所有建模流程
    # 都会排除整个交易日：nasdaq100_microstructure 将 2021-12-31 的数据
    # 写入留出集折，生成端修复后新增了 38,610 行，
    # 但下游没有对其中任何一行评分。
    #
    # 如果边界已包含具体时刻，就按该时刻原样返回，
    # 这样配置仍可指定交易日内的某一时刻，
    # 包括明确写出的零点。因此这里读取配置中的*字符串*，
    # 因为 "2021-12-31" 和 "2021-12-31 00:00:00" 会被解析成同一个 Timestamp，
    # 而只有前者表示一整天。
    """Widen a configured end *date* to cover every bar of that session.

    ``setup.yaml`` configures ``holdout_end`` as a date. Parsed, it is that date
    at midnight, and every fold filter in this module is ``timestamp <= val_end``.
    On a daily panel the bar already sits at midnight and the two agree. On an
    intraday panel every bar of the final session sorts *after* midnight, so the
    whole session is excluded from every modeling path: nasdaq100_microstructure
    writes 2021-12-31 into its holdout fold - 38,610 rows added when the producer
    side was fixed - and no consumer scores one of them.

    A boundary that already carries a time of day is meant literally and is
    returned unchanged, so a config can still name an instant inside a session -
    including an explicit midnight. That is why this reads the configured *string*
    rather than the parsed Timestamp: "2021-12-31" and "2021-12-31 00:00:00" parse
    to the same instant, and only the first one means the whole day.
    """
    parsed = pd.Timestamp(boundary)
    names_a_time = any(sep in str(boundary) for sep in (" ", "T"))
    if names_a_time or parsed != parsed.normalize():
        return parsed
    return parsed + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)


def append_holdout_fold_if_needed(
    mds: ModelingDataset,
    prediction_split: str,
    case_study_id: str,
) -> None:
    # 中文说明
    # 当 ``prediction_split=='holdout'`` 时，向 ``mds.splits`` 追加一个留出集折。
    #
    # 边界取自 :func:`case_studies.research.holdout.build_holdout_cv`，
    # 它是推导这些边界的唯一依据。此函数过去自行计算边界，并且算错了：
    # 它设置了 ``train_end = val_start = holdout_start``，而 ``build_holdout_cv`` 会让训练窗口
    # 提前一个标签缓冲期结束。原来的做法有两个问题。首先，最后一个训练标签的结果窗口
    # 延伸到了留出集内，这正是设置缓冲期要防止的数据泄漏。其次，
    # 本模块的训练掩码包含两端的边界，因此边界交易日同时属于同一折的
    # 训练集*和*评估集。这样，用留出集评分的模型在拟合时就见过其中一个评分日，
    # 无论标签期限多长都会如此。
    #
    # 新增的折成为第 N+1 折，因此下游代码遍历 ``mds.splits`` 时，无须对训练循环做任何其他改动，
    # 就能为每个（训练运行，配置）组合生成一组留出集预测。
    #
    # 使用“全部可用数据”意味着从各交叉验证折的 ``min(train_start)`` 开始，
    # 由 :func:`utils.cv_splits.earliest_train_start` 从各窗口中读取该值。
    # 本函数以前按列表索引取值，在 etfs 上悄然丢掉了三年的数据：
    # 取到的是 2008-01-02，而最早一折始于 2005-01-03，因为当时第 0 折
    # 是最近的一折。在 ml4t-diagnostic 0.1.4 中，第 0 折最早，
    # ``splits[0]["train_start"]`` 碰巧给出相同结果。这正是坚持从窗口边界取值的原因：
    # 无论折的顺序改变前还是改变后，都能取到正确结果。
    #
    # 此操作具有幂等性：如果最后一折已经覆盖留出集窗口
    # （val_end 与 setup.yaml 的 holdout_end 一致），就不追加折。
    #
    # 用例：在 v4 参数扫描计划的第 4 轮中，仅为 nasdaq100 v4 的胜出配置
    # 重新生成留出集预测。验证集参数扫描保持 ``prediction_split=
    # 'validation'``（不加留出集折），最后只重新训练一次，使用
    # ``prediction_split='holdout'``。
    """Append a holdout fold to ``mds.splits`` when ``prediction_split=='holdout'``.

    The boundaries come from :func:`case_studies.research.holdout.build_holdout_cv`, which is
    the one derivation of them. This function used to compute its own, and computed them
    wrongly: it set ``train_end = val_start = holdout_start``, where ``build_holdout_cv`` stops
    one label buffer short. Two things were wrong with that. The last training label's outcome
    window reached into the holdout, which is the leak the buffer exists to prevent; and the
    training mask in this module is inclusive at both ends, so the boundary session sat in the
    training set *and* the evaluation set of the same fold - a holdout model fitted on a session
    it is scored on, independent of any label horizon.

    The fold becomes fold N+1, so downstream code iterating ``mds.splits`` produces one holdout
    prediction set per (training run, config) pair without any other change to the training loop.

    "Everything available" is ``min(train_start)`` across the CV folds, which
    :func:`utils.cv_splits.earliest_train_start` reads from the windows. Indexing the
    list is what this function used to do, and it silently discarded three years on
    etfs - 2008-01-02 against an earliest fold start of 2005-01-03 - because fold 0
    was then the most recent fold. Under ml4t-diagnostic 0.1.4 fold 0 is the earliest
    and ``splits[0]["train_start"]`` happens to agree, which is exactly why the read
    stays on the boundaries: it was right before the order changed and is right after.

    Idempotent — if the trailing fold already covers the holdout window
    (val_end matches setup.yaml's holdout_end), no fold is appended.

    Use case: nasdaq100 v4 winner-only holdout regeneration in Session 4
    of the v4 sweep program. The val sweep keeps ``prediction_split=
    'validation'`` (no holdout fold); the single retrain at the end uses
    ``prediction_split='holdout'``.
    """
    if prediction_split != "holdout":
        return
    if not mds.splits:
        msg = (
            "ModelingDataset.splits is empty; cannot derive train_start for "
            "the holdout fold. Verify that load_modeling_dataset produced "
            "at least one CV fold for this case study."
        )
        raise RuntimeError(msg)
    from case_studies.research.holdout import build_holdout_cv

    path = get_case_study_dir(case_study_id) / "config" / "setup.yaml"
    with open(path) as f:
        setup = yaml.safe_load(f)
    ev = setup.get("evaluation", {})
    holdout_start = str(ev.get("holdout_start", "")).strip()
    holdout_end = str(ev.get("holdout_end", "")).strip()
    if not holdout_start or not holdout_end:
        msg = (
            f"setup.yaml::evaluation.holdout_start/holdout_end missing for "
            f"case_studies/{case_study_id}; cannot append holdout fold."
        )
        raise KeyError(msg)
    # 使用 pd.Timestamp 类型的边界，与 generate_cv_splits 保持一致（后者将
    # train/val_start/end 存为时间戳）。混用原始字符串与时间戳，曾导致
    # 下文的幂等性检查始终无法匹配（str(Timestamp) != YAML 字符串），
    # 也可能导致 pandas 筛选时将不带时区的时间戳与带时区的时间戳进行比较。
    ho_start_ts = pd.Timestamp(holdout_start)
    ho_end_ts = _inclusive_end_of(holdout_end)
    # 检查是否有任意一折覆盖留出集窗口，包括但不限于最后一折。
    # 如果只读取固定位置，就又多了一处依赖折顺序正确的代码，
    # 而排在最后的未必是追加的留出集折。
    already_covered = any(
        s.get("val_end") is not None
        and pd.Timestamp(s["val_end"]) == ho_end_ts
        and pd.Timestamp(s["val_start"]) == ho_start_ts
        for s in mds.splits
    )
    if already_covered:
        return
    # 读取标签仅用于检查结果期限。由于所有标签共用一折，`build_holdout_cv` 取该案例
    # 声明的最长缓冲期作为间隔。
    derived = build_holdout_cv(
        {"label": str(setup["labels"]["primary"]), "computation": {"cv": {"folds": mds.splits}}},
        case_study=case_study_id,
        timeline=mds.dataset.get_column(mds.date_col).unique().sort().to_list(),
    )
    fold = dict(derived["folds"][0])
    holdout_fold = {
        "fold": len(mds.splits),
        "train_start": pd.Timestamp(fold["train_start"]),
        "train_end": pd.Timestamp(fold["train_end"]),
        "val_start": ho_start_ts,
        "val_end": ho_end_ts,
    }
    mds.splits.append(holdout_fold)
    # input_lineage 在首次访问时计算折集合的摘要并缓存结果。如果调用方在追加前
    # 已经读过该值，而这里又不清除缓存，那么调用方持久化的规范中，血缘信息
    # 描述的就会是一个已不存在的折集合。
    mds._input_lineage = None  # noqa: SLF001 — same module, and the cache is this call's to invalidate


# ---------------------------------------------------------------------------
# 加载配置
# ---------------------------------------------------------------------------


class ConfigError(Exception):
    # 中文说明
    # 加载模型配置或实例化模型失败时抛出此异常。
    """Raised when model config loading or instantiation fails."""


# 模型类型目录 → 模型族的映射
_MODEL_TYPE_TO_FAMILY: dict[str, str] = {
    "ols": "linear",
    "ridge": "linear",
    "lasso": "linear",
    "elastic_net": "linear",
    "logistic": "linear",
    "lgb": "gbm",
    "lstm": "deep_learning",
    "tcn": "deep_learning",
    "tsmixer": "deep_learning",
    "nlinear": "deep_learning",
    "nbeats": "deep_learning",
    "patchtst": "deep_learning",
    "tabm": "tabular_dl",
    "pca": "latent_factors",
    "ipca": "latent_factors",
    "cae": "latent_factors",
    "sae": "latent_factors",
    "sdf": "latent_factors",
    "dml": "causal_dml",
}

# 模型类型目录 → 实现库的映射
_MODEL_TYPE_TO_LIBRARY: dict[str, str] = {
    "ols": "sklearn",
    "ridge": "sklearn",
    "lasso": "sklearn",
    "elastic_net": "sklearn",
    "logistic": "sklearn",
    "lgb": "lightgbm",
    "lstm": "pytorch",
    "tcn": "pytorch",
    "tsmixer": "pytorch",
    "nlinear": "pytorch",
    "nbeats": "darts",
    "patchtst": "pytorch",
    "tabm": "tabm",
    "pca": "sklearn",
    "ipca": "sklearn",
    "cae": "pytorch",
    "sae": "pytorch",
    "sdf": "pytorch",
    "dml": "causal_ml",
}

# 覆盖目录默认实现库的配置名称
_CONFIG_LIBRARY_OVERRIDES: dict[str, str] = {
    "tabpfn": "tabpfn",
    "tsmixer": "darts",
}


def _enrich_config(preset: dict, preset_path: Path) -> dict:
    # 中文说明
    # 根据文件路径填入 config_name、family 和 library。
    #
    # 这些字段以前保存在 YAML 中，但也可以根据文件在文件系统中的位置推导：
    # ``config/{model_type}/{config_name}.yaml``。
    """Inject config_name, family, library from the file path.

    These were previously stored in the YAML but are derivable from the
    file system location: ``config/{model_type}/{config_name}.yaml``.
    """
    config_name = preset_path.stem
    model_type = preset_path.parent.name
    preset["config_name"] = config_name
    preset.setdefault("family", _MODEL_TYPE_TO_FAMILY.get(model_type, model_type))
    preset.setdefault(
        "library",
        _CONFIG_LIBRARY_OVERRIDES.get(config_name, _MODEL_TYPE_TO_LIBRARY.get(model_type, "")),
    )
    return preset


def _find_preset(config_root: Path, name: str) -> Path | None:
    # 中文说明
    # 在所有 config/{model_type}/ 子目录中查找预设的 YAML 文件。
    """Search all config/{model_type}/ subdirs for a preset YAML."""
    matches = list(config_root.glob(f"*/{name}.yaml"))
    return matches[0] if matches else None


def load_configs(
    case_study_id: str,
    label: str,
    family: str,
    *,
    case_dir: Path | None = None,
) -> list[dict[str, Any]]:
    # 中文说明
    # 加载指定标签和模型族的模型配置。
    #
    # 读取训练清单文件（例如 ``config/training/fwd_ret_21d.yaml``），
    # 取得指定模型族的配置名称列表，再从
    # ``case_studies/config/{model_type}/{config_name}.yaml`` 加载清单引用的各项预设。
    #
    # 参数
    # ----------
    # case_study_id : str
    #     案例标识符（例如 "etfs"）。
    # label : str
    #     标签名称（例如 "fwd_ret_21d"）。必须与
    #     ``config/training/`` 中的一个 YAML 文件对应。
    # family : str
    #     模型族（例如 "linear"、"gbm"、"deep_learning"）。
    # case_dir : Path, 可选
    #     用于读取清单和预设的案例目录。持有 ``Study`` 的调用方
    #     传入 ``study.root``，该路径在打开研究时就已解析。
    #     若不提供，则从 ``ML4T_OUTPUT_DIR`` 获取目录。该变量在进程内全局有效，
    #     打开研究后仍可更改。只读发布版研究在激活时会清除
    #     该变量，因此后续任何操作一旦重新设置它，读取就会
    #     在没有提示的情况下转向另一套清单，
    #     而那套清单可能经过精简。
    #
    # 返回值
    # -------
    # list[dict]
    #     每个字典都包含以下键：config_name、family、library、model_class、params。
    #
    # 异常
    # ------
    # ConfigError
    #     如果训练清单文件或其引用的某项预设缺失，则抛出此异常。
    """Load model configurations for a label and family.

    Reads the training menu file (e.g., ``config/training/fwd_ret_21d.yaml``) to
    get the list of config names for the given family, then loads each
    referenced preset from ``case_studies/config/{model_type}/{config_name}.yaml``.

    Parameters
    ----------
    case_study_id : str
        Case study identifier (e.g., "etfs").
    label : str
        Label name (e.g., "fwd_ret_21d"). Must match a YAML file in
        ``config/training/``.
    family : str
        Model family (e.g., "linear", "gbm", "deep_learning").
    case_dir : Path, optional
        The case study directory to read the menu and presets from. Callers
        holding a ``Study`` pass ``study.root``, which the study resolved when it
        was opened. Without it the directory comes from ``ML4T_OUTPUT_DIR``, which
        is process-global and can be changed after the study was opened - a
        read-only release study clears the variable on activation, so anything
        that re-installs it afterwards silently redirects these reads to a
        different, possibly reduced, set of menus.

    Returns
    -------
    list[dict]
        Each dict has keys: config_name, family, library, model_class, params.

    Raises
    ------
    ConfigError
        If the training menu file or a referenced preset is missing.
    """
    case_dir = Path(case_dir) if case_dir is not None else get_case_study_dir(case_study_id)
    label_config_path = case_dir / "config" / "training" / f"{label}.yaml"

    if not label_config_path.exists():
        raise ConfigError(
            f"No training config file found: {label_config_path}\n"
            f"Create it with the config names you want to run.\n"
            f"See case_studies/config/ for available presets."
        )

    label_config = yaml.safe_load(label_config_path.read_text())
    config_names = label_config.get(family, [])

    if not config_names:
        raise ConfigError(
            f"No '{family}' configs listed in {label_config_path}\n"
            f"Add config names under the '{family}:' key."
        )

    config_root = case_dir.parent / "config"
    configs = []
    for name in config_names:
        preset_path = _find_preset(config_root, name)
        if preset_path is None:
            raise ConfigError(
                f"Preset not found: {name}.yaml in {config_root}/*/\n"
                f"Referenced in {label_config_path} under '{family}'."
            )
        preset = yaml.safe_load(preset_path.read_text())
        _enrich_config(preset, preset_path)
        configs.append(preset)

    return configs


def resolve_linear_params(
    cfg: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> dict[str, Any]:
    # 中文说明
    # 为一个训练折确定线性模型预设的构造函数参数。
    #
    # 大多数预设指定 ``alpha`` 的绝对值，其参数原样返回。L1
    # 预设（Lasso、ElasticNet）也可以指定 ``alpha_frac``，即根据数据确定的
    # 退化阈值 ``alpha_max`` 的一个比例（该阈值是使所有系数
    # 都变为零的最小 alpha）。由于 ``alpha_max`` 按折从标准化的设计矩阵
    # 计算而来，``alpha_frac`` 会为每个案例的每一折自动校准
    # 正则化参数网格，因此比例 < 1 时始终至少有一个非零系数。
    # 这样可以避免硬编码 alpha 的绝对值。在信号较弱的案例中，
    # 硬编码的值可能高于 ``alpha_max``，导致整个 L1 模型族
    # 在没有提示的情况下因退化而被剔除。
    #
    # Lasso 的退化阈值是 ``max|Xᵀ(y − ȳ)| / n``，ElasticNet 的退化阈值则是
    # 该值除以 ``l1_ratio``（只有 L1 项决定系数何时开始非零）。
    #
    # 参数
    # ----------
    # cfg : dict
    #     包含 ``params`` 字典的预设配置（例如来自 :func:`load_configs`）。
    # X_train, y_train : np.ndarray
    #     当前折的标准化训练设计矩阵和训练目标。
    #
    # 返回值
    # -------
    # dict
    #     构造函数参数，其中 ``alpha`` 已确定，``alpha_frac`` 已移除。
    """Resolve a linear preset's constructor params for one training fold.

    Most presets carry an absolute ``alpha`` and are returned unchanged. L1
    presets (Lasso, ElasticNet) may instead specify ``alpha_frac`` — a fraction
    of the data-derived degeneracy boundary ``alpha_max`` (the smallest alpha
    that drives every coefficient to zero). Because ``alpha_max`` is computed
    per fold from the standardized design, ``alpha_frac`` auto-calibrates the
    regularization grid to each case study and fold, so a fraction < 1 always
    yields at least one non-zero coefficient. This avoids hardcoding absolute
    alphas that land above ``alpha_max`` for low-signal case studies (which
    would silently drop the entire L1 family as degenerate).

    For Lasso the degeneracy boundary is ``max|Xᵀ(y − ȳ)| / n``; for ElasticNet
    it is that quantity divided by ``l1_ratio`` (only the L1 term gates entry).

    Parameters
    ----------
    cfg : dict
        Preset config with a ``params`` dict (e.g. from :func:`load_configs`).
    X_train, y_train : np.ndarray
        Standardized training design and target for the current fold.

    Returns
    -------
    dict
        Constructor params with ``alpha`` resolved and ``alpha_frac`` removed.
    """
    params = dict(cfg["params"])
    frac = params.pop("alpha_frac", None)
    if frac is None:
        return params

    n = X_train.shape[0]
    residual = y_train - y_train.mean()
    alpha_max = float(np.max(np.abs(X_train.T @ residual))) / n
    l1_ratio = params.get("l1_ratio", 1.0)
    params["alpha"] = frac * alpha_max / l1_ratio
    return params


# ---------------------------------------------------------------------------
# 准备交叉验证折
# ---------------------------------------------------------------------------


def validate_temporal_fold_coverage(
    dataset: pl.DataFrame | pd.DataFrame,
    temporal_by_fold: pl.DataFrame | pd.DataFrame,
    splits: list[dict[str, Any]],
    *,
    date_col: str,
    min_date_coverage: float = MIN_TEMPORAL_DATE_COVERAGE,
    max_warmup_fraction: float = MAX_TEMPORAL_WARMUP_FRACTION,
) -> None:
    # 中文说明
    # 如果某一折的时序特征产物未覆盖交叉验证窗口，则报错。
    #
    # 覆盖率按去重后的决策时间戳计算，不按实体键计算。
    # 拟合时序模型时，跳过个别标的可能是合理的，这些标的的缺失值
    # 会在下游填补。但如果缺失一整段日期，就说明产物的折标识
    # 或时间窗口与标准交叉验证划分不一致。
    #
    # 时序模型在拟合前无法输出数值，因此*训练*窗口开头会有一段预热期，
    # 无论重新生成多少次产物都无法消除。如果训练窗口开头有一段连续未覆盖的日期，
    # 且其占窗口的比例不超过 ``max_warmup_fraction``，则不计入这段日期，
    # 只对窗口的其余部分计算覆盖率。
    # 验证窗口没有这样的宽限：每个用于模型评分的日期
    # 都必须有时序特征值。对可豁免的起始区间设置上限，
    # 是因为折标识发生错位的过期产物也会在窗口开头出现缺口，
    # 而这种缺口会占据窗口的很大一部分，超出正常的预热期。
    """Fail when a fold-specific temporal artifact does not cover a CV window.

    Coverage is measured on unique decision timestamps rather than entity keys.
    Temporal model fitting may legitimately skip individual symbols, whose
    missing values are imputed downstream, but a missing date range indicates
    that artifact fold IDs or windows do not match the canonical CV splits.

    A temporal model cannot emit a value before it has been fitted, so the start
    of a *training* window carries a burn-in prefix that no regeneration removes.
    A leading run of uncovered dates in a train window is therefore excused up to
    ``max_warmup_fraction`` of that window and coverage is measured on the
    remainder. Validation windows get no such allowance: every date a model is
    scored on must carry a temporal value. The excused prefix is bounded because
    a stale artifact whose fold IDs have shifted also presents as a leading gap,
    one that spans a large share of the window rather than a burn-in.
    """
    if not 0 < min_date_coverage <= 1:
        raise ValueError("min_date_coverage must be in (0, 1]")
    if not 0 <= max_warmup_fraction < 1:
        raise ValueError("max_warmup_fraction must be in [0, 1)")

    if isinstance(dataset, pl.DataFrame):
        dataset_dates = dataset.select(date_col).unique()[date_col].to_pandas()
    else:
        dataset_dates = dataset[date_col].drop_duplicates()
    temporal_pd = temporal_fold_index(temporal_by_fold, date_col).to_pandas()

    dataset_index = pd.DatetimeIndex(pd.to_datetime(dataset_dates, utc=True)).unique().sort_values()
    temporal_pd = temporal_pd.copy()
    temporal_pd[date_col] = pd.to_datetime(temporal_pd[date_col], utc=True)
    available_folds = set(temporal_pd["fold"].dropna().astype(int).unique())
    failures: list[str] = []

    for split in splits:
        fold_id = int(split["fold"])
        if fold_id not in available_folds:
            failures.append(f"fold {fold_id}: artifact fold is missing")
            continue

        fold_dates = pd.DatetimeIndex(
            temporal_pd.loc[temporal_pd["fold"] == fold_id, date_col].unique()
        )
        for window, start_key, end_key in (
            ("train", "train_start", "train_end"),
            ("validation", "val_start", "val_end"),
        ):
            start = pd.Timestamp(split[start_key])
            end = pd.Timestamp(split[end_key])
            start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
            end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
            expected = dataset_index[(dataset_index >= start) & (dataset_index <= end)]
            if len(expected) == 0:
                failures.append(f"fold {fold_id} {window}: dataset window is empty")
                continue
            present = expected.isin(fold_dates)
            warmup = 0
            if window == "train" and present.any() and not present[0]:
                leading = int(present.argmax())
                if leading <= max_warmup_fraction * len(expected):
                    warmup = leading
            scored = present[warmup:]
            covered = int(scored.sum())
            coverage = covered / len(scored)
            if coverage < min_date_coverage:
                excused = f", excusing a {warmup}-date warm-up prefix" if warmup else ""
                failures.append(
                    f"fold {fold_id} {window}: temporal date coverage "
                    f"{covered}/{len(scored)} ({coverage:.1%}){excused}"
                )

    if failures:
        detail = "; ".join(failures)
        raise ValueError(
            "Fold-specific temporal artifact is not aligned with the canonical CV splits: "
            f"{detail}. Regenerate the artifact with generate_cv_splits or migrate its fold IDs."
        )


def validate_temporal_split_geometry(
    requested_splits: list[dict[str, Any]],
    canonical_splits: list[dict[str, Any]],
    temporal_by_fold: pl.DataFrame | pd.DataFrame | None,
) -> None:
    # 中文说明
    # 要求请求使用与拟合时序特征时相同的折边界。
    """Require requests to use the fold geometry that fitted temporal features."""
    if temporal_by_fold is None:
        return
    fields = ("train_start", "train_end", "val_start", "val_end")
    canonical = {int(split["fold"]): split for split in canonical_splits}
    failures: list[str] = []
    for requested in requested_splits:
        fold = int(requested["fold"])
        fitted = canonical.get(fold)
        if fitted is None:
            failures.append(f"fold {fold} has no fitted temporal artifact geometry")
            continue
        mismatches = [
            field
            for field in fields
            if pd.Timestamp(requested[field]).tz_localize(None)
            != pd.Timestamp(fitted[field]).tz_localize(None)
        ]
        if mismatches:
            failures.append(f"fold {fold} differs in {mismatches}")
    if failures:
        raise ValueError(
            "Custom CV cannot reuse fold-specific temporal features fitted on different "
            f"boundaries: {'; '.join(failures)}. Use canonical folds or regenerate the "
            "temporal artifact for the requested geometry."
        )


def fold_temporal_frame(
    temporal_by_fold: Any,
    fold_id: int,
    *,
    temporal_keys: Sequence[str] | None = None,
    schema: Any = None,
) -> pl.DataFrame:
    # 中文说明
    # 无论产物以何种形式保存，都以 polars 数据框返回一折的时序特征行。
    #
    # 从时序特征产物中选取一折的逻辑过去分别写过四次：
    # 两次针对 pandas，两次针对 polars。多份筛选规则只能碰巧保持一致，
    # 因此现在统一在这里定义。读取多少产物数据也只由此处决定：
    # 传入 :class:`polars.LazyFrame` 时，按折筛选的条件会下推到扫描阶段，
    # 一次运行只需在内存中保留一折的数据行，无须保留所有折。
    #
    # 按 ``temporal_keys`` 去重，依照产物写入端的约定，每个键保留最后一行。
    # ``schema`` 给出结果将要连接的目标表结构，连接键会转换为与其匹配的类型。
    # 如果产物写入时使用了不同位宽的整数键，连接就匹配不到任何行，
    # 表现为缺失值，却不会报错。
    """The temporal feature rows of one fold, as polars, whatever form the artifact is held in.

    One definition, because selecting a fold out of the temporal artifact was written four
    separate times - twice against pandas and twice against polars - and copies of a selection
    rule agree only by luck. It is also the only place that decides how much of the artifact is
    read: given a :class:`polars.LazyFrame` the fold predicate reaches the scan, so a run holds
    one fold's rows rather than every fold's.

    ``temporal_keys`` deduplicates, keeping the last row per key as the artifact writer intends.
    ``schema`` is the frame the result will be joined to; the join keys are cast to match it,
    because an artifact written with a different integer width joins to nothing and reports
    itself as missing values rather than as an error.
    """
    if temporal_by_fold is None:
        raise ValueError("no temporal artifact to select a fold from")

    if isinstance(temporal_by_fold, pl.LazyFrame):
        frame = temporal_by_fold.filter(pl.col("fold") == fold_id).drop("fold").collect()
    elif isinstance(temporal_by_fold, pl.DataFrame):
        frame = temporal_by_fold.filter(pl.col("fold") == fold_id).drop("fold")
    else:  # pandas 分支，供仍以立即求值方式构建数据框的产物和测试使用
        frame = pl.from_pandas(
            temporal_by_fold[temporal_by_fold["fold"] == fold_id].drop(columns=["fold"])
        )

    if temporal_keys:
        frame = frame.unique(subset=list(temporal_keys), keep="last")
    if schema is not None:
        casts = {
            key: schema[key]
            for key in (temporal_keys or [])
            if key in frame.columns and key in schema and frame.schema[key] != schema[key]
        }
        if casts:
            frame = frame.cast(casts)
    return frame


def temporal_fold_index(temporal_by_fold: Any, date_col: str) -> pl.DataFrame:
    # 中文说明
    # 获取产物中所有不同的 ``(date, fold)`` 组合，无须读取特征列。
    #
    # 每项覆盖率检查都需要且只需要这些组合。对于惰性加载的产物，列投影会下推到
    # 扫描阶段，因此只需读取两列，无须读取整张表。
    """The distinct ``(date, fold)`` pairs an artifact carries, without reading its features.

    What every coverage check needs, and all it needs. Against a lazy artifact the projection
    reaches the scan, so this costs two columns rather than the whole table.
    """
    columns = [date_col, "fold"]
    if isinstance(temporal_by_fold, pl.LazyFrame):
        return temporal_by_fold.select(columns).unique().collect()
    if isinstance(temporal_by_fold, pl.DataFrame):
        return temporal_by_fold.select(columns).unique()
    return pl.from_pandas(temporal_by_fold[columns].drop_duplicates())


def replace_temporal_columns(
    dataset_pd: pd.DataFrame,
    mask: np.ndarray,
    temporal_by_fold: pd.DataFrame,
    temporal_keys: list[str],
    temporal_feature_names: list[str],
    fold_id: int,
) -> pd.DataFrame:
    # 中文说明
    # 用指定折的值替换数据集切片中的时序特征列。
    #
    # 返回掩码选中各行的副本，其中时序特征列已被覆盖。
    """Replace temporal feature columns in a dataset slice with fold-specific values.

    Returns a copy of the masked rows with temporal columns overwritten.
    """
    rows = dataset_pd.loc[mask].copy()
    fold_temp = fold_temporal_frame(
        temporal_by_fold, fold_id, temporal_keys=temporal_keys
    ).to_pandas()

    # 删除旧的时序特征列，合并当前折的时序特征列
    rows = rows.drop(columns=temporal_feature_names, errors="ignore")
    rows = rows.merge(fold_temp, on=temporal_keys, how="left")
    return rows


def prepare_cv_folds(
    dataset_pd: pd.DataFrame,
    splits: list[dict[str, Any]],
    feature_names: list[str],
    label_col: str,
    date_col: str,
    entity_col: str | None,
    temporal_by_fold: pd.DataFrame | None = None,
    temporal_keys: list[str] | None = None,
    temporal_feature_names: list[str] | None = None,
    train_sample_frac: float = 1.0,
    eval_label_col: str | None = None,
) -> list[dict[str, Any]]:
    # 中文说明
    # 通过缺失值填补和缩放，将数据预处理为各折的训练集和验证集。
    #
    # 对每个交叉验证划分，按日期范围筛选，删除标签为 NaN 的行，用中位数填补
    # 缺失的特征值，再进行标准化。返回由各折字典组成的列表，可直接用于
    # 模型拟合。
    #
    # 参数
    # ----------
    # dataset_pd : pd.DataFrame
    #     完整数据集（pandas），包含特征列、标签列、日期列和实体列。
    # splits : list[dict]
    #     滚动前推划分，包含 fold、train_start、train_end、val_start、val_end。
    # feature_names : list[str]
    #     特征列名。
    # label_col : str
    #     目标列名。
    # date_col : str
    #     日期或时间戳列名。
    # entity_col : str 或 None
    #     用于计算截面 IC 的实体列。单实体数据取 None。
    # temporal_by_fold : pd.DataFrame, 可选
    #     按折生成的时序特征，包含 'fold' 列。提供此参数时，
    #     每一折的时序特征列都会替换为该折专用的值
    #     （仅使用该折的训练数据拟合，不会引入前视偏差）。
    # temporal_keys : list[str], 可选
    #     时序特征的连接键（例如 ['timestamp', 'symbol']）。
    # temporal_feature_names : list[str], 可选
    #     每一折要替换的时序特征列名。
    #
    # 返回值
    # -------
    # list[dict]
    #     每个字典都包含以下键：fold、X_train、X_val、y_train、y_val、
    #     meta（验证集元数据 DataFrame）、dates、entities、n_train、n_val。
    """Preprocess data into train/val folds with imputation and scaling.

    For each CV split: filter by date range, drop NaN labels, impute missing
    features (median), and standardize. Returns a list of fold dicts ready for
    model fitting.

    Parameters
    ----------
    dataset_pd : pd.DataFrame
        Full dataset (pandas) with features, label, date, entity columns.
    splits : list[dict]
        Walk-forward splits with fold, train_start, train_end, val_start, val_end.
    feature_names : list[str]
        Feature column names.
    label_col : str
        Target column name.
    date_col : str
        Date/timestamp column name.
    entity_col : str or None
        Entity column for cross-sectional IC. None for single-entity data.
    temporal_by_fold : pd.DataFrame, optional
        Per-fold temporal features with a 'fold' column. When provided, each
        fold's temporal feature columns are replaced with fold-specific values
        (fit on that fold's training data only — no look-ahead).
    temporal_keys : list[str], optional
        Join keys for temporal features (e.g., ['timestamp', 'symbol']).
    temporal_feature_names : list[str], optional
        Temporal feature column names to replace per fold.

    Returns
    -------
    list[dict]
        Each dict has keys: fold, X_train, X_val, y_train, y_val,
        meta (val metadata DataFrame), dates, entities, n_train, n_val.
    """
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    has_fold_temporal = temporal_by_fold is not None and temporal_keys and temporal_feature_names

    dates_series = dataset_pd[date_col]
    folds = []

    for split in splits:
        fold_id = split["fold"]
        val_start = split.get("val_start", split.get("test_start"))
        val_end = split.get("val_end", split.get("test_end"))

        train_mask = (dates_series >= split["train_start"]) & (dates_series <= split["train_end"])
        val_mask = (dates_series >= val_start) & (dates_series <= val_end)

        if has_fold_temporal:
            assert temporal_by_fold is not None
            assert temporal_keys is not None
            assert temporal_feature_names is not None
            train_rows = replace_temporal_columns(
                dataset_pd,
                train_mask,
                temporal_by_fold,
                temporal_keys,
                temporal_feature_names,
                fold_id,
            )
            val_rows = replace_temporal_columns(
                dataset_pd,
                val_mask,
                temporal_by_fold,
                temporal_keys,
                temporal_feature_names,
                fold_id,
            )
            X_train = train_rows[feature_names].values
            y_train = train_rows[label_col].values
            X_val = val_rows[feature_names].values
            y_val = val_rows[label_col].values
            y_eval = val_rows[eval_label_col].values if eval_label_col else None
            del train_rows, val_rows
        else:
            X_train = dataset_pd.loc[train_mask, feature_names].values
            y_train = dataset_pd.loc[train_mask, label_col].values
            X_val = dataset_pd.loc[val_mask, feature_names].values
            y_val = dataset_pd.loc[val_mask, label_col].values
            y_eval = dataset_pd.loc[val_mask, eval_label_col].values if eval_label_col else None

        if len(X_train) == 0 or len(X_val) == 0:
            # 显示文字：第 `{fold_id}` 折：跳过（训练集或验证集为空，训练行数=`{len(X_train)}`，验证行数=`{len(X_val)}`）
            print(f"  Fold {fold_id}: SKIP (empty train={len(X_train)}, val={len(X_val)})")
            continue

        # 删除标签为 NaN 的行
        train_valid = ~np.isnan(y_train)
        val_valid = ~np.isnan(y_val)
        X_train, y_train = X_train[train_valid], y_train[train_valid]
        X_val, y_val = X_val[val_valid], y_val[val_valid]
        if y_eval is not None:
            y_eval = y_eval[val_valid]

        # 可选择对训练集抽样（验证集不抽样，样本外 IC 使用完整的验证切片）。
        # 保留滚动前推交叉验证的结构，只减少各折内的训练行数。
        # 随机种子由 fold_id 确定，以确保结果可复现。
        if 0.0 < train_sample_frac < 1.0 and len(X_train) > 0:
            n_keep = max(1, int(len(X_train) * train_sample_frac))
            rng = np.random.default_rng(RANDOM_SEED + fold_id)
            keep_idx = rng.choice(len(X_train), size=n_keep, replace=False)
            keep_idx.sort()
            X_train = X_train[keep_idx]
            y_train = y_train[keep_idx]

        # 预处理：中位数填补 + 标准化
        preprocessor = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        X_train_s = preprocessor.fit_transform(X_train)
        X_val_s = preprocessor.transform(X_val)
        X_train_s = np.nan_to_num(X_train_s, nan=0.0, posinf=0.0, neginf=0.0)
        X_val_s = np.nan_to_num(X_val_s, nan=0.0, posinf=0.0, neginf=0.0)

        val_meta = dataset_pd.loc[val_mask].iloc[val_valid.nonzero()[0]]

        folds.append(
            {
                "fold": fold_id,
                "X_train": X_train_s,
                "X_val": X_val_s,
                "y_train": y_train,
                "y_val": y_val,
                "y_eval": y_eval,
                "meta": val_meta,
                "dates": val_meta[date_col].values,
                "entities": val_meta[entity_col].values if entity_col else None,
                "n_train": len(X_train),
                "n_val": len(X_val),
                "preprocessor": preprocessor,
            }
        )

    return folds


def prepare_single_fold(
    dataset: pl.DataFrame | pd.DataFrame,
    split: dict[str, Any],
    feature_names: list[str],
    label_col: str,
    date_col: str,
    entity_col: str | None,
    temporal_by_fold: pd.DataFrame | None = None,
    temporal_keys: list[str] | None = None,
    temporal_feature_names: list[str] | None = None,
    *,
    train_sample_frac: float = 1.0,
    eval_label_col: str | None = None,
) -> dict[str, Any] | None:
    # 中文说明
    # 预处理单个交叉验证折：填补缺失值、缩放特征并返回数组。
    #
    # 逻辑与 ``prepare_cv_folds`` 相同，但每次只处理一次划分。
    # 对于大型数据集，如果一次性将所有折载入内存会超出可用内存，
    # 可使用此函数。
    #
    # 接受 Polars 或 pandas DataFrame。输入为 Polars 时，只将
    # 当前折的行转换为 NumPy 数组，从而避免创建整个数据集的
    # pandas 副本（us_equities_panel 的副本约占 5GB）。
    #
    # 参数
    # ----------
    # train_sample_frac : float，可选
    #     保留的训练行比例（1.0 = 全部）。其含义与
    #     ``folds.iter_raw_folds`` 相同：验证集始终不抽样，
    #     随机种子由 fold_id 确定，以保证结果可复现。
    #
    # 如果该折为空（训练集或验证集没有数据行），则返回 None。
    """Preprocess a single CV fold — impute, scale, return arrays.

    Same logic as ``prepare_cv_folds`` but for ONE split at a time.
    Use this for large datasets where materializing all folds at once
    would exceed available memory.

    Accepts either Polars or pandas DataFrames. When given Polars, only
    the fold's rows are converted to numpy — avoiding a full-dataset
    pandas copy (~5GB for us_equities_panel).

    Parameters
    ----------
    train_sample_frac : float, optional
        Fraction of training rows to keep (1.0 = all). Same semantics
        as ``folds.iter_raw_folds``: validation is
        never sampled, seed is tied to fold_id for reproducibility.

    Returns None if the fold is empty (no train or val rows).
    """
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    fold_id = split["fold"]
    val_start = split.get("val_start", split.get("test_start"))
    val_end = split.get("val_end", split.get("test_end"))

    _has_fold_temporal = temporal_by_fold is not None and temporal_keys and temporal_feature_names

    if isinstance(dataset, pl.DataFrame):
        # Polars 处理分支：直接将切片转换为 NumPy 数组，无需经过 pandas
        # 将字符串形式的划分边界转换为与该列一致的时间数据类型
        col_dtype = dataset.schema[date_col]
        _cast = pl.lit  # 默认：原样传递
        if col_dtype == pl.Date:
            import datetime

            def _cast(s):
                return pl.lit(datetime.date.fromisoformat(str(s)[:10]))
        elif col_dtype in (pl.Datetime, pl.Datetime("us"), pl.Datetime("ns"), pl.Datetime("ms")):
            import datetime

            def _cast(s, _dt=col_dtype):
                # 转换为与该列完全一致的数据类型，以保留时间分辨率和时区
                # （例如，加密资产的时间戳类型为 Datetime('ms', 'UTC')）
                try:
                    d = datetime.datetime.fromisoformat(str(s))
                except ValueError:
                    d = datetime.datetime.fromisoformat(f"{str(s)[:10]}T00:00:00")
                return pl.lit(d).cast(_dt)

        train_df = dataset.filter(
            (pl.col(date_col) >= _cast(split["train_start"]))
            & (pl.col(date_col) <= _cast(split["train_end"]))
        )
        val_df = dataset.filter(
            (pl.col(date_col) >= _cast(val_start)) & (pl.col(date_col) <= _cast(val_end))
        )

        if len(train_df) == 0 or len(val_df) == 0:
            # 显示文字：折 `{fold_id}`：跳过（训练集或验证集为空，训练行数=`{len(train_df)}`，验证行数=`{len(val_df)}`）
            print(f"  Fold {fold_id}: SKIP (empty train={len(train_df)}, val={len(val_df)})")
            return None

        # 如果有当前折专属的时序特征值，则用它们替换时序特征列
        if _has_fold_temporal:
            assert temporal_by_fold is not None
            assert temporal_keys is not None
            assert temporal_feature_names is not None
            fold_temp_pl = fold_temporal_frame(
                temporal_by_fold,
                fold_id,
                temporal_keys=temporal_keys,
                schema=train_df.schema,
            )

            for df_name in ("train_df", "val_df"):
                df = train_df if df_name == "train_df" else val_df
                df = df.drop(temporal_feature_names)
                df = df.join(fold_temp_pl, on=temporal_keys, how="left")
                if df_name == "train_df":
                    train_df = df
                else:
                    val_df = df

        # 删除标签为空的行
        train_df = train_df.filter(pl.col(label_col).is_not_null() & pl.col(label_col).is_not_nan())
        val_df = val_df.filter(pl.col(label_col).is_not_null() & pl.col(label_col).is_not_nan())

        X_train = train_df.select(feature_names).to_numpy()
        y_train = train_df[label_col].to_numpy()
        X_val = val_df.select(feature_names).to_numpy()
        y_val = val_df[label_col].to_numpy()
        y_eval = val_df[eval_label_col].to_numpy() if eval_label_col else None

        # 保留 ID 列作为验证集元数据（计算 IC 和汇总预测结果时需要）
        id_cols = [c for c in dataset.columns if c in ID_COLS]
        val_meta_pl = val_df.select(id_cols)
        dates = val_df[date_col].to_numpy()
        entities = val_df[entity_col].to_numpy() if entity_col else None

        del train_df, val_df
    else:
        # pandas 处理分支（供 prepare_cv_folds 的调用方使用）
        dates_series = dataset[date_col]
        train_mask = (dates_series >= split["train_start"]) & (dates_series <= split["train_end"])
        val_mask = (dates_series >= val_start) & (dates_series <= val_end)

        if _has_fold_temporal:
            assert temporal_by_fold is not None
            assert temporal_keys is not None
            assert temporal_feature_names is not None
            train_rows = replace_temporal_columns(
                dataset,
                train_mask,
                temporal_by_fold,
                temporal_keys,
                temporal_feature_names,
                fold_id,
            )
            val_rows = replace_temporal_columns(
                dataset,
                val_mask,
                temporal_by_fold,
                temporal_keys,
                temporal_feature_names,
                fold_id,
            )
            X_train = train_rows[feature_names].values
            y_train = train_rows[label_col].values
            X_val = val_rows[feature_names].values
            y_val = val_rows[label_col].values
            y_eval = val_rows[eval_label_col].values if eval_label_col else None
        else:
            X_train = dataset.loc[train_mask, feature_names].values
            y_train = dataset.loc[train_mask, label_col].values
            X_val = dataset.loc[val_mask, feature_names].values
            y_val = dataset.loc[val_mask, label_col].values
            y_eval = dataset.loc[val_mask, eval_label_col].values if eval_label_col else None

        if len(X_train) == 0 or len(X_val) == 0:
            print(f"  Fold {fold_id}: SKIP (empty train={len(X_train)}, val={len(X_val)})")
            return None

        train_valid = ~np.isnan(y_train)
        val_valid = ~np.isnan(y_val)
        X_train, y_train = X_train[train_valid], y_train[train_valid]
        X_val, y_val = X_val[val_valid], y_val[val_valid]
        if y_eval is not None:
            y_eval = y_eval[val_valid]

        if _has_fold_temporal:
            val_meta_pd = val_rows.iloc[val_valid.nonzero()[0]]
        else:
            val_meta_pd = dataset.loc[val_mask].iloc[val_valid.nonzero()[0]]
        dates = val_meta_pd[date_col].values
        entities = val_meta_pd[entity_col].values if entity_col else None
        val_meta_pl = None  # 下文将使用 val_meta_pd

    # 可选择对训练集抽样（验证集始终不抽样，样本外 IC 使用完整的验证切片）。
    # 随机种子由 fold_id 确定，以保证结果可复现。
    if 0.0 < train_sample_frac < 1.0 and len(X_train) > 0:
        n_keep = max(1, int(len(X_train) * train_sample_frac))
        rng = np.random.default_rng(RANDOM_SEED + fold_id)
        keep_idx = rng.choice(len(X_train), size=n_keep, replace=False)
        keep_idx.sort()
        X_train = X_train[keep_idx]
        y_train = y_train[keep_idx]

    # 预处理：用中位数填补缺失值，再做标准化
    preprocessor = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    X_train_s = preprocessor.fit_transform(X_train)
    X_val_s = preprocessor.transform(X_val)
    X_train_s = np.nan_to_num(X_train_s, nan=0.0, posinf=0.0, neginf=0.0)
    X_val_s = np.nan_to_num(X_val_s, nan=0.0, posinf=0.0, neginf=0.0)

    n_train, n_val = len(X_train), len(X_val)
    del X_train, X_val  # 释放未经缩放的数组

    return {
        "fold": fold_id,
        "X_train": X_train_s,
        "X_val": X_val_s,
        "y_train": y_train,
        "y_val": y_val,
        "y_eval": y_eval,
        "meta_pl": val_meta_pl,  # Polars DataFrame（输入为 Polars 时）
        "meta": val_meta_pd if val_meta_pl is None else None,  # pandas（输入为 pandas 时）
        "dates": dates,
        "entities": entities,
        "n_train": n_train,
        "n_val": n_val,
        "preprocessor": preprocessor,
    }


# ---------------------------------------------------------------------------
# IC 计算
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 分类指标
# ---------------------------------------------------------------------------


def compute_classification_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    class_values: list,
) -> dict[str, float]:
    # 中文说明
    # 根据预测结果计算分类指标。
    #
    # 支持二分类标签和有序多分类标签。``y_score``
    # 数组存放按类别概率加权得到的类别期望值（``proba @ class_values``），
    # 本项目以这种形式存储分类预测结果。
    #
    # 对于类别值为 {0, 1} 的二分类：y_score 就是 p(class=1)。
    # 对于采用其他类别值的二分类：y_score 由概率经线性变换得到。
    # 对于有序多分类：y_score 是加权排序得分。
    #
    # 参数
    # ----------
    # y_true : np.ndarray
    #     真实类别标签（与 ``class_values`` 对应的整数值）。
    # y_score : np.ndarray
    #     预测得分（按类别概率加权得到的类别期望值）。
    # class_values : list
    #     排序后的不重复类别值（例如 [0, 1] 或 [-1, 0, 1]）。
    #
    # 返回值
    # -------
    # dict[str, float]
    #     指标名称 → 指标值。字典的键取决于任务是二分类还是多分类。
    """Compute classification metrics from predictions.

    Handles both binary and multiclass ordinal labels. The ``y_score``
    array is the expected value of class probabilities (``proba @ class_values``),
    which is how classification predictions are stored in this project.

    For binary {0, 1}: y_score IS p(class=1).
    For binary with other values: y_score is linearly transformed from probabilities.
    For multiclass ordinal: y_score is a weighted ranking score.

    Parameters
    ----------
    y_true : np.ndarray
        True class labels (integer values matching ``class_values``).
    y_score : np.ndarray
        Predicted scores (expected value of class probabilities).
    class_values : list
        Sorted unique class values (e.g. [0, 1] or [-1, 0, 1]).

    Returns
    -------
    dict[str, float]
        Metric name → value. Keys depend on binary vs multiclass.
    """
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        brier_score_loss,
        log_loss,
        roc_auc_score,
    )

    valid = np.isfinite(y_score) & np.isfinite(y_true)
    if valid.sum() < 10:
        return {}

    yt = y_true[valid]
    ys = y_score[valid]
    cv = sorted(class_values)
    n_classes = len(cv)

    metrics: dict[str, float] = {}

    if n_classes == 2:
        # 二分类
        # 将期望值换算回 p(positive_class)
        c0, c1 = cv[0], cv[1]
        # expected_value = p * c1 + (1 - p) * c0  =>  p = (ev - c0) / (c1 - c0)
        span = c1 - c0
        if span > 0:
            p1 = (ys - c0) / span
        else:
            return {}

        p1 = np.clip(p1, 1e-15, 1 - 1e-15)
        y_binary = (yt == c1).astype(int)
        y_pred_class = (p1 >= 0.5).astype(int)

        metrics["auc_roc"] = float(roc_auc_score(y_binary, p1))
        metrics["log_loss"] = float(log_loss(y_binary, p1))
        metrics["brier_score"] = float(brier_score_loss(y_binary, p1))
        metrics["accuracy"] = float(accuracy_score(y_binary, y_pred_class))
        metrics["balanced_accuracy"] = float(balanced_accuracy_score(y_binary, y_pred_class))

        # AUC-PR（平均精确率）：由于导入可能失败，因此单独导入
        try:
            from sklearn.metrics import average_precision_score

            metrics["auc_pr"] = float(average_precision_score(y_binary, p1))
        except Exception as exc:
            warnings.warn(f"AUC-PR computation failed: {exc}", stacklevel=2)

    else:
        # 有序多分类：将预测得分归入类别值最接近的类别
        y_pred_class_vals = np.array([cv[np.argmin(np.abs(np.array(cv) - s))] for s in ys])
        y_pred_class = y_pred_class_vals
        metrics["accuracy"] = float(accuracy_score(yt, y_pred_class))
        metrics["balanced_accuracy"] = float(balanced_accuracy_score(yt, y_pred_class))

        # 针对每个二分类划分，用排序得分计算 AUC
        # 对于有序类别 {-1,0,1}：将期望值用作排序得分
        # 按该得分确定次序，计算一对其余的 AUC
        for c in cv:
            y_bin = (yt == c).astype(int)
            if y_bin.sum() > 0 and y_bin.sum() < len(y_bin):
                # 得分越高 → 越可能属于等级较高的类别
                score = ys if c == max(cv) else -ys if c == min(cv) else np.abs(ys)
                auc = float(roc_auc_score(y_bin, score))
                metrics[f"auc_class_{c}"] = auc

    return metrics


def cross_sectional_ic_mean(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dates: np.ndarray,
    entities: np.ndarray,
    *,
    min_obs: int = 10,
) -> float:
    # 中文说明
    # 在横截面 Spearman IC 有定义的日期上计算其均值。
    #
    # 该库根据两个 Polars 数据框计算逐日 IC 序列。模型评估时，
    # 传入的是四个已对齐的 NumPy 数组，这正是 scikit-learn 或 Optuna
    # 的目标函数在折内拿到的数据，因此这里要将数组转换为库所需的格式。
    # 本函数只做这项转换，相关系数本身由
    # `ml4t.diagnostic` 计算。
    #
    # 如果某一天有价格数据的实体少于 `min_obs` 个，
    # 或当天的预测值全部相同，或收益率全部相同，则该日的系数无定义。
    # 库会将这些系数记为 null。`is_finite` 过滤器提供额外保障，
    # 以防环境解析到低于最低要求 0.1.2 的 ml4t-diagnostic 版本：
    # 旧版本返回 NaN，会导致均值也变为 NaN（#493）。
    #
    # 如果所有日期的系数都无定义，则返回 NaN。这如实回答了“平均 IC 是多少”
    # 这个问题，而 0.0 会被理解为“已经测量，结果为零”。
    """Mean cross-sectional Spearman IC over the dates where it is defined.

    The library computes the per-date series from two polars frames. Model
    evaluation reaches it holding four aligned numpy arrays instead - what a
    scikit-learn or Optuna objective has in hand inside a fold - so this adapts
    the one to the other. It is the only thing this function does: the
    correlation itself is `ml4t.diagnostic`'s.

    A date carries no coefficient when fewer than `min_obs` entities are priced,
    or when every prediction or every return ties. The library reports those as
    null; the `is_finite` filter is belt-and-braces against an environment
    resolving an ml4t-diagnostic older than the 0.1.2 floor, which returned NaN
    and would poison the mean (#493).

    Returns NaN when no date has a defined coefficient - a real answer to "what
    was the average IC", unlike 0.0, which reads as "measured, and it was zero".
    """
    # 在函数内导入：`ml4t.diagnostic` 会通过间接依赖加载 scikit-learn 的 OpenMP 运行时，
    # 而导入本模块的笔记本中，有些必须先加载梯度提升库。
    # 见 .github/scripts/check_openmp_import_order.py。
    from ml4t.diagnostic.metrics import cross_sectional_ic_series

    ic_per_date = cross_sectional_ic_series(
        pl.DataFrame({"timestamp": dates, "symbol": entities, "prediction": y_pred}),
        pl.DataFrame({"timestamp": dates, "symbol": entities, "forward_return": y_true}),
        pred_col="prediction",
        ret_col="forward_return",
        date_col="timestamp",
        entity_col="symbol",
        method="spearman",
        min_obs=min_obs,
    )
    defined = ic_per_date.drop_nulls("ic").filter(pl.col("ic").is_finite())
    return float(defined["ic"].mean()) if defined.height else float("nan")


# 已弃用的私有别名。有三十个笔记本单元格导入了这些带前导下划线的名称。
# 正是这个下划线让它们看起来像私有名称。实际上，每个名称都是跨模块接口，
# 现在均已公开。在各个笔记本改用公开名称并重新执行之前，这些别名可让原有调用继续工作。
# 待最后一个笔记本完成迁移，就会移除这些别名。
_replace_temporal_columns = replace_temporal_columns
