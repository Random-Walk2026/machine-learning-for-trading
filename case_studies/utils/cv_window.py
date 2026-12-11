# 中文说明
# 按 (cs, label, split) 定义回测切片的标准窗口。
#
# 回测的日收益率 Parquet 文件应覆盖哪些日期，
# 以此处的定义为唯一依据。
#
# 验证窗口 = 各交叉验证折的 val_starts/val_ends 所界定区间的并集 → (最早开始日期, 最晚结束日期)。
# 留出集窗口    = setup.yaml.evaluation.{holdout_start, holdout_end}。
#
# 对于同一 (cs, label, split)，所有策略都使用同一窗口。切片操作具有幂等性——
# 对已切片的 Parquet 文件再次运行 ``run_backtest``，结果不会改变。
"""Canonical (cs, label, split) windows for backtest slicing.

Single source of truth for the date range a backtest's daily-returns parquet
should cover.

Validation window = union of CV fold val_starts/val_ends → (min start, max end).
Holdout window    = setup.yaml.evaluation.{holdout_start, holdout_end}.

Same window for every strategy on the same (cs, label, split). Idempotent —
re-running ``run_backtest`` on a sliced parquet is a no-op.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from datetime import date, datetime, time
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, cast

import pandas as pd
import yaml

from utils.paths import get_case_study_dir

Split = Literal["validation", "holdout"]

_LEGACY_TEMPORAL_FOLD_ROUTES = {
    "cme_futures": ("primary_label", False),
    "crypto_perps_funding": ("primary_label", True),
    "etfs": ("primary_label", True),
    "fx_pairs": ("primary_label", False),
    "nasdaq100_microstructure": ("primary_label", True),
    "sp500_equity_option_analytics": ("primary_label", True),
    "sp500_options": ("financial", False),
    "us_equities_panel": ("primary_label", True),
}
_TEMPORAL_FOLD_FIELDS = ("fold", "train_start", "train_end", "val_start", "val_end")


def _to_date(x) -> date:
    if isinstance(x, date) and not isinstance(x, datetime):
        return x
    if isinstance(x, datetime):
        return x.date()
    return datetime.fromisoformat(str(x)[:19]).date()


class IntradayFoldBoundaryError(ValueError):
    # 中文说明
    # 折边界包含日内时刻，因此无法用日历日期完整表示。
    #
    # 这是 `ValueError` 的子类，因此已有代码在调用
    # :func:`modeling_fold_boundaries` 时捕获 `ValueError` 的行为不变。调用方可借此
    # 将这种情况与同一调用路径抛出的另一种 `ValueError` 区分开来：`_derive_modeling_splits`
    # 会拒绝已有 Parquet 文件却未声明缓冲区的标签。这属于配置错误，
    # 调用方不得忽略。
    """A fold boundary carries a time of day, so it has no daily calendar date.

    A `ValueError` subclass, so anything already catching `ValueError` around
    :func:`modeling_fold_boundaries` is unchanged. It exists so a caller can tell this
    apart from the other `ValueError` that path raises: `_derive_modeling_splits`
    refuses a label that has a parquet but no declared buffer, and that one is
    misconfiguration a caller must not swallow.
    """


def fold_boundary_date(boundary: Any) -> date:
    # 中文说明
    # 将单个折边界表示为日频区间使用的日历日期。
    #
    # :func:`generate_cv_splits` 使用 pandas 的 ``DatetimeIndex`` 为标签时间轴建立索引，因此
    # 无论标签 Parquet 文件存储的数据类型是什么，它返回的每个边界，以及 :func:`modeling_fold_boundaries`
    # 原样传递的每个边界，都是 ``Timestamp``。对这样的边界调用 ``str()``，得到的文本形如
    # ``2020-01-06 00:00:00``，没有日期解析器接受这种格式。因此，如果使用方以文本形式传递
    # 边界，再据此重建筛选条件，就会报错，无法获得数据行。在这里统一转换一次，
    # 即可确保区间边界能与待筛选的日期列比较。
    #
    # 如果边界包含非零日内时刻，函数会拒绝该边界，不会将其截断。调用
    # :func:`modeling_fold_boundaries` 的案例研究使用日频日历，因此其区间无法表示
    # 日内时刻。日内数据产物使用 :func:`temporal_artifact_fold_boundaries`，该函数会保留
    # 生成方所用的边界时间精度。
    """One fold boundary as the calendar date a daily span is written in.

    :func:`generate_cv_splits` indexes the label timeline with a pandas ``DatetimeIndex``, so
    every boundary it returns - and therefore every boundary :func:`modeling_fold_boundaries`
    passes through - is a ``Timestamp`` whatever dtype the label parquet stored. ``str()`` on one
    reads ``2020-01-06 00:00:00``, which no date parser accepts, so a consumer that carries the
    boundary as text and rebuilds a filter from it gets an error instead of rows. Converting once,
    here, is what keeps a span comparable to the date column it filters.

    A boundary with a clock reading is refused rather than truncated. The case studies that call
    :func:`modeling_fold_boundaries` use daily calendars, so their spans cannot represent a time
    of day. Intraday artifacts use :func:`temporal_artifact_fold_boundaries`, which preserves the
    producer's boundary resolution.
    """
    if isinstance(boundary, datetime):
        clock = boundary.time()
    elif isinstance(boundary, date):
        clock = time.min
    else:
        clock = datetime.fromisoformat(str(boundary)).time()
    if clock != time.min:
        raise IntradayFoldBoundaryError(
            f"fold boundary {boundary!r} carries a time of day; the spans that read it are "
            "daily, so truncating it would move the fold"
        )
    return _to_date(boundary)


@lru_cache(maxsize=32)
def _load_setup_yaml(case_study: str) -> dict | None:
    # 中文说明
    # 解析 ``case_studies/<cs>/config/setup.yaml`` 并缓存结果。
    #
    # ``_fold_splits`` 和 ``_holdout_window`` 都会调用本函数，
    # ``generate_cv_splits → load_evaluation_config`` 也会间接调用它。
    # 文件虽小，但重复解析 O(K_labels × N_runs) 次
    # 会浪费计算资源。文件不存在时返回 ``None``。
    """Cached parse of ``case_studies/<cs>/config/setup.yaml``.

    Called from both ``_fold_splits`` and ``_holdout_window`` (and
    transitively from ``generate_cv_splits → load_evaluation_config``);
    the file is small but the parse repeated O(K_labels × N_runs) times
    is wasted work. Returns ``None`` when the file is absent.
    """
    setup_path = get_case_study_dir(case_study) / "config" / "setup.yaml"
    if not setup_path.exists():
        return None
    return yaml.safe_load(setup_path.read_text())


def _derive_modeling_splits(case_study: str, label: str) -> list[dict] | None:
    # 中文说明
    # 根据标签时间轴推导完整的标准建模折。
    #
    # 如果标签产物本身缺失，就无法推导任何折，此时返回 ``None``。
    # 如果标签*确实*有 Parquet 文件，却缺少 ``label_buffer``，
    # 则属于配置错误，会抛出 ``ValueError``，并给出与
    # :func:`utils.modeling.load_modeling_dataset` 相同的修正提示（明确报错的约定：
    # 配置发生偏移时必须报错，不能让下游悄然退回到
    # 根据预测数据的最小和最大时间确定边界的做法）。
    #
    # 推导各折时仅读取标签 Parquet 文件的时间列。
    # ``generate_cv_splits`` 会考虑日历，并且只使用去重后的
    # 时间戳（见其文档字符串）。函数会检查列结构，优先选用
    # ``timestamp``，否则使用 ``date``（与 ``load_us_equities`` /
    # ``load_sp500_daily_bars`` 的做法一致）。无需对特征、标签和时序数据
    # 执行完整的连接操作。
    """Derive complete canonical modeling folds from the label timeline.

    Returns ``None`` when the label artifact itself is missing (no folds derivable).
    Misconfiguration - missing ``label_buffer`` for a label that *does*
    have a parquet - raises ``ValueError`` with the same actionable hint
    as :func:`utils.modeling.load_modeling_dataset` (loud-fail contract:
    config drift must surface as an error, not silently degrade to a
    predictions-min/max fallback downstream).

    Reads only the label parquet's time column to derive folds.
    ``generate_cv_splits`` is calendar-aware and uses only unique
    timestamps (see its docstring). Schema is introspected to pick
    ``timestamp`` else ``date`` (matching ``load_us_equities`` /
    ``load_sp500_daily_bars``); the full feature/label/temporal join
    is not needed.
    """
    import logging

    import polars as pl

    from utils.artifact_specs import (
        load_label_spec,
        resolve_label_buffer,
        resolve_label_buffer_unit,
        resolve_label_horizon,
        resolve_storage_path,
    )
    from utils.cv_splits import generate_cv_splits

    logger = logging.getLogger(__name__)

    try:
        label_spec = load_label_spec(case_study, label)
        label_path = resolve_storage_path(case_study, label_spec, f"labels/{label}.parquet")
    except (KeyError, FileNotFoundError) as e:
        logger.debug("_fold_splits(%s, %s): no folds (%s)", case_study, label, e)
        return None

    if not label_path.exists():
        logger.debug(
            "_fold_splits(%s, %s): label parquet missing at %s",
            case_study,
            label,
            label_path,
        )
        return None

    setup = _load_setup_yaml(case_study)
    label_buffer = resolve_label_buffer(case_study, label, setup)
    if not label_buffer:
        raise ValueError(
            f"No explicit label buffer found for '{label}' in "
            f"case_studies/{case_study}/config/setup.yaml. "
            f"Add buffer to labels.buffer (primary) or labels.variant_buffers (variants)."
        )

    schema_names = pl.scan_parquet(label_path).collect_schema().names()
    if "timestamp" in schema_names:
        date_col = "timestamp"
    elif "date" in schema_names:
        date_col = "date"
    else:
        raise ValueError(
            f"Label parquet for '{label}' in case_study '{case_study}' "
            f"({label_path}) has neither 'timestamp' nor 'date' column. "
            f"Found: {schema_names}. Canonical schema requires 'timestamp'."
        )

    ts_df = cast(
        pl.DataFrame,
        pl.scan_parquet(label_path).select(date_col).unique().sort(date_col).collect(),
    )
    splits = generate_cv_splits(
        ts_df,
        case_study_id=case_study,
        label_buffer=label_buffer,
        outcome_horizon=resolve_label_horizon(case_study, label, setup),
        date_col=date_col,
        # 声明的边界必须与拟合时使用的边界按相同方式推导，否则
        # `utils/modeling.py` 与此解析函数对缓冲区计数单位的理解就会不同，
        # 登记表中记录的折也就不是任何模型实际用于拟合的折。
        buffer_unit=resolve_label_buffer_unit(case_study, label, setup),
    )
    return splits or None


@lru_cache(maxsize=128)
def _fold_splits(case_study: str, label: str) -> tuple[tuple[int, date, date], ...] | None:
    # 中文说明
    # 以 ``((fold_id, val_start, val_end), ...)`` 的形式返回所有交叉验证折。
    """All CV folds as ``((fold_id, val_start, val_end), ...)``."""
    splits = _derive_modeling_splits(case_study, label)
    if splits is None:
        return None
    return tuple(
        (int(split["fold"]), _to_date(split["val_start"]), _to_date(split["val_end"]))
        for split in splits
    )


def modeling_fold_boundaries(case_study: str, label: str) -> list[dict] | None:
    # 中文说明
    # 向特征生成方返回完整的训练和验证区间边界。
    """Return complete train and validation boundaries for feature producers."""
    splits = _derive_modeling_splits(case_study, label)
    if splits is None:
        return None
    return [
        {
            "fold": int(split["fold"]),
            "train_start": fold_boundary_date(split["train_start"]),
            "train_end": fold_boundary_date(split["train_end"]),
            "val_start": fold_boundary_date(split["val_start"]),
            "val_end": fold_boundary_date(split["val_end"]),
        }
        for split in splits
    ]


def validated_temporal_folds(raw_folds: Any, *, source: str) -> list[dict[str, Any]]:
    # 中文说明
    # 返回声明的折划分；如果声明无效，则报错并指出其来源。
    #
    # 此函数对外公开，以便生成方在写入前按使用方读回声明时采用的同一规则
    # 进行校验（:func:`write_model_based`）。如果折划分中的错误只能在读取时发现，
    # 那么直到数小时后运行笔记本才会报错，而届时机器上已没有
    # 生成该划分的数据帧。
    """The declared fold geometry, or a refusal naming where the bad declaration came from.

    Public because the producer validates the declaration it is about to write with the same
    rule the consumer reads it back under (:func:`write_model_based`). A geometry that only
    fails on the read side fails in a notebook hours later, on a machine that no longer has
    the frame that produced it.
    """
    if not isinstance(raw_folds, list) or not raw_folds:
        raise ValueError(f"{source} has no temporal fold geometry")
    folds: list[dict[str, Any]] = []
    for raw in raw_folds:
        if not isinstance(raw, dict) or any(field not in raw for field in _TEMPORAL_FOLD_FIELDS):
            raise ValueError(f"{source} has invalid temporal fold geometry")
        folds.append(
            {
                field: int(raw[field]) if field == "fold" else raw[field]
                for field in _TEMPORAL_FOLD_FIELDS
            }
        )
    if len({fold["fold"] for fold in folds}) != len(folds):
        raise ValueError(f"{source} has duplicate temporal fold ids")
    return folds


def temporal_artifact_fold_boundaries(
    case_study: str,
    primary_label: str,
    artifact_path: str | Path,
) -> list[dict[str, Any]]:
    # 中文说明
    # 加载生成方记录的折元数据，或按阶段 04 已固定的生成流程重建各折。
    """Load producer fold metadata or mirror the locked Stage 04 producer route."""
    from case_studies.utils.artifact_digest import sidecar_path
    from utils.artifact_specs import (
        load_feature_spec,
        load_label_spec,
        resolve_label_buffer,
        resolve_label_buffer_unit,
        resolve_label_horizon,
    )
    from utils.cv_splits import generate_cv_splits

    artifact_path = Path(artifact_path)
    metadata_path = sidecar_path(artifact_path)
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text())
        if "fold_geometry" in metadata:
            return validated_temporal_folds(
                metadata["fold_geometry"],
                source=str(metadata_path),
            )

    route = _LEGACY_TEMPORAL_FOLD_ROUTES.get(case_study)
    if route is None:
        raise ValueError(
            f"no verified legacy temporal-fold resolver exists for case study {case_study!r}"
        )
    timeline_source, include_outcome_horizon = route
    setup = _load_setup_yaml(case_study) or {}
    label_buffer = resolve_label_buffer(case_study, primary_label, setup)
    if not label_buffer:
        raise ValueError(f"no label buffer configured for primary label {primary_label!r}")

    if timeline_source == "financial":
        timeline_spec = load_feature_spec(case_study, "financial")
        fallback = "features/financial.parquet"
    else:
        timeline_spec = load_label_spec(case_study, primary_label)
        fallback = f"labels/{primary_label}.parquet"
    relative_path = str((timeline_spec or {}).get("storage", {}).get("path", fallback))
    timeline_path = artifact_path.parent.parent / relative_path
    if not timeline_path.is_file():
        raise FileNotFoundError(timeline_path)

    import polars as pl

    schema = pl.scan_parquet(timeline_path).collect_schema()
    date_col = "timestamp" if "timestamp" in schema else "date"
    timeline = cast(
        pl.DataFrame,
        pl.scan_parquet(timeline_path).select(date_col).unique().collect(),
    )
    split_kwargs: dict[str, Any] = {
        "case_study_id": case_study,
        "label_buffer": label_buffer,
        "date_col": date_col,
        "buffer_unit": resolve_label_buffer_unit(case_study, primary_label, setup),
    }
    if include_outcome_horizon:
        split_kwargs["outcome_horizon"] = resolve_label_horizon(case_study, primary_label, setup)
    folds = generate_cv_splits(timeline, **split_kwargs)
    return validated_temporal_folds(
        folds,
        source=f"legacy Stage 04 route for {case_study}",
    )


def configured_labels(case_study: str) -> list[str]:
    # 中文说明
    # 返回案例研究配置的全部标签，主标签排在首位。
    """Every label the case study configures, primary first."""
    setup = _load_setup_yaml(case_study) or {}
    labels = setup.get("labels", {}) or {}
    primary = labels.get("primary")
    variants = list(labels.get("variants", []) or [])
    return ([primary] if primary else []) + [v for v in variants if v != primary]


def assert_variant_folds_are_out_of_sample(
    case_study: str,
    primary_label: str,
    *,
    variants: Sequence[str] | None = None,
) -> list[dict]:
    # 中文说明
    # 每个变体标签的折 F 都必须在主标签的折 F 结束训练后才开始验证。
    #
    # 阶段 04 的每个产物只包含一套按主标签的区间划分生成的折，
    # 用变体标签训练的模型按 ``fold`` 标识符读取该产物。因此，
    # 模型为折 F 读取的值使用了截至**主标签**的
    # ``train_end`` 的数据进行拟合。变体自身的验证窗口必须在此之后开始，否则
    # 评估模型时就会用到特征拟合时已经见过的交易时段：
    #
    #     variant.val_start > primary.train_end,  对每个已配置变体的每一折均须成立
    #
    # 此前没有机制检查这一条件。2026-08-09 对阶段 04 的八个案例研究进行检查，
    # 共涉及 20 个变体标签，未发现一例违规，因此目前没有产物发生数据泄漏。
    # 此前缺少的是能在标签缓冲区发生变化时察觉问题的检查机制。在设有相关断言的
    # 两个笔记本中，只有 sp500_equity_option_analytics 检验了这一性质。fx_pairs 比较的是
    # 训练开始到验证结束的整体区间
    # （``variant.train_start >= primary.train_start and variant.val_end <= primary.val_end``），
    # 完全没有读取 ``val_start``，因此存在数据泄漏的折划分也能通过检查。
    #
    # **只比较时间戳，绝不只比较日期。** 如果按日期比较，
    # nasdaq100_microstructure 中的一折看似违规，因为比较的两端分别是 2020-12-29 和
    # 2020-12-29。实际使用的是分钟线，拟合在 15:22 结束，而变体的
    # 验证在 15:38 才开始。
    #
    # 每个 (label, fold) 返回一行，列出训练结束到验证开始之间的时间差，方便笔记本展示
    # 刚刚用断言检查的内容。没有标签 Parquet 文件的变体会被跳过，
    # 生成方也是这样处理的。
    """Every variant label's fold F must validate after the primary's fold F stops training.

    A stage-04 artifact carries one fold set, built on the primary label's geometry,
    and a model trained on a variant label reads that artifact by ``fold`` id. So the
    values it reads for fold F were fit on data through the **primary** label's
    ``train_end``. The variant's own validation window has to start after that, or the
    model is scored on sessions the features already saw:

        variant.val_start > primary.train_end,  per fold, per configured variant

    Nothing checked this. Measured across the eight stage-04 case studies on
    2026-08-09, 20 variant labels, zero violations, so no artifact leaks today; what
    was missing is anything that would notice if a label's buffer changed. Of the
    two notebooks that assert something, only sp500_equity_option_analytics tests
    this property; fx_pairs compares the outer span
    (``variant.train_start >= primary.train_start and variant.val_end <= primary.val_end``),
    which never reads ``val_start`` and would pass on a geometry that leaks.

    **Compares timestamps, never dates.** At date granularity
    a nasdaq100_microstructure fold reads as a violation, 2020-12-29 against
    2020-12-29; the bars are minutes, the fit closes at 15:22 and the variant's
    validation opens at 15:38.

    Returns one row per (label, fold) with the gap, so a notebook can display what it
    just asserted. A variant with no label parquet is skipped, which is what the
    producers do with it too.
    """
    primary = _derive_modeling_splits(case_study, primary_label)
    if primary is None:
        raise ValueError(
            f"No folds derivable for the primary label '{primary_label}' of "
            f"'{case_study}', so no variant geometry can be checked against it."
        )
    by_fold = {int(s["fold"]): s for s in primary}

    if variants is None:
        variants = [x for x in configured_labels(case_study) if x != primary_label]

    rows: list[dict] = []
    violations: list[str] = []
    for label in variants:
        splits = _derive_modeling_splits(case_study, label)
        if splits is None:
            continue
        for split in splits:
            fold = int(split["fold"])
            if fold not in by_fold:
                violations.append(f"{label} fold {fold} has no counterpart in {primary_label}")
                continue
            fit_end = pd.Timestamp(by_fold[fold]["train_end"])
            val_start = pd.Timestamp(split["val_start"])
            rows.append(
                {
                    "label": label,
                    "fold": fold,
                    f"{primary_label} train_end": fit_end,
                    "val_start": val_start,
                    "gap": val_start - fit_end,
                }
            )
            if val_start <= fit_end:
                violations.append(
                    f"{label} fold {fold}: validation opens {val_start}, and the features "
                    f"for that fold were fit through {fit_end}"
                )

    if violations:
        raise AssertionError(
            "the artifact's per-fold estimation windows reach into a variant label's "
            "validation span, so a model reading fold F by id is scored on sessions its "
            "features already saw: " + "; ".join(violations)
        )
    return rows


def _validation_window_for_label(case_study: str, label: str) -> tuple[date, date] | None:
    # 中文说明
    # 由交叉验证各折确定的验证窗口：min(val_start) → max(val_end)。
    """Validation window from CV folds: min(val_start) → max(val_end)."""
    splits = _fold_splits(case_study, label)
    if splits is None:
        return None
    starts = [s[1] for s in splits]
    ends = [s[2] for s in splits]
    return min(starts), max(ends)


def fold_boundaries(case_study: str, label: str) -> list[dict] | None:
    # 中文说明
    # 获取各折边界的公共接口，返回 ``[{fold, val_start, val_end}, ...]``。
    #
    # 当 daily_returns 仅包含验证期数据时，应使用本函数，不要调用 ``generate_cv_splits(daily_returns, ...)``。
    # 如果案例研究的交叉验证配置要求
    # train_size 大于验证窗口（例如验证期为 8 年，而 ``train_size=10Y``），
    # 后一种调用就会失败。本函数与辅助函数 canonical_window 使用相同的数据源，
    # 因此各折的标识符保持稳定。
    """Public accessor for fold boundaries: ``[{fold, val_start, val_end}, ...]``.

    Use this instead of calling ``generate_cv_splits(daily_returns, ...)`` when
    daily_returns is val-only — that path fails for case studies whose CV config
    requires a train_size larger than the val window (e.g., ``train_size=10Y``
    on an 8-year validation period). Same source as the canonical_window
    helper, so fold IDs are stable.
    """
    splits = _fold_splits(case_study, label)
    if splits is None:
        return None
    return [{"fold": fold, "val_start": vs, "val_end": ve} for fold, vs, ve in splits]


@lru_cache(maxsize=32)
def _holdout_window(case_study: str) -> tuple[date, date] | None:
    setup = _load_setup_yaml(case_study)
    if setup is None:
        return None
    e = setup.get("evaluation", {})
    hs, he = e.get("holdout_start"), e.get("holdout_end")
    if hs is None or he is None:
        return None
    return _to_date(hs), _to_date(he)


def canonical_window(
    case_study: str,
    label: str,
    *,
    split: Split = "validation",
) -> tuple[date, date] | None:
    # 中文说明
    # 每个 (cs, label, split) 对应的 daily_returns Parquet 文件的日期范围。
    #
    # 如果无法推导日期范围（例如标签没有交叉验证折，或未配置
    # 留出集），则返回 None。调用方收到 None 时必须按“跳过切片”处理。
    """Per-(cs, label, split) date range for the daily_returns parquet.

    Returns None if not derivable (no CV folds for the label, no holdout
    configured, etc.). Callers must handle None as "skip the slice".
    """
    if split == "holdout":
        return _holdout_window(case_study)
    return _validation_window_for_label(case_study, label)


def lookup_split(case_study: str, prediction_hash: str) -> Split | None:
    # 中文说明
    # 从登记表中查出 prediction_hash 所属的数据划分。
    #
    # 以下情况返回 None：
    #   - 登记数据库不存在
    #   - 找不到 prediction_hash
    #   - 存储的数据划分值不属于 {"validation", "holdout"}
    #     （例如 NULL、空字符串，或因模式漂移而出现的 "oos" 等值）——调用方必须
    #     自行决定如何处理，绝不能假定为 "validation"。
    """Resolve the split a prediction_hash belongs to from the registry.

    Returns None when:
      - the registry DB doesn't exist
      - the prediction_hash isn't found
      - the stored split value isn't one of {"validation", "holdout"}
        (NULL, empty string, or schema-drift values like "oos") — caller must
        decide how to handle, never assume "validation".
    """
    db = get_case_study_dir(case_study) / "run_log" / "registry.db"
    if not db.exists():
        return None
    con = sqlite3.connect(str(db))
    try:
        row = con.execute(
            "SELECT split FROM prediction_sets WHERE prediction_hash = ?",
            (prediction_hash,),
        ).fetchone()
    finally:
        con.close()
    if row is None:
        return None
    if row[0] == "holdout":
        return "holdout"
    if row[0] == "validation":
        return "validation"
    return None
