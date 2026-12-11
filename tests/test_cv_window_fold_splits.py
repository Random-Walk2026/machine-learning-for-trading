# 中文说明
# 针对 case_studies/utils/cv_window.py 中 P2.6 修复项的测试（#2471）。
#
# 测试覆盖以下情况：
#
# 1. 如果 setup.yaml 中缺少 ``label_buffer``，``_fold_splits`` 会抛出 ``ValueError``，
#    并提示“将缓冲期添加到 labels.buffer...”。
#    这恢复了缺少配置时必须明确报错的约定，
#    与 ``utils.modeling.load_modeling_dataset`` 的行为一致。
# 2. ``_fold_splits`` 根据 Parquet 文件的模式识别时间列
#    （优先使用 ``timestamp``，否则使用 ``date``），
#    因此尚未改用标准列名 ``timestamp`` 的旧版 Parquet 文件
#    不会引发 ``ColumnNotFoundError``。
# 3. 如果标签 Parquet 文件不存在，``_fold_splits`` 会返回 ``None``
#    （原有约定不变）。
"""Tests for case_studies/utils/cv_window.py P2.6 fixes (#2471).

Covers:

1. ``_fold_splits`` raises ``ValueError`` with the actionable
   "Add buffer to labels.buffer..." hint when ``label_buffer`` is
   missing from setup.yaml — restores the loud-fail contract that
   matches ``utils.modeling.load_modeling_dataset``.
2. ``_fold_splits`` detects the time column from the parquet schema
   (``timestamp`` else ``date``), so legacy parquets that haven't
   migrated to the canonical ``timestamp`` name don't crash with
   ``ColumnNotFoundError``.
3. ``_fold_splits`` returns ``None`` when the label parquet doesn't
   exist (unchanged contract).
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import polars as pl
import pytest
import yaml


@pytest.fixture
def isolated_case_study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 中文说明
    # 通过 ML4T_OUTPUT_DIR 将 get_case_study_dir 重定向到 tmp_path。
    #
    # 同时清除 _fold_splits / _load_setup_yaml / _holdout_window 的
    # LRU 缓存，避免一次测试运行中的案例研究状态影响其他运行。
    """Redirect get_case_study_dir to tmp_path via ML4T_OUTPUT_DIR.

    Also clears the _fold_splits / _load_setup_yaml / _holdout_window
    lru caches so tests don't leak case-study state across runs.
    """
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))

    from case_studies.utils import cv_window

    cv_window._fold_splits.cache_clear()
    cv_window._load_setup_yaml.cache_clear()
    cv_window._holdout_window.cache_clear()
    yield tmp_path
    cv_window._fold_splits.cache_clear()
    cv_window._load_setup_yaml.cache_clear()
    cv_window._holdout_window.cache_clear()


def _seed_setup_yaml(
    cs_dir: Path,
    *,
    with_buffer: bool,
    label: str,
    horizon: str | None = None,
) -> None:
    cs_dir.mkdir(parents=True, exist_ok=True)
    cfg = cs_dir / "config"
    cfg.mkdir(exist_ok=True)
    setup: dict = {
        "strategy_id": cs_dir.name,
        "labels": {"primary": label},
        "evaluation": {
            "n_splits": 2,
            "train_size": "1Y",
            "val_size": "6M",
            "holdout_start": "2023-01-01",
            "holdout_end": "2023-12-31",
            "calendar": "NYSE",
            "periods_per_year": 252,
        },
    }
    if with_buffer:
        setup["labels"]["buffer"] = "21D"
    if horizon is not None:
        setup["labels"]["horizons"] = {label: horizon}
    (cfg / "setup.yaml").write_text(yaml.safe_dump(setup))


def _seed_label_parquet(cs_dir: Path, *, label: str, date_col: str) -> None:
    # 中文说明
    # 使用给定的时间列名写入一个最小的标签 Parquet 文件。
    """Write a minimal label parquet with the given time column name."""
    labels_dir = cs_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    dates = pl.date_range(start=date(2020, 1, 1), end=date(2023, 12, 31), interval="1d", eager=True)
    df = pl.DataFrame(
        {
            date_col: dates,
            "symbol": ["AAA"] * len(dates),
            label: [0.01] * len(dates),
        }
    )
    df.write_parquet(labels_dir / f"{label}.parquet")


def test_missing_label_buffer_raises_with_actionable_hint(
    isolated_case_study: Path,
) -> None:
    # 中文说明
    # 如果 Setup.yaml 缺少 labels.buffer，必须明确抛出异常。
    """Setup.yaml without labels.buffer must raise loudly."""
    from case_studies.utils.cv_window import _fold_splits

    cs = "test_cs_missing_buffer"
    cs_dir = isolated_case_study / cs
    _seed_setup_yaml(cs_dir, with_buffer=False, label="fwd_ret_21d")
    _seed_label_parquet(cs_dir, label="fwd_ret_21d", date_col="timestamp")

    with pytest.raises(ValueError, match=r"No explicit label buffer found for 'fwd_ret_21d'"):
        _fold_splits(cs, "fwd_ret_21d")


def test_missing_label_parquet_returns_none(isolated_case_study: Path) -> None:
    # 中文说明
    # 没有 Parquet 文件意味着“无法推导出任何折”，此时仍返回 None。
    """No parquet means 'no folds derivable' — still a None return."""
    from case_studies.utils.cv_window import _fold_splits

    cs = "test_cs_no_parquet"
    cs_dir = isolated_case_study / cs
    _seed_setup_yaml(cs_dir, with_buffer=True, label="fwd_ret_21d")
    # 注意：未写入 Parquet 文件

    assert _fold_splits(cs, "fwd_ret_21d") is None


def test_schema_detection_picks_timestamp_column(isolated_case_study: Path) -> None:
    # 中文说明
    # 使用标准模式且包含 'timestamp' 列的 Parquet 文件可以确定各折的划分。
    """Canonical-schema parquet with 'timestamp' column resolves folds."""
    from case_studies.utils.cv_window import _fold_splits

    cs = "test_cs_ts"
    cs_dir = isolated_case_study / cs
    _seed_setup_yaml(cs_dir, with_buffer=True, label="fwd_ret_21d")
    _seed_label_parquet(cs_dir, label="fwd_ret_21d", date_col="timestamp")

    splits = _fold_splits(cs, "fwd_ret_21d")
    assert splits is not None
    assert len(splits) >= 1
    fold_id, val_start, val_end = splits[0]
    assert fold_id == 0
    assert isinstance(val_start, date) and isinstance(val_end, date)
    assert val_start <= val_end


def test_schema_detection_falls_back_to_date_column(
    isolated_case_study: Path,
) -> None:
    # 中文说明
    # 使用 'date' 列的旧版 Parquet 文件仍可正常使用，不会引发 ColumnNotFoundError。
    """Legacy 'date'-column parquet still works — no ColumnNotFoundError."""
    from case_studies.utils.cv_window import _fold_splits

    cs = "test_cs_date"
    cs_dir = isolated_case_study / cs
    _seed_setup_yaml(cs_dir, with_buffer=True, label="fwd_ret_21d")
    _seed_label_parquet(cs_dir, label="fwd_ret_21d", date_col="date")

    splits = _fold_splits(cs, "fwd_ret_21d")
    assert splits is not None
    assert len(splits) >= 1


def test_fold_splits_uses_outcome_horizon_for_holdout_boundary(
    isolated_case_study: Path,
) -> None:
    # 中文说明
    # 保守设置的训练间隔不得截短验证集的结果观测窗口。
    """A conservative train gap must not truncate the validation outcome window."""
    from case_studies.utils.cv_window import _fold_splits
    from utils.cv_splits import generate_cv_splits

    cs = "test_cs_distinct_horizon"
    label = "fwd_ret_5d"
    cs_dir = isolated_case_study / cs
    _seed_setup_yaml(
        cs_dir,
        with_buffer=True,
        label=label,
        horizon="5D",
    )
    _seed_label_parquet(cs_dir, label=label, date_col="timestamp")

    splits = _fold_splits(cs, label)
    expected = generate_cv_splits(
        pl.read_parquet(cs_dir / "labels" / f"{label}.parquet"),
        case_study_id=cs,
        label_buffer="21D",
        outcome_horizon="5D",
    )

    assert splits is not None
    assert max(split[2] for split in splits) == max(split["val_end"].date() for split in expected)


def test_modeling_fold_boundaries_match_consumer_order(
    isolated_case_study: Path,
) -> None:
    # 中文说明
    # 特征生成端与模型使用端必须收到相同的折 ID。
    """Feature producers must receive the same fold IDs as model consumers."""
    from case_studies.utils.cv_window import modeling_fold_boundaries

    cs = "test_cs_producer_consumer_folds"
    label = "fwd_ret_5d"
    cs_dir = isolated_case_study / cs
    _seed_setup_yaml(
        cs_dir,
        with_buffer=True,
        label=label,
        horizon="5D",
    )
    _seed_label_parquet(cs_dir, label=label, date_col="timestamp")

    producer = modeling_fold_boundaries(cs, label)

    assert producer is not None
    assert [split["fold"] for split in producer] == [0, 1]
    assert producer[0]["val_start"] < producer[1]["val_start"]
    assert producer[0]["train_end"] < producer[0]["val_start"]
    assert producer[1]["train_end"] < producer[1]["val_start"]


def test_schema_without_timestamp_or_date_raises(
    isolated_case_study: Path,
) -> None:
    # 中文说明
    # 如果 Parquet 文件既没有 'timestamp' 列也没有 'date' 列，必须抛出异常并提示如何修正。
    """A parquet with neither 'timestamp' nor 'date' must raise actionably."""
    from case_studies.utils.cv_window import _fold_splits

    cs = "test_cs_no_time_col"
    cs_dir = isolated_case_study / cs
    _seed_setup_yaml(cs_dir, with_buffer=True, label="fwd_ret_21d")
    # 写入一个不含上述两列的 Parquet 文件。
    labels_dir = cs_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"symbol": ["AAA"], "fwd_ret_21d": [0.01]}).write_parquet(
        labels_dir / "fwd_ret_21d.parquet"
    )

    with pytest.raises(ValueError, match=r"neither 'timestamp' nor 'date'"):
        _fold_splits(cs, "fwd_ret_21d")


def test_a_fold_boundary_survives_the_trip_into_a_polars_date_filter(
    isolated_case_study: Path,
) -> None:
    # 中文说明
    # 将一折的日期范围传给 Polars 后，仍必须能选中该范围指定的交易日。
    #
    # ``generate_cv_splits`` 使用 pandas 的 ``DatetimeIndex`` 为标签时间序列建立索引，因此无论
    # Parquet 文件存储的是 ``Date`` 还是 ``Datetime``，返回的每个边界值都是 ``Timestamp``。
    # 对这样的值调用 ``str()`` 会得到 ``2020-01-06 00:00:00``。如果调用方将边界存为文本，
    # 再用 ``str.to_date`` 重建筛选条件，就会遇到 ``ComputeError``，无法取得数据行。
    # 这正是 ``sp500_equity_option_analytics/04_model_based_features`` 运行中断的原因。
    # 转换只在 ``fold_boundary_date`` 中进行，因此范围的边界始终保持为日历日期。
    """A fold span must still select the sessions it names after it reaches polars.

    ``generate_cv_splits`` indexes the label timeline with a pandas ``DatetimeIndex``, so every
    boundary it hands back is a ``Timestamp`` regardless of whether the parquet stored ``Date`` or
    ``Datetime``. ``str()`` on one is ``2020-01-06 00:00:00``, and a consumer that stores the
    boundary as text and rebuilds the filter with ``str.to_date`` gets a ``ComputeError`` instead
    of rows: that is what stopped ``sp500_equity_option_analytics/04_model_based_features``.
    ``fold_boundary_date`` is the one conversion, so the span stays a calendar date the whole way.
    """
    from case_studies.utils.cv_window import modeling_fold_boundaries

    cs = "test_cs_fold_boundary_into_polars"
    label = "fwd_ret_5d"
    cs_dir = isolated_case_study / cs
    _seed_setup_yaml(cs_dir, with_buffer=True, label=label, horizon="5D")
    _seed_label_parquet(cs_dir, label=label, date_col="timestamp")

    folds = modeling_fold_boundaries(cs, label)
    assert folds is not None
    fold = folds[0]
    start = fold["val_start"]
    end = fold["val_end"]
    assert isinstance(start, date) and not isinstance(start, datetime)

    sessions = pl.DataFrame(
        {"timestamp": pl.date_range(date(2015, 1, 1), date(2024, 12, 31), "1d", eager=True)}
    )
    selected = sessions.filter(
        (pl.col("timestamp") >= pl.lit(start, dtype=pl.Date))
        & (pl.col("timestamp") <= pl.lit(end, dtype=pl.Date))
    )["timestamp"]

    assert selected.min() == start
    assert selected.max() == end


def test_fold_boundary_date_refuses_a_boundary_carrying_a_time_of_day() -> None:
    # 中文说明
    # 丢弃日期中的具体时刻会悄然改变区间边界，因此转换函数会拒绝这类输入。
    #
    # 使用此转换的特征生成程序写入按日划分的区间。日内数据产物则通过
    # ``temporal_artifact_fold_boundaries`` 保留各自的时间戳。
    """Dropping a time of day would silently move the span, so the conversion refuses instead.

    The feature producers that use this conversion write daily spans. Intraday artifacts retain
    their timestamps through ``temporal_artifact_fold_boundaries`` instead.
    """
    import pandas as pd

    from case_studies.utils.cv_window import fold_boundary_date

    assert fold_boundary_date(pd.Timestamp("2020-01-06")) == date(2020, 1, 6)
    assert fold_boundary_date(date(2020, 1, 6)) == date(2020, 1, 6)
    assert fold_boundary_date("2020-01-06") == date(2020, 1, 6)

    with pytest.raises(ValueError, match="time of day"):
        fold_boundary_date(pd.Timestamp("2020-01-06 09:30:00"))
    with pytest.raises(ValueError, match="time of day"):
        fold_boundary_date("2020-01-06 00:00:00.500000")


def test_a_fold_end_is_comparable_to_the_holdout_start_the_configuration_states(
    isolated_case_study: Path,
) -> None:
    # 中文说明
    # 评估笔记本将各折中最晚的结束日期与留出集的起始日期比较，以确认各折均在留出集之前结束。
    #
    # ``setup.yaml`` 将 ``evaluation.holdout_start`` 指定为日历日期，而折生成器
    # 返回的边界是 pandas 的 ``Timestamp``。Python 会直接拒绝比较这两种类型，
    # 无法给出比较结果。因此，用于确认所有验证窗口均未延伸至留出集的检查
    # 既无法通过，也无法判定为失败，而是抛出了 ``TypeError``，导致
    # ``sp500_equity_option_analytics/05_evaluation`` 运行中断。
    # 只有比较双方都是日历日期，这项检查才有意义。
    """An evaluation notebook seals its folds by comparing the latest fold end to the holdout.

    ``setup.yaml`` states ``evaluation.holdout_start`` as a calendar date and the fold generator
    returns pandas ``Timestamp`` boundaries, and Python refuses that comparison outright rather
    than answering it. So the seal - the check that no validation window reaches the holdout -
    raised a ``TypeError`` instead of passing or failing, which is what stopped
    ``sp500_equity_option_analytics/05_evaluation``. Both sides have to be calendar dates for the
    seal to mean anything.
    """
    from case_studies.utils.cv_window import modeling_fold_boundaries

    cs = "test_cs_fold_end_against_holdout"
    label = "fwd_ret_5d"
    cs_dir = isolated_case_study / cs
    _seed_setup_yaml(cs_dir, with_buffer=True, label=label, horizon="5D")
    _seed_label_parquet(cs_dir, label=label, date_col="timestamp")

    setup = yaml.safe_load((cs_dir / "config" / "setup.yaml").read_text())
    holdout_start = date.fromisoformat(str(setup["evaluation"]["holdout_start"]))

    folds = modeling_fold_boundaries(cs, label)
    assert folds is not None
    latest_end = max(f["val_end"] for f in folds)

    assert latest_end < holdout_start
