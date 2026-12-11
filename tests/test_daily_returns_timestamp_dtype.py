# 中文说明
# 无论 Parquet 文件中的时间戳采用何种数据类型，日收益率数据框都能与另一个日收益率数据框连接。
#
# 写入 `daily_returns.parquet` 时，按月再平衡的聚合流程使用 `Date`，部分引擎执行路径使用 `Datetime[ms]`，
# 其余路径使用 `Datetime[us]`。Polars 不允许跨这些类型连接，因此，
# 调用方在处理两个这样的数据框时可能因比较错误而失败。`17_risk_management` 中叠加策略的配对比较
# 和 `us_equities_panel/18_risk_management` 都遇到过这个问题。
# 是否出错取决于调用方恰好收到哪两次回测的结果。
#
# 此前，`_align_variants_on_timestamp` 内部已有统一时间戳类型的逻辑，但只有经过该函数的调用方才能用到它。
# 这些测试要求在加载时统一类型，从而覆盖所有调用方。
"""A daily-returns frame joins another regardless of the dtype its parquet carried.

`daily_returns.parquet` is written with `Date` by monthly-rebalance aggregations, `Datetime[ms]`
by some engine paths and `Datetime[us]` by others. Polars refuses to join across them, so a
caller holding two of these frames - `17_risk_management`'s paired overlay comparison is one,
and `us_equities_panel/18_risk_management` is another - failed with a comparison error that
depended on which two backtests it happened to be given.

The normalization existed, inside `_align_variants_on_timestamp`, and reached only callers that
routed through it. These tests pin it to the loader, which is where every caller is covered.
"""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from case_studies.utils.uncertainty import (
    _normalized_timestamp,
    load_daily_returns_with_timestamp,
)

_DAYS = [dt.date(2020, 1, 2), dt.date(2020, 1, 3), dt.date(2020, 1, 6)]
_RETS = [0.001, -0.002, 0.003]


def _write(path, timestamps, dtype, ret_col="daily_return"):
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"timestamp": timestamps, ret_col: _RETS}).with_columns(
        pl.col("timestamp").cast(dtype)
    ).write_parquet(path)


def _returns_path(root, case_study, backtest_hash):
    # 设置该变量后，`get_case_study_dir` 会解析为 `$ML4T_OUTPUT_DIR/<case_study>`，
    # 因此测试夹具会将数据写到加载器查找的位置。
    return root / case_study / "run_log" / "backtest" / backtest_hash / "daily_returns.parquet"


@pytest.fixture
def study_root(tmp_path, monkeypatch):
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))
    return tmp_path


@pytest.mark.parametrize(
    "dtype",
    [pl.Date, pl.Datetime("ms"), pl.Datetime("us"), pl.Datetime("ns")],
    ids=["date", "ms", "us", "ns"],
)
def test_loader_returns_microsecond_datetime_whatever_the_parquet_holds(study_root, dtype):
    path = _returns_path(study_root, "unit_case_study", "hash_a")
    _write(path, _DAYS, dtype)

    frame = load_daily_returns_with_timestamp("unit_case_study", "hash_a")

    assert frame is not None
    assert frame.schema["timestamp"] == pl.Datetime("us")
    assert frame.height == len(_DAYS)


def test_two_frames_written_with_different_dtypes_join_on_timestamp(study_root):
    # 中文说明
    # 此处修复的问题是，对 `Date` 和 `Datetime[ms]` 做内连接时，匹配不到任何行。
    """The failure this fixes: an inner join across `Date` and `Datetime[ms]` matched nothing."""
    _write(_returns_path(study_root, "unit_case_study", "baseline"), _DAYS, pl.Date)
    _write(_returns_path(study_root, "unit_case_study", "challenger"), _DAYS, pl.Datetime("ms"))

    baseline = load_daily_returns_with_timestamp("unit_case_study", "baseline")
    challenger = load_daily_returns_with_timestamp("unit_case_study", "challenger")
    joined = baseline.rename({"ret": "baseline_ret"}).join(
        challenger.rename({"ret": "challenger_ret"}), on="timestamp", how="inner"
    )

    assert joined.height == len(_DAYS), "every session should align, not a subset"


def test_a_timezone_aware_stamp_is_made_naive():
    # 中文说明
    # 这些时间戳按日历日标记再平衡日期，因此仅时区信息就足以使连接键无法匹配。
    """These are calendar-day rebalance stamps, so a tz would make the join a pure key mismatch."""
    aware = pl.Datetime("us", time_zone="America/New_York")

    frame = pl.DataFrame({"timestamp": _DAYS}).with_columns(
        pl.col("timestamp").cast(pl.Datetime("us")).dt.replace_time_zone("America/New_York")
    )
    normalized = frame.select(_normalized_timestamp(aware).alias("timestamp"))

    assert normalized.schema["timestamp"] == pl.Datetime("us")
