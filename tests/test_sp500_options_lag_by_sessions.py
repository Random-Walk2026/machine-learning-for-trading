# 中文说明
# `90_ic_diagnostic` 中的特征滞后按交易日数计算，不按数据行数计算。
#
# 期权面板中每只标的的数据都是稀疏的：只有所选合约当日有报价，该标的才有一行记录，
# 而遍历各个滞后期时使用的验证窗口之间还隔着训练期。
# 因此，按标的的数据行向前回溯，只能找到相应行数之前的记录。
# 只有该标的在中间每个交易日都有报价，那条记录才恰好来自 `lag` 个交易日前。
# 图中的坐标轴以交易日为单位，因此滞后值必须取自恰好相隔指定交易日数的那一天，
# 如果当天没有记录，就应为缺失值。
"""A feature lag in `90_ic_diagnostic` is a number of sessions, not a number of rows.

The options panel is sparse per symbol: a name carries a row only on sessions its selected
contract quoted, and the validation windows the lag sweep reads are separated by training
spans. A shift over a symbol's rows therefore reaches back to whatever row came before, which
is `lag` sessions earlier only when the name quoted on every session in between. The figure
labels its axis in sessions, so the lagged value has to come from exactly that many sessions
back, or be missing.
"""

from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import pytest

from case_studies.sp500_options._ic_diagnostics import lagged_by_sessions
from case_studies.utils.coverage import absent_calendar_sessions
from utils.paths import get_case_study_dir

SESSIONS = pl.Series("timestamp", [date(2024, 1, 1) + timedelta(days=d) for d in range(10)])


def _panel() -> pl.DataFrame:
    # "A" 每个交易日都有报价，"B" 在交易日 2-4 没有报价，因此其第 5 日的记录紧接第 1 日的记录。
    a = [("A", SESSIONS[i], float(i)) for i in range(10)]
    b = [("B", SESSIONS[i], 100.0 + i) for i in (0, 1, 5, 6, 7, 8, 9)]
    return pl.DataFrame(a + b, schema=["symbol", "timestamp", "x"], orient="row")


def _value(frame: pl.DataFrame, symbol: str, session: int) -> float | None:
    return frame.filter((pl.col("symbol") == symbol) & (pl.col("timestamp") == SESSIONS[session]))[
        "lagged"
    ].item()


def test_a_complete_series_is_lagged_by_its_rows() -> None:
    lagged = lagged_by_sessions(_panel(), "x", 2, alias="lagged", sessions=SESSIONS)
    assert _value(lagged, "A", 5) == 3.0
    assert _value(lagged, "A", 1) is None


def test_a_lag_reaching_into_a_gap_is_missing_not_the_row_before_it() -> None:
    lagged = lagged_by_sessions(_panel(), "x", 1, alias="lagged", sessions=SESSIONS)
    # B 的第 5 日记录紧接其第 1 日记录，但交易日 4 没有 B 的报价。
    assert _value(lagged, "B", 5) is None
    assert _value(lagged, "B", 6) == 105.0


def test_a_lag_spanning_a_gap_reads_the_session_that_many_back() -> None:
    lagged = lagged_by_sessions(_panel(), "x", 5, alias="lagged", sessions=SESSIONS)
    # 从交易日 6 往前推五个交易日是交易日 1，B 当天有报价：按行数只需往前推两行，而非五行。
    assert _value(lagged, "B", 6) == 101.0
    assert _value(lagged, "B", 7) is None


def test_the_input_rows_are_kept_one_for_one() -> None:
    panel = _panel()
    lagged = lagged_by_sessions(panel, "x", 3, alias="lagged", sessions=SESSIONS)
    assert lagged.height == panel.height
    assert (
        lagged.select("symbol", "timestamp", "x")
        .sort("symbol", "timestamp")
        .equals(panel.sort("symbol", "timestamp"))
    )


def _feature_artifact() -> Path | None:
    # 中文说明
    # 优先使用当前检出工作区中的产物，若不存在，则到维护者的产物库中查找。
    """The checkout's own artifact, else the maintainer's artifact store."""
    relative = Path("features") / "financial.parquet"
    for root in (
        get_case_study_dir("sp500_options", create=False),
        Path(os.environ.get("ML4T_ARTIFACT_ROOT", Path.home() / "Dropbox/ml4t/case-studies"))
        / "sp500_options",
    ):
        if (root / relative).exists():
            return root / relative
    return None


def test_real_options_panel_lags_land_exactly_that_many_sessions_back() -> None:
    path = _feature_artifact()
    if path is None:
        pytest.skip("no sp500_options feature artifact")
    panel = (
        pl.read_parquet(path, columns=["symbol", "timestamp"])
        .unique(["symbol", "timestamp"])
        .with_columns(pl.col("timestamp").alias("source"))
    )
    sessions = panel["timestamp"].unique().sort()
    # 交易日序列直接取自面板中的日期，因此这些日期必须与交易所的交易日历一致。
    assert absent_calendar_sessions(sessions.to_list(), calendar="NYSE") == []
    number = sessions.to_frame().with_row_index("n")
    for lag in (5, 63):
        lagged = (
            lagged_by_sessions(panel, "source", lag, alias="lagged", sessions=sessions)
            .drop_nulls("lagged")
            .join(number, on="timestamp")
            .join(number.rename({"timestamp": "lagged", "n": "n_lagged"}), on="lagged")
        )
        assert lagged.height > 0
        off = lagged.filter(pl.col("n") - pl.col("n_lagged") != lag).height
        assert off == 0, f"lag {lag}: {off} of {lagged.height} values are not {lag} sessions back"
