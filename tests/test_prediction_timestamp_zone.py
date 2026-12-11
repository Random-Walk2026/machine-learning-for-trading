# 中文说明
# 各模型族的预测产物都使用相同的时间戳数据类型。
#
# `gbm`、`linear` 和 `tabular_dl` 写入的是 `Datetime(_, 'UTC')`。`deep_learning` 通过 `flush_fold_predictions` 写入注册表，其日期来自 NumPy 的 `datetime64` 数组，因此不带时区。对 crypto_perps_funding 的测量结果（2026-08-28）显示，578 个产物的时间戳带有 UTC 时区，100 个不带时区。它们的标签、数据划分和各折均相同，覆盖相同的 19 个交易标的和相同的 2,189 个决策时间，表示的时刻也完全一致。带时区的值与不带时区的值永远不相等，因此在这两类产物之间按 (timestamp, symbol) 精确连接时，没有匹配到任何行。假定同一案例研究的产物使用同一种数据类型的代码没有报错，却丢失了数据行。
"""Every family's prediction artifact carries the same timestamp dtype.

`gbm`, `linear` and `tabular_dl` wrote `Datetime(_, 'UTC')`; `deep_learning` reaches the
registry through `flush_fold_predictions`, whose dates come from a numpy `datetime64`
array and are therefore naive. Measured on crypto_perps_funding (2026-08-28): 578
artifacts UTC-aware and 100 naive - same label, same split, same folds, same 19 symbols,
same 2,189 decision times, identical instants. A tz-aware value never equals a naive one,
so an exact join on (timestamp, symbol) between the two families returned nothing, and
code assuming one dtype across a case study's artifacts dropped rows instead of failing.
"""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.registry.store import _timestamps_as_utc


def _frame(zone: str | None) -> pl.DataFrame:
    stamps = [dt.datetime(2024, 1, 1, 8), dt.datetime(2024, 1, 1, 16)]
    frame = pl.DataFrame({"timestamp": stamps, "symbol": ["BTC", "ETH"], "y_score": [0.1, 0.2]})
    if zone is None:
        return frame
    return frame.with_columns(pl.col("timestamp").dt.replace_time_zone(zone))


def test_a_naive_decision_time_is_localized_not_converted() -> None:
    localized = _timestamps_as_utc(_frame(None))

    assert localized.schema["timestamp"].time_zone == "UTC"
    assert localized["timestamp"].dt.replace_time_zone(None).to_list() == (
        _frame(None)["timestamp"].to_list()
    )


def test_the_two_families_join_after_normalization() -> None:
    naive = _timestamps_as_utc(_frame(None))
    aware = _timestamps_as_utc(_frame("UTC").rename({"y_score": "y_score_other"}))

    assert naive.join(aware, on=["timestamp", "symbol"], how="inner").height == 2


def test_normalizing_does_not_move_the_artifact_digest() -> None:
    # 中文说明
    # value_digest 不受时区影响，因此重写产物后，其标识保持不变。
    #
    # 正因如此，可以在写入端执行时区规范化，而不会对磁盘上已有的预测集触发任何产物不可变性检查。
    """value_digest is zone-insensitive, so a rewritten artifact keeps its identity.

    That is what lets this sit on the writer without any immutable-artifact check
    firing on a prediction set that already exists on disk.
    """
    assert value_digest(_frame(None)) == value_digest(_timestamps_as_utc(_frame(None)))


def test_an_already_aware_frame_and_its_time_unit_are_left_alone() -> None:
    # 中文说明
    # 这里特意保留原有时间单位，因为 value_digest *确实*对时间单位敏感。
    """The unit is deliberately untouched: value_digest *is* time-unit sensitive."""
    aware_ms = _frame("UTC").with_columns(pl.col("timestamp").dt.cast_time_unit("ms"))

    assert _timestamps_as_utc(aware_ms).schema == aware_ms.schema


def test_a_frame_with_no_time_column_passes_through() -> None:
    frame = pl.DataFrame({"symbol": ["BTC"], "y_score": [0.1]})

    assert _timestamps_as_utc(frame).equals(frame)


def test_a_pandas_frame_is_localized_in_place_rather_than_skipped() -> None:
    # 中文说明
    # 旧版分支以及带版本管理的分支中处理 pandas 的部分都不会转换数据框类型。
    #
    # 此前只对 Polars 数据框做规范化，这些路径仍会写入不带时区的时间戳，并在 `schema_json` 中记录不带时区的类型。这里要消除的正是这种不一致。
    """The legacy branch and the pandas side of the versioned one never convert.

    Normalizing only Polars frames left those paths writing naive timestamps and recording
    a naive `schema_json`, which is the mismatch this exists to remove.
    """
    import pandas as pd

    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-01-01 08:00", "2024-01-01 16:00"]),
            "symbol": ["BTC", "ETH"],
            "prediction": [0.1, 0.2],
        }
    )

    localized = _timestamps_as_utc(frame)

    # 时间单位由 pandas 自行决定，各版本有所不同。这里的断言只验证时区。
    assert localized["timestamp"].dt.tz is not None
    assert str(localized["timestamp"].dtype).endswith(", UTC]")
    assert pl.from_pandas(localized).schema["timestamp"].time_zone == "UTC"
    # 直接在原类型的数据框中设置时区，无须转换，调用方的数据框类型得以保留。
    assert isinstance(localized, pd.DataFrame)
    # 各个时刻也保持不变。
    assert localized["timestamp"].dt.tz_localize(None).tolist() == frame["timestamp"].tolist()


def test_an_already_aware_pandas_frame_is_left_alone() -> None:
    import pandas as pd

    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-01-01 08:00"]).tz_localize("UTC"),
            "symbol": ["BTC"],
            "prediction": [0.1],
        }
    )

    assert _timestamps_as_utc(frame) is frame


def test_none_passes_through() -> None:
    # 中文说明
    # `register_prediction_set` 在旧版路径上接受 predictions=None。
    """`register_prediction_set` accepts predictions=None on the legacy path."""
    assert _timestamps_as_utc(None) is None


# ---------------------------------------------------------------------------
# 第三种数据类型：`pl.Date` 列没有时区，处理无时区时间戳的分支无法为它设置时区。
#
# 对 us_equities_panel 的测量结果（2026-09-14）显示，688 个预测产物使用 `Date`（gbm 600 个，linear 64 个，tabular_dl 24 个），42 个使用 `Datetime(us, 'UTC')`（deep_learning 40 个，latent_factors 2 个）。两组覆盖相同的 4,031 个决策日期，所有带时区的值都落在午夜。
# `Date` 与 `Datetime` 永远不相等，因此任何跨组连接都会失败。Polars 遇到类型混用的连接键时会抛出 SchemaError，调用方如果绕过该错误，或通过 pandas 访问这些数据框，就会丢失数据行。
#
# 类型拓宽只在读取时进行。重新标注时区不会改变 `value_digest`，类型拓宽却会。因此写入端必须继续保留 `Date` 原样，否则这三个模型族已经注册的每个产物都会改变标识。
# ---------------------------------------------------------------------------


def _date_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "timestamp": [dt.date(2024, 1, 1), dt.date(2024, 1, 2)],
            "symbol": ["BTC", "ETH"],
            "y_score": [0.1, 0.2],
        }
    )


def test_the_writer_leaves_a_date_column_alone() -> None:
    # 中文说明
    # 默认关闭类型拓宽，因为在写入路径上拓宽类型会改变已有产物的标识键。
    """Default off, because widening on the write path re-keys existing artifacts."""
    assert _timestamps_as_utc(_date_frame()).schema["timestamp"] == pl.Date


def test_widening_a_date_column_would_move_the_digest() -> None:
    # 中文说明
    # 这说明了为什么需要这个开关，以及为什么写入端不能无条件地拓宽类型。
    """Why the flag exists rather than the writer just doing this unconditionally."""
    widened = _timestamps_as_utc(_date_frame(), widen_dates=True)

    assert value_digest(widened) != value_digest(_date_frame())


def test_a_read_widens_a_date_column_to_the_aware_form() -> None:
    widened = _timestamps_as_utc(_date_frame(), widen_dates=True)

    assert widened.schema["timestamp"] == pl.Datetime("us", "UTC")
    assert widened["timestamp"].dt.date().to_list() == _date_frame()["timestamp"].to_list()


def test_the_date_and_datetime_families_join_after_widening() -> None:
    dated = _timestamps_as_utc(_date_frame(), widen_dates=True)
    aware = _timestamps_as_utc(
        _date_frame()
        .with_columns(pl.col("timestamp").cast(pl.Datetime("us")).dt.replace_time_zone("UTC"))
        .rename({"y_score": "y_score_other"}),
        widen_dates=True,
    )

    assert dated.join(aware, on=["timestamp", "symbol"], how="inner").height == 2


def test_without_widening_the_join_across_the_families_raises() -> None:
    # 中文说明
    # Polars 会拒绝连接键数据类型不一致的连接，而不会直接丢弃数据行。
    #
    # 值得用测试明确这一行为：本模块最初针对的时区不一致问题会返回空数据框，因此同一缺陷的两种情形有不同的失败表现。如果调用方捕获或绕过 SchemaError，或通过 pandas 访问这些数据框，数据行又会悄无声息地丢失。
    """Polars refuses the mixed-dtype join rather than dropping the rows.

    Worth pinning: the zone case this module was written for returns an empty frame,
    so the two halves of the same defect fail differently. A caller that catches or
    routes around the SchemaError, or reaches the frames through pandas, is back to
    silent loss.
    """
    aware = (
        _date_frame()
        .with_columns(pl.col("timestamp").cast(pl.Datetime("us")).dt.replace_time_zone("UTC"))
        .rename({"y_score": "y_score_other"})
    )

    with pytest.raises(pl.exceptions.SchemaError):
        _date_frame().join(aware, on=["timestamp", "symbol"], how="inner")


def test_widening_does_not_change_the_frame_the_backtest_engine_sees() -> None:
    # 中文说明
    # 读取时拓宽类型不会改变回测结果。
    #
    # `normalize_prediction_columns` 会将 `Date` 转为不带时区的 `Datetime('us')`，并移除带时区列的时区信息，因此两种情况下回测引擎收到的数据框相同。由此，在引入类型拓宽前后注册的数据行也一致。
    """The read-side widening cannot move a backtest result.

    `normalize_prediction_columns` casts `Date` to naive `Datetime('us')` and strips the
    zone from an aware column, so both arrive at the same engine frame. Rows registered
    before this widening and rows registered after therefore agree.
    """
    from case_studies.utils.backtest_runner import normalize_prediction_columns

    as_written = normalize_prediction_columns(_date_frame())
    as_read = normalize_prediction_columns(_timestamps_as_utc(_date_frame(), widen_dates=True))

    assert as_read.equals(as_written)


def test_widening_reaches_the_other_declared_time_columns() -> None:
    frame = pl.DataFrame({"date": [dt.date(2024, 1, 1)], "symbol": ["BTC"], "y_score": [0.1]})

    assert _timestamps_as_utc(frame, widen_dates=True).schema["date"] == pl.Datetime("us", "UTC")
