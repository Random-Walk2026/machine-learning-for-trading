# 中文说明
# 即使预测与标签采用不同的时间戳单位，仍然可以评分。
#
# `compute_cross_sectional_direction_auc` 以前能将 `Date` 类型的标签与 `Datetime` 类型的
# 预测对齐，却拒绝其他需要对齐的情况。因此，两个 `Datetime` 即使只有时间单位不同，
# 也会触发异常，被调用方未指定异常类型的 `except` 捕获，导致指标始终没有写入。
# 在 `crypto_perps_funding` 上实测，针对主标签的 120 个 `deep_learning` 验证集中，有 120 个的
# `direction_label` 为 NULL，而 gbm、linear 和 tabular_dl 的 202 个验证集中有 0 个如此。
#
# 这些时间戳表示的时刻完全相同。`deep_learning` 和 `latent_factors` 通过
# `flush_fold_predictions` 将结果写入注册库，其中的日期来自 numpy `datetime64` 数组，因此
# 它们的产物使用 `us`，而所有标签和特征面板都使用 `ms`。这涉及七个案例研究中的 1,548
# 份产物。
#
# **类型转换只能在预测一侧进行。** `value_digest` 对时间单位敏感，
# 对时区不敏感，因此改写预测数据帧的时间单位会改变
# `computation.expected_prediction_keys.digest`，使产物无法再复现自身规格记录的摘要值。
# 有 110 次已注册的训练运行依赖这一摘要。正因如此，`registry/store.py::
# _timestamps_as_utc` 对时区做了标准化，并明确说明
# 会保留原有时间单位。只有读取时才允许转换，这正是这些
# 测试所验证的约束。
"""A prediction stamped on a different clock than its label still scores.

`compute_cross_sectional_direction_auc` aligned a `Date` label against a `Datetime`
prediction and refused everything else, so two `Datetime`s differing only in time unit
raised into the caller's bare `except` and the metric was never written. Measured on
`crypto_perps_funding`: 120 of 120 `deep_learning` validation sets on the primary label
carried a NULL `direction_label`, against 0 of 202 for gbm, linear and tabular_dl.

The instants were identical. `deep_learning` and `latent_factors` reach the registry
through `flush_fold_predictions`, whose dates come from a numpy `datetime64` array, so
their artifacts carry `us` where every label and feature panel carries `ms` - 1,548
artifacts across seven case studies.

**The cast may only ever go onto the prediction side.** `value_digest` is time-unit
sensitive and zone-insensitive, so rewriting a prediction frame's unit moves
`computation.expected_prediction_keys.digest` and the artifact stops reproducing the digest
its own spec records; 110 registered training runs sit on that. `registry/store.py::
_timestamps_as_utc` normalised the zone for exactly that reason and says in as many words
that it leaves the unit alone. Reading is the only side that may cast, which is what these
tests pin.
"""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.registry.metrics import (
    _cast_to_label_clock,
    compute_cross_sectional_direction_auc,
)

# `cross_sectional_auc_series` 要求每个日期至少有 `min_obs` 行，而且两类样本都要出现，因此，
# 如果测试夹具中的交易标的少于八个，就没有任何日期能算出 AUC，此时函数返回 {} 是正确的。
_SYMBOLS = ("BTC", "ETH", "SOL", "ADA", "DOT", "AVAX", "LINK", "XRP")


def _panel(n: int) -> tuple[list[dt.datetime], list[str]]:
    start = dt.datetime(2024, 1, 1)
    stamps = [start + dt.timedelta(hours=8 * i) for i in range(n)]
    return (
        [s for s in stamps for _ in _SYMBOLS],
        [sym for _ in stamps for sym in _SYMBOLS],
    )


def _predictions(unit: str, zone: str | None, n: int = 200) -> pl.DataFrame:
    # 中文说明
    # 八个交易标的在 `n` 个决策时点上的预测，按各标的在当日的排名赋分。
    """`n` decision times over eight symbols, scored by rank within each date."""
    stamps, symbols = _panel(n)
    frame = pl.DataFrame(
        {
            "timestamp": stamps,
            "symbol": symbols,
            "y_score": [j / len(_SYMBOLS) for _ in range(n) for j in range(len(_SYMBOLS))],
        }
    ).with_columns(pl.col("timestamp").cast(pl.Datetime(unit)))
    if zone:
        frame = frame.with_columns(pl.col("timestamp").dt.replace_time_zone(zone))
    return frame


def _direction(unit: str, zone: str | None, n: int = 200) -> pl.DataFrame:
    # 中文说明
    # 配套的方向标签表示，每个日期的横截面中，排名前半的标的均上涨。
    """The sibling direction label: the top half of each date's cross-section went up."""
    stamps, symbols = _panel(n)
    frame = pl.DataFrame(
        {
            "timestamp": stamps,
            "symbol": symbols,
            "fwd_dir_8h": [
                1 if j >= len(_SYMBOLS) // 2 else 0 for _ in range(n) for j in range(len(_SYMBOLS))
            ],
        }
    ).with_columns(pl.col("timestamp").cast(pl.Datetime(unit)))
    if zone:
        frame = frame.with_columns(pl.col("timestamp").dt.replace_time_zone(zone))
    return frame


def test_microsecond_predictions_score_against_millisecond_labels():
    # 中文说明
    # 正是这种时间单位组合导致 120 次运行的指标缺失。
    """The exact shape that lost 120 runs."""
    out = compute_cross_sectional_direction_auc(
        _predictions("us", "UTC"), _direction("ms", "UTC"), direction_col="fwd_dir_8h", horizon=8
    )

    assert out, "a us/ms pair produced no metric block"
    assert out["direction_label"] == "fwd_dir_8h"
    assert 0.0 <= out["auc_mean_daily"] <= 1.0


def test_same_clock_still_scores():
    out = compute_cross_sectional_direction_auc(
        _predictions("ms", "UTC"), _direction("ms", "UTC"), direction_col="fwd_dir_8h", horizon=8
    )

    assert out["direction_label"] == "fwd_dir_8h"


def test_the_two_clocks_agree_on_the_answer():
    # 中文说明
    # 对齐时间单位只是为了能够计算指标，绝不能改变计算结果。
    """Aligning the clock must not change the measurement, only make it possible."""
    same = compute_cross_sectional_direction_auc(
        _predictions("ms", "UTC"), _direction("ms", "UTC"), direction_col="fwd_dir_8h", horizon=8
    )
    across = compute_cross_sectional_direction_auc(
        _predictions("us", "UTC"), _direction("ms", "UTC"), direction_col="fwd_dir_8h", horizon=8
    )

    assert across["auc_mean_daily"] == pytest.approx(same["auc_mean_daily"])
    assert across["auc_n_days"] == same["auc_n_days"]


def test_a_narrowing_cast_that_would_truncate_is_refused():
    # 中文说明
    # 如果此处不报错，连接就会在没有提示的情况下匹配到更少的行。
    """Silence here would be a join that quietly matches fewer rows."""
    finer = _predictions("us", "UTC", n=10).with_columns(
        pl.col("timestamp") + pl.duration(microseconds=1)
    )

    with pytest.raises(ValueError, match="without losing precision"):
        _cast_to_label_clock(finer, "timestamp", pl.Datetime("ms", "UTC"))


def test_a_lossless_narrowing_cast_is_allowed():
    coarse = _predictions("us", "UTC", n=10)
    out = _cast_to_label_clock(coarse, "timestamp", pl.Datetime("ms", "UTC"))

    assert out.schema["timestamp"] == pl.Datetime("ms", "UTC")
    assert out.get_column("timestamp").to_list() == coarse.get_column("timestamp").to_list()


def test_value_digest_is_unit_sensitive_and_zone_insensitive():
    # 中文说明
    # 这说明了为什么只能在读取时对预测一侧做类型转换，而绝不能转换产物本身。
    #
    # 如果这些性质发生逆转，上述理由就不再成立：若摘要对时间单位不敏感，
    # 改写产物就不会影响摘要；若摘要对时区敏感，则意味着 2026-08-28 的时区
    # 标准化已在无声无息中改变了 110 个已注册的标识。
    """Why the cast goes onto the prediction side at read time and never onto the artifact.

    If this ever flips, the reasoning above it is void: a unit-insensitive digest would make
    rewriting the artifacts free, and a zone-sensitive one would mean the 2026-08-28 zone
    normalisation had silently moved 110 registered identities.
    """
    stamps = [dt.datetime(2024, 1, 1, 8), dt.datetime(2024, 1, 1, 16)]
    naive_us = pl.DataFrame({"timestamp": stamps, "symbol": ["BTC", "ETH"], "fold": [0, 0]})
    utc_us = naive_us.with_columns(pl.col("timestamp").dt.replace_time_zone("UTC"))
    utc_ms = utc_us.with_columns(pl.col("timestamp").cast(pl.Datetime("ms", "UTC")))
    keys = ("symbol", "timestamp", "fold")

    assert value_digest(naive_us, keys) == value_digest(utc_us, keys), "digest gained a zone"
    assert value_digest(utc_us, keys) != value_digest(utc_ms, keys), "digest lost its unit"


def test_a_date_label_still_narrows_the_prediction_stamp():
    # 中文说明
    # 这是原有的对齐逻辑，新分支不能使其失效。
    """The pre-existing alignment, which the new branch must not shadow."""
    daily = _direction("ms", None).with_columns(pl.col("timestamp").cast(pl.Date))
    out = compute_cross_sectional_direction_auc(
        _predictions("us", None), daily, direction_col="fwd_dir_8h", horizon=8
    )

    assert out["direction_label"] == "fwd_dir_8h"


def test_an_unalignable_key_still_raises():
    # 中文说明
    # 只有 Datetime 与 Datetime、Date 与 Datetime 可以对齐，其他组合都必须明确报错。
    """Only Datetime-to-Datetime and Date-to-Datetime are alignable; the rest must say so."""
    text_keyed = _direction("ms", "UTC").with_columns(
        pl.col("timestamp").dt.strftime("%Y-%m-%dT%H:%M:%S")
    )

    with pytest.raises(TypeError, match="cannot align join key"):
        compute_cross_sectional_direction_auc(
            _predictions("us", "UTC"), text_keyed, direction_col="fwd_dir_8h", horizon=8
        )
