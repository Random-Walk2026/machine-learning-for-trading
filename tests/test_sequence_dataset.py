# 中文说明
# case_studies/utils/sequence_dataset.py 的正确性测试。
#
# 这些测试体现了每个深度学习案例都依赖的一条方法原则：第一条验证序列必须预测 val_start 时刻的目标值，所用的输入窗口可以向前延伸至训练期（这是允许的，因为在 val_start 时刻，时间 ≤ val_start 的特征都已知，只有 val_start 之后的标签才被留出）。
#
# 这里的测试失败意味着验证序列存在预热期丢样本的缺陷，每个验证折开头的 `lookback` 个交易日都会被悄然丢弃。在排除的样本时段对模型不利时，这会虚增深度学习模型的夏普比率，也与模型在生产环境中的实际部署方式不符。
"""Correctness tests for case_studies/utils/sequence_dataset.py.

These tests encode the methodology property that every DL case study
depends on: the first validation sequence must predict the target at
val_start, using an input window that may extend back into train (this
is legal because features at times ≤ val_start are already known at
val_start; only labels after val_start are held out).

A test failure here means validation sequences have a warmup-drop bug
where the first `lookback` trading days of each val fold are silently
discarded — this inflates DL Sharpe on adversarial sample-period
exclusions and diverges from how the model would be deployed in
production.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from case_studies.utils.sequence_dataset import (
    materialize_store_metadata,
    prepare_fold_sequence_stores,
    sequence_validation_keys,
)


def _synthetic_fold_df(
    *,
    n_symbols: int = 3,
    train_start: str = "2020-01-01",
    train_end: str = "2020-12-31",
    val_start: str = "2021-01-01",
    val_end: str = "2021-06-30",
    freq: str = "B",
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Timestamp, pd.Timestamp]:
    # 中文说明
    # 构造合成面板：N 个标的 × 训练期和验证期的工作日。
    #
    # 返回 (df, train_mask, val_mask, val_start_ts, val_end_ts)。
    """Build a synthetic panel: N symbols × business days train+val.

    Returns (df, train_mask, val_mask, val_start_ts, val_end_ts).
    """
    all_dates = pd.date_range(train_start, val_end, freq=freq)
    rows = []
    for i, sym in enumerate([f"S{j}" for j in range(n_symbols)]):
        for dt in all_dates:
            rows.append(
                {
                    "symbol": sym,
                    "timestamp": dt,
                    "feat0": float(i) + dt.toordinal() / 1e6,
                    "feat1": float(i) * 2 + dt.toordinal() / 1e6,
                    "y": float(i) + np.sin(dt.toordinal() / 10.0),
                }
            )
    df = pd.DataFrame(rows)

    ts_start = pd.Timestamp(train_start)
    ts_train_end = pd.Timestamp(train_end)
    ts_val_start = pd.Timestamp(val_start)
    ts_val_end = pd.Timestamp(val_end)

    train_mask = (df["timestamp"] >= ts_start) & (df["timestamp"] <= ts_train_end)
    val_mask = (df["timestamp"] >= ts_val_start) & (df["timestamp"] <= ts_val_end)
    return df, train_mask, val_mask, ts_val_start, ts_val_end


def test_val_sequence_starts_at_val_start():
    # 中文说明
    # 每个标的的第一条验证序列都应满足目标时间戳 == val_start。
    #
    # 这是判断是否正确的核心条件：在生产环境中，到了 val_start，验证期之前的所有特征都已可用，模型必须给出对 val_start 的预测。先前有缺陷的实现会丢弃每个验证折的前 `lookback` 行。
    """Every symbol's first val sequence should have target == val_start.

    This is the core correctness property: in production, on val_start
    we have all pre-val features available and must emit a prediction
    for val_start. The prior (buggy) implementation discards the first
    `lookback` rows of each val fold.
    """
    from case_studies.utils.sequence_dataset import prepare_fold_sequence_stores

    df, train_mask, val_mask, val_start_ts, _ = _synthetic_fold_df()
    lookback = 20

    _, val_store, fold_info = prepare_fold_sequence_stores(
        df,
        train_mask=train_mask,
        val_mask=val_mask,
        feature_names=["feat0", "feat1"],
        label_col="y",
        date_col="timestamp",
        entity_col="symbol",
        lookback=lookback,
        val_start=val_start_ts,
    )

    assert fold_info["val_sequences"] > 0, "No val sequences generated"

    # 对每个标的，找出第一条序列的目标时间戳
    for symbol_id in range(val_store.n_symbols):
        end_positions = val_store.end_idx[val_store.symbol_idx == symbol_id]
        if len(end_positions) == 0:
            continue
        first_end = end_positions.min()
        first_target_ts = val_store.timestamps[symbol_id][first_end]
        assert pd.Timestamp(first_target_ts) == val_start_ts, (
            f"Symbol {val_store.entities[symbol_id]!r}: first val sequence "
            f"predicts {first_target_ts}, expected {val_start_ts}. "
            f"This indicates the warmup-drop bug — the first {lookback} "
            f"trading days of val are being silently skipped."
        )


def test_val_sequence_count_matches_val_calendar_days():
    # 中文说明
    # 每个标的的验证序列数 == 该标的在验证期的行数。
    """Number of val sequences per symbol == number of val-period rows."""
    from case_studies.utils.sequence_dataset import prepare_fold_sequence_stores

    df, train_mask, val_mask, val_start_ts, val_end_ts = _synthetic_fold_df()
    lookback = 20

    _, val_store, fold_info = prepare_fold_sequence_stores(
        df,
        train_mask=train_mask,
        val_mask=val_mask,
        feature_names=["feat0", "feat1"],
        label_col="y",
        date_col="timestamp",
        entity_col="symbol",
        lookback=lookback,
        val_start=val_start_ts,
    )

    expected_per_symbol = int(
        df[(df["timestamp"] >= val_start_ts) & (df["timestamp"] <= val_end_ts)]
        .groupby("symbol")
        .size()
        .iloc[0]
    )
    actual_per_symbol = fold_info["val_sequences"] // val_store.n_symbols
    assert actual_per_symbol == expected_per_symbol, (
        f"Each symbol should have {expected_per_symbol} val sequences "
        f"(one per val trading day); got {actual_per_symbol}. "
        f"Shortfall indicates warmup drop."
    )


def test_sequence_store_carries_fitted_training_preprocessing():
    from case_studies.utils.sequence_dataset import prepare_fold_sequence_stores

    df, train_mask, val_mask, val_start_ts, _ = _synthetic_fold_df()
    train_store, val_store, _ = prepare_fold_sequence_stores(
        df,
        train_mask=train_mask,
        val_mask=val_mask,
        feature_names=["feat0", "feat1"],
        label_col="y",
        date_col="timestamp",
        entity_col="symbol",
        lookback=20,
        val_start=val_start_ts,
    )

    assert train_store.feature_mean is not None
    assert train_store.feature_scale is not None
    np.testing.assert_array_equal(val_store.feature_mean, train_store.feature_mean)
    np.testing.assert_array_equal(val_store.feature_scale, train_store.feature_scale)


@pytest.mark.parametrize("missing_validation_row", [False, True])
def test_declared_validation_keys_equal_sequence_store(missing_validation_row):
    df, train_mask, val_mask, val_start_ts, val_end_ts = _synthetic_fold_df()
    if missing_validation_row:
        df = df.loc[
            ~((df["symbol"] == "S1") & (df["timestamp"] == pd.Timestamp("2021-02-01")))
        ].reset_index(drop=True)
        train_mask = df["timestamp"] <= pd.Timestamp("2020-12-31")
        val_mask = df["timestamp"].between(val_start_ts, val_end_ts, inclusive="both")
    df.loc[(df["symbol"] == "S2") & (df["timestamp"] == pd.Timestamp("2021-03-01")), "y"] = np.nan
    split = {
        "fold": 3,
        "train_start": pd.Timestamp("2020-01-01"),
        "train_end": pd.Timestamp("2020-12-31"),
        "val_start": val_start_ts,
        "val_end": val_end_ts,
    }

    _, val_store, _ = prepare_fold_sequence_stores(
        df,
        train_mask=train_mask,
        val_mask=val_mask,
        feature_names=["feat0", "feat1"],
        label_col="y",
        date_col="timestamp",
        entity_col="symbol",
        lookback=20,
        val_start=val_start_ts,
    )
    _, timestamps, symbols = materialize_store_metadata(val_store)
    actual = {
        (str(symbol), pd.Timestamp(timestamp), 3)
        for symbol, timestamp in zip(symbols, timestamps, strict=True)
    }
    declared = sequence_validation_keys(
        df,
        [split],
        label_col="y",
        date_col="timestamp",
        entity_col="symbol",
        lookback=20,
    )

    assert set(declared.iter_rows()) == actual


def test_val_sequence_targets_never_include_train_period():
    # 中文说明
    # 任何验证序列都不应出现目标时间戳 < val_start 的情况。
    #
    # 训练期末尾的数据行仅用于为输入特征提供历史数据，其标签不得用作验证目标（否则会造成数据泄漏）。
    """No val sequence should have a target timestamp < val_start.

    Train-tail rows are used for priming input features only; their
    labels must not appear as val targets (that would be leakage).
    """
    from case_studies.utils.sequence_dataset import prepare_fold_sequence_stores

    df, train_mask, val_mask, val_start_ts, _ = _synthetic_fold_df()
    lookback = 20

    _, val_store, _ = prepare_fold_sequence_stores(
        df,
        train_mask=train_mask,
        val_mask=val_mask,
        feature_names=["feat0", "feat1"],
        label_col="y",
        date_col="timestamp",
        entity_col="symbol",
        lookback=lookback,
        val_start=val_start_ts,
    )

    for symbol_id in range(val_store.n_symbols):
        end_positions = val_store.end_idx[val_store.symbol_idx == symbol_id]
        for pos in end_positions:
            target_ts = val_store.timestamps[symbol_id][pos]
            assert pd.Timestamp(target_ts) >= val_start_ts, (
                f"Val sequence target {target_ts} predates val_start "
                f"{val_start_ts} — train-tail priming is leaking into "
                f"predictions."
            )


def test_backwards_compatible_without_val_start():
    # 中文说明
    # 省略 val_start 时，应完全保留旧版行为。
    #
    # 这样可以确保不传入 val_start 的现有调用方仍得到相同的输出（虽有缺陷，但行为已知）。只有显式传入 val_start 才会启用修复。旧版路径可能会在后续提交中移除。
    """Omitting val_start should preserve the legacy behavior exactly.

    This ensures existing callers that don't pass val_start get the
    same (buggy, but known) output — the fix is opt-in via val_start.
    The legacy path may be removed in a later commit.
    """
    from case_studies.utils.sequence_dataset import prepare_fold_sequence_stores

    df, train_mask, val_mask, _, _ = _synthetic_fold_df()
    lookback = 20

    _, val_store, fold_info = prepare_fold_sequence_stores(
        df,
        train_mask=train_mask,
        val_mask=val_mask,
        feature_names=["feat0", "feat1"],
        label_col="y",
        date_col="timestamp",
        entity_col="symbol",
        lookback=lookback,
        # 有意省略 val_start，以保留旧版行为
    )

    # 在旧版模式下，第一条验证序列应位于验证切片的 `lookback` 位置（这就是此处记录的缺陷）。
    for symbol_id in range(val_store.n_symbols):
        end_positions = val_store.end_idx[val_store.symbol_idx == symbol_id]
        if len(end_positions) == 0:
            continue
        assert int(end_positions.min()) == lookback, (
            "Legacy path should start sequences at position=lookback"
        )


def test_window_time_axis_is_regular_across_a_missing_entity_period():
    from case_studies.utils.sequence_dataset import prepare_fold_sequence_stores

    df, train_mask, val_mask, val_start_ts, _ = _synthetic_fold_df(
        train_end="2021-03-31",
        val_start="2021-04-01",
        val_end="2021-06-30",
    )
    missing_date = pd.Timestamp("2020-10-15")
    keep = ~((df["symbol"] == "S0") & (df["timestamp"] == missing_date))
    df = df.loc[keep].reset_index(drop=True)
    train_mask = train_mask.loc[keep].reset_index(drop=True)
    val_mask = val_mask.loc[keep].reset_index(drop=True)
    lookback = 20

    train_store, _, _ = prepare_fold_sequence_stores(
        df,
        train_mask=train_mask,
        val_mask=val_mask,
        feature_names=["feat0", "feat1"],
        label_col="y",
        date_col="timestamp",
        entity_col="symbol",
        lookback=lookback,
        val_start=val_start_ts,
    )

    calendar = pd.Index(sorted(df["timestamp"].unique()))
    for symbol_id, end_idx in zip(train_store.symbol_idx, train_store.end_idx, strict=True):
        timestamps = train_store.timestamps[int(symbol_id)]
        window = timestamps[int(end_idx) - lookback : int(end_idx) + 1]
        positions = calendar.get_indexer(window)
        assert np.all(np.diff(positions) == 1)


def test_window_time_axis_is_regular_across_a_missing_panel_bar():
    from case_studies.utils.sequence_dataset import prepare_fold_sequence_stores

    dates = pd.date_range("2021-01-01", periods=100, freq="8h", tz="UTC")
    missing_date = dates[40]
    rows = [
        {
            "symbol": symbol,
            "timestamp": timestamp,
            "feat0": float(i),
            "y": float(i),
        }
        for symbol in ("S0", "S1")
        for i, timestamp in enumerate(dates)
        if timestamp != missing_date
    ]
    df = pd.DataFrame(rows)
    train_mask = df["timestamp"] < dates[75]
    val_mask = df["timestamp"] >= dates[75]
    lookback = 12

    train_store, _, _ = prepare_fold_sequence_stores(
        df,
        train_mask=train_mask,
        val_mask=val_mask,
        feature_names=["feat0"],
        label_col="y",
        date_col="timestamp",
        entity_col="symbol",
        lookback=lookback,
        val_start=dates[75],
    )

    cadence = np.timedelta64(8, "h")
    for symbol_id, end_idx in zip(train_store.symbol_idx, train_store.end_idx, strict=True):
        timestamps = train_store.timestamps[int(symbol_id)]
        window = timestamps[int(end_idx) - lookback : int(end_idx) + 1]
        assert np.all(np.diff(window) == cadence)


def test_weekday_intraday_windows_reject_a_panel_wide_missing_bar():
    from case_studies.utils.sequence_dataset import prepare_fold_sequence_stores

    session_days = pd.date_range("2021-01-04", periods=4, freq="B")
    dates = pd.DatetimeIndex(
        [
            day + pd.Timedelta(hours=9, minutes=30) + pd.Timedelta(minutes=15 * slot)
            for day in session_days
            for slot in range(26)
        ]
    )
    missing_date = session_days[1] + pd.Timedelta(hours=10)
    rows = [
        {
            "symbol": symbol,
            "timestamp": timestamp,
            "feat0": float(i),
            "y": float(i),
        }
        for symbol in ("S0", "S1")
        for i, timestamp in enumerate(dates)
        if timestamp != missing_date
    ]
    df = pd.DataFrame(rows)
    train_mask = df["timestamp"].dt.normalize() < session_days[3]
    val_mask = df["timestamp"].dt.normalize() == session_days[3]
    lookback = 2

    train_store, _, _ = prepare_fold_sequence_stores(
        df,
        train_mask=train_mask,
        val_mask=val_mask,
        feature_names=["feat0"],
        label_col="y",
        date_col="timestamp",
        entity_col="symbol",
        lookback=lookback,
        val_start=session_days[3] + pd.Timedelta(hours=9, minutes=30),
        calendar_id="NYSE",
    )

    complete_positions = dates.get_indexer
    crossed_session = False
    for symbol_id, end_idx in zip(train_store.symbol_idx, train_store.end_idx, strict=True):
        timestamps = train_store.timestamps[int(symbol_id)]
        window = timestamps[int(end_idx) - lookback : int(end_idx) + 1]
        assert np.all(np.diff(complete_positions(window)) == 1)
        crossed_session |= len(pd.DatetimeIndex(window).normalize().unique()) > 1
    assert crossed_session


def test_monthly_period_numbers_preserve_gaps_at_millisecond_resolution():
    from case_studies.utils.sequence_dataset import _sequence_period_numbers

    timestamps = pd.Series(
        np.asarray(["2021-01-31", "2021-02-28", "2021-04-30"], dtype="datetime64[ms]")
    )

    periods = _sequence_period_numbers(timestamps)

    assert np.diff(periods).tolist() == [1, 2]


def test_daily_period_numbers_use_the_declared_market_calendar():
    from case_studies.utils.sequence_dataset import _sequence_period_numbers

    around_holiday = pd.Series(
        pd.to_datetime(["2022-06-29", "2022-06-30", "2022-07-01", "2022-07-05", "2022-07-06"])
    )
    missing_session = pd.Series(
        pd.to_datetime(["2022-06-29", "2022-06-30", "2022-07-01", "2022-07-06", "2022-07-07"])
    )

    observed = _sequence_period_numbers(around_holiday, calendar_id="NYSE")
    missing = _sequence_period_numbers(missing_session, calendar_id="NYSE")

    assert np.diff(observed).tolist() == [1, 1, 1, 1]
    assert np.diff(missing).tolist() == [1, 1, 2, 1]


def test_sequence_period_cache_is_recomputed_for_a_declared_calendar():
    from case_studies.utils.sequence_dataset import prepare_fold_sequence_stores

    dates = pd.to_datetime(["2022-06-30", "2022-07-01", "2022-07-06", "2022-07-07"])
    df = pd.DataFrame(
        [
            {"symbol": symbol, "timestamp": timestamp, "feat0": float(i), "y": float(i)}
            for symbol in ("S0", "S1")
            for i, timestamp in enumerate(dates)
        ]
    )
    train_mask = df["timestamp"] <= dates[2]
    val_mask = df["timestamp"] == dates[3]
    kwargs = {
        "train_mask": train_mask,
        "val_mask": val_mask,
        "feature_names": ["feat0"],
        "label_col": "y",
        "date_col": "timestamp",
        "entity_col": "symbol",
        "lookback": 1,
        "val_start": dates[3],
    }

    fallback_train, _, _ = prepare_fold_sequence_stores(df, **kwargs)
    calendar_train, _, _ = prepare_fold_sequence_stores(df, calendar_id="NYSE", **kwargs)

    assert fallback_train.n_sequences == 4
    assert calendar_train.n_sequences == 2


def test_priming_includes_label_buffer_gap_rows():
    from case_studies.utils.sequence_dataset import prepare_fold_sequence_stores

    train_end = pd.Timestamp("2020-12-30")
    df, train_mask, val_mask, val_start_ts, _ = _synthetic_fold_df(
        train_end=str(train_end.date()),
        val_start="2021-01-04",
    )
    gap_mask = (df["timestamp"] > train_end) & (df["timestamp"] < val_start_ts) & ~train_mask
    assert gap_mask.any()
    lookback = 20

    _, val_store, _ = prepare_fold_sequence_stores(
        df,
        train_mask=train_mask,
        val_mask=val_mask,
        feature_names=["feat0", "feat1"],
        label_col="y",
        date_col="timestamp",
        entity_col="symbol",
        lookback=lookback,
        val_start=val_start_ts,
    )

    for symbol_id in range(val_store.n_symbols):
        entity = val_store.entities[symbol_id]
        end_positions = val_store.end_idx[val_store.symbol_idx == symbol_id]
        first_end = int(end_positions.min())
        last_context = pd.Timestamp(val_store.timestamps[symbol_id][first_end - 1])
        expected_context = pd.Timestamp(
            df.loc[(df["symbol"] == entity) & (df["timestamp"] < val_start_ts), "timestamp"].max()
        )
        assert last_context == expected_context
        assert last_context > train_end


def _strictly_positive_fold_df(
    *,
    missing_symbol: str = "S0",
    n_symbols: int = 3,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Timestamp]:
    # 中文说明
    # 一个 `feat0` 观测值均为正、但有一个标的完全缺失该特征的面板。
    #
    # 模型估计的特征就具有这种数据形式：`garch_cond_vol` 是条件波动率，因此零低于它的所有可能取值，而在逐步估计过程中被跳过的标的完全没有估计值。
    """A panel whose `feat0` is strictly positive and missing for one symbol.

    This is the shape a model-based feature has: `garch_cond_vol` is a
    conditional volatility, so zero is below every value it can take, and a
    symbol the walk skipped has no estimate at all.
    """
    df, train_mask, val_mask, val_start_ts, _ = _synthetic_fold_df(n_symbols=n_symbols)
    df = df.assign(feat0=df["feat0"].abs() + 1.0)
    df.loc[df["symbol"] == missing_symbol, "feat0"] = np.nan
    return df, train_mask, val_mask, val_start_ts


def test_missing_feature_is_imputed_at_the_training_mean_not_below_the_minimum():
    # 中文说明
    # 模型必须把没有估计值的标的视为处于平均水平，而非极端水平。
    #
    # 在拟合标准化器之前填充原始数组，会将 0.0 填入一个严格为正的特征。标准化后，该填充值低于所有标准化观测值，于是模型会把被跳过的标的视为在其整个历史期内都是面板中波动最小的标的。
    """A symbol with no estimate must read as average, not as the extreme.

    Filling the raw array before the scaler is fitted puts a 0.0 into a
    strictly positive feature, which lands below its observed minimum once
    standardized - the skipped symbol is then presented to the model as the
    calmest name in the panel for its whole history.
    """
    df, train_mask, val_mask, val_start_ts = _strictly_positive_fold_df()

    train_store, _, _ = prepare_fold_sequence_stores(
        df,
        train_mask=train_mask,
        val_mask=val_mask,
        feature_names=["feat0", "feat1"],
        label_col="y",
        date_col="timestamp",
        entity_col="symbol",
        lookback=20,
        val_start=val_start_ts,
    )

    missing_idx = train_store.entities.index("S0")
    missing_column = train_store.features[missing_idx][:, 0]
    assert np.all(missing_column == 0.0), (
        "the skipped symbol's normalized feature is not the training mean; "
        f"it ranges {missing_column.min()} to {missing_column.max()} standard deviations"
    )


def test_training_statistics_ignore_rows_with_no_observation():
    # 中文说明
    # 均值和尺度反映的是有观测值的数据行，不包括用填充值补齐的行。
    """The mean and scale describe the observed rows, not the filled ones."""
    df, train_mask, val_mask, val_start_ts = _strictly_positive_fold_df()

    train_store, _, _ = prepare_fold_sequence_stores(
        df,
        train_mask=train_mask,
        val_mask=val_mask,
        feature_names=["feat0", "feat1"],
        label_col="y",
        date_col="timestamp",
        entity_col="symbol",
        lookback=20,
        val_start=val_start_ts,
    )

    observed = df.loc[train_mask & df["feat0"].notna(), "feat0"].to_numpy(dtype=np.float64)
    assert train_store.feature_mean is not None
    assert train_store.feature_scale is not None
    np.testing.assert_allclose(train_store.feature_mean[0], observed.mean(), rtol=1e-4)
    np.testing.assert_allclose(train_store.feature_scale[0], observed.std(), rtol=1e-4)


def test_an_infinity_does_not_reach_the_training_statistics():
    # 中文说明
    # `np.nan_to_num` 默认将 posinf 映射为 float32 的最大值。
    #
    # 训练折中只要有一个这样的值，就会主导所有标的共用的该特征均值和尺度，因此必须将无穷值视为缺失观测，不能把它当作极大的观测值。
    """`np.nan_to_num` maps posinf to the float32 maximum by default.

    One such value in a training fold would set that feature's mean and scale
    for every symbol, so an infinity has to be treated as a missing
    observation rather than as a very large one.
    """
    df, train_mask, val_mask, val_start_ts = _strictly_positive_fold_df(missing_symbol="S0")
    finite_rows = df.index[(df["symbol"] == "S1") & train_mask]
    df.loc[finite_rows[0], "feat0"] = np.inf

    train_store, _, _ = prepare_fold_sequence_stores(
        df,
        train_mask=train_mask,
        val_mask=val_mask,
        feature_names=["feat0", "feat1"],
        label_col="y",
        date_col="timestamp",
        entity_col="symbol",
        lookback=20,
        val_start=val_start_ts,
    )

    assert train_store.feature_mean is not None
    assert train_store.feature_mean[0] < 10.0, (
        f"an infinity reached the training mean: {train_store.feature_mean[0]}"
    )
    for feats in train_store.features:
        assert np.all(np.isfinite(feats)), "a non-finite value survived normalization"


def _panel_with_missing(dates, symbol_gaps, *, feature_names=("feat0",)):
    # 中文说明
    # 面板覆盖 `dates` 中的日期，`symbol_gaps` 将每个标的映射到该标的缺失的日期。
    """Panel over `dates`; `symbol_gaps` maps a symbol to the dates it lacks."""
    rows = [
        {
            "symbol": symbol,
            "timestamp": timestamp,
            "y": float(i % 7) - 3.0,
            **{name: float(i) + j for j, name in enumerate(feature_names)},
        }
        for symbol, gaps in symbol_gaps.items()
        for i, timestamp in enumerate(dates)
        if timestamp not in gaps
    ]
    return pd.DataFrame(rows)


def _train_store(df, *, lookback, val_start, feature_names=("feat0",), **kwargs):
    from case_studies.utils.sequence_dataset import prepare_fold_sequence_stores

    train_store, _, _ = prepare_fold_sequence_stores(
        df,
        train_mask=df["timestamp"] < val_start,
        val_mask=df["timestamp"] >= val_start,
        feature_names=list(feature_names),
        label_col="y",
        date_col="timestamp",
        entity_col="symbol",
        lookback=lookback,
        val_start=val_start,
        **kwargs,
    )
    return train_store


def test_a_window_survives_a_single_absent_period_and_records_it():
    # 中文说明
    # 缺失一个交易日不再导致随后的 `lookback` 个窗口被丢弃。
    #
    # 旧规则会剔除所有跨越缺失时段的窗口，因此，一个缺失了 4% 交易日的标的失去了大部分窗口。现在，窗口会为缺失时段保留一个单元格，并将其标记为未观测。
    """One absent session no longer discards the next `lookback` windows.

    The old rule rejected every window crossing an absent period, so a symbol
    missing 4% of its sessions lost most of its windows. The window now keeps a
    cell for the absent period and marks it unobserved.
    """
    dates = pd.date_range("2021-01-01", periods=200, freq="B")
    gap = dates[100]
    df = _panel_with_missing(dates, {"S0": {gap}, "S1": set()})
    lookback = 20
    store = _train_store(df, lookback=lookback, val_start=dates[180])

    s0 = store.entities.index("S0")
    windows_spanning_gap = [
        int(end)
        for sym, end in zip(store.symbol_idx, store.end_idx, strict=True)
        if int(sym) == s0
        and store.timestamps[s0][int(end) - lookback] <= gap <= store.timestamps[s0][int(end)]
    ]
    assert windows_spanning_gap, "no accepted window spans the absent session"

    observed_channel = store.features[s0][:, -2]
    gap_cell = int(np.searchsorted(store.timestamps[s0], np.datetime64(gap, "ns")))
    assert observed_channel[gap_cell] == 0.0, "the absent cell is not marked unobserved"
    assert observed_channel.sum() == len(observed_channel) - 1, (
        "cells other than the absent session were marked unobserved"
    )


def test_a_window_missing_more_than_the_declared_fraction_is_rejected():
    # 中文说明
    # 窗口中已观测时段的占比低于下限时，该窗口不符合使用条件。
    """A window whose observed share falls below the floor is not eligible."""
    dates = pd.date_range("2021-01-01", periods=200, freq="B")
    lookback = 20
    # 凡是覆盖这三个缺失交易日的窗口，其观测占比均为 17/20 = 0.85 < 0.90。
    gaps = {dates[100], dates[102], dates[104]}
    df = _panel_with_missing(dates, {"S0": gaps, "S1": set()})
    store = _train_store(df, lookback=lookback, val_start=dates[180])

    s0 = store.entities.index("S0")
    stamps = store.timestamps[s0]
    for sym, end in zip(store.symbol_idx, store.end_idx, strict=True):
        if int(sym) != s0:
            continue
        end = int(end)
        covered = sum(
            1 for g in gaps if stamps[end - lookback] <= np.datetime64(g, "ns") < stamps[end]
        )
        assert covered < 3, (
            f"window ending {stamps[end]} covers all three absent sessions "
            "and should have failed the observed-fraction floor"
        )


def test_one_long_outage_is_rejected_where_the_same_count_scattered_is_not():
    # 中文说明
    # 观测占比下限无法约束连续缺失的长度。
    #
    # 回看长度为 60 时，0.90 的观测占比下限允许六个单元格缺失。六次零散的缺失反映标的报价稀疏，连续六次缺失则意味着报价中断，模型会把窗口的六分之一读作一整段虚构的数据。（译注：原文写作“六分之一”，按本段给出的数字计算，6/60 实为十分之一。）
    """The consecutive bound is what the fraction floor cannot express.

    At lookback 60 a 0.90 floor admits six absent cells. Six scattered absences
    are a thinly quoted symbol; six in a row is an outage, and the model would
    read a sixth of the window as one continuous fabrication.
    """
    dates = pd.date_range("2021-01-01", periods=400, freq="B")
    lookback = 60
    run = set(dates[200:206])  # 连续缺失六期
    scattered = {dates[200], dates[210], dates[220], dates[230], dates[240], dates[250]}

    outage = _train_store(
        _panel_with_missing(dates, {"S0": run, "S1": set()}),
        lookback=lookback,
        val_start=dates[380],
    )
    thin = _train_store(
        _panel_with_missing(dates, {"S0": scattered, "S1": set()}),
        lookback=lookback,
        val_start=dates[380],
    )

    def spanning(store, absent):
        sid = store.entities.index("S0")
        stamps = store.timestamps[sid]
        first = np.datetime64(min(absent), "ns")
        last = np.datetime64(max(absent), "ns")
        return sum(
            1
            for sym, end in zip(store.symbol_idx, store.end_idx, strict=True)
            if int(sym) == sid and stamps[int(end) - lookback] <= first and last < stamps[int(end)]
        )

    assert spanning(outage, run) == 0, "a six-period outage was admitted"
    assert spanning(thin, scattered) > 0, (
        "six scattered absences were rejected; the fraction floor admits them"
    )


def test_staleness_counts_periods_since_the_last_real_observation():
    dates = pd.date_range("2021-01-01", periods=200, freq="B")
    gaps = {dates[100], dates[101]}
    df = _panel_with_missing(dates, {"S0": gaps, "S1": set()})
    store = _train_store(df, lookback=20, val_start=dates[180])

    s0 = store.entities.index("S0")
    stamps = store.timestamps[s0]
    staleness = store.features[s0][:, -1]
    first_gap = int(np.searchsorted(stamps, np.datetime64(dates[100], "ns")))
    assert staleness[first_gap - 1] == 0.0
    assert staleness[first_gap] == 1.0
    assert staleness[first_gap + 1] == 2.0
    assert staleness[first_gap + 2] == 0.0, "staleness did not reset on the next real row"


def test_no_prediction_is_emitted_at_an_inserted_cell():
    # 中文说明
    # 插入单元格仅用于保持时间轴规整，绝不在这些位置进行预测评分。
    """Inserted cells exist to keep the time axis regular, never to be scored."""
    dates = pd.date_range("2021-01-01", periods=200, freq="B")
    gaps = {dates[100], dates[140]}
    df = _panel_with_missing(dates, {"S0": gaps, "S1": set()})
    store = _train_store(df, lookback=20, val_start=dates[180])

    s0 = store.entities.index("S0")
    absent = {np.datetime64(g, "ns") for g in gaps}
    scored = {
        store.timestamps[s0][int(end)]
        for sym, end in zip(store.symbol_idx, store.end_idx, strict=True)
        if int(sym) == s0
    }
    assert scored, "S0 produced no windows at all"
    assert not (scored & absent), f"windows are scored at inserted cells {sorted(scored & absent)}"


class TestTheDeclaredWindowStride:
    # 中文说明
    # `train_sequence_stride` 指定训练窗口的采样间隔，窗口数量随之确定。
    #
    # 另一种方式是使用 `max_train_sequences` 固定总数并据此推算间隔，因此两个长度不同的折会得到不同的采样间隔。在纳斯达克的分钟级面板上，750,000 个窗口的预算意味着每 5.4 分钟抽取一个窗口，而标签的时间跨度为 15 分钟，因此相邻窗口的标签时段相互重叠。
    """`train_sequence_stride` spaces the training windows; the count follows.

    `max_train_sequences` is the other form: it fixes the total and derives the spacing,
    so two folds of different length get different spacing. On nasdaq's minute panel the
    750,000-window budget drew one window every 5.4 minutes against a 15-minute label, so
    consecutive windows carried overlapping labels.
    """

    @staticmethod
    def _sample(counts, *, stride=0, max_sequences=0):
        from case_studies.utils.sequence_dataset import _sample_sequence_positions

        return _sample_sequence_positions(np.asarray(counts, dtype=np.int64), max_sequences, stride)

    def test_a_stride_takes_every_nth_endpoint_of_each_symbol(self):
        [offsets] = self._sample([100], stride=15)
        assert offsets.tolist() == list(range(0, 100, 15))

    def test_the_count_follows_the_stride_and_differs_between_folds(self):
        # 中文说明
        # 固定数量的方式无法保证两个折具有相同的采样间隔。
        """The property the count form cannot have: the same spacing in both folds."""
        long_fold, short_fold = (
            self._sample([4_066_041], stride=15),
            self._sample([3_997_571], stride=15),
        )
        assert len(long_fold[0]) == 271_070
        assert len(short_fold[0]) == 266_505
        assert np.diff(long_fold[0]).max() == np.diff(short_fold[0]).max() == 15

    def test_a_symbol_shorter_than_the_stride_keeps_its_first_window(self):
        # 中文说明
        # 按步长采样绝不会将任何标的剔出标的池。
        """Striding never drops a symbol from the universe."""
        offsets = self._sample([3, 1, 0], stride=15)
        assert offsets[0].tolist() == [0]
        assert offsets[1] is None  # 只有一个端点，全部保留
        assert offsets[2] is None  # 没有可选取的端点

    def test_no_stride_leaves_the_count_form_untouched(self):
        assert self._sample([100, 100], stride=0, max_sequences=0) == [None, None]
        capped = self._sample([100, 100], stride=0, max_sequences=50)
        assert sum(len(o) for o in capped) == 50

    def test_the_stride_wins_over_a_count_because_a_run_declares_one_or_the_other(self):
        # 中文说明
        # `resolve_dl_train_sequence_stride` 不允许同时指定步长和数量，此处测试采样器对这种情况的处理。
        """`resolve_dl_train_sequence_stride` refuses both; this is the sampler's half."""
        [offsets] = self._sample([100], stride=15, max_sequences=90)
        assert offsets.tolist() == list(range(0, 100, 15))
