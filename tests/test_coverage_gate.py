# 中文说明
# 覆盖率检查以声明的范围为参照，独立核对结果。
#
# 先前的三项防护都是相对检查：``full_coverage_prediction_sql`` 只保留 ``ic_n_days`` 达到模型族最大值的行；期间数比较不同回测之间的观测数；``rank_returns_on_common_support`` 取两项结果的交集。若同一问题以相同方式影响所有候选，它们都无法察觉。过期的折、没对齐的边界，或回测上游的一次联结，恰好都会这样影响整个候选集。
#
# 因此本组测试覆盖的是绝对范围错误：已经声明的折缺失、未经声明的折出现、折内某个交易时段没有数据行，以及最重要的一种情形：检查无法执行时，不能将其标为通过。
"""The coverage gate compares against the declaration, not against the other results.

The three guards that existed before it are all relative - ``full_coverage_prediction_sql``
keeps rows whose ``ic_n_days`` ties the family maximum, the period counts compare one
backtest's observation count with another's, and ``rank_returns_on_common_support``
intersects what two results share. None of them can see a failure that moves every peer
the same way, which is exactly what a stale fold, a boundary that does not line up, or a
join upstream of the backtest produces.

These tests are therefore about the absolute cases: a fold that is declared and absent, a
fold that is present and undeclared, an interior session with no row, and - the one that
matters most - a check that cannot run must not read as a pass.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl
import pytest

from case_studies.utils.coverage import (
    CoverageError,
    check_backtest_input_coverage,
    check_prediction_coverage,
    declared_sessions,
)

LABEL = "fwd_ret_1d"
FOLDS = [
    {"fold": 1, "val_start": dt.date(2020, 1, 6), "val_end": dt.date(2020, 1, 10)},
    {"fold": 0, "val_start": dt.date(2020, 1, 13), "val_end": dt.date(2020, 1, 17)},
]
# 两周各有五个交易时段，中间的周末不属于任何折，也不算缺口，因为该处既未声明交易时段，时间轴上也没有时段。
SESSIONS = [dt.datetime(2020, 1, d, 16, 0) for d in (6, 7, 8, 9, 10, 13, 14, 15, 16, 17)]


@pytest.fixture
def case_dir(tmp_path: Path) -> Path:
    labels = tmp_path / "labels"
    labels.mkdir(parents=True)
    pl.DataFrame(
        [
            {"timestamp": ts, "symbol": sym, LABEL: 0.01 * i}
            for i, ts in enumerate(SESSIONS)
            for sym in ("AAA", "BBB", "CCC")
        ]
    ).write_parquet(labels / f"{LABEL}.parquet")
    return tmp_path


@pytest.fixture(autouse=True)
def declared(monkeypatch):
    # 中文说明
    # 声明上述各折，不设留出期，因此这里的留出边界隔离规则无需执行任何剔除。
    """Declare the folds above, and no holdout, so the seal is a no-op here."""
    import case_studies.utils.cv_window as cv_window

    monkeypatch.setattr(cv_window, "fold_boundaries", lambda cs, label: list(FOLDS))
    monkeypatch.setattr(cv_window, "_holdout_window", lambda cs: None)


def _frame(sessions=SESSIONS, folds=None) -> pl.DataFrame:
    fold_of = folds or (lambda ts: 1 if ts.day <= 10 else 0)
    return pl.DataFrame(
        [
            {"timestamp": ts, "symbol": sym, "fold_id": fold_of(ts), "prediction": 0.5}
            for ts in sessions
            for sym in ("AAA", "BBB")
        ]
    )


def test_declared_sessions_are_the_axis_inside_each_fold(case_dir):
    sessions = declared_sessions("cs", LABEL, case_dir=case_dir)
    assert sorted(sessions) == [0, 1]
    assert len(sessions[1]) == 5
    assert len(sessions[0]) == 5
    assert sessions[1][0].day == 6
    assert sessions[0][-1].day == 17


def test_complete_frame_passes(case_dir):
    report = check_prediction_coverage(_frame(), "cs", LABEL, case_dir=case_dir)
    assert report.complete
    assert report.expected_sessions == 10
    assert report.observed_sessions == 10


def test_a_dropped_fold_is_caught(case_dir):
    # 中文说明
    # 加密资产案例：上游联结移除了一个折的所有时间戳。
    """The crypto case: a join upstream removes every timestamp of one fold."""
    survivors = [ts for ts in SESSIONS if ts.day > 10]
    with pytest.raises(CoverageError) as excinfo:
        check_backtest_input_coverage(_frame(survivors), "cs", LABEL, case_dir=case_dir)
    message = str(excinfo.value)
    assert "missing_fold" in message
    assert "5 of 5 declared sessions absent" in message


def test_a_frame_with_no_prediction_column_is_not_a_prediction_set(case_dir):
    # 中文说明
    # `check_prediction_coverage` 曾将有行就当作有预测，导致只有交易时段时间轴的数据也能通过。
    """`check_prediction_coverage` read a row as a prediction, so a bare session axis passed."""
    frame = _frame().drop("prediction")
    with pytest.raises(CoverageError) as excinfo:
        check_prediction_coverage(frame, "cs", LABEL, case_dir=case_dir)
    assert "no prediction column" in str(excinfo.value)


def test_a_backtest_input_frame_still_needs_no_score_column(case_dir):
    # 中文说明
    # 要求施加在预测检查的入口，`_coverage` 本身供多种检查共用。
    """The requirement sits on the prediction entry point; `_coverage` is shared."""
    report = check_backtest_input_coverage(
        _frame().drop("prediction"), "cs", LABEL, case_dir=case_dir
    )
    assert report.complete


def test_all_null_predictions_do_not_read_as_coverage(case_dir):
    frame = _frame().with_columns(pl.lit(None, dtype=pl.Float64).alias("prediction"))
    with pytest.raises(CoverageError) as excinfo:
        check_prediction_coverage(frame, "cs", LABEL, case_dir=case_dir)
    assert "no predictions" in str(excinfo.value)


def test_non_finite_predictions_do_not_read_as_coverage(case_dir):
    # 中文说明
    # NaN 和无穷大虽然不为 null，却不能参与有意义的排序，因此不能算作决策。
    """NaN and infinity are non-null and rank against nothing; they are not decisions."""
    for value in (float("nan"), float("inf"), float("-inf")):
        frame = _frame().with_columns(pl.lit(value, dtype=pl.Float64).alias("prediction"))
        with pytest.raises(CoverageError) as excinfo:
            check_prediction_coverage(frame, "cs", LABEL, case_dir=case_dir)
        assert "no finite value" in str(excinfo.value)


def test_a_session_whose_predictions_are_all_nan_counts_as_missing(case_dir):
    frame = _frame().with_columns(
        pl.when(pl.col("timestamp").dt.day() == 8)
        .then(float("nan"))
        .otherwise(pl.col("prediction"))
        .alias("prediction")
    )
    with pytest.raises(CoverageError) as excinfo:
        check_prediction_coverage(frame, "cs", LABEL, case_dir=case_dir)
    assert "1 of 5 declared sessions absent" in str(excinfo.value)


def test_an_integer_score_column_needs_only_to_be_non_null(case_dir):
    # 中文说明
    # `is_finite` 仅对浮点列有定义，其他类型使用非空条件。
    """`is_finite` is undefined off a float column, so the condition there is non-null."""
    frame = _frame().with_columns(pl.col("prediction").cast(pl.Int64).alias("prediction"))
    assert check_prediction_coverage(frame, "cs", LABEL, case_dir=case_dir).complete


def test_a_session_whose_predictions_are_all_null_counts_as_missing(case_dir):
    frame = _frame().with_columns(
        pl.when(pl.col("timestamp").dt.day() == 8)
        .then(None)
        .otherwise(pl.col("prediction"))
        .alias("prediction")
    )
    with pytest.raises(CoverageError) as excinfo:
        check_prediction_coverage(frame, "cs", LABEL, case_dir=case_dir)
    assert "1 of 5 declared sessions absent" in str(excinfo.value)


def test_a_single_missing_interior_session_is_caught(case_dir):
    survivors = [ts for ts in SESSIONS if ts.day != 8]
    with pytest.raises(CoverageError) as excinfo:
        check_prediction_coverage(_frame(survivors), "cs", LABEL, case_dir=case_dir)
    assert "1 of 5 declared sessions absent" in str(excinfo.value)


def test_a_stale_fold_id_is_caught(case_dir):
    # 中文说明
    # 当前 setup.yaml 没有声明的折，是以往遗留的数据。
    """A fold the current setup.yaml does not declare is a leftover, not a bonus."""
    frame = _frame(folds=lambda ts: 7 if ts.day == 6 else (1 if ts.day <= 10 else 0))
    with pytest.raises(CoverageError) as excinfo:
        check_prediction_coverage(frame, "cs", LABEL, case_dir=case_dir)
    assert "undeclared_fold" in str(excinfo.value)


def test_timestamps_outside_their_declared_fold_are_caught(case_dir):
    # 中文说明
    # 若折 1 的记录带有折 0 的日期，说明折边界没有对齐。
    """Fold 1's rows carrying fold 0's dates is a boundary that did not line up."""
    frame = _frame(folds=lambda ts: 1)
    with pytest.raises(CoverageError) as excinfo:
        check_prediction_coverage(frame, "cs", LABEL, case_dir=case_dir)
    message = str(excinfo.value)
    assert "out_of_window" in message
    assert "missing_fold" in message


def test_report_without_raising_still_reports_the_gaps(case_dir):
    survivors = [ts for ts in SESSIONS if ts.day != 8]
    report = check_prediction_coverage(
        _frame(survivors), "cs", LABEL, case_dir=case_dir, raise_on_gap=False
    )
    assert not report.complete
    assert [gap.kind for gap in report.gaps] == ["missing_sessions"]
    assert report.gaps[0].n == 1


def test_an_empty_frame_raises_rather_than_passing_vacuously(case_dir):
    with pytest.raises(CoverageError, match="must not read as a pass"):
        check_prediction_coverage(_frame([]), "cs", LABEL, case_dir=case_dir)


def test_a_missing_label_artifact_raises_rather_than_passing(tmp_path):
    with pytest.raises(CoverageError, match="does not exist"):
        check_prediction_coverage(_frame(), "cs", LABEL, case_dir=tmp_path)


def test_undeclared_folds_raise_rather_than_passing(case_dir, monkeypatch):
    import case_studies.utils.cv_window as cv_window

    monkeypatch.setattr(cv_window, "fold_boundaries", lambda cs, label: None)
    with pytest.raises(CoverageError, match="no CV fold boundaries"):
        check_prediction_coverage(_frame(), "cs", LABEL, case_dir=case_dir)


def test_a_frame_with_no_time_column_raises(case_dir):
    frame = pl.DataFrame({"symbol": ["AAA"], "prediction": [0.1]})
    with pytest.raises(CoverageError, match="no time column"):
        check_prediction_coverage(frame, "cs", LABEL, case_dir=case_dir)


def test_sessions_no_fold_declares_are_reported(case_dir, monkeypatch):
    # 中文说明
    # 两个折之间存在缺口，而时间轴在这段区间内实际包含交易时段。
    """A hole between two folds that the axis does have sessions in."""
    import case_studies.utils.cv_window as cv_window

    monkeypatch.setattr(
        cv_window,
        "fold_boundaries",
        lambda cs, label: [
            {"fold": 1, "val_start": dt.date(2020, 1, 6), "val_end": dt.date(2020, 1, 8)},
            {"fold": 0, "val_start": dt.date(2020, 1, 13), "val_end": dt.date(2020, 1, 17)},
        ],
    )
    frame = _frame([ts for ts in SESSIONS if ts.day not in (9, 10)])
    with pytest.raises(CoverageError) as excinfo:
        check_prediction_coverage(frame, "cs", LABEL, case_dir=case_dir)
    assert "belong to no declared fold" in str(excinfo.value)


def test_the_seal_shortens_the_last_fold_when_the_horizon_is_intraday(case_dir, monkeypatch):
    # 中文说明
    # 以日期为粒度声明 8 小时标签，会把不应纳入的时段也声明为有效。
    #
    # 留出期从 2020-01-20 开始，之前最后一个交易时段的 8h 结果到 2020-01-20 00:00 才实现，已进入留出窗口。隔离规则会剔除它，而粒度仅到日期、值为 2020-01-17 的 ``val_end`` 无法做到这一点。
    """An 8-hourly label cannot be declared at date granularity without over-declaring.

    The last session before a holdout that starts on 2020-01-20 has its 8h outcome at
    2020-01-20 00:00, which is inside the holdout. The seal removes it; a date-granular
    ``val_end`` of 2020-01-17 cannot.
    """
    import case_studies.utils.cv_window as cv_window
    import utils.artifact_specs as artifact_specs

    intraday = [dt.datetime(2020, 1, d, h) for d in (16, 17) for h in (0, 8, 16)]
    labels = case_dir / "labels"
    pl.DataFrame(
        [{"timestamp": ts, "symbol": "AAA", LABEL: 0.01} for ts in intraday]
    ).write_parquet(labels / f"{LABEL}.parquet")

    monkeypatch.setattr(
        cv_window,
        "fold_boundaries",
        lambda cs, label: [
            {"fold": 0, "val_start": dt.date(2020, 1, 16), "val_end": dt.date(2020, 1, 17)}
        ],
    )
    monkeypatch.setattr(
        cv_window, "_holdout_window", lambda cs: (dt.date(2020, 1, 18), dt.date(2020, 1, 31))
    )
    monkeypatch.setattr(artifact_specs, "resolve_label_horizon", lambda cs, label, setup: "8H")
    monkeypatch.setattr(artifact_specs, "resolve_market_semantics", lambda cs, setup: {})
    monkeypatch.setattr(cv_window, "_load_setup_yaml", lambda cs: {})

    sessions = declared_sessions("cs", LABEL, case_dir=case_dir)[0]
    assert sessions[-1] == dt.datetime(2020, 1, 17, 8), sessions
    assert dt.datetime(2020, 1, 17, 16) not in sessions


# --- 首版发布时存在的三项缺陷，每一项都用一个实际存在的不一致情形做过验证。
#
# 原来的测试集让三项缺陷全部通过，因为其两边的夹具都使用无时区时间戳和 fold_id 列，两个产物按构造就一致。但仓库中的真实文件并非如此：crypto_perps_funding 的标签轴为 Datetime('ms','UTC')，预测诊断却不带时区；线性模型与 GBM 的预测折使用 `fold`，不使用 `fold_id`。如果夹具只证明自己的两边一致，就测不出这个问题。


@pytest.fixture
def tz_case_dir(tmp_path: Path) -> Path:
    # 中文说明
    # 以 crypto_perps_funding 实际写入的格式构造带 UTC 时区的标签时间轴。
    """A tz-aware UTC label axis, as crypto_perps_funding actually writes it."""
    labels = tmp_path / "labels"
    labels.mkdir(parents=True)
    pl.DataFrame(
        [
            {"timestamp": ts, "symbol": sym, LABEL: 0.01 * i}
            for i, ts in enumerate(SESSIONS)
            for sym in ("AAA", "BBB", "CCC")
        ]
    ).with_columns(
        pl.col("timestamp").cast(pl.Datetime("ms")).dt.replace_time_zone("UTC")
    ).write_parquet(labels / f"{LABEL}.parquet")
    return tmp_path


def test_a_tz_aware_label_axis_still_matches_a_naive_prediction_frame(tz_case_dir):
    # 中文说明
    # 复现磁盘上确实存在的差别：标签带时区，预测不带。
    #
    # 将两者当作原始对象比较时，带时区的值与无时区的值不会相等，结果使完整预测集被报为缺失了 100% 的交易时段。发生此事的正是模块文档字符串列作设计动因的案例。
    """The exact disagreement on disk: tz-aware labels, tz-naive predictions.

    Compared as raw objects a tz-aware value never equals a naive one, so a complete
    prediction set reported 100% of sessions missing - on the case study the module's
    own docstring cites as its motivating failure.
    """
    report = check_prediction_coverage(
        _frame(), "cs", LABEL, case_dir=tz_case_dir, raise_on_gap=False
    )
    assert report.complete, report.summary()
    assert report.expected_sessions == len(SESSIONS)


def test_a_tz_aware_frame_matches_a_naive_axis_too(case_dir):
    # 中文说明
    # 反方向的不一致也以相同方式失败。
    """The reverse direction, which fails the same way."""
    frame = _frame().with_columns(
        pl.col("timestamp").cast(pl.Datetime("ms")).dt.replace_time_zone("UTC")
    )
    report = check_prediction_coverage(frame, "cs", LABEL, case_dir=case_dir, raise_on_gap=False)
    assert report.complete, report.summary()


def test_a_date_axis_matches_a_datetime_frame(tmp_path):
    # 中文说明
    # 标签列用 Date，数据框用 Datetime，这与日频股票数据的布局相同。
    """A Date label column against a Datetime frame, the daily-equities shape."""
    labels = tmp_path / "labels"
    labels.mkdir(parents=True)
    days = [dt.date(2020, 1, d) for d in (6, 7, 8, 9, 10, 13, 14, 15, 16, 17)]
    pl.DataFrame([{"timestamp": d, "symbol": "AAA", LABEL: 0.01} for d in days]).write_parquet(
        labels / f"{LABEL}.parquet"
    )
    frame = pl.DataFrame(
        [
            {
                "timestamp": dt.datetime(d.year, d.month, d.day),
                "symbol": "AAA",
                "fold_id": 1 if d.day <= 10 else 0,
                "prediction": 0.5,
            }
            for d in days
        ]
    )
    report = check_prediction_coverage(frame, "cs", LABEL, case_dir=tmp_path, raise_on_gap=False)
    assert report.complete, report.summary()


def test_the_fold_checks_run_on_a_fold_schema_frame(case_dir):
    # 中文说明
    # 线性模型和 GBM 的输出将折号列命名为 `fold`。旧实现查找列时只认 `fold_id`。
    #
    # 因此，检查文档字符串所指的那些产物时，旧实现会悄悄跳过条件 (1)。即使产物中有过期的折，检查也会报告通过。
    """`fold`, not `fold_id`, is what the linear and GBM path writes.

    A fold_id-only lookup skipped condition (1) in silence here, so a stale fold on the
    artifacts the docstring sends callers to reported as a clean pass.
    """
    frame = _frame().rename({"fold_id": "fold"}).with_columns(pl.lit(7).alias("fold"))
    with pytest.raises(CoverageError, match="undeclared_fold|stale fold"):
        check_prediction_coverage(frame, "cs", LABEL, case_dir=case_dir)


def test_a_frame_with_no_fold_column_raises_rather_than_passing(case_dir):
    # 中文说明
    # 将本模块开头声明的规则也应用到模块自身。
    """The module's own header rule, applied to the module."""
    frame = _frame().drop("fold_id")
    with pytest.raises(CoverageError, match="no fold column"):
        check_prediction_coverage(frame, "cs", LABEL, case_dir=case_dir)


def test_fold_column_none_asks_for_session_coverage_only(case_dir):
    # 中文说明
    # 调用方可以明确声明退出检查；不能悄无声息地跳过。
    """The explicit opt-out is a decision the caller states, not a silent skip."""
    frame = _frame().drop("fold_id")
    report = check_prediction_coverage(
        frame, "cs", LABEL, case_dir=case_dir, fold_column=None, raise_on_gap=False
    )
    assert report.complete, report.summary()


def test_sessions_outside_every_declared_window_are_a_gap(case_dir):
    # 中文说明
    # `observed_sessions` 过去会计入声明根本没有要求的行。
    """`observed_sessions` used to count rows the declaration never asked for."""
    extra = dt.datetime(2020, 2, 3, 16, 0)
    frame = pl.concat(
        [
            _frame(),
            pl.DataFrame([{"timestamp": extra, "symbol": "AAA", "fold_id": 0, "prediction": 0.5}]),
        ]
    )
    with pytest.raises(CoverageError, match="belong to no declared|outside the declared"):
        check_backtest_input_coverage(frame, "cs", LABEL, case_dir=case_dir)


# 若拿错误标签校验数据框，会报出原本不存在的缺口。`crypto_perps_funding` 的实测中，8 小时标签声明 2,189 个验证时段，24 小时标签声明 2,187 个，因为 2023-12-31 00:00 的决策在 24 小时预测期下到留出期内才实现，因而会被隔离规则剔除。对着主标签（8 小时）去核对 24 小时产物，即使产物正确，也会恰好误报缺少两个时段。频繁误报会让使用者关掉检查。


def test_a_frame_carrying_another_label_is_refused(case_dir):
    frame = _frame().with_columns(pl.lit("fwd_ret_5d").alias("label"))
    with pytest.raises(CoverageError, match="not 'fwd_ret_1d'"):
        check_prediction_coverage(frame, "cs", LABEL, case_dir=case_dir)


def test_a_frame_carrying_the_same_label_passes(case_dir):
    frame = _frame().with_columns(pl.lit(LABEL).alias("label"))
    report = check_prediction_coverage(frame, "cs", LABEL, case_dir=case_dir)
    assert report.complete


def test_a_frame_with_no_label_column_is_checked_as_before(case_dir):
    # 若没有证据可供交叉核验，就跳过此项，不对缺失的证据作断言。
    report = check_prediction_coverage(_frame(), "cs", LABEL, case_dir=case_dir)
    assert report.complete


def test_a_frame_mixing_labels_is_refused(case_dir):
    frame = _frame().with_columns(
        pl.when(pl.col("timestamp").dt.day() <= 10)
        .then(pl.lit(LABEL))
        .otherwise(pl.lit("fwd_ret_5d"))
        .alias("label")
    )
    with pytest.raises(CoverageError, match="fwd_ret_5d"):
        check_prediction_coverage(frame, "cs", LABEL, case_dir=case_dir)


# 构造模型实际读取的面板，使标签轴上的两个时段在面板中缺失，模拟输入数据源中断，但仅根据价格计算的前瞻收益仍能生成。
PANEL = pl.Series("timestamp", [ts for ts in SESSIONS if ts.day not in (8, 15)])


def test_a_model_is_not_asked_to_predict_where_the_panel_gave_it_nothing(case_dir):
    # 中文说明
    # 标签产物声明的某些时段在特征面板中没有数据。
    #
    # 缺少 `decision_axis` 时，检查器会因为模型在看不见数据的日期没有预测而判它不完整，实际暴露的却是输入源的断档。
    """The label artifact declares sessions the feature panel does not have.

    Without `decision_axis` the gate reports the model incomplete for not predicting on
    days it was blind, which is a fact about the feed and not about the model.
    """
    predictions = _frame([ts for ts in SESSIONS if ts.day not in (8, 15)])

    with pytest.raises(CoverageError, match="declared sessions absent"):
        check_prediction_coverage(predictions, "cs", LABEL, case_dir=case_dir)

    report = check_prediction_coverage(
        predictions, "cs", LABEL, case_dir=case_dir, decision_axis=PANEL
    )
    assert report.expected_sessions == 8
    assert report.observed_sessions == 8


def test_the_decision_axis_narrows_the_declaration_and_never_widens_it(case_dir):
    # 中文说明
    # 即使面板中存在某时间戳，只要标签产物没有该时间戳，它仍不属于声明的时段。
    """A timestamp the panel holds and the label artifact does not is still not a session."""
    intruder = dt.datetime(2020, 1, 11, 16, 0)
    assert intruder not in SESSIONS
    wider = pl.Series("timestamp", [*SESSIONS, intruder])

    sessions = declared_sessions("cs", LABEL, case_dir=case_dir, decision_axis=wider)

    assert sum(len(v) for v in sessions.values()) == len(SESSIONS)
    assert all(intruder not in fold for fold in sessions.values())


def test_a_decision_axis_disjoint_from_the_label_artifact_is_refused(case_dir):
    # 中文说明
    # 若两条时间轴毫无交集，应判断使用了错误的轴，不能悄然把预期时段数记为零。
    """Not silently zero sessions: an axis that shares nothing is a wrong axis."""
    elsewhere = pl.Series("timestamp", [dt.datetime(2021, 6, d, 16, 0) for d in (1, 2, 3)])

    with pytest.raises(CoverageError, match="share no timestamp"):
        declared_sessions("cs", LABEL, case_dir=case_dir, decision_axis=elsewhere)


def test_the_gap_between_folds_is_read_on_the_decision_axis_too(case_dir, monkeypatch):
    # 中文说明
    # 两个折之间的数据源中断，与单个折没有覆盖其所声明时段是不同的问题。
    #
    # 对本夹具而言，两折之间的周末本就没有交易时段，折间检查因此不报告缺口。进一步在该处声明一个时段却不向面板提供它，是为了确认检查能识别这类情况：标签产物虽然有一行，却没有任何模型可以在那时决策。
    """An outage between two folds is not a fold that failed to account for its sessions.

    The weekend between the two folds carries no sessions, so the between-fold check is silent
    on this fixture. Declaring a session there and withholding it from the panel is what the
    check has to see through: the label artifact has a row nothing could have decided at.
    """
    weekend = dt.datetime(2020, 1, 11, 16, 0)
    labels = case_dir / "labels"
    pl.DataFrame(
        [
            {"timestamp": ts, "symbol": sym, LABEL: 0.01 * i}
            for i, ts in enumerate([*SESSIONS, weekend])
            for sym in ("AAA", "BBB", "CCC")
        ]
    ).write_parquet(labels / f"{LABEL}.parquet")

    with pytest.raises(CoverageError, match="belong to no declared fold"):
        check_prediction_coverage(_frame(), "cs", LABEL, case_dir=case_dir)

    report = check_prediction_coverage(
        _frame(),
        "cs",
        LABEL,
        case_dir=case_dir,
        decision_axis=pl.Series("timestamp", SESSIONS),
    )
    assert report.expected_sessions == len(SESSIONS)


def test_a_declared_fold_subset_passes_on_the_folds_it_names(case_dir):
    # 中文说明
    # 预览若缩小为仅一个折，就应按该折判断是否完整。
    #
    # 加密资产的基本运行链将模型笔记本缩减为 `folds: [0]`，因此折 1 按设计没有预测。过去若按声明的两个折统一检查，会报“2 个折声明的 2189 个时段中仅覆盖 1095 个——不完整（INCOMPLETE）”。这反映的是主动缩减的范围，不能作为运行未完成自身承诺的证据。
    """A preview reduced to one fold is complete on that fold, not incomplete on both.

    The crypto smoke chain reduces its model notebooks to `folds: [0]`, so fold 1 has no
    predictions by construction. Measured against both declared folds the gate reported
    "1095 of 2189 declared sessions across 2 folds - INCOMPLETE", which is the reduction
    itself rather than a gap in what the run undertook to produce.
    """
    fold_zero = [ts for ts in SESSIONS if ts.day > 10]
    report = check_prediction_coverage(_frame(fold_zero), "cs", LABEL, case_dir=case_dir, folds=[0])
    assert report.complete
    assert report.declared_folds == 1
    assert report.expected_sessions == 5


def test_a_subset_still_catches_a_gap_inside_the_fold_it_names(case_dir):
    # 中文说明
    # 缩小检查范围不能成为绕过检查的途径，指名的折仍要接受同样严格的检验。
    """Narrowing must not become a way to pass. The named fold is checked as strictly as ever."""
    fold_zero = [ts for ts in SESSIONS if ts.day > 10]
    with pytest.raises(CoverageError) as excinfo:
        check_prediction_coverage(_frame(fold_zero[:-1]), "cs", LABEL, case_dir=case_dir, folds=[0])
    assert "missing_sessions" in str(excinfo.value)


def test_a_subset_still_refuses_a_fold_it_did_not_name(case_dir):
    # 中文说明
    # 若仅声明折 0，数据框中却含有折 1，那是过期的折。
    """A frame carrying fold 1 while declaring only fold 0 is a stale fold, not a bonus."""
    with pytest.raises(CoverageError) as excinfo:
        check_prediction_coverage(_frame(), "cs", LABEL, case_dir=case_dir, folds=[0])
    assert "undeclared_fold" in str(excinfo.value)


def test_a_subset_cannot_name_a_fold_setup_yaml_does_not_declare(case_dir):
    # 中文说明
    # 子集只能收窄原声明，不能扩展或取代它。
    """The subset narrows the declaration; it cannot extend or replace it."""
    with pytest.raises(CoverageError) as excinfo:
        check_prediction_coverage(_frame(), "cs", LABEL, case_dir=case_dir, folds=[7])
    assert "not declared in setup.yaml" in str(excinfo.value)


def test_an_empty_subset_is_refused_rather_than_checking_nothing(case_dir):
    # 中文说明
    # 否则 `folds=[]` 会将预期时段数视为零，导致任何数据框都能通过。
    """`folds=[]` would otherwise expect no sessions and pass on any frame at all."""
    with pytest.raises(CoverageError) as excinfo:
        check_prediction_coverage(_frame(), "cs", LABEL, case_dir=case_dir, folds=[])
    assert "no coverage at all" in str(excinfo.value)
