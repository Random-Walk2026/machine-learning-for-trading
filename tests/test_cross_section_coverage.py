# 中文说明
# 一个模型族可以在每个交易日都给出评分，却只给一半标的打分。
#
# ``coverage.py`` 列出的三个条件都只涉及时​​间轴，因此，即使结果漏掉某些
# 证券代码，也能满足全部三个条件。本文件检查横截面：把同一项声明看作一组
# ``(entity, session)`` 对，而不只是交易日的集合。
#
# 下面刻意沿用 ``test_coverage_gate.py`` 已经使用的测试数据：
# 标签文件含有三个证券代码，预测数据框只含两个，
# 但仍能通过交易日覆盖检查。这组测试数据直接重现了该检查的盲点，
# 使它不再只是一句论断。
"""A family can score every session and still score half the universe.

The three conditions ``coverage.py`` states are all about the time axis, so a result
that drops symbols satisfies every one of them. This file is the cross-section: the
same declaration, read as ``(entity, session)`` pairs rather than as sessions.

The fixture below is deliberately the one ``test_coverage_gate.py`` already uses - its
label artifact carries three symbols and its prediction frame carries two, and the
session gate passes on it. That is the blind spot stated as a fixture rather than as a
claim.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl
import pytest

from case_studies.utils.coverage import (
    CoverageError,
    check_prediction_coverage,
    check_prediction_cross_section,
    declared_cross_section,
)

LABEL = "fwd_ret_1d"
FOLDS = [
    {"fold": 0, "val_start": dt.date(2020, 1, 6), "val_end": dt.date(2020, 1, 10)},
    {"fold": 1, "val_start": dt.date(2020, 1, 13), "val_end": dt.date(2020, 1, 17)},
]
SESSIONS = [dt.datetime(2020, 1, d, 16, 0) for d in (6, 7, 8, 9, 10, 13, 14, 15, 16, 17)]
UNIVERSE = ("AAA", "BBB", "CCC")


@pytest.fixture
def case_dir(tmp_path: Path) -> Path:
    labels = tmp_path / "labels"
    labels.mkdir(parents=True)
    pl.DataFrame(
        [
            {"timestamp": ts, "symbol": sym, LABEL: 0.01 * i}
            for i, ts in enumerate(SESSIONS)
            for sym in UNIVERSE
        ]
    ).write_parquet(labels / f"{LABEL}.parquet")
    return tmp_path


@pytest.fixture(autouse=True)
def declared(monkeypatch):
    import case_studies.utils.cv_window as cv_window

    monkeypatch.setattr(cv_window, "fold_boundaries", lambda cs, label: list(FOLDS))
    monkeypatch.setattr(cv_window, "_holdout_window", lambda cs: None)


def _predictions(symbols=UNIVERSE, sessions=SESSIONS) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {"timestamp": ts, "symbol": sym, "fold_id": 0 if ts.day <= 10 else 1, "prediction": 0.5}
            for ts in sessions
            for sym in symbols
        ]
    )


def test_a_dropped_symbol_passes_the_session_gate_and_fails_the_cross_section(case_dir):
    partial = _predictions(symbols=("AAA", "BBB"))

    assert check_prediction_coverage(partial, "cs", LABEL, case_dir=case_dir).complete

    report = check_prediction_cross_section(partial, "cs", LABEL, case_dir=case_dir)
    assert not report.complete
    assert report.expected == 30
    assert report.delivered == 20
    assert report.coverage == pytest.approx(2 / 3)
    assert report.never_scored == ("CCC",)
    assert report.partially_scored == ()


def test_a_complete_cross_section_is_complete(case_dir):
    report = check_prediction_cross_section(_predictions(), "cs", LABEL, case_dir=case_dir)
    assert report.complete
    assert report.coverage == 1.0
    assert report.never_scored == ()


def test_an_absent_entity_and_a_warm_up_hole_are_reported_apart(case_dir):
    # 中文说明
    # 相同的覆盖率可能反映不同的问题：标的范围受限，或预热期缺少预测。
    """Same percentage, different defects: a universe restriction and a burn-in."""
    frame = _predictions(symbols=("AAA", "BBB")).filter(
        ~((pl.col("symbol") == "BBB") & (pl.col("timestamp").dt.day() < 9))
    )
    report = check_prediction_cross_section(frame, "cs", LABEL, case_dir=case_dir)
    assert report.never_scored == ("CCC",)
    assert report.partially_scored == ("BBB",)


def test_the_shortfall_a_stage_inherited_is_not_charged_to_it(case_dir):
    # 中文说明
    # seoa 的情形：特征面板从未提供的实体与交易日组合，所有模型族都会遗漏。
    #
    # 以标签为基准，即使一个模型族对收到的全部输入都给出了预测，覆盖率也只有
    # 三分之二，因而无法通过检查。以面板为基准，其覆盖率为 100%，
    # 检查便可只拒绝那些确实丢失了数据行的模型族。
    """The seoa shape: every family misses the pairs the feature panel never offered.

    Charged against the label, a family that delivered everything it was handed reads at
    two thirds and a gate refuses it. Charged against the panel, it reads at 100% and the
    gate is free to refuse the families that actually lost rows.
    """
    panel = pl.DataFrame(
        [{"timestamp": ts, "symbol": sym} for ts in SESSIONS for sym in ("AAA", "BBB")]
    )
    report = check_prediction_cross_section(
        _predictions(symbols=("AAA", "BBB")), "cs", LABEL, case_dir=case_dir, input_panel=panel
    )
    assert report.coverage == pytest.approx(2 / 3)
    assert report.achievable == 20
    assert report.delivered_achievable == 20
    assert report.accountable_coverage == 1.0
    assert "of the 20 its input panel offered" in report.summary()


def test_a_family_that_loses_rows_the_panel_offered_is_still_charged(case_dir):
    panel = pl.DataFrame([{"timestamp": ts, "symbol": sym} for ts in SESSIONS for sym in UNIVERSE])
    report = check_prediction_cross_section(
        _predictions(symbols=("AAA", "BBB")), "cs", LABEL, case_dir=case_dir, input_panel=panel
    )
    assert report.accountable_coverage == pytest.approx(2 / 3)
    with pytest.raises(CoverageError, match="is below"):
        report.raise_if_below(0.98)


def test_minimum_raises_at_the_call_site(case_dir):
    with pytest.raises(CoverageError, match="66.7% is below 98.0%"):
        check_prediction_cross_section(
            _predictions(symbols=("AAA", "BBB")), "cs", LABEL, case_dir=case_dir, minimum=0.98
        )


def test_no_minimum_returns_the_report_rather_than_judging_it(case_dir):
    # 中文说明
    # 默认只测量覆盖率。只有调用方指定阈值，才会因覆盖率不足而被拒绝。
    """The default is a measurement. Only a caller naming a threshold gets a refusal."""
    report = check_prediction_cross_section(
        _predictions(symbols=("AAA",)), "cs", LABEL, case_dir=case_dir
    )
    assert report.coverage == pytest.approx(1 / 3)


def test_the_declared_grid_carries_its_fold(case_dir):
    grid = declared_cross_section("cs", LABEL, case_dir=case_dir)
    assert grid.height == 30
    assert dict(grid.group_by("fold").len().sort("fold").iter_rows()) == {0: 15, 1: 15}


def test_an_entity_column_under_the_other_canonical_name_is_found(case_dir):
    # 中文说明
    # cme_futures 的标签以 `product` 为键，预测面板以 `symbol` 为键。
    """cme_futures keys its labels by `product` and its prediction panels by `symbol`."""
    labels = case_dir / "labels" / f"{LABEL}.parquet"
    pl.read_parquet(labels).rename({"symbol": "product"}).write_parquet(labels)
    report = check_prediction_cross_section(_predictions(), "cs", LABEL, case_dir=case_dir)
    assert report.complete


def test_a_frame_with_no_entity_column_cannot_read_as_a_pass(case_dir):
    frame = _predictions().drop("symbol")
    with pytest.raises(CoverageError, match="no entity column"):
        check_prediction_cross_section(frame, "cs", LABEL, case_dir=case_dir)


class TestTheFoldAxisComesFromTheRun:
    # 中文说明
    # 一次运行声明的折数可以少于配置中列出的折数。
    #
    # `declared_sessions` 从 `setup.yaml` 读取各折的时间窗口。无论本次运行要求使用哪些折，
    # 该配置都会列出全部折。因此，当一次运行只在部分折上拟合时，无论其结果多么完整，
    # 测得的覆盖率都是实际折数与配置折数之比。这里两折中只用一折，覆盖率就是 50%，
    # 覆盖率如此之低的成员会被移出参与排名的候选池。
    # 产生这种情况的代码是 `splits[:MAX_FOLDS]`，一次审查在三个
    # 案例研究中都发现了这种写法。
    #
    # 范围只在折这一维度上收窄。在本次运行声明的各折内，证券代码的范围
    # 仍由面板决定，因此模型族遗漏的标的仍计入其覆盖缺口。
    """A run can declare fewer folds than the configuration lists.

    `declared_sessions` reads the fold windows out of `setup.yaml`, which lists every
    configured fold whatever the run was asked to do, so a run that fitted a subset reads
    at the ratio of the two counts however complete it is - one fold of two here is 50%,
    and a member that far short is dropped from the pool that ranks it. The shape that
    produces it is `splits[:MAX_FOLDS]`, which an audit found in three
    case studies.

    The narrowing is on the fold axis alone. Within the folds a run declares, the symbol
    axis is still the panel's, so a family that lost names is still charged for them.
    """

    FOLD_0 = [ts for ts in SESSIONS if ts.day <= 10]

    def test_without_the_run_s_folds_a_one_fold_run_reads_half(self, case_dir):
        report = check_prediction_cross_section(
            _predictions(sessions=self.FOLD_0),
            "cs",
            LABEL,
            case_dir=case_dir,
            source="deep_learning/lstm_h64",
        )
        assert report.expected == len(UNIVERSE) * len(SESSIONS)
        assert report.accountable_coverage == pytest.approx(0.5)

    def test_declaring_fold_0_makes_the_same_run_whole(self, case_dir):
        report = check_prediction_cross_section(
            _predictions(sessions=self.FOLD_0),
            "cs",
            LABEL,
            case_dir=case_dir,
            folds=[0],
            source="deep_learning/lstm_h64",
        )
        assert report.expected == len(UNIVERSE) * len(self.FOLD_0)
        assert report.accountable_coverage == pytest.approx(1.0)
        assert report.complete

    def test_a_symbol_dropped_inside_a_declared_fold_is_still_charged(self, case_dir):
        # 中文说明
        # 缩小检查范围不能掩盖这项检查本要衡量的覆盖缺口。
        """The narrowing must not excuse the shortfall it exists to measure."""
        report = check_prediction_cross_section(
            _predictions(symbols=("AAA", "BBB"), sessions=self.FOLD_0),
            "cs",
            LABEL,
            case_dir=case_dir,
            folds=[0],
            source="deep_learning/lstm_h64",
        )
        assert report.accountable_coverage == pytest.approx(2 / 3)
        assert report.never_scored == ("CCC",)

    def test_declaring_a_fold_the_configuration_does_not_have_is_refused(self, case_dir):
        with pytest.raises(CoverageError, match="declares fold"):
            check_prediction_cross_section(
                _predictions(sessions=self.FOLD_0),
                "cs",
                LABEL,
                case_dir=case_dir,
                folds=[7],
            )
