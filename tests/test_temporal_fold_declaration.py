# 中文说明
# 按折组织的时序产物应声明每一折用于拟合的时间窗口。
#
# 写入分折模型特征的生成方会声明各个滚动折，并把留出集的行追加为一折，却*没有*声明这一折的窗口边界。数据框只列出了有哪些折编号，从未说明各折的边界。`temporal_artifact_fold_boundaries` 会回退到 `generate_cv_splits`，而后者只返回交叉验证折。因此，所有使用方都看不到追加的那一折，也没有任何地方记录该折估计器的拟合窗口。
#
# 2026-09-07 对生产产物的检查表明，只有 `us_equities_panel` 这个案例研究的 `features/model_based.parquet` 仍带有折列。数据行包含折 0..16，而解析出的窗口定义仅涵盖折 0..15。折 16 包含从 1990-01-30 到 2018-03-27 的 9,978,112 行，即留出集。没有任何记录说明估计时采用的窗口边界，因此 `require_fold_scoped_temporal_holdout_coverage` 只能在未经核实的情况下接受这一折。
#
# 生成端和使用端的这两项改动都无须重新生成产物。目前，仓库中阶段 04 的生成方都不写入折列（八个生成方传入的都是 `fold_column=None`）。因此，下次有生成方写入折列时，生成端的拒绝规则就会生效，否则追加的折恰会在那时再次未经声明便被写入。生成方一旦作出声明，使用端的断言也就有了检查依据。
"""A fold-scoped temporal artifact declares the window each of its folds was fitted over.

A producer that writes fold-scoped model-based features declares its rolling folds and appends
the holdout rows as one more fold *without* declaring that fold's geometry. The frame states
which fold ids exist and never states what bounded them, and
`temporal_artifact_fold_boundaries` falls back to `generate_cv_splits`, which returns the
cross-validation folds and nothing else - so the appended fold is invisible to every consumer
and the window its estimator was fitted over is recorded nowhere.

Measured on the production artifacts 2026-09-07: `us_equities_panel` is the one case study
whose `features/model_based.parquet` still carries a fold column, and its rows hold folds 0..16
against a resolved geometry of 0..15. Fold 16 holds 9,978,112 rows spanning 1990-01-30 to
2018-03-27 - the holdout - and nothing states the boundary it was estimated under, so
`require_fold_scoped_temporal_holdout_coverage` accepts it on trust.

Neither half of this costs a regeneration. No stage-04 producer in the repository currently
writes a fold column (all eight pass `fold_column=None`), so the producer-side refusal binds the
next time one does, which is exactly when the appended fold would otherwise arrive undeclared
again; and the consumer-side assertion has something to check the moment a producer declares it.

"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl
import pytest

from case_studies.research.cv import require_fold_scoped_temporal_holdout_coverage
from case_studies.utils.temporal import write_model_based

ROLLING = [
    {
        "fold": 0,
        "train_start": "2016-01-04",
        "train_end": "2016-06-30",
        "val_start": "2016-07-01",
        "val_end": "2016-12-30",
    },
    {
        "fold": 1,
        "train_start": "2016-01-04",
        "train_end": "2016-12-30",
        "val_start": "2017-01-03",
        "val_end": "2017-06-30",
    },
]
HOLDOUT = {
    "fold": 2,
    "train_start": "2016-01-04",
    "train_end": "2017-06-30",
    "val_start": "2017-07-03",
    "val_end": "2017-12-29",
}

WRITE_KW = dict(
    keys=["timestamp", "symbol"],
    feature_columns=["feature"],
    time_column="timestamp",
    written_by="tests/test_temporal_fold_declaration.py",
)


def _frame(folds: range) -> pl.DataFrame:
    days = [date(2016, 1, 4), date(2016, 7, 1), date(2017, 1, 3), date(2017, 7, 3)]
    return pl.DataFrame(
        {
            "fold": [f for f in folds for _ in days],
            "timestamp": [d for _ in folds for d in days],
            "symbol": ["AAA"] * (len(days) * len(folds)),
            "feature": [float(f) + i for f in folds for i in range(len(days))],
        }
    )


# ---------------------------------------------------------------------------
# 生成方声明所写入的每一折的窗口边界
# ---------------------------------------------------------------------------


def test_a_fold_scoped_artifact_declaring_every_fold_is_written(tmp_path: Path) -> None:
    # 中文说明
    # 对照用例：生成方只要声明所写入的各折，就不受影响。
    """The control: a producer that declares what it writes is unaffected."""
    record = write_model_based(
        _frame(range(3)),
        tmp_path / "model_based.parquet",
        fold_column="fold",
        metadata={"fold_geometry": [*ROLLING, HOLDOUT]},
        **WRITE_KW,
    )
    assert [f["fold"] for f in record["fold_geometry"]] == [0, 1, 2]


def test_an_appended_fold_with_no_declared_geometry_is_refused(tmp_path: Path) -> None:
    # 中文说明
    # 缺陷正在于此：滚动折已声明，留出集折却被悄然追加。
    """The defect, exactly: rolling folds declared, the holdout fold appended silently."""
    with pytest.raises(ValueError, match=r"\[2\] would be written with no recorded boundary"):
        write_model_based(
            _frame(range(3)),
            tmp_path / "model_based.parquet",
            fold_column="fold",
            metadata={"fold_geometry": ROLLING},
            **WRITE_KW,
        )
    assert not (tmp_path / "model_based.parquet").exists(), "refused before anything is written"


def test_a_fold_scoped_artifact_declaring_nothing_is_refused(tmp_path: Path) -> None:
    # 中文说明
    # 目前磁盘上所有按折组织的产物都处于这种状态。
    """The state every fold-scoped artifact on disk is in today."""
    with pytest.raises(ValueError, match="must declare the geometry of its folds"):
        write_model_based(
            _frame(range(3)),
            tmp_path / "model_based.parquet",
            fold_column="fold",
            **WRITE_KW,
        )


def test_a_fold_free_artifact_declares_nothing(tmp_path: Path) -> None:
    # 中文说明
    # 阶段 04 的八个生成方写入的产物都不分折，因此都无须声明折的窗口边界。
    """All eight stage-04 producers write fold-free artifacts, and none of them is asked."""
    frame = _frame(range(1)).drop("fold").unique(subset=["timestamp", "symbol"])
    record = write_model_based(
        frame, tmp_path / "model_based.parquet", fold_column=None, **WRITE_KW
    )
    assert "fold_geometry" not in record


def test_a_malformed_declaration_fails_at_the_write(tmp_path: Path) -> None:
    # 中文说明
    # 写入时采用与使用方读回时相同的规则验证，不放宽要求。
    #
    # 如果窗口边界定义的问题直到读取时才被发现，笔记本就会在数小时后才报错，而那时机器上已经没有生成该产物的数据框了。
    """Validated under the rule the consumer reads it back with, not a looser one.

    A geometry that only fails on the read side fails in a notebook hours later, on a machine
    that no longer holds the frame that produced it.
    """
    with pytest.raises(ValueError, match="invalid temporal fold geometry"):
        write_model_based(
            _frame(range(2)),
            tmp_path / "model_based.parquet",
            fold_column="fold",
            metadata={"fold_geometry": [{"fold": 0}, {"fold": 1}]},
            **WRITE_KW,
        )


# ---------------------------------------------------------------------------
# 有声明时，使用方对其进行检查
# ---------------------------------------------------------------------------


def _coverage(declared, *, holdout=HOLDOUT):
    frame = _frame(range(3))
    require_fold_scoped_temporal_holdout_coverage(
        holdout,
        frame,
        source_timeline=frame.get_column("timestamp"),
        declared_folds=declared,
    )


def test_a_declared_holdout_fold_fitted_before_its_evaluation_window_passes() -> None:
    # 中文说明
    # `train_end` 为 2017-06-30，评估窗口始于 2017-07-03。
    """`train_end` 2017-06-30 against an evaluation window opening 2017-07-03."""
    _coverage([*ROLLING, HOLDOUT])


def test_a_declared_holdout_fold_fitted_into_its_evaluation_window_is_refused() -> None:
    # 中文说明
    # 有了声明，就能查出估计器在拟合时已见过用于评分的交易日。
    """The check the declaration buys: the estimator saw the sessions it is scored on."""
    leaked = {**HOLDOUT, "train_end": "2017-09-29"}
    with pytest.raises(ValueError, match="reaches the holdout evaluation window"):
        _coverage([*ROLLING, leaked])


def test_an_undeclared_holdout_fold_is_still_covered_on_trust() -> None:
    # 中文说明
    # 如果产物没有声明这样的折，就只能要求数据覆盖留出集。
    #
    # 如果在这里直接拒绝，现有产物上的所有留出集锁定操作都会被拒绝。这里排除了这种取舍：生成方通过自身的断言强制落实这项要求，而用于锁定产物的 sha256 也涵盖了这段源码。
    """Where the artifact declares no such fold, coverage is all that can be asked.

    Refusing here instead would refuse every holdout lock on the artifacts that exist today,
    which is the trade ruled out here: the property is enforced by the producer's own assertion
    and that source is inside the sha256 the artifact is pinned by.
    """
    _coverage(ROLLING)
