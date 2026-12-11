# 中文说明
# 笔记本渲染诊断的回归测试。
"""Regression tests for notebook rendering diagnostics."""

import sqlite3

import polars as pl
import pytest

from case_studies.utils import notebook_render
from case_studies.utils.conformal import (
    holdout_conformal_embargo_steps,
    walk_forward_conformal_coverage,
)
from case_studies.utils.registry.store import _open_registry


def test_conformal_diagnostic_excludes_partial_and_orders_folds_chronologically(
    tmp_path, monkeypatch
):
    # 中文说明
    # 这一行描述的是该模型族中覆盖完整历史期且 IC 最高的配置，排除了只覆盖部分历史期的配置。
    """The row describes the family's full-history IC leader, not a partial-history config."""
    run_log = tmp_path / "run_log"
    pred_dir = run_log / "predictions"
    pred_dir.mkdir(parents=True)
    db_path = run_log / "registry.db"

    with sqlite3.connect(db_path) as db:
        db.executescript(
            """
            CREATE TABLE training_runs (
                training_hash TEXT PRIMARY KEY,
                family TEXT,
                config_name TEXT,
                label TEXT
            );
            CREATE TABLE prediction_sets (
                prediction_hash TEXT PRIMARY KEY,
                training_hash TEXT,
                split TEXT
            );
            CREATE TABLE prediction_metrics (
                prediction_hash TEXT PRIMARY KEY,
                ic_mean_daily REAL,
                ic_n_days REAL
            );
            """
        )
        db.executemany(
            "INSERT INTO training_runs VALUES (?, 'gbm', ?, 'fwd_ret_5d')",
            [("train_partial", "partial"), ("train_full", "full")],
        )
        db.executemany(
            "INSERT INTO prediction_sets VALUES (?, ?, 'validation')",
            [("pred_partial", "train_partial"), ("pred_full", "train_full")],
        )
        db.executemany(
            "INSERT INTO prediction_metrics VALUES (?, ?, ?)",
            [("pred_partial", 0.20, 1.0), ("pred_full", 0.05, 2.0)],
        )

    for prediction_hash in ("pred_partial", "pred_full"):
        path = pred_dir / prediction_hash
        path.mkdir()
        _write_panel(path, {"AAA": [0.1] * 80, "BBB": [0.1] * 80})

    monkeypatch.setattr(notebook_render, "registry_path", lambda _case_study: db_path)
    result = notebook_render.conformal_coverage_diagnostic(
        "test", label="fwd_ret_5d", embargo_steps=1
    )

    assert result["config_name"].unique().to_list() == ["full"]
    assert result["nominal_level"].to_list() == [0.80, 0.90, 0.95]
    # 在同一面板数据上，提高名义覆盖水平不可能使覆盖的决策数减少。
    coverage = result["empirical_coverage"].to_list()
    assert coverage == sorted(coverage)


def _single_config_registry(tmp_path):
    # 中文说明
    # 注册库中有一个覆盖完整历史期的验证配置，可供写入预测结果。
    """A registry with one full-history validation config, ready for predictions."""
    run_log = tmp_path / "run_log"
    pred_dir = run_log / "predictions" / "pred_only"
    pred_dir.mkdir(parents=True)
    db_path = run_log / "registry.db"
    with sqlite3.connect(db_path) as db:
        db.executescript(
            """
            CREATE TABLE training_runs (
                training_hash TEXT PRIMARY KEY, family TEXT, config_name TEXT, label TEXT
            );
            CREATE TABLE prediction_sets (
                prediction_hash TEXT PRIMARY KEY, training_hash TEXT, split TEXT
            );
            CREATE TABLE prediction_metrics (
                prediction_hash TEXT PRIMARY KEY, ic_mean_daily REAL, ic_n_days REAL
            );
            """
        )
        db.execute("INSERT INTO training_runs VALUES ('t', 'gbm', 'only', 'fwd_ret_5d')")
        db.execute("INSERT INTO prediction_sets VALUES ('pred_only', 't', 'validation')")
        db.execute("INSERT INTO prediction_metrics VALUES ('pred_only', 0.1, 2.0)")
    return db_path, pred_dir


def _write_panel(pred_dir, panel: dict[str, list[float]]):
    # 中文说明
    # 每个（日期，证券代码）组合占一行，`y_true - y_score` 的值取自 `panel`。
    #
    # 每个证券代码提供的残差数相同，因此各日期按行索引排列，
    # 隔离 h 步就相当于向前回溯 h 天。`fold_id` 将时间较晚的一半标为 0，较早的
    # 一半标为 1，因此按折编号判断时间先后的读取程序会把面板的前后顺序弄反。
    """One row per (day, symbol), with `y_true - y_score` taken from `panel`.

    Every symbol supplies the same number of residuals, so the day grid is the row index and
    an embargo of h steps is h days back. `fold_id` labels the later half 0 and the earlier
    half 1, so a reader that treats fold ids as chronological gets the panel backwards.
    """
    lengths = {len(values) for values in panel.values()}
    assert len(lengths) == 1, "every symbol supplies the same number of steps"
    steps = lengths.pop()
    days = [f"2020-{1 + step // 28:02d}-{1 + step % 28:02d}" for step in range(steps)]
    # `y_score` 逐步递增，使实际结果具有一定的离散程度，可据此对区间宽度进行归一化。
    # 由于 `y_true` 是用 `panel` 中的残差构造的，所得残差仍与 `panel` 给出的值完全相同。
    scores = [float(step) / steps for step in range(steps)]
    pl.DataFrame(
        {
            "timestamp": [day for day in days for _ in panel],
            "symbol": [symbol for _ in days for symbol in panel],
            "y_true": [
                scores[step] + panel[symbol][step] for step in range(steps) for symbol in panel
            ],
            "y_score": [scores[step] for step in range(steps) for _ in panel],
            "fold_id": [1 if step < steps // 2 else 0 for step in range(steps) for _ in panel],
        }
    ).write_parquet(pred_dir / "predictions.parquet")


def test_the_diagnostic_reports_the_walk_forward_estimator(tmp_path, monkeypatch):
    # 中文说明
    # 笔记本打印的数值应当与根据仓位确定所用的区间宽度算出的数值一致。
    #
    # 断言使用 `walk_forward_conformal_coverage` 对同一份预测数据的计算结果作比较，而不与常量比较，
    # 因为这里要验证的是两者衡量的是同一件事。过去，诊断程序会另用一种估计方法，
    # 将数据合并，使用时间最早的一折，不设隔离期，
    # 然后把得到的覆盖率当作策略的覆盖率打印出来。
    """The numbers a notebook prints are the ones the sizing widths produce.

    Asserted against `walk_forward_conformal_coverage` on the same artifact rather than
    against constants, because what this pins is that the two are the same measurement: the
    diagnostic used to run a second estimator - pooled, earliest-fold, unembargoed - and print
    its coverage as the strategy's.
    """
    db_path, pred_dir = _single_config_registry(tmp_path)
    panel = {"CALM": [0.1] * 80, "WILD": [10.0] * 80}
    _write_panel(pred_dir, panel)
    monkeypatch.setattr(notebook_render, "registry_path", lambda _cs: db_path)

    result = notebook_render.conformal_coverage_diagnostic(
        "test", label="fwd_ret_5d", levels=(0.80,), embargo_steps=1
    )
    expected = walk_forward_conformal_coverage(
        pl.read_parquet(pred_dir / "predictions.parquet"), levels=(0.80,), embargo_steps=1
    )

    assert result.height == 1
    assert result.row(0, named=True) == {"family": "gbm", "config_name": "only", **expected[0]}


def test_the_embargo_defaults_to_the_reviewed_horizon_for_the_label(tmp_path, monkeypatch):
    # 中文说明
    # 调用方未指定隔离期时，默认采用标签自身的预测期限，而非零。
    #
    # `compute_conformal_widths` 读取的就是这份经过审核的表，因此覆盖率数值与
    # 它所描述的区间宽度必定采用相同的隔离期限。
    """A caller that names no embargo gets the label's own horizon, not zero.

    The reviewed table is the one `compute_conformal_widths` reads, so a coverage figure and
    the widths it describes cannot drift apart over which horizon they embargoed.
    """
    db_path, pred_dir = _single_config_registry(tmp_path)
    _write_panel(pred_dir, {"CALM": [0.1] * 80, "WILD": [10.0] * 80})
    monkeypatch.setattr(notebook_render, "registry_path", lambda _cs: db_path)

    reviewed = holdout_conformal_embargo_steps("etfs", "fwd_ret_5d")
    assert reviewed == 5
    defaulted = notebook_render.conformal_coverage_diagnostic(
        "etfs", label="fwd_ret_5d", levels=(0.80,)
    )
    explicit = notebook_render.conformal_coverage_diagnostic(
        "etfs", label="fwd_ret_5d", levels=(0.80,), embargo_steps=reviewed
    )
    assert defaulted.equals(explicit)
    assert not defaulted.equals(
        notebook_render.conformal_coverage_diagnostic(
            "etfs", label="fwd_ret_5d", levels=(0.80,), embargo_steps=1
        )
    )


def _empty_registry(tmp_path):
    # 中文说明
    # 注册库采用生产环境的数据库结构，所有表均为空。
    #
    # 这个注册库由生产环境使用的打开函数创建，不使用手写的部分结构，也不单靠
    # `REGISTRY_SCHEMA_SQL` 创建。原因是这些读取函数引用的若干列，包括 `ic_mean_daily` 及其
    # HAC 区间，都是由 `_declare_uncertainty_columns` 添加的，并非由
    # CREATE TABLE 语句创建。如果测试夹具的结构不完整，读取函数引用这些列中的任何一列都会抛出
    # OperationalError，使测试夹具自身的缺陷看起来像是被测函数违反了接口约定。
    """A registry carrying the production schema and no rows in any of it.

    Built by the production opener rather than by a hand-written subset or by
    `REGISTRY_SCHEMA_SQL` alone: several columns these readers name - `ic_mean_daily` and its
    HAC interval among them - are added by `_declare_uncertainty_columns` rather than by the
    CREATE TABLE statements. A reader naming one of those against a partial fixture fails with
    OperationalError, which is a fixture defect wearing the costume of the contract under test.
    """
    _open_registry(tmp_path).close()
    return tmp_path / "run_log" / "registry.db"


# 这里列出每个注册库读取函数、笔记本从其结果中选取的列，以及调用它所需的参数。
# 这三个读取函数放在一起测试，因为它们的失败方式相同，而且在为其中任何一个填充数据的阶段运行之前，
# 读者就会在同一个笔记本中遇到全部三个函数。
EMPTY_FRAME_READERS = [
    (
        "selection_adjusted_leader_table",
        {"stage": "signal"},
        ("family", "config_name", "sharpe", "dsr", "pbo", "k_variants"),
    ),
    (
        "holdout_decay_table",
        {"label": "fwd_ret_21d"},
        ("family", "config_name", "val_ic", "ho_ic", "decay_pp"),
    ),
    (
        "conformal_coverage_diagnostic",
        {"label": "fwd_ret_21d"},
        (
            "family",
            "config_name",
            "nominal_level",
            "empirical_coverage",
            "n_test",
            "n_uncalibrated",
        ),
    ),
]


@pytest.mark.parametrize("reader, kwargs, columns", EMPTY_FRAME_READERS, ids=lambda v: str(v)[:40])
def test_a_registry_reader_keeps_its_columns_when_it_has_no_rows(
    tmp_path, monkeypatch, reader, kwargs, columns
):
    # 中文说明
    # 调用方会从这些数据框中选取列，因此即使结果为空，也必须保留这些列。
    #
    # 每个案例研究的模型分析笔记本都会在回测阶段运行之前读取这三项结果，
    # 因为读者就是按这个顺序逐个运行笔记本的。
    # 过去返回一个不含任何列的 `pl.DataFrame()`，会导致下一行 `.select("family", ...)` 抛出
    # ColumnNotFoundError，让人以为是笔记本有缺陷，看不出是回测阶段尚未运行。
    # 这正是 `etfs/13_model_analysis` 在使用新建注册库时出错的原因。
    """A caller selects columns off these frames, so an empty result has to carry them.

    Every case study's model-analysis notebook reads all three before its backtesting stage
    has been run, because that is the order a reader works through the notebooks in.
    Returning a bare `pl.DataFrame()` made the next line - `.select("family", ...)` - raise
    ColumnNotFoundError, which reads as a defect in the notebook rather than as a stage that
    has not run yet, and is what broke `etfs/13_model_analysis` against a fresh registry.
    """
    db_path = _empty_registry(tmp_path)
    monkeypatch.setattr(notebook_render, "registry_path", lambda _case_study: db_path)

    table = getattr(notebook_render, reader)("etfs", **kwargs)

    assert table.is_empty()
    assert table.select(*columns).is_empty()


@pytest.mark.parametrize("reader, kwargs, columns", EMPTY_FRAME_READERS, ids=lambda v: str(v)[:40])
def test_a_registry_reader_keeps_its_columns_when_there_is_no_registry(
    tmp_path, monkeypatch, reader, kwargs, columns
):
    # 中文说明
    # 另一种返回空结果的情形也遵循同一接口约定，从而保证两者行为一致。
    #
    # 如果函数在查询结果为空时保留列，在文件缺失时却不返回任何列，
    # 那么调用方拿到的数据框的形状就会取决于究竟是哪种原因导致结果为空。
    """The same contract on the other empty path, so the two cannot disagree.

    A function returning columns when the query is empty and no columns when the file is
    absent hands its caller a frame whose shape depends on which kind of nothing it found.
    """
    monkeypatch.setattr(
        notebook_render, "registry_path", lambda _case_study: tmp_path / "absent" / "registry.db"
    )

    table = getattr(notebook_render, reader)("etfs", **kwargs)

    assert table.is_empty()
    assert table.select(*columns).is_empty()
