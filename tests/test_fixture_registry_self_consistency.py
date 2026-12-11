# 中文说明
# 随附的测试夹具注册库描述的是与它一同提供的产物。
#
# ``intermediates/*/run_log/`` 下的九个注册库都是从生产环境整体复制的，而随附产物经过了子采样，由此产生了两种情况，读取程序无法将它们与流水线故障区分开来：
#
# * 一条 ``prediction_metrics`` 记录所度量的文件，大小是随附 ``predictions.parquet`` 文件的 32x，
#   因此 ``16_strategy_simulation/08_signal_method_comparison`` 会拒绝收到的
#   这组记录和文件。
# * 一个没有任何注册库记录引用的 ``run_log/predictions/<hash>/`` 目录。生成器写入产物后，
#   重新采样改写了注册库，遗留下这个目录。
#
# 这两种情况都是已提交的夹具本身的属性，与具体代码路径无关，因此本模块直接读取夹具。如果夹具无法通过这些测试，可用 ``tests/reconcile_fixture_registry.py`` 修复。
#
# 这里有意不要求每个已注册的预测集都随附产物。97.7% 的预测集都没有随附产物，而为它们填充数据每个面板需要 88 MB。各章笔记本在回放时会对这些记录进行排名。没有对应产物的记录，只有在读取程序实际访问它时才构成缺陷。
"""The shipped fixture registry describes the artifacts shipped beside it.

The nine registries under ``intermediates/*/run_log/`` were copied whole from production
while the artifacts beside them were subsampled, which produced two states a reader
cannot tell apart from a pipeline failure:

* a ``prediction_metrics`` row measuring a file 32x larger than the ``predictions.parquet``
  it sits beside, so ``16_strategy_simulation/08_signal_method_comparison`` rejects the
  pair it is given, and
* a ``run_log/predictions/<hash>/`` no registry row names, left behind when a re-sample
  rewrote the registry after a generation had written the artifact.

Both are properties of the committed fixture rather than of any code path, so this module
reads the fixture itself. ``tests/reconcile_fixture_registry.py`` is what repairs a
fixture these fail against.

What is deliberately not asserted: that every registered prediction set ships an
artifact. 97.7% of them do not, and seeding them is 88 MB per panel. Those rows are the
replay surface the chapter notebooks rank over, and a row with no artifact is only a
defect once a reader reaches it.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import polars as pl
import pytest

from case_studies.utils.notebook_contracts import defined_ic
from tests.fixture_registry import unaddressed_run_dirs
from tests.reconcile_fixture_registry import (
    _resolve,
    _spec_context,
    shipped_predictions,
)

# : `08_signal_method_comparison::validate_prediction_set` 核对已加载的 Parquet 文件与注册库中记录的
# : 覆盖天数和平均秩 IC 是否一致时使用的容差。这里采用相同的容差，
# : 使通过本文件测试的夹具也能通过该笔记本的检查。
REL_TOL = 1e-12


def _case_studies(intermediates_dir: Path | None) -> list[Path]:
    if intermediates_dir is None:
        pytest.skip("no test-data intermediates on this checkout")
    return sorted(
        entry
        for entry in intermediates_dir.iterdir()
        if (entry / "run_log" / "registry.db").is_file()
    )


def test_no_run_log_directory_is_unreachable(intermediates_dir):
    # 中文说明
    # 如果注册库中没有任何记录引用某个训练、预测或回测目录，就没有程序能访问它。
    #
    # 所有读取程序都通过哈希值在注册库中查找运行，因此未被引用的目录算不上备用产物。它只是夹具里一堆没有任何代码路径能打开的字节，却让目录树看起来比实际可用的内容更丰富。未被引用的训练目录还会阻断下一次生成：如果磁盘上某个规格的哈希值已经对应着一份内容不同的 ``spec.json``，``register_training_run`` 就会拒绝该规格。
    """A training, prediction or backtest directory no registry row names is reachable by
    nothing.

    Every reader resolves a run by hash out of the registry, so an unnamed directory is
    not a spare artifact - it is bytes in the fixture that no code path can ever open,
    and its presence makes the tree look richer than it is. An unnamed training
    directory also stops the next generation: ``register_training_run`` refuses a spec
    whose hash already has a different ``spec.json`` on disk.
    """
    unreachable = {
        case_dir.name: found
        for case_dir in _case_studies(intermediates_dir)
        if (found := unaddressed_run_dirs(case_dir))
    }
    assert not unreachable, (
        "run_log directories with no registry row: "
        + "; ".join(
            f"{name} " + ", ".join(f"{sub} {len(h)} ({h[0]}...)" for sub, h in found.items())
            for name, found in unreachable.items()
        )
        + ". Run tests/reconcile_fixture_registry.py --apply."
    )


def _daily_ic(parquet: Path, context: dict) -> tuple[int, float] | None:
    # 中文说明
    # 根据随附产物本身算出的 IC 覆盖天数和均值。
    #
    # 只计算每日 IC 部分，不计算整行指标：使用这些数据的笔记本核验的就是这两个值，而且计算时无须进行自助重采样，因此这项检查的开销在单元测试作业的预算之内。
    """The IC coverage and mean the shipped artifact itself produces.

    Only the daily block, not the whole metrics row: this is the pair the consuming
    notebook validates, and computing it needs no bootstrap, which keeps the check
    inside a unit job's budget.
    """
    from ml4t.diagnostic.metrics import cross_sectional_ic_series

    frame = pl.read_parquet(parquet)
    columns = frame.columns
    score = _resolve(columns, "score")
    target = _resolve(columns, "target")
    date = _resolve(columns, "date")
    entity = _resolve(columns, "entity")
    if not (score and target and date):
        return None
    # 对于分类预测集，计算 IC 时将预测得分与生成二元标签所依据的连续收益率进行比较，这与 `compute_prediction_fold_metrics` 的做法完全一致。如果改用二元标签列，得到的统计量是 2*(AUC-0.5)，而非秩相关系数。因此，将一种方法算出的值与用另一种方法算出的注册值比较，会误报不一致。
    if str(context.get("task_type") or "regression") == "classification":
        if "eval_actual" not in columns:
            return None
        target = "eval_actual"
    series = cross_sectional_ic_series(
        frame,
        frame,
        pred_col=score,
        ret_col=target,
        date_col=date,
        entity_col=entity,
        method="spearman",
        min_obs=5,
    )
    defined = defined_ic(series) if isinstance(series, pl.DataFrame) else None
    if defined is None or defined.height == 0:
        return None
    return defined.height, float(defined["ic"].mean())


def test_a_shipped_prediction_artifact_reproduces_its_registered_ic(intermediates_dir):
    # 中文说明
    # 注册库中记录的每日 IC 覆盖天数和均值来自随附的 Parquet 文件。
    #
    # 无论 `08_signal_method_comparison` 选中哪个预测集，都会执行这项检查。夹具如果在这里未通过，也会导致该笔记本运行失败，而笔记本这样判断是正确的。
    """Registered daily-IC coverage and mean come from the parquet shipped beside them.

    This is the check `08_signal_method_comparison` makes on whichever set it selects; a
    fixture that fails here fails that notebook, and the notebook is right.
    """
    disagreements: list[str] = []
    for case_dir in _case_studies(intermediates_dir):
        db = sqlite3.connect(f"file:{case_dir / 'run_log' / 'registry.db'}?mode=ro", uri=True)
        try:
            columns = {row[1] for row in db.execute("PRAGMA table_info(prediction_metrics)")}
            if not {"ic_n_days", "ic_mean_daily"} <= columns:
                continue
            for prediction_hash, parquet in shipped_predictions(case_dir).items():
                row = db.execute(
                    "SELECT tr.spec_json, pm.ic_n_days, pm.ic_mean_daily "
                    "FROM prediction_sets ps "
                    "JOIN training_runs tr ON tr.training_hash = ps.training_hash "
                    "LEFT JOIN prediction_metrics pm ON pm.prediction_hash = ps.prediction_hash "
                    "WHERE ps.prediction_hash = ?",
                    (prediction_hash,),
                ).fetchone()
                if row is None:
                    continue  # 已由上面的不可达目录测试覆盖
                spec_json, n_days, mean_daily = row
                measured = _daily_ic(parquet, _spec_context(spec_json))
                if measured is None:
                    continue
                if n_days is None or mean_daily is None:
                    disagreements.append(
                        f"{case_dir.name} {prediction_hash}: no registered daily IC, "
                        f"artifact gives {measured[0]} days"
                    )
                    continue
                same_days = int(n_days) == measured[0]
                same_ic = abs(float(mean_daily) - measured[1]) <= REL_TOL * max(
                    1.0, abs(measured[1])
                )
                if not (same_days and same_ic):
                    disagreements.append(
                        f"{case_dir.name} {prediction_hash}: registered "
                        f"{int(n_days)} days / {float(mean_daily):.6f}, artifact gives "
                        f"{measured[0]} days / {measured[1]:.6f}"
                    )
        finally:
            db.close()
    assert not disagreements, (
        f"{len(disagreements)} shipped prediction artifact(s) disagree with their registered "
        "metrics. Run tests/reconcile_fixture_registry.py --apply.\n  "
        + "\n  ".join(disagreements[:20])
    )
