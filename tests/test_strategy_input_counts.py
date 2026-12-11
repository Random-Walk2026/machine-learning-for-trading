# 中文说明
# 策略分析笔记本在读取输入前能了解哪些输入情况。
#
# `cohort_metrics` 和 `backtest_paired_metrics` 由 `backtest_runs` 派生。在
# `cme_futures/17` 采用按案例研究生成这些表的程序之前，只有运行过
# `20_strategy_synthesis/01_aggregate_synthesis.py` 后，这两张表才会存在。这样一来，案例研究反过来依赖
# 汇总该案例的上层章节。七个案例研究中有十五个笔记本读取这两张表，
# 只有一个笔记本生成它们（#943）。
#
# 这个辅助函数区分的两种状态决定了笔记本接下来如何处理：如果完全没有回测记录，
# 笔记本就拒绝继续，因为后续的每一幅图都依赖回测记录计算，而且空报告看起来和已完成的报告没有两样；
# 如果已有回测记录但尚未生成派生数据，笔记本就有工作可做。
"""What a strategy-analysis notebook can tell about its own inputs before it reads them.

`cohort_metrics` and `backtest_paired_metrics` are derived from `backtest_runs`, and until
`cme_futures/17` adopted the case-study-scoped producers they existed only because
`20_strategy_synthesis/01_aggregate_synthesis.py` had been run - a case study depending upward
on the chapter that aggregates it. Fifteen notebooks across seven case studies read those two
tables; one derives them (#943).

The distinction this helper draws is the one that decides what the notebook does next: no runs
at all is a refusal, because every figure downstream is computed from runs and an empty report
reads exactly like a finished one; runs present with nothing derived is work to do.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from case_studies.utils.notebook_contracts import strategy_input_counts


def _registry(case_dir: Path, tables: dict[str, int]) -> Path:
    db_path = case_dir / "run_log" / "registry.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path)) as db:
        for table, rows in tables.items():
            db.execute(f"CREATE TABLE {table} (hash TEXT)")
            for i in range(rows):
                db.execute(f"INSERT INTO {table} VALUES (?)", (f"h{i}",))
    return db_path


def test_a_case_with_no_registry_reports_zeros_rather_than_raising(tmp_path: Path) -> None:
    # 中文说明
    # 刚克隆的仓库没有注册库，这是正常状态，并非错误。
    #
    # 函数报告该状态而不抛出异常，由调用方决定如何处理：笔记本遇到这种情况会拒绝继续，
    # 而测试或批量状态检查也可以用同一读数查询状态，不产生副作用。
    """A clean clone has no registry, and that is an ordinary state, not an error.

    Reported rather than raised so the caller decides what it means: for the notebook it is a
    refusal, but the same reading is how a test or a status sweep asks the question harmlessly.
    """
    assert strategy_input_counts(tmp_path) == {
        "backtest_runs": 0,
        "cohort_metrics": 0,
        "backtest_paired_metrics": 0,
    }


def test_a_missing_table_counts_as_zero_not_as_a_failure(tmp_path: Path) -> None:
    # 中文说明
    # 注册库可能早在引入这些派生表之前就已存在。
    #
    # 在 sqlite 中查询不存在的表会抛出异常。如果辅助函数不先检查
    # `sqlite_master`，就会把它本要检测的“尚未生成这些表”这一状态
    # 变成一个错误，使笔记本无法区分这种情况与注册库损坏。
    """A registry can predate the derived tables entirely.

    Querying a table that does not exist raises in sqlite, so a helper that did not check
    `sqlite_master` first would turn "nothing has derived these yet" - the exact state this
    exists to detect - into an error the notebook could not distinguish from a broken registry.
    """
    _registry(tmp_path, {"backtest_runs": 7})
    assert strategy_input_counts(tmp_path) == {
        "backtest_runs": 7,
        "cohort_metrics": 0,
        "backtest_paired_metrics": 0,
    }


def test_it_separates_no_runs_from_runs_with_nothing_derived(tmp_path: Path) -> None:
    # 中文说明
    # 调用方必须区分的两种状态。
    #
    # 两种状态下派生表都是空的，但只有一种情况下笔记本有工作可做。
    # 如果没有回测记录，派生计算就没有输入，即使执行成功也不会生成任何结果。
    """The two states a caller must not confuse.

    Both leave the derived tables empty, and only one of them is work the notebook can do. With
    no runs there is nothing to derive from, and deriving would succeed while producing nothing.
    """
    nothing = tmp_path / "nothing"
    _registry(nothing, {"backtest_runs": 0, "cohort_metrics": 0, "backtest_paired_metrics": 0})
    undrived = tmp_path / "underived"
    _registry(undrived, {"backtest_runs": 12, "cohort_metrics": 0, "backtest_paired_metrics": 0})

    assert strategy_input_counts(nothing)["backtest_runs"] == 0
    assert strategy_input_counts(undrived)["backtest_runs"] == 12
    for counts in (strategy_input_counts(nothing), strategy_input_counts(undrived)):
        assert counts["cohort_metrics"] == 0
        assert counts["backtest_paired_metrics"] == 0


def test_a_fully_populated_registry_reports_every_count(tmp_path: Path) -> None:
    _registry(tmp_path, {"backtest_runs": 698, "cohort_metrics": 23, "backtest_paired_metrics": 5})
    assert strategy_input_counts(tmp_path) == {
        "backtest_runs": 698,
        "cohort_metrics": 23,
        "backtest_paired_metrics": 5,
    }


def test_it_opens_the_registry_read_only(tmp_path: Path) -> None:
    # 中文说明
    # 仅做查询时，函数不得创建或迁移所查询的任何对象。
    #
    # 如果辅助函数以可写方式打开注册库，就会在原本没有注册库的地方创建文件，
    # 将“这个案例研究尚未运行”变成“这个案例研究有一个空注册库”，
    # 于是笔记本拒绝继续时给出的理由就与实际原因隔了一层。
    """It must not create or migrate anything it is only asking about.

    A helper that opened the registry for writing would create the file where there is none,
    turning "this case study has not been run" into "this case study has an empty registry" -
    and the notebook would then refuse for a reason one step removed from the truth.
    """
    strategy_input_counts(tmp_path)
    assert not (tmp_path / "run_log" / "registry.db").exists()
