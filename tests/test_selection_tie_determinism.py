# 中文说明
# 当两个候选项并列时，两条排序路径必须用相同的规则决定先后。
#
# 在这批数据中，夏普比率完全相同源于数据的构造方式，并非巧合。同一模型的两次回测如果只在不影响收益率的配置字段上有差异，就会记录完全相同的收益率序列，夏普比率也逐比特相同。例如，叠加策略从未触发，重跑时复现了原有输入，或对本已等权的 top-k 信号再次等权配置。2026-09-07 对九个生产注册库的统计显示，253 个组中有 17 个出现并列第一，其中 12 个组最终报告哪个哈希值，取决于如何打破平局。
#
# 两条独立路径都从这些数据中选出第 1 名，此前都没有规定如何处理并列：
#
# * `BacktestExplorer.best` 只按 `bm.sharpe DESC` 排序，因此 SQLite 会返回扫描时最先遇到的并列行；
# * `uncertainty._cohort_bundle` 使用 `np.nanargmax`，它返回第一个最大值的位置。这里的“第一个”取决于调用方构建映射时的顺序，也就是 SQLite 列出该组记录时的行顺序。
#
# 这两种顺序都取决于具体的数据库文件，而非其中的结果。因此，即使注册库内容相同，重建前后也会给出不同答案；两个读取者即使读到相同的记录，也会因插入历史不同而得出不同结论。并列时按回测哈希值决定先后，因为它是唯一属于结果本身的键。
"""Two selections that tie must be broken the same way, by both of the paths that rank.

Exact Sharpe ties are produced by construction in this data rather than by coincidence.
Two backtests of one model that differ only in a specification field the returns do not
depend on - an overlay that never triggers, a re-run that reproduces its inputs, an
equal-weight allocation over a top-k signal that was already equal-weight - book identical
return series, so their Sharpes agree to the last bit. Measured across the nine production
registries 2026-09-07: 17 of 253 cohorts have a tied leader, and in 12 of them the tie
decides which hash is reported.

Two independent paths pick a rank-1 from that data and neither used to specify the tie:

* `BacktestExplorer.best` ordered by `bm.sharpe DESC` alone, so SQLite returned whichever
  tied row its scan reached first;
* `uncertainty._cohort_bundle` took `np.nanargmax`, which returns the FIRST maximum - and
  "first" is the order the caller's mapping was built in, which is the cohort listing's
  SQLite row order.

Both are properties of one database file rather than of the results in it, so the same
registry content answers differently before and after a rebuild, and two readers with the
same rows and different insert histories disagree. The tie-break is the backtest hash,
which is the only key that belongs to the result.
"""

from __future__ import annotations

import datetime as dt
import sqlite3
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.uncertainty import compute_cohort_metrics

# 这里有两种不同的序列，其中一种使用两次，两份逐比特相同。相同的两份形成平局；加入第三条序列，是为了让组内有领先者可选，也就有可能选错。
_PERIODS = 60
_RNG = np.random.default_rng(0)
_STRONG = list(_RNG.normal(0.004, 0.01, _PERIODS))
_WEAK = list(_RNG.normal(0.000, 0.01, _PERIODS))


def _frame(values: list[float]) -> pl.DataFrame:
    start = dt.datetime(2024, 1, 1)
    return pl.DataFrame(
        {
            "timestamp": [start + dt.timedelta(days=i) for i in range(len(values))],
            "ret": values,
        }
    )


def test_the_cohort_leader_does_not_depend_on_the_order_the_mapping_was_built_in() -> None:
    # 中文说明
    # 同样的记录按两种顺序插入，必须选出同一个领先者。
    #
    # `aaa...` 和 `zzz...` 包含同一条序列，因此两者完全并列，数据本身无法区分先后。此前决定先后的是 `np.nanargmax`：它按映射自身的顺序返回第一个最大值的位置，而映射顺序又取决于 SQLite 返回该组记录的顺序。因此，重建注册库会改变答案，持有相同结果的两个读取者也会得到不同答案。
    """The same rows, inserted two ways, must name the same leader.

    `aaa...` and `zzz...` carry the same series, so they tie exactly and nothing about the
    data can separate them. What used to separate them was `np.nanargmax` returning the
    first maximum in the mapping's own order, which is the order a cohort listing came back
    from SQLite - so the answer moved when the registry was rebuilt and differed between
    two readers holding the same results.
    """
    tied_a, tied_z = "aaa000000000", "zzz000000000"
    forward = {
        tied_a: _frame(_STRONG),
        tied_z: _frame(_STRONG),
        "mmm000000000": _frame(_WEAK),
    }
    reverse = {
        tied_z: _frame(_STRONG),
        tied_a: _frame(_STRONG),
        "mmm000000000": _frame(_WEAK),
    }

    leader_forward = compute_cohort_metrics(forward, periods_per_year=252)["leader_hash"]
    leader_reverse = compute_cohort_metrics(reverse, periods_per_year=252)["leader_hash"]

    assert leader_forward == leader_reverse, (
        f"the same cohort named {leader_forward} built one way and {leader_reverse} built "
        "the other; the leader is a property of the results, not of how the mapping was "
        "assembled"
    )
    assert leader_forward == tied_a, (
        f"the leader is {leader_forward}; among rows that tie exactly it has to be the "
        "lowest hash, which is the only key that is a property of the result"
    )


def test_the_explorer_returns_tied_rows_in_hash_order(tmp_path: Path) -> None:
    # 中文说明
    # 仅指定 `ORDER BY bm.sharpe DESC` 会让 SQLite 自行选择并列项，而它按存储顺序选择。
    #
    # 这里先插入哈希值较大的记录，因此按存储顺序扫描时会先遇到它，未指定第二个排序键的查询便会将它作为第 1 名返回。注册库中没有任何信息表明它应该胜出，只是它先被写入。
    """`ORDER BY bm.sharpe DESC` alone leaves SQLite to choose, and it chooses by storage.

    The higher hash is inserted first here, so a scan in storage order reaches it first and
    a query with no second key returns it as rank-1. Nothing in the registry says it should
    win; it was written first.
    """
    case_dir = tmp_path / "fixture_case_study"
    (case_dir / "run_log").mkdir(parents=True)
    with sqlite3.connect(str(case_dir / "run_log" / "registry.db")) as db:
        db.executescript(
            """
            CREATE TABLE training_runs (
                training_hash TEXT PRIMARY KEY, family TEXT, config_name TEXT, label TEXT
            );
            CREATE TABLE prediction_sets (
                prediction_hash TEXT PRIMARY KEY, training_hash TEXT, split TEXT,
                checkpoint_value REAL, checkpoint_kind TEXT
            );
            CREATE TABLE prediction_metrics (
                prediction_hash TEXT PRIMARY KEY, ic_mean REAL, ic_mean_daily REAL,
                ic_ci_lo REAL, ic_ci_hi REAL, ic_n_days REAL
            );
            CREATE TABLE fold_metrics (prediction_hash TEXT, ic REAL);
            CREATE TABLE backtest_runs (
                backtest_hash TEXT PRIMARY KEY, prediction_hash TEXT, spec_json TEXT, stage TEXT
            );
            CREATE TABLE backtest_metrics (
                backtest_hash TEXT PRIMARY KEY, sharpe REAL, cagr REAL, max_drawdown REAL,
                total_return REAL, volatility REAL, num_trades REAL
            );
            INSERT INTO training_runs VALUES ('train', 'gbm', 'cfg', 'fwd_ret_5d');
            INSERT INTO prediction_sets VALUES ('pred', 'train', 'validation', 0, 'iteration');
            INSERT INTO prediction_metrics VALUES ('pred', 0.02, 0.02, 0.0, 0.04, 250);
            INSERT INTO fold_metrics VALUES ('pred', 0.02);
            """
        )
        for backtest_hash in ("zzz_written_first", "aaa_written_second"):
            db.execute(
                "INSERT INTO backtest_runs VALUES (?, 'pred', '{\"strategy\": {}}', 'signal')",
                (backtest_hash,),
            )
            db.execute(
                "INSERT INTO backtest_metrics VALUES (?, 1.25, 0.1, -0.2, 0.3, 0.1, 100)",
                (backtest_hash,),
            )

    ranked = BacktestExplorer("fixture_case_study", case_dir=case_dir).best(top_n=10)

    assert ranked["backtest_hash"].to_list()[0] == "aaa_written_second", (
        f"the explorer ranked {ranked['backtest_hash'].to_list()} first-to-last; the two "
        "carry the same Sharpe, so the order has to come from the hash rather than from "
        "which row was written first"
    )


@pytest.mark.parametrize(
    ("scores", "names", "expected"),
    [
        ([1.0, 3.0, 2.0], ["b", "a", "c"], "a"),
        ([3.0, 1.0, 3.0], ["z", "m", "a"], "a"),
        ([np.nan, 2.0, 2.0], ["a", "z", "m"], "m"),
        ([2.0, np.nan], ["z", "a"], "z"),
    ],
)
def test_the_tie_break_takes_the_lowest_hash_among_the_maxima(
    scores: list[float], names: list[str], expected: str
) -> None:
    # 中文说明
    # 先选最高分，再按哈希值决定先后，NaN 永远不会进入并列集合。
    #
    # 值得说明的是第三个用例：`a` 按字典序排在最前，但其分数为 NaN，因此它不是最大值，也不能凭字母顺序胜出。NaN 与任何值比较都不相等，包括它自身，所以它不会进入并列集合。
    #
    # 在测试内部导入辅助函数，而不在模块作用域导入。这样，在缺少该函数的构建版本中，上面两个用例会因实际行为不符而失败，不会导致整个文件在测试收集阶段就失败。
    """Highest score first, hash second, and NaN never enters the tied set.

    The third case is the one worth stating: `a` sorts lowest and is NaN, so it is not a
    maximum and cannot win by being first alphabetically. A NaN never compares equal to
    anything, itself included, which is what keeps it out.

    Imported inside the test rather than at module scope, so that a build without the
    helper fails the two cases above on their behaviour instead of failing the whole file
    at collection.
    """
    from case_studies.utils.uncertainty import _leader_index

    assert names[_leader_index(np.asarray(scores), names)] == expected
