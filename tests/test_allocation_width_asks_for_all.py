# 中文说明
# 在配置阶段和信号阶段，宽度为 0 都表示请求全部候选项。
#
# 随附的九个 `setup.yaml` 文件都在“全部信号预测”这条注释下，将
# `top_n_predictions.signal` 声明为 `0`。出于同一原因，`_STAGE_DEFAULTS["signal"]` 也为 0。
# 四个信号阶段笔记本都按此含义处理，仅在满足
# `if TOP_N_PREDICTIONS > 0` 时才截断结果。
#
# 到了下一个阶段，同一个数字过去却有相反的含义。`resolve_best_predictions` 将 `top_n`
# 直接绑定到 SQL 的 `LIMIT`，值为 0 时不返回任何行。`us_equities_panel` 和 `sp500_options`
# 将它传给 `.head`，值为 0 时结果为空。`shortlist_signal_configurations` 则把选出的数量与请求的数量
# 进行比较，因此，要请求所有配置，就必须事先知道配置总数，而这恰恰是生成候选清单时
# 才要算出的数。2026-09-18 在 cme_futures 上实测时，一次运行用 999 表示“全部”，
# 结果抛出异常 `signal population has 50 distinct configurations, expected 999`。
#
# 各项测试验证以下行为：
#
# - `top_n_cap` 统一解释宽度值。0 表示无上限，正值就是上限，
#   负值则触发异常，不会继续向下传递。SQLite 将 `LIMIT -1` 解释为无上限，
#   因此若放行负值，算术运算得出的宽度就可能意外选中所有候选项。
# - 两个解析器在两条覆盖路径上都遵循这一约定。原始路径绑定 SQL 参数，
#   规范路径则在 Python 中调用 `.head`，只修复一条路径，另一条仍会返回空结果。
# - 若候选项总数不足以满足请求的正宽度，仍会抛出异常。这与请求全部候选项不同：
#   调用方请求 20 项却只得到 8 项，说明候选集已经退化，直接给这 8 项排名会掩盖问题。
#   请求 999 项与这种情况无法区分，因此请求全部候选项需要专门的表示方式，
#   不能靠填一个自认为足够大的数。
"""A width of 0 asks for every candidate, at the allocation stage as at the signal stage.

`top_n_predictions.signal` is declared `0` in all nine shipped `setup.yaml` files, under the
comment "all signal predictions", and `_STAGE_DEFAULTS["signal"]` is 0 for the same reason. The
four signal-stage notebooks read it that way, each guarding its truncation with
`if TOP_N_PREDICTIONS > 0`.

One stage later the same number meant the opposite. `resolve_best_predictions` bound `top_n`
straight into a SQL `LIMIT`, where 0 returns no rows; `us_equities_panel` and `sp500_options`
passed it to `.head`, which is empty at 0; and `shortlist_signal_configurations` compared the
count it selected against the number asked for, so the only way to ask for every configuration
was to already know how many there were - the one thing the shortlist exists to compute.
Measured 2026-09-18 on cme_futures: a run at 999, meaning "all",
raised `signal population has 50 distinct configurations, expected 999`.

What each test holds:

- `top_n_cap` is the single reading of the number. 0 is no cap, a positive width is that cap,
  and a negative one raises rather than passing through - SQLite reads `LIMIT -1` as no limit,
  so a width that arithmetic produced would otherwise select everything by accident.
- both resolvers honour it on both coverage paths, because the raw path binds a SQL parameter
  and the canonical path calls `.head` in Python, and a fix to one leaves the other empty.
- a positive width the population cannot fill still raises. That is not the same request: a
  caller that asked for 20 and got 8 is looking at a degenerate population, and silently
  ranking the 8 would hide it. 999 is indistinguishable from that case, which is why the ask
  for everything needs its own spelling rather than a number large enough to be sure.
"""

from __future__ import annotations

import sqlite3
from unittest import mock

import pytest

from case_studies.cme_futures import research_workflow
from case_studies.research import BacktestResult
from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.registry import resolve_best_backtest_runs, resolve_best_predictions
from case_studies.utils.sweep_config import top_n_cap

# (prediction, family, config, sharpe) - 四种不同的配置，按夏普比率排名。
ROWS = [
    ("best", "gbm", "cfg_best", 4.0),
    ("second", "gbm", "cfg_second", 3.0),
    ("third", "linear", "cfg_third", 2.0),
    ("fourth", "linear", "cfg_fourth", 1.0),
]
EVERY_CONFIG = [row[0] for row in ROWS]


def _build_registry(case_dir) -> None:
    run_log = case_dir / "run_log"
    run_log.mkdir(parents=True)
    with sqlite3.connect(run_log / "registry.db") as db:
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
                split TEXT,
                checkpoint_value REAL,
                checkpoint_kind TEXT
            );
            CREATE TABLE prediction_metrics (
                prediction_hash TEXT PRIMARY KEY,
                ic_mean REAL,
                ic_mean_daily REAL,
                ic_ci_lo REAL,
                ic_ci_hi REAL,
                ic_n_days REAL
            );
            CREATE TABLE fold_metrics (prediction_hash TEXT, ic REAL, ic_std REAL);
            CREATE TABLE backtest_runs (
                backtest_hash TEXT PRIMARY KEY,
                prediction_hash TEXT,
                spec_json TEXT,
                stage TEXT
            );
            CREATE TABLE backtest_metrics (
                backtest_hash TEXT PRIMARY KEY,
                sharpe REAL,
                cagr REAL,
                max_drawdown REAL,
                total_return REAL,
                volatility REAL,
                num_trades REAL
            );
            CREATE TABLE backtest_fold_metrics (
                backtest_hash TEXT,
                fold_id INTEGER,
                sharpe REAL
            );
            """
        )
        for prediction_hash, family, config, sharpe in ROWS:
            training_hash = f"train_{prediction_hash}"
            db.execute(
                "INSERT INTO training_runs VALUES (?, ?, ?, 'fwd_ret_5d')",
                (training_hash, family, config),
            )
            db.execute(
                "INSERT INTO prediction_sets VALUES (?, ?, 'validation', 0, 'iteration')",
                (prediction_hash, training_hash),
            )
            # 各行的覆盖程度相同，都能达到完整覆盖的门槛，因此全部保留，
            # 这里只有宽度决定选取哪些行。
            db.execute(
                "INSERT INTO prediction_metrics VALUES (?, 0.1, 0.1, 0.0, 0.2, 4.0)",
                (prediction_hash,),
            )
            db.execute(
                """
                INSERT INTO backtest_runs VALUES (
                    ?, ?, '{"allocation":{"method":"score_weighted"}}', 'signal'
                )
                """,
                (f"bt_{prediction_hash}", prediction_hash),
            )
            db.execute(
                "INSERT INTO backtest_metrics VALUES (?, ?, 0.1, -0.1, 0.2, 0.1, 1)",
                (f"bt_{prediction_hash}", sharpe),
            )


@pytest.fixture
def case_dir(tmp_path):
    path = tmp_path / "case"
    _build_registry(path)
    return path


@pytest.fixture
def canonical_coverage(monkeypatch):
    # 中文说明
    # 让规范覆盖路径进入 Python 分支，并使所有行都落在窗口内。
    """Send the canonical coverage path down its Python branch with every row in window."""
    monkeypatch.setattr(
        "case_studies.utils.registry.queries.canonical_coverage_days",
        lambda case_study, label, split, prediction_hash, case_dir: 4,
    )


def _predictions(case_dir, top_n, **kwargs) -> list[str]:
    selected = resolve_best_predictions(
        "test",
        "fwd_ret_5d",
        split="validation",
        stage="signal",
        top_n=top_n,
        case_dir=case_dir,
        **kwargs,
    )
    return selected["prediction_hash"].to_list()


def _backtest_runs(case_dir, top_n, **kwargs) -> list[str]:
    selected = resolve_best_backtest_runs(
        "test",
        "fwd_ret_5d",
        split="validation",
        stage="signal",
        top_n=top_n,
        case_dir=case_dir,
        **kwargs,
    )
    return selected["prediction_hash"].to_list()


def test_zero_is_the_only_spelling_that_means_every_candidate() -> None:
    assert top_n_cap(0) is None
    assert top_n_cap(10) == 10
    assert top_n_cap(1) == 1


def test_a_negative_width_raises_rather_than_meaning_all() -> None:
    # SQLite 将 LIMIT -1 解释为无上限，因此直接传入负宽度会使原始路径选中全部候选项，
    # 而规范路径得不到任何可辨认的结果。
    with pytest.raises(ValueError, match="0 .every candidate. or positive"):
        top_n_cap(-1)


def test_the_raw_prediction_resolver_returns_everything_at_zero(case_dir) -> None:
    assert _predictions(case_dir, 2) == ["best", "second"]
    assert _predictions(case_dir, 0) == EVERY_CONFIG


def test_the_canonical_prediction_resolver_returns_everything_at_zero(
    case_dir, canonical_coverage
) -> None:
    # 这是一个独立分支，有自己的截断逻辑：原始路径绑定 SQL 的 LIMIT，本分支则
    # 在 Python 中调用 .head。只修复其中之一，另一分支在宽度为 0 时仍会返回空结果。
    assert _predictions(case_dir, 2, coverage_window="canonical") == ["best", "second"]
    assert _predictions(case_dir, 0, coverage_window="canonical") == EVERY_CONFIG


def test_the_raw_backtest_run_resolver_returns_everything_at_zero(case_dir) -> None:
    assert _backtest_runs(case_dir, 2) == ["best", "second"]
    assert _backtest_runs(case_dir, 0) == EVERY_CONFIG


def test_the_canonical_backtest_run_resolver_returns_everything_at_zero(
    case_dir, canonical_coverage
) -> None:
    assert _backtest_runs(case_dir, 2, coverage_window="canonical") == ["best", "second"]
    assert _backtest_runs(case_dir, 0, coverage_window="canonical") == EVERY_CONFIG


def test_a_width_larger_than_the_population_is_not_an_error_for_the_resolvers(case_dir) -> None:
    # 解析器一直都只设定数量上限，不保证返回指定数量。只有笔记本层面的两项检查
    # 会拒绝超过候选总数的请求，这正是调用方最初尝试 999 的原因。
    assert _predictions(case_dir, 999) == EVERY_CONFIG
    assert _backtest_runs(case_dir, 999) == EVERY_CONFIG


def _pool_of(monkeypatch, configs) -> None:
    # 中文说明
    # 向 `shortlist_signal_configurations` 提供一个已排名的信号池。
    #
    # 函数通过两个模块级读取函数获取输入，因此替换这两个函数后，由宽度决定的
    # 筛选逻辑仍会实际执行。每种配置出现两次，较好的结果在前，因为循环中的 `seen`
    # 集合就是用来剔除重复配置的。如果上限按结果条数而非配置数计数，
    # 筛选就会在只遍历了一半候选配置时停止。
    """Stand a ranked signal pool in front of `shortlist_signal_configurations`.

    The function's own inputs are the two module-level readers, so replacing them leaves the
    selection - which is what the width decides - running for real. Each config appears twice,
    best first, because a duplicate is what the loop's `seen` set exists to drop and a limit
    that counted results rather than configurations would stop halfway through the population.
    """
    results = []
    for family, config_name in configs:
        for _ in range(2):
            result = mock.create_autospec(BacktestResult, instance=True)
            result.lineage.return_value = {
                "training_spec": {"family": family, "config_name": config_name}
            }
            results.append(result)
    monkeypatch.setattr(
        research_workflow, "stage_backtest_results", lambda *args, **kwargs: tuple(results)
    )
    monkeypatch.setattr(research_workflow, "rank_by_validation_sharpe", lambda study, pool: pool)


POPULATION = [("gbm", "a"), ("gbm", "b"), ("linear", "c"), ("linear", "d")]


def _shortlist(limit):
    return research_workflow.shortlist_signal_configurations(
        object(), label="fwd_ret_5d", limit=limit
    )


def test_the_shortlist_takes_every_configuration_at_zero(monkeypatch) -> None:
    _pool_of(monkeypatch, POPULATION)

    assert len(_shortlist(0)) == len(POPULATION)


def test_the_shortlist_still_holds_a_positive_width_to_its_promise(monkeypatch) -> None:
    _pool_of(monkeypatch, POPULATION)

    assert len(_shortlist(2)) == 2
    # 请求数量超过了候选总数。这与候选集退化的情况无法区分，
    # 因此仍须拒绝请求；调用方可以用 `0` 明确表示需要全部候选项。
    with pytest.raises(ValueError, match="4 distinct configurations, expected 999"):
        _shortlist(999)


def test_the_shortlist_refuses_an_empty_population_at_zero(monkeypatch) -> None:
    # “全部”不意味着可以让空结果进入下一阶段。某个阶段没有已登记的配置，
    # 说明上游笔记本尚未运行。候选清单为空时，其后的所有单元格
    # 都不会执行任何实际操作，最终却仍会报告运行成功。
    _pool_of(monkeypatch, [])

    with pytest.raises(ValueError, match="no distinct configurations"):
        _shortlist(0)


def test_the_explorer_returns_every_backtest_at_zero(case_dir) -> None:
    # 中文说明
    # `BacktestExplorer.best` 曾使用一个哨兵值来绕过这个缺陷。
    #
    # 要统计整组回测的数量，就得请求一百万行，即“请求比任何一组实际行数都多的行，
    # 而不直接请求取消上限”，因为 0 会把结果截断为空。`deflated_sharpe`
    # 就是这样取得其统计范围内的回测组的。如果某组的大小超过哨兵值，
    # 计数就会悄然出错，也不会报错拒绝请求。
    """`BacktestExplorer.best` carried a sentinel built around this defect.

    Counting a whole cohort meant asking for a million rows, "more rows than any cohort
    holds rather than for no limit at all", because 0 truncated to nothing. `deflated_sharpe`
    takes its scoped cohort that way, and a cohort larger than the sentinel would have been
    silently miscounted rather than refused.
    """
    explorer = BacktestExplorer("test", case_dir=case_dir)

    assert explorer.best(stage="signal", top_n=2)["prediction_hash"].to_list() == [
        "best",
        "second",
    ]
    assert explorer.best(stage="signal", top_n=0)["prediction_hash"].to_list() == EVERY_CONFIG
