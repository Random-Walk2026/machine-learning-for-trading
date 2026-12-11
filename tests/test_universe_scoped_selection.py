# 中文说明
# 从包含多个交易标的池的注册表中选择预测结果。
"""Selecting predictions from a registry that holds more than one traded universe."""

from __future__ import annotations

import json
import sqlite3

from case_studies.utils.registry import resolve_best_predictions


def _build_registry(case_dir) -> None:
    # 中文说明
    # 两组预测都在满足成本约束的标的池上做过批量回测，其中只有一组也在完整标的池上做过批量回测。
    #
    # ``mixed`` 体现了 ``nasdaq100_microstructure`` 两轮批量回测产生的记录形式：第 1 轮
    # 在满足成本约束的标的池上为每组符合条件的预测评分，第 2 轮在完整标的池上
    # 重新回测得分最高的几组预测。``feasible_only`` 始终未进入第 2 轮。
    # 在 ``mixed`` 的两条记录中，完整标的池上的得分较低。因此，忽略标的池差异的排名
    # 会凭借一个从未在完整标的池回测中取得的分数，把 ``mixed`` 排在首位。
    #
    # ``spelled_full`` 含有 sp500_options 的分级成本筛选流程写入的字符串字面量 ``"full"``，
    # 这是同一个标的池的另一种写法。
    """Two predictions, both swept cost-feasible, only one also swept on the full universe.

    ``mixed`` is the shape ``nasdaq100_microstructure``'s two-pass sweep produces: pass 1
    scores every admissible prediction on the cost-feasible universe, pass 2 re-runs the
    highest-scoring few on the full universe. ``feasible_only`` never reaches pass 2.
    The full-universe row is the weaker of ``mixed``'s two, so a ranking that ignores the
    universe axis puts ``mixed`` first on a number no full-universe backtest carries.

    ``spelled_full`` carries the literal string ``"full"`` the sp500_options cost cascade
    writes, which is the same universe said the other way.
    """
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
                checkpoint_value REAL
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
        predictions = [
            ("mixed", "cfg_mixed"),
            ("feasible_only", "cfg_feasible"),
            ("spelled_full", "cfg_spelled"),
        ]
        for prediction_hash, config in predictions:
            training_hash = f"train_{prediction_hash}"
            db.execute(
                "INSERT INTO training_runs VALUES (?, 'gbm', ?, 'fwd_ret_15m')",
                (training_hash, config),
            )
            db.execute(
                "INSERT INTO prediction_sets VALUES (?, ?, 'validation', 0)",
                (prediction_hash, training_hash),
            )
            db.execute(
                "INSERT INTO prediction_metrics VALUES (?, 0.1, 0.1, 0.0, 0.2, 10.0)",
                (prediction_hash,),
            )

        # (backtest_hash, prediction_hash, 规格中记录的标的池, sharpe)
        backtests = [
            ("bt_mixed_feasible", "mixed", "cost_feasible", 3.0),
            ("bt_mixed_full", "mixed", None, 0.5),
            ("bt_feasible_only", "feasible_only", "cost_feasible", 2.0),
            # sp500_options 对同一个标的池的写法是显式指定 "full"，
            # 而非省略该键。这里将得分设得低于 `mixed`，这样，如果排名时
            # 只识别两种写法中的一种，就能从排名结果中看出来。
            ("bt_spelled_full", "spelled_full", "full", 0.25),
        ]
        for backtest_hash, prediction_hash, universe, sharpe in backtests:
            signal: dict[str, object] = {"method": "equal_weight_top_k", "top_k": 5}
            # 这里省略该键，而非显式指定 null：`14_backtest` 只在实际应用筛选条件时
            # 才写入 `universe_filter`。
            if universe is not None:
                signal["universe_filter"] = universe
            db.execute(
                "INSERT INTO backtest_runs VALUES (?, ?, ?, 'signal')",
                (backtest_hash, prediction_hash, json.dumps({"strategy": {"signal": signal}})),
            )
            db.execute(
                "INSERT INTO backtest_metrics VALUES (?, ?, 0.1, -0.1, 0.2, 0.1, 1)",
                (backtest_hash, sharpe),
            )


def _ranking(case_dir, **kwargs) -> list[tuple[str, float]]:
    selected = resolve_best_predictions(
        "test",
        "fwd_ret_15m",
        split="validation",
        stage="signal",
        top_n=10,
        case_dir=case_dir,
        **kwargs,
    )
    return list(zip(selected["prediction_hash"].to_list(), selected["sharpe"].to_list()))


def test_unscoped_ranking_mixes_the_two_universes(tmp_path) -> None:
    case_dir = tmp_path / "case"
    _build_registry(case_dir)

    # 这里只记录这种行为，并不表示认可：正因如此，调用方只在一个标的池上做批量回测时，必须明确指定该标的池。
    assert _ranking(case_dir) == [
        ("mixed", 3.0),
        ("feasible_only", 2.0),
        ("spelled_full", 0.25),
    ]


def test_named_universe_ranks_on_that_universe_only(tmp_path) -> None:
    case_dir = tmp_path / "case"
    _build_registry(case_dir)

    assert _ranking(case_dir, universe_filter="cost_feasible") == [
        ("mixed", 3.0),
        ("feasible_only", 2.0),
    ]


def test_full_universe_selects_the_rows_carrying_no_filter(tmp_path) -> None:
    case_dir = tmp_path / "case"
    _build_registry(case_dir)

    # 关键在于，`feasible_only` 没有完整标的池上的回测记录，绝不能出现在排名中；
    # `mixed` 必须采用其完整标的池回测所得的夏普比率，而非其最高夏普比率。
    # `spelled_full` 也会入选，因为省略该键与使用字面量 "full" 表示的是同一个
    # 标的池，这正是该筛选与简单比较 JSON 值是否相等的区别。
    assert _ranking(case_dir, universe_filter="full") == [("mixed", 0.5), ("spelled_full", 0.25)]
    assert _ranking(case_dir, universe_filter="none") == _ranking(case_dir, universe_filter="full")
