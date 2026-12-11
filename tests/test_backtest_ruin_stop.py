# 中文说明
# 账户亏光本金时就停止交易。
#
# 2026-09-07 对 `us_firm_characteristics` 注册表的测量显示，46 次已登记的
# 回测出现过低于 -100% 的单期收益率，因此按复利计算的账户净值跌破了
# 零，`(1 + r)` 使此后每一期的净值符号都发生反转。其中情况最严重的回测
# `e7708f4f376a` 报告的夏普比率为 1.547，复合年增长率为 0.687，总收益率却为
# -202.3。下面的序列模拟了这次回测的收益走势。
"""An account that loses its capital stops there.

Measured on the `us_firm_characteristics` registry, 2026-09-07: 46 registered
backtests hold a period return below -100%, so their equity compounds through
zero and `(1 + r)` inverts the sign of every later period. The worst of them,
`e7708f4f376a`, reports sharpe 1.547 and cagr 0.687 against a total return of
-202.3. The series below is that run's shape.
"""

from __future__ import annotations

import math
import sqlite3
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from case_studies.utils.backtest_runner import compute_portfolio_metrics

# 共 109 个月度期间，其中一个月的收益率为 -103.42%，与 e7708f4f376a 的记录一致。
_RUINED = np.array([0.03] * 40 + [-1.0342] + [0.03] * 68)
_SOLVENT = np.array([0.03] * 40 + [-0.30] + [0.03] * 68)


def _metrics(returns: np.ndarray) -> dict:
    return compute_portfolio_metrics(returns, periods_per_year=12, uncertainty=False)


def test_a_bankrupt_path_reports_no_sharpe() -> None:
    # 中文说明
    # 原有缺陷：净值跌破零的收益路径仍参与排名。
    """The defect: a path whose equity crossed zero was still ranked."""
    out = _metrics(_RUINED)
    assert out["ruin"] == 1.0
    assert math.isnan(out["sharpe"])
    assert math.isnan(out["sortino"])
    assert math.isnan(out["calmar"])


def test_the_unrankable_value_survives_the_round_trip_a_reader_makes() -> None:
    # 中文说明
    # 使用 NaN，这样 SQLite 会将其存为 NULL，笔记本中的 `f"{x:.3f}"` 也仍能正常输出。
    #
    # 如果使用 None，`12_portfolio_management` 在输出进度时就会触发 TypeError，
    # 而其中的 `except Exception` 会将其计为一次执行失败，
    # 导致已成功登记的回测被报告为失败。
    """NaN, so that SQLite stores NULL and a notebook's `f"{x:.3f}"` still prints.

    A None would reach `12_portfolio_management`'s progress line as a TypeError,
    which its `except Exception` counts as a failed execution - a run that
    registered successfully reported as a failure.
    """
    sharpe = _metrics(_RUINED)["sharpe"]
    assert f"{sharpe:.3f}" == "nan"
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE m (sharpe REAL)")
    db.execute("INSERT INTO m VALUES (?)", (sharpe,))
    db.execute("INSERT INTO m VALUES (2.0)")
    assert db.execute("SELECT COUNT(*) FROM m WHERE sharpe IS NOT NULL").fetchone()[0] == 1
    assert db.execute("SELECT sharpe FROM m ORDER BY sharpe DESC").fetchall() == [(2.0,), (None,)]


def test_a_path_that_ruins_in_its_first_period_still_reports_the_loss() -> None:
    # 中文说明
    # 诊断库以截至当期的最大值为除数，该值为零，因此返回 NaN。
    #
    # `_safe` 曾将这个结果转换为 0.0 的回撤，与 `ruin=1` 并列，
    # 看起来就像账户破产却毫无损失。
    """The diagnostic library divides by a running maximum of zero and returns NaN.

    `_safe` turned that into a drawdown of 0.0 beside `ruin=1`, which reads as a
    bankruptcy that cost nothing.
    """
    out = compute_portfolio_metrics(np.array([-1.2, 0.1]), periods_per_year=12, uncertainty=False)
    assert out["ruin"] == 1.0
    assert out["max_drawdown"] == -1.0
    assert out["total_return"] == -1.0
    assert out["cagr"] == -1.0


def test_a_single_period_wipeout_is_not_a_flat_series() -> None:
    # 中文说明
    # 处理短序列的分支曾将所有指标都报为零，包括破产标记。
    """The short branch reported zeros for every metric, ruin included."""
    out = compute_portfolio_metrics(np.array([-1.2]), periods_per_year=12, uncertainty=False)
    assert out["ruin"] == 1.0
    assert out["total_return"] == -1.0
    assert out["max_drawdown"] == -1.0
    assert math.isnan(out["sharpe"])


def test_a_bankrupt_path_reports_the_loss_it_actually_took() -> None:
    # 中文说明
    # 应报告本金全部损失，而非原始序列连乘后符号反转的结果。
    """Total loss of capital, not the sign-flipped product of the raw series."""
    out = _metrics(_RUINED)
    assert out["total_return"] == -1.0
    assert out["max_drawdown"] == -1.0
    assert out["cagr"] == -1.0
    assert out["ruin_period"] == 40.0


def test_a_solvent_path_is_untouched() -> None:
    # 中文说明
    # 对照情形：收益路径的形态相同，但亏损在账户可承受的范围内，所有指标均保留。
    """The control: the same shape with a survivable loss keeps every metric."""
    out = _metrics(_SOLVENT)
    assert out["ruin"] == 0.0
    assert out["ruin_period"] is None
    assert not math.isnan(out["sharpe"])
    assert out["total_return"] > 0.0


def test_the_stop_floors_equity_at_zero_and_holds_it_there() -> None:
    from case_studies.utils.backtest_runner import apply_ruin_stop

    stopped, index = apply_ruin_stop(_RUINED)
    assert index == 40
    assert stopped[39] == 0.03  # 破产前各期的收益率保持原值
    assert stopped[40] == -1.0  # 引擎未对债权人建模
    assert (stopped[41:] == 0.0).all()  # 没有本金，就没有头寸，也没有收益
    assert float(np.cumprod(1.0 + stopped)[-1]) == 0.0


def test_the_stop_is_idempotent() -> None:
    from case_studies.utils.backtest_runner import apply_ruin_stop

    once, first = apply_ruin_stop(_RUINED)
    twice, second = apply_ruin_stop(once)
    assert first == second == 40
    assert (once == twice).all()


def test_a_solvent_series_passes_through_the_stop_unchanged() -> None:
    from case_studies.utils.backtest_runner import apply_ruin_stop

    stopped, index = apply_ruin_stop(_SOLVENT)
    assert index is None
    assert (stopped == _SOLVENT).all()


def test_the_registered_return_path_stops_where_the_account_does() -> None:
    from case_studies.utils.backtest_runner import stop_returns_at_ruin

    frame = pl.DataFrame(
        {
            "timestamp": pl.date_range(
                pl.date(2009, 1, 1), pl.date(2009, 1, 1) + pl.duration(days=108), eager=True
            ),
            "daily_return": _RUINED,
        }
    )
    stopped, index = stop_returns_at_ruin(frame)
    assert index == 40
    assert stopped.height == frame.height
    assert stopped["timestamp"].to_list() == frame["timestamp"].to_list()
    assert stopped["daily_return"].to_list()[40:] == [-1.0] + [0.0] * 68


def test_a_loss_that_the_book_survives_is_not_ruin() -> None:
    # 中文说明
    # 单期收益率低于 -100% 本身并不意味着破产：前期收益可以抵消这笔亏损。
    """A period return below -100% is not by itself ruin: prior gains absorb it."""
    from case_studies.utils.backtest_runner import apply_ruin_stop

    # 账户净值先达到 4.0，随后一期收益率为 -120%，净值降至 -0.8，仍属破产。
    through_zero, index = apply_ruin_stop(np.array([1.0, 1.0, -1.2, 0.1]))
    assert index == 2
    # 账户净值从 4.0 起步，经历收益率为 -60% 的一期后仍有 1.6，属于回撤，并未破产。
    survived, no_index = apply_ruin_stop(np.array([1.0, 1.0, -0.6, 0.1]))
    assert no_index is None
    assert (survived == np.array([1.0, 1.0, -0.6, 0.1])).all()


def test_a_common_support_ranking_puts_a_bankrupt_candidate_last() -> None:
    # 中文说明
    # 在 Polars 中按降序排列夏普比率时，空值不能排在最前面。
    #
    # SQL 执行 `ORDER BY ... DESC` 时会将 NULL 排在最后，Polars 默认却将空值排在最前面，
    # 因此读取这些指标进行排名时，必须显式指定将空值排在最后。
    """A null Sharpe must not sort to the top of a descending polars sort.

    SQL puts NULLs last on `ORDER BY ... DESC`; polars puts them first unless
    told otherwise, so the ranking that reads these metrics has to say so.
    """
    from case_studies.utils.strategy_analysis import rank_returns_on_common_support

    timestamps = pl.datetime_range(
        pl.datetime(2009, 1, 1), pl.datetime(2009, 1, 1) + pl.duration(days=108), "1d", eager=True
    )
    ranking = rank_returns_on_common_support(
        {
            "ruined": pl.DataFrame({"timestamp": timestamps, "daily_return": _RUINED}),
            "solvent": pl.DataFrame({"timestamp": timestamps, "daily_return": _SOLVENT}),
        },
        periods_per_year=12,
    )
    assert ranking["backtest_hash"].to_list() == ["solvent", "ruined"]
    assert ranking["sharpe"][1] is None


def test_a_comparison_window_that_misses_the_ruin_does_not_make_it_rankable() -> None:
    # 中文说明
    # 共同的比较区间可能在账户亏光本金的那一期之前就结束。
    #
    # 即使只看破产前几个月的表现，已破产的投资组合也不能作为策略参与排名。
    # 否则，仅仅因为比较时碰巧选中了这个区间，它就会排在一个夏普比率为负、
    # 但仍有偿付能力的候选策略之前。
    """The intersection can end before the period that wiped the account out.

    A bankrupt book restricted to the months before it went bankrupt is not a
    rankable strategy, and it would otherwise outrank a solvent candidate with a
    negative Sharpe on the strength of the window the comparison happened to pick.
    """
    from case_studies.utils.strategy_analysis import rank_returns_on_common_support

    early = pl.datetime_range(
        pl.datetime(2009, 1, 1), pl.datetime(2009, 1, 1) + pl.duration(days=29), "1d", eager=True
    )
    full = pl.datetime_range(
        pl.datetime(2009, 1, 1), pl.datetime(2009, 1, 1) + pl.duration(days=108), "1d", eager=True
    )
    ranking = rank_returns_on_common_support(
        {
            # 在第 40 期破产，远在下方 30 天的重叠区间结束之后。
            "ruined": pl.DataFrame({"timestamp": full, "daily_return": _RUINED}),
            "losing": pl.DataFrame({"timestamp": early, "daily_return": [-0.01] * 30}),
        },
        periods_per_year=12,
    )
    assert ranking["backtest_hash"].to_list() == ["losing", "ruined"]
    assert ranking["sharpe"][1] is None


def test_the_plumbing_test_refuses_a_bankrupt_random_run(monkeypatch) -> None:
    # 中文说明
    # 没有可与容差比较的夏普比率，因此测试会说明原因。
    """No Sharpe to compare against the tolerance, so it says why."""
    from types import SimpleNamespace

    import case_studies.utils.backtest_runner as br

    spec = {
        "version": 2,
        "strategy": {"rebalance": {"mode": "vectorized"}},
        "backtest_config": {},
    }
    predictions = pl.DataFrame(
        {
            "timestamp": [pl.datetime(2024, 1, 1)] * 2,
            "symbol": ["A", "B"],
            "y_score": [0.8, 0.2],
            "y_true": [0.1, -0.1],
        }
    )
    monkeypatch.setattr(br, "get_backtest_config", lambda _: object())
    monkeypatch.setattr(br, "ensure_backtest_spec", lambda *args, **kwargs: args[2])
    monkeypatch.setattr(
        br,
        "run_backtest",
        lambda *a, **k: SimpleNamespace(
            metrics={"sharpe": None, "ruin": 1.0, "ruin_period": 40.0, "n_periods": 109}
        ),
    )

    with pytest.raises(ValueError, match="went bankrupt at period 40.0 of 109"):
        br.run_plumbing_test(
            "demo", pl.DataFrame(), spec, predictions=predictions, label="fwd_ret_1m", seed=7
        )


def test_a_bankrupt_run_served_from_the_cache_still_formats(monkeypatch, tmp_path) -> None:
    # 中文说明
    # 已完成即跳过的分支会从 SQLite 读回指标，而 NaN 在 SQLite 中存为 NULL。
    #
    # 因此，读取缓存的破产回测时，`None` 会被传给 `f"{sharpe:.3f}"` 所在的那些代码行，而使用 NaN 本就是为了让这些行正常输出。
    # 结果，同一处代码对刚算出的回测能正常输出，对缓存的回测却会报错。
    """The skip-if-complete branch reads metrics back out of SQLite, where NaN is NULL.

    So a cached bankrupt run handed `None` to the same `f"{sharpe:.3f}"` lines the
    NaN exists to protect, and failed where a freshly computed one printed.
    """
    import case_studies.utils.backtest_runner as br
    import case_studies.utils.conformal as conformal
    import case_studies.utils.registry.store as store

    case_dir = tmp_path / "cs"
    run_log = case_dir / "run_log"
    backtest_dir = run_log / "backtest" / "cachedhash"
    backtest_dir.mkdir(parents=True)
    pl.DataFrame({"timestamp": [datetime(2009, 1, 1)], "daily_return": [0.0]}).write_parquet(
        backtest_dir / "daily_returns.parquet"
    )
    with sqlite3.connect(run_log / "registry.db") as db:
        db.execute(
            "CREATE TABLE backtest_metrics (backtest_hash TEXT PRIMARY KEY, computed_at TEXT, "
            "sharpe REAL, total_return REAL, ruin REAL)"
        )
        # 引擎写入的是 NaN，存入数据库后变为 NULL。
        db.execute(
            "INSERT INTO backtest_metrics VALUES ('cachedhash', 'now', ?, -1.0, 1.0)",
            (float("nan"),),
        )
    assert (
        sqlite3.connect(run_log / "registry.db")
        .execute("SELECT sharpe FROM backtest_metrics")
        .fetchone()[0]
        is None
    )

    monkeypatch.setattr(br, "get_backtest_config", lambda _: object())
    monkeypatch.setattr(br, "ensure_backtest_spec", lambda *args, **kw: args[2])
    monkeypatch.setattr(conformal, "ensure_conformal_calibration_identity", lambda spec: spec)
    monkeypatch.setattr(br, "substitute_continuous_return_for_classification", lambda p, *_: p)
    monkeypatch.setattr(store, "_case_dir", lambda _cs: case_dir)
    monkeypatch.setattr(
        br,
        "_refuse_an_allocation_that_produced_no_target",
        lambda *a, **k: None,
        raising=False,
    )

    from case_studies.utils.registry import completeness

    monkeypatch.setattr(
        completeness,
        "backtest_run_status",
        lambda *a, **k: SimpleNamespace(
            complete=True, backtest_hash="cachedhash", summary=lambda: "cached"
        ),
    )
    import case_studies.utils.registry as registry

    monkeypatch.setattr(
        registry,
        "backtest_run_status",
        lambda *a, **k: SimpleNamespace(
            complete=True, backtest_hash="cachedhash", summary=lambda: "cached"
        ),
    )
    monkeypatch.setattr(registry, "backtest_dir", lambda _cs, h: backtest_dir)

    spec = {
        "version": 2,
        "strategy": {
            "signal": {"method": "equal_weight_top_k", "top_k": 1, "long_short": False},
            "rebalance": {"mode": "vectorized", "cadence": "daily", "step": 1},
        },
        "backtest_config": {"cash": {"initial": 1.0}, "account": {}},
    }
    result = br.run_backtest(
        "us_firm_characteristics",
        "pred1",
        spec,
        prices=pl.DataFrame({"timestamp": [datetime(2024, 1, 1)], "symbol": ["A"], "close": [1.0]}),
        predictions=pl.DataFrame(
            {
                "timestamp": [datetime(2024, 1, 1)],
                "symbol": ["A"],
                "y_score": [1.0],
                "y_true": [0.1],
            }
        ),
        register=True,
    )
    assert result.metrics["ruin"] == 1.0
    assert math.isnan(result.metrics["sharpe"])
    # 每得到一个参数扫描结果，都会执行 `12_portfolio_management.py:245` 这一行。
    assert f"Sharpe={result.metrics.get('sharpe', 0):.3f}" == "Sharpe=nan"
