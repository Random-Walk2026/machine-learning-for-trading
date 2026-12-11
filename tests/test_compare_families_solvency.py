# 中文说明
# ``compare_families`` 可以排除净值曾跌至负数的回测。
#
# 多空组合的亏损可能超过本金。空头头寸的亏损没有上限，
# 而回测引擎没有追加保证金机制，因此按复利计算的净值会跌破零，后续各期
# 仍以负余额为基数计算。这些回测仍有夏普比率，而且该比率往往高到
# 足以成为模型家族的最大值，并拉高中位数。``max_drawdown`` 低于 -100% 就表示
# 出现了这种情况。
"""``compare_families`` can exclude runs whose equity went negative.

A long-short book can lose more than its capital: the short leg's loss is unbounded
and the engine has no margin call, so equity compounds through zero and later periods
are arithmetic on a negative balance. Those runs still carry a Sharpe, and it is large
often enough to top a family maximum and pull a median. ``max_drawdown`` below -100% is
that condition.
"""

from __future__ import annotations

import sqlite3

from case_studies.utils.backtest_explorer import BacktestExplorer

# 各字段按此顺序构成元组：(prediction_hash, family, sharpe, max_drawdown)，分别表示预测哈希、模型家族、夏普比率和最大回撤。
ROWS = [
    ("solvent_a", "gbm", 1.0, -0.2),
    ("solvent_b", "gbm", 0.5, -0.3),
    ("ruined", "gbm", 9.0, -3.0),
    # 净值恰好为零。此后已无本金可赚取收益，因此达到这一边界就算破产，不能算作仍有偿付能力。
    # 笔记本 12 在配置阶段就已采用这一判定标准。
    ("exactly_zero", "gbm", 7.0, -1.0),
    # 没有回撤记录。这次回测不参与统计，但与破产回测分开计数。
    # 回撤从未测量过，将其算作破产就会凭空多出一次破产。
    ("no_drawdown", "gbm", 8.0, None),
    # 这个模型家族的回测全部破产。它没有可报告的夏普比率，但仍须列出。
    ("wiped", "tabular_dl", 5.0, -2.0),
    # 这次回测已破产，连夏普比率也没有。查询不能因此将其剔除，否则
    # `insolvent` 还没来得及计数，这次回测就已被移除。如果某个模型家族的所有回测
    # 都以这种方式结束，比较结果中就完全看不到这个家族了。
    ("wiped_no_sharpe", "tabular_dl", None, -4.0),
]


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
            CREATE TABLE fold_metrics (prediction_hash TEXT, ic REAL);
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
        for prediction_hash, family, sharpe, max_drawdown in ROWS:
            training_hash = f"train_{prediction_hash}"
            db.execute(
                "INSERT INTO training_runs VALUES (?, ?, ?, 'fwd_ret_5d')",
                (training_hash, family, prediction_hash),
            )
            db.execute(
                "INSERT INTO prediction_sets VALUES (?, ?, 'validation', 0)",
                (prediction_hash, training_hash),
            )
            # 各行的 ic_n_days 相同，因此覆盖度筛选会保留全部四行，
            # 区分它们的唯一条件就是偿付能力。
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
                "INSERT INTO backtest_metrics VALUES (?, ?, 0.1, ?, 0.2, 0.1, 1)",
                (f"bt_{prediction_hash}", sharpe, max_drawdown),
            )


def test_default_keeps_every_run_and_its_columns(tmp_path) -> None:
    # 中文说明
    # 默认关闭此选项，因此原先报告全部回测结果的调用方仍按原样报告。
    #
    # 这也包括保留原有各列。调用此方法的另外五个案例研究都会打印
    # 数据框，增加一列就会改变其笔记本显示的内容。
    """Off by default, so callers that reported on the full population still do.

    The column set is part of that: the five other case studies that call this print
    the frame, and an added column would change what their notebooks render.
    """
    case_dir = tmp_path / "case"
    _build_registry(case_dir)
    families = BacktestExplorer("test", case_dir=case_dir).compare_families()

    assert families.columns == [
        "family",
        "n",
        "sharpe_median",
        "sharpe_max",
        "sharpe_q75",
        "pct_positive",
    ]
    gbm = families.filter(family="gbm")
    assert gbm["n"].item() == 5
    assert gbm["sharpe_max"].item() == 9.0
    # 默认逻辑仍会剔除没有夏普比率的回测，调用方一直按这一口径汇总。
    # 由于不包含 `wiped_no_sharpe`，tabular_dl 只计入一次回测。
    assert families.filter(family="tabular_dl")["n"].item() == 1


def test_exclude_insolvent_reports_the_ruined_rather_than_dropping_them(tmp_path) -> None:
    # 中文说明
    # 统计量根据仍有偿付能力的回测计算，其余回测的数量在旁边列出。
    #
    # 如果直接剔除破产回测而不加说明，就等于仅凭幸存的回测给模型家族排名。
    # ``tabular_dl`` 就是一个例子。它的每次回测都亏光了本金，因此没有
    # 可报告的夏普比率。比较结果仍须列出这个家族，让人看出它的回测全军覆没，
    # 不能让它从比较中消失。
    """The statistics come from the solvent runs; the count of the rest sits beside them.

    Dropping the ruined runs and saying nothing would rank a family by its survivors.
    ``tabular_dl`` is the case that shows it: every run went to zero, so it has no
    Sharpe at all, and it has to remain visible as a family that was wiped out rather
    than disappear from the comparison.
    """
    case_dir = tmp_path / "case"
    _build_registry(case_dir)
    families = BacktestExplorer("test", case_dir=case_dir).compare_families(exclude_insolvent=True)

    gbm = families.filter(family="gbm")
    # 统计量根据 solvent_a 和 solvent_b 计算。`ruined` 和 `exactly_zero` 是
    # 经测量确认破产的回测。`no_drawdown` 不计入这两类，因为从未测量过回撤
    # 不能算作破产。三类的数量之和等于该家族的回测总数。
    assert gbm["n"].item() == 2
    assert gbm["insolvent"].item() == 2
    assert gbm["unknown"].item() == 1
    assert gbm["n"].item() + gbm["insolvent"].item() + gbm["unknown"].item() == 5
    assert gbm["sharpe_max"].item() == 1.0
    assert gbm["sharpe_median"].item() == 0.75
    assert gbm["pct_positive"].item() == 100.0

    wiped = families.filter(family="tabular_dl")
    assert wiped.height == 1
    assert wiped["n"].item() == 0
    # 该家族的两次回测都计入，其中包括没有夏普比率的那次。如果查询
    # 剔除了那次回测，这个家族的两次破产就只会显示一次，而如果某个家族的回测
    # 在结束时全都没有夏普比率，该家族就根本不会出现在这里。
    assert wiped["insolvent"].item() == 2
    assert wiped["unknown"].item() == 0
    assert wiped["sharpe_median"].item() is None
    assert wiped["pct_positive"].item() is None

    # 没有任何一次回测具备偿付能力的模型家族排在最后，不会因为空值排到表首。
    assert families["family"].to_list() == ["gbm", "tabular_dl"]


def test_equity_at_exactly_zero_is_ruin(tmp_path) -> None:
    # 中文说明
    # ``max_drawdown`` 恰好等于 -1.0 是临界情况，也算破产。
    #
    # 回撤为 -100% 表示净值在谷底已降至零。此时已无本金可赚取收益，
    # 因此这次回测的夏普比率与净值进一步跌至负数的回测一样没有意义。
    """``max_drawdown`` of exactly -1.0 is the boundary, and it is on the ruined side.

    A drawdown of -100% means the trough reached zero. Nothing is left to earn a return,
    so its Sharpe is no more meaningful than that of a run that went further negative.
    """
    case_dir = tmp_path / "case"
    _build_registry(case_dir)
    families = BacktestExplorer("test", case_dir=case_dir).compare_families(exclude_insolvent=True)

    # `exactly_zero` 的夏普比率为 7.0，如果把处于边界的回测视为仍有偿付能力，
    # 它就会成为该家族夏普比率最高的回测。
    assert families.filter(family="gbm")["sharpe_max"].item() == 1.0
