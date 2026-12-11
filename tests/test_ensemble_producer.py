# 中文说明
# 对预测取均值的集成模型生成器的契约测试。
#
# 在所有案例研究中，只有 ``case_studies/utils/ensemble.py`` 会生成 ``family='ensemble'`` 记录，
# 有三个读取方依赖这些记录：
# ``14_backtest.py`` 的第 2 幕、``20_strategy_analysis`` 和
# ``paired_metrics.py``。最后一个读取方规定，nasdaq 案例中排名第 1 的档位必须满足
# ``family == 'ensemble' AND universe_filter == 'cost_feasible'``。
#
# 这里验证的是即使结果出错也不容易察觉的细节：哪些配置会成为成员，
# 每个成员以哪个检查点加入，以及当一个成员覆盖的数据行与其他成员不同时，
# 必须拒绝它，不能忽略差异继续求平均。
"""Contract tests for the mean-forecast ensemble producer.

``case_studies/utils/ensemble.py`` builds the only ``family='ensemble'`` rows in
the fleet, and three readers depend on them existing:
``14_backtest.py``'s Act 2, ``20_strategy_analysis`` and
``paired_metrics.py``, which pins nasdaq's rank-1 rung on
``family == 'ensemble' AND universe_filter == 'cost_feasible'``.

What is pinned here is the part a wrong answer would not announce: which
configurations are members, which checkpoint each enters at, and that a member
covering different rows than its siblings is refused rather than averaged around.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import polars as pl
import pytest

from case_studies.utils.ensemble import (
    LIGHTGBM_DEFAULT_NUM_LEAVES,
    load_ensemble_declaration,
    mean_forecast,
    member_num_leaves,
    resolve_members,
)


def _registry(tmp_path: Path, rows: list[tuple[str, str, str, str, int]]) -> Path:
    # 中文说明
    # 仅包含 ``resolve_members`` 所读取内容的案例目录。
    """A case dir holding only what ``resolve_members`` reads."""
    case_dir = tmp_path / "case"
    (case_dir / "run_log").mkdir(parents=True)
    db = sqlite3.connect(case_dir / "run_log" / "registry.db")
    db.execute(
        "CREATE TABLE training_runs (training_hash TEXT PRIMARY KEY, family TEXT, "
        "label TEXT, config_name TEXT)"
    )
    db.execute(
        "CREATE TABLE prediction_sets (prediction_hash TEXT PRIMARY KEY, training_hash TEXT, "
        "checkpoint_value INTEGER, split TEXT)"
    )
    for family, label, config_name, prediction_hash, checkpoint in rows:
        # 键由配置和标签共同决定：实际的训练哈希值对应一个
        # （配置，标签）组合。若合并同一配置下的不同标签，就会误用一个标签的
        # 检查点来代替另一个标签的检查点。
        t_hash = f"t_{label}_{config_name}"
        db.execute(
            "INSERT OR IGNORE INTO training_runs VALUES (?,?,?,?)",
            (t_hash, family, label, config_name),
        )
        db.execute(
            "INSERT INTO prediction_sets VALUES (?,?,?,?)",
            (prediction_hash, t_hash, checkpoint, "validation"),
        )
    db.commit()
    db.close()
    return case_dir


def test_default_preset_num_leaves_is_the_library_default():
    # `default_*` 没有声明 num_leaves，它是否符合
    # `<= 31` 这条规则，决定了集成模型包含 12 个还是 9 个成员。
    assert member_num_leaves("default_mae") == LIGHTGBM_DEFAULT_NUM_LEAVES
    assert member_num_leaves("leaves_7_mae") == 7
    assert member_num_leaves("leaves_63_mae") == 63


def test_members_are_the_last_checkpoint_of_each_qualifying_config(tmp_path):
    case_dir = _registry(
        tmp_path,
        [
            ("gbm", "fwd_ret_60m", "leaves_7_mae", "p_l7_50", 50),
            ("gbm", "fwd_ret_60m", "leaves_7_mae", "p_l7_500", 500),
            ("gbm", "fwd_ret_60m", "leaves_63_mae", "p_l63_500", 500),
            ("gbm", "fwd_ret_60m", "default_mae", "p_def_500", 500),
            ("linear", "fwd_ret_60m", "ols", "p_ols", 1),
            ("gbm", "fwd_ret_15m", "leaves_7_mae", "p_other_label", 500),
        ],
    )
    admissible = {"p_l7_50", "p_l7_500", "p_l63_500", "p_def_500", "p_ols", "p_other_label"}
    members = resolve_members(
        case_dir, label="fwd_ret_60m", max_num_leaves=31, admissible=admissible
    )
    assert members["config_name"].to_list() == ["default_mae", "leaves_7_mae"]
    # 每种配置只取一行：选取 500 棵树的检查点，不选 50 棵树的检查点。
    assert members["prediction_hash"].to_list() == ["p_def_500", "p_l7_500"]
    assert members["num_leaves"].to_list() == [LIGHTGBM_DEFAULT_NUM_LEAVES, 7]

    # 不应用这条规则时，叶节点数为 63 的配置也会入选。
    unfiltered = resolve_members(case_dir, label="fwd_ret_60m", admissible=admissible)
    assert "leaves_63_mae" in unfiltered["config_name"].to_list()


def test_no_qualifying_member_raises_rather_than_returning_an_empty_frame(tmp_path):
    case_dir = _registry(tmp_path, [("gbm", "fwd_ret_60m", "leaves_63_mae", "p", 500)])
    with pytest.raises(ValueError, match="more than 31 leaves"):
        resolve_members(case_dir, label="fwd_ret_60m", max_num_leaves=31, admissible={"p"})
    with pytest.raises(ValueError, match="nothing to average"):
        resolve_members(case_dir, label="no_such_label", admissible={"p"})
    with pytest.raises(ValueError, match="retired generation"):
        resolve_members(case_dir, label="fwd_ret_60m", admissible=set())


def test_a_retired_generation_does_not_win_on_checkpoint_number(tmp_path):
    # 中文说明
    # 准入过滤器要防止的缺陷。
    #
    # 重新拟合会为同名配置产生第二次训练运行。如果已停用的那一代训练得更久，
    # 比如有 500 棵树，而当前一代只有 300 棵，那么
    # 按配置名分组并选取检查点值最大的记录，就会把已停用的预测纳入
    # 集成模型，而它所用的配置名看起来仍然正确。
    #
    # 测试验证两种情况：同时传入两代时，函数会拒绝并指出是哪两代；
    # 只传入一代时，函数就选中这一代。拒绝处理能让准入过滤器的缺失显现出来：
    # 调用方如果忘记使用它，就会收到列出两个训练哈希值的错误消息，
    # 而不会得到用错误的那一代构建的集成模型。
    """The defect the admissibility filter exists to stop.

    A refit gives a configuration a second training run under the same name. If
    the retired generation ran longer - 500 trees against the current 300 - then
    grouping by configuration name and taking the largest checkpoint puts the
    retired forecast in the ensemble, under the right configuration's name.

    Both halves are asserted: offered both generations the function refuses and
    names them, and offered one it resolves to that one. The refusal is what makes
    the admissibility filter's absence visible - a caller that forgets it gets an
    error naming two training hashes, not an ensemble built from the wrong one.
    """
    case_dir = tmp_path / "case"
    (case_dir / "run_log").mkdir(parents=True)
    db = sqlite3.connect(case_dir / "run_log" / "registry.db")
    db.execute(
        "CREATE TABLE training_runs (training_hash TEXT PRIMARY KEY, family TEXT, "
        "label TEXT, config_name TEXT)"
    )
    db.execute(
        "CREATE TABLE prediction_sets (prediction_hash TEXT PRIMARY KEY, training_hash TEXT, "
        "checkpoint_value INTEGER, split TEXT)"
    )
    # 同一配置的两代训练运行中，已停用的那一代训练得更久。
    db.execute("INSERT INTO training_runs VALUES ('t_old','gbm','fwd_ret_60m','leaves_7_mae')")
    db.execute("INSERT INTO training_runs VALUES ('t_new','gbm','fwd_ret_60m','leaves_7_mae')")
    db.execute("INSERT INTO prediction_sets VALUES ('p_retired','t_old',500,'validation')")
    db.execute("INSERT INTO prediction_sets VALUES ('p_current','t_new',300,'validation')")
    db.execute("INSERT INTO training_runs VALUES ('t_d','gbm','fwd_ret_60m','default_mae')")
    db.execute("INSERT INTO prediction_sets VALUES ('p_d','t_d',500,'validation')")
    db.commit()
    db.close()

    with pytest.raises(ValueError, match="more than one live training run") as offered_both:
        resolve_members(
            case_dir,
            label="fwd_ret_60m",
            max_num_leaves=31,
            admissible={"p_retired", "p_current", "p_d"},
        )
    # 错误消息必须指出配置名和两个哈希值，因为修复问题需要停用其中一次训练运行，
    # 而调用方只知道数量无法做到这一点。
    message = str(offered_both.value)
    assert "leaves_7_mae" in message
    assert "t_old" in message
    assert "t_new" in message
    assert "default_mae" not in message

    current_only = resolve_members(
        case_dir, label="fwd_ret_60m", max_num_leaves=31, admissible={"p_current", "p_d"}
    )
    assert current_only["prediction_hash"].to_list() == ["p_d", "p_current"]


def test_two_live_generations_at_the_same_checkpoint_are_refused(tmp_path):
    # 中文说明
    # 检查点数值相同时，无法据此选出其中一代。
    #
    # 同一配置按相同计划进行的两次训练运行具有相同的检查点值，
    # 因此在不稳定排序后调用 `group_by(...).last()`，两者都有可能被选中。
    # 这种注册表状态是合法的：各个群体独立命名，因此用另一个名称发布第二次
    # 运行不会停用任何已有运行。但由此得到的集成模型并不合法，
    # 因为两次调用即使读取同一份注册表，参与求平均的成员
    # 也可能不同。
    """The tie the checkpoint number cannot break.

    Two runs of one configuration on the same schedule carry the same checkpoint
    value, so `group_by(...).last()` over an unstable sort picks either one. The
    registry state is legitimate - populations are named independently, so a second
    run published under a second name retires nothing - and the ensemble it implies
    is not, because the member it averages would differ between two calls that read
    the same registry.
    """
    case_dir = tmp_path / "case"
    (case_dir / "run_log").mkdir(parents=True)
    db = sqlite3.connect(case_dir / "run_log" / "registry.db")
    db.execute(
        "CREATE TABLE training_runs (training_hash TEXT PRIMARY KEY, family TEXT, "
        "label TEXT, config_name TEXT)"
    )
    db.execute(
        "CREATE TABLE prediction_sets (prediction_hash TEXT PRIMARY KEY, training_hash TEXT, "
        "checkpoint_value INTEGER, split TEXT)"
    )
    db.execute("INSERT INTO training_runs VALUES ('t_a','gbm','fwd_ret_60m','leaves_7_mae')")
    db.execute("INSERT INTO training_runs VALUES ('t_b','gbm','fwd_ret_60m','leaves_7_mae')")
    db.execute("INSERT INTO prediction_sets VALUES ('p_a','t_a',500,'validation')")
    db.execute("INSERT INTO prediction_sets VALUES ('p_b','t_b',500,'validation')")
    db.execute("INSERT INTO training_runs VALUES ('t_d','gbm','fwd_ret_60m','default_mae')")
    db.execute("INSERT INTO prediction_sets VALUES ('p_d','t_d',500,'validation')")
    db.commit()
    db.close()

    with pytest.raises(ValueError, match="more than one live training run"):
        resolve_members(
            case_dir, label="fwd_ret_60m", max_num_leaves=31, admissible={"p_a", "p_b", "p_d"}
        )

    resolved = resolve_members(
        case_dir, label="fwd_ret_60m", max_num_leaves=31, admissible={"p_a", "p_d"}
    )
    assert resolved["prediction_hash"].to_list() == ["p_d", "p_a"]


def test_one_member_is_not_an_ensemble(monkeypatch):
    with pytest.raises(ValueError, match="at least two members"):
        mean_forecast("any_case_study", ["only_one"])


def _frame(n: int, score: float) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "fold_id": [0] * n,
            "symbol": ["AAA"] * n,
            "timestamp": pl.datetime_range(
                pl.datetime(2024, 1, 1),
                pl.datetime(2024, 1, 1) + pl.duration(minutes=n - 1),
                interval="1m",
                eager=True,
            ),
            "y_true": [0.01] * n,
            "y_score": [score] * n,
        }
    )


def test_members_that_cover_different_rows_are_refused(monkeypatch):
    frames = {"a": _frame(10, 1.0), "b": _frame(9, 3.0)}
    monkeypatch.setattr("case_studies.utils.registry.read_predictions", lambda _cs, h: frames[h])
    with pytest.raises(ValueError, match="must cover the same rows"):
        mean_forecast("cs", ["a", "b"])


def test_the_forecast_is_the_mean_of_its_members(monkeypatch):
    frames = {"a": _frame(10, 1.0), "b": _frame(10, 3.0), "c": _frame(10, 5.0)}
    monkeypatch.setattr("case_studies.utils.registry.read_predictions", lambda _cs, h: frames[h])
    out = mean_forecast("cs", ["a", "b", "c"])
    assert out.height == 10
    assert out["y_score"].to_list() == [3.0] * 10
    # 真实值列原样保留，不参与求平均。输出采用标准模式，
    # 其他所有模型族的预测数据框也都统一转换为这一模式。
    assert out.columns == ["fold_id", "symbol", "timestamp", "y_true", "y_score"]


def test_nasdaq_declares_an_ensemble_and_every_other_case_study_does_not():
    declared = load_ensemble_declaration("nasdaq100_microstructure")
    assert declared is not None
    assert declared["member_family"] == "gbm"
    assert declared["max_num_leaves"] == 31
    # 第 2 幕严格按 slots == 10 和 entry_q == 0.9 筛选承载预测的方案，因此
    # 重点展示的实验方案名称必须体现这两个条件。
    assert "s10" in declared["featured_scheme"]
    assert "lq90" in declared["featured_scheme"]
    assert declared["universe_filter"] == "cost_feasible"
    assert load_ensemble_declaration("sp500_options") is None


def test_a_row_the_sweep_excluded_cannot_enter_through_the_ensemble(tmp_path):
    # 中文说明
    # 候选池决定哪些预测能成为成员，而目录候选池与参数扫描的候选池不同。
    #
    # `14_backtest.py` 以前传给 `resolve_members` 的是目录筛选结果，
    # 即 `admissible_prediction_hashes`，其中包含完整且未停用的预测。这项筛选先于
    # `prediction_members_in_force` 执行，后者再根据各群体发布的预测和
    # 横截面覆盖情况缩小扫描范围。一条完整、未停用但*未发布*的记录
    # 能通过第一条规则，却会被第二条规则排除。因此，它的预测可能被计入均值，
    # 进入参数扫描从未回测过的承载方案；发布集成模型
    # 又会将它传至下游。2026-09-13，目录中有 784 条记录，实际扫描了 162 条。
    #
    # 这里的 `leaves_15_mae` 就是这样一条记录。两个断言互为对照：
    # 注册表相同，调用相同，只有候选池不同。
    """The pool decides membership, and the catalog pool is not the sweep's pool.

    `14_backtest.py` used to hand `resolve_members` the catalog filter -
    `admissible_prediction_hashes`, complete and not retired - computed before
    `prediction_members_in_force` narrowed the sweep on what the populations publish
    and on cross-sectional coverage. A complete, unretired, *unpublished* row is
    admissible under the first rule and refused by the second, so it could be
    averaged into a carrier the sweep never backtested, and publishing the ensemble
    would carry it downstream. 784 catalog rows against 162 swept on 2026-09-13.

    `leaves_15_mae` here is that row. The two assertions are each other's control:
    the same registry, the same call, and only the pool differs.
    """
    case_dir = _registry(
        tmp_path,
        [
            ("gbm", "fwd_ret_60m", "leaves_7_mae", "p_l7", 500),
            ("gbm", "fwd_ret_60m", "leaves_15_mae", "p_l15_unpublished", 500),
        ],
    )
    swept = {"p_l7"}
    members = resolve_members(case_dir, label="fwd_ret_60m", max_num_leaves=31, admissible=swept)
    assert members["config_name"].to_list() == ["leaves_7_mae"]
    assert "p_l15_unpublished" not in members["prediction_hash"].to_list()

    # 阴性对照：换用目录候选池时，同样的调用会接受这条记录。因此，
    # 上面的断言验证了候选池的作用，排除了另一种解释，即测试夹具中
    # 本来就只有一条记录符合条件。
    catalog = {"p_l7", "p_l15_unpublished"}
    admitted = resolve_members(case_dir, label="fwd_ret_60m", max_num_leaves=31, admissible=catalog)
    assert "p_l15_unpublished" in admitted["prediction_hash"].to_list()
