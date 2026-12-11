# 中文说明
# 测试数据若发布的候选总体没有任何成员做过回测，生成程序就应明确报告。
#
# `cs-sp500_equity_option_analytics` 在上次通过检查后仅十五分钟，就因 `ZeroDivisionError` 而失败。原因是重新生成到第 08 阶段的测试数据后，30 个新的预测集形成了两个候选总体，测试数据中的所有回测却仍引用两周前的预测。`14_backtest` 只对当前生效的成员做基准排名，结果拿到空数据框，却又除以其行数。
#
# 公开问题 #849 使笔记本能拒绝这种状态并说明原因。这里从另一端处理：生成测试数据时就要报告这种情况，避免把有问题的数据悄悄提交。生成流程本身无法避免出现这种中间状态，因为模型阶段会声明候选总体，回测阶段从第 14 阶段起才会运行，而 `--through-stage 8` 永远不会到达那些阶段。这正是生成程序必须主动报告的原因。
"""A fixture that publishes a population with no backtested member says so.

`cs-sp500_equity_option_analytics` went red on a `ZeroDivisionError` fifteen minutes
after its last green run, because a stage-08 regeneration of the fixture created two
populations over 30 fresh prediction sets while every backtest in the fixture referenced
predictions from two weeks earlier. `14_backtest` scopes its baseline ranking to the
members in force, got an empty frame, and divided by its height.

Public #849 made the notebook refuse and say what is wrong. This is the other half:
the generation that produces the state reports it, so the fixture is not committed with
nobody having been told. It cannot avoid producing it - the model stages declare the
population and the backtest stages are numbers 14 and up, which `--through-stage 8`
never reaches - which is exactly why saying so is what it owes.
"""

from __future__ import annotations

import sqlite3

import pytest

from tests.fixture_registry import unbacktested_populations

SCHEMA = """
CREATE TABLE official_populations (population_hash TEXT PRIMARY KEY, name TEXT);
CREATE TABLE official_population_members (population_hash TEXT, member_hash TEXT, ordinal INTEGER);
CREATE TABLE backtest_runs (backtest_hash TEXT PRIMARY KEY, prediction_hash TEXT, stage TEXT);
"""


@pytest.fixture
def case_dir(tmp_path):
    (tmp_path / "run_log").mkdir()
    db = sqlite3.connect(str(tmp_path / "run_log" / "registry.db"))
    db.executescript(SCHEMA)
    db.commit()
    db.close()
    return tmp_path


def _connect(case_dir):
    return sqlite3.connect(str(case_dir / "run_log" / "registry.db"))


def test_a_population_whose_members_have_no_signal_backtest_is_reported(case_dir):
    db = _connect(case_dir)
    db.execute("INSERT INTO official_populations VALUES ('pop','seoa-gbm-preview')")
    db.executemany(
        "INSERT INTO official_population_members VALUES ('pop',?,?)",
        [("p1", 0), ("p2", 1)],
    )
    db.commit()
    db.close()
    assert unbacktested_populations(case_dir) == [
        {"name": "seoa-gbm-preview", "population_hash": "pop", "members": 2}
    ]


def test_a_population_with_one_backtested_member_is_not_reported(case_dir):
    # 中文说明
    # 有一个成员做过回测就足够了，这样排名的分母就不为零，满足读取方的要求。
    """One is enough: the ranking has a denominator, which is what the read needs."""
    db = _connect(case_dir)
    db.execute("INSERT INTO official_populations VALUES ('pop','seoa-gbm-preview')")
    db.executemany(
        "INSERT INTO official_population_members VALUES ('pop',?,?)", [("p1", 0), ("p2", 1)]
    )
    db.execute("INSERT INTO backtest_runs VALUES ('b','p1','signal')")
    db.commit()
    db.close()
    assert unbacktested_populations(case_dir) == []


def test_a_backtest_at_another_stage_does_not_count(case_dir):
    # 中文说明
    # `14_backtest` 读取的是 `stage='signal'`，资产配置阶段的记录不满足这一条件。
    """`14_backtest` reads `stage='signal'`. An allocation row is not one."""
    db = _connect(case_dir)
    db.execute("INSERT INTO official_populations VALUES ('pop','seoa-gbm-preview')")
    db.execute("INSERT INTO official_population_members VALUES ('pop','p1',0)")
    db.execute("INSERT INTO backtest_runs VALUES ('b','p1','allocation')")
    db.commit()
    db.close()
    assert [p["name"] for p in unbacktested_populations(case_dir)] == ["seoa-gbm-preview"]


def test_a_backtest_against_a_prediction_outside_the_population_does_not_count(case_dir):
    # 中文说明
    # 完全复现第 08 阶段重新生成后的状态：共有 52 项回测，却没有一项属于当前候选总体中的成员。
    """The exact shape the stage-08 regeneration arrived in: 52 backtests, none of them on a member."""
    db = _connect(case_dir)
    db.execute("INSERT INTO official_populations VALUES ('pop','seoa-gbm-preview')")
    db.execute("INSERT INTO official_population_members VALUES ('pop','p_new',0)")
    db.execute("INSERT INTO backtest_runs VALUES ('b','p_old','signal')")
    db.commit()
    db.close()
    assert [p["members"] for p in unbacktested_populations(case_dir)] == [1]


def test_a_population_with_no_members_is_not_reported(case_dir):
    db = _connect(case_dir)
    db.execute("INSERT INTO official_populations VALUES ('pop','empty')")
    db.commit()
    db.close()
    assert unbacktested_populations(case_dir) == []


def test_a_case_study_with_no_registry_reports_nothing(tmp_path):
    assert unbacktested_populations(tmp_path) == []


# 以下是目前以这种状态随仓库发布的测试数据。这些候选总体列出的预测标识，没有一个被同一登记库中的回测引用。因此，`selectable_validation_candidates` 会剔除全部待排序候选，`resolve_canonical_rank1_lineage` 随即拒绝继续。这正是 `tests/overrides.yaml` 中十六条 `no_canonical_selection` 跳过声明所指的问题。其中四条对应 etfs 和 cme_futures 的留出期阶段。
#
# 这些跳过项并非两个案例的策略分析阶段。由于当初对缺陷的描述就是这样写的，有必要澄清：`cme_futures/19_strategy_analysis` 没有被跳过，检查通过；`etfs/20_strategy_analysis` 则因完整运行筛选条件存在 `fixture_shortfall` 而受阻，此事与发布候选总体无关。
#
# 上述检测逻辑有单元测试，`generate_intermediates.py` 也会为其打印提示，但只会报告**本次**运行新增的候选总体。创建某个总体的那次运行结束后，以后的每次运行都会在比较时扣除已提交的总体，因此无人再提示随库分发的数据仍处在这种状态。九个总体中有八个就是如此出现的。这里的断言逐一核对确切名单：若某份测试数据已有自洽的候选总体，就必须移除对应条目，也不能悄无声息地把第九个加进来。
#
# 从生产数据重新抽样无法修复这些标识。它们是在执行 `--through-stage 8`、按测试数据规模重跑模型阶段时生成的，所以生产登记库里根本没有。2026-09-13 与 etfs 的生产记录对照后，12 个标识中命中 0 个。要么把回测阶段运行到这份测试数据中，要么就不提交这些候选总体。
#
# 下方测试被明确列入 `.github/workflows/test.yml` 的 `test-unit-data` 文件清单，理由与该作业对 `tests/test_skip_blockers.py` 的注释相同：它检查的是实际测试数据的性质，而 `test-unit` 不检出测试数据，因此在那边只会跳过，一个断言也不会执行。本文件其余测试使用合成数据，适合纳入常规全量扫描。`test-unit-data` 遇到跳过还会直接失败，因此这项检查不会再次失去作用而无人察觉。
FIXTURES_PUBLISHING_UNBACKTESTED_POPULATIONS = {
    "cme_futures",
    "crypto_perps_funding",
    "etfs",
    "fx_pairs",
    "nasdaq100_microstructure",
    "sp500_options",
    "us_equities_panel",
    "us_firm_characteristics",
}


def test_the_shipped_fixtures_publish_what_they_are_known_to(intermediates_dir):
    if intermediates_dir is None:
        pytest.skip("no test-data intermediates on this checkout")
    unbacked = {
        case_dir.name
        for case_dir in sorted(intermediates_dir.iterdir())
        if (case_dir / "run_log" / "registry.db").is_file() and unbacktested_populations(case_dir)
    }

    assert unbacked == FIXTURES_PUBLISHING_UNBACKTESTED_POPULATIONS
