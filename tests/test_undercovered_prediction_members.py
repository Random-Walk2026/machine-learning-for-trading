# 中文说明
# `13_model_analysis` 对当前参与排名的成员进行排序前所做的检查。
#
# 相邻的 `incompletely_registered_predictions` 检查成员是否已完成运行。这里检查的是另一个问题：
# 在根据该成员的输入本可以评分的键中，究竟有多少个实际得到了评分？
# 一个模型族即使只为标的池中的一半标的在每个决策日评分，也能完成运行，
# 而且 `ic_n_days` 还能并列最高，但它与同场排名的另一个模型族
# 做的其实是不同的实验。
#
# 本文件验证以下两点。此前两处问题都因缺少测试而随版本发布：
#
# - SQL 查询本身能否执行。查询曾选取 `t.case_study`，但 `training_runs` 中没有这一列，因此
#   每次有成员待检查时，调用都会抛出 `sqlite3.OperationalError`；没有成员待检查时则总是
#   返回 `{}`，看起来就像“已检查，一切正常”。
# - 衡量成员覆盖率的基准是特征面板，而非成员自己声明的范围。
#   在 sp500_equity_option_analytics 上实测，`deep_learning` 覆盖了面板的 65.0%，
#   对 548 个标的中的 262 个从未评分，而 `linear`、`gbm` 和 `tabular_dl` 的覆盖率为 100.0%，
#   仅漏掉一个标的。它为自己声明的每个键都给出了评分，因为那 262 个标的在声明时就已被排除。
#   因此，按成员自己的声明衡量，就会把深度学习这一半的成员全部判为覆盖完整。
#
# 如果一次运行只拿到了面板的一部分，就不能用整张面板作分母。
# 交叉验证折的范围取自该次运行的规格，而以缩减层级登记的成员会标记为未经测量，
# 不会被剔除。文件末尾的两个测试类检验的就是这两种情况。
"""The check `13_model_analysis` makes before it ranks the members in force.

`incompletely_registered_predictions` next door asks whether a member finished. This asks
a different question: of the keys the member's inputs let it score, how many did it
deliver? A family that scores every decision date for half the universe finishes, and ties
the maximum on `ic_n_days`, and is a different experiment from the peer it is ranked
against.

Two things this file pins, both of which shipped broken because nothing exercised them:

- the SQL runs at all. It selected `t.case_study`, which `training_runs` does not have, so
  every call with a member to check raised `sqlite3.OperationalError` and every call with
  nothing to check returned `{}` - the shape that reads as "checked, all fine".
- a member is charged against the feature panel and not against its own declaration.
  Measured on sp500_equity_option_analytics: `deep_learning` carries 65.0% of the panel and
  never scores 262 of 548 symbols, while `linear`, `gbm` and `tabular_dl` carry 100.0% and
  miss one. It delivers every key it declared, because the declaration is where those 262
  went, so charging a member its own declaration reports the whole deep-learning half whole.

What the panel is not the denominator for is a run that was handed less than the panel. The
fold axis comes from the run's spec, and a member registered at a reduced tier is reported
unmeasured rather than dropped - the two classes at the end of this file.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from case_studies.utils import coverage as coverage_module
from case_studies.utils.notebook_contracts import (
    _reduced_tier_members,
    undercovered_prediction_members,
)

WHOLE = "aaaa11112222"
SHORT = "bbbb33334444"
UNDECLARED = "cccc55556666"

# : `training_runs` 实际包含的列。在此明确列出，以便查询引用不存在的列时就会失败。
TRAINING_RUNS_COLUMNS = (
    "training_hash TEXT PRIMARY KEY, family TEXT, label TEXT, config_name TEXT, "
    "spec_json TEXT, created_at TEXT, git_commit TEXT, entry_point TEXT, "
    "started_at TEXT, elapsed_s REAL, runtime_json TEXT, identity_version INTEGER, "
    "execution_tier TEXT"
)

SESSIONS = [f"2024-{1 + day // 28:02d}-{1 + day % 28:02d}" for day in range(100)]
ENTITIES = ["AAA", "BBB"]


def _panel_rows() -> list[tuple[str, str]]:
    return [(entity, session) for entity in ENTITIES for session in SESSIONS]


@pytest.fixture
def case_dir(tmp_path: Path) -> Path:
    case_dir = tmp_path / "case"
    (case_dir / "run_log").mkdir(parents=True)
    (case_dir / "features").mkdir()
    (case_dir / "labels").mkdir()

    panel = pl.DataFrame(
        {
            "symbol": [entity for entity, _ in _panel_rows()],
            "timestamp": [session for _, session in _panel_rows()],
            "feature_a": [1.0] * len(_panel_rows()),
        }
    ).with_columns(pl.col("timestamp").str.to_date())
    panel.write_parquet(case_dir / "features" / "financial.parquet")

    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        db.execute(f"CREATE TABLE training_runs ({TRAINING_RUNS_COLUMNS})")
        db.execute(
            "CREATE TABLE prediction_sets "
            "(prediction_hash TEXT PRIMARY KEY, training_hash TEXT, split TEXT)"
        )
    return case_dir


def _register(
    case_dir: Path,
    member: str,
    *,
    delivered: int,
    declared: int | None,
    folds: list[int] | None = None,
    tier: str | None = None,
    split: str = "validation",
) -> None:
    # 中文说明
    # 写入一个成员，记录其 ``delivered`` 行预测结果和声明的预期行数。
    """Write one member with ``delivered`` prediction rows and a declared expectation."""
    spec = {"computation": {}}
    if declared is not None:
        spec["computation"]["expected_prediction_keys"] = {"n_rows": declared}
    if folds is not None:
        spec["computation"]["cv"] = {"folds": [{"fold": fold} for fold in folds]}
    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        db.execute(
            "INSERT INTO training_runs "
            "(training_hash, family, label, config_name, spec_json, execution_tier) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (f"t-{member}", "deep_learning", "fwd_ret_5d", "lstm_h64", json.dumps(spec), tier),
        )
        db.execute(
            "INSERT INTO prediction_sets VALUES (?, ?, ?)",
            (member, f"t-{member}", split),
        )

    rows = _panel_rows()[:delivered]
    path = case_dir / "run_log" / "predictions" / member
    path.mkdir(parents=True)
    pl.DataFrame(
        {
            "symbol": [entity for entity, _ in rows],
            "timestamp": [session for _, session in rows],
            "y_score": [0.1] * len(rows),
            "fold": [0] * len(rows),
        }
    ).with_columns(pl.col("timestamp").str.to_date()).write_parquet(path / "predictions.parquet")


class TestTheQueryRunsAgainstTheRealSchema:
    def test_a_member_with_a_registry_row_reaches_the_coverage_check(
        self, case_dir: Path, monkeypatch
    ) -> None:
        # 中文说明
        # 针对 `t.case_study` 的回归测试。此前这里会抛出 OperationalError。
        #
        # 断言验证 SQL 查询确实返回了该行，而且在调用覆盖率检查时，
        # 连同通过表连接取得的标签和数据划分一起传入了该行。
        # 查询若引用表结构中不存在的列，就无法执行到这一步。
        """The regression for `t.case_study`: this raised OperationalError before.

        The assertion is that the row came back out of SQL and was carried to the coverage
        call with the label and split the join supplied. A query naming a column the schema
        lacks never gets that far.
        """
        calls: list[str] = []

        def fake(frame, case_study, label, *, split, **kwargs):
            calls.append(f"{case_study}/{label}/{split}")
            return SimpleNamespace(accountable_coverage=1.0, summary=lambda: "")

        monkeypatch.setattr(coverage_module, "check_prediction_cross_section", fake)
        _register(case_dir, WHOLE, delivered=200, declared=200)
        assert undercovered_prediction_members(case_dir, [WHOLE], case_study="x") == {}
        assert calls == ["x/fwd_ret_5d/validation"]

    def test_nothing_to_check_is_not_evidence_of_anything(self, case_dir: Path) -> None:
        assert undercovered_prediction_members(case_dir, [], case_study="x") == {}


class TestAMemberIsChargedAgainstTheFeaturePanel:
    # 中文说明
    # 不能用成员自己的 `expected_prediction_keys` 作基准，因为有些行在声明时就已被排除。
    #
    # 在 sp500_equity_option_analytics/fwd_ret_10d/validation 上实测，`deep_learning`
    # 覆盖了面板的 65.0%，对 548 个标的中的 262 个从未评分，而 `linear`、`gbm`
    # 和 `tabular_dl` 的覆盖率为 100.0%，仅漏掉一个标的。它为自己声明的每个键都给出了评分，
    # 因为那 262 个标的在声明时就已被排除。`notebook_contracts` 包含完整的表。
    # 这里的测试用替代的覆盖率报告模拟表中的情况，因为生成真实报告需要案例的交叉验证折边界，
    # 而临时注册表无法提供这些边界。
    #
    # 为避免循环导入，`check_prediction_cross_section` 在函数内部导入，因此要将替代实现放在
    # `case_studies.utils.coverage` 上，也就是导入时读取它的位置，
    # 而非调用它的模块上。
    """Not against its own `expected_prediction_keys`, which is where rows get dropped.

    Measured on sp500_equity_option_analytics/fwd_ret_10d/validation: `deep_learning`
    carries 65.0% of the panel and never scores 262 of 548 symbols, while `linear`, `gbm`
    and `tabular_dl` carry 100.0% and miss one. It delivers every key it declared, because
    the declaration is where the 262 symbols went. `notebook_contracts` carries the whole
    table; these stand in for it with a stand-in coverage report, because the real one
    needs a case study's fold boundaries a tmp registry has no way to supply.

    `check_prediction_cross_section` is imported inside the function to break an import
    cycle, so the stand-in goes on `case_studies.utils.coverage`, where the import reads
    it, rather than on the calling module.
    """

    @staticmethod
    def _standin(monkeypatch, *, coverage: float | None):
        # 中文说明
        # 替换覆盖率检查调用，使其报告 `coverage` 或抛出异常。
        """Replace the coverage call with one that reports `coverage`, or raises."""
        calls: list[str] = []

        def fake(frame, case_study, label, **kwargs):
            calls.append(f"{case_study}/{label}")
            if coverage is None:
                raise coverage_module.CoverageError("no label artifact")
            return SimpleNamespace(
                accountable_coverage=coverage, summary=lambda: f"stand-in at {coverage}"
            )

        monkeypatch.setattr(coverage_module, "check_prediction_cross_section", fake)
        return calls

    def test_a_member_below_the_minimum_is_reported(self, case_dir, monkeypatch) -> None:
        # 中文说明
        # deep_learning 成员的面板覆盖率为 65%，因此会被剔除。
        """65% of the panel is the deep_learning case, and it is dropped."""
        calls = self._standin(monkeypatch, coverage=0.65)
        _register(case_dir, SHORT, delivered=100, declared=100)
        reported = undercovered_prediction_members(case_dir, [SHORT], case_study="x")
        assert calls == ["x/fwd_ret_5d"]
        assert reported == {SHORT: "stand-in at 0.65"}

    def test_delivering_everything_it_declared_does_not_excuse_it(
        self, case_dir, monkeypatch
    ) -> None:
        # 中文说明
        # 这里的成员声明了 100 行，也交付了全部 100 行，但覆盖率仍然不足。
        #
        # 这条断言检验的就是覆盖率的分母。如果规则允许根据一次运行自己的声明
        # 判断覆盖率是否达标，那么这个成员就会通过检查，
        # sp500_equity_option_analytics 的所有深度学习成员也都会通过。
        """The member here declared 100 rows and delivered all 100, and is still short.

        This is the assertion that pins the denominator. A rule that let a run's own
        declaration answer the question would pass this member, and would pass every
        deep-learning member of sp500_equity_option_analytics with it.
        """
        self._standin(monkeypatch, coverage=0.65)
        _register(case_dir, SHORT, delivered=100, declared=100)
        assert set(undercovered_prediction_members(case_dir, [SHORT], case_study="x")) == {SHORT}

    def test_a_member_above_the_minimum_is_not_reported(self, case_dir, monkeypatch) -> None:
        self._standin(monkeypatch, coverage=0.99)
        _register(case_dir, WHOLE, delivered=200, declared=200)
        assert undercovered_prediction_members(case_dir, [WHOLE], case_study="x") == {}

    def test_the_threshold_is_the_caller_s_to_set(self, case_dir, monkeypatch) -> None:
        # 中文说明
        # 没有这项测试，就无从判断报告中的成员集合是按什么标准得出的。
        """Without this the reported set could come from anywhere."""
        self._standin(monkeypatch, coverage=0.5)
        _register(case_dir, SHORT, delivered=100, declared=100)
        assert undercovered_prediction_members(case_dir, [SHORT], case_study="x", minimum=0.4) == {}
        assert set(
            undercovered_prediction_members(case_dir, [SHORT], case_study="x", minimum=0.6)
        ) == {SHORT}

    def test_a_member_that_cannot_be_evaluated_is_short_rather_than_passed(
        self, case_dir, monkeypatch
    ) -> None:
        self._standin(monkeypatch, coverage=None)
        _register(case_dir, UNDECLARED, delivered=100, declared=None)
        reported = undercovered_prediction_members(case_dir, [UNDECLARED], case_study="x")
        assert "coverage could not be evaluated" in reported[UNDECLARED]


class TestTheRunSDeclaredFoldsReachTheCoverageCall:
    # 中文说明
    # 交叉验证折的范围由本次运行决定，而非由配置决定。
    #
    # `declared_sessions` 从 `setup.yaml` 读取各折的窗口，而该文件会列出配置中的所有折，
    # 无论本次运行要求拟合哪些折。因此，如果一次运行只拟合了部分折，无论完成得多么充分，
    # 测得的覆盖率都是拟合折数与配置折数之比。`test_cross_section_coverage.py` 验证缩小折的范围会如何影响测量结果；
    # 这里则验证把关函数确实从运行规格中读出各折，
    # 并将它们传给覆盖率检查函数。
    """The fold axis is the run's, not the configuration's.

    `declared_sessions` reads fold windows from `setup.yaml`, which lists every configured
    fold whatever the run was asked to do, so a run that fitted a subset reads at the ratio
    of the two counts however complete it is. `test_cross_section_coverage.py` pins what the
    narrowing does to a measurement; this pins that the gate reads the folds out of the spec
    and hands them over.
    """

    @staticmethod
    def _capture(monkeypatch) -> list:
        seen: list = []

        def fake(frame, case_study, label, **kwargs):
            seen.append(kwargs.get("folds"))
            return SimpleNamespace(accountable_coverage=1.0, summary=lambda: "")

        monkeypatch.setattr(coverage_module, "check_prediction_cross_section", fake)
        return seen

    def test_a_declared_fold_list_is_passed_through(self, case_dir, monkeypatch) -> None:
        seen = self._capture(monkeypatch)
        _register(case_dir, WHOLE, delivered=200, declared=200, folds=[0])
        undercovered_prediction_members(case_dir, [WHOLE], case_study="x")
        assert seen == [(0,)]

    def test_the_list_is_deduplicated_and_ordered(self, case_dir, monkeypatch) -> None:
        # 中文说明
        # 规格是一份记录，并非输入参数，因此同一折可能重复出现，各折也可能不按顺序列出。
        """A spec is a record, not an input: it can repeat a fold or list them out of order."""
        seen = self._capture(monkeypatch)
        _register(case_dir, WHOLE, delivered=200, declared=200, folds=[2, 0, 2])
        undercovered_prediction_members(case_dir, [WHOLE], case_study="x")
        assert seen == [(0, 2)]

    def test_a_spec_that_declares_no_folds_narrows_nothing(self, case_dir, monkeypatch) -> None:
        # 中文说明
        # 应传入 `None`，而非 `()`：规格未声明使用哪些折时，仍按配置确定范围。
        #
        # 空元组会把横截面缩小为空集，使每个成员都被报告为无法评估，
        # 这与未作声明的含义恰好相反。
        """`None`, not `()`: a spec making no claim leaves the configuration in charge.

        An empty tuple would narrow the cross-section to nothing and report every member
        unevaluable, which is the opposite of what silence means.
        """
        seen = self._capture(monkeypatch)
        _register(case_dir, WHOLE, delivered=200, declared=200)
        undercovered_prediction_members(case_dir, [WHOLE], case_study="x")
        assert seen == [None]

    @pytest.mark.parametrize(
        "spec_json",
        ["", "not json", '{"computation": {"cv": []}}', '{"computation": {"cv": {"folds": {}}}}'],
    )
    def test_an_unreadable_spec_narrows_nothing(self, case_dir, monkeypatch, spec_json) -> None:
        seen = self._capture(monkeypatch)
        _register(case_dir, WHOLE, delivered=200, declared=200)
        with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
            db.execute(
                "UPDATE training_runs SET spec_json = ? WHERE training_hash = ?",
                (spec_json, f"t-{WHOLE}"),
            )
        undercovered_prediction_members(case_dir, [WHOLE], case_study="x")
        assert seen == [None]


class TestAReducedRunIsNotChargedTheCanonicalPanel:
    # 中文说明
    # 预览运行通过符号链接引用标准案例目录中的 `features` 和 `labels`。
    #
    # 因此，用作衡量基准的面板包含整个标的池，而该次运行实际只拿到了其中的一部分。
    # 2026-09-09 在
    # `~/ml4t/artifacts/smoke/etfs/.preview/etfs` 上实测：247 个成员对应的面板包含 100 只 ETF，
    # 运行时的标的范围缩减到五至八只。每个成员都会被判为覆盖不足，候选池随之清空，
    # `declared_population_members` 抛出“没有可供排名的成员”异常。于是，即便运行完全按要求执行，
    # 程序在每个阶段开始前进行的冒烟测试也会失败。
    #
    # 判断范围是否缩减要看执行层级，而非运行规格，因为 `linear`、
    # `gbm` 和 `tabular_dl` 的 `input_data_spec` 包含 `max_symbols`，而对于 `deep_learning` 和
    # `latent_factors`，其内容为 `{files, input_digest, version}`，并未声明标的池。若从规格中读取缩减信息，
    # 就会测量三个模型族却跳过两个，而给另外两个模型族添加标的池键会改写 `computation`，
    # 其哈希值是按整体计算的。
    """A preview symlinks `features` and `labels` from the canonical case directory.

    So the panel it would be charged against holds the full universe while the run was
    handed a fraction of it. Measured 2026-09-09 on
    `~/ml4t/artifacts/smoke/etfs/.preview/etfs`: 247 members over a 100-ETF panel, reduced
    to between five and eight names. Every one reads short, the pool empties and
    `declared_population_members` raises "nothing left to rank" - the smoke run this program
    takes before every stage fails on runs that did what they were told.

    The tier and not the spec, because `input_data_spec` carries `max_symbols` for `linear`,
    `gbm` and `tabular_dl` and is `{files, input_digest, version}` for `deep_learning` and
    `latent_factors`, which declares no universe. Reading the reduction from the spec would
    measure three families and skip two, and adding a universe key to the other two would
    rewrite `computation`, which is hashed whole.
    """

    def test_a_preview_member_is_reported_rather_than_measured(self, case_dir) -> None:
        _register(case_dir, SHORT, delivered=1, declared=200, tier="preview")
        reported = _reduced_tier_members(case_dir, [SHORT])
        assert set(reported) == {SHORT}
        assert "reduced universe" in reported[SHORT]

    def test_a_canonical_member_is_left_to_the_coverage_check(self, case_dir) -> None:
        _register(case_dir, WHOLE, delivered=200, declared=200, tier="canonical")
        assert _reduced_tier_members(case_dir, [WHOLE]) == {}

    def test_a_row_with_no_tier_is_canonical(self, case_dir) -> None:
        # 中文说明
        # 引入该列之前，旧记录本来就代表标准层级，而旧记录在这一列的值为 NULL。
        """That is what the column meant before it existed, and old rows carry NULL."""
        _register(case_dir, WHOLE, delivered=200, declared=200)
        assert _reduced_tier_members(case_dir, [WHOLE]) == {}

    def test_nothing_to_check_is_not_evidence_of_anything(self, case_dir) -> None:
        assert _reduced_tier_members(case_dir, []) == {}

    def test_a_preview_member_would_otherwise_be_dropped(self, case_dir, monkeypatch) -> None:
        # 中文说明
        # 这里验证的是设置层级规则的原因：没有这条规则，这个成员就会被剔除。
        #
        # `undercovered_prediction_members` 不读取执行层级，因为调用方会先按层级筛选。
        # 因此，传入该函数的预览成员会按与其他成员相同的标准接受检查，并被报告为覆盖不足。
        """The half of the claim the tier rule exists for: without it, this member goes.

        `undercovered_prediction_members` does not read the tier - the caller filters first -
        so a preview member reaching it is judged like any other and reported short.
        """

        def fake(frame, case_study, label, **kwargs):
            return SimpleNamespace(accountable_coverage=0.08, summary=lambda: "8% of the panel")

        monkeypatch.setattr(coverage_module, "check_prediction_cross_section", fake)
        _register(case_dir, SHORT, delivered=1, declared=200, tier="preview")
        assert set(undercovered_prediction_members(case_dir, [SHORT], case_study="x")) == {SHORT}


class TestTheHoldoutIsOneWindow:
    # 中文说明
    # `declared_cross_section` 将留出集窗口标记为 `fold=None`。
    #
    # 留出集的训练规格采用另一种标记：`build_holdout_cv` 将最后一个验证折编号之后的整数分配给留出集窗口。
    # 在 `etfs` 中该编号为 8，在 `sp500_options` 中为 2，两者均于 2026-09-09 从随附的注册表中读出。
    # 用这个编号筛选会使横截面变为空集，成员随即被报告为无法评估，
    # 而无法评估的成员会被剔除。因此，留出集阶段生成的唯一一组预测
    # 永远进不了本应读取它的候选池。
    """`declared_cross_section` labels the holdout window `fold=None`.

    The holdout training spec does not: `build_holdout_cv` gives it the integer id after
    the last validation fold - 8 in `etfs`, 2 in `sp500_options`, both read from the shipped
    registries on 2026-09-09. Filtering the cross-section on that id empties it, the member
    is reported unevaluable, and an unevaluable member is dropped - so the one prediction set
    the holdout stage produces would never reach the pool that reads it.
    """

    def test_a_holdout_member_is_not_filtered_by_its_declared_fold(
        self, case_dir, monkeypatch
    ) -> None:
        seen: list = []

        def fake(frame, case_study, label, **kwargs):
            seen.append((kwargs.get("split"), kwargs.get("folds")))
            return SimpleNamespace(accountable_coverage=1.0, summary=lambda: "")

        monkeypatch.setattr(coverage_module, "check_prediction_cross_section", fake)
        _register(case_dir, WHOLE, delivered=200, declared=200, folds=[8], split="holdout")
        assert undercovered_prediction_members(case_dir, [WHOLE], case_study="x") == {}
        assert seen == [("holdout", None)]

    def test_a_validation_member_still_is(self, case_dir, monkeypatch) -> None:
        # 中文说明
        # 只有留出集豁免按折筛选，验证集仍须按折筛选。
        """The exemption is the holdout's alone, not a way out of the fold axis."""
        seen: list = []

        def fake(frame, case_study, label, **kwargs):
            seen.append((kwargs.get("split"), kwargs.get("folds")))
            return SimpleNamespace(accountable_coverage=1.0, summary=lambda: "")

        monkeypatch.setattr(coverage_module, "check_prediction_cross_section", fake)
        _register(case_dir, WHOLE, delivered=200, declared=200, folds=[8])
        undercovered_prediction_members(case_dir, [WHOLE], case_study="x")
        assert seen == [("validation", (8,))]
