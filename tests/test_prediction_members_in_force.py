# 中文说明
# 阶段 14-18 从中选取成员的候选池，以及构建该池的两个步骤。
#
# 扫描不会指明要对哪些模型族排名，因此无法向 `declared_population_members`
# 查询声明的名称是否解析成功，而必须查询究竟哪些成员当前有效。仅仅解析
# 每个已发布的名称还不够：缩小范围的运行或预览运行都会冻结一份自己的快照，保留当天目录中的内容，
# 而这份快照会一直以该名称保持有效。因此，对各名称的成员取并集时，只要某个冻结名称仍列有
# 已经退役的一代，这一代就会重新进入候选池。只有再做差集才能将其移除，
# 这些测试验证了两个步骤都得到执行。
"""The candidate pool stages 14-18 draw from, and the two steps it takes.

A sweep does not name the families it ranks, so it cannot ask `declared_population_members`
whether declared names resolved - it has to ask which members are in force at all. Resolving
each published name is not enough on its own: a narrowed or preview run freezes its own snapshot
of whatever the catalog held that day and stays in force under that name forever, so the union
over names hands a retired generation back through the frozen name that still lists it. The
subtraction is what removes it, and these pin that both steps are there.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from case_studies.research import OfficialPopulation, Study
from case_studies.utils.notebook_contracts import prediction_members_in_force
from tests.test_research_workspace import _seed_release


@pytest.fixture
def study(tmp_path: Path) -> Study:
    return Study.open(
        "etfs", workspace=tmp_path / "workspace", release_root=_seed_release(tmp_path)
    )


def _publish(study: Study, name: str, members, supersedes: str | None = None):
    return OfficialPopulation.create(
        study,
        name=name,
        member_kind="prediction",
        members=sorted(members),
        supersedes=supersedes,
    )


class TestARegistryThatPublishesNothing:
    def test_answers_none_rather_than_an_empty_pool(self, study: Study) -> None:
        # 中文说明
        # 调用方根据这个区别决定如何处理：没有筛选依据，就不筛选。若在这里返回空集，
        # 调用方就会理解为“没有任何预测集符合准入条件”，导致测试夹具和读者新克隆的仓库中
        # 每次扫描的候选池都被清空。
        """The distinction the caller acts on: nothing to filter by, so do not filter. An empty
        set here would read as "no prediction set is admissible" and empty every sweep in a
        fixture and in a reader's clean clone."""
        members, notes = prediction_members_in_force(study)
        assert members is None
        assert notes and "publishes no official populations" in notes[0]


class TestARegistryThatPublishes:
    def test_unions_what_every_name_publishes(self, study: Study) -> None:
        _publish(study, "etfs-linear-validation-v1", ["aaaa1111", "bbbb2222"])
        _publish(study, "etfs-gbm-validation-v1", ["cccc3333"])
        members, notes = prediction_members_in_force(study)
        assert members == frozenset({"aaaa1111", "bbbb2222", "cccc3333"})
        # 测试夹具没有登记任何覆盖记录，现在会明确报告这一情况。缺少记录说明完整性尚无证据可证实，
        # 不能据此认定运行中途停止，
        # 因此成员会保留在候选池中，同时会指出缺少哪些记录。
        assert len(notes) == 1
        assert "carry no prediction_coverage row" in notes[0]

    def test_a_superseded_generation_is_not_in_the_pool(self, study: Study) -> None:
        first = _publish(study, "etfs-linear-validation-v1", ["aaaa1111", "bbbb2222"])
        _publish(
            study, "etfs-linear-validation-v1", ["aaaa1111", "cccc3333"], supersedes=first.hash
        )
        members, _ = prediction_members_in_force(study)
        assert members == frozenset({"aaaa1111", "cccc3333"})

    def test_a_frozen_name_cannot_reinstate_a_member_its_own_name_retired(
        self, study: Study
    ) -> None:
        # 中文说明
        # 这说明了为什么第二步要做差集。预览名称仍然有效，因为没有后续版本取代它。
        # 因此，对各名称的成员取并集时，已退役的成员会通过预览名称重新进入候选池；
        # 只有扣除另一个名称下明确记录为退役的成员，才能再次将它移除。
        """The reason the subtraction is a second step. The preview name is in force - nothing
        supersedes it - so the union over names returns the retired member through it, and only
        the per-name retirement recorded under the other name removes it again."""
        first = _publish(study, "etfs-linear-validation-v1", ["aaaa1111", "bbbb2222"])
        _publish(
            study, "etfs-linear-validation-v1", ["aaaa1111", "cccc3333"], supersedes=first.hash
        )
        _publish(study, "etfs-linear-preview", ["aaaa1111", "bbbb2222"])
        members, _ = prediction_members_in_force(study)
        assert "bbbb2222" not in members
        assert members == frozenset({"aaaa1111", "cccc3333"})


class TestAPoolWithAnUnfinishedMember:
    # 中文说明
    # 最终要从候选池中作出选择，因此只要有成员实际评分的折数少于要求的折数，
    # 就不能照常排名。较短的窗口更容易取得好成绩，
    # 这种偏差会把该成员的排名推高，而不会将其拉低。
    """The pool is selected from, so a member scored over fewer folds than it was asked for
    cannot be ranked around - a shorter window is an easier window, and the error runs toward
    the top of the ranking rather than away from it."""

    def _register(self, study: Study, member: str, *, expected: int, scored: int) -> None:
        run_log = study.root / "run_log"
        with sqlite3.connect(run_log / "registry.db") as db:
            # 按列名而非位置写入，也不为 prediction_coverage 执行 CREATE TABLE。
            # 初始化研究时就已创建此表，其中包含数据生成方写入的十五列，因此
            # `CREATE TABLE IF NOT EXISTS` 实际上没有任何效果，它声明的三列表结构并不存在，
            # 随后按位置插入数据时便因与实际表结构不符而失败。
            # 这里只设置本测试关注的三列，其余列保留默认值。
            db.execute(
                "INSERT OR REPLACE INTO prediction_coverage ("
                "  prediction_hash, expected_key_digest, actual_key_digest, n_expected,"
                "  n_actual, n_duplicates, n_missing, n_extra, n_null, n_non_finite,"
                "  n_folds_expected, n_folds_actual, schema_json, artifact_digest, status"
                ") VALUES (?, '', '', 0, 0, 0, 0, 0, 0, 0, ?, ?, '{}', '', 'complete')",
                (member, expected, scored),
            )
            db.executemany(
                "INSERT INTO fold_metrics (prediction_hash, fold_id, computed_at, ic) "
                "VALUES (?, ?, '2026-01-01T00:00:00Z', 0.01)",
                [(member, fold) for fold in range(scored)],
            )
        artifact = run_log / "predictions" / member
        artifact.mkdir(parents=True, exist_ok=True)
        (artifact / "predictions.parquet").write_bytes(b"PAR1")

    def test_refuses_and_names_what_is_short(self, study: Study) -> None:
        _publish(study, "etfs-linear-validation-v1", ["aaaa1111", "bbbb2222"])
        self._register(study, "aaaa1111", expected=5, scored=5)
        self._register(study, "bbbb2222", expected=5, scored=2)
        with pytest.raises(RuntimeError, match="2 of 5 folds scored"):
            prediction_members_in_force(study)

    def test_allows_a_pool_whose_members_all_finished(self, study: Study) -> None:
        _publish(study, "etfs-linear-validation-v1", ["aaaa1111", "bbbb2222"])
        self._register(study, "aaaa1111", expected=5, scored=5)
        self._register(study, "bbbb2222", expected=5, scored=5)
        members, notes = prediction_members_in_force(study)
        assert members == frozenset({"aaaa1111", "bbbb2222"})
        assert notes == []


class TestAMemberThatScoredEveryFoldOnFewerDates:
    # 中文说明
    # 只检查各折是否完成，无法发现模型检查点在折内出现的预测塌缩。
    #
    # 如果序列模型最终对同一天的每只基金都预测出几乎相同的值，当天就没有可用于排序的横截面差异，
    # 该日期也会被排除在每日 IC 计算之外。这个成员仍会报告所有折均已完成评分，
    # 因此可以通过上述按折检查，而无法评分的那些日子反倒让它的表现显得更好。
    # 候选池不会将任何成员的实际评分日期与资格条件解析后声明的日期进行核对，
    # 因此只有发布预测集的笔记本掌握这一情况，也只有缩小它所发布的成员范围，
    # 才能把这样的成员排除在扫描之外。
    """Fold completeness cannot see a checkpoint that collapsed inside its folds.

    A sequence model that settles into predicting nearly the same value for every fund on a date
    gives that date no spread to rank, and the date drops out of the daily IC. The member still
    reports every fold scored, so the fold check above passes it, and it is flattered by the days
    it could not score. Nothing in the pool is measured against the dates the resolved eligibility
    declared, so the publishing notebook is the only place that knows - and narrowing what it
    published is the only thing that takes such a member out of the sweep.
    """

    def test_the_fold_check_passes_it_and_it_stays_in_the_pool(self, study: Study) -> None:
        _publish(study, "etfs-nlinear-validation-v1", ["aaaa1111", "bbbb2222"])
        register = TestAPoolWithAnUnfinishedMember()._register
        register(study, "aaaa1111", expected=5, scored=5)
        register(study, "bbbb2222", expected=5, scored=5)
        members, notes = prediction_members_in_force(study)
        assert members == frozenset({"aaaa1111", "bbbb2222"})
        assert notes == []

    def test_narrowing_the_population_removes_it_from_the_candidate_set(self, study: Study) -> None:
        declared = _publish(study, "etfs-nlinear-validation-v1", ["aaaa1111", "bbbb2222"])
        register = TestAPoolWithAnUnfinishedMember()._register
        register(study, "aaaa1111", expected=5, scored=5)
        register(study, "bbbb2222", expected=5, scored=5)
        # 一旦覆盖情况可以测量，`10a_dl_nlinear` 就会以相同名称重新发布覆盖完整的子集，
        # 并指明它所取代的是已声明的哪一代。
        _publish(study, "etfs-nlinear-validation-v1", ["aaaa1111"], supersedes=declared.hash)
        members, _ = prediction_members_in_force(study)
        assert members == frozenset({"aaaa1111"})


class TestScopingToWhatTheCallerCanAct:
    # 中文说明
    # ``candidates`` 缩小检查范围，检查项目本身保持不变。
    #
    # 如果不提供这个参数，就会读取每个标签下的所有已发布成员。在
    # ``nasdaq100_microstructure/14_backtest`` 中，这意味着要读取 784 个成员、总计 94.3 GB 的
    # ``predictions.parquet``，第一次回测开始前就花了 8,608 s。随后，这次运行实际只扫描了 162 个成员，
    # 因为另外 537 个成员所属的标签根本不在它能扫描的范围内。调用方事先就能区分这些成员：
    # 它在发起查询前已经构建了 ``pred_index`` 并缩小了其范围。
    #
    # 这里也用测试记录了拒绝运行的行为，因为需要证明的是触发拒绝的范围也随之缩小，
    # 而检查依然会执行。
    """``candidates`` narrows the scope, not the checks.

    Without it this reads every published member of every label. On
    ``nasdaq100_microstructure/14_backtest`` that was 784 members, 94.3 GB of
    ``predictions.parquet``, 8,608 s before the first backtest - and the run then swept 162,
    because the other 537 belong to labels it can never sweep. The caller already knows which
    is which: it has built and narrowed ``pred_index`` before it asks.

    The refusal is registered here too, because what has to be shown is that it narrows with
    the scope rather than that it is skipped.
    """

    _register = TestAPoolWithAnUnfinishedMember._register

    def test_the_pool_is_the_intersection(self, study: Study) -> None:
        _publish(study, "etfs-linear-validation-v1", ["aaaa1111", "bbbb2222"])
        _publish(study, "etfs-gbm-validation-v1", ["cccc3333"])
        members, _ = prediction_members_in_force(study, candidates=["aaaa1111", "cccc3333"])
        assert members == frozenset({"aaaa1111", "cccc3333"})

    def test_a_candidate_no_population_publishes_is_not_admitted(self, study: Study) -> None:
        # 中文说明
        # 限定范围不能增加成员。调用方提供的列表只能缩小候选池，绝不会扩大它。
        """Scoping cannot add. The caller's list narrows the pool and never widens it."""
        _publish(study, "etfs-linear-validation-v1", ["aaaa1111"])
        members, _ = prediction_members_in_force(study, candidates=["aaaa1111", "dddd4444"])
        assert members == frozenset({"aaaa1111"})

    def test_omitting_it_is_exactly_todays_answer(self, study: Study) -> None:
        _publish(study, "etfs-linear-validation-v1", ["aaaa1111", "bbbb2222"])
        _publish(study, "etfs-gbm-validation-v1", ["cccc3333"])
        wide, wide_notes = prediction_members_in_force(study)
        same, same_notes = prediction_members_in_force(
            study, candidates=["aaaa1111", "bbbb2222", "cccc3333"]
        )
        assert wide == same
        assert wide_notes == same_notes

    def test_an_unfinished_member_inside_the_scope_still_refuses(self, study: Study) -> None:
        # 中文说明
        # 与之前完全一样，调用方可能选中的每个成员都要接受这项检查。
        """The check is asked of every member the caller could select, exactly as before."""
        _publish(study, "etfs-linear-validation-v1", ["aaaa1111", "bbbb2222"])
        self._register(study, "aaaa1111", expected=5, scored=5)
        self._register(study, "bbbb2222", expected=5, scored=2)
        with pytest.raises(RuntimeError, match="2 of 5 folds scored"):
            prediction_members_in_force(study, candidates=["aaaa1111", "bbbb2222"])

    def test_an_unfinished_member_outside_the_scope_does_not(self, study: Study) -> None:
        # 中文说明
        # 唯一的行为变化由测试明确规定，无须等到实际使用时才发现。
        #
        # 目前，只要任一标签下存在未完成的成员，每次运行都会被拒绝。拒绝运行是为了保护
        # 选择结果，而一个不可能被选中的成员无法影响这一结果。因此，限定范围后，
        # 只有实际读取该标签的扫描才会被拒绝。失去的只是对注册库问题的一次附带预警，
        # 本次运行原有的保障仍然有效。
        """The one behaviour change, stated as a test rather than left to be discovered.

        Today an unfinished member under any label refuses every run. That refusal protects a
        selection, and a member that cannot be selected cannot corrupt one - so scoped, it is
        the sweep that actually reads that label which refuses. What is lost is an incidental
        early warning about the registry, not a guarantee about this run.
        """
        _publish(study, "etfs-linear-validation-v1", ["aaaa1111"])
        _publish(study, "etfs-gbm-validation-v1", ["bbbb2222"])
        self._register(study, "aaaa1111", expected=5, scored=5)
        self._register(study, "bbbb2222", expected=5, scored=2)

        with pytest.raises(RuntimeError, match="2 of 5 folds scored"):
            prediction_members_in_force(study)

        members, _ = prediction_members_in_force(study, candidates=["aaaa1111"])
        assert members == frozenset({"aaaa1111"})

    def test_a_member_outside_the_scope_is_not_recorded_as_inadmissible(self, study: Study) -> None:
        # 中文说明
        # 用测试明确验证与 `record_prediction_admissibility` 的交互行为，无须依靠推断。
        #
        # #1076 将这一测量结果写入 `prediction_admissibility`，以便载体解析器直接读取结论，
        # 无须再以较弱的条件作判断。它遵循的约定是，缺少记录不代表已有结论：
        # 只有经过测量的成员才会被写入，解析器也只会剔除明确记录为不予准入的成员。
        # 限定范围会让更多成员没有记录，因此这里用断言验证保证这一做法安全的条件：
        # 范围外的成员必须在表中没有记录，不能以 `admitted=0` 写入。
        # 如果将它记为不予准入，一个标签的扫描就可能取消另一个标签下
        # 某个载体的资格。
        """The interaction with `record_prediction_admissibility`, pinned rather than reasoned.

        #1076 writes this measurement into `prediction_admissibility` so the carrier resolver
        reads the answer instead of asking a weaker question, and its contract is that absence
        is not a verdict: only measured members are written, and the resolver drops only what
        is recorded as NOT admitted. Scoping makes more members absent, so this asserts the
        half that keeps that safe - an out-of-scope member must be absent from the table, not
        written with `admitted=0`. Writing it as inadmissible would let one label's sweep
        disqualify another label's carrier.
        """
        _publish(study, "etfs-linear-validation-v1", ["aaaa1111"])
        _publish(study, "etfs-gbm-validation-v1", ["bbbb2222"])
        self._register(study, "aaaa1111", expected=5, scored=5)
        self._register(study, "bbbb2222", expected=5, scored=5)

        prediction_members_in_force(study, candidates=["aaaa1111"])

        with sqlite3.connect(study.root / "run_log" / "registry.db") as db:
            rows = dict(
                db.execute("SELECT prediction_hash, admitted FROM prediction_admissibility")
            )
        assert rows.get("aaaa1111") == 1, "the member in scope should be recorded as admitted"
        assert "bbbb2222" not in rows, (
            "a member this sweep never measured must be absent, not recorded inadmissible"
        )
