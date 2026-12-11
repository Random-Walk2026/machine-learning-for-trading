# 中文说明
# 何时可以向注册表传入笔记本声明的总体哈希值。
#
# 建模笔记本发布总体后，如果更改了某个训练标识，
# 就必须指明它要取代的快照，否则 ``OfficialPopulation.create`` 会拒绝写入。
# 这个哈希值随源码一同提交，因此同一条声明必须适用于三种情形：作者重新拟合、
# 作者重新运行，以及读者在全新克隆的仓库中运行。读者的 ``run_log/``
# 被 Git 忽略，因而为空。是否传入哈希值统一由 ``population_supersedes`` 判断。
# 下面每种情形都曾因人工判断而导致笔记本运行失败。
"""When a notebook's declared population hash may be offered to the registry.

A modelling notebook that has published a population and then moves a training identity
must name the snapshot it replaces, or ``OfficialPopulation.create`` refuses the write.
The hash it names is committed source, so one declaration has to be right for the author
refitting, for the author re-running, and for a reader on a clean clone whose ``run_log/``
is gitignored and therefore empty. ``population_supersedes`` is the single decision, and
every case below is one that has already broken a notebook when it was decided by hand.
"""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

import pytest

from case_studies.research import (
    OfficialPopulation,
    population_supersedes,
    published_population_names_at,
    superseded_members,
    superseded_members_at,
    supersedes_for_run,
)
from case_studies.research import population as population_module
from case_studies.research.contracts import ExecutionTier
from case_studies.research.workspace import Study, open_study
from tests.test_research_workspace import _seed_release

REPO_ROOT = Path(__file__).resolve().parents[1]

MEMBERS_ONE = ("aaaa11112222", "bbbb11112222")
MEMBERS_TWO = ("cccc33334444", "dddd33334444")


@pytest.fixture
def study(tmp_path: Path) -> Study:
    return Study.open(
        "etfs", workspace=tmp_path / "workspace", release_root=_seed_release(tmp_path)
    )


def _publish(study: Study, members, *, supersedes: str | None = None) -> OfficialPopulation:
    return OfficialPopulation.create(
        study,
        name="etfs-linear-validation-v1",
        member_kind="prediction",
        members=list(members),
        supersedes=supersedes,
    )


class TestWhatTheHelperDecides:
    def test_an_empty_declaration_is_never_offered(self, study: Study) -> None:
        assert population_supersedes(study, name="etfs-linear-validation-v1", declared="") is None
        assert population_supersedes(study, name="etfs-linear-validation-v1", declared=None) is None

    def test_a_clean_clone_withholds_the_declared_hash(self, study: Study) -> None:
        # 这个名称下尚未发布过任何总体，这正是读者看到的情形。`run_log/`
        # 被 Git 忽略，因此注册表中没有可供取代的版本。此时若传入哈希值，
        # 首个版本就会声称自己取代了某个已有版本，`create` 因而拒绝写入。
        # 读者运行笔记本时，还未开始任何拟合，就会在写入总体时失败。
        assert (
            population_supersedes(study, name="etfs-linear-validation-v1", declared="feedfacefeed")
            is None
        )

    def test_the_refit_offers_the_hash_of_the_generation_in_force(self, study: Study) -> None:
        # 作者已有第一代总体，发布第二代时声明的是第一代的哈希值。
        first = _publish(study, MEMBERS_ONE)
        assert population_supersedes(study, name=first.name, declared=first.hash) == first.hash

    def test_the_re_run_offers_the_hash_the_generation_in_force_superseded(
        self, study: Study
    ) -> None:
        # 第二代当前有效，它的 `supersedes` 指向第一代，而笔记本声明的仍是第一代。
        # 传入这个哈希值会重新算出相同的快照，因此笔记本会找到自己已发布的总体，
        # 无需写入第三代。
        first = _publish(study, MEMBERS_ONE)
        second = _publish(study, MEMBERS_TWO, supersedes=first.hash)
        assert second.hash != first.hash
        assert population_supersedes(study, name=second.name, declared=first.hash) == first.hash

    def test_a_hash_that_names_neither_is_withheld(self, study: Study) -> None:
        # `create` 随后会拒绝写入，并指出所需的哈希值。这比让辅助函数猜测
        # 声明中没有描述的版本承继关系更合适。
        _publish(study, MEMBERS_ONE)
        assert (
            population_supersedes(study, name="etfs-linear-validation-v1", declared="0123456789ab")
            is None
        )

    def test_a_narrowed_run_under_its_own_name_is_withheld(self, study: Study) -> None:
        # 调用方选定的 POPULATION_NAME 没有前代，因此适用于标准名称的声明
        # 不能沿用到这个名称上。
        first = _publish(study, MEMBERS_ONE)
        assert population_supersedes(study, name="etfs-linear-scratch", declared=first.hash) is None


class TestTheDecisionsItReplaces:
    # 中文说明
    # 下面每条规则都曾用于人工判断，也都在某些情况下给出错误结果。
    """Each of these is how the decision was made by hand, and each is wrong somewhere."""

    def test_offering_the_hash_whenever_any_generation_exists_is_not_the_rule(
        self, study: Study
    ) -> None:
        # 在全新克隆的仓库中第二次运行时，第 1 次运行已写入第一代，其 `supersedes`
        # 为 None，哈希值也与笔记本的声明不同。此时“已有版本”这一条件成立，
        # 所以这条规则会传入声明的哈希值，写入一个无人要求创建的版本。
        # 辅助函数在这种情况下不传入该哈希值。
        _publish(study, MEMBERS_ONE)
        assert (
            population_supersedes(study, name="etfs-linear-validation-v1", declared="feedfacefeed")
            is None
        )

    def test_matching_only_the_supersedes_column_blocks_the_refit(self, study: Study) -> None:
        # 作者已有第一代，并声明其哈希值以发布第二代。如果只检查 `current.supersedes == declared`，
        # 这个哈希值就不会传入。这样虽然解决了读者使用全新克隆时的问题，却也让作者无法发布第二代。
        # 辅助函数在这种情况下会传入该哈希值。
        first = _publish(study, MEMBERS_ONE)
        assert first.supersedes is None
        assert population_supersedes(study, name=first.name, declared=first.hash) == first.hash


class TestWhatALaterGenerationRetires:
    # 中文说明
    # 下游阶段必须使用 `superseded_members` 的结果，不能直接采用目录中的成员列表。
    #
    # `identity_status` 记录的是写入该行时使用的数据库模式版本。它无法区分
    # 生成方当前发布的版本和被取代的版本，因此，按它筛选的回测会遍历两代成员并成功完成。
    # 回测覆盖的总体规模由此翻倍，其中已退役的一半成员也会被固化到
    # 它接下来发布的任何结果中。
    """`superseded_members` is what a downstream stage must consume instead of the catalog.

    `identity_status` is the schema version a row was written under. It cannot distinguish the
    generation a producer publishes from the one it replaced, so a backtest selecting on it
    sweeps both and succeeds - over twice the population, with the retired half frozen into
    whatever it publishes next.
    """

    def test_nothing_is_retired_before_anything_is_superseded(self, study: Study) -> None:
        assert superseded_members(study) == frozenset()
        _publish(study, MEMBERS_ONE)
        assert superseded_members(study) == frozenset()

    def test_a_registry_with_no_population_table_retires_nothing(self, tmp_path: Path) -> None:
        # 中文说明
        # 读者全新克隆仓库时的情形，以及数据库模式完整的工作区无法进入的分支。
        #
        # `Study.open(workspace=...)` 会运行 `_open_registry`，创建空的
        # `official_populations` 表。因此，以这种方式创建的研究对象会在发现没有任何版本时
        # 直接返回，根本不会进入处理表缺失的分支。只有从两个注册表中都删除该表，
        # 才能测试这个分支。
        """A reader's clean clone, and the branch a schema-complete workspace cannot reach.

        `Study.open(workspace=...)` runs `_open_registry`, which creates
        `official_populations` empty, so a study built that way exits through the
        no-generations return and never touches the missing-table handler. Dropping the table
        from both registries is what puts that handler under test.
        """
        fresh = Study.open(
            "etfs", workspace=tmp_path / "fresh", release_root=_seed_release(tmp_path)
        )
        for root in (fresh.root, fresh.release_case_root):
            db_path = root / "run_log" / "registry.db"
            if not db_path.exists():
                continue
            with sqlite3.connect(db_path) as db:
                db.execute("DROP TABLE IF EXISTS official_populations")
                db.execute("DROP TABLE IF EXISTS official_population_members")
        assert superseded_members(fresh) == frozenset()

    def test_a_workspace_reads_the_released_registry_s_lineage(self, tmp_path: Path) -> None:
        # 中文说明
        # 叠加读取时，只读 `study.root` 会得出错误结果。
        #
        # `PredictionCatalog.table()` 会返回工作区注册表中没有的已发布记录，
        # 其版本承继关系保存在发布版注册表中，而 `Study.open` 从不复制这个注册表。
        # 工作区有自己的 `official_populations` 表，建表时结构完整、内容为空，因此
        # 只读 `study.root` 会得到空的退役成员集，筛选也就不起作用。
        # 这与全局判断方式的失效表现相同，成因却不同。
        """The overlay, which is where reading only `study.root` gets it wrong.

        `PredictionCatalog.table()` offers released rows the workspace registry does not hold,
        and their lineage lives in the released registry - which `Study.open` never copies. A
        workspace gets its own `official_populations`, created schema-complete and empty, so
        reading only `study.root` returns nothing retired and the filter is a no-op. Same
        failure mode as the global form, by a different route.
        """
        release_root = _seed_release(tmp_path)
        published = Study.open("etfs", release_root=release_root, workspace=tmp_path / "author")
        first = _publish(published, MEMBERS_ONE)
        _publish(published, MEMBERS_TWO, supersedes=first.hash)
        # 将作者发布的内容移入发布根目录，读者看到的就是这里的内容。
        released_db = published.release_case_root / "run_log" / "registry.db"
        released_db.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(published.root / "run_log" / "registry.db", released_db)

        reader = Study.open("etfs", release_root=release_root, workspace=tmp_path / "reader")
        assert reader.root != reader.release_case_root
        assert superseded_members(reader) == frozenset(MEMBERS_ONE)

    def test_a_refit_retires_the_generation_it_replaced(self, study: Study) -> None:
        first = _publish(study, MEMBERS_ONE)
        _publish(study, MEMBERS_TWO, supersedes=first.hash)
        assert superseded_members(study) == frozenset(MEMBERS_ONE)

    def test_an_identity_the_refit_still_lists_is_not_retired(self, study: Study) -> None:
        # 这个例子说明为什么要逐个成员判断退役：重新拟合时，两个标识中只改动一个，
        # 就只退役一个。如果将整个前代总体退役，就会丢掉一个预测集，
        # 而这个预测集仍与生成方当前发布的完全一致。
        kept, moved = MEMBERS_ONE
        first = _publish(study, (kept, moved))
        _publish(study, (kept, "eeee55556666"), supersedes=first.hash)
        assert superseded_members(study) == frozenset({moved})

    def test_the_whole_chain_is_retired_not_only_the_last_step(self, study: Study) -> None:
        first = _publish(study, MEMBERS_ONE)
        second = _publish(study, MEMBERS_TWO, supersedes=first.hash)
        third = ("eeee55556666", "ffff55556666")
        _publish(study, third, supersedes=second.hash)
        assert superseded_members(study) == frozenset(MEMBERS_ONE) | frozenset(MEMBERS_TWO)

    def test_another_name_s_lineage_is_independent(self, study: Study) -> None:
        # 总体没有统一的命名约定，因此必须根据版本承继关系判断哪些成员退役，不能根据名称推断。
        # 缩小运行范围后，该次运行有自己的版本链，只会使这条链上的前代成员退役。
        first = _publish(study, MEMBERS_ONE)
        _publish(study, MEMBERS_TWO, supersedes=first.hash)
        scratch = OfficialPopulation.create(
            study,
            name="etfs-linear-scratch",
            member_kind="prediction",
            members=["9999aaaabbbb"],
        )
        assert scratch.hash not in superseded_members(study)
        assert superseded_members(study) == frozenset(MEMBERS_ONE)

    def test_a_backtest_lineage_does_not_retire_a_prediction(self, study: Study) -> None:
        # 不同类型各有独立的版本链：重新回测取代的是回测标识，不能据此认定
        # 这些回测所使用的预测集已经退役。
        first = OfficialPopulation.create(
            study, name="etfs-baselines", member_kind="backtest", members=["1111bbbb2222"]
        )
        OfficialPopulation.create(
            study,
            name="etfs-baselines",
            member_kind="backtest",
            members=["3333bbbb4444"],
            supersedes=first.hash,
        )
        assert superseded_members(study, member_kind="prediction") == frozenset()
        assert superseded_members(study, member_kind="backtest") == frozenset({"1111bbbb2222"})

    def test_a_stale_snapshot_under_another_name_cannot_un_retire_a_generation(
        self, study: Study
    ) -> None:
        # 中文说明
        # 全局判断方式在真实数据上给出错误结果的案例。
        #
        # 缩小范围的运行或预览运行会将目录在运行当天收录的内容固化为自己的快照，
        # 这份快照在其自身名称下始终有效。这时若问某个成员是否
        # “已被某个版本退役，且不在任何有效版本中”，答案就是否：旧快照中
        # 仍列有已退役的成员，使重新拟合看起来像是从未发生过。
        #
        # 2026-08-25 在 `fx_pairs` 上实测。重新拟合 `tabular_dl` 后，72 个预测集退役。
        # 前一天固化的 `fx_pairs:preflight-baselines` 仍列有这 72 个预测集。
        # 全局判断返回的退役成员数为零，回测本会遍历两代成员，
        # 就像完全没有筛选一样。所有单元测试都通过了。
        """The case that made the global form wrong on real data.

        A narrowed or preview run freezes its own snapshot of whatever the catalog held on
        the day it ran, and that snapshot stays in force under its own name forever. Asking
        "retired by someone, listed by nobody in force" then answers no: the stale snapshot
        lists the retired members, so the refit reads as though it never happened.

        Measured on `fx_pairs` 2026-08-25. Refitting `tabular_dl` retired 72 prediction sets;
        `fx_pairs:preflight-baselines`, frozen the previous day, still listed all 72; the
        global form returned zero retired and the backtest sweep would have run over both
        generations exactly as if the filter were absent. Every unit test passed.
        """
        first = _publish(study, MEMBERS_ONE)
        OfficialPopulation.create(
            study,
            name="fx-preflight-baselines",
            member_kind="prediction",
            members=list(MEMBERS_ONE),
        )
        _publish(study, MEMBERS_TWO, supersedes=first.hash)
        assert superseded_members(study) == frozenset(MEMBERS_ONE)

    def test_a_registry_error_that_is_not_a_missing_table_propagates(self, tmp_path: Path) -> None:
        # 中文说明
        # 此前被替换掉的做法是不加区分地捕获异常，把每种故障都解释为“没有成员退役”。
        #
        # 锁等待超时、I/O 错误或数据库模式只迁移了一半，都不能证明没有版本被取代。
        # 遇到这些情况就返回空集，会悄无声息地给出错误答案，而整个模块要防止的正是这种错误：
        # 扫描会遍历两代成员，并将每个成员都报告为已完成。
        # 只有文件缺失或表缺失，才表示
        # 从未写入过任何记录。
        """The blanket catch this replaced turned every failure into "nothing is retired".

        A lock timeout, an I/O error and a half-migrated schema are not evidence that no
        generation has been superseded, and answering them with an empty set is the silent
        wrong answer the whole module exists to prevent - the sweep runs over both generations
        and reports every member complete. Only a missing file or a missing table means
        nothing was ever written.
        """
        study = Study.open(
            "etfs", workspace=tmp_path / "broken", release_root=_seed_release(tmp_path)
        )
        _publish(study, MEMBERS_ONE)
        with sqlite3.connect(study.root / "run_log" / "registry.db") as db:
            db.execute("ALTER TABLE official_populations RENAME COLUMN supersedes_hash TO gone")
        with pytest.raises(sqlite3.OperationalError, match="supersedes_hash"):
            superseded_members(study)

    def test_a_hash_superseded_in_either_registry_is_superseded(self, tmp_path: Path) -> None:
        # 中文说明
        # 版本取代关系具有单调性，因此合并时应取两个根目录中所有取代关系边的并集。
        #
        # 两个根目录的记录不一致是常态。作者将工作区注册表复制到发布根目录，
        # 即 `test_a_workspace_reads_the_released_
        # registry_s_lineage` 所说的读者看到的内容，随后重新拟合。此时，发布根目录中
        # A 代仍是尚未被取代的链尾，而工作区中已是 A -> B。
        # 每次发布后紧接着出现的就是这种状态。
        #
        # 滞后的根目录只是同一条内容寻址版本链的旧副本，不能独立证明 A 仍是当前发布版本。
        # 如果在每个根目录中分别判断链尾，并保留任一根目录所认定的链尾，
        # 那么对于滞后根目录中记录的每个名称，它都能否决其成员的每一次退役。
        # 与此同时，`PredictionCatalog.table()` 仍会把 A 代的记录叠加到该工作区中，
        # 导致扫描遍历两代成员。这个函数要防止的
        # 正是这种故障。
        """Supersession is monotone, so the union of edges across both roots is the merge.

        The two roots disagree in the ordinary case, not the exotic one. An author copies a
        workspace registry into the release root - what `test_a_workspace_reads_the_released_
        registry_s_lineage` calls what a reader sees - and then refits, which leaves the release
        root holding generation A as an unsuperseded tip while the workspace holds A -> B. That
        is the state right after every release.

        A stale root is not independent evidence that A is still published; it is an older copy
        of the same content-addressed chain. Reading tip-ness per root and keeping any root's
        tip alive lets the lagging root veto every retirement for the names it holds, while
        `PredictionCatalog.table()` goes on overlaying generation A's rows into that workspace -
        so the sweep runs over both generations, which is the failure this function exists to
        stop.
        """
        release_root = _seed_release(tmp_path)
        author = Study.open("etfs", release_root=release_root, workspace=tmp_path / "author")
        first = _publish(author, MEMBERS_ONE)
        released_db = author.release_case_root / "run_log" / "registry.db"
        released_db.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(author.root / "run_log" / "registry.db", released_db)

        refitter = Study.open("etfs", release_root=release_root, workspace=tmp_path / "refit")
        shutil.copy(released_db, refitter.root / "run_log" / "registry.db")
        _publish(refitter, MEMBERS_TWO, supersedes=first.hash)
        assert superseded_members(refitter) == frozenset(MEMBERS_ONE)


class TestTheModelExecutionEntryPoint:
    # 中文说明
    # 模型执行笔记本调用的是 `supersedes_for_run`。
    #
    # 它补入了上述判断无法获知的唯一信息，即为本次运行规划的执行层级，
    # 其余判断全部委托给上述逻辑。因此，笔记本无需自行按 `EXECUTION_TIER` 选择分支，
    # 何时可传入声明的哈希值也只有一处实现。
    """`supersedes_for_run` is what the model-execution notebooks call.

    It adds the one thing the decision above cannot see - the tier the run was planned in -
    and defers everything else, so a notebook never branches on `EXECUTION_TIER` itself and
    there is one implementation of when a declared hash may be offered.
    """

    def test_a_preview_never_offers_the_hash(self, study: Study) -> None:
        first = _publish(study, MEMBERS_ONE)
        assert (
            supersedes_for_run(
                study,
                population_name=first.name,
                declared=first.hash,
                execution_tier="preview",
            )
            is None
        )

    def test_a_canonical_run_gets_the_shared_decision(self, study: Study) -> None:
        first = _publish(study, MEMBERS_ONE)
        assert (
            supersedes_for_run(
                study,
                population_name=first.name,
                declared=first.hash,
                execution_tier="canonical",
            )
            == first.hash
        )
        # 如果当前总体没有对应的哈希值，这里就不传入，原因与
        # `population_supersedes` 相同：`create` 会拒绝写入，并指出所需的哈希值。
        assert (
            supersedes_for_run(
                study,
                population_name=first.name,
                declared="feedfacefeed",
                execution_tier="canonical",
            )
            is None
        )


def _symlinked_worktree(tmp_path: Path, published: Study) -> Path:
    # 中文说明
    # 实际构建维护者工作树的目录布局。
    #
    # `features`、`labels` 和 `run_log` 都是指向共享产物存储区的符号链接，
    # `create_experiment` 无法复制它们。因此，`open_study(execution_tier="preview")` 会进入
    # 原地读取分支，返回一个研究对象，其 `root` *就是*标准案例目录，
    # 只有写入操作被重定向。在这种布局下，预览会读到标准运行的记录。
    # 如果让预览指向手工创建的隔离根目录，无论保护逻辑是否存在，
    # 测试都会通过。
    """A maintainer worktree's layout, built rather than described.

    `features`, `labels` and `run_log` are symlinks into the shared artifact store, which
    `create_experiment` cannot copy - so `open_study(execution_tier="preview")` takes the
    read-in-place branch and hands back a study whose `root` *is* the canonical case
    directory, with only its writes redirected. That is the layout where a preview reads
    canonical rows, and pointing a preview at a hand-made isolated root would pass whether
    or not the guard existed.
    """
    release_root = tmp_path / "worktree"
    case_dir = release_root / "case_studies" / "etfs"
    case_dir.mkdir(parents=True)
    (release_root / "case_studies" / "config").symlink_to(
        REPO_ROOT / "case_studies" / "config", target_is_directory=True
    )
    (case_dir / "config").symlink_to(
        REPO_ROOT / "case_studies" / "etfs" / "config", target_is_directory=True
    )
    for generated in ("features", "labels", "run_log"):
        target = published.root / generated
        target.mkdir(exist_ok=True)
        (case_dir / generated).symlink_to(target, target_is_directory=True)
    return release_root


class TestThePreviewTier:
    # 中文说明
    # 预览从不创建正式总体，因此也从不取代正式总体。
    #
    # 执行层级由研究对象自身保存，应向它查询，不能从 `ML4T_OUTPUT_DIR` 推断。
    # 因此，这些测试会打开真正的预览研究对象。如果临时替换环境变量，
    # 断言所依据的就是代码已不再读取的信号。先前版本中有两个测试正因如此，
    # 虽然自身逻辑一致，却没有检验任何实际行为。
    """A preview never creates an official population, so it never supersedes one.

    The tier is asked of the study, which holds it, rather than of `ML4T_OUTPUT_DIR`. These
    tests therefore open real preview studies: a monkeypatched environment variable would be
    asserting against a signal the code no longer reads, which is how the previous version of
    two of these agreed with itself while describing nothing.
    """

    def test_a_preview_is_never_offered_the_hash(self, study: Study, tmp_path: Path) -> None:
        # 中文说明
        # 维护者使用的分支中，预览读取的是标准注册表。
        #
        # 这里的查询会成功，因此只有执行层级才能决定不传入哈希值。
        """The maintainer branch, where the registry a preview reads is the canonical one.

        The lookup cannot be what withholds the hash here - it succeeds. Only the tier can.
        """
        first = _publish(study, MEMBERS_ONE)
        # 标准运行能解析出这个哈希值，因此预览不返回它是判断的结果，并非查无记录：
        # 两者使用的是同一个注册表、同一个名称和同一条声明。
        assert population_supersedes(study, name=first.name, declared=first.hash) == first.hash

        preview = open_study(
            "etfs",
            execution_tier="preview",
            workspace=tmp_path / "preview-workspace",
            release_root=_symlinked_worktree(tmp_path, study),
        )
        # 这是测试成立的前提。如果 `open_study` 今后为使用符号链接的预览分配独立根目录，
        # 这个测试就不再反映需要防范的情形，届时必须重新审视它，不能直接删除。
        assert (preview.root / "run_log").is_symlink()
        assert population_supersedes(preview, name=first.name, declared=first.hash) is None

    def test_an_isolated_preview_is_refused_too(self, tmp_path: Path) -> None:
        # 中文说明
        # CI 使用的分支，依赖环境变量的保护逻辑始终无法覆盖它。
        #
        # 如果生成的目录不是符号链接（每次 CI 检出和每份全新克隆都是如此），
        # `open_study` 就会通过 `Study.open` 返回隔离的研究对象，而此前该对象会按标准层级激活。
        # 因此，隔离预览*被标记为标准运行*，在 CI 实际执行的唯一一条路径上，拒绝写入的逻辑从未运行。
        # 检查写入是否被拒绝的测试在维护者的机器上通过了，
        # 而它在 CI 中之所以也能过关，只是因为 CI 从未尝试验证这一行为。
        """The CI branch, which no environment-based guard could ever reach.

        When the generated directories are not symlinks - every CI checkout and every clean
        clone - `open_study` returns an isolated study through `Study.open`, which activated
        as canonical. So an isolated preview was *stamped canonical* and the refusal never ran
        on the one path CI exercises. A test asserting the refusal passed on a maintainer's
        machine and would have passed in CI only because CI never tried.
        """
        preview = open_study(
            "etfs",
            execution_tier="preview",
            workspace=tmp_path / "isolated",
            release_root=_seed_release(tmp_path),
        )
        assert not (preview.root / "run_log").is_symlink()
        with pytest.raises(ValueError, match="preview run cannot create an official population"):
            _publish(preview, MEMBERS_ONE)

    def test_a_canonical_study_opened_alongside_a_preview_still_resolves(
        self, study: Study, tmp_path: Path
    ) -> None:
        # 中文说明
        # 同一进程中有两个研究对象时，仅凭环境变量无法判断各自的层级。
        #
        # `ML4T_OUTPUT_DIR` 是进程级全局变量，`activate` 从不清除它，因此读取它
        # 只能回答“是否有任何预览处于活动状态”，两个方向的判断都可能出错：
        # 不限定作用范围时，只因标准研究对象后运行，就一律不向它传入哈希值；
        # 将作用范围限定到输出根目录时，后来激活的标准研究对象又会清除仍在运行的预览的标记。
        # 每个研究对象自行保存层级后，打开它们的顺序就不再影响结果。
        """One process, two studies - the case the environment could never answer.

        `ML4T_OUTPUT_DIR` is process-global and `activate` never clears it, so reading it
        answered "is a preview active anywhere" and got this backwards in both directions:
        unscoped it withheld from every canonical study that merely ran second, and scoped to
        an output root it let a later canonical activation clear a live preview's stamp. The
        study holds its own tier, so the order they are opened in stops mattering.
        """
        first = _publish(study, MEMBERS_ONE)
        # 这里特意使用带符号链接的预览。隔离预览的注册表为空，
        # 无论是否检查执行层级，都会返回 `None`，因此即便存在这个测试要捕获的缺陷，
        # 断言也会成立。这里的预览读取标准注册表，
        # 查询本可成功，只有执行层级才能决定不传入哈希值。
        preview = open_study(
            "etfs",
            execution_tier="preview",
            workspace=tmp_path / "preview-workspace",
            release_root=_symlinked_worktree(tmp_path, study),
        )
        assert population_supersedes(preview, name=first.name, declared=first.hash) is None
        assert population_supersedes(study, name=first.name, declared=first.hash) == first.hash
        # 标准研究对象激活后再检查一次。正是这个顺序让按作用范围读取环境变量的方式失效：
        # 标准运行的标记覆盖了预览标记，导致预览被识别为标准运行。
        study.activate()
        assert population_supersedes(preview, name=first.name, declared=first.hash) is None
        assert population_supersedes(study, name=first.name, declared=first.hash) == first.hash

    def test_a_study_that_activates_preview_per_run_is_a_preview_while_it_does(
        self, study: Study
    ) -> None:
        # 中文说明
        # 除了打开研究对象时指定层级，每次激活也可指定层级，两种情况下都必须判断正确。
        #
        # `linear`、`gbm`、`tabular_dl`、`deep_learning`、`latent_factors` 和 `causal` 都会先打开
        # 一个研究对象，再用本次运行请求的层级调用 `study.activate(tier)`。
        # 这些研究对象打开时均为标准层级，因此只读取该字段的保护逻辑会将运行判定为标准层级，
        # 即使它正向 `.preview` 写入数据。这样一来，总体就会写入
        # 共享注册表，这正是该保护逻辑要防止的问题。
        """The tier is per activation, not only per open, and both readings must hold.

        `linear`, `gbm`, `tabular_dl`, `deep_learning`, `latent_factors` and `causal` all open
        one study and then call `study.activate(tier)` with whichever tier the run asked for.
        Those studies are opened canonical, so a guard reading only the field would say
        canonical while the run writes into `.preview` - and the population would land in the
        shared registry, which is the failure this guard exists for.
        """
        first = _publish(study, MEMBERS_ONE)
        assert population_supersedes(study, name=first.name, declared=first.hash) == first.hash

        study.activate("preview")
        assert study.execution_tier is ExecutionTier.CANONICAL
        assert population_supersedes(study, name=first.name, declared=first.hash) is None
        with pytest.raises(ValueError, match="preview run cannot create an official population"):
            _publish(study, MEMBERS_TWO)

        study.activate("canonical")
        assert population_supersedes(study, name=first.name, declared=first.hash) == first.hash

    def test_the_refusal_to_create_reads_the_same_signal(
        self, study: Study, tmp_path: Path
    ) -> None:
        # 中文说明
        # 两处使用同一套逻辑确定执行层级，因此不会随着实现变化而得出相互矛盾的判断。
        """One derivation for both, so they cannot drift into disagreeing about the tier."""
        preview = open_study(
            "etfs",
            execution_tier="preview",
            workspace=tmp_path / "preview-workspace",
            release_root=_symlinked_worktree(tmp_path, study),
        )
        with pytest.raises(ValueError, match="preview run cannot create an official population"):
            _publish(preview, MEMBERS_TWO)


class TestWhenTheRegistryReadItselfFails:
    # 中文说明
    # 只有一种操作错误表示“此处尚未发布过任何版本”。
    #
    # 在全新克隆的仓库中，调用会抛出 ``no such table: official_populations``。锁等待超时、I/O
    # 错误和数据库模式迁移不完整也会使同一调用抛出异常，但含义完全不同。
    # 如果对这四种情况一律返回 ``None``，就会漏掉作者实际拥有的前代版本。
    # 笔记本随后会重新拟合每一种配置，直到 ``create`` 因未指定前代版本而拒绝写入。
    # 声明前代版本正是为了避免这笔开销。
    """ "No generation is published here" is one operational error, not every one.

    The clean clone raises ``no such table: official_populations``. A lock timeout, an I/O
    error and a half-migrated schema raise from the same call and mean nothing of the sort.
    Answering all four with ``None`` withholds a predecessor the author does hold, and the
    notebook then refits every configuration before ``create`` refuses the write for naming
    none - the exact expense the declaration exists to avoid.
    """

    def test_a_missing_table_is_still_the_clean_clone(self, study: Study) -> None:
        db_path = study.root / "run_log" / "registry.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(db_path)
        db.execute("CREATE TABLE IF NOT EXISTS unrelated (x INTEGER)")
        db.commit()
        db.close()
        assert (
            population_supersedes(study, name="etfs-linear-validation-v1", declared="aaaa11112222")
            is None
        )

    def test_a_lock_timeout_propagates(self, study: Study, monkeypatch: pytest.MonkeyPatch) -> None:
        first = _publish(study, MEMBERS_ONE)

        def locked(*args: object, **kwargs: object) -> OfficialPopulation:
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(OfficialPopulation, "one", classmethod(locked))
        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            population_supersedes(study, name=first.name, declared=first.hash)

    def test_the_read_waits_as_long_as_every_other_reader_of_this_file(
        self, study: Study, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 中文说明
        # 驱动端为 120s，服务端为 60s，与 ``_open_registry`` 设置的两个超时时间一致。
        #
        # 这些读取操作直接打开注册表，因为通过 ``_open_registry`` 打开会执行
        # 定义数据库模式的 DDL，恰好把要检查全新克隆中是否存在的那些表创建出来。
        # 因此必须在这里设置超时时间，否则会回落到 SQLite 默认的五秒，
        # 而与并发写入方的普通竞争就足以让等待超过五秒。测试检查的是
        # ``population_supersedes`` 实际打开的连接，并非孤立地检查辅助函数。
        """120s on the driver and 60s server-side, the pair ``_open_registry`` sets.

        These reads open the registry directly rather than through ``_open_registry``, which
        would run the schema DDL and create the very tables a clean clone is being asked
        about - so the timeouts have to be set here or they fall back to SQLite's five
        seconds, which ordinary contention with a concurrent writer exceeds. Checked on the
        connection ``population_supersedes`` actually opens, not on the helper in isolation.
        """
        first = _publish(study, MEMBERS_ONE)
        opened: list[float | None] = []
        real_connect = sqlite3.connect

        def record(path, *args, **kwargs):
            opened.append(kwargs.get("timeout"))
            return real_connect(path, *args, **kwargs)

        monkeypatch.setattr(population_module.sqlite3, "connect", record)
        assert population_supersedes(study, name=first.name, declared=first.hash) == first.hash
        assert opened and all(timeout == 120.0 for timeout in opened)


class TestTheRootBasedForm:
    # 中文说明
    # `superseded_members_at` 根据指定目录查询退役成员，无需传入研究对象。
    #
    # `14_backtest` 用 `prediction_rows_at(CASE_DIR)` 读取目录，以免调用
    # `Study.open`。后者的每条分支最终都会调用 `activate()`，使笔记本后续操作
    # （包括 `run_backtest(register=True)` 的写入位置）都指向激活时选定的根目录。
    # 如果在这里通过研究对象查询版本承继关系，查询的注册表就会与待筛选目录的来源不同。
    # 两者的联接结果将失去意义，
    # 却不会显出明显的错误。
    """`superseded_members_at`, which answers for a directory instead of a study.

    `14_backtest` reads its catalog with `prediction_rows_at(CASE_DIR)` so that no
    `Study.open` runs: every branch of it ends in `activate()`, which re-points the rest of
    the notebook - including where `run_backtest(register=True)` writes - at whichever root
    the activation chose. A lineage question asked through a study there would answer for a
    different registry than the catalog being filtered, and the join between them would be
    meaningless rather than wrong in a visible way.
    """

    def test_it_retires_what_the_study_form_retires(self, study: Study) -> None:
        first = _publish(study, MEMBERS_ONE)
        _publish(study, MEMBERS_TWO, supersedes=first.hash)
        assert superseded_members_at(study.root) == superseded_members(study)
        assert superseded_members_at(study.root) == frozenset(MEMBERS_ONE)

    def test_it_is_member_wise_too(self, study: Study) -> None:
        # 与接收研究对象的接口一样，这里也必须逐个成员判断：重新拟合时，两个标识中
        # 只改动一个，就只退役这一个，不能让整个前代总体退役。
        kept, moved = MEMBERS_ONE
        first = _publish(study, (kept, moved))
        _publish(study, (kept, "eeee55556666"), supersedes=first.hash)
        assert superseded_members_at(study.root) == frozenset({moved})

    def test_it_retires_nothing_before_a_refit(self, study: Study) -> None:
        _publish(study, MEMBERS_ONE)
        assert superseded_members_at(study.root) == frozenset()

    def test_a_directory_with_no_registry_retires_nothing(self, tmp_path: Path) -> None:
        assert superseded_members_at(tmp_path / "absent") == frozenset()

    def test_it_reads_the_root_it_is_given_and_not_another(self, study: Study) -> None:
        # 中文说明
        # 通过两个根目录的结果差异，验证笔记本所依赖的性质。
        #
        # 传入发布根目录时，不能返回工作区的版本承继关系。否则，
        # 筛选所依据的注册表就会与 `prediction_rows_at` 读取的注册表不同。
        # 这正是需要提供按目录查询的接口而不通过研究对象查询的原因。
        """The property the notebook depends on, stated as the difference between two roots.

        Passing the released root must not report the workspace's lineage. If it did, the
        filter would answer for a registry other than the one `prediction_rows_at` read, which
        is the whole reason this form exists rather than a study.
        """
        first = _publish(study, MEMBERS_ONE)
        _publish(study, MEMBERS_TWO, supersedes=first.hash)
        assert superseded_members_at(study.root) == frozenset(MEMBERS_ONE)
        assert superseded_members_at(study.release_case_root) == frozenset()


class TestWhetherARegistryDeclaresPopulationsAtAll:
    # 中文说明
    # 通过查询注册表是否声明过总体，区分“此处未使用该机制”和“此处的机制出了问题”。
    #
    # `OfficialPopulation.one` 在两种情况下都会给出相同的“0 个当前标识”：注册表
    # 从未发布过总体，或已发布了多个总体却无法解析所查询的名称。
    # `13_model_analysis` 必须区分二者，因为前者是测试夹具的正常状态，
    # 后者则意味着某个模型族的记录会参与每一项比较，
    # 却没有任何声明涵盖这些记录。
    """The question that separates "not used here" from "broken here".

    `OfficialPopulation.one` answers both with the same "0 current identities": a registry that
    has never published a population, and one that publishes several but cannot resolve the
    name asked for. `13_model_analysis` has to tell them apart, because the first is the
    ordinary state of a fixture and the second means a family's rows would enter every
    comparison with no declaration covering them.
    """

    def test_a_registry_with_no_populations_names_none(self, study: Study) -> None:
        assert published_population_names_at(study.root) == frozenset()

    def test_it_names_a_generation_that_is_still_in_force(self, study: Study) -> None:
        first = _publish(study, MEMBERS_ONE)
        assert published_population_names_at(study.root) == frozenset({first.name})

    def test_it_names_a_forked_name_that_will_not_resolve(self, study: Study) -> None:
        # 中文说明
        # 笔记本不能把这种情形解读为“此注册表未声明任何总体”。
        #
        # `create` 会拒绝写入这种状态，因为在同一名称下发布第二代时，必须指明
        # 它取代的版本。因此，测试直接在存储层构造这一状态。它在实际中也可能这样产生：
        # 有人手工编辑了注册表，或注册表是按旧版数据库模式写入的。两个版本之间
        # 没有取代关系，就无法为该名称确定唯一的当前版本，
        # `OfficialPopulation.one` 会拒绝解析，给出的提示与注册表
        # 从未发布过任何总体时完全相同。这里的注册表显然声明了总体，因此笔记本必须
        # 拒绝比较，不能退回到仅凭目录记录决定哪些成员可以参与比较的做法。
        """The case the notebook must not read as "this registry declares no populations".

        `create` refuses to write this state - a second generation under a name must name what
        it supersedes - so it is built here at the storage layer, which is also how it would
        arise: a hand-edited registry, or one written under an earlier schema. Two generations
        with no edge between them leave the name with no single answer, and
        `OfficialPopulation.one` refuses it in the same words a registry that has published
        nothing produces. The registry plainly does declare populations, so the notebook must
        refuse the comparison rather than fall back to catalog admissibility.
        """
        first = _publish(study, MEMBERS_ONE)

        with sqlite3.connect(study.root / "run_log" / "registry.db") as db:
            columns = [row[1] for row in db.execute("PRAGMA table_info(official_populations)")]
            row = dict(
                zip(
                    columns,
                    db.execute(
                        "SELECT * FROM official_populations WHERE population_hash = ?",
                        (first.hash,),
                    ).fetchone(),
                    strict=True,
                )
            )
            row["population_hash"] = "f0rked0000000000"
            db.execute(
                f"INSERT INTO official_populations ({', '.join(columns)}) "
                f"VALUES ({', '.join('?' for _ in columns)})",
                [row[column] for column in columns],
            )

        with pytest.raises(ValueError, match="current identities"):
            OfficialPopulation.one(study, name=first.name)

        assert published_population_names_at(study.root) == frozenset({first.name})

    def test_a_directory_with_no_registry_names_none(self, tmp_path: Path) -> None:
        assert published_population_names_at(tmp_path / "absent") == frozenset()

    def test_a_registry_predating_the_mechanism_must_not_be_asked_to_resolve(
        self, tmp_path: Path
    ) -> None:
        # 中文说明
        # 为什么 `13_model_analysis` 要根据查询结果选择分支，而不能等到解析失败时再捕获异常。
        #
        # 正式总体机制出现之前写入的注册表没有 `official_populations` 表，
        # 此时 `OfficialPopulation.one` 会抛出 `sqlite3.OperationalError`，而在支持名称解析但找不到
        # 指定名称时，抛出的则是 `ValueError`。读者全新克隆仓库时面对的就是前一种注册表。
        # 因此，笔记本必须决定*不发起解析*。这个测试固定了该决定所依据的两种行为：
        # 辅助函数返回结果，解析器抛出异常。
        #
        # 如果将来 `one` 能处理表缺失的情况，这个测试就会失败，它所验证的分支逻辑
        # 也就可以简化。正因如此，这里除了检查辅助函数，
        # 还要对解析器的行为作出断言。
        """Why `13_model_analysis` branches on this answer instead of catching a failure.

        A registry written before official populations existed has no `official_populations`
        table, and `OfficialPopulation.one` raises `sqlite3.OperationalError` there rather than
        the `ValueError` a resolvable-but-absent name produces. A reader's clean clone is that
        registry. So the notebook has to decide *not to ask*, and this pins the pairing it
        decides on: the helper answers, the resolver raises.

        If `one` is ever made tolerant of the missing table, this fails and the branch it
        justifies can be simplified - which is the point of asserting the resolver's behaviour
        here rather than only the helper's.
        """
        case_dir = tmp_path / "etfs"
        (case_dir / "run_log").mkdir(parents=True)
        with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
            db.execute("CREATE TABLE unrelated (x INTEGER)")

        assert published_population_names_at(case_dir) == frozenset()

        with pytest.raises(sqlite3.OperationalError, match="no such table"):
            OfficialPopulation.one(
                Study.at(case_dir, case_study="etfs"), name="etfs-linear-validation-v1"
            )
