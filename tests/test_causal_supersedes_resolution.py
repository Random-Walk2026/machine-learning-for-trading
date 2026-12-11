# 中文说明
# 提交到版本库的因果运行前驱哈希值也必须适用于读者。
#
# `_enforce_causal_supersedes` 会拒绝为同一标签登记第二个当前标识，但直到写入时才会拒绝，此时 DML 拟合和每一次安慰剂重新拟合的计算成本都已付出。笔记本只能通过声明前驱来解决这个问题，因此前驱的哈希值也随源码一起提交。
#
# 这样一来，这个值对作者以外的所有人就都不适用了。Git 会忽略 `run_log/`，所以读者克隆的仓库里一条因果运行记录也没有。如果指明一个不存在的前驱，读者做完同样的计算后，仍会在同一处失败。作者的修复成了读者遇到的缺陷。
#
# 将默认值留空、在运行时传入映射也解决不了问题：`run-production-notebook.sh` 执行时不会覆盖任何参数，因为溯源检查要求以已提交的笔记本作为当前源码，从干净状态运行。一个只能通过参数覆盖传入的值，永远无法获得溯源标记。
#
# `causal_supersedes` 改为对照注册表解析声明，这样同一个提交值就能同时适用于作者和读者。`population_supersedes` 采用的也是这条规则。
"""A committed causal predecessor hash has to be right for the reader too.

`_enforce_causal_supersedes` refuses to register a second current identity for a label,
and it refuses at write time - after the DML fit and every placebo refit have been paid
for. The only way a notebook can answer that refusal is to declare the predecessor, so
the hash becomes committed source.

And then it is wrong for everyone who is not the author. `run_log/` is gitignored, so a
reader's clone holds no causal rows at all, and naming a predecessor that does not exist
fails at the same place after the same computation. The author's fix becomes the reader's
bug.

Leaving the default empty and passing the mapping at run time does not solve it either:
`run-production-notebook.sh` executes with no parameter overrides, because the provenance
gate requires the committed notebook to be the current source executed clean. A value that
only ever arrives as an override can never be stamped.

`causal_supersedes` resolves the declaration against the registry instead, which is what
makes one committed value right for both. Same rule as `population_supersedes`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from case_studies.research import causal_supersedes
from case_studies.research.workspace import Study
from tests.test_research_workspace import _seed_release

DECLARATION = '{"fwd_ret_1d": "6e17a9b4644c", "fwd_ret_5d": "e9623aa44d9a"}'
# 声明列出了两个标签，因此每次调用都必须指明笔记本会对这两个标签进行拟合。如果某个哈希值对应的标签不在本次运行的范围内，`supersedes_for` 会在任何拟合开始前拒绝它。
FITTED = ["fwd_ret_1d", "fwd_ret_5d"]


@pytest.fixture
def study(tmp_path: Path) -> Study:
    return Study.open(
        "etfs", workspace=tmp_path / "workspace", release_root=_seed_release(tmp_path)
    )


def _register(study: Study, causal_hash: str, label: str) -> None:
    # 中文说明
    # 只在注册表中写入一个当前有效的规范因果运行标识。
    #
    # 这里直接写入记录，不执行拟合，因为测试关注的是如何依据已有记录解析声明，而非记录是怎样产生的。执行层级和标识版本存放在 `spec_json` 中，`current_causal_identities` 就从那里读取这两项信息，因此本测试所执行的查询无法查到缺少规格的记录。
    """Put one current canonical causal identity in the registry, and nothing else.

    Written directly rather than through a fit: what is under test is how the declaration
    resolves against rows that exist, not how they got there. The tier and the identity
    version live in `spec_json`, which is where `current_causal_identities` reads them, so a
    row without a spec is invisible to the very query this is exercising.
    """
    from case_studies.utils.registry.specs import IDENTITY_VERSION
    from case_studies.utils.registry.store import _open_registry

    db = _open_registry(study.root)
    try:
        db.execute(
            "INSERT OR REPLACE INTO causal_runs "
            "(causal_hash, label, spec_json, supersedes_hash, created_at) VALUES (?,?,?,?,?)",
            (
                causal_hash,
                label,
                json.dumps({"identity_version": IDENTITY_VERSION, "execution_tier": "canonical"}),
                None,
                "2026-08-27T00:00:00+00:00",
            ),
        )
        db.commit()
    finally:
        db.close()


class TestWhenTheDeclaredPredecessorIsOffered:
    def test_a_clean_clone_withholds_it(self, study: Study) -> None:
        # 中文说明
        # 这是读者会遇到的情况，也是需要这套机制的原因。
        #
        # 注册表里一条因果运行记录也没有。如果传入哈希值，拟合会顺利完成，但登记时会因指明了注册表中从未存在的标识而失败。
        """The reader's case, and the one that made this necessary.

        No causal rows at all. Offering the hash makes the fit complete and then die at
        registration naming an identity the registry has never held.
        """
        assert causal_supersedes(study, DECLARATION, "fwd_ret_1d", labels=FITTED) is None

    def test_the_author_holding_that_identity_is_offered_it(self, study: Study) -> None:
        _register(study, "6e17a9b4644c", "fwd_ret_1d")
        assert causal_supersedes(study, DECLARATION, "fwd_ret_1d", labels=FITTED) == "6e17a9b4644c"

    def test_a_registry_holding_a_different_identity_withholds_it(self, study: Study) -> None:
        # 中文说明
        # 此时 `_enforce_causal_supersedes` 会拒绝登记，并指出所需的哈希值。这比让笔记本擅自使某个标识失效更合适。
        """`_enforce_causal_supersedes` then refuses and names the hash it needs, which is a
        better answer than this notebook retiring something nobody asked it to."""
        _register(study, "ffffffffffff", "fwd_ret_1d")
        assert causal_supersedes(study, DECLARATION, "fwd_ret_1d", labels=FITTED) is None

    def test_it_resolves_per_label(self, study: Study) -> None:
        # 中文说明
        # 一个标签的前驱存在，无法说明另一个标签的前驱是否存在。
        """One label's predecessor being present says nothing about another's."""
        _register(study, "6e17a9b4644c", "fwd_ret_1d")
        labels = FITTED
        assert causal_supersedes(study, DECLARATION, "fwd_ret_1d", labels=labels) == "6e17a9b4644c"
        assert causal_supersedes(study, DECLARATION, "fwd_ret_5d", labels=labels) is None

    def test_an_empty_declaration_is_never_offered(self, study: Study) -> None:
        _register(study, "6e17a9b4644c", "fwd_ret_1d")
        assert causal_supersedes(study, "", "fwd_ret_1d", labels=FITTED) is None
        assert causal_supersedes(study, None, "fwd_ret_1d", labels=FITTED) is None


class TestWhatItDoesNotChange:
    def test_a_declaration_naming_an_unfitted_label_still_raises(self, study: Study) -> None:
        # 中文说明
        # 解析仍由 `supersedes_for` 负责，拼写错误仍会在拟合前被发现。
        #
        # 对照注册表解析声明时，不能遇到笔记本无法执行的声明就悄悄跳过。解析器抛出异常正是为了防止这种情况，而且仍须在付出任何计算成本之前报错。
        """Parsing stays with `supersedes_for`, and a typo is still caught before the fit.

        Resolving against the registry must not turn a declaration the notebook cannot
        honour into a silent no-op - that is the failure the parser's raise exists to
        prevent, and it has to keep happening before anything is paid for.
        """
        with pytest.raises(ValueError, match="does not fit"):
            causal_supersedes(study, DECLARATION, "fwd_ret_1d", labels=["fwd_ret_1d", "other"])


class TestWhenTheRegistryReadItselfFails:
    # 中文说明
    # 操作错误不能证明注册表为空。
    #
    # 如果遇到任何 ``sqlite3.OperationalError`` 都返回 ``None``，就会把锁等待超时、I/O 错误和只迁移了一半的表结构都误判为刚克隆的干净仓库。这样，笔记本就不会传入注册表中实际存在的前驱，等到 DML 拟合和每一次安慰剂重新拟合都完成后，才因未指明前驱而在登记时失败。只有缺少相应数据表，才符合干净克隆分支对这种情况的判断。
    """An operational error is not evidence that the registry holds nothing.

    Answering every ``sqlite3.OperationalError`` with ``None`` reads a lock timeout, an I/O
    error and a half-migrated schema as the clean clone. The notebook then withholds the
    predecessor it does hold, pays for the DML fit and every placebo refit, and dies at
    registration for naming none. Only the missing table means what the clean-clone branch
    claims it means.
    """

    def _registry_without_the_causal_table(self, study: Study) -> None:
        import sqlite3

        db_path = study.root / "run_log" / "registry.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(db_path)
        db.execute("CREATE TABLE IF NOT EXISTS unrelated (x INTEGER)")
        db.commit()
        db.close()

    def test_a_missing_causal_table_is_still_the_clean_clone(self, study: Study) -> None:
        self._registry_without_the_causal_table(study)
        assert causal_supersedes(study, DECLARATION, "fwd_ret_1d", labels=FITTED) is None

    def test_a_lock_timeout_propagates(self, study: Study, monkeypatch) -> None:
        import sqlite3

        from case_studies.research import causal as causal_module

        self._registry_without_the_causal_table(study)

        def locked(*args: object, **kwargs: object) -> set[str]:
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(causal_module, "current_causal_identities", locked)
        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            causal_supersedes(study, DECLARATION, "fwd_ret_1d", labels=FITTED)

    def test_the_read_waits_as_long_as_every_other_reader_of_this_file(
        self, study: Study, monkeypatch
    ) -> None:
        # 中文说明
        # `_open_registry` 设置的两个超时时间分别为驱动端 120s、服务端 60s。
        #
        # 笔记本、回填任务和脚本会同时写入注册表。SQLite 默认的五秒等待时间过短，以至于普通的锁竞争就曾触发上述分支悄悄忽略的那种错误。
        """120s on the driver and 60s server-side, the pair `_open_registry` sets.

        A registry is written by notebooks, backfills and scripts at once, so SQLite's
        five-second default is short enough that ordinary contention produced the very
        error the branch above was swallowing.
        """
        import sqlite3

        from case_studies.research import causal as causal_module

        self._registry_without_the_causal_table(study)
        seen: dict[str, object] = {}

        def record(db: sqlite3.Connection, **kwargs: object) -> set[str]:
            seen["busy_timeout"] = db.execute("PRAGMA busy_timeout").fetchone()[0]
            return set()

        monkeypatch.setattr(causal_module, "current_causal_identities", record)
        causal_supersedes(study, DECLARATION, "fwd_ret_1d", labels=FITTED)
        assert seen["busy_timeout"] == 60000


class TestEveryCausalNotebookRoutesItsDeclarationThroughTheHelper:
    # 中文说明
    # 只有实际调用这一辅助函数的笔记本，才能为读者提供这项保护。
    #
    # 如果声明指向的前驱不存在于当前使用的注册表中，`causal_supersedes` 就不会传入该声明，上面的测试验证了这一点。直接调用 `supersedes_for` 的笔记本得不到这项保护：该函数解析字面值后就直接将它交给请求，因此即使仓库是刚克隆的，也会传入已提交的非空声明。等到拟合和每一次安慰剂重新拟合都完成后，`_enforce_causal_supersedes` 才会拒绝写入。避免白白付出这些计算成本，正是整套机制的目的。
    #
    # 声明为空时，这个缺陷不会显现，因此需要用测试来捕捉，不能只靠阅读代码。这个缺陷一直潜藏在 `cme_futures` 和 `crypto_perps_funding` 中，直到 #1120 的重新拟合为它们提供了哈希值才暴露出来。`us_equities_panel` 仍使用空字符串和同样的调用方式，因此无论哪次运行最先设置哈希值，都会在那次运行中出错。
    #
    # 因此，如果把必须满足的条件写成“非空声明使用辅助函数”，只要把笔记本中的声明重新设为空，测试就会再次通过。真正必须满足的条件是，任何因果分析笔记本都不得将 `SUPERSEDES_CAUSAL` 传给 `supersedes_for`。
    """The helper only protects the reader in the notebooks that actually call it.

    `causal_supersedes` withholds a declaration the registry in hand does not hold, and
    the tests above prove it does. None of that reaches a notebook that calls
    `supersedes_for` directly: that parses the literal and hands it straight to the
    request, so a committed non-empty declaration is offered against a clean clone and
    `_enforce_causal_supersedes` refuses the write - after the fit and every placebo
    refit are paid for, which is the cost this whole mechanism exists to avoid.

    The fault is invisible while the declaration is empty, which is why it needs a test
    rather than a reading. `cme_futures` and `crypto_perps_funding` carried it dormant
    until the #1120 refit gave them a hash, and `us_equities_panel` still had an empty
    string and the same call, so it would have broken on whichever run first set one.

    So the invariant is not "non-empty declarations use the helper", which would go green
    again the moment a notebook is reset to empty. It is that no causal notebook hands
    `SUPERSEDES_CAUSAL` to `supersedes_for` at all.
    """

    @staticmethod
    def _causal_notebooks() -> list[Path]:
        root = Path(__file__).resolve().parents[1] / "case_studies"
        found = sorted(root.glob("*/[0-9][0-9]_causal_dml.py"))
        assert found, "no causal notebooks found - the glob is wrong, not the corpus"
        return found

    def test_no_causal_notebook_passes_its_declaration_to_supersedes_for(self) -> None:
        import ast

        offenders = []
        for path in self._causal_notebooks():
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
                if name != "supersedes_for":
                    continue
                args = [a for a in node.args if isinstance(a, ast.Name)]
                if any(a.id == "SUPERSEDES_CAUSAL" for a in args):
                    offenders.append(f"{path.relative_to(path.parents[2])}:{node.lineno}")
        assert not offenders, (
            "these notebooks hand SUPERSEDES_CAUSAL to supersedes_for, so the declaration "
            "is offered against a reader's empty registry and the write is refused after "
            f"the fit is paid for: {offenders}. Call causal_supersedes(study, ...) instead."
        )

    def test_every_causal_notebook_calls_causal_supersedes(self) -> None:
        missing = [
            str(path.relative_to(path.parents[2]))
            for path in self._causal_notebooks()
            if "causal_supersedes(" not in path.read_text(encoding="utf-8")
        ]
        assert not missing, (
            "a causal notebook that never calls causal_supersedes has no way to withhold a "
            f"declaration from a reader's clone: {missing}"
        )
