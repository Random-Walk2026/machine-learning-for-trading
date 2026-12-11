# 中文说明
# 能否将声明中指定的候选集版本传给 `CandidateSet.create`。
#
# 若笔记本发布候选集后又更改了成员，就必须指明要替代哪个版本，否则 `create` 会拒绝写入。指定版本的哈希值随源代码一同提交，因此，同一份声明会遇到笔记本无法区分的三种情形。对于已发布的仓库，最重要的情形是读者刚克隆了一份干净的仓库副本。此时 Git 会忽略 `run_log/`，本地没有可供替代的版本，无条件传入声明就是错误的。
"""Whether a declared candidate-set generation may be offered to `CandidateSet.create`.

A notebook that has published a candidate set and then changed its membership has to name the
generation it replaces, or `create` refuses the write. The hash it names is committed source, so
the same declaration reaches three situations the notebook cannot tell apart, and offering it
unconditionally is wrong in the one that matters most for a published repository - a reader's
clean clone, where `run_log/` is gitignored and there is no generation to supersede.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import polars as pl
import pytest

from case_studies.research import CandidateSet, candidate_set_supersedes
from case_studies.research.workspace import Study


@pytest.fixture
def study(tmp_path: Path) -> Study:
    case_dir = tmp_path / "cs"
    (case_dir / "run_log").mkdir(parents=True)
    return Study(
        case_study="cs",
        root=case_dir,
        release_root=tmp_path,
        output_root=tmp_path,
        read_only=False,
        entry_point="test",
        manifest={},
    )


def _generations(study: Study, rows: list[tuple[str, str | None]]) -> None:
    # 中文说明
    # 直接写入版本沿革，让测试明确给出注册表的状态，无需逐代构建。
    """Write a lineage directly, so the test states the registry rather than building one."""
    db = sqlite3.connect(study.root / "run_log" / "registry.db")
    db.execute(
        "CREATE TABLE IF NOT EXISTS candidate_sets ("
        "set_hash TEXT PRIMARY KEY, name TEXT, member_kind TEXT, comparison_contract_json TEXT, "
        "created_at TEXT, git_commit TEXT, supersedes_hash TEXT)"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS candidate_set_members "
        "(set_hash TEXT, member_hash TEXT, ordinal INTEGER)"
    )
    for index, (set_hash, supersedes) in enumerate(rows):
        db.execute(
            "INSERT INTO candidate_sets VALUES (?,?,?,?,?,?,?)",
            (
                set_hash,
                "the-set",
                "backtest",
                '{"protocol": {}}',
                f"2026-01-0{index + 1}",
                "abc",
                supersedes,
            ),
        )
        db.execute("INSERT INTO candidate_set_members VALUES (?, ?, 0)", (set_hash, "member"))
    db.commit()
    db.close()


def test_a_clean_clone_withholds_the_declaration(study: Study) -> None:
    # 中文说明
    # 读者最初拿到的仓库中连 `candidate_sets` 表都没有。
    #
    # 如果首个版本声称要替代已有版本，`create` 就会拒绝写入。因此，如果笔记本在这里传入源码中提交的哈希值，读者首次运行时就会中断。
    """No `candidate_sets` table at all, which is what a reader starts with.

    `create` refuses a first generation that claims to supersede something, so a notebook that
    offers its committed hash here stops on the reader's first run.
    """
    assert not (study.root / "run_log" / "registry.db").exists()

    assert candidate_set_supersedes(study, name="the-set", declared="aaaaaaaaaaaa") is None


def test_an_empty_lineage_withholds_the_declaration(study: Study) -> None:
    # 中文说明
    # 表已存在，但其中没有这个名称对应的任何版本。
    """The table exists and holds no generation of this name."""
    _generations(study, [])

    assert candidate_set_supersedes(study, name="the-set", declared="aaaaaaaaaaaa") is None


def test_the_re_run_offers_the_hash_its_own_generation_replaced(study: Study) -> None:
    # 中文说明
    # 当前生效的版本正是这份声明所生成的版本。
    """The generation in force is the one this declaration produced."""
    _generations(study, [("aaaaaaaaaaaa", None), ("bbbbbbbbbbbb", "aaaaaaaaaaaa")])

    assert (
        candidate_set_supersedes(study, name="the-set", declared="aaaaaaaaaaaa") == "aaaaaaaaaaaa"
    )


def test_the_refit_offers_a_hash_that_names_the_tip(study: Study) -> None:
    # 中文说明
    # 声明指向当前最新版本，因此下一代版本将取代它。
    """The declaration names the current head, so the next generation goes over it."""
    _generations(study, [("aaaaaaaaaaaa", None)])

    assert (
        candidate_set_supersedes(study, name="the-set", declared="aaaaaaaaaaaa") == "aaaaaaaaaaaa"
    )


def test_a_hash_naming_neither_the_tip_nor_its_predecessor_is_withheld(study: Study) -> None:
    # 中文说明
    # 随后 `create` 会拒绝写入并指出所需的哈希值，比在这里猜测更好。
    """`create` then refuses and names the hash it wants, which beats this guessing."""
    _generations(study, [("aaaaaaaaaaaa", None), ("bbbbbbbbbbbb", "aaaaaaaaaaaa")])

    assert candidate_set_supersedes(study, name="the-set", declared="cccccccccccc") is None


def test_no_declaration_is_no_declaration(study: Study) -> None:
    _generations(study, [("aaaaaaaaaaaa", None)])

    assert candidate_set_supersedes(study, name="the-set", declared=None) is None
    assert candidate_set_supersedes(study, name="the-set", declared="") is None


def test_the_resolver_is_exported_beside_create() -> None:
    # 中文说明
    # 这个解析函数决定了应为 `CandidateSet.create` 自身的 `supersedes` 参数传入什么值。
    """It is the decision `CandidateSet.create`'s own `supersedes` parameter needs made."""
    assert "supersedes" in CandidateSet.create.__code__.co_varnames
    assert pl is not None
