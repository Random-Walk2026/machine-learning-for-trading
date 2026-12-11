# 中文说明
# 记录提交标识时，必须注明该提交是否与运行实际读取的工作树一致。
#
# 注册表记录中的 `git_commit` 和 `runtime_provenance` 中的 `source_commit`
# 过去都取写入时的 HEAD，写入过程从未检查工作树。如果启动运行时
# 检出的代码含有未提交的修改，记录就会把这次运行归于一个不可能产生该结果的源码版本，
# 而这条记录看起来与能够按提交标识定位源码的记录完全相同。
#
# 只能从现在起标记工作树状态：历史记录没有标记并不表示当时的工作树是干净的，
# 因为用于比对的那棵工作树已经不存在了。
#
# 本模块导入的依赖最重也只是 `utils.runtime`，而它仅依赖标准库，因此
# 本模块可以在未安装 torch 的 `test-unit` 作业中运行。
"""A recorded commit has to say whether it describes the tree the run read.

`git_commit` on a registry row, and `source_commit` inside `runtime_provenance`,
were both HEAD at write time with nothing consulting the worktree. A run started
from a checkout carrying uncommitted edits attested a source that could not have
produced it, and the row read exactly like one whose source is addressable.

Marking is only possible going forward: an unmarked historical row is not a clean
one, because the tree it would have been compared against is gone.

This module imports nothing heavier than `utils.runtime`, which is stdlib-only, so
it runs in the torch-free `test-unit` job.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from case_studies.utils.runtime import source_commit, worktree_marker


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), *args],
        text=True,
        stderr=subprocess.DEVNULL,
    ).strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "checkout"
    root.mkdir()
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "test@example.com")
    _git(root, "config", "user.name", "Test")
    (root / "model.py").write_text("VERSION = 1\n")
    _git(root, "add", "model.py")
    _git(root, "commit", "-q", "-m", "first")
    return root


def test_a_clean_worktree_records_the_commit_alone(repo: Path) -> None:
    head = _git(repo, "rev-parse", "HEAD")

    assert worktree_marker(repo) == ""
    assert source_commit(repo) == head


def test_a_modified_tracked_file_marks_the_commit(repo: Path) -> None:
    head = _git(repo, "rev-parse", "HEAD")
    (repo / "model.py").write_text("VERSION = 2\n")

    assert worktree_marker(repo) == "+dirty"
    assert source_commit(repo) == f"{head}+dirty"


def test_an_untracked_file_marks_the_commit_separately(repo: Path) -> None:
    # 中文说明
    # 未跟踪的模块也可以导入，因此它也是运行所读取内容的一部分。
    #
    # `git diff --quiet` 检查会漏掉这种情况，所以
    # 标记取自 `git status --porcelain` 的输出。未跟踪文件与
    # `+dirty` 分开报告，因为前者的问题较轻，而且 `ml4t/agents` 中的
    # `py_vs_head` 已在运行级标记中区分了这两种情况。
    """An untracked module is importable, so it is part of what the run read.

    This is the case a `git diff --quiet` check would miss, and the reason the
    marker is taken from `git status --porcelain` instead. It is reported apart
    from `+dirty` because it is the weaker failure, and because `py_vs_head` in
    `ml4t/agents` already separates the two for the run-level marker.
    """
    (repo / "scratch_model.py").write_text("VERSION = 99\n")

    assert worktree_marker(repo) == "+untracked"
    assert source_commit(repo).endswith("+untracked")


def test_a_tracked_change_outranks_an_untracked_file(repo: Path) -> None:
    # 中文说明
    # 两种情况同时出现时，记录必须报告较严重的那一种。
    """With both present the row has to report the stronger failure."""
    (repo / "model.py").write_text("VERSION = 6\n")
    (repo / "scratch_model.py").write_text("VERSION = 99\n")

    assert worktree_marker(repo) == "+dirty"


def test_a_staged_change_marks_the_commit(repo: Path) -> None:
    (repo / "model.py").write_text("VERSION = 3\n")
    _git(repo, "add", "model.py")

    assert worktree_marker(repo) == "+dirty"


def test_committing_the_change_clears_the_marker(repo: Path) -> None:
    (repo / "model.py").write_text("VERSION = 4\n")
    _git(repo, "add", "model.py")
    _git(repo, "commit", "-q", "-m", "second")

    assert worktree_marker(repo) == ""
    assert source_commit(repo) == _git(repo, "rev-parse", "HEAD")


def test_no_repository_is_unknown_rather_than_clean(tmp_path: Path) -> None:
    # 中文说明
    # 无法确定工作树状态时，不得将其视为干净。
    """Absence of an answer must not read as a clean tree."""
    outside = tmp_path / "not-a-repo"
    outside.mkdir()

    assert worktree_marker(outside) == "+unknown"
    assert source_commit(outside) == "unknown"


def test_the_registry_column_carries_the_same_marker(repo: Path, monkeypatch) -> None:
    # 中文说明
    # `_git_hash` 以当前工作目录为基准解析提交哈希，这个目录就是笔记本的工作目录。
    """`_git_hash` resolves against the working directory, which is the notebook's."""
    from case_studies.utils.registry.store import _git_hash

    monkeypatch.chdir(repo)
    short = _git(repo, "rev-parse", "--short", "HEAD")
    assert _git_hash() == short

    (repo / "model.py").write_text("VERSION = 5\n")
    assert _git_hash() == f"{short}+dirty"
