# 中文说明
# 防止回归：数据根目录以仓库为基准，不随工作目录改变。
#
# 未设置 ``ML4T_DATA_PATH`` 时，``resolve_data_root()`` 会回退到
# ``cwd/data``，因此过去的解析结果取决于进程的启动位置。Jupyter Lab
# 在每个笔记本所属的章节目录中启动内核，导致所有加载数据的笔记本
# 在本地通过 ``uv`` 运行时都因 FileNotFoundError 而失败，
# 报错中的路径指向章节目录下的位置。
#
# 现在，``sitecustomize.py`` 会在解释器启动时设置该变量。这些测试
# 验证三项必要行为：环境中显式设置的值优先，``.env`` 中的设置会生效
# （因此，无论笔记本是否导入 ``utils.config``，解析结果都一致），
# 并且以章节目录为 cwd 时解析出的数据根目录
# 与以仓库根目录为 cwd 时相同。
#
# ``tests/test_chapter_imports.py`` 覆盖同一钩子的另一部分行为。
"""Guard: the data root is anchored to the repo, not to the working directory.

``resolve_data_root()`` falls back to ``cwd/data`` when ``ML4T_DATA_PATH`` is
unset, so the answer used to depend on where the process started. Jupyter Lab
starts every kernel in the notebook's own chapter directory, which made every
data-loading notebook fail on the local ``uv`` path with a FileNotFoundError
naming a path under the chapter directory.

``sitecustomize.py`` now sets the variable at interpreter startup. These tests
pin the three things that has to get right: an explicit value in the environment
wins, ``.env`` is honored (so the notebooks that import ``utils.config`` and the
ones that do not agree on the answer), and a chapter directory as cwd resolves to
the same place as the repo root.

``tests/test_chapter_imports.py`` covers the other half of the same hook.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CHAPTER_DIR = REPO_ROOT / "01_process_is_edge"

PROBE = "import os; print(os.environ.get('ML4T_DATA_PATH', ''))"


def _load_sitecustomize():
    # 中文说明
    # 按路径加载*本仓库的* sitecustomize.py。
    #
    # 直接执行 ``import sitecustomize``，返回的是当前解释器在启动时
    # 解析到的副本。在共享虚拟环境的工作树中，它来自另一份检出副本；
    # 在 Ubuntu 上，它由发行版提供。下面的单元测试针对本仓库中的文件，
    # 因此直接加载这个文件。
    """Load *this repo's* sitecustomize.py by path.

    A bare ``import sitecustomize`` returns whichever copy the running
    interpreter resolved at startup, which in a shared-venv worktree is another
    checkout's and on Ubuntu is the distro's. The unit tests below are about this
    file, so they load this file.
    """
    spec = importlib.util.spec_from_file_location(
        "ml4t_sitecustomize_under_test", REPO_ROOT / "sitecustomize.py"
    )
    mod = importlib.util.module_from_spec(spec)
    # 执行模块会实际运行数据根目录的定位逻辑。随后恢复变量的原有状态，
    # 以免加载待测模块改变其余测试看到的环境。
    before = os.environ.get("ML4T_DATA_PATH")
    try:
        spec.loader.exec_module(mod)
    finally:
        if before is None:
            os.environ.pop("ML4T_DATA_PATH", None)
        else:
            os.environ["ML4T_DATA_PATH"] = before
    return mod


def _probe(cwd: Path, env_overrides: dict[str, str] | None = None) -> str:
    # 中文说明
    # 从在 *cwd* 中新启动的解释器读取 ML4T_DATA_PATH。
    """Read ML4T_DATA_PATH out of a fresh interpreter started in *cwd*."""
    env = dict(os.environ)
    env.pop("ML4T_DATA_PATH", None)
    env.update(env_overrides or {})
    out = subprocess.run(
        [sys.executable, "-c", PROBE],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


@pytest.fixture
def anchor_ran() -> None:
    # 中文说明
    # 启动钩子被其他同名文件遮蔽时跳过测试，以免误报失败。
    #
    # 在基于 Debian/Ubuntu 系统解释器创建的虚拟环境中，发行版自带的
    # sitecustomize.py 会优先加载，本仓库的版本根本不会运行。这确实是个缺陷，
    # 但 ``scripts/verify_installation.py`` 会明确诊断这个问题；这里的测试
    # 检查的是钩子实际运行时的行为。
    """Skip when the startup hook is shadowed rather than reporting a false failure.

    On a venv built against a Debian/Ubuntu system interpreter the distro's own
    sitecustomize.py wins and this repo's never runs. That is a real defect, but
    it is the one ``scripts/verify_installation.py`` diagnoses by name; these
    tests are about what the hook does once it runs.
    """
    if not _probe(REPO_ROOT):
        pytest.skip("sitecustomize.py did not run in this environment")


def _expected_default_root() -> Path:
    # 中文说明
    # 未做任何配置时，钩子选用的数据根目录。
    #
    # 默认使用 ``<repo>/data``，但链接的 ``git worktree`` 例外。它只包含
    # ``data/`` 中纳入版本控制的目录骨架，不包含其中被 Git 忽略的数据集。
    # 这些数据集只存在于主工作树中，因此钩子借用主工作树的数据目录，
    # 以免指向一个虽存在却没有数据的目录。
    """Where the hook lands with nothing configured.

    ``<repo>/data``, except in a linked ``git worktree``, which gets the tracked
    skeleton of ``data/`` and none of the gitignored datasets under it: those live
    only in the main working tree, so the hook borrows that one rather than naming
    a directory that exists and holds nothing.
    """
    sitecustomize = _load_sitecustomize()
    default = REPO_ROOT / "data"
    if sitecustomize._has_datasets(default):
        return default
    main_tree = sitecustomize._main_worktree(REPO_ROOT)
    if main_tree is not None and sitecustomize._has_datasets(main_tree / "data"):
        return main_tree / "data"
    return default


def _expected_root() -> Path:
    # 中文说明
    # 钩子在*这台*机器上应解析出的路径。
    #
    # 结果并非一定是 ``<repo>/data``：把数据存放在另一块磁盘上的读者
    # 会在 ``.env`` 中设置 ML4T_DATA_PATH，读取该文件正是为了
    # 采用这项设置。若一律断言结果为仓库内的路径，测试就会在每台
    # 正确配置了该路径的机器上失败，包括这台机器。
    #
    # 规则会从候选根目录中选出*哪一个*，已由
    # ``tests/test_sitecustomize_data_root.py`` 使用专为测试创建的仓库和链接
    # 工作树加以验证。这里的测试补上另一半：无论从哪个目录启动，
    # 新的解释器都应得到相同的结果。
    """What the hook should resolve to on *this* machine.

    Not unconditionally ``<repo>/data``: a reader who keeps data on another drive
    sets ML4T_DATA_PATH in ``.env``, and honoring that is the whole point of
    reading the file. Asserting the repo path regardless would fail on every
    correctly-configured machine, including this one.

    *Which* of the possible roots the rule picks is pinned in
    ``tests/test_sitecustomize_data_root.py``, against a repository and a linked
    worktree built for the test. What the tests here add is the other half: a
    fresh interpreter started in any directory arrives at that same answer.
    """
    configured = _load_sitecustomize()._data_root_from_dotenv(REPO_ROOT)
    if not configured:
        return _expected_default_root()
    path = Path(configured).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def test_repo_root_resolves_to_the_configured_root(anchor_ran) -> None:
    assert Path(_probe(REPO_ROOT)) == _expected_root()


def test_chapter_directory_resolves_to_the_same_place(anchor_ran) -> None:
    # 中文说明
    # 原来的缺陷就在这里：此前解析出的路径是 <repo>/01_process_is_edge/data。
    """The defect itself: this used to be <repo>/01_process_is_edge/data."""
    assert Path(_probe(CHAPTER_DIR)) == _expected_root()


def test_every_directory_agrees(anchor_ran) -> None:
    # 中文说明
    # 无论解析结果是什么，都不能取决于进程从哪里启动。
    """Whatever the answer is, it must not depend on where the process started."""
    seen = {_probe(d) for d in (REPO_ROOT, CHAPTER_DIR, REPO_ROOT / "tests", Path.home())}
    assert len(seen) == 1, seen


def test_explicit_environment_value_wins(anchor_ran, tmp_path) -> None:
    assert _probe(CHAPTER_DIR, {"ML4T_DATA_PATH": str(tmp_path)}) == str(tmp_path)


def test_dotenv_value_is_honored(tmp_path, monkeypatch) -> None:
    # 中文说明
    # 读者按照 .env.example 配置后，必须在任何目录中都得到相同的结果。
    #
    # ``utils.config`` 会调用 ``load_dotenv``，因此导入它的笔记本一直都会
    # 采用 ``.env`` 中的设置，而未导入它的笔记本此前会悄无声息地忽略该值。
    # 启动钩子只读取这一个变量，使两类笔记本得到一致的结果。
    """A reader who follows .env.example must get the same answer everywhere.

    ``utils.config`` calls ``load_dotenv``, so notebooks that import it always
    honored ``.env``; notebooks that do not import it silently ignored the value.
    The startup hook reads the one variable so both groups agree.
    """
    sitecustomize = _load_sitecustomize()

    monkeypatch.setattr(sitecustomize, "_data_root_from_dotenv", lambda _root: str(tmp_path))
    monkeypatch.delenv("ML4T_DATA_PATH", raising=False)
    sitecustomize._anchor_data_root(REPO_ROOT)
    assert os.environ["ML4T_DATA_PATH"] == str(tmp_path)


def test_dotenv_relative_path_is_relative_to_the_repo(monkeypatch) -> None:
    # 中文说明
    # 否则，这项设置又会引入它本要消除的对 cwd 的依赖。
    """Otherwise the setting reintroduces the cwd dependence it is used to avoid."""
    sitecustomize = _load_sitecustomize()

    monkeypatch.setattr(sitecustomize, "_data_root_from_dotenv", lambda _root: "elsewhere/data")
    monkeypatch.delenv("ML4T_DATA_PATH", raising=False)
    sitecustomize._anchor_data_root(REPO_ROOT)
    assert Path(os.environ["ML4T_DATA_PATH"]) == REPO_ROOT / "elsewhere" / "data"


def test_dotenv_parser_reads_the_value(tmp_path) -> None:
    sitecustomize = _load_sitecustomize()

    (tmp_path / ".env").write_text(
        "# a comment\nOTHER=1\nML4T_DATA_PATH='/mnt/big/data'\nML4T_PATH=/nope\n"
    )
    assert sitecustomize._data_root_from_dotenv(tmp_path) == "/mnt/big/data"


def test_dotenv_parser_ignores_a_similar_name(tmp_path) -> None:
    sitecustomize = _load_sitecustomize()

    (tmp_path / ".env").write_text("ML4T_DATA_PATH_OLD=/wrong\n")
    assert sitecustomize._data_root_from_dotenv(tmp_path) is None


def test_dotenv_parser_tolerates_a_missing_file(tmp_path) -> None:
    sitecustomize = _load_sitecustomize()

    assert sitecustomize._data_root_from_dotenv(tmp_path) is None


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("ML4T_DATA_PATH=/mnt/big/data", "/mnt/big/data"),
        ('ML4T_DATA_PATH="/mnt/big/data"', "/mnt/big/data"),
        ("ML4T_DATA_PATH=/mnt/big/data # external disk", "/mnt/big/data"),
        ("export ML4T_DATA_PATH=/mnt/big/data", "/mnt/big/data"),
        ("ML4T_DATA_PATH=", None),
    ],
    ids=["plain", "quoted", "inline-comment", "export", "empty"],
)
def test_dotenv_parser_matches_load_dotenv(tmp_path, line, expected) -> None:
    # 中文说明
    # 这些写法都是读者可能使用的合法 .env 语法。
    #
    # 手写的解析器会错误处理最后三种写法，而这里一旦取错值，下游就无法纠正：
    # ``utils.config`` 调用 ``load_dotenv`` 时使用
    # ``override=False``，因此运行时用的就是钩子设置的值。
    """Every one of these is valid .env syntax a reader may write.

    A hand-rolled parser gets the last three wrong, and a wrong value here is one
    nothing downstream can fix: ``utils.config`` calls ``load_dotenv`` with
    ``override=False``, so whatever the hook sets is what the run uses.
    """
    sitecustomize = _load_sitecustomize()

    (tmp_path / ".env").write_text(line + "\n")
    assert sitecustomize._data_root_from_dotenv(tmp_path) == expected


def test_dotenv_parser_interpolates(tmp_path) -> None:
    sitecustomize = _load_sitecustomize()

    (tmp_path / ".env").write_text("ROOT=/mnt/big\nML4T_DATA_PATH=${ROOT}/data\n")
    assert sitecustomize._data_root_from_dotenv(tmp_path) == "/mnt/big/data"


def test_the_default_is_marked_as_a_default(monkeypatch) -> None:
    # 中文说明
    # tests/conftest.py 依据这个标记区分默认值和配置值。
    #
    # 纳入版本控制的 ``data/`` 目录树总是非空，因此没有标记的默认值会被误认为
    # 显式配置的数据根目录，使实际包含测试数据的检出副本被忽略，
    # 所有依赖数据的笔记本测试也会被静默跳过。
    """tests/conftest.py distinguishes on this.

    The tracked ``data/`` tree is never empty, so an unmarked default would look
    like a configured data root and hide the populated test-data checkout,
    silently skipping every data-dependent notebook test.
    """
    sitecustomize = _load_sitecustomize()

    monkeypatch.setattr(sitecustomize, "_data_root_from_dotenv", lambda _root: None)
    monkeypatch.delenv("ML4T_DATA_PATH", raising=False)
    monkeypatch.delenv("ML4T_DATA_PATH_IS_DEFAULT", raising=False)
    sitecustomize._anchor_data_root(REPO_ROOT)
    assert Path(os.environ["ML4T_DATA_PATH"]) == _expected_default_root()
    assert os.environ["ML4T_DATA_PATH_IS_DEFAULT"] == "1"


def test_a_configured_value_is_not_marked_as_a_default(monkeypatch, tmp_path) -> None:
    sitecustomize = _load_sitecustomize()

    monkeypatch.setattr(sitecustomize, "_data_root_from_dotenv", lambda _root: str(tmp_path))
    monkeypatch.delenv("ML4T_DATA_PATH", raising=False)
    monkeypatch.delenv("ML4T_DATA_PATH_IS_DEFAULT", raising=False)
    sitecustomize._anchor_data_root(REPO_ROOT)
    assert "ML4T_DATA_PATH_IS_DEFAULT" not in os.environ


def test_a_generated_env_omits_the_anchored_default() -> None:
    # 中文说明
    # 否则，这个标记到下一步就会失效。
    #
    # 如果新克隆的仓库没有 .env，conftest 就会写入一份。若将带标记的
    # 默认值写入其中，它就变成了显式设置，随后 _resolve_data_path() 的 .env
    # 分支就会返回这个值。这样只是多绕了一层，最终仍会静默跳过测试，
    # 而这正是设置标记要防止的情况。
    """Otherwise the marker is defeated one step later.

    conftest writes a .env when a clean clone has none. Writing the marked
    default into it promotes the default to an explicit setting, which the .env
    branch of _resolve_data_path() then returns — the same silent skip the marker
    exists to prevent, one indirection further along.
    """
    from tests.conftest import generated_env_contents

    written = generated_env_contents(
        REPO_ROOT,
        {"ML4T_DATA_PATH": str(REPO_ROOT / "data"), "ML4T_DATA_PATH_IS_DEFAULT": "1"},
    )
    assert "ML4T_DATA_PATH=" not in written
    assert f"ML4T_PATH={REPO_ROOT}" in written


def test_a_generated_env_keeps_a_chosen_data_path() -> None:
    from tests.conftest import generated_env_contents

    written = generated_env_contents(REPO_ROOT, {"ML4T_DATA_PATH": "/mnt/big/data"})
    assert "ML4T_DATA_PATH=/mnt/big/data" in written


def test_conftest_ignores_the_anchored_default(monkeypatch) -> None:
    # 中文说明
    # 在使用标记的位置，测试该标记旨在防止的回归问题。
    """The regression the marker exists to prevent, at the site that consumes it."""
    import tests.conftest as conftest

    monkeypatch.setenv("ML4T_DATA_PATH", str(REPO_ROOT / "data"))
    monkeypatch.setenv("ML4T_DATA_PATH_IS_DEFAULT", "1")
    resolved = conftest._resolve_data_path()
    # 无论最终选中哪个目录，都不能仅因源码树非空就选它。
    # 第 4 步仍可能返回该目录，但前提是其中有 Parquet 文件。
    if resolved == REPO_ROOT / "data":
        assert list((REPO_ROOT / "data").glob("*/*.parquet"))
