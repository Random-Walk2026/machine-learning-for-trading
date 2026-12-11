# 中文说明
# `sitecustomize` 决定各个入口点到哪里查找数据，因此这里用测试固定其规则。
#
# 这里测试的规则是：默认数据根目录为 `<repo>/data`。这适用于只有一个克隆的读者，
# 却不适用于链接的 `git worktree`，因为链接工作树只包含 `data/` 中受版本控制的目录结构，
# 不包含任何被 Git 忽略的数据集。这些数据集只存放在主工作树中。
#
# 两种情况都很重要。对只有一个克隆的读者启用回退，会悄然改变其数据根目录；
# 在链接工作树中不启用回退，则会提示读者下载磁盘上已有的数十 GB 数据。
"""`sitecustomize` decides where every entry point looks for data, so its rules are pinned here.

The rule under test: the default is `<repo>/data`, which is right for a reader with one clone
and wrong for a linked `git worktree`, because a worktree gets the tracked skeleton of `data/`
and none of the gitignored datasets. Those live only in the main working tree.

Both directions matter. Falling back for a reader would silently move their data root; not
falling back in a worktree tells them to download tens of gigabytes already on the disk.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_sitecustomize():
    # 中文说明
    # 以单独的模块名导入待测的 `sitecustomize`，以免遮蔽已安装的同名模块。
    """Import `sitecustomize` under its own name so the installed one is not shadowed."""
    spec = importlib.util.spec_from_file_location(
        "_sitecustomize_under_test", REPO_ROOT / "sitecustomize.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sc = load_sitecustomize()


@pytest.fixture
def clean_env(monkeypatch):
    monkeypatch.delenv("ML4T_DATA_PATH", raising=False)
    monkeypatch.delenv("ML4T_DATA_PATH_IS_DEFAULT", raising=False)


# --- 如何判定数据目录中已有数据集 ------------------------------------------------


def test_the_tracked_skeleton_is_not_datasets(tmp_path):
    # 中文说明
    # `data/etfs/market/` 已提交到仓库，但检出时里面没有数据集，所以仅检查目录是否存在还不够。
    """`data/etfs/market/` is committed and arrives empty, so a directory test is not enough."""
    (tmp_path / "etfs" / "market").mkdir(parents=True)
    (tmp_path / "etfs" / "market" / "config.yaml").write_text("name: etfs\n")
    (tmp_path / "etfs" / "market" / "download.py").write_text("# downloader\n")
    assert not sc._has_datasets(tmp_path)


@pytest.mark.parametrize("rel", ["etfs/market/etf_universe.parquet", "factors/mom_daily.parquet"])
def test_a_parquet_at_either_documented_depth_counts(tmp_path, rel):
    target = tmp_path / rel
    target.parent.mkdir(parents=True)
    target.write_bytes(b"")
    assert sc._has_datasets(tmp_path)


def test_a_missing_directory_is_not_datasets(tmp_path):
    assert not sc._has_datasets(tmp_path / "nope")


# --- 区分链接工作树与普通克隆 ----------------------------------------------------------


def test_the_main_working_tree_reports_no_main_worktree():
    # 中文说明
    # 这是读者使用普通克隆的情况。`--git-dir` 和 `--git-common-dir` 的值相同，因此不会触发回退。
    """The reader's case. `--git-dir` and `--git-common-dir` are equal, so there is no fallback."""
    common = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    main_tree = Path(common).parent
    assert sc._main_worktree(main_tree) is None


def test_a_linked_worktree_reports_the_tree_that_holds_the_data():
    if sc._main_worktree(REPO_ROOT) is None:
        pytest.skip("this checkout is the main working tree")
    assert (sc._main_worktree(REPO_ROOT) / ".git").exists()


def test_a_directory_outside_any_repository_is_not_a_worktree(tmp_path):
    assert sc._main_worktree(tmp_path) is None


# --- 在专为测试创建的仓库中验证相同的规则 -----------------------------------
#
# 上面的三个测试直接读取测试套件运行时所在的工作副本，因此在普通克隆中会跳过其中两个
# 关键测试，而每次 CI 运行和每位读者使用的都是普通克隆。这样一来，这次改动所针对的
# 代码分支在测试中就永远不会执行。创建一个真实仓库并为其添加真实的链接工作树，
# 只需调用几次 git 命令，在任何环境中都能运行，还能直接测试 `--git-common-dir` 本身，
# 而不必假定它会按约定工作，再用模拟对象绕过它。


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


def _repo_with_worktree(root: Path) -> tuple[Path, Path]:
    # 中文说明
    # 在 ``root/main`` 创建仓库，并在 ``root/linked`` 创建该仓库的链接工作树。
    """Build ``root/main`` as a repository and ``root/linked`` as a linked worktree of it."""
    main = root / "main"
    main.mkdir(parents=True)
    _git(main, "init", "-q", "-b", "main")
    _git(main, "config", "user.email", "test@example.com")
    _git(main, "config", "user.name", "Test")
    (main / "README.md").write_text("x\n")
    _git(main, "add", "README.md")
    _git(main, "commit", "-qm", "init")
    linked = root / "linked"
    _git(main, "worktree", "add", "-q", str(linked), "-b", "side")
    return main, linked


@pytest.fixture
def worktree_pair(tmp_path):
    return _repo_with_worktree(tmp_path)


def _dataset(data_root: Path) -> None:
    (data_root / "etfs").mkdir(parents=True, exist_ok=True)
    (data_root / "etfs" / "bars.parquet").write_bytes(b"")


def _skeleton(data_root: Path) -> None:
    # 中文说明
    # 链接工作树实际得到的是受版本控制的目录，其中没有 Parquet 文件。
    """What a linked worktree actually gets: the tracked directories, no parquet."""
    (data_root / "etfs" / "market").mkdir(parents=True)
    (data_root / "etfs" / "market" / "config.yaml").write_text("name: etfs\n")


def test_a_built_linked_worktree_resolves_to_its_main_tree(worktree_pair):
    main, linked = worktree_pair
    assert sc._main_worktree(linked) == main.resolve()
    assert sc._main_worktree(main) is None


def test_a_built_linked_worktree_borrows_the_main_trees_datasets(clean_env, worktree_pair):
    # 中文说明
    # 端到端复现该缺陷：链接工作树中只有目录结构，数据集在主工作树中。
    """The defect, end to end: skeleton in the worktree, datasets in the main tree."""
    main, linked = worktree_pair
    _dataset(main / "data")
    _skeleton(linked / "data")
    sc._anchor_data_root(linked)
    assert os.environ["ML4T_DATA_PATH"] == str(main.resolve() / "data")
    assert os.environ["ML4T_DATA_PATH_IS_DEFAULT"] == "1"


def test_a_worktree_with_its_own_datasets_keeps_them(clean_env, worktree_pair):
    # 中文说明
    # 回退机制只在默认目录没有数据集时调整路径，绝不会改变已经可用的数据根目录。
    """The fallback refines an empty default; it never moves a data root that works."""
    main, linked = worktree_pair
    _dataset(main / "data")
    _dataset(linked / "data")
    sc._anchor_data_root(linked)
    assert os.environ["ML4T_DATA_PATH"] == str(linked / "data")


def test_an_empty_main_tree_is_not_borrowed_from(clean_env, worktree_pair):
    # 中文说明
    # 借用一个同样没有数据集的目录，只会改变错误消息中指出的路径。
    """Borrowing an equally empty directory would only move where the error names."""
    main, linked = worktree_pair
    _skeleton(main / "data")
    _skeleton(linked / "data")
    sc._anchor_data_root(linked)
    assert os.environ["ML4T_DATA_PATH"] == str(linked / "data")


def test_the_main_working_tree_of_a_built_repo_never_falls_back(clean_env, worktree_pair):
    # 中文说明
    # 用实际仓库复现读者只有一个克隆的情形，而不把它当作测试的假设。
    """The reader with one clone, stated as a repository rather than as an assumption."""
    main, _linked = worktree_pair
    _skeleton(main / "data")
    sc._anchor_data_root(main)
    assert os.environ["ML4T_DATA_PATH"] == str(main / "data")


def test_a_checkout_path_containing_a_space_still_resolves(clean_env, tmp_path):
    # 中文说明
    # `git rev-parse` 每行输出一条路径，因此必须按行拆分输出，才能得到这两条路径。
    #
    # 如果按空白字符拆分，这里的输出就会被分成三部分，导致长度检查失败，
    # 回退机制也会悄然失效。如果目录名中含有空格，读者就会遇到这种情况，
    # 却无从知道找不到数据集与目录名中的空格有关。
    """`git rev-parse` prints one path per line, so the two paths must be split on lines.

    Splitting on whitespace yields three parts here, fails the length test, and silently
    disables the fallback - for a reader with a space in a directory name, who has no way to
    connect that to a missing dataset.
    """
    main, linked = _repo_with_worktree(tmp_path / "my checkouts")
    _dataset(main / "data")
    _skeleton(linked / "data")
    assert sc._main_worktree(linked) == main.resolve()
    sc._anchor_data_root(linked)
    assert os.environ["ML4T_DATA_PATH"] == str(main.resolve() / "data")


# --- 确定数据根目录的规则 -----------------------------------------------------------------------


def test_an_explicit_value_is_never_touched(monkeypatch, tmp_path):
    monkeypatch.setenv("ML4T_DATA_PATH", str(tmp_path))
    monkeypatch.delenv("ML4T_DATA_PATH_IS_DEFAULT", raising=False)
    sc._anchor_data_root(REPO_ROOT)
    assert os.environ["ML4T_DATA_PATH"] == str(tmp_path)
    assert "ML4T_DATA_PATH_IS_DEFAULT" not in os.environ


def test_a_populated_repo_data_directory_wins_and_is_marked_default(clean_env, tmp_path):
    # 中文说明
    # 读者只有一个克隆时，不会触发回退，默认路径仍会标记为默认值。
    """The reader with one clone: no fallback runs, and the default is still marked as one."""
    (tmp_path / "data" / "etfs").mkdir(parents=True)
    (tmp_path / "data" / "etfs" / "bars.parquet").write_bytes(b"")
    sc._anchor_data_root(tmp_path)
    assert os.environ["ML4T_DATA_PATH"] == str(tmp_path / "data")
    assert os.environ["ML4T_DATA_PATH_IS_DEFAULT"] == "1"


def test_an_unpopulated_non_worktree_keeps_the_repo_default(clean_env, tmp_path):
    # 中文说明
    # 既没有数据集，也没有可供借用数据集的主工作树，因此解析结果不变，
    # 后续代码会正确地报错：“你还没有下载数据”。
    """No datasets and no main tree to borrow from: the answer is unchanged, and the error
    downstream is the correct 'you have not downloaded the data yet'."""
    (tmp_path / "data" / "etfs" / "market").mkdir(parents=True)
    sc._anchor_data_root(tmp_path)
    assert os.environ["ML4T_DATA_PATH"] == str(tmp_path / "data")


def test_a_linked_worktree_falls_back_to_the_main_working_tree(clean_env, monkeypatch):
    main_tree = sc._main_worktree(REPO_ROOT)
    if main_tree is None:
        pytest.skip("this checkout is the main working tree")
    if sc._has_datasets(REPO_ROOT / "data"):
        pytest.skip("this worktree has its own datasets")
    monkeypatch.setattr(sc, "_data_root_from_dotenv", lambda _repo_root: None)
    sc._anchor_data_root(REPO_ROOT)
    assert os.environ["ML4T_DATA_PATH"] == str(main_tree / "data")
    assert os.environ["ML4T_DATA_PATH_IS_DEFAULT"] == "1"


def test_a_broken_git_still_anchors_the_variable(clean_env, tmp_path, monkeypatch):
    # 中文说明
    # 用此测试防止回退机制曾引入的回归问题再次出现。
    #
    # 程序先探测工作树，再给 `ML4T_DATA_PATH` 赋值。如果探测时的异常向上传播，
    # 模块级异常处理就会将其吞掉，导致该变量根本没有赋值。这样的结果比原来的默认值
    # `<repo>/data` 更糟，而回退机制本意是改进这一默认选择。从 tar 归档包安装时，
    # 以及在未安装 git 的容器中运行时，都会走到这一代码分支。
    """The regression the fallback introduced, pinned shut.

    The worktree probe runs BEFORE `ML4T_DATA_PATH` is assigned. If it propagated an error the
    module-level guard would swallow it and the variable would be left unset entirely - worse
    than the `<repo>/data` default it was meant to refine. A tarball install and a container
    with no git both take this path.
    """

    def explode(*_args, **_kwargs):
        raise FileNotFoundError("git: command not found")

    monkeypatch.setattr(sc.subprocess, "run", explode)
    (tmp_path / "data" / "etfs" / "market").mkdir(parents=True)
    sc._anchor_data_root(tmp_path)
    assert os.environ["ML4T_DATA_PATH"] == str(tmp_path / "data")
    assert os.environ["ML4T_DATA_PATH_IS_DEFAULT"] == "1"


def test_a_hung_git_is_not_an_error_either(clean_env, tmp_path, monkeypatch):
    def hang(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(cmd="git", timeout=10)

    monkeypatch.setattr(sc.subprocess, "run", hang)
    (tmp_path / "data").mkdir()
    sc._anchor_data_root(tmp_path)
    assert os.environ["ML4T_DATA_PATH"] == str(tmp_path / "data")


def test_the_resolved_root_is_the_one_the_loader_uses():
    # 中文说明
    # 端到端验证：无论在哪个工作树中运行，按规则确定的路径都与 `utils` 报告的路径一致。
    """End to end, in whatever tree this runs: the anchored value is what `utils` reports."""
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os; from utils import ML4T_DATA_PATH;"
            " print(os.environ['ML4T_DATA_PATH']); print(ML4T_DATA_PATH)",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if out.returncode != 0:
        pytest.skip(f"utils not importable here: {out.stderr.strip()[-200:]}")
    anchored, resolved = out.stdout.splitlines()
    assert Path(anchored).resolve() == Path(resolved).resolve()
    # 只有当这台机器上确实有该规则可找到的数据时，才检查结果目录中是否有数据集。
    # 对于从未运行过下载程序的全新克隆，正确解析出的目录本来就没有数据，
    # 而 CI 检出的正是这种状态。如果在这里断言目录中一定有数据集，
    # 那么对每位处于这种情况的读者，即使规则完全按文档所述工作，测试也会失败。
    # 仅凭当前工作树是链接工作树，也不能断定有数据集：其主工作树可能同样没有数据，
    # 此时正确的解析结果仍然是一个没有数据的目录。
    main_tree = sc._main_worktree(REPO_ROOT)
    reachable = sc._has_datasets(REPO_ROOT / "data") or (
        main_tree is not None and sc._has_datasets(main_tree / "data")
    )
    if reachable:
        assert sc._has_datasets(Path(resolved))
