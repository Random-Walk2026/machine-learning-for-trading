# 中文说明
# ``conftest.py`` 中的自动启用夹具会对仓库中的每个测试生效。
#
# 正因为影响范围这么广，这些夹具值得单独测试：一个夹具可能在作者的环境中正常运行，却在某个 CI 作业的环境中抛出异常，导致该作业中的每个测试本身都通过，却都在清理阶段报错。``test-unit`` 不检出测试数据，第 21 章对应的步骤也没有覆盖工作流级别的 ``ML4T_DATA_PATH``。因此，一个在清理阶段导入 ``case_studies.research`` 的自动启用夹具，曾让一组完全不从磁盘读取数据的测试报出 70 个通过、70 个错误。
#
# 这个临时测试套件必须放在 ``tests/`` 下，因为 ``tests/conftest.py`` 只在这个目录下生效。写到 ``tmp_path`` 的套件根本不会加载 conftest，因此无论夹具做什么，测试都会通过。
"""The autouse fixtures in ``conftest.py`` run against every test in the repository.

That reach is what makes them worth a test of their own: a fixture that works in the
environment its author had, and raises in one CI job's environment, turns every test in
that job into a teardown error while the tests themselves pass. ``test-unit`` checks out
no test-data and its Chapter 21 step does not override the workflow-level
``ML4T_DATA_PATH``, so an autouse teardown that imports ``case_studies.research`` reported
70 passed and 70 errors there against tests that read nothing from disk.

The throwaway suite has to live under ``tests/`` because that is the only place
``tests/conftest.py`` applies. A suite written to ``tmp_path`` loads no conftest at all and
would pass whatever the fixture does.
"""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent


def test_autouse_teardown_survives_a_data_path_that_does_not_exist() -> None:
    # 中文说明
    # 一个完全不从磁盘读取数据的测试，不应因缺少数据集而在清理阶段失败。
    #
    # ``case_studies.research`` 会导入 ``utils.config``。当 ``ML4T_DATA_PATH`` 指向不存在的目录时，后者会在导入时抛出 ``FileNotFoundError``。在自动启用夹具的清理阶段访问该模块，会迫使本次运行中的每个测试都承担一个自己从未要求的依赖。清理时只需知道是否有代码导入过该模块并在其中留下了状态。读取 ``sys.modules`` 就能得到答案，无须导入任何模块。
    """A test that reads nothing from disk must not fail in teardown for want of a dataset.

    ``case_studies.research`` imports ``utils.config``, which raises ``FileNotFoundError`` at
    import time when ``ML4T_DATA_PATH`` names a directory that is not there. Reaching for that
    module from an autouse teardown charges every test in the run for a dependency it never
    asked for. Reading ``sys.modules`` answers the only question the teardown has - did
    anything import the module and leave state in it - without importing anything.
    """
    suite = Path(tempfile.mkdtemp(prefix="autouse_probe_", dir=TESTS_DIR))
    try:
        (suite / "test_reads_nothing.py").write_text(
            "def test_arithmetic():\n    assert 1 + 1 == 2\n"
        )
        env = dict(os.environ)
        env["ML4T_DATA_PATH"] = str(REPO_ROOT / "no-such-data-directory")
        env["PYTHONPATH"] = str(REPO_ROOT)
        env.pop("ML4T_DATA_PATH_IS_DEFAULT", None)
        result = subprocess.run(
            [sys.executable, "-m", "pytest", str(suite), "-p", "no:cacheprovider", "-q"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
    finally:
        shutil.rmtree(suite, ignore_errors=True)

    combined = result.stdout + result.stderr
    assert "Data directory not found" not in combined, combined
    assert "error" not in result.stdout, combined
    assert result.returncode == 0, combined


def _fixture_defs(tree: ast.Module) -> list[ast.FunctionDef]:
    # 中文说明
    # 由 ``pytest.fixture`` 装饰的顶层函数，无论装饰器采用哪种写法。
    """Top-level functions decorated with ``pytest.fixture``, however it is spelled."""
    out: list[ast.FunctionDef] = []
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            target = dec.func if isinstance(dec, ast.Call) else dec
            name = target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", "")
            if name == "fixture":
                out.append(node)
                break
    return out


def _is_autouse(node: ast.FunctionDef) -> bool:
    for dec in node.decorator_list:
        if not isinstance(dec, ast.Call):
            continue
        for kw in dec.keywords:
            if kw.arg == "autouse" and isinstance(kw.value, ast.Constant) and kw.value.value:
                return True
    return False


def _pops_the_output_root(node: ast.FunctionDef) -> bool:
    for call in ast.walk(node):
        if not isinstance(call, ast.Call):
            continue
        func = call.func
        if not (isinstance(func, ast.Attribute) and func.attr == "pop"):
            continue
        if not (isinstance(func.value, ast.Attribute) and func.value.attr == "environ"):
            continue
        if call.args and isinstance(call.args[0], ast.Constant):
            if call.args[0].value == "ML4T_OUTPUT_DIR":
                return True
    return False


def _test_modules() -> list[Path]:
    return sorted(p for p in TESTS_DIR.rglob("test_*.py") if p.name != "conftest.py")


def test_no_test_module_redefines_a_conftest_autouse_fixture() -> None:
    # 中文说明
    # 测试模块中的同名夹具会在该模块内取代 conftest 中的夹具。
    #
    # pytest 解析夹具时会选择作用范围最具体的定义，因此，如果模块定义了 ``_restore_output_root``，它就会取代 ``tests/conftest.py`` 中的同名夹具，两者不会一起运行。这里曾同时存在两种实现，而且行为不同：conftest 中的夹具将 ``ML4T_OUTPUT_DIR`` 恢复为 ``seeded_output_dir`` 设置的值，模块中的副本却把这个变量删掉了。2026-09-15 运行 ``pytest tests/test_cme_futures_research.py tests/test_artifact_specs.py`` 时，有两个测试失败，均报 ``Missing prerequisites for 'us_equities_panel': features/financial.parquet,
    # labels/fwd_ret_1d.parquet``。这些文件其实就在磁盘上，报错是因为此后的每个测试都以已提交到仓库的 ``case_studies/`` 目录树为基准解析 ``get_case_study_dir``。
    #
    # 一般来说，覆盖夹具是合理的。但不应覆盖负责恢复进程全局状态的自动启用夹具：调用处没有任何迹象表明 conftest 版本已停止运行，而受影响的测试却位于其他文件中。
    #
    # 同一条命令在一个检出目录中通过，在另一个检出目录中却失败，因此一次通过不足以证明缺陷已经消失。`--case-study` 工作树会通过符号链接将 `case_studies/<cs>/{features,labels}` 指向标准存储位置，这样无论变量是什么值，`get_case_study_dir` 都能解析到实际存在的产物。缺少这些链接的检出目录没有后备路径。要区分缺陷是真正修复了，还是被目录树掩盖了，要看变量是否得到恢复，不能只看测试是否通过。
    """A same-named fixture in a test module replaces the conftest one for that module.

    pytest resolves a fixture from the most specific definition, so a module that defines
    ``_restore_output_root`` does not run alongside ``tests/conftest.py``'s fixture of that
    name - it runs instead of it. Both copies existed here and they did not agree:
    conftest's puts ``ML4T_OUTPUT_DIR`` back to the value ``seeded_output_dir`` installed,
    and the module copies deleted it. Measured 2026-09-15 on
    ``pytest tests/test_cme_futures_research.py tests/test_artifact_specs.py``: two failures
    reading ``Missing prerequisites for 'us_equities_panel': features/financial.parquet,
    labels/fwd_ret_1d.parquet`` against files that are on disk, because every later test
    resolved ``get_case_study_dir`` against the committed ``case_studies/`` tree.

    An override is legitimate in general. An override of an autouse fixture that restores
    process-global state is not: nothing at the call site says the conftest version stopped
    running, and the tests that pay for it are in other files.

    The same command passes in one checkout and fails in another, so a green run is not
    evidence the bug is gone. A `--case-study` worktree symlinks
    `case_studies/<cs>/{features,labels}` to the canonical store, and `get_case_study_dir`
    then resolves to real artifacts whatever the variable says; a checkout without those
    links has no fallback. What distinguishes a fix from a tree that hides it is the variable
    being restored, not the run being green.
    """
    conftest = ast.parse((TESTS_DIR / "conftest.py").read_text())
    protected = {f.name for f in _fixture_defs(conftest) if _is_autouse(f)}
    assert protected, "tests/conftest.py defines no autouse fixtures - the check is vacuous"

    offenders = []
    for path in _test_modules():
        for fixture in _fixture_defs(ast.parse(path.read_text())):
            if fixture.name in protected:
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{fixture.lineno} {fixture.name}")
    assert not offenders, (
        "these fixtures replace an autouse fixture of the same name in tests/conftest.py, "
        "so conftest's version never runs for that module: " + ", ".join(offenders)
    )


def test_no_test_module_deletes_the_output_root_in_a_fixture() -> None:
    # 中文说明
    # 删除 ``ML4T_OUTPUT_DIR`` 与恢复它并不等价，而且删除操作的影响会延续到当前文件之外。
    #
    # ``seeded_output_dir`` 具有会话作用域，只写入该变量一次。因此，如果夹具在清理阶段移除它，受影响的是工作进程余下的整个运行过程，而不仅是当前模块中余下的测试。``tests/conftest.py`` 中的版本会恢复变量；即使模块级副本没有通过同名定义覆盖它，只要移除变量，也会破坏恢复效果。
    #
    # 测试函数体内的移除操作不受此检查限制。``test_research_workspace`` 移除该变量，是为了断言变量缺失时 ``Study.at`` 的行为，而这正是要测试的行为。
    """Deleting ``ML4T_OUTPUT_DIR`` is not the same as restoring it, and it outlives the file.

    ``seeded_output_dir`` is session-scoped and writes the variable exactly once, so a fixture
    that pops it in teardown removes it for the rest of the worker rather than for the rest of
    the module. ``tests/conftest.py`` carries the restoring version; a module-level copy that
    pops defeats it even when it does not shadow it by name.

    A pop inside a test body is untouched - ``test_research_workspace`` pops the variable to
    assert what ``Study.at`` does without one, which is the behaviour under test.
    """
    offenders = []
    for path in _test_modules():
        for fixture in _fixture_defs(ast.parse(path.read_text())):
            if _pops_the_output_root(fixture):
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{fixture.lineno} {fixture.name}")
    assert not offenders, (
        "these fixtures delete ML4T_OUTPUT_DIR instead of restoring it, which removes the "
        "seeded output root for every later test in the worker: " + ", ".join(offenders)
    )


def test_the_session_output_dir_is_not_adopted_from_a_leaking_fixture() -> None:
    # 中文说明
    # 会话应根据启动时的设置确定初始目录，不应采用后续夹具设置的目录。
    #
    # ``seeded_output_dir`` 具有会话作用域，以往它会在第一个需要它的测试运行时才读取 ``ML4T_OUTPUT_DIR`` 的当前值，无论这个测试何时运行。此时，该测试中作用域更大的夹具都已完成初始化，而自动启用的恢复夹具看不到这些改动：它具有函数作用域，记录的“先前”值是在那些夹具运行之后取得的，于是又原样恢复了它们泄漏的值。因此，任何文件中只要有一个模块作用域的夹具写入该变量，就会决定整个工作进程的输出目录。此后，所有使用者都会到某个已结束测试的临时目录树中查找产物。这就使 ``test_us_equities_pilot_helpers_preserve_current_outputs`` 把磁盘上实际存在的产物判为缺失，而单独运行它所在的文件时却能通过。
    #
    # 探测用的测试套件按文件顺序运行，让泄漏状态的模块排在最前，并断言会话的初始目录位于泄漏值所指的目录树之外。如果把夹具改回使用 ``os.environ.get``，该测试就会失败。
    #
    # 套件必须放在 ``tests/`` 下，因为 ``tests/conftest.py`` 只在这个目录下生效。它还必须在子进程中运行，因为被测的会话夹具每个会话只创建一次，而当前会话已经创建了它。
    """The session seeds the directory it started with, not one a later fixture installed.

    ``seeded_output_dir`` is session-scoped and used to read ``ML4T_OUTPUT_DIR`` live, at
    whatever point the first test needing it ran. Every higher-scoped fixture for that test
    has already set up by then, and the autouse restore cannot see any of them: it is
    function-scoped, so the value it captures as "before" is taken after they ran, and it
    faithfully puts their leak back. A module-scoped fixture in any file that writes the
    variable therefore chose the output directory for the whole worker, and every later
    consumer resolved artifacts inside a temp tree belonging to a finished test - which is
    what ``test_us_equities_pilot_helpers_preserve_current_outputs`` reads as artifacts
    missing that are present on disk, while passing when its own file runs alone.

    The probe suite runs in file order, with the leaking module sorting first, and asserts
    the seeded directory is outside the leaked tree. Reverting the fixture to
    ``os.environ.get`` fails it.

    It has to live under ``tests/`` because that is the only place ``tests/conftest.py``
    applies, and it runs in a subprocess because the session fixture under test is created
    once per session and this session has already created it.
    """
    suite = Path(tempfile.mkdtemp(prefix="output_dir_probe_", dir=TESTS_DIR))
    leaked = suite / "leaked-output-dir"
    try:
        (suite / "test_a_leaks.py").write_text(
            "import os\n"
            "import pytest\n"
            "\n"
            "LEAKED = os.environ['PROBE_LEAKED_DIR']\n"
            "\n"
            "\n"
            "@pytest.fixture(scope='module', autouse=True)\n"
            "def _leak():\n"
            "    # A module-scoped fixture sets up before every function-scoped one for the\n"
            "    # first test in this file, so conftest's restore captures the leak as the\n"
            "    # value to restore to.\n"
            "    os.environ['ML4T_OUTPUT_DIR'] = LEAKED\n"
            "    yield\n"
            "\n"
            "\n"
            "def test_leaks():\n"
            "    assert os.environ['ML4T_OUTPUT_DIR'] == LEAKED\n"
        )
        (suite / "test_b_seeds.py").write_text(
            "import os\n"
            "from pathlib import Path\n"
            "\n"
            "LEAKED = Path(os.environ['PROBE_LEAKED_DIR'])\n"
            "\n"
            "\n"
            "def test_the_seeded_dir_is_not_the_leaked_one(seeded_output_dir):\n"
            "    seeded = Path(seeded_output_dir)\n"
            "    assert LEAKED not in (seeded, *seeded.parents), (\n"
            "        f'seeded {seeded} inside the leaked tree {LEAKED}'\n"
            "    )\n"
        )
        env = dict(os.environ)
        env["PROBE_LEAKED_DIR"] = str(leaked)
        env["PYTHONPATH"] = str(REPO_ROOT)
        # 夹具必须遵循变量的初始设置，因此探测程序启动时不设置该变量，让夹具自行创建目录。如果运行时采用了泄漏的值，最终目录就会落在该值所指的目录树内。
        env.pop("ML4T_OUTPUT_DIR", None)
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                str(suite),
                "-p",
                "no:cacheprovider",
                "-p",
                "no:randomly",
                "-q",
            ],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
    finally:
        shutil.rmtree(suite, ignore_errors=True)

    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
