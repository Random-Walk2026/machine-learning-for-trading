# 中文说明
# 导入解析检查器的测试。
#
# 引入这项检查，是因为第 21 章发布的 `03_market_making_ppo.py` 使用了
# `from market_making_env import ...`，而 `market_making_env.py` 从未提交。
# 这些测试明确了检查器应如何发现这类问题，
# 以及应遵循哪些解析规则来避免误报合法导入。
"""Tests for the import-resolution guard.

The guard exists because Chapter 21 shipped `03_market_making_ppo.py` with
`from market_making_env import ...` while `market_making_env.py` was never
committed. These tests pin the behaviour that catches that, and the resolution
rules that keep it from crying wolf on legitimate imports.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / ".github" / "scripts"))

from check_import_resolution import (  # noqa: E402
    _path_builtins_are_readable,
    imports_with_lines,
    iter_source_files,
    resolves_in_repo,
    resolves_relative,
    third_party_names,
)


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    # 中文说明
    # 一个微型仓库：章节目录中有一个笔记本、一个与它同级的辅助模块和一个嵌套包，
    # 仓库根目录下还有一个包。
    """A miniature repo: a chapter dir with a notebook, a sibling helper,
    a nested package, and a root-level package."""
    (tmp_path / "07_chapter").mkdir()
    (tmp_path / "07_chapter" / "00_entry.py").write_text("")  # 使该目录成为入口目录
    (tmp_path / "07_chapter" / "helper.py").write_text("VALUE = 1\n")
    (tmp_path / "07_chapter" / "pkg").mkdir()
    (tmp_path / "07_chapter" / "pkg" / "__init__.py").write_text("")
    (tmp_path / "07_chapter" / "pkg" / "deep").mkdir()
    (tmp_path / "07_chapter" / "pkg" / "deep" / "mod.py").write_text("")
    (tmp_path / "utils").mkdir()
    (tmp_path / "utils" / "__init__.py").write_text("")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "tool.py").write_text("")
    return tmp_path


def test_missing_sibling_module_does_not_resolve(tree: Path) -> None:
    # 中文说明
    # 复现第 21 章的缺陷。
    """The Chapter 21 bug itself."""
    nb = tree / "07_chapter" / "01_notebook.py"
    nb.write_text("from market_making_env import MarketMakingEnv\n")
    assert not resolves_in_repo("market_making_env", nb, tree)


def test_present_sibling_module_resolves(tree: Path) -> None:
    nb = tree / "07_chapter" / "01_notebook.py"
    nb.write_text("from helper import VALUE\n")
    assert resolves_in_repo("helper", nb, tree)


def test_root_level_package_resolves(tree: Path) -> None:
    nb = tree / "07_chapter" / "01_notebook.py"
    nb.write_text("from utils import x\n")
    assert resolves_in_repo("utils", nb, tree)


def test_ancestor_package_resolves_from_nested_module(tree: Path) -> None:
    # 中文说明
    # `16_strategy_simulation/validation/adapters/*.py` 导入 `validation`。
    # 当入口是章节目录中的笔记本时，sys.path 包含该包的搜索目录。
    """`16_strategy_simulation/validation/adapters/*.py` imports `validation`,
    which is on sys.path when the entry point is a notebook in the chapter dir."""
    mod = tree / "07_chapter" / "pkg" / "deep" / "mod.py"
    assert resolves_in_repo("pkg", mod, tree)


def test_explicit_sys_path_insert_is_honored(tree: Path) -> None:
    # 中文说明
    # 将 `scripts/` 插入 sys.path 的测试可以从该目录导入模块。
    """Tests that insert `scripts/` on sys.path may import from it."""
    test_file = tree / "test_thing.py"
    test_file.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        'sys.path.insert(0, str(Path(__file__).parent / "scripts"))\n'
        "import tool\n"
    )
    assert resolves_in_repo("tool", test_file, tree)


def test_unrelated_name_still_fails_with_sys_path_insert(tree: Path) -> None:
    # 中文说明
    # 不能因为调用了 sys.path.insert 就放行所有无法解析的名称。
    """A sys.path.insert must not blanket-approve every unresolved name."""
    test_file = tree / "test_thing.py"
    test_file.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        'sys.path.insert(0, str(Path(__file__).parent / "scripts"))\n'
        "import nonexistent_module\n"
    )
    assert not resolves_in_repo("nonexistent_module", test_file, tree)


def test_an_unrelated_path_append_is_not_a_sys_path_mutation(tree: Path) -> None:
    # 中文说明
    # 如果匹配任意 `x.path.append()`，一个无关调用就能让错误的导入通过检查，
    # 恰好漏掉了检查器要发现的那类缺陷。
    """Matching any `x.path.append()` would let an unrelated call approve a broken
    import - a false negative in the exact bug class this guard covers."""
    test_file = tree / "test_thing.py"
    test_file.write_text('import config\nconfig.path.append("scripts")\nimport tool\n')
    assert not resolves_in_repo("tool", test_file, tree)
    # 对 sys 执行同样的调用时，添加的目录确实是导入搜索的根目录。
    test_file.write_text('import sys\nsys.path.append("scripts")\nimport tool\n')
    assert resolves_in_repo("tool", test_file, tree)


@pytest.mark.parametrize(
    "source",
    [
        'import config as sys\nsys.path.append("scripts")\nimport tool\n',
        'import sys\nsys = object()\nsys.path.append("scripts")\nimport tool\n',
        'from config import loader as sys\nsys.path.append("scripts")\nimport tool\n',
        'def f(sys):\n    sys.path.append("scripts")\n\n\nimport tool\n',
        'for sys in items:\n    sys.path.append("scripts")\n\nimport tool\n',
        'import sys\ntry:\n    pass\nexcept ValueError as sys:\n    pass\nsys.path.append("s")\nimport tool\n',
        # `case` 捕获模式的名称绑定不在 ast.Name 节点中，因此枚举节点类型时漏掉了它。
        'import sys\nmatch v:\n    case sys:\n        pass\nsys.path.append("scripts")\nimport tool\n',
        # 通配符导入可能引入来源模块自己的 `sys`，这里无法判定它绑定了哪些名称。
        'import sys\nfrom config import *\nsys.path.append("scripts")\nimport tool\n',
        # 嵌套导入只在 `f` 内绑定名称，因此模块级调用会引发
        # NameError，搜索路径也不会被修改。
        'def f():\n    import sys\n\n\nsys.path.append("scripts")\nimport tool\n',
        # `global` 声明本身不绑定名称，在该声明下赋值才会绑定名称。
        'import sys\nsys.path.append("scripts")\n\n\ndef clobber():\n'
        "    global sys\n    sys = None\n\n\nimport tool\n",
        # 这里根本没有 `import sys`，所以无论 `sys` 指什么，它都不是那个标准库模块。
        'sys.path.append("scripts")\nimport tool\n',
    ],
)
def test_a_sys_that_is_not_the_module_grants_nothing(tree: Path, source: str) -> None:
    # 中文说明
    # 这个名称必须在模块级作用域中绑定到标准库模块，仅仅拼作
    # `sys` 并不足够。如果它是别名、被重新赋值、用作形参、循环目标或 `case` 捕获目标，
    # 或者导入语句嵌套在函数内，`sys.path.append("scripts")` 就可能与模块搜索路径无关，
    # 或在调用时失败。认可这样的调用会让错误的导入通过检查。
    """The name has to be the stdlib module bound at module level, not just spelled
    `sys`. An alias, a reassignment, a parameter, a loop or `case` target, or an
    import nested in a function makes `sys.path.append("scripts")` an unrelated or
    failing call, and honoring it would approve a broken import."""
    test_file = tree / "test_thing.py"
    test_file.write_text(source)
    assert not resolves_in_repo("tool", test_file, tree)


@pytest.mark.parametrize(
    "source",
    [
        # `keyword.arg` 存放关键字实参名称，名称绑定也使用同名字段。
        # 读取字段时没有排除这种情况，导致这个文件未能通过检查。
        'import sys\nsys.path.insert(0, "scripts")\nconfigure(sys=sys)\nimport tool\n',
        # 名为 `sys_path` 的局部变量、名为 `sys` 的属性和字符串 "sys"
        # 都不会绑定 sys 这个名称。
        'import sys\nsys.path.insert(0, "scripts")\nsys_path = cfg.sys\nlabel = "sys"\nimport tool\n',
        # `global sys` 只指定赋值时会写入哪个作用域。
        # 在该声明下读取 sys.path 不会绑定任何名称。
        'import sys\nsys.path.insert(0, "scripts")\n\n\ndef show():\n'
        "    global sys\n    print(sys.path)\n\n\nimport tool\n",
    ],
)
def test_using_the_name_without_binding_it_keeps_the_credit(tree: Path, source: str) -> None:
    # 中文说明
    # 把模块作为参数传递，或给其他对象取一个相近的名字，都不会重新绑定模块名。
    # 如果把这些用法当作绑定，检查器就会忽略文件中实际插入的路径，
    # 将原本可用的导入判为失败。
    """Passing the module on, or naming something near it, is not a rebinding. A
    check that read these as bindings would reject the file's real path insert and
    fail a working import."""
    test_file = tree / "test_thing.py"
    test_file.write_text(source)
    assert resolves_in_repo("tool", test_file, tree)


def test_a_guarded_or_deferred_sys_path_insert_still_counts(tree: Path) -> None:
    # 中文说明
    # 检查器不对语句位置和作用域建模，因此检查文件中的导入时，也会计入条件语句或
    # 函数内插入的路径。检查器关注模块是否存在，不要求插入操作已经执行。
    # 无论插入操作是否执行，`tool` 都已提交到仓库；如果插入操作确实从未执行，
    # 首次使用该导入时就会引发指明模块名的 ImportError。
    """Position and scope are not modeled, so an insert inside a conditional or a
    function counts for the imports in the file. The guard asks whether the module
    exists, not whether the insert has run: `tool` is committed either way, and an
    insert that truly never runs raises a named ImportError on first use."""
    guarded = tree / "test_guarded.py"
    guarded.write_text(
        'import sys\n\nif True:\n    sys.path.insert(0, "scripts")\n    import tool\n'
    )
    assert resolves_in_repo("tool", guarded, tree)
    deferred = tree / "test_deferred.py"
    deferred.write_text(
        'import sys\n\n\ndef later():\n    import tool\n\n\nsys.path.insert(0, "scripts")\n'
    )
    assert resolves_in_repo("tool", deferred, tree)


def test_imports_are_extracted_with_line_numbers(tmp_path: Path) -> None:
    # 中文说明
    # 完整保留以点分隔的名称，以便解析子模块。
    """Dotted names are kept whole so submodules can be resolved."""
    src = tmp_path / "m.py"
    src.write_text("import os\n\nfrom pkg.sub import thing\nimport a.b as ab\n")
    found = {name: (lineno, level) for name, lineno, level in imports_with_lines(src)}
    assert found == {"os": (1, 0), "pkg.sub": (3, 0), "a.b": (4, 0)}


def test_missing_submodule_of_existing_package_does_not_resolve(tree: Path) -> None:
    # 中文说明
    # 即使 `utils` 存在，`from utils.missing import x` 仍会引发 ModuleNotFoundError，
    # 因此仅检查顶层名称并不够。
    """`from utils.missing import x` raises ModuleNotFoundError even though
    `utils` exists, so checking only the top-level component is not enough."""
    nb = tree / "07_chapter" / "01_notebook.py"
    nb.write_text("from utils.missing import thing\n")
    assert resolves_in_repo("utils", nb, tree)
    assert not resolves_in_repo("utils.missing", nb, tree)


def test_namespace_package_submodule_resolves(tree: Path) -> None:
    # 中文说明
    # 根据 PEP 420，`data/equities/` 即使没有 __init__.py 也能正常导入。
    """PEP 420: `data/equities/` has no __init__.py yet imports fine."""
    (tree / "data").mkdir()
    (tree / "data" / "equities").mkdir()
    (tree / "data" / "equities" / "loader.py").write_text("")
    nb = tree / "07_chapter" / "01_notebook.py"
    nb.write_text("from data.equities.loader import load\n")
    assert resolves_in_repo("data.equities.loader", nb, tree)
    assert not resolves_in_repo("data.equities.absent", nb, tree)


def test_relative_imports_are_captured_with_their_level(tmp_path: Path) -> None:
    # 中文说明
    # 两种形式都会被提取，同时记录用于确定导入起点的相对层级。
    """Both forms are captured, with the depth that anchors them."""
    src = tmp_path / "m.py"
    src.write_text("from . import sibling\nfrom .mod import thing\nfrom ..up import y\n")
    assert imports_with_lines(src) == [
        ("sibling", 1, 1),
        ("mod", 2, 1),
        ("up", 3, 2),
    ]


def test_bare_relative_import_of_missing_submodule_does_not_resolve(tree: Path) -> None:
    # 中文说明
    # `from . import missing` 这种写法让第 21 章的同类缺陷再次出现：
    # 检查器完全跳过了它，因此即使同级模块已被删除，导入仍通过了检查。
    """`from . import missing` is the form that let the Chapter 21 class of bug
    recur: it was skipped entirely, so a deleted sibling passed the guard."""
    pkg = tree / "07_chapter" / "pkg"
    mod = pkg / "thing.py"
    mod.write_text("from . import missing\n")
    assert not resolves_relative("missing", 1, mod, tree)
    (pkg / "missing.py").write_text("value = 1\n")
    assert resolves_relative("missing", 1, mod, tree)


def test_bare_relative_import_demands_a_module_not_an_init_binding(tree: Path) -> None:
    # 中文说明
    # 收紧后的检查规则及其拒绝的一种合法写法。
    #
    # 如果包的 __init__ 绑定了 CONSTANT，`from . import CONSTANT` 在运行时就能成功，
    # 但检查器仍会将其报告为错误。若认可包初始化文件中的名称绑定，
    # 检查器原本要捕获的那类缺陷就会再次漏检。`deepm/__init__.py` 执行
    # `from . import configs, dataset, ...`，而一旦把 __init__ 绑定的名称视为已解析，
    # 要判断这九个子模块中哪些必须存在于磁盘上，
    # 就得对 Python 的执行顺序进行静态建模。本仓库中没有文件
    # 依赖这种会被拒绝的写法。若有，错误信息会指出具体名称，
    # 改一行即可修复（`from .constants import CONSTANT`）。
    """The narrowed contract, and the one legal shape it rejects.

    `from . import CONSTANT` works at runtime when the package __init__ binds
    CONSTANT, and the guard reports it anyway. Accepting initializer bindings is
    what reopens the bug class this guard exists for: `deepm/__init__.py` does
    `from . import configs, dataset, ...`, and once a name an __init__ binds
    counts as resolution, deciding which of those nine submodules must exist on
    disk turns into a static model of Python's execution order. No file in this
    repo relies on the rejected form; one that did would get a named error and a
    one-line fix (`from .constants import CONSTANT`).
    """
    pkg = tree / "07_chapter" / "pkg"
    (pkg / "__init__.py").write_text("CONSTANT = 3\n\n\ndef helper():\n    pass\n")
    mod = pkg / "thing.py"
    mod.write_text("from . import CONSTANT, helper\n")
    assert not resolves_relative("CONSTANT", 1, mod, tree)
    assert not resolves_relative("helper", 1, mod, tree)
    # 存在同名子模块时，这个导入才能解析。
    (pkg / "CONSTANT.py").write_text("")
    assert resolves_relative("CONSTANT", 1, mod, tree)


def test_init_relative_imports_do_not_satisfy_themselves(tree: Path) -> None:
    # 中文说明
    # `deepm/__init__.py` 执行 `from . import configs, ...`，写法与发布版本中
    # 出现缺陷的代码完全相同。仅凭初始化文件提到子模块，无法证明子模块存在；
    # 对应的文件必须实际存在。
    """`deepm/__init__.py` does `from . import configs, ...` - the exact shape of
    the shipped bug. The initializer naming the submodule proves nothing; the
    file has to be there."""
    pkg = tree / "07_chapter" / "pkg"
    init = pkg / "__init__.py"
    init.write_text("from . import configs\n")
    assert not resolves_relative("configs", 1, init, tree)
    (pkg / "configs.py").write_text("")
    assert resolves_relative("configs", 1, init, tree)


def test_missing_relative_import_does_not_resolve(tree: Path) -> None:
    # 中文说明
    # 按相对导入的定义，`from .missing import value` 指向仓库中的一个文件。
    """`from .missing import value` names a repo file by definition."""
    mod = tree / "07_chapter" / "pkg" / "thing.py"
    mod.write_text("from .missing import value\n")
    assert not resolves_relative("missing", 1, mod, tree)
    (tree / "07_chapter" / "pkg" / "missing.py").write_text("value = 1\n")
    assert resolves_relative("missing", 1, mod, tree)


def test_parent_relative_import_resolves(tree: Path) -> None:
    # 中文说明
    # `from ..helper import x` 从上一级包开始解析。
    """`from ..helper import x` anchors one package higher."""
    mod = tree / "07_chapter" / "pkg" / "thing.py"
    mod.write_text("from ..helper import VALUE\n")
    assert resolves_relative("helper", 2, mod, tree)
    assert not resolves_relative("absent", 2, mod, tree)


def test_distribution_name_is_not_accepted_as_import_name() -> None:
    # 中文说明
    # 声明依赖 `scikit-learn` 后，`import sklearn` 可以通过检查，`import
    # scikit_learn` 则不能。放行后者会造成漏报。
    """Declaring `scikit-learn` permits `import sklearn`, not `import
    scikit_learn` — accepting the latter would be a false negative."""
    names = third_party_names(REPO_ROOT)
    assert "sklearn" in names
    assert "scikit_learn" not in names
    assert "tsfm_public" in names
    assert "granite_tsfm" not in names


def test_import_names_are_case_sensitive() -> None:
    # 中文说明
    # 在 Linux 上，`import NumPy` 会引发 ModuleNotFoundError，因此检查器认可的名称
    # 保留了实际导入时使用的大小写。根据 PEP 503，发行包名称
    # 不区分大小写，所以 `ipython` 映射到导入名 `IPython`，
    # 导入时不能任意选用这两种写法。
    """`import NumPy` raises ModuleNotFoundError on Linux, so the accepted names
    carry the casing they are imported under. Distribution names stay
    case-insensitive per PEP 503, which is why `ipython` maps to `IPython` rather
    than being accepted in either spelling."""
    names = third_party_names(REPO_ROOT)
    assert "numpy" in names
    assert "NumPy" not in names
    assert "IPython" in names
    assert "ipython" not in names


def test_an_absolute_sys_path_entry_is_not_reinterpreted(tree: Path) -> None:
    # 中文说明
    # 把 "/scripts" 改写为 <repo>/scripts，等于把 Python 从不搜索的目录当作搜索目录，
    # 导致错误的导入通过仓库自身的 scripts/ 目录被解析。
    """Rewriting "/scripts" to <repo>/scripts claimed a directory Python never
    searches, so a broken import resolved against the repo's own scripts/."""
    test_file = tree / "test_thing.py"
    test_file.write_text('import sys\nsys.path.insert(0, "/scripts")\nimport tool\n')
    assert not resolves_in_repo("tool", test_file, tree)
    # 确实指向仓库内部的绝对路径可以作为导入搜索的根目录。
    test_file.write_text(f'import sys\nsys.path.insert(0, "{tree / "scripts"}")\nimport tool\n')
    assert resolves_in_repo("tool", test_file, tree)


def test_a_multi_segment_path_insert_names_one_directory(tmp_path: Path) -> None:
    # 中文说明
    # `REPO_ROOT / ".github" / "scripts"` 用两个字面量组成一个搜索根目录。
    # 单独读取每个常量得到的是 `<repo>/.github` 和
    # `<repo>/scripts`，两者都不是原本指定的目录，因此导入未能通过检查。
    """`REPO_ROOT / ".github" / "scripts"` is one root written as two literals.
    Reading each constant on its own produced `<repo>/.github` and
    `<repo>/scripts` — neither the directory meant, so the import failed."""
    root = tmp_path / "repo"
    (root / ".github" / "scripts").mkdir(parents=True)
    (root / ".github" / "scripts" / "tool.py").write_text("")
    test_file = root / "test_thing.py"
    test_file.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "REPO_ROOT = Path(__file__).resolve().parent\n"
        'sys.path.insert(0, str(REPO_ROOT / ".github" / "scripts"))\n'
        "import tool\n"
    )
    assert resolves_in_repo("tool", test_file, root)

    # 这些路径片段不能各自作为独立的搜索根目录：如果模块只位于
    # 其中一个片段对应的目录中，就无法满足导入要求。
    (root / "scripts").mkdir()
    (root / "scripts" / "stray.py").write_text("")
    assert not resolves_in_repo("stray", test_file, root)


def test_a_base_outside_the_checkout_grants_nothing(tmp_path: Path) -> None:
    # 中文说明
    # 只读取字面量会把 `EXTERNAL_ROOT / "scripts"` 和
    # `REPO_ROOT / "scripts"` 视为同一个路径条目。结果，仅仅因为仓库在某个路径下
    # 提供了一个模块，导入就通过了检查，尽管代码运行时从不搜索该路径。
    """Reading only the literals made `EXTERNAL_ROOT / "scripts"` and
    `REPO_ROOT / "scripts"` the same entry, so an import passed on the strength
    of a module this repo ships at a path the running code never searches."""
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "tool.py").write_text("")
    test_file = root / "test_thing.py"

    test_file.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        'EXTERNAL_ROOT = Path("/somewhere/else")\n'
        'sys.path.insert(0, str(EXTERNAL_ROOT / "scripts"))\n'
        "import tool\n"
    )
    assert not resolves_in_repo("tool", test_file, root)

    # 如果基准目录确实是仓库根目录，同一个路径条目就会得到认可。
    test_file.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "REPO_ROOT = Path(__file__).resolve().parent\n"
        'sys.path.insert(0, str(REPO_ROOT / "scripts"))\n'
        "import tool\n"
    )
    assert resolves_in_repo("tool", test_file, root)


def test_an_unreadable_base_grants_nothing(tmp_path: Path) -> None:
    # 中文说明
    # 如果检查器无法追踪某个名称的取值，例如该值由计算得出、从别处导入或被重新绑定，
    # 就不能退回到仓库根目录。对无法确认有效的导入报错，代价较小；
    # 放行无法核验的导入，正是要防止的那类缺陷。
    """A name this reader cannot follow — computed, imported, rebound — must not
    fall back to the repo root. Reporting an import it cannot justify is the
    cheaper error; approving one it cannot check is the bug class itself."""
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "tool.py").write_text("")
    test_file = root / "test_thing.py"

    for base in (
        "BASE = os.environ['SOMEWHERE']",
        "from config import BASE",
        'BASE = Path("/a")\nBASE = Path("/b")',  # 名称被重新绑定：哪个值当前有效？
    ):
        test_file.write_text(
            "import sys\n"
            "import os\n"
            "from pathlib import Path\n"
            f"{base}\n"
            'sys.path.insert(0, str(BASE / "scripts"))\n'
            "import tool\n"
        )
        assert not resolves_in_repo("tool", test_file, root), base


def test_an_unreadable_first_assignment_still_counts_as_a_binding(tmp_path: Path) -> None:
    # 中文说明
    # 只统计检查器能解读的赋值，会漏记无法解读的第一次赋值。
    # 这样一来，可解读的第二次赋值看似成了唯一的绑定，检查器便把它的目录
    # 误用于一次实际采用第一次赋值结果的路径插入操作。
    """Counting only the assignments this reader understands let an unreadable
    first one go unrecorded, so the readable second one looked like the single
    binding and lent its directory to an insert that ran against the first."""
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "tool.py").write_text("")
    test_file = root / "test_thing.py"
    test_file.write_text(
        "import sys\n"
        "import os\n"
        "from pathlib import Path\n"
        "BASE = os.environ['SOMEWHERE']\n"
        'sys.path.insert(0, str(BASE / "scripts"))\n'
        "import tool\n"
        "BASE = Path(__file__).resolve().parent\n"
    )
    assert not resolves_in_repo("tool", test_file, root)


@pytest.mark.parametrize(
    "preamble",
    [
        "from mypath import Path",  # 并非来自 pathlib
        "from pathlib import Path as _P\nPath = _P\n",  # 名称被重新绑定
        "from pathlib import Path\ndef str(x):\n    return x\n",  # 内置名称被遮蔽
    ],
)
def test_a_shadowed_path_or_str_grants_nothing(tmp_path: Path, preamble: str) -> None:
    # 中文说明
    # 仅凭 `Path` 和 `str` 的拼写，无法保证它们指向预期的对象。如果这些名称在本地定义、
    # 从别处导入或被重新绑定，表达式看起来仍像是仓库内的路径，
    # 运行时却可能指向检出目录之外。
    """`Path` and `str` are spellings, not guarantees. A local, imported or
    rebound one can name a directory outside the checkout at runtime while the
    expression still reads as an in-repo path."""
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "tool.py").write_text("")
    test_file = root / "test_thing.py"
    test_file.write_text(
        f"import sys\n{preamble}\n"
        "REPO_ROOT = Path(__file__).resolve().parent\n"
        'sys.path.insert(0, str(REPO_ROOT / "scripts"))\n'
        "import tool\n"
    )
    assert not resolves_in_repo("tool", test_file, root)


@pytest.mark.parametrize(
    "preamble",
    [
        "from mypath import Path",  # 并非来自 pathlib
        "from pathlib import Path as _P\nPath = _P\n",  # 名称被重新绑定
        "from pathlib import Path\ndef str(x):\n    return x\n",  # 内置名称被遮蔽
    ],
)
def test_a_shadowed_path_or_str_grants_nothing_written_inline(
    tmp_path: Path, preamble: str
) -> None:
    # 中文说明
    # 这里测试同一种情况，只是把路径直接写成一个表达式，
    # 省去了模块级名称。只验证模块级名称会使检查器直接信任这种写法，因此，
    # 被遮蔽的 `Path` 或 `str` 在运行时仍可能指向检出目录之外，
    # 而插入的路径看起来却在仓库之内。
    """The same claim written as one expression rather than through a
    module-level name. Validating the names only left this form trusted, so a
    shadowed `Path` or `str` could still name a directory outside the checkout
    at runtime while the insert read as an in-repo path."""
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "tool.py").write_text("")
    test_file = root / "test_thing.py"
    test_file.write_text(
        f"import sys\n{preamble}\n"
        'sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))\n'
        "import tool\n"
    )
    assert not resolves_in_repo("tool", test_file, root)


@pytest.mark.parametrize(
    "pathlib_import",
    [
        "def helper():\n    from pathlib import Path\n",  # 仅在函数内绑定名称
        "class Holder:\n    from pathlib import Path\n",  # 绑定为类属性
    ],
)
def test_a_scoped_pathlib_import_grants_nothing(tmp_path: Path, pathlib_import: str) -> None:
    # 中文说明
    # 函数或类内部的导入不会在模块级作用域绑定该名称，
    # 因此旁边的模块级表达式 `Path(__file__)` 会引发 NameError，依赖它的路径插入操作
    # 根本不会执行。直接信任该文件，会使检查器依据一个从未存在过的
    # `sys.path` 条目放行导入。
    """An import inside a function or class does not bind the module-level name,
    so the `Path(__file__)` beside it raises NameError and the insert it builds
    never runs. Reading the file as trustworthy approved an import on the
    strength of a `sys.path` entry that never existed."""
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "tool.py").write_text("")
    test_file = root / "test_thing.py"
    test_file.write_text(
        f"import sys\n{pathlib_import}\n"
        'sys.path.insert(0, Path(__file__).resolve().parent / "scripts")\n'
        "import tool\n"
    )
    assert not resolves_in_repo("tool", test_file, root)


def test_a_plain_string_entry_needs_no_pathlib_import(tmp_path: Path) -> None:
    # 中文说明
    # 无论文件是否导入 `Path`，检查器都能解读字面量路径条目。
    # 在无法解读 `Path` 时拒绝整张名称映射表，会连带拒绝
    # `SCRIPTS = "scripts"`，而解读这条赋值既不需要 `Path`，也不需要 `str`。
    """A literal entry is readable whether or not the file imports `Path`.
    Refusing the whole name map when `Path` is unreadable rejected
    `SCRIPTS = "scripts"`, which needs neither `Path` nor `str` to be read."""
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "tool.py").write_text("")
    test_file = root / "test_thing.py"
    test_file.write_text(
        'import sys\n\nSCRIPTS = "scripts"\nsys.path.insert(0, SCRIPTS)\nimport tool\n'
    )
    assert resolves_in_repo("tool", test_file, root)


@pytest.mark.parametrize(
    ("base", "entry"),
    [
        (".", 'BASE / "scripts"'),  # TypeError：不支持 str / str 运算
        ("scripts/inner", "BASE.parent"),  # AttributeError：str 没有 .parent 属性
        (".", 'BASE.resolve() / "scripts"'),  # AttributeError：str 没有 .resolve 方法
    ],
)
def test_a_string_base_cannot_be_joined_or_walked(tmp_path: Path, base: str, entry: str) -> None:
    # 中文说明
    # `"." / "scripts"` 会引发 TypeError，因此插入操作根本不会执行，该目录
    # 也就不是搜索根目录。把所有字面量都当作 `Path` 解读，会丢失运行时类型信息，
    # 使检查器为一个从未存在过的路径条目认定搜索根目录。
    #
    # 这里特意让每种写法在被误读时都得到 `<repo>/scripts`，模块就位于该目录中。
    # 如果误读的结果是仓库根目录，断言就检验不出问题，
    # 因为无论如何，仓库根目录本来就是导入搜索的根目录。
    """`"." / "scripts"` raises TypeError, so the insert never runs and the
    directory is no resolution root. Reading every literal as a `Path` lost the
    runtime type and granted a root for an entry that never existed.

    Each shape is written so that misreading it yields `<repo>/scripts`, where
    the module sits — landing on the repo root instead would assert nothing,
    since the root is a resolution root regardless."""
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "tool.py").write_text("")
    test_file = root / "test_thing.py"
    # 导入 pathlib 是为了让测试检验运行时类型，而非仅仅检验表达式能否被解读。
    # 如果省略这条导入，检查器无论如何都会拒绝整张名称映射表，
    # 断言便会因与测试目标无关的原因而成立。
    test_file.write_text(
        "import sys\nfrom pathlib import Path\n\n"
        f'BASE = "{base}"\nsys.path.insert(0, {entry})\nimport tool\n'
    )
    assert not resolves_in_repo("tool", test_file, root)


def test_a_wildcard_import_makes_path_and_str_unreadable() -> None:
    # 中文说明
    # 这里无法判断通配符导入绑定了哪些名称，因此它可能在检查器不知情的情况下遮蔽 `Path` 或
    # `str`。`_sys_is_the_module` 在读取任何路径插入操作之前就会拒绝此类文件，
    # 所以这里直接对谓词本身作断言：谓词必须独立给出正确结果，
    # 不能依赖调用方的另一项无关检查。
    """What a wildcard binds cannot be read here, so it can shadow `Path` or
    `str` unseen. `_sys_is_the_module` rejects such a file before any insert is
    read, which is why this is asserted on the predicate itself: the predicate
    has to hold on its own rather than on a caller's unrelated check."""
    clean = "import sys\nfrom pathlib import Path\n"
    assert _path_builtins_are_readable(ast.parse(clean))
    assert not _path_builtins_are_readable(ast.parse(clean + "from custom import *\n"))


def test_dot_github_scripts_is_scanned(tmp_path: Path) -> None:
    # 中文说明
    # SKIP_DIRS 会跳过整个 `.github` 目录，这会让 `.github/scripts/` 中的
    # 检查器和笔记本工具（包括本检查器自身）悄然避开
    # 它们原本负责执行的检查。
    """SKIP_DIRS drops `.github` wholesale, which would silently exempt the
    guards and notebook tooling that live in `.github/scripts/` — including this
    guard itself — from the check they exist to enforce."""
    root = tmp_path / "repo"
    (root / ".github" / "workflows").mkdir(parents=True)
    (root / ".github" / "scripts").mkdir()
    (root / ".github" / "scripts" / "guard.py").write_text("")
    (root / ".github" / "workflows" / "helper.py").write_text("")
    (root / ".github" / "scripts" / "__pycache__").mkdir()
    (root / ".github" / "scripts" / "__pycache__" / "guard.py").write_text("")

    scanned = {p.relative_to(root).as_posix() for p in iter_source_files(root)}
    assert ".github/scripts/guard.py" in scanned
    assert ".github/workflows/helper.py" not in scanned
    assert ".github/scripts/__pycache__/guard.py" not in scanned


def test_a_path_entry_cannot_walk_out_of_the_repo(tmp_path: Path) -> None:
    # 中文说明
    # 仅凭路径的字面形式判断它是否位于仓库内并不够：`<repo>/../external` 的祖先路径中有 `<repo>`，
    # 而仓库内的符号链接可以指向任意位置。这两种情况都可能让检出目录外的模块
    # 满足本应因模块缺失而失败的导入。
    """Lexical containment was not enough: `<repo>/../external` lists `<repo>`
    among its parents, and an in-repo symlink can point anywhere. Either would let
    a module outside the checkout satisfy a missing import."""
    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "external"
    outside.mkdir()
    (outside / "tool.py").write_text("")
    test_file = root / "test_thing.py"

    test_file.write_text('import sys\nsys.path.insert(0, "../external")\nimport tool\n')
    assert not resolves_in_repo("tool", test_file, root)

    (root / "linked").symlink_to(outside)
    test_file.write_text('import sys\nsys.path.insert(0, "linked")\nimport tool\n')
    assert not resolves_in_repo("tool", test_file, root)

    # 指向仓库内部的符号链接仍可用于解析导入。
    inside = root / "scripts"
    inside.mkdir()
    (inside / "helper.py").write_text("")
    (root / "shortcut").symlink_to(inside)
    test_file.write_text('import sys\nsys.path.insert(0, "shortcut")\nimport helper\n')
    assert resolves_in_repo("helper", test_file, root)


def test_non_entry_point_ancestor_is_not_a_resolution_root(tmp_path: Path) -> None:
    # 中文说明
    # 直接按名称导入同级模块时，不得借助一个从未用来启动任何代码的
    # 中间目录完成解析。
    """A bare sibling import must not resolve via an intermediate directory
    that nothing is ever run from."""
    (tmp_path / "07_chapter").mkdir()
    (tmp_path / "07_chapter" / "01_notebook.py").write_text("")  # 使该目录成为入口目录
    (tmp_path / "07_chapter" / "sub").mkdir()
    (tmp_path / "07_chapter" / "sub" / "deep").mkdir()
    (tmp_path / "07_chapter" / "sub" / "neighbour.py").write_text("")
    (tmp_path / "07_chapter" / "chapter_helper.py").write_text("")
    deep = tmp_path / "07_chapter" / "sub" / "deep" / "mod.py"
    deep.write_text("import neighbour\n")
    # `07_chapter` 中有笔记本，因此它确实是入口所在的搜索根目录。
    assert resolves_in_repo("chapter_helper", deep, tmp_path)
    # 没有代码从 `07_chapter/sub` 启动，因此不能借助该目录导入 `neighbour`。
    assert not resolves_in_repo("neighbour", deep, tmp_path)


def test_declared_dependencies_are_recognized() -> None:
    # 中文说明
    # 在实际仓库中抽查发行包及其使用别名的导入名称。
    """Spot-check against the real repo: distributions and aliased import names."""
    names = third_party_names(REPO_ROOT)
    for name in ("polars", "numpy", "sklearn", "bs4", "yaml", "chronos", "tsfm_public"):
        assert name in names, f"{name} should be a recognized third-party import"


def test_repo_is_clean() -> None:
    # 中文说明
    # 整个仓库都应通过检查。CI 执行的就是这项准入检查。
    """The whole repo passes. This is the gate CI runs."""
    from check_import_resolution import main

    assert main() == 0
