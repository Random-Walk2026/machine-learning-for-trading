#!/usr/bin/env python3
# 中文说明
# 只要有一个随仓库发布的 ``.py`` 文件导入了不存在的模块，检查就失败。
#
# 这项检查旨在防止第 21 章中出现过的那类错误：读者拿到的 ``03_market_making_ppo.py``
# 包含 ``from market_making_env import ...``，但
# ``market_making_env.py`` 从未加入仓库。每位打开该笔记本的读者
# 在运行导入单元格时都遇到了 ``ModuleNotFoundError``。
#
# 这项检查特意采用**静态**方式，既不执行任何导入，也无需安装任何东西。
# 正因如此，每个 PR 都能在快速运行的 ``guards`` 作业中执行这项检查，
# 无需等到 Docker 镜像构建完成后才能在镜像内运行。导入名满足以下任一条件即可通过检查：
#
# 1. 属于 Python 标准库，或
# 2. 可以从该文件的 ``sys.path`` 中实际存在的某个目录解析到本仓库中的文件。
#    这样的目录可以是文件自身所在的目录、仓库根目录、运行笔记本时所在的某个祖先目录，
#    或文件自行插入的路径。如果名称以点分隔，
#    则逐段检查，或
# 3. 是已声明的第三方依赖实际使用的导入名。依赖来源包括 ``pyproject.toml`` 中的依赖项、
#    可选依赖组、dependency-groups 和 ``uv.lock``，
#    仅存在于非默认 Docker 镜像中的包还包括在
#    ``IMAGE_OVERRIDES`` 中。
#
# 相对导入以发起导入的文件所属的包为基准进行解析，两种写法都要求磁盘上存在相应模块：
# ``from .mod import x`` 需要 ``mod.py``，
# ``from . import x`` 需要 ``x.py``。
#
# 排除以上情况后，剩下的就是作者以为仓库中有、
# 实际却缺失的模块。
#
# **这项检查特意不判断代码何时运行。** 它只回答一个问题：
# 在当前文件能搜索到的位置，是否存在这个名称对应的模块？它不判断导入时的执行顺序。
# 因此，误报和漏报各留有一种情形，
# 两者都是可以接受的：
#
# * **误报：检查报错，运行时却能正常导入。** 在 ``from . import
#   NAME`` 中，如果 ``NAME`` 仅由包的 ``__init__.py`` 绑定（可以是常量、函数或重新导出的名称），
#   这种写法在 Python 中合法，但仍会被标记为错误。
#   要防住这类缺陷，就必须要求磁盘上存在模块：``deepm/__init__.py``
#   执行 ``from . import configs, dataset, ...``。一旦把初始化代码绑定的名称也算作解析成功，
#   要判断那九个子模块中哪些必须存在，
#   就得静态模拟执行顺序。仓库中没有文件使用这种会被拒绝的写法。
#   如果有，脚本会指出具体哪一项失败，
#   改一行即可修复（``from .constants import NAME``）。
# * **漏报：检查通过，运行时却导入失败。** 对 ``sys.path`` 的修改无论出现在文件何处都会被计入，
#   即使修改位于依赖它的导入语句下方，
#   或者位于从未调用的函数中，也不例外。执行受影响的导入语句会引发
#   ``ModuleNotFoundError``：模块级导入会立即报错，
#   延迟到函数或分支内执行的导入则在首次执行到该语句时报错。
#
# 这两种遗留情况都不会悄无声息，这也正是它们与本检查要防止的缺陷之间的区别：
# 第一种会让 CI 停止，并指出文件和行号；第二种则会让任何执行该导入的人
# 在此处遇到错误。如果为消除这两种情况而静态模拟 Python 的执行顺序，
# 新增误报的代价会超过收益，
# 因此检查的范围仍限于模块是否存在。
#
# 检查程序按表达式解析 ``sys.path`` 条目，不会只提取其中的字面量，
# 因此 ``REPO_ROOT / "sub"`` 和 ``EXTERNAL_ROOT / "sub"`` 是不同的条目：
# 目录究竟是否位于检出的工作树中，取决于绑定该名称的赋值语句。
# 检查程序只识别这些文件实际使用的写法
# （``Path(__file__)``、``.resolve()``、``.parent``、``.parents[n]``、``/``，以及仅在模块级绑定一次的名称）。
# 以其他方式构造的条目不能充当解析根目录，
# 因此该条目下无法解析的导入会被报告，而不会通过检查。
#
# 因此，添加依赖就要在 ``pyproject.toml`` 中声明它，
# 这本来就是必需的。只有当包的*导入名*与其
# *发行包名*不同时（如 ``beautifulsoup4`` 的导入名为 ``bs4``），才需要映射条目。
# 这份映射已经在 ``envs/test_all_imports.py`` 中定义，
# 检查程序直接复用它，无需维护第二份。
"""Fail if any shipped ``.py`` file imports a module that does not exist.

This is the guard for the Chapter 21 class of bug: ``03_market_making_ppo.py``
shipped to readers with ``from market_making_env import ...`` while
``market_making_env.py`` was never added to the repo. Every reader who opened
that notebook hit ``ModuleNotFoundError`` on the import cell.

The check is deliberately **static** — no imports are executed and nothing needs
to be installed. That is what lets it run in the fast ``guards`` job on every PR
instead of only inside a built Docker image. An import name passes if it is:

1. Python standard library, or
2. resolvable to files in this repo from a directory that is genuinely on
   ``sys.path`` for that file — its own directory, the repo root, an ancestor
   that notebooks are run from, or a path the file itself inserts — with every
   component of a dotted name checked, or
3. a declared third-party dependency (``pyproject.toml`` dependencies, optional
   dependency groups, dependency-groups, and ``uv.lock``, plus
   ``IMAGE_OVERRIDES`` for packages that live only in a non-default Docker
   image), under the name it is actually imported as.

Relative imports are resolved against the importing file's own package, and both
forms require a module on disk: ``from .mod import x`` needs ``mod.py``, and
``from . import x`` needs ``x.py``.

Anything else is, by elimination, a module the author expected to exist in the
repo and that is not there.

**What this guard deliberately does not check: when code runs.** It answers one
question - does a module by this name exist where this file can see it - and says
nothing about import-time ordering. That leaves one residual in each direction,
both accepted:

* **A false positive, reported here and working at runtime.** ``from . import
  NAME`` where ``NAME`` is only bound by the package's ``__init__.py`` (a
  constant, a function, a re-export) is legal Python and is flagged anyway.
  Requiring a module on disk is what closes the bug class: ``deepm/__init__.py``
  does ``from . import configs, dataset, ...``, and once a name an initializer
  binds counts as resolution, deciding which of those nine submodules must exist
  becomes a static model of execution order. No file in this repo uses the
  rejected form; one that did would get a named failure from this script and a
  one-line fix (``from .constants import NAME``).
* **A false negative, passing here and failing at runtime.** A ``sys.path``
  mutation counts wherever it sits in the file, so one placed below its import,
  or inside a function that is never called, is honored. Executing the affected
  import raises ``ModuleNotFoundError`` -- immediately for a module-level import,
  and whenever it is first reached for one deferred inside a function or branch.

Neither residual is silent, which is what separates them from the bug this guard
exists to prevent: the first stops CI with a named file and line, the second
stops whoever runs that import. Modeling Python's execution order statically to
close them costs more false positives than it buys, so the contract stays at
existence.

A ``sys.path`` entry is read as an expression rather than scavenged for the
literals in it, so ``REPO_ROOT / "sub"`` and ``EXTERNAL_ROOT / "sub"`` are not
the same entry: the assignment that bound the name decides whether the directory
is in the checkout at all. The vocabulary understood is the one these files use
(``Path(__file__)``, ``.resolve()``, ``.parent``, ``.parents[n]``, ``/``, a name
bound once at module level); an entry built any other way grants no resolution
root, so an unresolved import beneath it is reported rather than approved.

Adding a dependency therefore means declaring it in ``pyproject.toml`` — which
is required anyway. Only when a package's *import* name differs from its
*distribution* name (``bs4`` from ``beautifulsoup4``) does it need an entry, and
that mapping already exists in ``envs/test_all_imports.py``; this guard reuses
it rather than keeping a second copy.
"""

from __future__ import annotations

import ast
import re
import sys
import tomllib
from collections import Counter
from functools import lru_cache, partial
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from envs.scan_imports import SKIP_DIRS, STDLIB  # noqa: E402
from envs.test_all_imports import IMPORT_MAP  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]

# 导入名 -> 提供该名称的发行包，由仓库中唯一的权威映射
# envs/test_all_imports.py 反转而得。
IMPORT_ALIASES: dict[str, str] = {imp: dist for dist, imp in IMPORT_MAP.items()}


def _normalize(name: str) -> str:
    return name.strip().lower().replace("-", "_")


def declared_dependencies(root: Path) -> set[str]:
    # 中文说明
    # ``pyproject.toml`` 中各处声明的所有发行包名。
    """Every distribution name declared anywhere in ``pyproject.toml``."""
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    project = data.get("project", {})
    specs: list[str] = list(project.get("dependencies", []))
    for group in (project.get("optional-dependencies") or {}).values():
        specs.extend(group)
    for group in (data.get("dependency-groups") or {}).values():
        specs.extend(s for s in group if isinstance(s, str))
    return {_normalize(re.split(r"[<>=!\[;~ ]", s)[0]) for s in specs}


def locked_distributions(root: Path) -> set[str]:
    # 中文说明
    # ``uv.lock`` 中的所有发行包，它们构成读者实际获得的、已完成依赖解析的环境。
    #
    # 除了 ``pyproject.toml``，还读取锁文件，就能识别笔记本直接导入的
    # 传递依赖（如 ``joblib``、``networkx``），
    # 无需手动维护清单。
    """Every distribution in ``uv.lock`` — the resolved environment readers get.

    Using the lock file rather than only ``pyproject.toml`` means transitive
    packages that a notebook imports directly (``joblib``, ``networkx``) are
    recognized without hand-maintaining a list.
    """
    lock = root / "uv.lock"
    if not lock.is_file():
        return set()
    data = tomllib.loads(lock.read_text(encoding="utf-8"))
    return {_normalize(pkg["name"]) for pkg in data.get("package", []) if "name" in pkg}


def third_party_names(root: Path) -> set[str]:
    # 中文说明
    # 按依赖声明应当来自 site-packages 的导入名。
    #
    # 每个发行包只提供它实际使用的导入名。
    # 声明 ``scikit-learn`` 后，``import sklearn`` 可以通过检查，
    # ``import scikit_learn`` 则不能。后者在运行时会失败，
    # 如果在这里放行就会造成漏报。
    #
    # 对这两类名称的大小写采取不同处理是有意为之。**发行包名**
    # 不区分大小写（PEP 503），因此先规范化再查找。**导入名**
    # 区分大小写：在 Linux 上，``import NumPy`` 会引发 ``ModuleNotFoundError``，
    # 因此这里返回的名称保留实际导入时的大小写，调用方
    # 必须精确匹配。如果导入名是从发行包名*推导*出来的，
    # 就采用规范化后的形式，即几乎所有发行包实际使用的
    # 小写拼法。例外情况由
    # ``IMPORT_MAP`` 处理。导入名带有大写字母的包与导入名完全不同的包一样，
    # 都需要在该映射中列出。
    """Import names that are legitimately expected to come from site-packages.

    A distribution contributes only the name it is actually imported under.
    Declaring ``scikit-learn`` permits ``import sklearn``, not
    ``import scikit_learn`` -- the latter would fail at runtime, so accepting it
    here would be a false negative.

    The two sides are cased differently on purpose. **Distribution** names are
    case-insensitive (PEP 503), so they are normalized for lookup. **Import**
    names are not: ``import NumPy`` raises ``ModuleNotFoundError`` on Linux, so
    the names returned here keep the casing they are imported under and callers
    must match them exactly. Where an import name is *derived* from a
    distribution name it is the normalized form, which is the lowercase spelling
    that nearly every distribution actually uses; the exceptions are what
    ``IMPORT_MAP`` is for, and a package whose import name is capitalized needs an
    entry there just as one whose name differs entirely does.
    """
    from envs.scan_imports import IMAGE_OVERRIDES

    dist_to_import = {_normalize(dist): imp for dist, imp in IMPORT_MAP.items()}
    available = declared_dependencies(root) | locked_distributions(root)
    names = set()
    for dist in available:
        mapped = dist_to_import.get(dist)
        names.add(mapped if mapped is not None else _normalize(dist))
    # IMAGE_OVERRIDES 以导入名为键，因此这些名称也按原样使用。
    names.update(IMAGE_OVERRIDES)
    return names


def imports_with_lines(path: Path) -> list[tuple[str, int, int]]:
    # 中文说明
    # 以 ``(name, lineno, level)`` 的形式返回 ``path`` 文件中的导入名。
    #
    # 点分名称完整保留。即使 ``utils`` 存在，``from utils.missing import x`` 也会引发
    # ``ModuleNotFoundError``，因此解析时必须逐段检查整个路径。
    # 只有在对依赖进行*分类*时，才只看
    # 顶层名称。
    #
    # ``level`` 表示相对导入的深度：0 表示绝对导入，1 表示
    # ``from . import x``，2 表示 ``from .. import x``。相对导入按定义指向仓库中的
    # 文件，因此必须检查，不能跳过。
    #
    # 对于 ``from . import x``，每个导入项都要单独记录，因为 ``x`` 就是
    # 要查找的模块名。保留 ``lineno`` 是为了在错误消息中给出行号。
    """Import names in ``path`` as ``(name, lineno, level)``.

    Dotted names are kept whole. ``from utils.missing import x`` raises
    ``ModuleNotFoundError`` even though ``utils`` exists, so resolution has to
    walk the full path; only dependency *classification* uses the top-level
    component.

    ``level`` is the relative-import depth: 0 for absolute imports, 1 for
    ``from . import x``, 2 for ``from .. import x``. Relative imports name repo
    files by definition, so they are checked rather than skipped.

    ``from . import x`` contributes each imported alias, since ``x`` is the
    module name being asked for. ``lineno`` is carried for the error message.
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError):
        return []
    found: list[tuple[str, int, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((alias.name, node.lineno, 0))
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                if node.module:
                    found.append((node.module, node.lineno, node.level))
                else:
                    for alias in node.names:
                        found.append((alias.name, node.lineno, node.level))
            elif node.module:
                found.append((node.module, node.lineno, 0))
    return found


# : 这些语法字段各自存放一个被绑定的标识符。按字段而非节点类型检查，
# : 即使没有专门列举某种绑定形式，也能检测到它，
# : 例如 match 语句中的捕获、类型参数，或未来版本新增的形式。
# : ``name`` 涵盖 ``FunctionDef``/``ClassDef``/``ExceptHandler``/
# : ``MatchAs``/``MatchStar``/``TypeVar``，``arg`` 涵盖形参，``rest``
# : 涵盖 ``MatchMapping``。赋值通过 ``ast.Name`` 绑定名称，
# : 因此在检查该节点时处理。
_BINDING_FIELDS = ("name", "arg", "rest")


def _binds_the_name(node: ast.AST, name: str) -> bool:
    # 中文说明
    # 如果 ``node`` 通过标识符字段绑定 ``name``，则返回 True。
    #
    # ``global sys`` 和 ``nonlocal sys`` 都不绑定名称，它们只指明
    # 赋值会写入哪个作用域。赋值本身对应 ``ast.Name`` 的
    # 写入操作，会单独检查。过去将这种声明视为绑定，
    # 导致一个仅在函数内读取 ``sys.path`` 的文件被误拒。
    """True if ``node`` binds ``name`` through an identifier field.

    ``global sys`` and ``nonlocal sys`` are not bindings -- they only say which
    scope an assignment writes to, and the assignment itself is an ``ast.Name``
    store that is checked on its own. Treating the declaration as a binding
    rejected a file that merely reads ``sys.path`` inside a function.
    """
    return any(getattr(node, field, None) == name for field in _BINDING_FIELDS)


def _sys_is_the_module(tree: ast.Module) -> bool:
    # 中文说明
    # 如果该文件中的名称 ``sys`` 指向标准库模块，则返回 True。
    #
    # 文件必须**在模块级**直接写有 ``import sys``。嵌套在函数中的导入
    # 只在该函数内绑定名称，因此同一文件中的模块级调用
    # ``sys.path.append(...)`` 会引发 ``NameError``，根本无法修改搜索路径。
    # 此外，文件中任何位置都不得以其他方式绑定该名称。
    # 导入别名（``import config as sys``）、重新赋值、形参、``for`` 循环的目标、
    # ``case`` 中捕获的名称，任何一种都可能使 ``sys.path.append("scripts")``
    # 成为与模块搜索路径无关的调用。如果仍采信它，就会放过有问题的导入。
    # 通配符导入也会使文件不符合条件，因为这里无法确定它绑定了哪些名称。
    #
    # 检查特意以整个文件为单位，不逐个作用域判断。某次调用时哪个绑定有效，
    # 取决于作用域和执行顺序，超出了这项检查的范围。
    # 如果文件既导入 ``sys``，又在任何位置重新绑定该名称，检查程序就不采信该文件对路径的修改，
    # 这样做最坏只会产生误报。
    """True if the name ``sys`` in this file is the standard-library module.

    The file must carry a plain ``import sys`` **at module level** -- a nested
    one binds only inside its own function, so a module-level
    ``sys.path.append(...)`` beside it raises ``NameError`` and never touches the
    path -- and the name must never be bound any other way anywhere in the file.
    An alias (``import config as sys``), a reassignment, a parameter, a ``for``
    target, a ``case`` capture: any of them make ``sys.path.append("scripts")``
    an unrelated call that would otherwise approve a broken import. A wildcard
    import disqualifies the file too, since what it binds cannot be read here.

    Whole-file rather than per-scope on purpose. Which binding is live at a given
    call is a scope-and-order question, and this guard does not answer those; a
    file that both imports ``sys`` and rebinds the name anywhere simply gets no
    credit for its mutations, which costs a false positive at worst.
    """
    if not any(
        isinstance(node, ast.Import)
        and any(alias.name == "sys" and alias.asname is None for alias in node.names)
        for node in tree.body
    ):
        return False
    for node in ast.walk(tree):
        # 有两种节点在绑定字段中存放名称，却不通过该字段绑定名称。
        # `alias` 存放导入名，由下方的 Import/ImportFrom 分支检查。
        # `keyword` 存放关键字实参名，因此
        # `configure(sys=sys)` 只是传入模块，不会重新绑定它。
        if isinstance(node, ast.alias | ast.keyword):
            continue
        if isinstance(node, ast.Import):
            if any(alias.asname == "sys" for alias in node.names):
                return False
        elif isinstance(node, ast.ImportFrom):
            if any(alias.name == "*" for alias in node.names):
                return False
            if any((alias.asname or alias.name) == "sys" for alias in node.names):
                return False
        elif isinstance(node, ast.Name):
            if node.id == "sys" and isinstance(node.ctx, ast.Store | ast.Del):
                return False
        elif _binds_the_name(node, "sys"):
            return False
    return True


class _Value(NamedTuple):
    # 中文说明
    # 解析器求出的 ``sys.path`` 相关表达式的值及其运行时类型。
    #
    # 类型会影响运算能否执行：``"." / "scripts"`` 会引发 ``TypeError``，因此无法以
    # ``str`` 为起点拼接路径或逐级访问父目录。过去把所有字面量都当作 ``Path``，
    # 导致检查程序将运行时根本不会加入搜索路径的条目用作解析根目录。
    # 这两种类型都可以单独作为条目，只有在其基础上继续构造路径时才要求使用
    # ``Path``。
    """A ``sys.path``-ish expression this reader worked out, and its runtime type.

    The type is load-bearing: ``"." / "scripts"`` raises ``TypeError``, so a
    ``str`` base cannot be joined or walked. Reading every literal as a ``Path``
    granted a resolution root for an entry the running code never reaches.
    Either type is a legal entry on its own -- only building on one requires a
    ``Path``.
    """

    path: Path
    is_path: bool


def _module_level_path_names(
    tree: ast.Module, source: Path, *, calls_readable: bool
) -> dict[str, _Value]:
    # 中文说明
    # 绑定到目录且解析器能确定其目录位置的模块级名称。
    #
    # ``sys.path`` 条目通常以某个名称为起点构造，例如 ``REPO_ROOT /
    # ".github" / "scripts"``。因此，该名称指向何处，决定了条目
    # 是否位于检出的工作树中。读取赋值语句才能区分
    # ``REPO_ROOT = Path(__file__).resolve().parents[2]`` 和
    # ``EXTERNAL_ROOT = Path("/somewhere/else")``。
    #
    # 如果一个名称在文件中绑定了多次，就将其排除，不猜测它的值。
    # 插入路径时哪个绑定有效，取决于执行顺序，
    # 超出了这项检查的范围。计数涵盖所有绑定形式，
    # 而非仅限于解析器恰好能识别的赋值语句。
    # 过去只统计能解析的赋值，导致无法解析的第一次赋值没有被记录，
    # 可解析的第二次赋值于是看起来像唯一的绑定，
    # 其目录也被错误地用于实际使用第一次赋值的路径插入操作。
    #
    # ``calls_readable`` 表示 ``Path`` 和 ``str`` 是否确实指向各自名称所代表的对象
    # （:func:`_path_builtins_are_readable`）。如果不符合条件，只排除依赖它们的赋值，
    # 其余映射仍然有效，因为解析 ``SCRIPTS = "scripts"``
    # 无需用到这两个名称。
    """Module-level names bound to a directory this reader can work out.

    A ``sys.path`` entry is usually written against a name — ``REPO_ROOT /
    ".github" / "scripts"`` — so where that name points decides whether the
    entry is inside the checkout at all. Reading the assignment is what
    separates ``REPO_ROOT = Path(__file__).resolve().parents[2]`` from
    ``EXTERNAL_ROOT = Path("/somewhere/else")``.

    A name bound more than once anywhere in the file is dropped rather than
    guessed at: which binding is live at the insert is an execution-order
    question, and this guard does not answer those. That count is taken over
    every binding form, not over the assignments this reader happens to
    understand -- counting only the readable ones let an unreadable first
    assignment go unrecorded, so a readable second one looked like the single
    binding and lent its directory to an insert that ran against the first.

    ``calls_readable`` says whether ``Path`` and ``str`` mean what they are
    spelled (:func:`_path_builtins_are_readable`); it disqualifies the
    assignments built on them, not the whole map, since ``SCRIPTS = "scripts"``
    needs neither name to be read.
    """
    counts = _binding_counts(tree)
    bindings: dict[str, _Value] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name) or counts[target.id] != 1:
            continue
        resolved = _static_value(node.value, source, bindings, calls_readable=calls_readable)
        if resolved is not None:
            bindings[target.id] = resolved
    return bindings


def _path_builtins_are_readable(tree: ast.Module) -> bool:
    # 中文说明
    # 如果文件中的 ``Path`` 和 ``str`` 分别指向标准路径类和内置字符串类型，则返回 True。
    #
    # 仅凭拼写无法确定名称的含义：局部定义、导入或重新绑定的同名对象，
    # 可能使一个看似指向仓库内部的表达式在运行时指向
    # 检出的工作树以外的目录。因此，只有文件不使用别名导入 ``pathlib.Path``，
    # 且没有重新绑定这两个名称时，才分别将它们解释为 ``pathlib.Path`` 和内置类型。
    # 通配符导入也会使文件不符合条件，因为这里无法确定它绑定了哪些名称。
    # 这与 :func:`_sys_is_the_module` 的处理相同。
    #
    # 这一条件适用于解析器求值的每个 ``Path(...)`` 和 ``str(...)``，
    # 包括不经过模块级名称的调用。过去只对名称映射施加限制，导致即使文件中的
    # ``Path`` 指向其他对象，``sys.path.insert(0, Path(__file__).parent / "scripts")``
    # 依然会被采信。
    """True if ``Path`` and ``str`` in this file mean what they are spelled.

    They are spellings, not guarantees: a local, imported or rebound one can
    name a directory outside the checkout at runtime while the expression still
    reads as an in-repo path. So both are read as ``pathlib.Path`` and the
    builtin only in a file that imports the former unaliased and rebinds
    neither, and a wildcard import -- whose bindings cannot be read here --
    disqualifies the file the same way it does in :func:`_sys_is_the_module`.

    This gates every ``Path(...)`` and ``str(...)`` the reader evaluates, not
    just the ones reached through a module-level name. Gating only the name map
    left ``sys.path.insert(0, Path(__file__).parent / "scripts")`` trusted in a
    file where ``Path`` is someone else's.
    """
    counts = _binding_counts(tree)
    return not (
        counts["str"] or counts["Path"] > 1 or counts["*"] or not _imports_pathlib_path(tree)
    )


def _imports_pathlib_path(tree: ast.Module) -> bool:
    # 中文说明
    # 如果文件在模块级直接写有 ``from pathlib import Path``，则返回 True。
    #
    # 要求在模块级导入，与 :func:`_sys_is_the_module` 对
    # ``import sys`` 的要求出于同一原因：函数内的导入只在该函数的作用域内绑定名称，
    # 因此同一文件中模块级的 ``Path(__file__)`` 会引发 ``NameError``，
    # 依赖它的 ``sys.path`` 修改也就不会发生。过去采信这类文件，
    # 导致检查程序依据从未存在过的搜索路径条目放行了导入。
    #
    # 如果这样的导入嵌套在模块级 ``try`` 或 ``if`` 中，只要执行到它，绑定就会生效。
    # 检查程序仍会排除这种写法，以免判断哪个分支会执行。代价是少一个
    # 解析根目录，检查失败时会指出具体的导入。
    # 本仓库没有文件采用这种写法。
    """True if the file does a plain ``from pathlib import Path`` at module level.

    Module level for the same reason :func:`_sys_is_the_module` demands it of
    ``import sys``: an import inside a function binds only in that function's
    scope, so a module-level ``Path(__file__)`` beside it raises ``NameError``
    and the ``sys.path`` mutation it builds never happens. Reading such a file as
    trustworthy approved imports on the strength of an entry that never existed.

    A qualifying import nested in a module-level ``try`` or ``if`` does bind, and
    is refused anyway rather than deciding which branch runs. That costs a
    resolution root, which surfaces as a named failure; no file in this repo
    writes one.
    """
    return any(
        isinstance(node, ast.ImportFrom)
        and node.module == "pathlib"
        and node.level == 0
        and any(alias.name == "Path" and alias.asname is None for alias in node.names)
        for node in tree.body
    )


def _binding_counts(tree: ast.Module) -> Counter[str]:
    # 中文说明
    # 每个名称在整个文件中被绑定的次数。
    #
    # 统计覆盖整个文件和所有绑定形式，原因与 :func:`_sys_is_the_module`
    # 相同：在某个表达式处哪个绑定有效，取决于作用域和执行顺序，
    # 超出了这项检查的范围，因此名称只要绑定了两次，
    # 就不再解析。保守计数的代价是少一个解析根目录，失败时会指出具体的导入；
    # 漏计则会悄然放过有问题的导入。
    """How many times each name is bound anywhere in the file.

    Whole-file and every form, for the same reason :func:`_sys_is_the_module`
    is: deciding which binding is live at a given expression is a scope-and-order
    question this guard does not answer, so a name bound twice is simply not
    read. Counting conservatively costs a resolution root, which surfaces as a
    named failure; undercounting silently approves an import.
    """
    counts: Counter[str] = Counter()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            for alias in node.names:
                counts[alias.asname or alias.name.split(".")[0]] += 1
        elif isinstance(node, ast.alias | ast.keyword):
            continue
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store | ast.Del):
                counts[node.id] += 1
        else:
            for field in _BINDING_FIELDS:
                bound = getattr(node, field, None)
                if isinstance(bound, str):
                    counts[bound] += 1
    return counts


def _static_path(
    node: ast.AST, source: Path, names: dict[str, _Value], *, calls_readable: bool
) -> Path | None:
    # 中文说明
    # 返回 ``sys.path`` 条目指向的目录，无法解析时返回 ``None``。
    #
    # ``str`` 和 ``Path`` 都是合法条目，因此这里接受任一类型。
    # 在逐步构造表达式的过程中，由 :func:`_static_value`
    # 区分这两种类型。
    """The directory a ``sys.path`` entry names, or ``None`` if it cannot be read.

    A ``str`` and a ``Path`` are both legal entries, so either type answers here;
    :func:`_static_value` is what keeps them apart while the expression is being
    built up.
    """
    value = _static_value(node, source, names, calls_readable=calls_readable)
    return None if value is None else value.path


def _static_value(
    node: ast.AST, source: Path, names: dict[str, _Value], *, calls_readable: bool
) -> _Value | None:
    # 中文说明
    # 返回路径表达式的值，无法解析时返回 ``None``。
    #
    # 只识别这些文件实际使用的写法：``Path(...)``、
    # ``str(...)``、``.resolve()``、``.parent``、``.parents[n]``、右侧为字面量的 ``/``，
    # 以及先前在模块级绑定的名称。其他写法都返回
    # ``None``，因此该条目不能充当解析根目录。检查程序会报告找不到解析依据的导入，
    # 以免放过无法核实的导入。
    #
    # ``/``、``.parent``、``.parents[n]`` 和 ``.resolve()`` 的左侧都必须是 ``Path``。
    # 如果左侧是 ``str``，就会在导入时引发 ``TypeError`` 或 ``AttributeError``，
    # 因而不会修改搜索路径，该条目也就不能充当解析根目录。
    # 局部作用域中的 ``Path`` 导入不能提供解析根目录，原因也相同（见
    # :func:`_imports_pathlib_path`）。
    #
    # ``calls_readable`` 表示在该表达式所属的文件中，
    # ``Path`` 和 ``str`` 是否分别指向标准路径类和内置字符串类型
    # （:func:`_path_builtins_are_readable`）。条件不成立时，依赖其中任一名称的表达式
    # 都无法解析，也不能提供解析根目录，无论解析器是通过模块级名称遇到它，
    # 还是直接在路径插入调用中遇到它。
    """The value a path expression has, or ``None`` if it cannot be read.

    Only the vocabulary these files actually use is understood: ``Path(...)``,
    ``str(...)``, ``.resolve()``, ``.parent``, ``.parents[n]``, ``/`` against a
    literal, and a name bound earlier at module level. Anything else returns
    ``None``, so the entry grants no resolution root — the guard reports an
    import it cannot justify rather than approving one it cannot check.

    ``/``, ``.parent``, ``.parents[n]`` and ``.resolve()`` need a ``Path`` on the
    left. A ``str`` there is a ``TypeError`` or an ``AttributeError`` at import
    time, so the mutation never runs and the entry is not a resolution root --
    the same reason a scoped ``Path`` import grants nothing (see
    :func:`_imports_pathlib_path`).

    ``calls_readable`` says whether ``Path`` and ``str`` in the file this
    expression came from are the ones they are spelled as
    (:func:`_path_builtins_are_readable`). When they are not, an expression
    built on either is unreadable and grants nothing, whether it reaches the
    reader through a module-level name or is written into the insert directly.
    """
    recurse = partial(_static_value, source=source, names=names, calls_readable=calls_readable)

    def _base(of: ast.AST) -> Path | None:
        # 中文说明
        # 路径运算符的左操作数，必须是 ``Path``。
        """The left-hand side of a path operator, which has to be a ``Path``."""
        value = recurse(of)
        return value.path if value is not None and value.is_path else None

    if isinstance(node, ast.Constant):
        if isinstance(node.value, str) and node.value:
            return _Value(Path(node.value), is_path=False)
        return None
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        base = _base(node.left)
        if base is None or not isinstance(node.right, ast.Constant):
            return None
        segment = node.right.value
        if not (isinstance(segment, str) and segment):
            return None
        return _Value(base / segment, is_path=True)
    if isinstance(node, ast.Subscript):  # X.parents[n]
        value = node.value
        if not (isinstance(value, ast.Attribute) and value.attr == "parents"):
            return None
        base = _base(value.value)
        index = node.slice
        if base is None or not (isinstance(index, ast.Constant) and isinstance(index.value, int)):
            return None
        parents = base.parents
        return _Value(parents[index.value], is_path=True) if index.value < len(parents) else None
    if isinstance(node, ast.Attribute) and node.attr == "parent":
        base = _base(node.value)
        return _Value(base.parent, is_path=True) if base is not None else None
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "resolve" and not node.args:
            base = _base(func.value)
            return _Value(base, is_path=True) if base is not None else None
        if not (calls_readable and isinstance(func, ast.Name) and len(node.args) == 1):
            return None
        # `__file__` 指向当前文件本身，仓库内的所有基准路径都由此构造。
        if func.id == "Path":
            arg = node.args[0]
            if isinstance(arg, ast.Name) and arg.id == "__file__":
                return _Value(source, is_path=True)
            inner = recurse(arg)
            return _Value(inner.path, is_path=True) if inner is not None else None
        if func.id == "str":
            inner = recurse(node.args[0])
            return _Value(inner.path, is_path=False) if inner is not None else None
    return None


def explicit_path_inserts(path: Path, root: Path) -> list[Path]:
    # 中文说明
    # 文件自行添加到 ``sys.path`` 的目录。
    #
    # ``tests/test_notebook_sync.py`` 先执行 ``sys.path.insert(0, REPO_ROOT /
    # ".github" / "scripts")``，再导入 ``notebook_provenance``。这确实是一个
    # 解析根目录，因此检查程序会采信它，
    # 无需在允许列表中另加条目。
    #
    # 只返回仓库内部的目录。判断前先解析目录和仓库根目录两边的路径，
    # 以免 ``..`` 路径段或符号链接把路径引到检出的工作树以外。
    # 绝对路径条目仍按绝对路径解释，不以仓库为基准重新解读。
    # 最终落在仓库以外的目录不可能包含本仓库随附的模块，
    # 因此不能充当解析根目录。
    #
    # 条目指向何处要通过解析表达式来确定，不能靠其中的字面量猜测
    # （见 :func:`_static_path`）。过去只提取字面量，导致
    # ``EXTERNAL_ROOT / "scripts"`` 与 ``REPO_ROOT /
    # "scripts"`` 无法区分。这样一来，只要仓库在某个路径下提供了模块，
    # 即使代码运行时从不搜索该路径，导入也可能通过检查。遇到无法解析的表达式，
    # 解析器不会返回根目录，代价是可能产生一条注明文件和行号的误报，但不会悄然放行。
    #
    # 调用的接收对象必须是标准库的 ``sys.path``。如果匹配任意
    # ``x.path.append()``，就可能因为一个无关调用而把有问题的导入判为解析成功，
    # 漏掉这项检查本应发现的缺陷。因此既要检查属性名称的拼写，也要检查名称的绑定
    # （见 :func:`_sys_is_the_module`）。本仓库中每一处路径修改都是直接调用
    # ``sys.path.insert``，且所在文件均未给导入的 ``sys`` 起别名。
    #
    # 检查不考虑位置和作用域：文件中任何位置的修改，对该文件中的所有导入都算数。
    # 因此，即使路径插入语句位于依赖它的导入语句下方，
    # 或位于从未调用的函数中，文件也能通过检查。要静态判断这些情况，
    # 就得模拟执行顺序，确定哪条执行路径会到达哪条导入语句。这样做会排除本来合法的写法
    # （如 ``if condition: sys.path.insert(...); import
    # tool``，或在插入语句上方定义函数、将导入延迟到函数内执行），
    # 而要捕捉的错误只要一执行受影响的导入就会显现。
    """Directories the file itself puts on ``sys.path``.

    ``tests/test_notebook_sync.py`` does ``sys.path.insert(0, REPO_ROOT /
    ".github" / "scripts")`` before importing ``notebook_provenance``. That is a
    real resolution root, so the guard honors it instead of demanding an
    allowlist entry.

    Only a directory inside the repo is returned, judged after resolving both
    sides so that ``..`` segments and symlinks cannot walk out of the checkout. An
    absolute entry keeps its own semantics rather than being reinterpreted
    relative to the repo, and one that lands outside cannot hold a module this
    repo ships, so it grants nothing.

    Where the entry points is read from the expression, not guessed from the
    literals in it (see :func:`_static_path`). Taking the literals alone meant
    ``EXTERNAL_ROOT / "scripts"`` was indistinguishable from ``REPO_ROOT /
    "scripts"``, so an import could pass on the strength of a module this repo
    ships at a path the running code never searches. An expression this reader
    cannot follow yields nothing, which costs a false positive naming the file
    and line rather than a silent approval.

    The receiver has to be the standard-library ``sys.path``. Matching any
    ``x.path.append()`` would let an unrelated call turn a broken import into a
    resolved one, which is a false negative in the bug class this guard exists
    for, so both the attribute spelling and the binding of the name are checked
    (see :func:`_sys_is_the_module`). Every mutation in this repo is a plain
    ``sys.path.insert`` in a file that imports ``sys`` unaliased.

    Position and scope are not consulted: a mutation anywhere in the file counts
    for every import in it. That admits the file whose insert sits below its
    import or inside a function nobody calls. Deciding it statically means
    modeling execution order -- which path reaches which import -- and that
    rejects legitimate shapes (``if condition: sys.path.insert(...); import
    tool``, an import deferred inside a function defined above the insert) to
    catch a failure that raises as soon as the affected import runs.
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError):
        return []
    if not _sys_is_the_module(tree):
        return []
    resolved_root = root.resolve()
    calls_readable = _path_builtins_are_readable(tree)
    names = _module_level_path_names(tree, path, calls_readable=calls_readable)
    roots: list[Path] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (
            isinstance(func, ast.Attribute)
            and func.attr in {"insert", "append"}
            and isinstance(func.value, ast.Attribute)
            and func.value.attr == "path"
            and isinstance(func.value.value, ast.Name)
            and func.value.value.id == "sys"
        ):
            continue
        for arg in node.args:
            inserted = _static_path(arg, path, names, calls_readable=calls_readable)
            if inserted is None:
                continue
            # 绝对路径条目仍按绝对路径处理。将 "/scripts" 改写为
            # <repo>/scripts，会把 Python 从不搜索的目录误算在内，而
            # 仓库外的根目录不可能包含本仓库随附的模块，
            # 因此无论按哪种方式解释，这里都不能把它作为解析根目录。判断目录是否在仓库内，
            # 要以解析后的路径为准，实际使用的也是解析后的路径：
            # 仅从路径字面结构看，`<repo>/../external` 的祖先目录包括 `<repo>`，
            # 而仓库内的符号链接可以指向任何位置。
            inserted = (inserted if inserted.is_absolute() else root / inserted).resolve()
            if inserted == resolved_root or resolved_root in inserted.parents:
                roots.append(inserted)
    return roots


@lru_cache(maxsize=1)
def entry_point_dirs(root: Path) -> frozenset[Path]:
    # 中文说明
    # 实际启动笔记本的目录。
    #
    # 包含带编号笔记本脚本（``01_x.py``）的目录符合条件。
    # 这些脚本就是入口，因此实际运行时只有它们所在的目录才会成为
    # ``sys.path[0]``。如果把*每个*祖先目录都当作导入搜索目录，
    # 就会放过在运行时会失败的同级模块直接导入。
    """Directories a notebook is actually run from.

    A directory qualifies if it holds a numbered notebook script (``01_x.py``).
    Those are the entry points, so those directories -- and only those -- become
    ``sys.path[0]`` in practice. Treating *every* ancestor as importable would
    approve bare sibling imports that fail at runtime.
    """
    dirs: set[Path] = set()
    for path in root.rglob("[0-9][0-9]_*.py"):
        parts = path.relative_to(root).parts
        if any(p in SKIP_DIRS for p in parts):
            continue
        dirs.add(path.parent)
    return frozenset(dirs)


def is_entry_point(source: Path) -> bool:
    # 中文说明
    # 如果 ``source`` 是会被直接运行的文件，则返回 True。
    #
    # 以下三个特征都表示“Python 会运行这个文件，因此文件所在目录就是
    # ``sys.path[0]``”：文件是带编号的笔记本脚本（``01_x.py``）、是测试模块，
    # 或含有 ``__main__`` 入口判断。
    """True if ``source`` is something that gets run directly.

    Three signals, all meaning "python runs this file, so its directory is
    ``sys.path[0]``": a numbered notebook script (``01_x.py``), a test module,
    or a ``__main__`` guard.
    """
    name = source.name
    if (len(name) > 3 and name[:2].isdigit() and name[2] == "_") or name.startswith("test_"):
        return True
    if name == "conftest.py":
        return True
    try:
        return "__main__" in source.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False


def _resolution_roots(source: Path, root: Path) -> list[Path]:
    # 中文说明
    # 导入 ``source`` 时位于 ``sys.path`` 中的目录。
    #
    # 当发起导入的文件就是正在运行的脚本时，其所在目录为 ``sys.path[0]``。
    # 仓库根目录是项目文档指定的笔记本运行工作目录。
    # 祖先目录只有在包含可作为入口的笔记本时才算数
    # （``16_strategy_simulation/validation/adapters/`` 正是通过这种方式
    # 导入 ``validation``）。此外，还包括文件自行插入的所有目录。
    """Directories that are on ``sys.path`` when ``source`` is imported.

    The importing file's own directory is ``sys.path[0]`` when it is the script
    being run; the repo root is the working directory the project documents for
    notebook runs; an ancestor counts only if notebooks live there and can be
    the entry point (this is how ``16_strategy_simulation/validation/adapters/``
    imports ``validation``); plus whatever the file inserts itself.
    """
    entries = entry_point_dirs(root)
    bases: list[Path] = [root]
    # 只有当文件本身被直接运行时，其所在目录才是 sys.path[0]。
    # 如果模块只是被导入，其所在目录并不在搜索路径上。
    # 无条件纳入该目录，会放过那些直接按名称导入同级模块、
    # 却在运行时失败的语句。
    if source.parent in entries or is_entry_point(source):
        bases.append(source.parent)
    parent = source.parent
    while parent != root and root in parent.parents:
        parent = parent.parent
        if parent in entries:
            bases.append(parent)
    bases.extend(explicit_path_inserts(source, root))
    return bases


def _resolves_under(package: Path, parts: list[str]) -> bool:
    # 中文说明
    # 如果 ``parts`` 指向 ``package`` 下的模块或包，则返回 True。
    """True if ``parts`` names a module or package under ``package``."""
    for component in parts[:-1]:
        package = package / component
        if not package.is_dir():
            return False
    leaf = parts[-1]
    return (package / f"{leaf}.py").is_file() or (package / leaf).is_dir()


def resolves_relative(name: str, level: int, source: Path, root: Path) -> bool:
    # 中文说明
    # 如果相对导入能解析到磁盘上的模块，则返回 True。
    #
    # 从发起导入的文件所属的包向上回溯 ``level - 1`` 次，即得到解析基准。
    # 两种写法都要求存在相应模块：``from .mod import x`` 需要 ``mod.py``，
    # ``from . import x`` 需要 ``x.py``。正是第二种写法让第 21 章中的
    # 那类缺陷得以重现，要求文件确实存在就能堵住这个缺口。模块文档字符串说明了
    # 这一要求会排除哪种合法写法，以及为何可以接受这一取舍。
    """True if a relative import resolves to a module on disk.

    The anchor is the importing file's package, walked up ``level - 1`` times.
    Both forms require a module: ``from .mod import x`` needs ``mod.py``, and
    ``from . import x`` needs ``x.py``. The second is the form that let the
    Chapter 21 bug class recur, and demanding a file is what closes it -- see the
    module docstring for the legal shape this rejects and why that is accepted.
    """
    anchor = source.parent
    for _ in range(level - 1):
        anchor = anchor.parent
        if root not in anchor.parents and anchor != root:
            return False
    return _resolves_under(anchor, name.split("."))


def resolves_in_repo(name: str, source: Path, root: Path) -> bool:
    # 中文说明
    # 如果点分模块名 ``name`` 能解析到仓库中的文件，则返回 True。
    #
    # 点分路径中的每一段都必须存在：即使 ``utils`` 确实是一个包，``from utils.missing import x``
    # 也会在导入时失败，
    # 因此在这里也必须判为失败。
    #
    # 中间各段只需对应目录。本仓库中的包大多是
    # PEP 420 命名空间包。例如，``data/equities/`` 中没有
    # ``__init__.py``，却可以正常导入 ``data.equities.loader``。
    # 如果要求存在 ``__init__.py``，就会误拒 53 条可以正常执行的导入语句。
    """True if the dotted module ``name`` resolves to repo files.

    Every component of a dotted path must exist: ``from utils.missing import x``
    fails at import time even though ``utils`` is a real package, so it must
    fail here too.

    Intermediate components need only be directories. Most of this repo's
    packages are PEP 420 namespace packages -- ``data/equities/`` has no
    ``__init__.py`` yet ``data.equities.loader`` imports correctly -- so
    requiring ``__init__.py`` would reject 53 working imports.
    """
    parts = name.split(".")
    return any(_resolves_under(base, parts) for base in _resolution_roots(source, root))


def iter_source_files(root: Path):
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root).parts
        # SKIP_DIRS 会跳过整个 ``.github`` 目录，对工作流 YAML 文件来说这样做是合适的，
        # 但 ``.github/scripts/`` 不应跳过，因为该目录存放着
        # 本仓库自己的检查脚本和笔记本工具。这里的导入错误
        # 与其他位置的同类错误没有区别，当前文件也位于其中，
        # 因此将这个子目录重新纳入扫描范围。
        if parts[:2] == (".github", "scripts"):
            parts = parts[2:]
        if any(p in SKIP_DIRS for p in parts):
            continue
        yield path


def main() -> int:
    root = REPO_ROOT
    allowed = third_party_names(root)
    failures: list[tuple[Path, int, str]] = []

    for path in iter_source_files(root):
        for name, lineno, level in imports_with_lines(path):
            if level > 0:
                if not resolves_relative(name, level, path, root):
                    failures.append((path.relative_to(root), lineno, "." * level + name))
                continue
            # 按顶层名称判断导入属于第三方包还是标准库。
            # 要检查已安装发行包的子模块，就必须执行导入，
            # 而这项检查刻意不执行导入。
            # 名称必须精确匹配：导入区分大小写，因此即使发行包名的大小写可以任意书写，
            # `import NumPy` 在运行时仍会失败。
            top = name.split(".")[0]
            if top in STDLIB or top in allowed:
                continue
            if resolves_in_repo(name, path, root):
                continue
            failures.append((path.relative_to(root), lineno, name))

    if failures:
        print(f"{len(failures)} unresolvable import(s):\n", file=sys.stderr)
        for rel, lineno, name in failures:
            print(f"  {rel}:{lineno}: cannot resolve {name!r}", file=sys.stderr)
        print(
            "\nEach import above is neither stdlib, nor a file in this repo, nor a\n"
            "declared dependency. Either add the missing module, declare the\n"
            "package in pyproject.toml, or (if its import name differs from its\n"
            "distribution name) add it to IMPORT_ALIASES in this script.",
            file=sys.stderr,
        )
        return 1

    # 显示文字：检查通过：`{sum((1 for _ in iter_source_files(root)))}` 个文件中的所有导入均可解析。
    print(f"OK: every import in {sum(1 for _ in iter_source_files(root))} files resolves.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
