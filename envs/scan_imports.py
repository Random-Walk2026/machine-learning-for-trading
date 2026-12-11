#!/usr/bin/env python3
# 中文说明
# 基于抽象语法树（AST）的导入扫描器，用于 ML4T 一书的代码库。
#
# 遍历源码树中的每个 ``.py`` 文件，提取导入的第三方顶层模块名，
# 并按 Docker 镜像（ml4t / py312 /
# benchmark / rapids）分类。扫描结果是
# ``test_all_imports.py`` 和 ``tests/test_import_coverage.py`` 检查依赖变化的依据。
# 如果新章节引入了某个依赖，而读者构建的镜像中没有安装它，
# 扫描器就会将其标出。
#
# 扫描器会自动识别项目自身的模块（仓库目录树中，任何 ``.py`` 文件去掉扩展名后的名称，以及任何包含 ``__init__.py`` 的包目录名，
# 都视为本地模块名并予以排除）。
# 标准库模块通过 ``sys.stdlib_module_names`` 过滤。
#
# 用法
# -----
#
# 作为库使用::
#
#     from envs.scan_imports import scan_repo, classify, IMAGE_OVERRIDES
#
#     external = scan_repo()                 # 第三方导入模块名的集合，类型为 set[str]
#     groups = classify(external)            # {image_id: set[str]}
#
# 作为命令行工具使用（在 Docker 容器内或本机运行）::
#
#     python envs/scan_imports.py                    # 测试 ml4t 镜像
#     python envs/scan_imports.py --image py312      # 仅测试 py312 的包
#     python envs/scan_imports.py --list             # 仅列出包，不执行导入
#     python envs/scan_imports.py --verbose          # 显示所有成功导入的包
#
# 退出码：所有预期导入均成功时为 0，否则为 1。
"""AST-based import scanner for the ML4T book codebase.

Walks every ``.py`` file in the source tree, extracts the third-party
top-level imports, and classifies them by Docker image (ml4t / py312 /
benchmark / rapids). The scanner is the source of truth that
``test_all_imports.py`` and ``tests/test_import_coverage.py`` use to
detect drift — if a new chapter pulls in a dependency that isn't installed
in the image a reader built, the scanner will flag it.

First-party modules are auto-detected (any ``.py`` stem or ``__init__.py``
package directory in the repo tree is treated as local and excluded).
Stdlib modules are filtered via ``sys.stdlib_module_names``.

Usage
-----

As a library::

    from envs.scan_imports import scan_repo, classify, IMAGE_OVERRIDES

    external = scan_repo()                 # set[str] of 3rd-party import names
    groups = classify(external)            # {image_id: set[str]}

As a CLI (inside a Docker container or locally)::

    python envs/scan_imports.py                    # test ml4t image
    python envs/scan_imports.py --image py312      # only py312 packages
    python envs/scan_imports.py --list             # list, don't import
    python envs/scan_imports.py --verbose          # show all successes

Exit code: 0 if every expected import succeeded, 1 otherwise.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import importlib
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# 整目录跳过（虚拟环境、缓存、归档、.git）
SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".venv",
        ".git",
        "__pycache__",
        "_archive",
        ".agents",
        ".claude",
        ".ruff_cache",
        ".pytest_cache",
        ".github",
        "build",
        "dist",
    }
)

# Python 标准库——使用 3.10+ 的 API 自动过滤
STDLIB: frozenset[str] = frozenset(sys.stdlib_module_names)

# 为默认 ml4t 镜像未包含的包指定其所属的 Docker 镜像。
# 此处未列出的包默认归入 ``ml4t``。
#
# 添加新镜像或依赖时，请扩充此字典。覆盖测试
# （tests/test_import_coverage.py）要求扫描器发现的每个模块
# 要么能在当前镜像中导入，要么已归入其他类别。
IMAGE_OVERRIDES: dict[str, str] = {
    # py312（Python 3.12 镜像——用于没有 3.14 版 wheel 分发包的库）
    "signatory": "py312",
    "gensim": "py312",
    # benchmark（第 2 章/第 3 章存储层比较所用的数据库客户端）
    "arcticdb": "benchmark",
    "clickhouse_connect": "benchmark",
    "duckdb": "benchmark",
    "influxdb_client": "benchmark",
    "psycopg2": "benchmark",
    "pykx": "benchmark",
    "questdb": "benchmark",
    "tables": "benchmark",
    # optional——读者可以跳过的券商或行情数据 SDK
    "databento": "optional",
    "voyageai": "optional",
}

VALID_IMAGES: tuple[str, ...] = ("ml4t", "py312", "benchmark", "rapids", "optional")


def _first_party_names(root: Path) -> set[str]:
    # 中文说明
    # 扫描目录树，自动识别项目自身的模块名。
    #
    # 如果 ``root`` 下存在 ``{name}.py`` 文件，或存在路径为 ``{name}/__init__.py`` 的包初始化文件，
    # 则相应名称属于项目自身的模块（扫描时遵循 SKIP_DIRS）。
    """Auto-detect first-party module names by scanning the tree.

    A name is first-party if any ``{name}.py`` file or ``{name}/__init__.py``
    package directory lives inside ``root`` (honoring SKIP_DIRS).
    """
    names: set[str] = set()
    for path in root.rglob("*.py"):
        parts = path.relative_to(root).parts
        # 即使依赖扫描跳过了仓库脚本所在的目录，
        # 这些脚本仍属于项目自身的模块。测试会先将 .github/scripts 添加到 sys.path，
        # 再导入这些模块。
        if any(p in SKIP_DIRS - {".github"} for p in parts):
            continue
        names.add(path.stem)
        if (path.parent / "__init__.py").exists():
            p = path.parent
            while (p / "__init__.py").exists() and p != root:
                names.add(p.name)
                p = p.parent
    return names


def extract_imports_from_file(path: Path) -> set[str]:
    # 中文说明
    # 通过 AST 从 ``.py`` 文件中提取所有绝对导入的顶层模块名。
    #
    # 遍历整棵语法树，包括函数、``try`` 块
    # 和 ``TYPE_CHECKING`` 条件判断内的导入。这些导入同样代表实际依赖，
    # 目标环境必须能够解析它们。
    #
    # 忽略相对导入（``from . import X``），
    # 因为它们指向项目自身的代码。
    """Extract every absolute top-level import name from a ``.py`` file via AST.

    Walks the whole tree (including imports inside functions, ``try`` blocks,
    and ``TYPE_CHECKING`` guards) — those still represent real dependencies
    that need to resolve in the target environment.

    Relative imports (``from . import X``) are ignored: they point at
    first-party code.
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError):
        return set()
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.level == 0:
                names.add(node.module.split(".")[0])
    return names


def scan_repo(root: Path | None = None) -> set[str]:
    # 中文说明
    # 返回仓库代码中导入的外部（第三方）顶层模块名集合。
    #
    # 外部模块既不属于 Python 标准库，也不属于本仓库自身的代码。
    # 仓库自身的模块通过文件目录树自动识别。
    """Return the set of external (third-party) top-level imports used in the repo.

    External means: not in the Python standard library, not first-party
    code from this repo. First-party is auto-detected from the file tree.
    """
    root = root or REPO_ROOT
    first_party = _first_party_names(root)
    imports: set[str] = set()
    for path in root.rglob("*.py"):
        parts = path.relative_to(root).parts
        if any(p in SKIP_DIRS for p in parts):
            continue
        imports.update(extract_imports_from_file(path))
    return {n for n in imports if n not in STDLIB and n not in first_party}


def classify(imports: set[str]) -> dict[str, set[str]]:
    # 中文说明
    # 使用 ``IMAGE_OVERRIDES`` 将 ``imports`` 按 Docker 镜像分组。
    #
    # 返回以镜像 ID 为键的字典，并预先为每个已知镜像建立条目，
    # 以便下游代码可以直接使用所有这些键。
    """Partition ``imports`` by Docker image using ``IMAGE_OVERRIDES``.

    Returns a dict keyed by image id, with every known image pre-populated
    so downstream code can rely on all keys being present.
    """
    groups: dict[str, set[str]] = {image: set() for image in VALID_IMAGES}
    for imp in imports:
        groups[IMAGE_OVERRIDES.get(imp, "ml4t")].add(imp)
    return groups


def try_import(module_name: str) -> tuple[bool, str]:
    # 中文说明
    # 尝试执行 ``importlib.import_module(module_name)``。
    #
    # 遇到 FileNotFoundError / NotADirectoryError 时视为导入成功。
    # 包本身能正常导入，但为它配置的数据目录在本地不存在时，就会出现这些异常，
    # 这不属于环境配置故障。
    """Attempt ``importlib.import_module(module_name)``.

    Treats FileNotFoundError / NotADirectoryError as success — those happen
    when a package imports OK but its configured data directory doesn't
    exist locally, which is not an environment setup failure.
    """
    loop: asyncio.AbstractEventLoop | None = None
    try:
        if module_name == "ib_async":
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        importlib.import_module(module_name)
        return True, ""
    except (FileNotFoundError, NotADirectoryError):
        return True, ""
    except ImportError as e:
        return False, f"ImportError: {e}"
    except Exception as e:  # noqa: BLE001 — report anything that broke the import
        return False, f"{type(e).__name__}: {e}"
    finally:
        if loop is not None:
            loop.close()
            asyncio.set_event_loop(None)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Scan and verify ML4T book imports by Docker image"
    )
    parser.add_argument(
        "--image",
        default=os.environ.get("ML4T_IMAGE", "ml4t"),
        choices=VALID_IMAGES,
        help="Which image's expected imports to verify (default: $ML4T_IMAGE or 'ml4t')",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Print the scanned imports for the selected image and exit (no import test)",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Print successful imports too")
    args = parser.parse_args()

    external = scan_repo()
    groups = classify(external)
    expected = sorted(groups[args.image])

    # 显示文字：ML4T 导入扫描器——镜像：`{args.image}`
    print(f"ML4T import scanner — image: {args.image}")
    # 显示文字：扫描整个仓库，共发现 `{len(external)}` 项外部导入
    print(f"  scanned {len(external)} external imports across the repo")
    # 显示文字：其中 `{len(expected)}` 项归入 `{args.image!r}` 镜像
    print(f"  {len(expected)} classified for the {args.image!r} image")

    if args.list:
        for pkg in expected:
            print(f"  {pkg}")
        return 0

    failures: list[tuple[str, str]] = []
    successes: list[str] = []
    for pkg in expected:
        ok, err = try_import(pkg)
        if ok:
            successes.append(pkg)
        else:
            failures.append((pkg, err))

    if args.verbose:
        print("\nSuccess:")
        for pkg in successes:
            print(f"  ok   {pkg}")

    if failures:
        # 显示文字：导入失败的模块：
        print("\nFailed imports:")
        for pkg, err in failures:
            print(f"  FAIL {pkg}: {err[:120]}")
        # 显示文字：失败 `{len(failures)}` 项，共有 `{len(expected)}` 项预期导入
        print(f"\n{len(failures)} failure(s) out of {len(expected)} expected imports")
        return 1

    # 显示文字：全部 `{len(expected)}` 项导入均已在 `{args.image!r}` 镜像中成功完成。
    print(f"\nAll {len(expected)} imports succeeded in the {args.image!r} image.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
