# 中文说明
# 检查能否从仓库根目录导入各章的辅助模块。
#
# 章节目录以数字开头（如 ``25_live_trading``），因此它们不是
# Python 包。只有当章节目录位于 ``sys.path`` 中时，才能导入其中的辅助模块
# （如 ``async_utils``）。``sitecustomize.py``
# （在 pyproject 中声明为顶层 Python 模块）会在解释器启动时设置这些路径。
# 本测试验证这一约定：从仓库根目录启动全新的解释器时，即使没有预先
# 向搜索路径注入任何章节目录，直接执行 ``import async_utils``
# 也必须成功。
#
# 如果测试失败，很可能是 ``sitecustomize.py`` 或其 ``[tool.setuptools] py-modules``
# 声明已被删除，或者需要重新安装该包
# （``uv pip install -e .``），又或者虚拟环境基于 Debian/Ubuntu 的系统解释器创建，
# 该解释器自带的 ``/usr/lib/pythonX.Y/sitecustomize.py`` 遮蔽了
# 本仓库的同名文件。为避免最后一种情况，``pyproject.toml`` 固定使用
# ``python-preference = "only-managed"``。``tests/test_data_root_anchor.py`` 检验同一钩子的
# 另一部分功能。
"""Guard: per-chapter helper modules import from the repo root.

Chapter directories are number-prefixed (``25_live_trading``), so they are not
Python packages and their helper modules (``async_utils`` etc.) are only
importable when the chapter directory is on ``sys.path``. ``sitecustomize.py``
(declared as a top-level py-module in pyproject) arranges that at interpreter
startup. This test pins that contract: a bare ``import async_utils`` must
succeed in a fresh interpreter started from the repo root, with no chapter
directory injected onto the path.

If this fails, ``sitecustomize.py`` or its ``[tool.setuptools] py-modules``
declaration was likely removed, the package needs reinstalling
(``uv pip install -e .``), or the venv was built on a Debian/Ubuntu system
interpreter whose own ``/usr/lib/pythonX.Y/sitecustomize.py`` shadows this
repo's. ``pyproject.toml`` pins ``python-preference = "only-managed"`` against
that last case; ``tests/test_data_root_anchor.py`` covers the other half of the
same hook.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
_CHAPTER_DIR = re.compile(r"/\d\d_[^/]+/?$")


def test_chapter_helper_imports_from_repo_root() -> None:
    # 继承实际环境（以便在 Docker CI 中保留 PYTHONPATH=/app），
    # 但移除所有预先注入的章节目录，确保测试真正检验的是 sitecustomize 钩子，
    # 而不会借用测试框架添加的路径。
    env = dict(os.environ)
    if pp := env.get("PYTHONPATH"):
        kept = [p for p in pp.split(os.pathsep) if not _CHAPTER_DIR.search(p)]
        env["PYTHONPATH"] = os.pathsep.join(kept)

    # 选取以数字开头的章节目录中有代表性的同级辅助模块。
    code = "import async_utils, limit_orderbook; print('ok')"
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, (
        "Bare chapter-helper import failed from the repo root — the "
        "sitecustomize path hook is not active.\n"
        f"stdout: {result.stdout}\nstderr: {result.stderr}"
    )
