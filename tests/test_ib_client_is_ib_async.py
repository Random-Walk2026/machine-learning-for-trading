# 中文说明
# Interactive Brokers 客户端使用 ib_async，同一环境中不得再安装 ib_insync。
#
# 两个发行包都会将顶层 ``eventkit`` 包安装到同一个 ``site-packages/eventkit/`` 路径。ib_async 附带的副本移除了模块级语句 ``main_event_loop = get_event_loop()``，而 ``ib_insync`` 所依赖的独立 ``eventkit`` 包仍会在导入时执行它。在 Python 3.14 上，如果没有正在运行的事件循环，``asyncio.get_event_loop()`` 就会抛出异常。最后解包的发行包会覆盖前一个，因此在同时安装两者的环境中，最终用到哪个副本全凭运气。
#
# 已发布的 ``ml4t/ml4t:latest`` 镜像恰好用到了会报错的副本。构建时使用了 ``--extra live``，拉取了 ``ib_insync``，导致 ``import ml4t.live`` 失败，进而导致第 25 章的所有笔记本以及入门文档要求执行的安装检查命令 ``docker compose run --rm ml4t python scripts/verify_installation.py`` 全部失败，报错为 ``RuntimeError: There is no current event loop in thread 'MainThread'``。本地使用 ``uv sync`` 安装时没有启用任何可选依赖组，得到的是 ib_async 的副本，检查顺利通过，因此这个问题直到镜像发布时都没有被发现。
#
# 本仓库没有任何代码导入 ``ib_insync``。笔记本和 ``ml4t-live`` 使用的是其仍在维护的继任者 ``ib_async``。
"""The Interactive Brokers client is ib_async, and ib_insync must not be installed beside it.

Both distributions install a top-level ``eventkit`` package to the same
``site-packages/eventkit/`` path. ib_async ships a copy with the module-level
``main_event_loop = get_event_loop()`` removed; the standalone ``eventkit`` that
``ib_insync`` depends on still runs it at import time, and on Python 3.14
``asyncio.get_event_loop()`` raises when no loop is running. Whichever
distribution unpacks last wins, so an environment holding both is a coin flip.

The published ``ml4t/ml4t:latest`` image lost that flip. It builds with
``--extra live``, which pulled ``ib_insync``, so ``import ml4t.live`` - and
therefore every Ch25 notebook, and the documented onboarding gate
``docker compose run --rm ml4t python scripts/verify_installation.py`` - failed
with ``RuntimeError: There is no current event loop in thread 'MainThread'``.
The local ``uv sync`` path installs no extras, got ib_async's copy, and passed,
which is why the break reached a published image unnoticed.

Nothing in this repository imports ``ib_insync``; the notebooks and ``ml4t-live``
use ``ib_async``, its maintained successor.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_ib_async_imports():
    # 中文说明
    # 读者看到的故障：导入 IB 客户端时，模块级代码抛出异常。
    """The failure a reader sees: importing the IB client raises at module scope."""
    pytest.importorskip("ib_async", reason="live extra not installed")

    import ib_async

    assert hasattr(ib_async, "IB")


def test_live_extra_declares_ib_async_not_ib_insync():
    live = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"][
        "optional-dependencies"
    ]["live"]
    names = [spec.split(">")[0].split("=")[0].split("[")[0].strip().lower() for spec in live]

    assert "ib_insync" not in names and "ib-insync" not in names, (
        f"the live extra must not depend on ib_insync; found {live}"
    )
    assert "ib_async" in names or "ib-async" in names, (
        f"the live extra must depend on ib_async; found {live}"
    )


def test_lock_resolves_neither_ib_insync_nor_standalone_eventkit():
    # 中文说明
    # 这是测试中的静态检查部分。如果重新引入这些依赖，检查就会在引入它们的 PR 中失败，无需等到下次构建镜像时才报错。
    """Static half, so a reintroduction fails its own PR rather than the next image build."""
    lock = (REPO_ROOT / "uv.lock").read_text()

    for package in ("ib-insync", "eventkit"):
        assert f'name = "{package}"' not in lock, (
            f"uv.lock resolves {package}, which overwrites ib_async's eventkit and breaks "
            "`import ib_async` on Python 3.14 (see this module's docstring)"
        )
