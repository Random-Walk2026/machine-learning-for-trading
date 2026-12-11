# 中文说明
# 在笔记本内核中运行异步演示的辅助函数。
"""Helpers for running async demos inside notebook kernels."""

from __future__ import annotations

import asyncio
import warnings
from collections.abc import Awaitable

import nest_asyncio


def run_async[T](awaitable: Awaitable[T]) -> T:
    # 中文说明
    # 在脚本与笔记本内核中运行一个可等待对象。
    """Run an awaitable in both scripts and notebook kernels."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(awaitable)

    # nest_asyncio.apply 会访问一个在 3.14 中弃用的 asyncio 接口。警告过滤器放在这里，因为调用时必须生效；在某个笔记本单元中临时安装，无法一直延续到真正调用此函数的单元。只过滤这一条消息。
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=DeprecationWarning,
            message=r".*get_event_loop_policy.*",
        )
        nest_asyncio.apply(loop)
    return loop.run_until_complete(awaitable)
