# 中文说明
# 第 25 章笔记本异步执行测试。
"""Tests for chapter 25 asynchronous notebook execution."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import threading
from pathlib import Path

CHAPTER_DIR = Path(__file__).parents[1] / "25_live_trading"
sys.path.insert(0, str(CHAPTER_DIR))

from async_utils import run_async  # noqa: E402


def test_run_async_without_running_loop() -> None:
    async def identify_loop() -> tuple[int, bool]:
        return threading.get_ident(), asyncio.get_running_loop().is_running()

    thread_id, loop_running = run_async(identify_loop())

    assert thread_id == threading.get_ident()
    assert loop_running is True


# 嵌套事件循环测试的主体，在新的解释器中运行。不能在当前解释器中运行的原因见
# `test_run_async_completes_inside_a_running_loop`。
_NESTED_LOOP_DRIVER = """
import asyncio, sys
sys.path.insert(0, {chapter_dir!r})
from async_utils import run_async


async def outer():
    assert asyncio.get_running_loop().is_running()

    async def inner():
        await asyncio.sleep(0)
        return "inner-done"

    depth = 0

    async def counted():
        nonlocal depth
        depth += 1
        return depth

    return run_async(counted()), run_async(inner())


depth, value = asyncio.run(outer())
print("DEPTH:", depth)
print("VALUE:", value)
"""


def test_run_async_completes_inside_a_running_loop() -> None:
    # 中文说明
    # 这个辅助函数专门处理笔记本内核已经在运行事件循环的情况。
    #
    # 此时直接调用 ``asyncio.run`` 会抛出异常。``run_async`` 保证
    # 可等待对象仍能执行完毕，并返回其结果，但不限定使用哪个
    # 线程或事件循环。本章提供的 nest_asyncio 实现与每次调用
    # 单独使用一个线程的实现在这一点上有所不同。
    #
    # 这个测试在子进程中运行，有其必要性。只有这条执行路径会调用
    # ``nest_asyncio.apply``，而它会给整个解释器打补丁，影响范围超出了传入的
    # 事件循环。在 Python 3.14 上实测，``asyncio.run`` 被替换为
    # ``nest_asyncio._patch_asyncio.<locals>.run``，``asyncio.Task`` 则从
    # ``_asyncio.Task`` 换成了纯 Python 实现的 ``asyncio.tasks.Task``。这两项改动
    # 都不会撤销，所以同一进程中的后续测试全都会继承这些改动。此后，任何通过 asyncio
    # 驱动内核的程序都会因 ``RuntimeError:
    # Timeout should be used inside a task`` 而终止。用 papermill 执行只有一个单元格的
    # 笔记本即可复现：它在干净的解释器中能正常执行，在已经运行过此测试的解释器中
    # 则会抛出上述异常。
    #
    # 如果让这些改动影响后续测试，任何在本地运行 ``pytest tests/`` 的人
    # 都会遇到问题。这个文件排在所有执行笔记本的测试之前，
    # 会导致这些测试全部失败。CI 一直没有发现这个问题，因为 ``test_case_studies.py`` 和
    # ``test_chapter_notebooks.py`` 都已从 ``test-unit`` 中隔离出来，
    # 各自在独立的作业中运行。
    #
    # 新的解释器不会继承打过补丁的 asyncio，而两种运行方式验证的行为相同：
    # 可等待对象执行完毕，并返回其结果。如果将来把这段测试移回当前进程执行，
    # ``test_the_module_leaves_asyncio_unpatched``
    # 就会失败。
    """The case the helper exists for: a notebook kernel already runs a loop.

    Plain ``asyncio.run`` raises there. What ``run_async`` promises is that the
    awaitable still runs to completion and its value comes back - not which
    thread or loop it used, which differs between the nest_asyncio form the
    chapter ships and the thread-per-call form.

    Driven in a subprocess, and that is not tidiness. This is the one path that
    reaches ``nest_asyncio.apply``, which patches the interpreter rather than the
    loop it is handed: measured on Python 3.14, ``asyncio.run`` is replaced by
    ``nest_asyncio._patch_asyncio.<locals>.run`` and ``asyncio.Task`` is swapped
    from ``_asyncio.Task`` to the pure-Python ``asyncio.tasks.Task``. Nothing
    reverses either, so every later test in the same process inherits them, and
    anything driving a kernel through asyncio then dies with ``RuntimeError:
    Timeout should be used inside a task``. Reproduced against papermill on a
    one-cell notebook: it executes in a clean interpreter and raises that in one
    where this test has already run.

    The cost of letting it leak is paid by whoever runs ``pytest tests/``
    locally, where this file sorts before every notebook-executing test and
    takes all of them down. CI never saw it because ``test_case_studies.py`` and
    ``test_chapter_notebooks.py`` are quarantined out of ``test-unit`` and run
    alone in their own jobs.

    A fresh interpreter has no patched asyncio to inherit, and what is under test
    - that the awaitable completes and its value comes back - is the same either
    way. ``test_the_module_leaves_asyncio_unpatched`` is what fails if this is
    ever put back in-process.
    """
    completed = subprocess.run(
        [sys.executable, "-c", _NESTED_LOOP_DRIVER.format(chapter_dir=str(CHAPTER_DIR))],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "DEPTH: 1" in completed.stdout, completed.stdout + completed.stderr
    assert "VALUE: inner-done" in completed.stdout, completed.stdout + completed.stderr


def test_run_async_propagates_the_exception_the_awaitable_raises() -> None:
    class Boom(Exception):
        pass

    async def explode() -> None:
        raise Boom("from inside the awaitable")

    try:
        run_async(explode())
    except Boom as exc:
        assert str(exc) == "from inside the awaitable"
    else:  # pragma: no cover - the helper must not swallow it
        raise AssertionError("run_async swallowed the awaitable's exception")


def test_the_module_leaves_asyncio_unpatched() -> None:
    # 中文说明
    # 本文件中的任何代码都不得给解释器的 asyncio 打上会影响后续测试的补丁。
    #
    # 这项测试排在最后，因此能观察到前面各项测试留下的状态。它是
    # ``test_run_async_completes_inside_a_running_loop`` 中子进程运行方式的阴性对照：
    # 如果改在当前进程中运行那段测试主体，
    # 这项测试就会失败，并指出哪些对象被替换了。
    #
    # 这两个名称正是 ``nest_asyncio`` 实际重新绑定的名称。``asyncio.run``
    # 变成了 ``nest_asyncio`` 中的一个闭包，``asyncio.Task`` 则从
    # C 加速实现换成了纯 Python 类。后一项改动会导致
    # ``asyncio.timeout`` 在 papermill 中抛出异常，因为它检查的是当前运行的任务
    # 是否属于那个 C 类型。
    """Nothing in this file may patch the interpreter's asyncio for the rest of the run.

    This sorts last so it observes whatever the tests above left behind. It is the
    negative control on the subprocess in
    ``test_run_async_completes_inside_a_running_loop``: run that body in-process
    and this reds, naming what was replaced.

    The two names are the ones ``nest_asyncio`` actually rebinds. ``asyncio.run``
    becomes a closure in ``nest_asyncio``, and ``asyncio.Task`` is swapped from the
    C accelerator to the pure-Python class - the second is what makes
    ``asyncio.timeout`` raise inside papermill, because it tests the running task
    against the C type.
    """
    assert asyncio.run.__module__ == "asyncio.runners", (
        f"asyncio.run is {asyncio.run.__module__}.{asyncio.run.__qualname__}, not "
        "asyncio.runners.run - something in this file applied nest_asyncio in-process "
        "and every notebook-executing test after it will fail"
    )
    assert asyncio.Task.__module__ == "_asyncio", (
        f"asyncio.Task is {asyncio.Task.__module__}.{asyncio.Task.__name__}, not the C "
        "_asyncio.Task - nest_asyncio replaced it in-process, and asyncio.timeout will "
        "then raise 'Timeout should be used inside a task' under papermill"
    )
