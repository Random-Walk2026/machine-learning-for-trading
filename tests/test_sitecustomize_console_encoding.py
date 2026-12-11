# 中文说明
# `sitecustomize` 强制标准输出使用 UTF-8，以便 Windows 读者运行脚本时能正常打印进度。
#
# Windows 控制台的解释器会使用 ANSI 代码页为 `print` 编码，默认安装通常是 `cp1252`。因此，进度信息中第一个非 ASCII 字符就会触发 `UnicodeEncodeError`，令进程退出。模拟读者安装流程时恰好遇到了这种情况：`data/futures/positioning/cot_download.py:135` 会打印一个箭头。CFTC 的七年数据已经取回并写入磁盘，下载程序却在报告这项结果时崩溃。
#
# 下面的复现方法与平台无关。设置 `PYTHONIOENCODING=cp1252` 即可在任意解释器中重现 Windows 控制台的编码环境，从而在这里验证原始故障和修复效果，无须依赖 Windows 运行器。
"""`sitecustomize` forces UTF-8 on stdout, which is what keeps Windows readers' scripts alive.

A Windows console interpreter encodes `print` through the ANSI code page - `cp1252` on a
default install - so the first non-ASCII character in a progress line raises
`UnicodeEncodeError` and takes the process down. The Reader install walk hit exactly that:
`data/futures/positioning/cot_download.py:135` prints an arrow, and the CFTC download died
reporting seven years of data it had already fetched and written.

The repro below is platform-independent: `PYTHONIOENCODING=cp1252` puts any interpreter in
the same position a Windows console puts one, so the failure and the fix are both provable
here rather than only on a Windows runner.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from tests.test_sitecustomize_data_root import load_sitecustomize

sc = load_sitecustomize()

# 使用当初真正导致运行中断的那个字符。
ARROW = "→"


class _Stream:
    # 中文说明
    # 模拟可记录重新配置入参的标准输出，其接受参数的方式与 `TextIOWrapper` 相同。
    """A stdout that records what it was reconfigured to, the way `TextIOWrapper` accepts it."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def reconfigure(self, **kwargs) -> None:
        self.calls.append(kwargs)


def _run(code: str, encoding: str) -> subprocess.CompletedProcess:
    # `-S` 会跳过 `site`，而 `sitecustomize` 正是由 `site` 导入的。省略 `-S` 时，当前检出版本自带的钩子会先运行，在 Windows 上应用修复。这样，原本用来复现故障的测试会因根本没有触及故障而通过——除正在修复的平台外，其余平台均显示通过。（译注：原文先说测试因绕过故障而“通过”，随后又说正在修复的平台是例外。两处对通过状态的表述不一致；明确的是，提前应用修复会妨碍在 Windows 上复现原始故障。）测试继承现有环境，因为 Windows 启动解释器需要 `SystemRoot`。
    env = {**os.environ, "PYTHONIOENCODING": encoding}
    # 显式指定解码方式。仅设置 `text=True` 会按**父进程**的区域编码解码；在 Windows 上，这恰好是测试所针对的 cp1252。第二个子进程刻意用 UTF-8 输出的箭头就会被读成乱码，使断言在本要修复的平台上失败。
    return subprocess.run(
        [sys.executable, "-S", "-c", code],
        capture_output=True,
        encoding="utf-8",
        env=env,
        check=False,
    )


def test_an_ansi_code_page_kills_a_script_on_the_first_non_ascii_character():
    # 中文说明
    # 先验证缺陷本身确实存在，否则下方的修复就缺少可检验的依据。
    """The defect itself. Without this the fix below is a change with nothing behind it."""
    result = _run(f"print('rows {ARROW} out.parquet')", encoding="cp1252")
    assert result.returncode != 0
    assert "UnicodeEncodeError" in result.stderr


def test_reconfiguring_to_utf8_is_what_lets_the_same_script_finish():
    result = _run(
        f"import sys; sys.stdout.reconfigure(encoding='utf-8'); print('rows {ARROW} out.parquet')",
        encoding="cp1252",
    )
    assert result.returncode == 0
    assert ARROW in result.stdout


def test_the_hook_reconfigures_both_streams_on_windows(monkeypatch):
    out, err = _Stream(), _Stream()
    monkeypatch.setattr(sc.sys, "platform", "win32")
    monkeypatch.setattr(sc.sys, "stdout", out)
    monkeypatch.setattr(sc.sys, "stderr", err)

    sc._force_utf8_console()

    for stream in (out, err):
        assert stream.calls == [{"encoding": "utf-8", "errors": "backslashreplace"}]


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_the_hook_leaves_posix_streams_alone(monkeypatch, platform):
    # 中文说明
    # POSIX 环境本来就提供 UTF-8。用户将输出通过管道写入文件时已经选择了编码，无须在该平台上重新配置重定向后的输出流。
    """Posix already gives UTF-8, and reconfiguring a redirected stream there would be a
    change nobody asked for - a reader piping output to a file chose that encoding."""
    out, err = _Stream(), _Stream()
    monkeypatch.setattr(sc.sys, "platform", platform)
    monkeypatch.setattr(sc.sys, "stdout", out)
    monkeypatch.setattr(sc.sys, "stderr", err)

    sc._force_utf8_console()

    assert out.calls == []
    assert err.calls == []


def test_a_stream_that_cannot_be_reconfigured_is_not_an_error(monkeypatch):
    # 中文说明
    # 在 papermill 或 pytest 捕获输出时，标准输出不是 `TextIOWrapper`，也没有 `reconfigure` 方法。这个钩子会在解释器启动时运行，必须确保它不会抛出异常。
    """Under papermill and under pytest's capture, stdout is not a `TextIOWrapper` and has
    no `reconfigure`. The hook runs at interpreter startup, so it must never raise."""

    class _NoReconfigure:
        pass

    monkeypatch.setattr(sc.sys, "platform", "win32")
    monkeypatch.setattr(sc.sys, "stdout", _NoReconfigure())
    monkeypatch.setattr(sc.sys, "stderr", _NoReconfigure())

    sc._force_utf8_console()
