# 中文说明
# 合成测试数据生成器必须写入指定的位置，读者应当能够预见脚本会做什么。
#
# 之所以同时检查这两点，源于 2026-09-11 的一次事故。当时所有生成函数都从模块级 ``TEST_DATA_ROOT`` 读取输出根目录，所以脚本只能覆写 ``~/ml4t/test-data/data``。又因为缺少参数解析器，用户输入 ``--help`` 想了解它的用途时，这个参数被忽略，程序直接执行了 ``main()``。四个测试数据文件被更小的合成文件覆盖，其中 ``futures/market/individual/ES/data.parquet`` 原本与生产数据逐字节相同，覆写后从 19,361 行变成 345 行。
#
# 这些文件受 Git 跟踪，后来从版本库恢复了。但恢复文件并不能消除导致误覆写的原因，这组测试确保修复后的行为得以保持。
"""The synthetic generator must write where it is told, and must not surprise a reader.

Both halves exist because of one incident on 2026-09-11. Every generator function took
its output root from the module-level ``TEST_DATA_ROOT``, so the only thing the script
could do was overwrite ``~/ml4t/test-data/data``; and there was no argument parser, so
``--help`` - typed to find out what the script did - was ignored and ``main()`` ran. It
replaced four fixture files with smaller synthetic ones, including a
``futures/market/individual/ES/data.parquet`` that is byte-identical to production:
19,361 rows became 345.

The files were tracked and were restored from git. What could not be restored by git is
the reason it was possible, which is what these tests hold in place.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))

import generate_test_microstructure as generator  # noqa: E402


def test_generate_all_writes_under_the_root_it_is_given(tmp_path):
    # 中文说明
    # 检查使用户可以先查看脚本用途的行为约定。
    """The contract that makes the script inspectable at all."""
    written = generator.generate_all(tmp_path, quiet=True)

    assert written, "generated nothing"
    for path in written:
        assert path.is_relative_to(tmp_path), f"{path} escaped the requested root"


def test_generate_all_leaves_the_live_fixture_alone(tmp_path):
    # 中文说明
    # 验证没有写入不应触及的目录。即使脚本同时写入了实际使用的根目录，上一个测试也能通过。
    """The no-hit half: the test above passes even if the live root is written too."""
    live = generator.TEST_DATA_ROOT
    before = (
        {p: p.stat().st_mtime_ns for p in live.rglob("*") if p.is_file()} if live.is_dir() else {}
    )

    generator.generate_all(tmp_path, quiet=True)

    after = (
        {p: p.stat().st_mtime_ns for p in live.rglob("*") if p.is_file()} if live.is_dir() else {}
    )
    assert after == before, "writing to a scratch root touched the live fixture"


def test_generate_all_reseeds_so_two_calls_agree(tmp_path):
    # 中文说明
    # 若不重新设置随机种子，模块级生成器会将上一次调用结束时的随机状态带入下一次调用。
    #
    # 如果同一进程内第二次调用 `Dataset.build` 就会生成与第一次不同的字节，就无法拿结果和基准核对，而可核对正是声明这个构建过程的目的。
    """Without the reseed one module-level generator carries its position across calls.

    A `Dataset.build` that produced different bytes on its second call in a process
    could not be checked against anything, which is the whole point of declaring it.
    """
    first = {
        p.relative_to(tmp_path / "a"): p.read_bytes()
        for p in generator.generate_all(tmp_path / "a", quiet=True)
    }
    second = {
        p.relative_to(tmp_path / "b"): p.read_bytes()
        for p in generator.generate_all(tmp_path / "b", quiet=True)
    }

    assert first.keys() == second.keys()
    assert first == second, "a second call in the same process produced different bytes"


def test_an_unrecognized_flag_is_an_error_rather_than_a_write():
    # 中文说明
    # 过去输入 `--help` 会直接运行脚本并毁掉四个文件。现在由 Argparse 解析参数，避免重演这一行为。
    """`--help` ran the script and destroyed four files. Argparse is what stops that."""
    with pytest.raises(SystemExit) as excinfo:
        generator.main(["--nonsense"])
    assert excinfo.value.code != 0
