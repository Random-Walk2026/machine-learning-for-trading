# 中文说明
# ``utils/downloading.py`` 中共享下载基础功能的单元测试。
#
# 这些测试运行快、结果确定且无需联网。它们验证每个 ``data/**/download.py`` 脚本
# 在解析路径和确定输出位置时所依赖的*约定*。
# #361 这类缺陷就出在这一层：
#
# - 下载器必须将文件写入*所选的*数据根目录（``--data-path`` /
#   ``ML4T_DATA_PATH``），绝不能盲目写入 ``<repo>/data``（目标目录只读 /
#   写错目录的问题）；
# - ``--config`` / ``--data-path`` 中的 ``~`` 必须展开（Copilot 审查时发现的问题）；
# - ``atomic_write_parquet`` 必须写出完整文件，且不得留下 ``.tmp`` 文件。
"""Unit tests for the shared download plumbing in ``utils/downloading.py``.

These are fast, deterministic, and network-free. They pin the *contracts* that
every ``data/**/download.py`` script relies on for path resolution and output
placement — the layer where the #361-class bugs lived:

- a downloader must write under the *selected* data root (``--data-path`` /
  ``ML4T_DATA_PATH``), never blindly under ``<repo>/data`` (the read-only /
  wrong-dir bug);
- ``~`` in a ``--config`` / ``--data-path`` must expand (the Copilot review bug);
- ``atomic_write_parquet`` must land a complete file and leave no ``.tmp`` behind.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from utils.downloading import (
    atomic_write_parquet,
    create_base_parser,
    flatten_group_values,
    load_section,
    resolve_data_dir,
    resolve_storage_path,
)

# ---------------------------------------------------------------------------
# resolve_data_dir——优先级 + 路径展开
# ---------------------------------------------------------------------------


def test_resolve_data_dir_cli_arg_wins_over_env(tmp_path, monkeypatch):
    # 中文说明
    # 显式指定的 ``--data-path`` 必须优先于 ``ML4T_DATA_PATH``。
    #
    # 这项约定确保下载器将文件写到读者指定的位置，
    # #361 中的只读挂载问题正是通过这一机制修复的。
    """An explicit ``--data-path`` must win over ``ML4T_DATA_PATH``.

    This is the contract that keeps a downloader writing where the reader
    asked — the mechanism behind the #361 read-only-mount fix.
    """
    cli = tmp_path / "cli_root"
    monkeypatch.setenv("ML4T_DATA_PATH", str(tmp_path / "env_root"))
    resolved = resolve_data_dir(cli)
    assert resolved == cli.resolve()


def test_resolve_data_dir_expands_user(monkeypatch, tmp_path):
    # 中文说明
    # 命令行路径开头的 ``~`` 会展开，而不会按字面处理。
    """A ``~``-prefixed CLI path is expanded, not taken literally."""
    monkeypatch.setenv("HOME", str(tmp_path))
    resolved = resolve_data_dir(Path("~/some_data"))
    assert resolved == (tmp_path / "some_data").resolve()
    assert "~" not in str(resolved)


# ---------------------------------------------------------------------------
# resolve_storage_path——导致 ETF 数据写错目录的具体机制
# ---------------------------------------------------------------------------


def test_resolve_storage_path_relative_joins_data_root(tmp_path):
    # 中文说明
    # 如果配置的是相对路径，就将其拼接到所选数据根目录之下。
    """A relative configured path is joined under the selected data root."""
    root = tmp_path / "data_root"
    resolved = resolve_storage_path(root, "etfs/market", "etfs")
    assert resolved == root / "etfs/market"


def test_resolve_storage_path_absolute_is_preserved(tmp_path):
    # 中文说明
    # 如果配置的是绝对路径，就原样保留（不更换根目录）。
    """An absolute configured path is preserved (not re-rooted)."""
    absolute = tmp_path / "elsewhere" / "etfs"
    resolved = resolve_storage_path(tmp_path / "data_root", str(absolute), "etfs")
    assert resolved == absolute


def test_resolve_storage_path_falls_back_when_unconfigured(tmp_path):
    # 中文说明
    # 未配置路径时，在数据根目录下使用后备路径。
    """With no configured path, the fallback is used under the data root."""
    root = tmp_path / "data_root"
    assert resolve_storage_path(root, None, "etfs") == root / "etfs"


def test_resolve_storage_path_expands_user(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    resolved = resolve_storage_path(tmp_path / "data_root", "~/abs_etfs", "etfs")
    assert resolved == (tmp_path / "abs_etfs")


# ---------------------------------------------------------------------------
# load_section——ETF、加密货币和外汇下载器使用的 YAML 配置节读取函数
# ---------------------------------------------------------------------------


def test_load_section_reads_named_section(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("etfs:\n  storage_path: etfs/market\n  start: '2010-01-01'\n")
    section = load_section(cfg, "etfs")
    assert section == {"storage_path": "etfs/market", "start": "2010-01-01"}


def test_load_section_missing_section_returns_empty(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("etfs:\n  storage_path: etfs/market\n")
    assert load_section(cfg, "nonexistent") == {}


def test_load_section_expands_user(tmp_path, monkeypatch):
    # 中文说明
    # ``load_section`` 必须能展开 ``~``，以便 ``--config ~/foo.yaml`` 正常工作。
    """``load_section`` must honour ``~`` so ``--config ~/foo.yaml`` works."""
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("etfs:\n  storage_path: etfs/market\n")
    section = load_section("~/config.yaml", "etfs")
    assert section == {"storage_path": "etfs/market"}


# ---------------------------------------------------------------------------
# flatten_group_values——将分组的证券代码或货币对合并为一维列表
# ---------------------------------------------------------------------------


def test_flatten_group_values_dedups_and_preserves_order():
    groups = {
        "large_cap": {"symbols": ["SPY", "QQQ", "SPY"]},
        "bonds": {"symbols": ["TLT", "QQQ"]},
        "not_a_dict": ["ignored"],
    }
    assert flatten_group_values(groups, "symbols") == ["SPY", "QQQ", "TLT"]


def test_flatten_group_values_empty():
    assert flatten_group_values({}, "symbols") == []


# ---------------------------------------------------------------------------
# atomic_write_parquet——写出完整文件，不留临时文件
# ---------------------------------------------------------------------------


def test_atomic_write_parquet_writes_and_roundtrips(tmp_path):
    df = pl.DataFrame({"symbol": ["AAA", "BBB"], "timestamp": [1, 2]})
    out = tmp_path / "nested" / "dir" / "data.parquet"
    atomic_write_parquet(df, out)

    assert out.exists()  # 已创建各级父目录
    assert pl.read_parquet(out).equals(df)
    # 没有残留的临时文件
    assert not (out.parent / f".{out.name}.tmp").exists()
    assert list(out.parent.glob(".*.tmp")) == []


# ---------------------------------------------------------------------------
# create_base_parser——下载脚本的标准命令行选项
# ---------------------------------------------------------------------------


def test_create_base_parser_has_standard_flags(tmp_path):
    parser = create_base_parser("test")
    args = parser.parse_args(["--data-path", str(tmp_path), "--dry-run", "--force", "--verbose"])
    assert args.data_path == tmp_path
    assert args.dry_run is True
    assert args.force is True
    assert args.verbose is True


def test_create_base_parser_defaults(tmp_path):
    parser = create_base_parser("test")
    args = parser.parse_args([])
    assert args.data_path is None
    assert args.dry_run is False
    assert args.force is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
