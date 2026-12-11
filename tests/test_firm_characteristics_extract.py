# 中文说明
# 公司特征数据压缩包处理逻辑的单元测试。
#
# ``extract_zip`` 会去掉 Chen-Pelger-Zhu 发布的压缩包的外层目录。这些压缩包将
# 全部内容放在单个顶层 ``data/`` 或 ``datasets/`` 目录下，
# 在 macOS 上打包时还会附带 ``__MACOSX`` 资源分支和 ``.DS_Store`` 文件。
# 如果解压逻辑与这一结构不匹配，``.npz`` 文件就会在没有提示的情况下落入错误的目录层级，
# 随后被 ``verify_files`` 报告为“缺失”。这正是公司特征数据端到端修复中
# 解决的问题。这些测试使用人工构造的 zip 文件来确保去除外层目录的规则保持不变，
# 无需下载大小为 ~1.5 GB 的真实数据集。
"""Unit tests for the firm-characteristics archive handling.

``extract_zip`` flattens the published Chen-Pelger-Zhu archives, which wrap
their contents in a single top-level ``data/`` or ``datasets/`` directory and
(when zipped on macOS) ship ``__MACOSX`` resource forks + ``.DS_Store`` files.
A mismatch here silently lands the ``.npz`` files at the wrong depth, which
``verify_files`` then reports as "missing", exactly the bug fixed in the
firm-char end-to-end repair. These synthetic-zip tests lock the flatten rule
without pulling the real ~1.5 GB dataset.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from data.equities.firm_characteristics.download import (
    EXPECTED_FILES,
    _parquet_has_persistent_symbols,
    convert_to_parquet,
    extract_zip,
)


def _make_zip(zip_path: Path, entries: dict[str, bytes]) -> None:
    with zipfile.ZipFile(zip_path, "w") as zf:
        for arcname, content in entries.items():
            zf.writestr(arcname, content)


def test_extract_zip_strips_datasets_wrapper(tmp_path):
    # 中文说明
    # 去掉外层 ``datasets/`` 目录，使其中的内容直接解压到目标目录下。
    """A ``datasets/`` wrapper is stripped so files land directly under the dir."""
    zip_path = tmp_path / "datasets.zip"
    _make_zip(
        zip_path,
        {
            "datasets/RetChar.csv": b"Date,RET\n20000101,0.01\n",
            "datasets/char/Char_train.npz": b"fake-npz",
            "datasets/macro/macro_test.npz": b"fake-npz",
        },
    )
    extract_dir = tmp_path / "out"
    extract_dir.mkdir()

    assert extract_zip(zip_path, extract_dir) is True
    assert (extract_dir / "RetChar.csv").exists()
    assert (extract_dir / "char" / "Char_train.npz").exists()
    assert (extract_dir / "macro" / "macro_test.npz").exists()
    # 绝不能保留外层目录本身
    assert not (extract_dir / "datasets").exists()


def test_extract_zip_strips_data_wrapper(tmp_path):
    # 中文说明
    # 另一种外层目录 ``data/`` 也按同样的方式去除。
    """The alternate ``data/`` wrapper is stripped identically."""
    zip_path = tmp_path / "data.zip"
    _make_zip(zip_path, {"data/char/Char_valid.npz": b"x"})
    extract_dir = tmp_path / "out"
    extract_dir.mkdir()

    assert extract_zip(zip_path, extract_dir) is True
    assert (extract_dir / "char" / "Char_valid.npz").exists()
    assert not (extract_dir / "data").exists()


def test_extract_zip_skips_macos_cruft(tmp_path):
    # 中文说明
    # 解压时丢弃 ``__MACOSX`` 资源分支和 ``.DS_Store`` 文件。
    """``__MACOSX`` resource forks and ``.DS_Store`` files are dropped."""
    zip_path = tmp_path / "datasets.zip"
    _make_zip(
        zip_path,
        {
            "datasets/RetChar.csv": b"data",
            "datasets/.DS_Store": b"junk",
            "__MACOSX/datasets/._RetChar.csv": b"resource-fork",
        },
    )
    extract_dir = tmp_path / "out"
    extract_dir.mkdir()

    assert extract_zip(zip_path, extract_dir) is True
    assert (extract_dir / "RetChar.csv").exists()
    assert not (extract_dir / ".DS_Store").exists()
    assert not (extract_dir / "__MACOSX").exists()
    # 资源分支文件不能以任何名称混入解压结果
    assert not any(p.name == "._RetChar.csv" for p in extract_dir.rglob("*"))


def test_extract_zip_cleans_temp_dir(tmp_path):
    # 中文说明
    # 解压完成后删除中间使用的临时目录 ``_temp_extract``。
    """The intermediate ``_temp_extract`` scratch dir is removed."""
    zip_path = tmp_path / "datasets.zip"
    _make_zip(zip_path, {"datasets/RetChar.csv": b"data"})
    extract_dir = tmp_path / "out"
    extract_dir.mkdir()

    extract_zip(zip_path, extract_dir)
    assert not (extract_dir / "_temp_extract").exists()


def test_extract_zip_returns_false_on_bad_archive(tmp_path):
    # 中文说明
    # 压缩包损坏时，解压过程会妥善处理失败（返回 False，不抛出异常）。
    """A corrupt archive fails gracefully (returns False, no raise)."""
    bad = tmp_path / "broken.zip"
    bad.write_bytes(b"not a real zip")
    extract_dir = tmp_path / "out"
    extract_dir.mkdir()
    assert extract_zip(bad, extract_dir) is False


def test_expected_files_manifest_is_sane():
    # 中文说明
    # 发布的数据集共含 11 个文件，分布在 RetChar/Macro/char/macro/RF 中。
    """The published dataset ships 11 files across RetChar/Macro/char/macro/RF."""
    assert len(EXPECTED_FILES) == 11
    assert "RetChar.csv" in EXPECTED_FILES
    assert all(size > 0 for size in EXPECTED_FILES.values())
    # 按数据集划分的三类文件各含一组训练、验证和测试文件
    for prefix in ("char/", "macro/", "RF/"):
        assert sum(1 for k in EXPECTED_FILES if k.startswith(prefix)) == 3


def _write_characteristic_npz(
    path: Path,
    dates: list[int],
    returns: list[list[float]],
) -> None:
    # 中文说明
    # 写入供转换器测试使用的最小张量，保留 CPZ 单个数据划分的实际结构。
    """Write the smallest faithful CPZ split tensor used by converter tests."""
    ret = np.asarray(returns, dtype=np.float64)
    data = np.stack([ret, ret * 10], axis=2)
    np.savez(
        path,
        date=np.asarray(dates),
        variable=np.asarray(["ret", "feature"]),
        data=data,
    )


def test_convert_to_parquet_recovers_persistent_anonymous_symbols(tmp_path, monkeypatch):
    # 中文说明
    # 公司由张量中公司轴上的固定索引标识，而非由逐月变化的行号标识。
    """The fixed tensor axis, not a shifting monthly row number, identifies firms."""
    source = tmp_path / "equities" / "firm_characteristics" / "dl_asset_pricing" / "char"
    source.mkdir(parents=True)
    _write_characteristic_npz(
        source / "Char_train.npz",
        [19670131, 19670228],
        [[0.01, -99.99, 0.03], [-99.99, 0.02, 0.04]],
    )
    _write_characteristic_npz(
        source / "Char_valid.npz",
        [19870130],
        [[0.05, -99.99]],
    )
    _write_characteristic_npz(
        source / "Char_test.npz",
        [19920131, 19920228],
        [[0.06, -99.99, 0.08], [-99.99, 0.07, 0.09]],
    )

    assert convert_to_parquet(tmp_path) is True

    output = tmp_path / "equities" / "firm_characteristics"
    all_df = pl.read_parquet(output / "firm_characteristics_all.parquet")
    assert all_df.columns == ["symbol", "timestamp", "ret", "feature", "split"]
    assert all_df["timestamp"].dtype == pl.Date
    assert all_df["symbol"].dtype == pl.UInt32
    assert all_df.group_by("split").len().sort("split").to_dicts() == [
        {"split": "test", "len": 4},
        {"split": "train", "len": 4},
        {"split": "valid", "len": 1},
    ]

    test_df = pl.read_parquet(output / "firm_characteristics_test.parquet")
    # 公司轴上索引为 2 的公司在两个月中都保留下来，但压紧后的行位置发生了变化。
    persistent = test_df.filter(pl.col("ret").is_in([0.08, 0.09]))
    assert persistent["symbol"].n_unique() == 1
    # 各数据划分的公司轴索引刻意使用独立的命名空间，因为压缩包没有提供
    # 训练、验证和测试张量之间的映射关系。
    symbols_by_split = all_df.group_by("split").agg(pl.col("symbol").min()).sort("split")
    assert symbols_by_split["symbol"].to_list() == [2_000_000, 0, 1_000_000]

    from data.equities import loader

    monkeypatch.setattr(loader, "ML4T_DATA_PATH", tmp_path)
    valid_df = loader.load_firm_characteristics(split="valid")
    assert valid_df.shape == (1, 5)
    assert valid_df["split"].unique().to_list() == ["valid"]


def test_existing_parquet_without_recovered_identity_is_stale(tmp_path):
    stale = tmp_path / "stale.parquet"
    pl.DataFrame({"date": ["1992-01-31"], "ret": [0.01]}).write_parquet(stale)
    assert _parquet_has_persistent_symbols(stale) is False

    current = tmp_path / "current.parquet"
    pl.DataFrame(
        {
            "symbol": [2_000_000],
            "timestamp": ["1992-01-31"],
            "ret": [0.01],
            "split": ["test"],
        }
    ).write_parquet(current)
    assert _parquet_has_persistent_symbols(current) is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
