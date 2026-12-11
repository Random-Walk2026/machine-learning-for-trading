#!/usr/bin/env python3
# 中文说明
# 下载 Chen-Pelger-Zhu (2020) 用于资产定价研究的数据集。
#
# 该数据集包含 ~1.2M 条股票月度观测记录，每条记录包含 46 项公司特征
# 和月收益率。发布的训练、验证和测试张量均保留了匿名公司轴，
# 在各自的数据块内，同一轴位置始终对应同一家公司。
#
# 来源：https://github.com/jasonzy121/Deep_Learning_Asset_Pricing
# 论文：《资产定价中的深度学习》（Deep Learning in Asset Pricing）(Chen, Pelger, Zhu, 2020)
#
# 用法：
#     python scripts/download_academic.py           # 下载所有文件
#     python scripts/download_academic.py --check   # 校验已有文件
#     python scripts/download_academic.py --force   # 强制重新下载
#
# 数据结构：
#     academic/dl_asset_pricing/
#     ├── RetChar.csv           # 1.1GB - 股票收益率 + 46 项公司特征
#     ├── Macro.csv             # 1.8MB - 178 项宏观经济指标
#     ├── char/                 # 预先划分的公司特征 NumPy 数组
#     │   ├── Char_train.npz    # 1967-1986
#     │   ├── Char_valid.npz    # 1987-1991
#     │   └── Char_test.npz     # 1992-2016
#     ├── macro/                # 预先划分的宏观指标 NumPy 数组
#     │   ├── macro_train.npz
#     │   ├── macro_valid.npz
#     │   └── macro_test.npz
#     └── RF/                   # 供随机森林使用的预处理特征
#         ├── RF_train_normalized_task_1.npz
#         ├── RF_valid_normalized_task_1.npz
#         └── RF_test_normalized_task_1.npz
#
# 注意：原始数据托管在 Google Drive 上，可通过 GitHub 仓库访问。
#       此脚本从 GitHub 发布版本下载数据，或提供手动下载说明。
"""
Download Chen-Pelger-Zhu (2020) academic asset pricing dataset.

This dataset contains ~1.2M stock-month observations with 46 firm characteristics
and monthly returns. The released tensors retain persistent anonymous firm axes
within each published train, validation, and test block.

Source: https://github.com/jasonzy121/Deep_Learning_Asset_Pricing
Paper: "Deep Learning in Asset Pricing" (Chen, Pelger, Zhu, 2020)

Usage:
    python scripts/download_academic.py           # Download all files
    python scripts/download_academic.py --check   # Verify existing files
    python scripts/download_academic.py --force   # Force re-download

Data structure:
    academic/dl_asset_pricing/
    ├── RetChar.csv           # 1.1GB - Stock returns + 46 characteristics
    ├── Macro.csv             # 1.8MB - 178 macroeconomic indicators
    ├── char/                 # Pre-split characteristic numpy arrays
    │   ├── Char_train.npz    # 1967-1986
    │   ├── Char_valid.npz    # 1987-1991
    │   └── Char_test.npz     # 1992-2016
    ├── macro/                # Pre-split macro numpy arrays
    │   ├── macro_train.npz
    │   ├── macro_valid.npz
    │   └── macro_test.npz
    └── RF/                   # Pre-processed features for random forest
        ├── RF_train_normalized_task_1.npz
        ├── RF_valid_normalized_task_1.npz
        └── RF_test_normalized_task_1.npz

Note: The original data is hosted on Google Drive via the GitHub repo.
      This script downloads from the GitHub release or provides manual instructions.
"""

import argparse
import os
import sys
import zipfile
from pathlib import Path

from ml4t.data.storage.data_profile import (
    generate_profile,
    get_profile_path,
    save_profile,
)

from utils.downloading import resolve_data_dir

# 预期文件及其大致大小（用于校验）
EXPECTED_FILES = {
    "RetChar.csv": 1_152_695_892,  # ~1.1GB
    "Macro.csv": 1_816_127,  # ~1.8MB
    "char/Char_train.npz": 332_629_190,
    "char/Char_valid.npz": 75_511_430,
    "char/Char_test.npz": 805_509_830,
    "macro/macro_train.npz": 359_850,
    "macro/macro_valid.npz": 98_490,
    "macro/macro_test.npz": 446_970,
    "RF/RF_train_normalized_task_1.npz": 332_629_190,
    "RF/RF_valid_normalized_task_1.npz": 75_511_430,
    "RF/RF_test_normalized_task_1.npz": 805_509_830,
}

# 数据来源仓库
GITHUB_REPO = "https://github.com/jasonzy121/Deep_Learning_Asset_Pricing"

# 包含所有数据文件的 Google Drive 文件夹
GDRIVE_FOLDER_URL = "https://drive.google.com/drive/folders/1TrYzMUA_xLID5-gXOy_as8sH2ahLwz-l"

# Google Drive 文件 ID（来自原始仓库）
# 注意：如果作者更新数据，这些 ID 可能会变化
GDRIVE_FILES = {
    "data.zip": "1nYHpJ2lNm-qDX5iq18-HaL1H6z7lPGVi",  # 主数据压缩包
}

# 补充研究数据文件（来自其他来源）
ADDITIONAL_FILES = {
    "SDF-Time-Series.xlsx": {
        "url": "https://www.dropbox.com/scl/fi/6wgeg4ztoi5vu680x01eq/SDF-Time-Series.xlsx?rlkey=ehy8zaz2fh6tyq43hpf64gczh&e=1&dl=1",
        "size": 240_633,  # ~241KB
        "description": "SDF time series data (Pelger) - used for Ch14 latent factor validation",
    },
}


def download_additional_files(data_dir: Path) -> None:
    # 中文说明
    # 通过直链下载补充研究数据文件。
    """Download additional academic data files from direct URLs."""
    import requests

    for filename, info in ADDITIONAL_FILES.items():
        output_path = data_dir / filename
        if output_path.exists():
            # 显示文字：[OK] `{filename}` 已存在
            print(f"  [OK] {filename} already exists")
            continue

        print(f"  Downloading {filename} ({info['description']})...")
        try:
            resp = requests.get(info["url"], stream=True, allow_redirects=True, timeout=60)
            resp.raise_for_status()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "wb") as f:
                for chunk in resp.iter_content(8192):
                    f.write(chunk)
            # 显示文字：[OK] `{filename}`（`{output_path.stat().st_size:,}` 字节）
            print(f"  [OK] {filename} ({output_path.stat().st_size:,} bytes)")
        except Exception as e:
            print(f"  [FAIL] {filename}: {e}")


def download_from_gdrive(file_id: str, output_path: Path) -> bool:
    # 中文说明
    # 使用 gdown 从 Google Drive 下载文件。
    """Download a file from Google Drive using gdown."""
    try:
        import gdown
    except ImportError:
        # 显示文字：错误：未安装 gdown。请运行：pip install gdown
        print("ERROR: gdown not installed. Run: pip install gdown")
        return False

    url = f"https://drive.google.com/uc?id={file_id}"
    # 显示文字：正在从 Google Drive 下载：`{file_id}`
    print(f"Downloading from Google Drive: {file_id}")
    print(f"  -> {output_path}")

    try:
        gdown.download(url, str(output_path), quiet=False)
        return output_path.exists()
    except Exception as e:
        # 显示文字：错误：下载失败：`{e}`
        print(f"ERROR: Download failed: {e}")
        return False


def extract_zip(zip_path: Path, extract_dir: Path) -> bool:
    # 中文说明
    # 解压 zip 文件并展平其嵌套目录结构。
    """Extract and flatten nested zip structure."""
    print(f"Extracting: {zip_path}")

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            # 列出压缩包内容
            members = zf.namelist()
            # 显示文字：压缩包中包含 `{len(members)}` 个文件
            print(f"  Archive contains {len(members)} files")

            # 先解压到临时目录
            temp_dir = extract_dir / "_temp_extract"
            temp_dir.mkdir(parents=True, exist_ok=True)
            zf.extractall(temp_dir)

            # 展平嵌套目录结构。发布的压缩包将所有内容放在
            # 同一个顶层目录下（例如 datasets/char/...
            # 或 data/char/...），而这里需要将 char/... 直接放在 extract_dir 下。
            for root, _dirs, files in os.walk(temp_dir):
                root_path = Path(root)
                rel_root = root_path.relative_to(temp_dir)
                parts = rel_root.parts

                # 跳过压缩包中多余的 macOS 文件（__MACOSX/... 下的资源分支）
                if parts and parts[0] == "__MACOSX":
                    continue

                # 去掉多余的顶层目录
                if parts and parts[0] in ("data", "datasets"):
                    rel_root = Path(*parts[1:]) if len(parts) > 1 else Path(".")

                for file in files:
                    if file == ".DS_Store":
                        continue
                    src = root_path / file
                    if rel_root == Path("."):
                        dst = extract_dir / file
                    else:
                        dst = extract_dir / rel_root / file
                    dst.parent.mkdir(parents=True, exist_ok=True)

                    if not dst.exists():
                        src.rename(dst)
                        print(f"  Extracted: {dst.name}")

            # 清理临时目录
            import shutil

            shutil.rmtree(temp_dir, ignore_errors=True)

        return True

    except Exception as e:
        # 显示文字：错误：解压失败：`{e}`
        print(f"ERROR: Extraction failed: {e}")
        return False


def verify_files(data_dir: Path) -> tuple[list[str], list[str]]:
    # 中文说明
    # 检查预期文件是否存在，以及文件大小是否正确。
    """Verify expected files exist and have correct sizes."""
    found = []
    missing = []

    for filename, expected_size in EXPECTED_FILES.items():
        filepath = data_dir / filename
        if filepath.exists():
            actual_size = filepath.stat().st_size
            # 文件大小允许有 1% 的误差
            if abs(actual_size - expected_size) / expected_size < 0.01:
                found.append(filename)
            else:
                # 显示文字：警告：`{filename}` 的大小不符：实际为 `{actual_size}`，预期为 `{expected_size}`
                print(f"  WARNING: {filename} size mismatch: {actual_size} vs {expected_size}")
                found.append(filename)  # 仍计入已找到的文件
        else:
            missing.append(filename)

    return found, missing


def _parquet_has_persistent_symbols(path: Path) -> bool:
    # 中文说明
    # 返回现有 Parquet 文件是否符合保留公司标识的数据模式。
    """Return whether an existing parquet satisfies the identity-preserving schema."""
    if not path.exists():
        return False
    import polars as pl

    try:
        names = set(pl.scan_parquet(path).collect_schema().names())
    except Exception:
        return False
    return {"symbol", "timestamp", "split"}.issubset(names)


def print_manual_instructions(data_dir: Path) -> None:
    # 中文说明
    # 打印手动下载说明。
    """Print manual download instructions."""
    print("\n" + "=" * 70)
    print("MANUAL DOWNLOAD INSTRUCTIONS")
    print("=" * 70)
    print(f"\nSource: {GITHUB_REPO}")
    print(f"Direct: {GDRIVE_FOLDER_URL}")
    # 显示文字：1. 打开上方的 Google Drive 文件夹链接
    print("\n1. Open the Google Drive folder link above")
    # 显示文字：2. 下载所有文件（datasets.zip ~367MB、RetChar.csv ~1.1GB、Macro.csv、sample_checkpoints.zip）
    print(
        "2. Download all files (datasets.zip ~367MB, RetChar.csv ~1.1GB, Macro.csv, sample_checkpoints.zip)"
    )
    # 显示文字：3. 解压 zip 文件
    print("3. Extract zip files")
    # 显示文字：4. 将文件放入以下目录：
    print("4. Place files in:", data_dir)
    # 显示文字：解压后的预期目录结构：
    print("\nExpected structure after extraction:")
    print(f"  {data_dir}/")
    # 显示文字：├── RetChar.csv         # 主要公司特征 + 收益率
    print("  ├── RetChar.csv         # Main characteristics + returns")
    # 显示文字：├── Macro.csv           # 宏观经济指标
    print("  ├── Macro.csv           # Macroeconomic indicators")
    # 显示文字：├── char/               # 预先划分的 NumPy 数组
    print("  ├── char/               # Pre-split numpy arrays")
    # 显示文字：├── macro/              # 预先划分的宏观指标数组
    print("  ├── macro/              # Pre-split macro arrays")
    # 显示文字：└── RF/                 # 随机森林使用的特征
    print("  └── RF/                 # Random forest features")
    # 显示文字：5. 加上 --check 再次运行此脚本以校验文件
    print("\n5. Run this script again with --check to verify")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Download Chen-Pelger-Zhu (2020) academic asset pricing dataset"
    )
    parser.add_argument("--check", action="store_true", help="Verify existing files only")
    parser.add_argument("--force", action="store_true", help="Force re-download")
    parser.add_argument("--convert", action="store_true", help="Convert CSV to parquet format")
    parser.add_argument(
        "--data-path",
        type=Path,
        help="Override data directory (default: $ML4T_DATA_PATH or repo/data)",
    )
    args = parser.parse_args()

    # 处理 --convert 选项
    if args.convert:
        data_dir = resolve_data_dir(args.data_path)
        if convert_to_parquet(data_dir):
            return 0
        return 1

    # 确定数据目录
    data_dir = resolve_data_dir(args.data_path)

    academic_dir = data_dir / "equities" / "firm_characteristics" / "dl_asset_pricing"

    print("=" * 70)
    print("CHEN-PELGER-ZHU (2020) ACADEMIC DATASET")
    print("=" * 70)
    # 显示文字：目标目录：`{academic_dir}`
    print(f"Target directory: {academic_dir}")
    print()

    # 检查已有文件
    found, missing = verify_files(academic_dir)

    # 显示文字：已找到的文件数：`{len(found)}`/`{len(EXPECTED_FILES)}`
    print(f"Files found: {len(found)}/{len(EXPECTED_FILES)}")
    if found:
        for f in found:
            print(f"  [OK] {f}")
    if missing:
        # 显示文字：缺少的文件数：`{len(missing)}`
        print(f"\nFiles missing: {len(missing)}")
        for f in missing:
            print(f"  [FAIL] {f}")

    # 如果只需检查，则退出
    if args.check:
        if not missing:
            # 显示文字：[OK] 所有文件均已找到并通过校验！
            print("\n[OK] All files present and verified!")
            return 0
        else:
            # 显示文字：[FAIL] 缺少 `{len(missing)}` 个文件
            print(f"\n[FAIL] Missing {len(missing)} files")
            return 1

    # 如果所有源文件都已存在，且未要求强制重新下载，则跳过下载，但仍需确保
    # Parquet 输出文件存在（仅在缺失时转换，因为读取 CSV 的数据量为 ~1.1 GB）。
    if not missing and not args.force:
        # 显示文字：[OK] 所有源文件均已下载！
        print("\n[OK] All source files already downloaded!")
        # 显示文字：使用 --force 重新下载
        print("  Use --force to re-download")
        all_parquet = (
            data_dir / "equities" / "firm_characteristics" / "firm_characteristics_all.parquet"
        )
        if _parquet_has_persistent_symbols(all_parquet):
            return 0
        if all_parquet.exists():
            # 显示文字：现有 Parquet 文件生成时尚未支持恢复持久的公司标识，正在重新生成。
            print("  Existing parquet predates persistent-symbol recovery; regenerating.")
        return 0 if convert_to_parquet(data_dir) else 1

    # 尝试自动下载
    # 显示文字：正在尝试自动下载...
    print("\nAttempting automatic download...")
    academic_dir.mkdir(parents=True, exist_ok=True)

    try:
        import gdown
    except ImportError:
        # 显示文字：gdown 不可用，无法自动下载
        print("gdown not available for automatic download")
        print_manual_instructions(academic_dir)
        return 1

    # 方法 1：下载整个文件夹（比使用单个文件的 ID 下载更可靠）
    # 显示文字：正在从 Google Drive 文件夹下载：`{GDRIVE_FOLDER_URL}`
    print(f"Downloading from Google Drive folder: {GDRIVE_FOLDER_URL}")
    # 显示文字：4 个文件共 ~1.5 GB（RetChar.csv 为 ~1.1 GB），下方显示每个文件的下载进度。
    print("  ~1.5 GB across 4 files (RetChar.csv ~1.1 GB); per-file progress below.")
    try:
        # 注意：不要传入 remaining_ok 关键字参数。gdown 6.x 已移除此参数，传入它
        # 会引发 TypeError，导致原本可以正常完成的文件夹下载在没有提示的情况下中止。
        gdown.download_folder(GDRIVE_FOLDER_URL, output=str(academic_dir), quiet=False)
    except Exception as e:
        # 显示文字：文件夹下载失败：`{e}`
        print(f"Folder download failed: {e}")

    # 如果 datasets.zip 存在，则将其解压
    datasets_zip = academic_dir / "datasets.zip"
    if datasets_zip.exists():
        if extract_zip(datasets_zip, academic_dir):
            datasets_zip.unlink(missing_ok=True)

    # 如果 sample_checkpoints.zip 存在，则将其解压
    checkpoints_zip = academic_dir / "sample_checkpoints.zip"
    if checkpoints_zip.exists():
        if extract_zip(checkpoints_zip, academic_dir):
            checkpoints_zip.unlink(missing_ok=True)

    # 下载补充文件（SDF 时间序列等）
    # 显示文字：正在下载补充研究数据文件...
    print("\nDownloading additional academic data files...")
    download_additional_files(academic_dir)

    # 先校验文件，再执行转换：RetChar.csv -> 按数据集划分的 Parquet 文件
    found, missing = verify_files(academic_dir)
    if not missing:
        # 显示文字：[OK] 下载和解压均已完成！
        print("\n[OK] Download and extraction complete!")
        return 0 if convert_to_parquet(data_dir) else 1

    # 方法 2：改用单文件下载
    # 显示文字：文件夹下载不完整，正在尝试单文件下载...
    print("\nFolder download incomplete, trying single-file download...")
    zip_path = academic_dir / "data.zip"
    if download_from_gdrive(GDRIVE_FILES["data.zip"], zip_path) and extract_zip(
        zip_path, academic_dir
    ):
        found, missing = verify_files(academic_dir)
        if not missing:
            print("\n[OK] Download and extraction complete!")
            zip_path.unlink(missing_ok=True)
            return 0 if convert_to_parquet(data_dir) else 1

    # 显示文字：警告：尝试下载后仍缺少 `{len(missing)}` 个文件
    print(f"\nWARNING: {len(missing)} files still missing after download attempts")
    print_manual_instructions(academic_dir)
    return 1


def _characteristic_frame(npz_path: Path, split: str, symbol_offset: int):
    # 中文说明
    # 展平一个已发布的张量，同时保留其匿名公司轴。
    """Flatten one published tensor while preserving its anonymous firm axis."""
    import numpy as np
    import polars as pl

    with np.load(npz_path) as archive:
        dates = archive["date"]
        variables = [str(name) for name in archive["variable"]]
        data = archive["data"]

    if data.ndim != 3 or data.shape[0] != len(dates) or data.shape[2] != len(variables):
        raise ValueError(f"Unexpected characteristic tensor shape in {npz_path}: {data.shape}")
    if not variables or variables[0] != "ret":
        raise ValueError(f"Expected 'ret' as the first variable in {npz_path}: {variables[:3]}")

    valid = data[:, :, 0] != -99.99
    date_index, firm_index = np.nonzero(valid)
    values = data[valid]
    frame = pl.DataFrame(values, schema=variables, orient="row")
    return frame.with_columns(
        pl.Series("symbol", symbol_offset + firm_index, dtype=pl.UInt32),
        pl.Series("timestamp", dates[date_index].astype(str)).str.to_date("%Y%m%d"),
        pl.lit(split).alias("split"),
    ).select("symbol", "timestamp", *variables, "split")


def convert_to_parquet(data_dir: Path) -> bool:
    # 中文说明
    # 将发布的张量转换为保留公司标识的标准 Parquet 文件。
    #
    # CSV 文件不含公司标识，但每个 NPZ 数据块都有一个固定的匿名公司轴。
    # 在同一数据块内，轴上的每个位置始终对应同一家公司。归档数据未提供
    # 数据块之间的映射，因此使用偏移量确保各块的标识符取值范围互不重叠。
    """Convert the published tensors to canonical, identity-preserving Parquet files.

    The CSV omits firm identifiers, but each NPZ block has a fixed anonymous firm
    axis. Axis positions are persistent within a block. The archive publishes no
    mapping between blocks, so offsets keep their identifier namespaces disjoint.
    """
    import polars as pl

    dl_dir = data_dir / "equities" / "firm_characteristics" / "dl_asset_pricing"
    char_dir = dl_dir / "char"
    output_dir = data_dir / "equities" / "firm_characteristics"
    split_specs = (
        ("train", char_dir / "Char_train.npz", 0),
        ("valid", char_dir / "Char_valid.npz", 1_000_000),
        ("test", char_dir / "Char_test.npz", 2_000_000),
    )

    missing = [path for _, path, _ in split_specs if not path.exists()]
    if missing:
        # 显示文字：错误：缺少以下必需的公司特征张量：
        print("ERROR: Required characteristic tensors are missing:")
        for path in missing:
            print(f"  {path}")
        return False

    # 显示文字：正在将保留公司标识的特征张量转换为 Parquet 格式...
    print("\nConverting identity-preserving characteristic tensors to parquet...")
    output_dir.mkdir(parents=True, exist_ok=True)
    split_paths: list[Path] = []
    split_counts: dict[str, int] = {}
    for split, npz_path, symbol_offset in split_specs:
        print(f"  Reading {npz_path}...")
        frame = _characteristic_frame(npz_path, split, symbol_offset)
        path = output_dir / f"firm_characteristics_{split}.parquet"
        frame.write_parquet(path)
        split_paths.append(path)
        split_counts[split] = len(frame)
        # 显示文字：`{split}`：`{len(frame):,}` 行（`{path.stat().st_size / 1000000.0:.1f}` MB）
        print(f"    {split}: {len(frame):,} rows ({path.stat().st_size / 1e6:.1f} MB)")

    all_path = output_dir / "firm_characteristics_all.parquet"
    pl.concat([pl.scan_parquet(path) for path in split_paths]).sink_parquet(all_path)
    all_count = sum(split_counts.values())
    # 显示文字：全量文件（all）：`{all_count:,}` 行（`{all_path.stat().st_size / 1000000.0:.1f}` MB）
    print(f"    all: {all_count:,} rows ({all_path.stat().st_size / 1e6:.1f} MB)")

    # 在这里写入数据概况，因为只有这个转换器会生成
    # `load_firm_characteristics()` 读取的数据。`dataset_card.py` 通过
    # `load_profile` 读回数据概况。如果此处没有写入，它就会报告该数据集尚未生成概况。
    # 此前，该数据集的每个副本确实都没有数据概况。
    profile = generate_profile(pl.read_parquet(all_path), source="firm_characteristics/download.py")
    profile_path = get_profile_path(all_path)
    save_profile(profile, profile_path)
    print(f"    profile: {profile_path.name}")
    return True


if __name__ == "__main__":
    sys.exit(main())
