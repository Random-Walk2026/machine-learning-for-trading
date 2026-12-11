#!/usr/bin/env python3
# 中文说明
# 从 Ken French 数据库下载 Fama-French 因子数据。
#
# 无需 API 密钥，可从以下地址免费获取数据：
# https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
#
# 用法：
#     uv run python data/factors/ff_download.py               # 下载本书所需的数据集
#     uv run python data/factors/ff_download.py --all         # 下载所有数据集的全部频率版本
#     uv run python data/factors/ff_download.py --dataset ff5 --frequency daily
"""
Download Fama-French factor data from Ken French's Data Library.

No API key required - data is freely available from:
https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html

Usage:
    uv run python data/factors/ff_download.py               # Download book essentials
    uv run python data/factors/ff_download.py --all         # Download all datasets at all frequencies
    uv run python data/factors/ff_download.py --dataset ff5 --frequency daily
"""

import argparse
import sys
from itertools import product
from pathlib import Path

from utils.downloading import load_dotenv, resolve_data_dir

# 本书和案例研究实际使用的数据集。
# 在此逐项列出，以便不带参数运行 `python data/factors/ff_download.py` 时，
# 即可生成各章笔记本和案例分析所需的全部文件。
BOOK_ESSENTIALS = [
    ("ff3", "daily"),
    ("ff3", "monthly"),
    ("ff5", "daily"),
    ("ff5", "monthly"),
    ("mom", "daily"),
    ("mom", "monthly"),
]


def main():
    parser = argparse.ArgumentParser(description="Download Fama-French factor data")
    parser.add_argument(
        "--all", action="store_true", help="Download all available datasets (70+ datasets)"
    )
    parser.add_argument(
        "--dataset", "-d", type=str, help="Download specific dataset (e.g., ff3, ff5, mom)"
    )
    parser.add_argument("--list", action="store_true", help="List available datasets")
    parser.add_argument(
        "--frequency",
        "-f",
        type=str,
        default=None,
        choices=["monthly", "daily", "weekly"],
        help="Data frequency. Default: book essentials cover both daily and monthly.",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Data storage location (default: $ML4T_DATA_PATH or repo/data)",
    )
    args = parser.parse_args()

    load_dotenv()

    from ml4t.data.providers.fama_french import FF_CATEGORIES, FamaFrenchProvider

    data_path = resolve_data_dir(args.data_path)
    output_dir = data_path / "factors" / "fama-french"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("FAMA-FRENCH FACTOR DATA DOWNLOAD")
    print("=" * 60)
    print()
    # 显示文字：来源：Ken French 数据库
    print("Source: Ken French Data Library")
    print("URL: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html")
    print(f"Output: {output_dir}")
    print()

    # 初始化数据提供器，并将缓存保存在输出目录中
    provider = FamaFrenchProvider(cache_path=output_dir, use_cache=True)

    # 列出数据集
    if args.list:
        # 显示文字：可用的数据集类别：
        print("Available dataset categories:")
        for category, datasets in FF_CATEGORIES.items():
            print(f"\n  {category}:")
            for ds in datasets[:5]:  # 显示前 5 项
                print(f"    - {ds}")
            if len(datasets) > 5:
                # 显示文字：... 另有 `{len(datasets) - 5}` 个数据集
                print(f"    ... and {len(datasets) - 5} more")
        print()
        print("Use --dataset <name> to download specific dataset")
        # 显示文字：使用 --all 下载全部数据
        print("Use --all to download everything")
        return

    # 按（数据集，频率）组合构建任务列表。
    if args.dataset:
        frequencies = [args.frequency] if args.frequency else ["daily", "monthly"]
        jobs = [(args.dataset, freq) for freq in frequencies]
    elif args.all:
        all_datasets = [d for ds_list in FF_CATEGORIES.values() for d in ds_list]
        frequencies = [args.frequency] if args.frequency else ["daily", "monthly"]
        jobs = list(product(all_datasets, frequencies))
    else:
        # 默认下载本书所需的数据集。如果用户通过 --frequency 指定了频率，就按该频率下载。
        if args.frequency:
            unique_datasets = list(dict.fromkeys(ds for ds, _ in BOOK_ESSENTIALS))
            jobs = [(d, args.frequency) for d in unique_datasets]
        else:
            jobs = list(BOOK_ESSENTIALS)

    # 显示文字：正在下载 `{len(jobs)}` 个（数据集，频率）组合：
    print(f"Downloading {len(jobs)} (dataset, frequency) pairs:")
    print()

    success_count = 0
    for dataset, frequency in jobs:
        print(f"  {dataset} [{frequency}]...", end=" ", flush=True)
        try:
            df = provider.fetch(dataset, frequency=frequency)
            # 显示文字：成功（`{len(df)}` 行）
            print(f"OK ({len(df)} rows)")
            success_count += 1
        except Exception as e:
            # 显示文字：错误（`{e}`）
            print(f"ERROR ({e})")

    print()
    # 显示文字：已下载 `{success_count}`/`{len(jobs)}` 个组合
    print(f"Downloaded {success_count}/{len(jobs)} pairs")
    # 显示文字：数据已保存至：`{output_dir}`
    print(f"Data saved to: {output_dir}")
    print()

    # 列出已保存的文件
    parquet_files = list(output_dir.glob("*.parquet"))
    if parquet_files:
        # 显示文字：已创建的文件（`{len(parquet_files)}` 个）：
        print(f"Files created ({len(parquet_files)}):")
        for f in sorted(parquet_files)[:10]:
            size_kb = f.stat().st_size / 1024
            print(f"  {f.name} ({size_kb:.1f} KB)")
        if len(parquet_files) > 10:
            # 显示文字：... 另有 `{len(parquet_files) - 10}` 个文件
            print(f"  ... and {len(parquet_files) - 10} more")

    if success_count < len(jobs):
        sys.exit(1)


if __name__ == "__main__":
    main()
