#!/usr/bin/env python3
# 中文说明
# 从 AQR 研究资料库下载 AQR 因子数据。
#
# 无需 API 密钥，可从以下网址免费获取数据：
# https://www.aqr.com/Insights/Datasets
#
# 用法：
#     python scripts/download_aqr_factors.py           # 下载核心数据集
#     python scripts/download_aqr_factors.py --all     # 下载全部数据集
#     python scripts/download_aqr_factors.py --dataset qmj_factors  # 下载指定数据集
"""
Download AQR factor data from AQR Research Library.

No API key required - data is freely available from:
https://www.aqr.com/Insights/Datasets

Usage:
    python scripts/download_aqr_factors.py           # Download core datasets
    python scripts/download_aqr_factors.py --all     # Download all datasets
    python scripts/download_aqr_factors.py --dataset qmj_factors  # Download specific
"""

import argparse
import sys
from pathlib import Path

from utils.downloading import load_dotenv, resolve_data_dir


def main():
    parser = argparse.ArgumentParser(description="Download AQR factor data")
    parser.add_argument(
        "--all", action="store_true", help="Download all available datasets (16 datasets)"
    )
    parser.add_argument(
        "--dataset",
        "-d",
        type=str,
        help="Download specific dataset (e.g., qmj_factors, bab_factors)",
    )
    parser.add_argument("--list", action="store_true", help="List available datasets")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Data storage location (default: $ML4T_DATA_PATH or repo/data)",
    )
    args = parser.parse_args()

    load_dotenv()

    import openpyxl  # noqa: F401  # required for Excel parsing
    from ml4t.data.providers.aqr import AQR_CATEGORIES, AQRFactorProvider

    data_path = resolve_data_dir(args.data_path)
    output_dir = data_path / "factors" / "aqr"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("AQR FACTOR DATA DOWNLOAD")
    print("=" * 60)
    print()
    # 显示文字：来源：AQR Capital Management 研究资料库
    print("Source: AQR Capital Management Research Library")
    print("URL: https://www.aqr.com/Insights/Datasets")
    print(f"Output: {output_dir}")
    print()

    # 列出数据集
    if args.list:
        # 显示文字：可用的数据集类别：
        print("Available dataset categories:")
        for category, datasets in AQR_CATEGORIES.items():
            print(f"\n  {category}:")
            for ds in datasets:
                print(f"    - {ds}")
        print()
        print("Use --dataset <name> to download specific dataset")
        # 显示文字：使用 --all 下载全部数据集
        print("Use --all to download everything")
        return

    # 确定要下载哪些数据集
    if args.dataset:
        datasets = [args.dataset]
    elif args.all:
        # 所有类别中的全部数据集
        datasets = []
        for ds_list in AQR_CATEGORIES.values():
            datasets.extend(ds_list)
    else:
        # 默认下载每个类别中的第一个数据集
        datasets = [ds_list[0] for ds_list in AQR_CATEGORIES.values()]

    # 显示文字：正在将 `{len(datasets)}` 个数据集下载到 `{output_dir}`：
    print(f"Downloading {len(datasets)} datasets to {output_dir}:")
    print()

    try:
        # 调用类方法 download
        output_path = AQRFactorProvider.download(
            output_path=output_dir,
            datasets=datasets,
            include_optional=args.all,
        )
        print()
        # 显示文字：下载成功！数据已保存到：`{output_path}`
        print(f"Success! Data saved to: {output_path}")

    except Exception as e:
        # 显示文字：错误：下载失败 - `{e}`
        print(f"\nERROR: Download failed - {e}")
        print()
        # 显示文字：正在尝试逐个下载数据集...
        print("Trying individual downloads...")
        print()

        # 失败时尝试逐个下载数据集
        provider = AQRFactorProvider(data_path=output_dir)

        success_count = 0
        for dataset in datasets:
            print(f"  {dataset}...", end=" ", flush=True)
            try:
                df = provider.fetch(dataset)
                # 保存为 Parquet 文件
                output_file = output_dir / f"{dataset}.parquet"
                df.write_parquet(output_file)
                # 显示文字：成功（`{len(df)}` 行）
                print(f"OK ({len(df)} rows)")
                success_count += 1
            except Exception as e:
                # 显示文字：错误（`{e}`）
                print(f"ERROR ({e})")

        print()
        # 显示文字：已下载 `{success_count}`/`{len(datasets)}` 个数据集
        print(f"Downloaded {success_count}/{len(datasets)} datasets")

    # 检查文件是否已创建
    parquet_files = list(output_dir.glob("*.parquet"))
    if parquet_files:
        print()
        # 显示文字：已创建的文件（`{len(parquet_files)}` 个）：
        print(f"Files created ({len(parquet_files)}):")
        for f in sorted(parquet_files):
            size_kb = f.stat().st_size / 1024
            print(f"  {f.name} ({size_kb:.1f} KB)")
    else:
        print()
        print("=" * 60)
        # 显示文字：下载失败：未创建任何 Parquet 文件！
        print("DOWNLOAD FAILED: No parquet files were created!")
        print("=" * 60)
        print()
        # 显示文字：下载已完成，但未保存任何数据。
        print("The download completed but no data was saved.")
        # 显示文字：这通常意味着无法解析 Excel 文件。
        print("This usually means the Excel files could not be parsed.")
        print()
        # 显示文字：请确认已安装 openpyxl：pip install openpyxl
        print("Check that openpyxl is installed: pip install openpyxl")
        print()
        print("For help, see: data/README.md")
        sys.exit(1)


if __name__ == "__main__":
    main()
