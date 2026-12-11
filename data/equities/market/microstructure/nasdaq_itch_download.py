#!/usr/bin/env python3
# 中文说明
# 下载 NASDAQ ITCH 样本数据，用于市场微观结构分析。
#
# 从 NASDAQ 的公共服务器下载逐笔订单簿数据。
# 每个文件压缩后大小为 ~4-6 GB。
#
# 无需 API 密钥，可从以下地址免费获取数据：
# https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/
#
# 用法：
#     python scripts/download_itch_sample.py --list      # 列出可用文件
#     python scripts/download_itch_sample.py             # 下载默认日期（2020-01-30）的数据
#     python scripts/download_itch_sample.py --date 01302019  # 下载指定日期的数据
#
# 注意：每个文件大小为 4-6 GB，使用前需要解析（参见第 4 章的笔记本）。
"""
Download NASDAQ ITCH sample data for market microstructure analysis.

Downloads tick-level order book data from NASDAQ's public server.
Files are ~4-6 GB compressed each.

No API key required - data is freely available from:
https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/

Usage:
    python scripts/download_itch_sample.py --list      # List available files
    python scripts/download_itch_sample.py             # Download default (2020-01-30)
    python scripts/download_itch_sample.py --date 01302019  # Download specific date

Note: Files are 4-6 GB each and require parsing (see Chapter 4 notebooks).
"""

import argparse
import sys
from pathlib import Path

from utils.downloading import load_dotenv, resolve_data_dir


def main():
    parser = argparse.ArgumentParser(description="Download NASDAQ ITCH sample data")
    parser.add_argument("--list", action="store_true", help="List available sample files")
    parser.add_argument(
        "--date",
        "-d",
        type=str,
        default="01302020",
        help="Date to download (MMDDYYYY format, default: 01302020)",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Data storage location (default: $ML4T_DATA_PATH or repo/data)",
    )
    args = parser.parse_args()

    load_dotenv()

    from ml4t.data.providers.nasdaq_itch import ITCHSampleProvider

    data_path = resolve_data_dir(args.data_path)
    output_dir = data_path / "equities" / "market" / "microstructure" / "nasdaq_itch" / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("NASDAQ ITCH SAMPLE DATA DOWNLOAD")
    print("=" * 60)
    print()
    # 显示文字：来源：NASDAQ TotalView-ITCH 5.0
    print("Source: NASDAQ TotalView-ITCH 5.0")
    print("URL: https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/")
    print()
    # 显示文字：警告：每个文件大小为 4-6 GB！
    print("WARNING: Files are 4-6 GB each!")
    # 显示文字：使用前需要解析（参见第 4 章的笔记本）
    print("   Requires parsing before use (see Chapter 4 notebooks)")
    print()

    # 初始化数据提供器
    provider = ITCHSampleProvider(download_path=output_dir)

    # 列出可用文件
    if args.list:
        # 显示文字：可用的样本文件：
        print("Available sample files:")
        print()
        files = provider.list_available_files()
        for f in files:
            print(f"  {f['name']}")
            # 显示文字：日期：`{f['date']}`
            print(f"    Date: {f['date']}")
            # 显示文字：大小：~`{f['size_gb']:.2f}` GB
            print(f"    Size: ~{f['size_gb']:.2f} GB")
            print()
        # 显示文字：使用 --date MMDDYYYY 下载指定文件
        print("Use --date MMDDYYYY to download a specific file")
        return

    print(f"Output: {output_dir}")
    print(f"File: {args.date}.NASDAQ_ITCH50.gz")
    print()

    # 下载
    # 显示文字：正在下载 `{args.date}` 的 ITCH 样本数据...
    print(f"Downloading ITCH sample for {args.date}...")
    # 显示文字：（下载可能需要 30-60 分钟，具体取决于网络连接速度）
    print("(This may take 30-60 minutes depending on connection speed)")
    print()

    try:
        output_path = provider.download(
            date_or_filename=args.date,
        )
        print()
        # 显示文字：下载成功！数据已保存至：`{output_path}`
        print(f"Success! Data saved to: {output_path}")
        print()
        # 显示文字：后续步骤：
        print("Next steps:")
        # 显示文字：1. 使用 Rust 解析器或 Python 解析二进制数据
        print("  1. Parse the binary data using the Rust parser or Python")
        # 显示文字：2. 解析示例见第 4 章的笔记本
        print("  2. See Chapter 4 notebooks for parsing examples")
        # 显示文字：3. 解析后的消息将保存为 Parquet 文件
        print("  3. Parsed messages will be saved as parquet files")

    except Exception as e:
        # 显示文字：错误：下载失败 - `{e}`
        print(f"\nERROR: Download failed - {e}")
        print()
        print("Troubleshooting:")
        # 显示文字：- 检查网络连接
        print("  - Check your internet connection")
        # 显示文字：- NASDAQ 可能对请求频率设有限制，请稍后重试
        print("  - NASDAQ may have rate limits - try again later")
        # 显示文字：- NASDAQ 服务器可能已不再提供该文件
        print("  - File may no longer be available on NASDAQ server")
        sys.exit(1)


if __name__ == "__main__":
    main()
