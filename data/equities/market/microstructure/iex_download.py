#!/usr/bin/env python3
# 中文说明
# 下载 IEX HIST 行情数据，用于市场微观结构分析。
#
# IEX 按 T+1 免费提供历史行情数据，滚动保留最近 12 个月的数据。
# 无需 API 密钥，注明来源即可免费使用数据。
#
# 可用行情类型：
# - TOPS：最优一档行情（最优买价和卖价）- 文件较小，仅适用于最优买卖报价（BBO）分析
# - DEEP：订单簿深度行情 - 包含所有价位的深度数据，是重建限价订单簿（LOB）所必需的
#
# 文件大小：流动性高的交易日约为 5-10 GB/天，成交量低的交易日约为 150-500 MB
#
# 用法：
#     python iex_hist.py --list                    # 列出可用日期
#     python iex_hist.py --smallest                # 下载最小的可用文件
#     python iex_hist.py --date 20241220           # 下载指定日期的数据
#     python iex_hist.py --date 20241220 --deep    # 下载 DEEP 行情（完整深度）
#
# 来源声明（必需）：
#     数据由 IEX 免费提供。访问或使用 IEX 历史数据，
#     即表示您同意《IEX 历史数据使用条款》：
#     https://www.iexexchange.io/legal/hist-data-terms
"""
Download IEX HIST market data for microstructure analysis.

IEX provides free historical market data on a T+1 basis with 12 months rolling history.
No API key required - data is freely available with attribution.

Available feeds:
- TOPS: Top of Book (Best Bid/Offer) - smaller files, BBO analysis only
- DEEP: Depth of Book - full price-level depth, required for LOB reconstruction

File sizes: ~5-10 GB/day for liquid trading days, ~150-500 MB for low-volume days

Usage:
    python iex_hist.py --list                    # List available dates
    python iex_hist.py --smallest                # Download smallest available file
    python iex_hist.py --date 20241220           # Download specific date
    python iex_hist.py --date 20241220 --deep    # Download DEEP (full depth)

Attribution (Required):
    Data provided for free by IEX. By accessing or using IEX Historical Data,
    you agree to the IEX Historical Data Terms of Use:
    https://www.iexexchange.io/legal/hist-data-terms
"""

import argparse
import sys
from pathlib import Path

import requests

from utils.downloading import (
    create_base_parser,
    load_dotenv,
    print_download_summary,
    print_dry_run_notice,
    print_section,
    resolve_data_dir,
)

# IEX HIST API 端点（通过浏览器开发者工具发现）
# 注意：此端点未在文档中公开，可能会变更。如果端点失效，请从以下地址手动下载：
# https://iextrading.com/trading/market-data/#hist-download
HIST_API_URL = "https://iextrading.com/api/1.0/hist"

# 访问 API 所需的请求头
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
    "Referer": "https://iextrading.com/trading/market-data/",
}


def get_available_dates() -> dict:
    # 中文说明
    # 获取所有可用 HIST 文件的目录。
    #
    # 返回值
    # -------
    # 将日期字符串映射到可用行情类型列表的字典
    """
    Fetch the catalog of all available HIST files.

    Returns
    -------
    dict mapping date strings to list of available feeds
    """
    response = requests.get(HIST_API_URL, headers=HEADERS, timeout=30)
    response.raise_for_status()
    return response.json()


def find_smallest_file(feed: str = "TOPS", max_size_mb: int = 500) -> dict | None:
    # 中文说明
    # 查找最小的可用文件以供测试。
    #
    # 参数
    # ----------
    # feed : str
    #     'TOPS' 或 'DEEP'
    # max_size_mb : int
    #     文件大小上限，单位为 MB
    #
    # 返回值
    # -------
    # 包含 date、size_mb 和 link 的字典；如果找不到合适的文件，则返回 None
    """
    Find the smallest available file for testing.

    Parameters
    ----------
    feed : str
        'TOPS' or 'DEEP'
    max_size_mb : int
        Maximum file size in MB

    Returns
    -------
    dict with date, size_mb, and link, or None if no suitable file found
    """
    catalog = get_available_dates()

    candidates = []
    for date, entries in catalog.items():
        for entry in entries:
            if entry["feed"] == feed:
                size_mb = int(entry["size"]) / 1e6
                if 50 < size_mb < max_size_mb:  # 跳过空文件和极小的文件
                    candidates.append({"date": date, "size_mb": size_mb})

    if not candidates:
        return None

    return min(candidates, key=lambda x: x["size_mb"])


def download_hist_file(
    date: str,
    feed: str = "TOPS",
    data_dir: Path = None,
    force: bool = False,
    dry_run: bool = False,
) -> Path | None:
    # 中文说明
    # 下载指定日期的 IEX HIST pcap 文件。
    #
    # 参数
    # ----------
    # date : str
    #     YYYYMMDD 格式的日期
    # feed : str
    #     'DEEP' 表示完整深度行情，'TOPS' 表示最优一档行情（文件较小）
    # data_dir : Path
    #     保存下载文件的目录
    # force : bool
    #     即使文件已存在也重新下载
    # dry_run : bool
    #     仅显示将要下载的内容，不实际下载
    #
    # 返回值
    # -------
    # 已下载文件的路径；如果 dry_run 为真，则返回 None
    """
    Download IEX HIST pcap file for a given date.

    Parameters
    ----------
    date : str
        Date in YYYYMMDD format
    feed : str
        'DEEP' for full depth, 'TOPS' for top-of-book (smaller files)
    data_dir : Path
        Directory to save downloaded files
    force : bool
        Re-download even if file exists
    dry_run : bool
        Show what would be downloaded without downloading

    Returns
    -------
    Path to downloaded file, or None if dry_run
    """
    feed = feed.upper()
    if feed not in ["TOPS", "DEEP"]:
        raise ValueError("feed must be 'TOPS' or 'DEEP'")

    # 获取文件目录以取得下载链接
    catalog = get_available_dates()

    if date not in catalog:
        available = sorted(catalog.keys())
        # 显示文字：错误：`{date}` 没有可用数据
        print(f"ERROR: No data available for {date}")
        # 显示文字：可用日期范围：`{available[0]}` 至 `{available[-1]}`
        print(f"Available date range: {available[0]} to {available[-1]}")
        sys.exit(1)

    # 查找与行情类型匹配的条目
    entries = catalog[date]
    target = next((e for e in entries if e["feed"] == feed), None)

    if not target:
        available = [e["feed"] for e in entries]
        # 显示文字：错误：`{date}` 没有 `{feed}` 行情。可用行情类型：`{available}`
        print(f"ERROR: No {feed} feed for {date}. Available: {available}")
        sys.exit(1)

    # 构造本地文件名
    filename = f"{date}_IEXTP1_{feed}{target['version']}.pcap.gz"
    local_path = data_dir / filename

    size_mb = int(target["size"]) / 1e6

    if local_path.exists() and not force:
        # 显示文字：文件已存在：`{local_path}`
        print(f"File already exists: {local_path}")
        # 显示文字：使用 --force 重新下载
        print("Use --force to re-download")
        return local_path

    if dry_run:
        # 显示文字：拟下载的文件：`{filename}`
        print(f"Would download: {filename}")
        # 显示文字：大小：`{size_mb:.0f}` MB
        print(f"  Size: {size_mb:.0f} MB")
        print(f"  Destination: {local_path}")
        return None

    # 下载文件并显示进度
    # 显示文字：正在下载 `{date}` 的 `{feed}` 行情（`{size_mb:.0f}` MB）...
    print(f"Downloading {feed} for {date} ({size_mb:.0f} MB)...")

    response = requests.get(target["link"], headers=HEADERS, stream=True, timeout=300)
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))
    downloaded = 0

    with open(local_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                if total_size:
                    pct = downloaded / total_size * 100
                    # 显示文字：进度：`{downloaded / 1000000.0:.1f}`MB（`{pct:.0f}`%）
                    print(f"\r  Progress: {downloaded / 1e6:.1f}MB ({pct:.0f}%)", end="")

    # 显示文字：已保存至：`{local_path}`
    print(f"\n  Saved to: {local_path}")
    return local_path


def main():
    parser = create_base_parser("Download IEX HIST market data")
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available dates and file sizes",
    )
    parser.add_argument(
        "--smallest",
        action="store_true",
        help="Download smallest available file (good for testing)",
    )
    parser.add_argument(
        "--date",
        "-d",
        type=str,
        help="Date to download (YYYYMMDD format)",
    )
    parser.add_argument(
        "--deep",
        action="store_true",
        help="Download DEEP (full depth) instead of TOPS (BBO only)",
    )
    parser.add_argument(
        "--max-size-mb",
        type=int,
        default=500,
        help="Maximum file size in MB for --smallest (default: 500)",
    )
    args = parser.parse_args()

    load_dotenv()

    print_section("IEX HIST DATA DOWNLOAD")
    print()
    # 显示文字：来源：IEX 交易所（免费）
    print("Source: IEX Exchange (Free)")
    print("URL: https://iextrading.com/trading/market-data/")
    print()
    # 显示文字：来源声明：数据由 IEX 免费提供。
    print("Attribution: Data provided for free by IEX.")
    print("Terms: https://www.iexexchange.io/legal/hist-data-terms")
    print()

    # 确定行情类型
    feed = "DEEP" if args.deep else "TOPS"
    print(f"Feed: {feed}")

    if args.dry_run:
        print_dry_run_notice()

    # 列出可用日期
    if args.list:
        print("\nFetching catalog...")
        catalog = get_available_dates()
        dates = sorted(catalog.keys())

        # 显示文字：可用日期数：`{len(dates)}`
        print(f"\nAvailable dates: {len(dates)}")
        # 显示文字：范围：`{dates[0]}` 至 `{dates[-1]}`
        print(f"Range: {dates[0]} to {dates[-1]}")
        print()

        # 显示最近的日期及对应的文件大小
        # 显示文字：最近的文件：
        print("Recent files:")
        for date in dates[-10:]:
            entries = catalog[date]
            for entry in entries:
                size_mb = int(entry["size"]) / 1e6
                # 显示文字：`{date}` `{entry['feed']:4s}` 版本 `{entry['version']}` - `{size_mb:,.0f}` MB
                print(f"  {date} {entry['feed']:4s} v{entry['version']} - {size_mb:,.0f} MB")

        return

    # 查找最小的文件
    if args.smallest:
        # 显示文字：正在查找最小的 `{feed}` 文件（上限为 `{args.max_size_mb}` MB）...
        print(f"\nFinding smallest {feed} file (max {args.max_size_mb} MB)...")
        smallest = find_smallest_file(feed, args.max_size_mb)

        if not smallest:
            # 显示文字：错误：未找到小于 `{args.max_size_mb}` MB 的 `{feed}` 文件
            print(f"ERROR: No {feed} files found under {args.max_size_mb} MB")
            sys.exit(1)

        # 显示文字：已找到：`{smallest['date']}`（`{smallest['size_mb']:.0f}` MB）
        print(f"Found: {smallest['date']} ({smallest['size_mb']:.0f} MB)")
        args.date = smallest["date"]

    # 下载指定日期的数据
    if not args.date:
        # 显示文字：错误：请指定 --date、--smallest 或 --list
        print("\nERROR: Specify --date, --smallest, or --list")
        parser.print_help()
        sys.exit(1)

    # 解析数据目录路径
    data_path = resolve_data_dir(args.data_path)
    output_dir = data_path / "equities" / "market" / "microstructure" / "iex" / feed.lower()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Output: {output_dir}")

    # 下载
    result = download_hist_file(
        date=args.date,
        feed=feed,
        data_dir=output_dir,
        force=args.force,
        dry_run=args.dry_run,
    )

    if result and not args.dry_run:
        print_download_summary(
            {
                "date": args.date,
                "feed": feed,
                "file": result.name,
                "size_mb": result.stat().st_size / 1e6,
            }
        )

        # 显示文字：后续步骤：
        print("\nNext steps:")
        # 显示文字：1. 使用 iex_parser 库解析 pcap 文件
        print("  1. Parse the pcap file using iex_parser library")
        # 显示文字：2. 参见第 3 章的笔记本：iex_lob_reconstruction
        print("  2. See Chapter 3 notebook: iex_lob_reconstruction")
        # 显示文字：3. 使用 data 中的 load_iex_hist()
        print("  3. Use load_iex_hist() from data")


if __name__ == "__main__":
    main()
