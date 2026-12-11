#!/usr/bin/env python3
# 中文说明
# 从 NASDAQ Data Link 下载 Wiki Prices 数据集。
#
# Wiki Prices 是一个已停止更新的美国股票历史数据集，涵盖 1962-2018 年的 3,199 只股票。
# 该数据集包含已退市公司，因此没有幸存者偏差。
#
# 用法：
#     python downloads/nasdaq_wiki_prices.py              # 下载到默认位置
#     python downloads/nasdaq_wiki_prices.py --dry-run   # 预览将要下载的内容
#     python downloads/nasdaq_wiki_prices.py --data-path ~/my-data/  # 自定义下载位置
#
# 使用要求：
#     - 免费的 NASDAQ Data Link API 密钥 (https://data.nasdaq.com/sign-up)
#     - 设置 QUANDL_API_KEY 或 NASDAQ_DATA_LINK_API_KEY 环境变量
"""
Download Wiki Prices dataset from NASDAQ Data Link.

Wiki Prices is a frozen historical US equities dataset (1962-2018) with 3,199 stocks.
Survivorship-bias free - includes delisted companies.

Usage:
    python downloads/nasdaq_wiki_prices.py              # Download to default location
    python downloads/nasdaq_wiki_prices.py --dry-run   # Show what would be downloaded
    python downloads/nasdaq_wiki_prices.py --data-path ~/my-data/  # Custom location

Requirements:
    - Free NASDAQ Data Link API key (https://data.nasdaq.com/sign-up)
    - Set QUANDL_API_KEY or NASDAQ_DATA_LINK_API_KEY environment variable
"""

import os
import sys
from pathlib import Path

from utils.downloading import (
    create_base_parser,
    load_dotenv,
    print_download_summary,
    print_dry_run_notice,
    print_section,
    resolve_data_dir,
)


def main():
    parser = create_base_parser("Download Wiki Prices dataset from NASDAQ Data Link")
    parser.add_argument(
        "--api-key",
        type=str,
        help="NASDAQ Data Link API key (or set QUANDL_API_KEY env var)",
    )
    args = parser.parse_args()

    load_dotenv()

    if args.dry_run:
        print_dry_run_notice()

    from ml4t.data.providers.wiki_prices import WikiPricesProvider

    data_path = resolve_data_dir(args.data_path)
    output_dir = data_path / "equities" / "market" / "us_equities"

    if not args.dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "us_equities.parquet"

    print_section("US EQUITIES DOWNLOAD (Wiki Prices)")
    # 显示文字：数据集：Quandl WIKI Prices（美国股票）
    print("Dataset: Quandl WIKI Prices (US Equities)")
    # 显示文字：覆盖时段：1962-01-02 至 2018-03-27（已停止更新）
    print("Coverage: 1962-01-02 to 2018-03-27 (frozen)")
    # 显示文字：股票代码：涵盖 3,199 家美国公司
    print("Symbols: 3,199 US companies")
    # 显示文字：文件大小：~650 MB（Parquet）
    print("Size: ~650 MB (Parquet)")
    print(f"Output: {output_path}")

    # 试运行：预览实际运行时将执行的操作
    if args.dry_run:
        print_download_summary(
            {
                "dataset": "Wiki Prices (NASDAQ Data Link)",
                "date_range": "1962-01-02 to 2018-03-27",
                "symbols": "~3,199",
                "estimated_size_mb": 650,
                "output_file": str(output_path),
            },
            dry_run=True,
        )
        return

    # 检查是否已提供 API 密钥
    api_key = args.api_key or os.getenv("QUANDL_API_KEY") or os.getenv("NASDAQ_DATA_LINK_API_KEY")
    if not api_key:
        # 显示文字：错误：未找到 API 密钥
        print("\nERROR: No API key found")
        print()
        print("Get a free API key at: https://data.nasdaq.com/sign-up")
        print()
        # 显示文字：然后任选以下一种方式：
        print("Then either:")
        # 显示文字：1. 设置环境变量 QUANDL_API_KEY
        print("  1. Set QUANDL_API_KEY environment variable")
        # 显示文字：2. 将 QUANDL_API_KEY=your_key 添加到 .env 文件中
        print("  2. Add QUANDL_API_KEY=your_key to .env")
        # 显示文字：3. 传入命令行参数 --api-key your_key
        print("  3. Pass --api-key your_key")
        sys.exit(1)

    # 检查输出文件是否已存在
    if output_path.exists() and not args.force:
        # 显示文字：文件已存在：`{output_path}`
        print(f"\nFile already exists: {output_path}")
        # 显示文字：使用 --force 重新下载
        print("Use --force to re-download")
        return

    # 显示文字：正在下载...（可能需要几分钟）
    print("\nDownloading... (this may take several minutes)\n")

    try:
        downloaded_path = WikiPricesProvider.download(
            output_path=output_dir,
            api_key=api_key,
        )

        # 必要时将文件重命名为标准文件名
        if downloaded_path.name != "us_equities.parquet":
            final_path = output_dir / "us_equities.parquet"
            downloaded_path.rename(final_path)
            downloaded_path = final_path

        # 输出统计信息
        provider = WikiPricesProvider(parquet_path=downloaded_path)
        stats = provider.get_dataset_stats()

        print_download_summary(
            {
                "rows": stats["total_rows"],
                "symbols": stats["total_symbols"],
                "date_range": f"{stats['date_range'][0]} to {stats['date_range'][1]}",
                "file_size_mb": stats["file_size_mb"],
                "output_file": str(downloaded_path),
            }
        )

    except ValueError as e:
        # 显示文字：错误：`{e}`
        print(f"ERROR: {e}")
        sys.exit(1)
    except Exception as e:
        # 显示文字：错误：下载失败 - `{e}`
        print(f"ERROR: Download failed - {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
