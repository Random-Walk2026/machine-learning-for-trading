#!/usr/bin/env python3
# 中文说明
# 从 DataBento 下载逐笔委托（MBO）行情数据（API 备选方案）。
#
# 建议读者按同一目录下 MBO_DOWNLOAD.md 中的说明，
# 在下载中心手动下载。此脚本作为备选方案，
# 供已有 DATABENTO_API_KEY 且希望通过程序
# 下载数据的用户使用。
#
# 来源：DataBento API（XNAS.ITCH 数据集）
# 目标路径：$ML4T_DATA_PATH/equities/market/microstructure/market_by_order/{SYMBOL}/{DATE}.parquet
#
# MBO 数据提供 NASDAQ ITCH 行情源中的逐笔订单消息（新增、撤单、订单执行、改单、成交）。
# 这是可获取的粒度最细的市场数据，
# 用于重建订单簿和分析市场微观结构。
#
# 本书配套数据涵盖 NVDA 的 10 个交易日（2024-11-04 至
# 2024-11-15）。这也是脚本的默认下载范围。
#
# 用法：
#     # 每次下载前务必先估算费用
#     uv run python data/equities/market/microstructure/mbo_download.py --estimate-only
#
#     # 下载默认数据（NVDA，截至 2024-11-15 的 10 个交易日）
#     uv run python data/equities/market/microstructure/mbo_download.py
#
#     # 自行指定股票代码 / 日期
#     uv run python data/equities/market/microstructure/mbo_download.py --symbols NVDA --dates 20241104 20241105
#     uv run python data/equities/market/microstructure/mbo_download.py --symbols NVDA --start 2024-11-04 --end 2024-11-15
#
#     # 列出本地已有的数据
#     uv run python data/equities/market/microstructure/mbo_download.py --status
#
# 费用：
#     MBO 数据的费用约为每只股票每天 $0.45-0.50。
#     默认下载 10 天、1 只股票的数据，费用约为 $5，
#     远低于 Databento 为新账户提供的 $125 免费额度。
#
# 需要设置的环境变量：DATABENTO_API_KEY。
"""
Download Market-By-Order (MBO) tick data from DataBento (API alternative).

The recommended path for readers is the manual Download Center workflow
described in MBO_DOWNLOAD.md (same directory). This script is kept as an
alternative for users who already have a DATABENTO_API_KEY and prefer a
programmatic download.

Source: DataBento API (XNAS.ITCH dataset)
Target: $ML4T_DATA_PATH/equities/market/microstructure/market_by_order/{SYMBOL}/{DATE}.parquet

MBO data provides individual order messages (add, cancel, fill, modify, trade)
from the NASDAQ ITCH feed. This is the most granular market data available
and is used for order book reconstruction and microstructure analysis.

Coverage shipped with the book: NVDA for 10 trading days (2024-11-04 to
2024-11-15). These are also the script defaults.

Usage:
    # ALWAYS estimate cost first
    uv run python data/equities/market/microstructure/mbo_download.py --estimate-only

    # Download defaults (NVDA, 10 trading days ending 2024-11-15)
    uv run python data/equities/market/microstructure/mbo_download.py

    # Override symbols / dates
    uv run python data/equities/market/microstructure/mbo_download.py --symbols NVDA --dates 20241104 20241105
    uv run python data/equities/market/microstructure/mbo_download.py --symbols NVDA --start 2024-11-04 --end 2024-11-15

    # List existing local data
    uv run python data/equities/market/microstructure/mbo_download.py --status

Cost:
    MBO data costs approximately $0.45-0.50 per symbol per day.
    The default 10-day / 1-symbol slice costs about $5, well under the
    Databento $125 free-credit limit for new accounts.

Requires: DATABENTO_API_KEY environment variable.
"""

import argparse
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

from utils.downloading import (
    databento_acknowledge,
    databento_estimate_only_notice,
    load_dotenv,
    patch_databento_symbology,
    print_section,
    resolve_data_dir,
)

# 默认配置——第 3 章的笔记本只使用 NVDA
DEFAULT_SYMBOLS = ["NVDA"]
DEFAULT_DAYS = 10  # 要下载的交易日数


def get_trading_dates(start_date: str, end_date: str) -> list[str]:
    # 中文说明
    # 生成从起始日期到结束日期的交易日列表（周一至周五）。
    """Generate list of trading dates (weekdays) between start and end."""
    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")

    dates = []
    current = start
    while current <= end:
        # 跳过周末
        if current.weekday() < 5:
            dates.append(current.strftime("%Y%m%d"))
        current += timedelta(days=1)

    return dates


def estimate_cost(symbols: list[str], dates: list[str]) -> dict:
    # 中文说明
    # 估算下载费用。
    """Estimate download cost."""
    # MBO 数据的费用约为每只股票每天 $0.45-0.50
    cost_per_symbol_day = 0.50
    total_symbol_days = len(symbols) * len(dates)
    estimated_cost = total_symbol_days * cost_per_symbol_day

    return {
        "symbols": symbols,
        "dates": dates,
        "num_symbols": len(symbols),
        "num_days": len(dates),
        "total_symbol_days": total_symbol_days,
        "estimated_cost_usd": estimated_cost,
        "cost_per_symbol_day_usd": cost_per_symbol_day,
    }


def download_mbo_data(
    symbols: list[str],
    dates: list[str],
    output_dir: Path,
    force: bool = False,
) -> dict:
    # 中文说明
    # 从 DataBento 下载 MBO 数据。
    #
    # 返回值：
    #     包含下载结果的字典
    """Download MBO data from DataBento.

    Returns:
        Dictionary with download results
    """
    import databento as db

    # 修复 databento 0.72.0 中的证券代码映射错误（entry["asset"] → entry["symbol"]）
    patch_databento_symbology()

    api_key = os.getenv("DATABENTO_API_KEY")
    if not api_key:
        # 显示文字：错误：未设置环境变量 DATABENTO_API_KEY
        print("ERROR: DATABENTO_API_KEY environment variable not set")
        print("       Get API key at: https://databento.com")
        sys.exit(1)

    client = db.Historical(api_key)

    results = {
        "downloaded": 0,
        "skipped": 0,
        "failed": 0,
        "total_rows": 0,
        "files": [],
        "errors": [],
    }

    for symbol in symbols:
        symbol_dir = output_dir / symbol
        symbol_dir.mkdir(parents=True, exist_ok=True)

        for date in dates:
            output_file = symbol_dir / f"{date}.parquet"

            if output_file.exists() and not force:
                # 显示文字：跳过 `{symbol}`/`{date}`（文件已存在）
                print(f"  Skipping {symbol}/{date} (exists)")
                results["skipped"] += 1
                continue

            try:
                print(f"  Downloading {symbol}/{date}...", flush=True)

                # 将日期转换为 API 所需的格式
                date_str = f"{date[:4]}-{date[4:6]}-{date[6:8]}"

                # 请求数据
                data = client.timeseries.get_range(
                    dataset="XNAS.ITCH",
                    schema="mbo",
                    symbols=[symbol],
                    start=f"{date_str}T00:00:00",
                    end=f"{date_str}T23:59:59",
                )

                # 通过 databento 直接保存为 Parquet 文件
                data.to_parquet(output_file)

                import polars as pl

                n_records = pl.scan_parquet(output_file).select(pl.len()).collect().item()

                if n_records > 0:
                    results["downloaded"] += 1
                    results["total_rows"] += n_records
                    results["files"].append(str(output_file))
                    # 显示文字：已将 `{n_records:,}` 条记录保存到 `{output_file.name}`
                    print(f"    Saved {n_records:,} records to {output_file.name}")
                else:
                    output_file.unlink(missing_ok=True)
                    # 显示文字：`{symbol}`/`{date}` 无数据
                    print(f"    No data for {symbol}/{date}")
                    results["skipped"] += 1

            except Exception as e:
                # 显示文字：错误：`{e}`
                print(f"    ERROR: {e}")
                results["failed"] += 1
                results["errors"].append(f"{symbol}/{date}: {e}")

    return results


def show_status(output_dir: Path) -> None:
    # 中文说明
    # 显示已有 MBO 数据的状态。
    """Show status of existing MBO data."""
    if not output_dir.exists():
        # 显示文字：尚未下载 MBO 数据。
        print("No MBO data downloaded yet.")
        # 显示文字：预期位置：`{output_dir}`
        print(f"Expected location: {output_dir}")
        return

    import polars as pl

    symbols = [d.name for d in output_dir.iterdir() if d.is_dir()]
    if not symbols:
        print("No MBO data downloaded yet.")
        return

    # 显示文字：MBO 数据目录：`{output_dir}`
    print(f"MBO data directory: {output_dir}")
    print()

    for symbol in sorted(symbols):
        symbol_dir = output_dir / symbol
        files = sorted(symbol_dir.glob("*.parquet"))

        if not files:
            continue

        # 获取总行数和日期范围
        total_rows = 0
        dates = []
        for f in files:
            try:
                df = pl.read_parquet(f)
                total_rows += len(df)
                dates.append(f.stem)
            except Exception:
                pass

        if dates:
            print(f"{symbol}:")
            print(f"  Files: {len(files)}")
            print(f"  Rows: {total_rows:,}")
            # 显示文字：日期：`{min(dates)}` 至 `{max(dates)}`
            print(f"  Dates: {min(dates)} to {max(dates)}")


def main():
    parser = argparse.ArgumentParser(
        description="Download DataBento MBO tick data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # ALWAYS estimate cost first
    uv run python data/equities/market/microstructure/mbo_download.py --estimate-only

    # Download defaults (NVDA, 10 trading days ending 2024-11-15)
    uv run python data/equities/market/microstructure/mbo_download.py

    # Override symbols or dates
    uv run python data/equities/market/microstructure/mbo_download.py --symbols NVDA --dates 20241104 20241105
    uv run python data/equities/market/microstructure/mbo_download.py --symbols NVDA --start 2024-11-04 --end 2024-11-15

    # Show existing local data
    uv run python data/equities/market/microstructure/mbo_download.py --status

Cost:
    MBO data costs approximately $0.50 per symbol per day.
    Default 10-day NVDA slice is about $5. The manual workflow in
    MBO_DOWNLOAD.md is usually easier for this one-off slice.
        """,
    )

    parser.add_argument(
        "--symbols",
        nargs="+",
        default=DEFAULT_SYMBOLS,
        help=f"Symbols to download (default: {DEFAULT_SYMBOLS})",
    )
    parser.add_argument(
        "--dates",
        nargs="+",
        help="Specific dates to download (YYYYMMDD format)",
    )
    parser.add_argument(
        "--start",
        help="Start date for date range (YYYY-MM-DD format)",
    )
    parser.add_argument(
        "--end",
        help="End date for date range (YYYY-MM-DD format)",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=DEFAULT_DAYS,
        help=f"Number of trading days to download if no dates specified (default: {DEFAULT_DAYS})",
    )
    parser.add_argument(
        "--estimate-only",
        action="store_true",
        help="Show cost estimate without downloading",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Show status of existing data",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if data exists",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        help="Override data directory (default: $ML4T_DATA_PATH)",
    )

    args = parser.parse_args()

    # 加载环境变量
    load_dotenv()

    # 解析路径
    data_dir = resolve_data_dir(args.data_path)
    output_dir = data_dir / "equities" / "market" / "microstructure" / "market_by_order"

    # 处理 --status 选项
    if args.status:
        print_section("MBO DATA STATUS")
        show_status(output_dir)
        return

    # 确定下载日期
    if args.dates:
        dates = args.dates
    elif args.start and args.end:
        dates = get_trading_dates(args.start, args.end)
    else:
        # 默认取截至某个近期日期的最后 N 个交易日
        # 默认使用 2024 年 11 月
        end = datetime(2024, 11, 15)
        start = end - timedelta(days=args.days * 2)  # 将周末计入回溯范围
        dates = get_trading_dates(start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
        dates = dates[-args.days :]  # 取最后 N 天

    symbols = args.symbols

    print_section("DATABENTO MBO DATA DOWNLOAD")
    # 显示文字：数据目录：`{data_dir}`
    print(f"Data directory: {data_dir}")
    print(f"Output: {output_dir}")
    print(f"Symbols: {symbols}")
    # 显示文字：日期：`{dates[0]}` 至 `{dates[-1]}`（`{len(dates)}` 天）
    print(f"Dates: {dates[0]} to {dates[-1]} ({len(dates)} days)")
    print()

    # 费用估算
    estimate = estimate_cost(symbols, dates)
    estimated_cost = estimate["estimated_cost_usd"]

    print("Cost Estimate:")
    print(f"  Symbols: {estimate['num_symbols']}")
    print(f"  Days: {estimate['num_days']}")
    # 显示文字：股票数 × 天数：`{estimate['total_symbol_days']}`
    print(f"  Total symbol-days: {estimate['total_symbol_days']}")
    # 显示文字：预计费用：$`{estimated_cost:.2f}`
    print(f"  Estimated cost: ${estimated_cost:.2f}")
    print()

    # 若指定 --estimate-only，则显示详细提示并退出
    if args.estimate_only:
        databento_estimate_only_notice(estimated_cost)
        return

    # 付费下载前要求用户明确确认
    if not databento_acknowledge(estimated_cost, force=args.force):
        print("Download cancelled.")
        return

    # 下载
    print_section("DOWNLOADING")
    results = download_mbo_data(symbols, dates, output_dir, force=args.force)

    # 下载结果汇总
    print_section("SUMMARY")
    print(f"Downloaded: {results['downloaded']}")
    print(f"Skipped: {results['skipped']}")
    print(f"Failed: {results['failed']}")
    # 显示文字：总行数：`{results['total_rows']:,}`
    print(f"Total rows: {results['total_rows']:,}")

    if results["errors"]:
        print("\nErrors:")
        for error in results["errors"][:5]:
            print(f"  {error}")

    # 显示文字：数据保存位置：`{output_dir}`
    print(f"\nData stored in: {output_dir}")


if __name__ == "__main__":
    main()
