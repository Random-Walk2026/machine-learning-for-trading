#!/usr/bin/env python3
# 中文说明
# 下载 CFTC 交易者持仓报告（COT）数据。
#
# CFTC 每周发布 COT 报告（周二记录持仓，周五发布），
# 按交易者类别列出期货持仓情况（金融期货的类别包括交易商、资产管理机构和
# 杠杆资金，商品期货的类别包括商业交易者和管理资金）。
# 这些数据可免费获取，适合用于构建市场情绪和持仓特征。
#
# 本下载器使用 ``ml4t.data.cot.COTFetcher``（该类封装了
# ``cot_reports`` 库）逐个获取品种的面板数据，并将每个品种的数据分别写入一个 Parquet 文件，
# 路径为 ``$ML4T_DATA_PATH/futures/positioning/cot/{product}.parquet``。
# ``data/futures/loader.py`` 中的 ``load_cot()`` 加载器读取这些文件。
#
# ``$ML4T_DATA_PATH/futures/positioning/cot/`` 下的输出文件布局::
#
#     {PRODUCT}.parquet    每个品种代码对应一个 Parquet 文件（例如 ES.parquet）
#
# 数据结构（具体列随报告类型而异，但都包含以下列）：
#
#     product              交易所品种代码（ES、CL、GC、…）
#     report_type          该行数据所出自的 CFTC 报告
#     report_date          记录持仓的日期（周二）
#     open_interest        未平仓合约总数
#     <trader>_long        各类交易者的多头头寸
#     <trader>_short       各类交易者的空头头寸
#     <trader>_net         各类交易者的净头寸（多头头寸 − 空头头寸）
#
# 用法::
#
#     # 默认下载 PRODUCT_MAPPINGS 中的所有品种，年份为 2020–当前年份
#     python data/futures/positioning/cot_download.py
#
#     # 仅下载指定品种
#     python data/futures/positioning/cot_download.py --products ES,NQ,CL,GC
#
#     # 扩大年份范围
#     python data/futures/positioning/cot_download.py --start-year 2010 --end-year 2024
#
#     # 覆盖默认输出根目录
#     python data/futures/positioning/cot_download.py --data-path /tmp/ml4t-data
"""Download CFTC Commitment of Traders (COT) data.

CFTC publishes weekly COT reports (Tuesday snapshot, released Friday) showing
futures positioning broken down by trader type (dealers, asset managers,
leveraged money for financial futures; commercials, managed money for
commodities). The data is free and useful for sentiment/positioning features.

This downloader uses ``ml4t.data.cot.COTFetcher`` — which wraps the
``cot_reports`` library — to fetch per-product panels and writes one parquet
per product to ``$ML4T_DATA_PATH/futures/positioning/cot/{product}.parquet``. The
``load_cot()`` loader in ``data/futures/loader.py`` consumes these files.

Output layout under ``$ML4T_DATA_PATH/futures/positioning/cot/``::

    {PRODUCT}.parquet    one parquet per product code (e.g., ES.parquet)

Schema (columns vary by report type but include):

    product              exchange product code (ES, CL, GC, …)
    report_type          CFTC report that produced the row
    report_date          Tuesday snapshot date
    open_interest        total open interest
    <trader>_long        long positions per trader category
    <trader>_short       short positions per trader category
    <trader>_net         computed long − short per category

Usage::

    # Default: all products in PRODUCT_MAPPINGS, 2020–current year
    python data/futures/positioning/cot_download.py

    # Restrict to a subset
    python data/futures/positioning/cot_download.py --products ES,NQ,CL,GC

    # Wider year range
    python data/futures/positioning/cot_download.py --start-year 2010 --end-year 2024

    # Override output root
    python data/futures/positioning/cot_download.py --data-path /tmp/ml4t-data
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ml4t.data.cot import PRODUCT_MAPPINGS, COTConfig, COTFetcher

from utils.downloading import resolve_data_dir


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download CFTC Commitment of Traders data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--products",
        type=str,
        default=None,
        help=(
            "Comma-separated product codes (default: all in PRODUCT_MAPPINGS). "
            f"Available: {', '.join(sorted(PRODUCT_MAPPINGS.keys()))}"
        ),
    )
    parser.add_argument(
        "--start-year",
        type=int,
        default=2020,
        help="First calendar year to fetch (default: 2020)",
    )
    parser.add_argument(
        "--end-year",
        type=int,
        default=None,
        help="Last calendar year to fetch (default: current year)",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Override output root (default: $ML4T_DATA_PATH)",
    )
    args = parser.parse_args()

    if args.products:
        products = [p.strip().upper() for p in args.products.split(",") if p.strip()]
        unknown = [p for p in products if p not in PRODUCT_MAPPINGS]
        if unknown:
            # 显示文字：错误：未知品种代码：`{', '.join(unknown)}`
            print(f"ERROR: unknown product code(s): {', '.join(unknown)}")
            print(f"Available: {', '.join(sorted(PRODUCT_MAPPINGS.keys()))}")
            return 1
    else:
        products = sorted(PRODUCT_MAPPINGS.keys())

    data_path = resolve_data_dir(args.data_path)
    output_dir = data_path / "futures" / "positioning" / "cot"
    output_dir.mkdir(parents=True, exist_ok=True)

    config = COTConfig(
        products=products,
        start_year=args.start_year,
        end_year=args.end_year,
        storage_path=output_dir,
    )
    fetcher = COTFetcher(config)

    print()
    print(f"Output:       {output_dir}")
    # 显示文字：年份：        `{config.start_year}`–`{config.end_year}`
    print(f"Years:        {config.start_year}–{config.end_year}")
    print(f"Products:     {len(products)} ({', '.join(products)})")
    print()

    written = 0
    empty = 0
    failed: list[str] = []
    for i, product in enumerate(products, 1):
        print(f"  [{i}/{len(products)}] {product}…", end="", flush=True)
        try:
            df = fetcher.fetch_product(product)
        except Exception as e:
            failed.append(product)
            print(f" FAILED ({e})")
            continue

        if df.is_empty():
            empty += 1
            # 显示文字：未返回任何数据行
            print(" no rows returned")
            continue

        out_path = output_dir / f"{product}.parquet"
        df.write_parquet(out_path)
        written += 1
        print(f" {len(df):,} rows → {out_path.name}")

    print()
    # 显示文字：已写入：        `{written}` 个 Parquet 文件
    print(f"Wrote:        {written} parquet(s)")
    if empty:
        # 显示文字：结果为空：        `{empty}` 个品种未返回任何数据行
        print(f"Empty:        {empty} product(s) returned no rows")
    if failed:
        print(f"Failed:       {len(failed)} — {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
