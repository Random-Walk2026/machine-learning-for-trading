# 中文说明
# 构建 ``microstructure/trade_and_quotes_slim/``，其中包含 AAPL 在以下两个交易日的逐笔数据：
# 2020-03-16（市场暴跌当日，第 3 章的两个市场微观结构笔记本都使用了这一天的数据）和
# 2020-03-13（此前的周五，保留当天的数据以便与市场承压前的情况作比较）。
#
# 输出布局与完整 TAQ 数据集一致
# （``symbol=AAPL/date=YYYYMMDD.parquet``），因此无需修改标准加载器。
#
# 使用 zstd 压缩级别 22 对 AlgoSeek 的 Parquet 文件重新编码，
# 在保持数据模式和行顺序不变的前提下，尽量减小读者需要下载的文件大小。
#
# 在仓库根目录运行：
#
#     uv run python data/equities/market/microstructure/build_taq_slim.py
"""Build ``microstructure/trade_and_quotes_slim/`` — AAPL tick data for
2020-03-16 (the crash day used by both Ch3 microstructure notebooks) and
2020-03-13 (the preceding Friday, kept for pre-stress comparison).

Output matches the layout of the full TAQ dataset
(``symbol=AAPL/date=YYYYMMDD.parquet``) so the canonical loader is unchanged.

The AlgoSeek parquets are re-encoded with zstd level 22 so the reader
download is as small as possible without changing schema or row order.

Run from repo root:

    uv run python data/equities/market/microstructure/build_taq_slim.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

import polars as pl

SRC_DIR = Path(__file__).parent / "trade_and_quotes"
OUT_DIR = Path(__file__).parent / "trade_and_quotes_slim"

KEEP = [
    ("AAPL", "20200313"),
    ("AAPL", "20200316"),
]


def main() -> None:
    if not SRC_DIR.exists():
        msg = f"Source TAQ directory not found: {SRC_DIR}"
        raise FileNotFoundError(msg)

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)

    total_mb = 0.0
    for symbol, date in KEEP:
        src = SRC_DIR / f"symbol={symbol}" / f"date={date}.parquet"
        if not src.exists():
            msg = f"Source file missing: {src}"
            raise FileNotFoundError(msg)
        dst = OUT_DIR / f"symbol={symbol}" / f"date={date}.parquet"
        dst.parent.mkdir(parents=True, exist_ok=True)

        df = pl.read_parquet(src)
        df.write_parquet(dst, compression="zstd", compression_level=22)

        mb = dst.stat().st_size / 1024 / 1024
        total_mb += mb
        # 显示文字：`{symbol}` `{date}`: `{mb:.1f}` MB (`{len(df):,}` 行)
        print(f"  {symbol} {date}: {mb:.1f} MB ({len(df):,} rows)")

    print()
    # 显示文字：总计: `{total_mb:.1f}` MB -> `{OUT_DIR}`
    print(f"Total: {total_mb:.1f} MB -> {OUT_DIR}")


if __name__ == "__main__":
    main()
