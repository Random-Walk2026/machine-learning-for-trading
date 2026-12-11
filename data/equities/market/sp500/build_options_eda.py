# 中文说明
# 构建 ``sp500/options_eda/year=YYYY.parquet``，作为以下笔记本的源数据文件：
# 第 2 章的期权链、希腊字母和连续期限笔记本，以及第 8 章的
# 跨金融工具特征笔记本。
#
# - 股票代码：AAPL, MSFT, GOOGL, AMZN, JPM, BA, XOM, KO（8 只标普 500 指数成分股，
#   涵盖不同行业和不同的隐含波动率状态）
# - 日期：2019-2020，按年分区，便于读者每次下载
#   一年的数据
# - 数据模式：完整的 AlgoSeek 原始期权链（全部希腊字母 + 隐含波动率诊断指标）
#
# 在仓库根目录运行：
#
#     uv run python data/equities/market/sp500/build_options_eda.py
"""Build ``sp500/options_eda/year=YYYY.parquet`` — source files for the
Chapter 2 option-chain, Greeks, continuous-maturity, and Chapter 8
cross-instrument feature notebooks.

- Symbols: AAPL, MSFT, GOOGL, AMZN, JPM, BA, XOM, KO (8 S&P 500
  constituents across sectors and IV regimes)
- Dates: 2019-2020, partitioned by year so readers can download one year
  at a time
- Schema: full raw AlgoSeek option chain (all Greeks + IV diagnostics)

Run from repo root:

    uv run python data/equities/market/sp500/build_options_eda.py
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import polars as pl

from utils.downloading import resolve_data_dir


def sp500_data_dir(data_path: Path | None = None) -> Path:
    # 中文说明
    # 加载器读取此数据集的目录。
    #
    # 该目录不是 ``Path(__file__).parent``：转换器将数据写入 ``$ML4T_DATA_PATH`` 下，
    # 而读者可能将该变量指向仓库外的目录。如果构建脚本以自身所在目录为基准，
    # 就会在错误的位置查找数据，并将输出写入
    # 加载器从不读取的目录。
    """Where the loaders read this dataset from.

    Not ``Path(__file__).parent``: the converter writes under ``$ML4T_DATA_PATH``,
    which a reader may point outside the repository, and a build script anchored
    to its own directory would then look in the wrong place and leave its output
    somewhere the loaders never read.
    """
    return resolve_data_dir(data_path) / "equities" / "market" / "sp500"


EDA_SYMBOLS = ["AAPL", "MSFT", "GOOGL", "AMZN", "JPM", "BA", "XOM", "KO"]
EDA_YEARS = [2019, 2020]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Data storage location (default: $ML4T_DATA_PATH or repo/data)",
    )
    args = parser.parse_args()

    base = sp500_data_dir(args.data_path)
    RAW_DIR = base / "options"
    OUT_DIR = base / "options_eda"

    if not RAW_DIR.exists():
        msg = f"Raw options directory not found: {RAW_DIR}"
        raise FileNotFoundError(msg)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    # 显示文字：正在构建用于探索性数据分析的标普 500 期权数据子集
    print("Building SP500 options EDA subset")
    print(f"  Source: {RAW_DIR}")
    # 显示文字：输出：`{OUT_DIR}`/year=YYYY.parquet
    print(f"  Output: {OUT_DIR}/year=YYYY.parquet")
    print(f"  Symbols: {EDA_SYMBOLS}")
    # 显示文字：年份：`{EDA_YEARS}`
    print(f"  Years: {EDA_YEARS}")
    print("=" * 60)

    overall = time.time()
    total_rows = 0
    total_mb = 0.0
    for year in EDA_YEARS:
        t0 = time.time()
        # 读者可能只转换了部分归档数据。若某年没有已转换的期权链，
        # 直接跳过该年，比让 Polars 报出带有文件匹配模式的数据模式错误更好。
        # build_options_straddles_raw.py 已采用相同做法。
        if not list(RAW_DIR.glob(f"year={year}/*.parquet")):
            # 显示文字：[`{year}`] 没有已转换的期权链，跳过该年
            print(f"\n[{year}] No converted chains — skipping")
            continue
        df = (
            pl.scan_parquet(RAW_DIR / f"year={year}/*.parquet", hive_partitioning=True)
            .filter(pl.col("symbol").is_in(EDA_SYMBOLS))
            .collect()
            .sort(["symbol", "date", "expiration", "call_put", "strike"])
        )
        out_path = OUT_DIR / f"year={year}.parquet"
        df.write_parquet(out_path, compression="zstd", compression_level=22, statistics=True)
        size_mb = out_path.stat().st_size / 1024 / 1024
        total_rows += len(df)
        total_mb += size_mb
        # 显示文字：`{year}`：`{len(df):,}` 行，`{df['symbol'].n_unique()}` 个股票代码，`{size_mb:.1f}` MB，`{time.time() - t0:.0f}`s
        print(
            f"  {year}: {len(df):,} rows, {df['symbol'].n_unique()} symbols, "
            f"{size_mb:.1f} MB, {time.time() - t0:.0f}s"
        )

    print()
    # 显示文字：总计：`{total_rows:,}` 行，`{total_mb:.1f}` MB，`{time.time() - overall:.0f}`s
    print(f"Total: {total_rows:,} rows, {total_mb:.1f} MB, {time.time() - overall:.0f}s")


if __name__ == "__main__":
    main()
