# 中文说明
# 构建 ``sp500/options_straddles_raw/``，为
# sp500_options 案例研究提供原始期权链数据。
#
# 分两遍提取：
#
# 1. 找出在 2017-2021 年间任一时点满足 30 天期平值期权候选筛选条件的所有
#    ``(symbol, strike, expiration)`` 组合（DTE ∈ [25, 35]，|delta| ∈ [0.35, 0.65]，隐含波动率求解已收敛，
#    买价 ≥ 0.01，相对买卖价差 ≤ 0.30）。筛选参数与
#    ``materialize_options.py`` 中的 ``compute_straddles()`` 一致，
#    因此用这一数据子集重新生成的 ``options_straddles_daily.parquet``
#    与原文件逐字节相同。
# 2. 输出每个候选合约的全部逐日观测记录（涵盖看涨和看跌两条腿，
#    从首次挂牌直至到期）。这些记录覆盖完整生命周期，
#    可用于获取同一合约的平仓价格和进行每日 delta 对冲。
#
# 输出：``options_straddles_raw/year=YYYY.parquet``（采用 Hive 分区）。
#
# 在仓库根目录运行：
#
#     uv run python data/equities/market/sp500/build_options_straddles_raw.py
"""Build ``sp500/options_straddles_raw/`` — source chains for the
sp500_options case study.

Two-pass extraction:

1. Identify every ``(symbol, strike, expiration)`` that passes the 30D ATM
   candidate filter (DTE ∈ [25, 35], |delta| ∈ [0.35, 0.65], Converged IV,
   bid ≥ 0.01, relative spread ≤ 0.30) at any point in 2017-2021. Filter
   parameters match ``compute_straddles()`` in ``materialize_options.py`` so
   the derived ``options_straddles_daily.parquet`` is byte-identical when
   regenerated from this slice.
2. Emit all daily observations for every candidate contract (both legs,
   from first listing through expiration) — the full lifecycle needed for
   same-contract exit prices and daily delta hedging.

Output: ``options_straddles_raw/year=YYYY.parquet`` (hive-partitioned).

Run from repo root:

    uv run python data/equities/market/sp500/build_options_straddles_raw.py
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import polars as pl

from utils.downloading import resolve_data_dir


def sp500_data_dir(data_path: Path | None = None) -> Path:
    # 中文说明
    # 加载器读取此数据集的目录。
    #
    # 不能使用 ``Path(__file__).parent``，因为转换器将数据写入 ``$ML4T_DATA_PATH`` 下，
    # 而读者可能将该变量指向仓库外部。如果构建脚本以自身所在目录
    # 为基准，就会在错误的位置查找数据，并将输出写到
    # 加载器从不读取的位置。
    """Where the loaders read this dataset from.

    Not ``Path(__file__).parent``: the converter writes under ``$ML4T_DATA_PATH``,
    which a reader may point outside the repository, and a build script anchored
    to its own directory would then look in the wrong place and leave its output
    somewhere the loaders never read.
    """
    return resolve_data_dir(data_path) / "equities" / "market" / "sp500"


YEARS = [2017, 2018, 2019, 2020, 2021]

# 这些参数必须与 materialize_options.py 中的 compute_straddles() 一致，
# 这样用这个精简数据集重新生成的 options_straddles_daily.parquet
# 才会与原文件逐字节相同。
STRADDLE_DTE_WINDOW = (25, 35)
STRADDLE_TARGET_DELTA = 0.50
STRADDLE_DELTA_TOL = 0.15
STRADDLE_MIN_BID = 0.01
STRADDLE_MAX_REL_SPREAD = 0.30


def identify_candidate_contracts(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 返回年内任一时点满足平值跨式组合候选筛选条件的
    # `(symbol, strike, expiration)` 三元组，并去除重复项。
    """Return the unique `(symbol, strike, expiration)` triples that pass
    the ATM straddle candidate filter at any point in the year.
    """
    rel_spread = (pl.col("ask") - pl.col("bid")) / pl.col("mid_price").clip(lower_bound=0.01)
    abs_delta = pl.col("delta").abs()

    candidates = (
        df.filter(
            pl.col("days_to_maturity").is_between(*STRADDLE_DTE_WINDOW)
            & (pl.col("bid") >= STRADDLE_MIN_BID)
            & (pl.col("ask") >= STRADDLE_MIN_BID)
            & (rel_spread <= STRADDLE_MAX_REL_SPREAD)
            & (pl.col("iv_convergence") == "Converged")
            & abs_delta.is_between(
                STRADDLE_TARGET_DELTA - STRADDLE_DELTA_TOL,
                STRADDLE_TARGET_DELTA + STRADDLE_DELTA_TOL,
            )
        )
        .select(["symbol", "strike", "expiration"])
        .unique()
    )
    return candidates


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
    OUT_DIR = base / "options_straddles_raw"

    if not RAW_DIR.exists():
        msg = f"Raw options directory not found: {RAW_DIR}"
        raise FileNotFoundError(msg)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    # 显示文字：正在构建标普 500 期权跨式组合的原始数据子集（按平值区间筛选，保留完整生命周期）
    print("Building SP500 options straddles raw slice (ATM-band, lifecycle-preserving)")
    print(f"  Source: {RAW_DIR}")
    print(f"  Output: {OUT_DIR}")
    # 显示文字：年份：`{YEARS}`
    print(f"  Years: {YEARS}")
    # 显示文字：筛选条件：DTE ∈ [`{STRADDLE_DTE_WINDOW[0]}`, `{STRADDLE_DTE_WINDOW[1]}`]，|delta| ∈ [`{STRADDLE_TARGET_DELTA - STRADDLE_DELTA_TOL:.2f}`, `{STRADDLE_TARGET_DELTA + STRADDLE_DELTA_TOL:.2f}`]，隐含波动率求解已收敛
    print(
        f"  Filter: DTE ∈ [{STRADDLE_DTE_WINDOW[0]}, {STRADDLE_DTE_WINDOW[1]}], "
        f"|delta| ∈ [{STRADDLE_TARGET_DELTA - STRADDLE_DELTA_TOL:.2f}, "
        f"{STRADDLE_TARGET_DELTA + STRADDLE_DELTA_TOL:.2f}], Converged IV"
    )
    print("=" * 60)

    total_raw = 0
    total_kept = 0
    total_size_mb = 0.0
    overall_start = time.time()

    for year in YEARS:
        t0 = time.time()
        pattern = f"year={year}/*.parquet"
        files = list(RAW_DIR.glob(pattern))
        if not files:
            # 显示文字：[`{year}`] 未找到文件，跳过
            print(f"\n[{year}] No files — skipping")
            continue

        # 显示文字：[`{year}`] 正在加载 `{len(files)}` 个分区 …
        print(f"\n[{year}] Loading {len(files)} partitions …")
        df = pl.read_parquet(RAW_DIR / pattern, hive_partitioning=True)
        n_raw = len(df)
        total_raw += n_raw
        # 显示文字：原始数据：`{n_raw:,}` 行，`{df['symbol'].n_unique()}` 个标的代码
        print(f"  Raw: {n_raw:,} rows, {df['symbol'].n_unique()} symbols")

        candidates = identify_candidate_contracts(df)
        n_candidates = len(candidates)
        # 显示文字：当年筛出的候选合约数：`{n_candidates:,}`
        print(f"  Candidate contracts (year-local): {n_candidates:,}")

        # 还要纳入在相邻年份筛出且于当年到期的候选合约，
        # 因为合约可能在某一年进入距到期 25-35 天的窗口，
        # 随后被跨年持有。更稳妥的做法是最后通过一次连接统一处理
        # 所有年份的候选合约，因此下文采用这一做法。
        candidates.write_parquet(OUT_DIR / f"_candidates_{year}.parquet")
        del df, candidates
        gc.collect()
        # 显示文字：`{year}` 年候选合约扫描耗时：`{time.time() - t0:.0f}`s
        print(f"  Year {year} candidate scan: {time.time() - t0:.0f}s")

    # 取各年候选合约的并集（以保留跨年合约的完整生命周期）
    # 显示文字：正在构建各年候选合约的并集 …
    print("\nBuilding global candidate union …")
    candidate_files = [OUT_DIR / f"_candidates_{y}.parquet" for y in YEARS]
    candidate_files = [p for p in candidate_files if p.exists()]
    all_candidates = (
        pl.concat([pl.read_parquet(p) for p in candidate_files])
        .unique()
        .sort(["symbol", "expiration", "strike"])
    )
    # 显示文字：去重后的候选合约总数：`{len(all_candidates):,}`
    print(f"  Total unique candidate contracts: {len(all_candidates):,}")

    # 第 2 遍：再次扫描数据，保留每个候选合约的全部逐日观测记录
    # （涵盖看涨和看跌两条腿，从建仓直至到期）。
    for year in YEARS:
        pattern = f"year={year}/*.parquet"
        files = list(RAW_DIR.glob(pattern))
        if not files:
            continue

        t0 = time.time()
        # 显示文字：[`{year}`] 正在筛选候选合约整个生命周期内的观测记录 …
        print(f"\n[{year}] Filtering to lifecycle observations …")
        df = pl.read_parquet(RAW_DIR / pattern, hive_partitioning=True)
        kept = df.join(all_candidates, on=["symbol", "strike", "expiration"], how="semi").sort(
            ["symbol", "date", "expiration", "call_put", "strike"]
        )

        out_path = OUT_DIR / f"year={year}.parquet"
        kept.write_parquet(out_path, compression="zstd", compression_level=22, statistics=True)
        size_mb = out_path.stat().st_size / 1024 / 1024
        total_kept += len(kept)
        total_size_mb += size_mb
        # 显示文字：`{year}`：保留 `{len(kept):,}` 行（`{len(kept) / len(df):.1%}`），`{size_mb:.1f}` MB，`{time.time() - t0:.0f}`s
        print(
            f"  {year}: {len(kept):,} rows kept ({len(kept) / len(df):.1%}), "
            f"{size_mb:.1f} MB, {time.time() - t0:.0f}s"
        )
        del df, kept
        gc.collect()

    # 清理存放候选合约的临时文件
    for p in candidate_files:
        p.unlink()

    print()
    print("=" * 60)
    # 显示文字：原始数据总行数：`{total_raw:,}`
    print(f"Total raw rows: {total_raw:,}")
    # 显示文字：保留的总行数：`{total_kept:,}`（`{total_kept / total_raw:.1%}`）
    print(f"Total kept rows: {total_kept:,} ({total_kept / total_raw:.1%})")
    # 显示文字：输出文件总大小：`{total_size_mb:.1f}` MB
    print(f"Total output size: {total_size_mb:.1f} MB")
    # 显示文字：总耗时：`{time.time() - overall_start:.0f}`s
    print(f"Overall elapsed: {time.time() - overall_start:.0f}s")
    print(f"Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
