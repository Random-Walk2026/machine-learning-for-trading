#!/usr/bin/env python3
# 中文说明
# 从 Databento 下载 CME 各个期货合约的数据。
#
#     uv run python data/futures/market/databento_individual.py --estimate
#     uv run python data/futures/market/databento_individual.py --product ES
#     uv run python data/futures/market/databento_individual.py --definitions
#
# `download.py` 获取的是*连续*合约（如 `ES.v.0`）：每个期限对应一条
# 已经换月的合成序列。用这些序列无法演示换月过程，
# 因为生成序列时就已经完成了换月。因此，
# `06_futures_continuous` 从各个合约的数据出发重建换月过程，
# 而这些数据就由本脚本获取。
#
# 请求使用父代码（`ES.FUT`，`stype_in="parent"`），返回该品种的
# 所有挂牌合约，包括单腿合约和跨期价差合约。
# 这里有意保留了价差合约：笔记本会根据价格将它们滤除，
# 而观察这一筛选如何影响结果，也是课程内容的一部分。
# 这就是文件中的 `close` 可能为负值的原因。
#
# 每个品种对应一个文件，位于 `futures/market/individual/{PRODUCT}/data.parquet`，
# `data/futures/loader.py` 会在此路径查找文件。
#
# `--definitions` 改为获取合约定义，包括合约代码、到期日、
# 合约乘数、最小价格变动单位和计量单位。每个单腿合约占一行，保存在
# `futures/market/contract_definitions.parquet` 中。Databento 每个交易日都会发布
# 各挂牌合约的定义，因此每年取一次快照就能覆盖所有提前一年以上
# 挂牌的合约，ES 和 CL 合约都属于这种情况。CME 合约代码
# 只用一位数字表示年份，因此 2016 年 3 月和 2026 年 3 月的合约都叫 `ESH6`。
# 合约要由代码和到期日共同标识。
#
# 费用：按默认时间窗口获取 ES 和 CL 的日频数据需几美元，
# 获取其合约定义需几美分。显示预估费用并得到确认后才会开始下载。
# `--estimate` 打印预估费用后即停止。
"""Download individual CME futures contracts from Databento.

    uv run python data/futures/market/databento_individual.py --estimate
    uv run python data/futures/market/databento_individual.py --product ES
    uv run python data/futures/market/databento_individual.py --definitions

`download.py` fetches *continuous* contracts (`ES.v.0` and friends): one
synthetic series per tenor, already rolled. The roll itself cannot be taught
from those, because the roll is the thing they have already done. So
`06_futures_continuous` reconstructs it from the individual contracts, and this
script is what fetches them.

The request is by parent symbol (`ES.FUT`, `stype_in="parent"`), which returns
every listed contract for the product, outrights and calendar spreads alike.
The spreads are deliberately kept: the notebook filters them out on price, and
seeing that filter matter is part of the lesson. It is why `close` can be
negative in this file.

One file per product, at `futures/market/individual/{PRODUCT}/data.parquet`,
which is where `data/futures/loader.py` looks.

`--definitions` fetches the contracts' definitions instead: symbol, expiration,
multiplier, tick size and unit, one row per outright contract, in
`futures/market/contract_definitions.parquet`. Databento publishes a definition
for every listed contract each session, so one snapshot a year covers every
contract listed more than a year ahead, which ES and CL contracts are. A CME
symbol carries a one-digit year, so `ESH6` names the March 2016 and the March
2026 contract alike; a contract is identified by its symbol and its expiration.

Cost: the default ES and CL windows are a few dollars at daily resolution, and
their definitions a few cents. Nothing downloads before the estimate is shown
and acknowledged; `--estimate` prints the estimate and stops.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import yaml
from ml4t.data.futures.config import DefinitionsConfig

from utils.downloading import (
    databento_acknowledge,
    databento_estimate_only_notice,
    patch_databento_symbology,
    resolve_data_dir,
)

# 将 Databento 各种 OHLCV 数据模式对应的 `rtype` 写入输出文件，
# 读者便可从文件本身判断数据的时间粒度。
RTYPE_BY_SCHEMA = {
    "ohlcv-1s": 32,
    "ohlcv-1m": 33,
    "ohlcv-1h": 34,
    "ohlcv-1d": 35,
}


@dataclass
class IndividualConfig:
    # 中文说明
    # config.yaml 中的 `individual:` 配置块。
    """The `individual:` block of config.yaml."""

    dataset: str
    schema: str
    stype_in: str
    output_dir: str
    start: str
    end: str
    products: dict[str, dict[str, Any]]

    @classmethod
    def load(cls, config_path: Path) -> IndividualConfig:
        with open(config_path) as f:
            data = yaml.safe_load(f)

        individual = data.get("individual")
        if not individual:
            msg = f"{config_path} has no `individual:` section"
            raise SystemExit(msg)

        return cls(
            dataset=individual.get("dataset", data["dataset"]),
            schema=individual.get("schema", "ohlcv-1d"),
            stype_in=individual.get("stype_in", "parent"),
            output_dir=individual.get("output_dir", "futures/market/individual"),
            start=individual.get("start", data["default_start"]),
            end=individual.get("end", data["default_end"]),
            products=individual.get("products", {}),
        )

    def product_start(self, product: str) -> str:
        return self.products.get(product, {}).get("start", self.start)

    def product_end(self, product: str) -> str:
        return self.products.get(product, {}).get("end", self.end)


def get_config_path() -> Path:
    return Path(__file__).parent / "config.yaml"


def output_path(data_dir: Path, config: IndividualConfig, product: str) -> Path:
    return data_dir / config.output_dir / product / "data.parquet"


def definitions_path(data_dir: Path) -> Path:
    # 中文说明
    # 06_futures_continuous 读取合约定义的路径。
    """Where 06_futures_continuous reads the contract definitions."""
    return data_dir / "futures" / "market" / "contract_definitions.parquet"


def snapshot_dates(config: IndividualConfig) -> list[str]:
    # 中文说明
    # 每年取一次快照，从配置的时间窗口起点开始覆盖整个窗口。
    #
    # 每年使用 ml4t-data 时间表中为该年指定的日期；如果当年未指定日期，
    # 则使用该年的第一周。窗口的首份快照采用窗口开始时有效的快照：
    # 如果当年的快照日期不晚于窗口起始日，就使用该快照；否则使用起始日
    # （但如果当年快照在起始日之后一周内，则使用该快照）。
    """One snapshot a year, covering the configured window from its start.

    Each year uses its day in ml4t-data's schedule, or its first week when the
    schedule has none for it. The window's first snapshot is the one in force
    when it opens: its year's snapshot if that is no later than the start, else
    the start itself (unless the year's snapshot follows within a week).
    """
    schedule = {int(d[:4]): d for d in DefinitionsConfig().snapshot_dates}

    def yearly(year: int) -> str:
        return schedule.get(year, f"{year}-01-01")

    start_year, end_year = int(config.start[:4]), int(config.end[:4])
    first = yearly(start_year)
    if first <= config.start or first < _snapshot_window(config.start)[1]:
        days = [first]
    else:
        days = [config.start] + ([first] if first <= config.end else [])
    return days + [
        yearly(y) for y in range(start_year + 1, end_year + 1) if yearly(y) <= config.end
    ]


def parent_symbol(product: str) -> str:
    # 中文说明
    # Databento 用来表示某个期货品种全部合约的父代码。
    """Databento's parent symbol for a futures product's full contract set."""
    return f"{product}.FUT"


def estimate_cost(client, config: IndividualConfig, products: list[str]) -> float:
    # 中文说明
    # 汇总 Databento 对各个请求品种给出的预估费用。
    """Sum Databento's own cost estimate over the requested products."""
    total = 0.0
    for product in products:
        try:
            total += client.metadata.get_cost(
                dataset=config.dataset,
                symbols=[parent_symbol(product)],
                schema=config.schema,
                start=config.product_start(product),
                end=config.product_end(product),
                stype_in=config.stype_in,
            )
        except Exception as e:  # noqa: BLE001 - a failed estimate must not read as $0
            # 显示文字：警告：无法估算 `{product}` 的费用：`{e}`
            print(f"  WARNING: cost estimate failed for {product}: {e}")
            # 显示文字：该品种的费用按未知处理，不按零计。
            print("  Treating this product's cost as unknown, not as zero.")
            return float("nan")
    return total


def _snapshot_window(day: str) -> tuple[str, str]:
    # 中文说明
    # 对预定快照日只请求一个交易日的数据，其他日期则从当天起请求一周的数据。
    #
    # 时间表中的日期都是交易日。窗口起始日可能恰逢周末
    # 或节假日，因此请求一周的数据，以涵盖下一个交易日。
    # 无论一个合约在多少个交易日挂牌，`reduce_definitions` 都只为它保留一行。
    """One session for a scheduled snapshot day, a week from any other day.

    The schedule's days are trading days. A window's own start may be a weekend
    or holiday, so it is requested over a week to reach the next session;
    `reduce_definitions` keeps one row per contract however many sessions list it.
    """
    days = 1 if day in DefinitionsConfig().snapshot_dates else 7
    return day, (date.fromisoformat(day) + timedelta(days=days)).isoformat()


def estimate_definitions_cost(client, config: IndividualConfig, products: list[str]) -> float:
    # 中文说明
    # 汇总 Databento 对各品种历年合约定义快照给出的预估费用。
    """Sum Databento's cost estimate over every product's yearly definition snapshots."""
    total = 0.0
    for product in products:
        for day in snapshot_dates(config):
            start, end = _snapshot_window(day)
            try:
                total += client.metadata.get_cost(
                    dataset=config.dataset,
                    symbols=[parent_symbol(product)],
                    schema="definition",
                    start=start,
                    end=end,
                    stype_in="parent",
                )
            except Exception as e:  # noqa: BLE001 - a failed estimate must not read as $0
                # 显示文字：警告：无法估算 `{product}` 在 `{day}` 的费用：`{e}`
                print(f"  WARNING: cost estimate failed for {product} on {day}: {e}")
                # 显示文字：合约定义的费用按未知处理，不按零计。
                print("  Treating the definitions' cost as unknown, not as zero.")
                return float("nan")
    return total


def reduce_definitions(raw: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 每个单腿合约占一行，以合约代码和到期日为键。
    #
    # `raw` 包含来自多份快照的 Databento 合约定义记录，以及请求这些记录时使用的
    # `product` 和 `snapshot_date`。跨期价差合约
    # （`instrument_class` 为 "S"）会被剔除。如果一个合约出现在多份快照中，
    # 就保留最新一份快照中的定义。合约代码不能单独作为键，
    # 因为一位数的年份代码每十年就会重复。
    """One row per outright contract, keyed by symbol and expiration.

    `raw` is Databento definition records from several snapshots, with the
    `product` and `snapshot_date` they were requested under. Calendar spreads
    (`instrument_class` "S") are dropped. A contract listed in several snapshots
    keeps its definition from the latest one. Symbol alone is not a key: a
    one-digit year code repeats every decade.
    """
    return (
        raw.filter(pl.col("instrument_class") == "F")
        .sort("snapshot_date", descending=True)
        .unique(subset=["product", "symbol", "expiration"], keep="first")
        .select(
            "product",
            "symbol",
            "expiration",
            pl.col("unit_of_measure_qty").cast(pl.Float64).alias("multiplier"),
            pl.col("min_price_increment").cast(pl.Float64).alias("tick_size"),
            pl.col("unit_of_measure").cast(pl.String).alias("unit"),
        )
        .sort("product", "expiration")
    )


def download_definitions(client, config: IndividualConfig, products: list[str]) -> pl.DataFrame:
    # 中文说明
    # 获取各品种历年的合约定义快照，并整理为每个单腿合约一条记录。
    """Fetch every product's yearly definition snapshots and reduce them."""
    snapshots = []
    for product in products:
        for day in snapshot_dates(config):
            start, end = _snapshot_window(day)
            data = client.timeseries.get_range(
                dataset=config.dataset,
                symbols=[parent_symbol(product)],
                schema="definition",
                start=start,
                end=end,
                stype_in="parent",
            )
            df = pl.from_pandas(data.to_df().reset_index())
            if df.is_empty():
                continue
            snapshots.append(
                df.select(
                    "symbol",
                    "instrument_class",
                    "expiration",
                    "unit_of_measure_qty",
                    "min_price_increment",
                    "unit_of_measure",
                ).with_columns(pl.lit(product).alias("product"), pl.lit(day).alias("snapshot_date"))
            )

    if not snapshots:
        msg = f"Databento returned no definitions for {products}"
        raise SystemExit(msg)
    definitions = reduce_definitions(pl.concat(snapshots))
    empty = set(products) - set(definitions["product"].unique())
    if empty:
        msg = f"No outright contract definitions for {sorted(empty)}"
        raise SystemExit(msg)
    return definitions


def download_product(client, config: IndividualConfig, product: str, path: Path) -> int:
    # 中文说明
    # 获取一个品种的各合约数据并写入 Parquet 文件。返回行数。
    """Fetch one product's contracts and write the parquet. Returns row count."""
    data = client.timeseries.get_range(
        dataset=config.dataset,
        symbols=[parent_symbol(product)],
        schema=config.schema,
        start=config.product_start(product),
        end=config.product_end(product),
        stype_in=config.stype_in,
    )

    df = pl.from_pandas(data.to_df().reset_index())

    # to_df() 将索引命名为 ts_event，而加载器和笔记本要求索引名为
    # `timestamp`。
    if "ts_event" in df.columns:
        df = df.rename({"ts_event": "timestamp"})

    # 每个合约都有自己的 `symbol`，长度各异。笔记本使用 instrument_id
    # 分组。保留随附数据文件中的各列及其原有顺序，
    # 以便将重新下载的数据与学生手头的数据进行比较。
    keep = [
        "timestamp",
        "rtype",
        "publisher_id",
        "instrument_id",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]
    missing = [c for c in keep if c not in df.columns]
    if missing:
        msg = f"{product}: Databento response is missing {missing}; got {df.columns}"
        raise SystemExit(msg)

    df = df.select(keep).with_columns(pl.lit(product).alias("product"))
    df = df.sort(["timestamp", "instrument_id"])

    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path, compression="zstd")
    return df.height


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--product",
        "-p",
        action="append",
        dest="products",
        help="Product(s) to download (can repeat). Default: all in the config",
    )
    parser.add_argument("--start-date", default=None, help="Override start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", default=None, help="Override end date (YYYY-MM-DD)")
    parser.add_argument(
        "--max-cost",
        type=float,
        default=None,
        metavar="USD",
        help="Refuse to download if the estimate exceeds this",
    )
    parser.add_argument(
        "--estimate",
        "--estimate-only",
        "-e",
        action="store_true",
        help="Print the cost estimate and stop",
    )
    parser.add_argument(
        "--dry-run", "-n", action="store_true", help="Show what would be downloaded"
    )
    parser.add_argument(
        "--force", "-f", action="store_true", help="Re-download even if the file exists"
    )
    parser.add_argument(
        "--definitions",
        action="store_true",
        help="Download the contract definitions file instead of the price bars",
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to config YAML")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override the data directory")
    args = parser.parse_args()

    config_path = args.config or get_config_path()
    if not config_path.exists():
        # 显示文字：错误：找不到配置文件：`{config_path}`
        print(f"ERROR: config not found: {config_path}")
        return 1

    config = IndividualConfig.load(config_path)
    if args.start_date:
        config.start = args.start_date
    if args.end_date:
        config.end = args.end_date
    if config.start > config.end:
        # 显示文字：错误：时间窗口的起始日晚于结束日：`{config.start}` 至 `{config.end}`
        print(f"ERROR: the window starts after it ends: {config.start} to {config.end}")
        return 1

    products = args.products or list(config.products)
    unknown = [p for p in products if p not in config.products]
    if unknown:
        # 显示文字：错误：以下品种未列入配置文件的单合约下载品种列表：`{unknown}`
        print(f"ERROR: not in the config's individual products: {unknown}")
        print(f"Available: {list(config.products)}")
        return 1

    data_dir = resolve_data_dir(args.data_dir)

    if args.definitions:
        defs_path = definitions_path(data_dir)
        existing = pl.read_parquet(defs_path) if defs_path.exists() else None
        have = (
            []
            if existing is None or args.force
            else [p for p in products if p in set(existing["product"])]
        )
        for product in have:
            # 显示文字：`{product}`：`{defs_path}` 中已有合约定义（使用 --force 可重新下载）
            print(f"  {product}: definitions already in {defs_path} (--force to redo)")
        todo = [p for p in products if p not in have]
        if not todo:
            # 显示文字：无需执行任何操作。
            print("\nNothing to do.")
            return 0
        # 显示文字：待下载：`{', '.join(todo)}` 的合约定义
        print(f"\nTo download: contract definitions for {', '.join(todo)}")
        # 显示文字：快照日期：`{', '.join(snapshot_dates(config))}`
        print(f"  snapshots on {', '.join(snapshot_dates(config))}")
    else:
        todo, have = [], []
        for product in products:
            path = output_path(data_dir, config, product)
            (have if path.exists() and not args.force else todo).append(product)

        for product in have:
            path = output_path(data_dir, config, product)
            # 显示文字：`{product}`：文件已存在于 `{path}`（使用 --force 可重新下载）
            print(f"  {product}: already at {path} (--force to redo)")

        if not todo:
            print("\nNothing to do.")
            return 0

        # 显示文字：待下载：`{', '.join(todo)}`
        print(f"\nTo download: {', '.join(todo)}")
        for product in todo:
            print(
                f"  {product}  {parent_symbol(product)}  {config.schema}  "
                f"{config.product_start(product)} to {config.product_end(product)}"
            )

    if args.dry_run:
        # 显示文字：--dry-run：在发出任何请求前停止。
        print("\n--dry-run: stopping before any request.")
        return 0

    if not os.environ.get("DATABENTO_API_KEY"):
        # 显示文字：错误：尚未设置 DATABENTO_API_KEY。请在 .env 文件或环境变量中设置它。
        print("\nERROR: DATABENTO_API_KEY is not set. Put it in .env or the environment.")
        return 1

    try:
        import databento as db

        patch_databento_symbology()
        client = db.Historical()
    except Exception as e:  # noqa: BLE001
        # 显示文字：错误：无法初始化 Databento 客户端：`{e}`
        print(f"ERROR: could not initialize the Databento client: {e}")
        return 1

    estimate = estimate_definitions_cost if args.definitions else estimate_cost
    cost = estimate(client, config, todo)
    if cost != cost:  # NaN：至少有一次费用估算失败
        # 显示文字：缺少费用估算，拒绝下载。
        print("\nRefusing to download without a cost estimate.")
        return 1

    if args.estimate:
        databento_estimate_only_notice(cost)
        return 0

    if args.max_cost is not None and cost > args.max_cost:
        # 显示文字：预估费用 $`{cost:.2f}` 超过 --max-cost 设定的上限 $`{args.max_cost:.2f}`。不执行下载。
        print(f"\nEstimated ${cost:.2f} exceeds --max-cost ${args.max_cost:.2f}. Not downloading.")
        # 显示文字：请提高 --max-cost，或使用 --product / --start-date / --end-date 缩小下载范围。
        print("Raise --max-cost, or narrow it with --product / --start-date / --end-date.")
        return 1

    if not databento_acknowledge(cost, force=args.force):
        print("Cancelled.")
        return 0

    if args.definitions:
        # 显示文字：正在下载合约定义 ...
        print("\nDownloading contract definitions ...")
        definitions = download_definitions(client, config, todo)
        # 显示文字：`{', '.join(todo)}` 共计 `{definitions.height:,}` 个合约
        print(f"  {definitions.height:,} contracts for {', '.join(todo)}")
        if existing is not None:
            # 保留其他品种的合约定义，替换本次下载品种对应的数据行。
            kept = existing.filter(~pl.col("product").is_in(todo))
            definitions = pl.concat(
                [kept, definitions.select(kept.columns)], how="vertical_relaxed"
            )
            definitions = definitions.sort("product", "expiration")
        defs_path.parent.mkdir(parents=True, exist_ok=True)
        definitions.write_parquet(defs_path, compression="zstd")
        print(f"  {definitions.height:,} contracts -> {defs_path}")
    else:
        for product in todo:
            path = output_path(data_dir, config, product)
            print(f"\nDownloading {product} ...")
            rows = download_product(client, config, product, path)
            print(f"  {rows:,} rows -> {path}")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
