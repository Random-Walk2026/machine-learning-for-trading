#!/usr/bin/env python3
# 中文说明
# 从 Databento 下载期货数据
#
# 按配置幂等下载 CME 期货连续合约数据。
#
# 功能：
# - 从 config/cme_futures.yaml 读取配置
# - 按品种/年份进行 Hive 分区存储，便于增量更新
# - 自动检测已有数据，避免重复下载
# - 支持扩充数据（读者以后可添加其他年份的数据）
#
# 用法：
#     # 仅估算费用（不下载）
#     python cme_futures.py --estimate
#
#     # 下载配置中的所有品种（幂等）
#     python cme_futures.py
#
#     # 下载指定品种
#     python cme_futures.py --product ES --product NQ
#
#     # 下载扩展品种（加密货币等）
#     python cme_futures.py --extension
#
#     # 模拟运行（显示将要下载的内容）
#     python cme_futures.py --dry-run
#
#     # 强制重新下载指定年份的数据
#     python cme_futures.py --product ES --year 2024 --force
#
# 作者：ML4T 第三版
"""
Download Futures Data from Databento

Config-driven, idempotent download of CME futures continuous contracts.

Features:
- Reads configuration from config/cme_futures.yaml
- Hive-partitioned storage by product/year for easy incremental updates
- Automatic detection of existing data to avoid re-downloading
- Support for extending data (readers can add years later)

Usage:
    # Estimate cost only (no download)
    python cme_futures.py --estimate

    # Download all products from config (idempotent)
    python cme_futures.py

    # Download specific products
    python cme_futures.py --product ES --product NQ

    # Download extension products (crypto, etc.)
    python cme_futures.py --extension

    # Dry run (show what would be downloaded)
    python cme_futures.py --dry-run

    # Force re-download specific years
    python cme_futures.py --product ES --year 2024 --force

Author: ML4T Third Edition
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from utils.downloading import (
    databento_acknowledge,
    databento_estimate_only_notice,
    patch_databento_symbology,
    resolve_data_dir,
)

# ============================================================================
# 配置
# ============================================================================


@dataclass
class FuturesConfig:
    # 中文说明
    # 来自 YAML 的期货数据下载配置。
    """Futures download configuration from YAML."""

    dataset: str
    schema: str
    roll_type: str
    tenors: list[int]
    default_start: str
    default_end: str
    products: dict[str, dict[str, Any]]
    extension_products: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def load(cls, config_path: Path) -> FuturesConfig:
        # 中文说明
        # 从 YAML 文件加载配置。
        """Load configuration from YAML file."""
        with open(config_path) as f:
            data = yaml.safe_load(f)

        return cls(
            dataset=data["dataset"],
            schema=data["schema"],
            roll_type=data["roll_type"],
            tenors=data["tenors"],
            default_start=data["default_start"],
            default_end=data["default_end"],
            products=data.get("products", {}),
            extension_products=data.get("extension_products", {}),
        )

    def get_product_start(self, product: str) -> str:
        # 中文说明
        # 获取品种的起始日期（采用配置中的品种起始日期或默认值）。
        """Get start date for a product (from config or default)."""
        if product in self.products:
            return self.products[product].get("start", self.default_start)
        if product in self.extension_products:
            return self.extension_products[product].get("start", self.default_start)
        return self.default_start

    def get_all_products(self, include_extension: bool = False) -> list[str]:
        # 中文说明
        # 获取待下载的品种列表。
        """Get list of products to download."""
        products = list(self.products.keys())
        if include_extension:
            products.extend(self.extension_products.keys())
        return products


def get_config_path() -> Path:
    # 中文说明
    # 获取配置文件的路径。
    """Get path to config file."""
    return Path(__file__).parent / "config.yaml"


# ============================================================================
# Hive 分区辅助函数
# ============================================================================


def get_hive_base_path(data_dir: Path) -> Path:
    # 中文说明
    # 获取采用 Hive 分区存储的期货数据的根路径。
    """Get base path for Hive-partitioned futures data."""
    return data_dir / "futures" / "market" / "continuous" / "hourly"


def get_partition_path(data_dir: Path, product: str, year: int) -> Path:
    # 中文说明
    # 获取指定分区的路径。
    """Get path to a specific partition."""
    return get_hive_base_path(data_dir) / f"product={product}" / f"year={year}" / "data.parquet"


def get_contract_symbols_path(data_dir: Path) -> Path:
    # 中文说明
    # 读取连续合约 K 线时所用的合约 ID 与交易代码映射表的路径。
    """Path to the instrument-id-to-ticker table the continuous bars are read with."""
    return data_dir / "futures" / "market" / "continuous" / "contract_symbols.parquet"


def write_contract_symbols(data_dir: Path, dataset: str) -> int:
    # 中文说明
    # 查出小时 K 线中每个合约 ID 对应的交易代码，并写入映射表。
    #
    # 连续合约 K 线按成交量对合约排序，因此只能通过交易代码确定
    # 每根 K 线对应哪个合约，以及该合约何时到期。查询不收费。返回成功解析的
    # 合约 ID 数量。
    """Resolve every instrument id in the hourly bars to its ticker and write the table.

    The continuous bars rank contracts by volume, so the ticker is the only record of which
    contract a bar holds and when it expires. The lookup is not billed. Returns the number
    of ids resolved.
    """
    from data.futures.contracts import resolve_contract_symbols

    bars = pl.scan_parquet(
        get_hive_base_path(data_dir) / "product=*" / "year=*" / "data.parquet",
        hive_partitioning=True,
    )
    span = bars.select(
        pl.col("instrument_id").unique().implode().alias("ids"),
        pl.col("timestamp").min().dt.date().alias("start"),
        (pl.col("timestamp").max().dt.date() + timedelta(days=1)).alias("end"),
    ).collect()
    ids = span["ids"][0].to_list()
    symbols = resolve_contract_symbols(ids, span["start"][0], span["end"][0], dataset=dataset)
    path = get_contract_symbols_path(data_dir)
    symbols.write_parquet(path)
    # 显示文字：合约代码：`{len(ids):,}` 个合约 ID -> `{path}`
    print(f"Contract symbols: {len(ids):,} instrument ids -> {path}")
    return len(ids)


def list_existing_years(data_dir: Path, product: str) -> list[int]:
    # 中文说明
    # 列出指定品种已有数据的年份。
    """List years with existing data for a product."""
    product_dir = get_hive_base_path(data_dir) / f"product={product}"
    if not product_dir.exists():
        return []

    years = []
    for year_dir in product_dir.iterdir():
        if year_dir.is_dir() and year_dir.name.startswith("year="):
            try:
                year = int(year_dir.name.split("=")[1])
                # 确认数据文件存在
                if (year_dir / "data.parquet").exists():
                    years.append(year)
            except ValueError:
                continue

    return sorted(years)


def get_year_coverage(
    data_dir: Path, product: str, year: int
) -> tuple[datetime | None, datetime | None, int]:
    # 中文说明
    # 获取指定年份分区的日期范围和行数。
    #
    # 返回值：
    #     (min_date, max_date, row_count)，若分区不存在则返回 (None, None, 0)
    """
    Get date range and row count for a specific year partition.

    Returns:
        (min_date, max_date, row_count) or (None, None, 0) if not exists
    """
    partition_path = get_partition_path(data_dir, product, year)
    if not partition_path.exists():
        return None, None, 0

    try:
        stats = (
            pl.scan_parquet(partition_path)
            .select(
                pl.col("timestamp").min().alias("min_date"),
                pl.col("timestamp").max().alias("max_date"),
                pl.len().alias("rows"),
            )
            .collect()
        )

        if stats.height == 0:
            return None, None, 0

        return stats["min_date"][0], stats["max_date"][0], stats["rows"][0]
    except Exception:
        return None, None, 0


# ============================================================================
# 数据覆盖情况分析
# ============================================================================


@dataclass
class YearStatus:
    # 中文说明
    # 单个年份分区的状态。
    """Status of a single year partition."""

    year: int
    exists: bool
    rows: int
    min_date: datetime | None
    max_date: datetime | None
    complete: bool  # 数据是否覆盖至年末（若为当前年份，则覆盖至 end_date）


@dataclass
class ProductCoverage:
    # 中文说明
    # 单个品种的数据覆盖情况。
    """Coverage status for a product."""

    product: str
    config_start: str
    config_end: str
    years: dict[int, YearStatus]
    years_to_download: list[int]


def analyze_product_coverage(
    data_dir: Path,
    product: str,
    config: FuturesConfig,
    end_date: str,
) -> ProductCoverage:
    # 中文说明
    # 分析单个品种的数据覆盖情况。
    """Analyze coverage for a single product."""
    start_date = config.get_product_start(product)
    start_year = int(start_date[:4])
    end_year = int(end_date[:4])

    years = {}
    years_to_download = []

    for year in range(start_year, end_year + 1):
        min_date, max_date, rows = get_year_coverage(data_dir, product, year)

        if rows == 0:
            # 该年份没有数据
            years[year] = YearStatus(
                year=year,
                exists=False,
                rows=0,
                min_date=None,
                max_date=None,
                complete=False,
            )
            years_to_download.append(year)
        else:
            # 检查该年份的数据是否完整
            # 对于过去年份，若最后一条数据距 12 月 31 日不超过 5 天，即视为完整
            # （考虑到节假日、周末和交易所休市的情况）
            # 对于当前年份或截止年份，以 end_date 为基准，按相同的容差检查
            if year == end_year:
                year_end = datetime.strptime(end_date, "%Y-%m-%d")
            else:
                year_end = datetime(year, 12, 31)

            # 检查完整性时允许 5 天的容差（考虑到 12 月 31 日逢节假日等情况）
            complete = (
                max_date is not None and max_date.date() >= (year_end - timedelta(days=5)).date()
            )

            years[year] = YearStatus(
                year=year,
                exists=True,
                rows=rows,
                min_date=min_date,
                max_date=max_date,
                complete=complete,
            )

            if not complete:
                years_to_download.append(year)

    return ProductCoverage(
        product=product,
        config_start=start_date,
        config_end=end_date,
        years=years,
        years_to_download=years_to_download,
    )


# ============================================================================
# 费用估算
# ============================================================================


def estimate_cost(config: FuturesConfig, products: list[str]) -> float | None:
    # 中文说明
    # 估算 `download_full_product` 实际发出的请求所产生的费用。
    #
    # 每个品种调用一次 API，覆盖从 `get_product_start(product)` 到
    # `config.default_end` 的整个时段，恰好与 `download_full_product`
    # 请求的范围一致。如果某个品种已有部分数据，只按缺失的*年份*估算就会低估费用，
    # 因为下载函数不接受年份列表，
    # 而是一次调用就重新请求该品种的整个时段。因此，`--years`
    # 只能筛选要下载的品种，无法缩小每个品种的下载范围，
    # 也就无法降低单个品种的下载费用。
    #
    # 返回值：
    #     以美元计的预估费用，若无法确定则返回 None。None
    #     表示费用未知，并非免费，调用方不得将其视为 0。
    """
    Estimate the cost of the requests `download_full_product` will actually make.

    One API call per product covering `get_product_start(product)` to
    `config.default_end`, which is exactly the range `download_full_product`
    requests. Estimating the missing *years* instead would understate the bill
    whenever a product is partially present, because the download does not take
    a year list: it re-requests the product's whole range in one call. `--years`
    therefore selects which products are downloaded, not how much of each, and
    cannot lower the price.

    Returns:
        Estimated cost in USD, or None if it could not be established. None
        means unknown, not free - callers must not read it as 0.
    """
    try:
        import databento as db

        client = db.Historical()
    except Exception as e:
        # 显示文字：警告：无法初始化 Databento 客户端：`{e}`
        print(f"Warning: could not initialize the Databento client: {e}")
        return None

    total_cost = 0.0

    for product in products:
        symbols = [f"{product}.{config.roll_type}.{pos}" for pos in config.tenors]
        start = config.get_product_start(product)
        end = config.default_end

        try:
            total_cost += client.metadata.get_cost(
                dataset=config.dataset,
                symbols=symbols,
                schema=config.schema,
                start=start,
                end=end,
                stype_in="continuous",
            )
        except Exception as e:
            # 显示文字：警告：`{product}`（`{start}` 至 `{end}`）的费用估算失败：`{e}`
            print(f"Warning: cost estimation failed for {product} ({start} to {end}): {e}")
            return None

    return total_cost


# ============================================================================
# 下载函数
# ============================================================================


def download_full_product(
    product: str,
    config: FuturesConfig,
    data_dir: Path,
    dry_run: bool = False,
) -> tuple[int, str]:
    # 中文说明
    # 一次 API 调用即可下载指定品种整个日期范围内的数据，然后按 Hive 格式分区。
    #
    # 由于减少了 API 调用开销，这种方式的效率是逐年下载的 ~15x。
    #
    # 返回值：
    #     (rows_downloaded, status_message)
    """
    Download FULL date range for a product in ONE API call, then partition to Hive format.

    This is ~15x more efficient than year-by-year downloads due to reduced API overhead.

    Returns:
        (rows_downloaded, status_message)
    """
    import databento as db

    start_date = config.get_product_start(product)
    end_date = config.default_end

    if dry_run:
        return 0, f"[DRY RUN] Would download {product}: {start_date} to {end_date}"

    # 构造连续合约代码
    symbols = [f"{product}.{config.roll_type}.{pos}" for pos in config.tenors]

    try:
        client = db.Historical()
        # 显示文字：正在下载 `{product}`（`{start_date}` 至 `{end_date}`）...
        print(f"    Downloading {product} ({start_date} to {end_date})...", flush=True)

        data = client.timeseries.get_range(
            dataset=config.dataset,
            symbols=symbols,
            schema=config.schema,
            start=start_date,
            end=end_date,
            stype_in="continuous",
        )

        # 修复 databento 0.72.0 的代码映射错误，然后通过 Parquet 转换数据
        patch_databento_symbology()
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        data.to_parquet(tmp_path)
        df_pl = pl.read_parquet(tmp_path)
        tmp_path.unlink()

        if df_pl.height == 0:
            return 0, f"No data returned for {product}"

        # Databento 返回 ts_event，将其重命名为标准列名 timestamp
        if "ts_event" in df_pl.columns:
            df_pl = df_pl.rename({"ts_event": "timestamp"})

        # 确定交易代码列（databento 根据处理路径使用 'asset' 或 'symbol'）
        sym_col = (
            "asset" if "asset" in df_pl.columns else "symbol" if "symbol" in df_pl.columns else None
        )

        # 添加 product 列（使用简洁的品种代码，例如 "GF"）
        df_pl = df_pl.with_columns(pl.lit(product).alias("product"))

        # 从连续合约代码中提取合约序位 tenor（例如 GF.v.0 -> 0）
        if sym_col:
            df_pl = df_pl.with_columns(
                pl.col(sym_col)
                .str.extract(rf"\.{config.roll_type}\.(\d+)$", 1)
                .cast(pl.Int8)
                .alias("tenor")
            )

        # 选择输出列（按标准数据模式）
        keep_cols = [
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "rtype",
            "publisher_id",
            "instrument_id",
            "tenor",
            "product",
        ]
        df_pl = df_pl.select([c for c in keep_cols if c in df_pl.columns])

        # 从时间戳中提取年份并按 Hive 格式分区
        df_pl = df_pl.with_columns(pl.col("timestamp").dt.year().alias("year"))

        total_rows = df_pl.height
        years_written = 0

        # 写入 Hive 分区
        for year in df_pl["year"].unique().sort().to_list():
            year_data = df_pl.filter(pl.col("year") == year)
            output_path = get_partition_path(data_dir, product, year)
            output_path.parent.mkdir(parents=True, exist_ok=True)

            # 若已有数据，则与其合并
            if output_path.exists():
                existing = pl.read_parquet(output_path)
                common_cols = [c for c in year_data.columns if c in existing.columns]
                year_data = year_data.select(common_cols)
                existing = existing.select(common_cols)
                combined = pl.concat([existing, year_data])
                combined = combined.unique(subset=["timestamp", "tenor"], keep="last").sort(
                    ["timestamp", "tenor"]
                )
                combined.write_parquet(output_path)
            else:
                year_data.sort(["timestamp", "tenor"]).write_parquet(output_path)

            years_written += 1

        return (
            total_rows,
            f"Downloaded {product}: {total_rows:,} rows -> {years_written} year partitions",
        )

    except Exception as e:
        return 0, f"Error downloading {product}: {e}"


def download_product_efficient(
    product: str,
    config: FuturesConfig,
    data_dir: Path,
    dry_run: bool = False,
) -> dict:
    # 中文说明
    # 一次 API 调用即可高效下载一个品种的完整数据。
    #
    # 返回值：
    #     包含统计信息的字典，字段为 downloaded、failed、rows、messages
    """
    Download complete product in ONE API call (efficient).

    Returns:
        dict with stats: downloaded, failed, rows, messages
    """
    rows, msg = download_full_product(product, config, data_dir, dry_run=dry_run)

    stats = {"downloaded": 0, "failed": 0, "rows": 0, "messages": [msg]}

    if rows > 0:
        stats["downloaded"] = 1
        stats["rows"] = rows
    elif "Error" in msg:
        stats["failed"] = 1

    return stats


def download_parallel(
    products_to_download: list[str],
    config: FuturesConfig,
    data_dir: Path,
    workers: int = 4,
    dry_run: bool = False,
) -> dict:
    # 中文说明
    # 采用高效的全时段下载方式，并行下载多个品种。
    #
    # 每个品种只需一次 API 调用即可下载整个日期范围的数据，然后在本地分区。
    # 这种方式的速度是逐年下载的 ~15x。
    #
    # 参数：
    #     products_to_download: 待下载的品种代码列表
    #     config: FuturesConfig 实例
    #     data_dir: 数据目录路径
    #     workers: 并行工作线程数
    #     dry_run: 若为 True，则不实际下载
    #
    # 返回值：
    #     包含汇总统计信息的字典
    """
    Download multiple products in parallel using efficient full-range downloads.

    Each product is downloaded in ONE API call (full date range), then partitioned locally.
    This is ~15x faster than year-by-year downloads.

    Args:
        products_to_download: list of product symbols to download
        config: FuturesConfig instance
        data_dir: data directory path
        workers: number of parallel workers
        dry_run: if True, don't actually download

    Returns:
        dict with aggregate stats
    """
    total_stats = {"downloaded": 0, "failed": 0, "rows": 0, "products_done": 0}
    total_products = len(products_to_download)

    if not products_to_download:
        # 显示文字：没有需要下载的品种。
        print("No products to download.")
        return total_stats

    # 显示文字：正在下载 `{total_products}` 个品种，并行工作线程数为 `{workers}`...
    print(f"\nDownloading {total_products} products with {workers} parallel workers...")
    # 显示文字：（采用高效的全时段下载方式，每个品种调用 1 次 API）
    print("(Using efficient full-range downloads - 1 API call per product)")
    print()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        # 采用高效下载方式提交所有品种的下载任务
        futures = {
            executor.submit(download_product_efficient, product, config, data_dir, dry_run): product
            for product in products_to_download
        }

        # 每个任务完成后即处理其结果
        for future in as_completed(futures):
            product = futures[future]
            try:
                result = future.result()
                total_stats["downloaded"] += result["downloaded"]
                total_stats["failed"] += result["failed"]
                total_stats["rows"] += result["rows"]
                total_stats["products_done"] += 1

                # 打印进度
                print(
                    f"[{total_stats['products_done']}/{total_products}] {product}: "
                    f"{result['rows']:,} rows"
                )

                # 逐条打印消息
                for msg in result["messages"]:
                    print(f"  {msg}")

            except Exception as e:
                # 显示文字：[错误] `{product}`：`{e}`
                print(f"[ERROR] {product}: {e}")
                total_stats["failed"] += 1
                total_stats["products_done"] += 1

    return total_stats


# ============================================================================
# 主程序
# ============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Download futures data from Databento (config-driven)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Check coverage and estimate cost
    python cme_futures.py --estimate

    # Download all products from config (idempotent)
    python cme_futures.py

    # Download specific products
    python cme_futures.py --product ES --product NQ

    # Download extension products (crypto, etc.)
    python cme_futures.py --extension

    # Dry run (show what would be downloaded)
    python cme_futures.py --dry-run

    # Force re-download specific years
    python cme_futures.py --product ES --year 2024 --force

    # Rewrite only the instrument-id-to-ticker table (no data billed)
    python cme_futures.py --symbology-only
        """,
    )

    # 品种选择
    parser.add_argument(
        "--product",
        "-p",
        action="append",
        dest="products",
        help="Specific product(s) to download (can repeat). Default: all from config",
    )
    parser.add_argument(
        "--extension",
        "-x",
        action="store_true",
        help="Include extension products (crypto, SOFR, etc.)",
    )

    # 年份选择
    parser.add_argument(
        "--year",
        "-y",
        action="append",
        type=int,
        dest="years",
        help="Specific year(s) to download (can repeat). Default: all needed",
    )

    # 覆盖日期设置
    parser.add_argument(
        "--start-date",
        default=None,
        help="Override the per-product start date from config (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--end-date",
        default=None,
        help="Override end date from config (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--max-cost",
        type=float,
        default=None,
        metavar="USD",
        help="Refuse to download if the estimate exceeds this (data/download_all.py passes 125)",
    )

    # 选项
    parser.add_argument(
        "--estimate",
        "--estimate-only",
        "-e",
        action="store_true",
        help="Only estimate costs, don't download",
    )
    parser.add_argument(
        "--dry-run",
        "-n",
        action="store_true",
        help="Show what would be downloaded without downloading",
    )
    parser.add_argument(
        "--force",
        "-f",
        action="store_true",
        help="Force re-download even if data exists",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to config YAML (default: config/cme_futures.yaml)",
    )
    parser.add_argument(
        "--symbology-only",
        action="store_true",
        help="Only (re)write the instrument-id-to-ticker table for the bars on disk (free)",
    )
    parser.add_argument(
        "--parallel",
        "-j",
        type=int,
        default=1,
        metavar="N",
        help="Number of parallel download workers (default: 1 = sequential)",
    )

    args = parser.parse_args()

    # 加载配置
    config_path = args.config or get_config_path()
    if not config_path.exists():
        # 显示文字：错误：找不到配置文件：`{config_path}`
        print(f"ERROR: Config file not found: {config_path}")
        return 1

    config = FuturesConfig.load(config_path)

    # 获取数据目录
    data_dir = resolve_data_dir(None)

    if args.symbology_only:
        write_contract_symbols(data_dir, config.dataset)
        return 0

    # 确定要处理的品种
    if args.products:
        products = args.products
    else:
        products = config.get_all_products(include_extension=args.extension)

    # 覆盖截止日期时，需直接将 config.default_end 提前，而不只是缩短
    # 覆盖情况报告所分析的时段。`download_full_product` 直接读取 default_end，
    # 因此，如果这里只设置局部变量 `end_date`，就只会缩小报告范围，
    # 实际请求和计费仍会覆盖整个时段。
    if args.end_date:
        config.default_end = min(config.default_end, args.end_date)
    end_date = config.default_end

    # 覆盖起始日期时，每个品种都取较晚的起始日期，
    # 以免对上市较晚的品种请求其尚无数据的时段。
    if args.start_date:
        config.default_start = max(config.default_start, args.start_date)
        for table in (config.products, config.extension_products):
            for spec in table.values():
                if "start" in spec:
                    spec["start"] = max(spec["start"], args.start_date)

    print("=" * 70)
    # 显示文字：DATABENTO 期货数据下载（配置驱动）
    print("DATABENTO FUTURES DOWNLOAD (Config-Driven)")
    print("=" * 70)
    print(f"Config: {config_path}")
    # 显示文字：数据目录：`{data_dir}`
    print(f"Data directory: {data_dir}")
    # 显示文字：数据集：`{config.dataset}` | 数据模式：`{config.schema}`
    print(f"Dataset: {config.dataset} | Schema: {config.schema}")
    # 显示文字：换月方式：`{config.roll_type}` | 合约序位：`{config.tenors}`
    print(f"Roll type: {config.roll_type} | Tenors: {config.tenors}")
    print(
        f"Products: {len(products)} ({', '.join(products[:5])}{'...' if len(products) > 5 else ''})"
    )
    # 显示文字：日期范围：从各品种的起始日期至 `{end_date}`
    print(f"Date range: (per-product start) to {end_date}")
    print()

    # 分析每个品种的数据覆盖情况
    print("=" * 70)
    print("COVERAGE ANALYSIS")
    print("=" * 70)

    coverage_by_product: dict[str, ProductCoverage] = {}
    years_to_download: dict[str, list[int]] = {}

    for product in products:
        cov = analyze_product_coverage(data_dir, product, config, end_date)
        coverage_by_product[product] = cov

        # 若指定了年份，则按年份筛选
        if args.years:
            years_needed = [y for y in args.years if y in cov.years_to_download or args.force]
        elif args.force:
            # 强制下载范围内所有年份的数据
            start_year = int(config.get_product_start(product)[:4])
            end_year = int(end_date[:4])
            years_needed = list(range(start_year, end_year + 1))
        else:
            years_needed = cov.years_to_download

        years_to_download[product] = years_needed

    # 数据覆盖情况汇总
    total_years_needed = sum(len(years) for years in years_to_download.values())
    products_needing_update = [p for p, years in years_to_download.items() if years]

    # 显示文字：需要更新的品种数：`{len(products_needing_update)}`/`{len(products)}`
    print(f"Products needing updates: {len(products_needing_update)}/{len(products)}")
    # 显示文字：待下载的年份分区总数：`{total_years_needed}`
    print(f"Total year-partitions to download: {total_years_needed}")
    print()

    if products_needing_update:
        # 显示文字：需要补充数据的品种：
        print("Products needing data:")
        for product in products_needing_update[:10]:
            years = years_to_download[product]
            cov = coverage_by_product[product]
            existing_years = [y for y, s in cov.years.items() if s.exists]
            # 显示文字：`{product}`：所需年份 `{years}`（已有年份：`{existing_years or 'none'}`）
            print(f"  {product}: need {years} (have: {existing_years or 'none'})")
        if len(products_needing_update) > 10:
            # 显示文字：... 另有 `{len(products_needing_update) - 10}` 个品种
            print(f"  ... and {len(products_needing_update) - 10} more")
    else:
        # 显示文字：所有品种的数据均为最新！
        print("All products are up to date!")
        if not args.force:
            # 显示文字：如仍需重新下载，请使用 --force。
            print("Use --force to re-download anyway.")
            if not get_contract_symbols_path(data_dir).exists():
                write_contract_symbols(data_dir, config.dataset)
            return 0

    # 费用估算：每次下载前都必须先估算费用。对实际请求的每个品种，
    # 按该请求覆盖的整个时段估算费用，
    # 确保显示的金额、用户确认的金额
    # 与实际收取的金额一致。
    print()
    # 显示文字：正在估算下载费用...
    print("Estimating download cost...")
    # 显示文字：按每个品种截至 `{config.default_end}` 的整个时段估算，--years 不会缩短该时段
    print(f"  full range per product, through {config.default_end} - --years does not narrow it")
    cost = estimate_cost(config, products_needing_update)

    # 费用未知时，所有付费操作都会停止，但 --dry-run 和 --estimate 都不产生费用，
    # 也是失败消息提示使用的选项，
    # 因此仍可运行，只将费用报告为未知。
    unknown = "unknown (estimate failed)" if cost is None else f"${cost:.2f}"

    if args.estimate:
        if cost is None:
            # 显示文字：预估费用：`{unknown}`。请检查 DATABENTO_API_KEY。
            print(f"\nEstimated cost: {unknown}. Check DATABENTO_API_KEY.")
            return 1
        databento_estimate_only_notice(cost)
        return 0

    if args.dry_run:
        # 显示文字：[模拟运行] 预估费用：`{unknown}`
        print(f"\n[DRY RUN] Estimated cost: {unknown}")
        # 显示文字：[模拟运行] 实际运行时将下载上列品种的数据。
        print("[DRY RUN] Would download the products listed above.")
        return 0

    if cost is None:
        # 显示文字：无法确定费用。费用未知，已拒绝启动付费下载。
        print("\nCould not establish the cost. Refusing to start a paid download blind.")
        # 显示文字：请检查 DATABENTO_API_KEY 后重新运行。使用 --dry-run 可查看将请求哪些数据。
        print("Check DATABENTO_API_KEY and re-run; use --dry-run to see what would be requested.")
        return 1

    if args.max_cost is not None and cost > args.max_cost:
        # 显示文字：预估费用 $`{cost:.2f}` 超过 --max-cost 设定的上限 $`{args.max_cost:.2f}`。不执行下载。
        print(f"\nEstimated ${cost:.2f} exceeds --max-cost ${args.max_cost:.2f}. Not downloading.")
        # 显示文字：请提高 --max-cost 的上限，或使用 --product / --start-date 缩小下载范围。
        print("Raise --max-cost, or narrow it with --product / --start-date.")
        return 1

    # 付费下载前须由用户明确确认
    if not databento_acknowledge(cost, force=args.force):
        print("Download cancelled.")
        return 0

    # 下载
    print()
    print("=" * 70)
    print("DOWNLOADING")
    print("=" * 70)

    if args.parallel > 1:
        # 高效并行下载模式（每个品种调用 1 次 API）
        stats = download_parallel(
            products_needing_update,
            config,
            data_dir,
            workers=args.parallel,
            dry_run=args.dry_run,
        )
    else:
        # 高效顺序下载模式（每个品种调用 1 次 API）
        stats = {"downloaded": 0, "skipped": 0, "failed": 0, "rows": 0}

        for product in products_needing_update:
            result = download_product_efficient(product, config, data_dir, dry_run=args.dry_run)

            if result["rows"] > 0:
                stats["downloaded"] += 1
                stats["rows"] += result["rows"]
            elif result["failed"] > 0:
                stats["failed"] += 1
            else:
                stats["skipped"] += 1

            for msg in result["messages"]:
                print(f"  {msg}")

    # 汇总
    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    # 显示文字：已下载的品种数：`{stats['downloaded']}`
    print(f"Products downloaded: {stats['downloaded']}")
    # 显示文字：总行数：`{stats['rows']:,}`
    print(f"Total rows: {stats['rows']:,}")
    if "skipped" in stats:
        print(f"Skipped: {stats['skipped']}")
    print(f"Failed: {stats['failed']}")

    if stats["downloaded"]:
        write_contract_symbols(data_dir, config.dataset)

    return 0


if __name__ == "__main__":
    exit(main())
