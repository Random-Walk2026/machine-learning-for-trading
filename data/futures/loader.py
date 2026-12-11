# 中文说明
# CME 期货数据加载函数。
"""CME futures loaders."""

from typing import Literal

import polars as pl

from data.exceptions import DataNotFoundError
from utils import ML4T_DATA_PATH
from utils.data_quality import apply_max_symbols


def load_cme_futures(
    products: list[str] | None = None,
    tenors: list[int] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    frequency: str = "daily",
    continuous: bool = True,
    lazy: bool = False,
    max_symbols: int = 0,
) -> pl.DataFrame | pl.LazyFrame:
    # 中文说明
    # 加载 CME 期货数据。
    #
    # 默认加载按交易时段对齐的**日线**（第6章至第21章使用）。
    # 使用 ``frequency="hourly"`` 可加载 Databento 的原始小时线（仅第2章使用）。
    #
    # 数据处理流程::
    #
    #     DataBento API → 小时 OHLCV → 按交易时段对齐的日度 OHLCV
    #     （下载）        frequency="hourly"   frequency="daily"（默认）
    #
    # 日线数据在第2章由
    # ``05_futures_session_aggregation.py`` 一次生成，供后续所有章节使用。
    #
    # 参数：
    #     products: 品种代码（例如 ``["ES", "NQ", "GC"]``）。
    #              若为 None，则加载所有可用品种。
    #     tenors: 合约在各交易时段内的成交量排名（0 = 成交量最大的合约）。
    #         该排名不代表到期顺序。构建期限结构曲线时，应按 ``contract_month`` 排序，
    #         做法见 ``data.futures.contracts.expiry_ordered_curve``。
    #     start_date: 筛选起始日期（YYYY-MM-DD）。
    #     end_date: 筛选结束日期（YYYY-MM-DD）。
    #     frequency: ``"daily"``（默认）加载按交易时段对齐的日线，
    #               ``"hourly"`` 加载 Databento 的原始小时线。
    #     continuous: 若为 True（默认），则加载按成交量换月的连续合约。
    #                若为 False，则加载单个合约的数据。
    #                仅在 ``frequency="hourly"`` 时适用。
    #     lazy: 若为 True，则返回 LazyFrame，以便延迟执行。
    #           仅在 ``frequency="hourly"`` 时适用。
    #     max_symbols: 仅随机选取 N 个品种（0 = 全部）。相同的随机种子产生相同的抽样结果。
    #
    # 返回值：
    #     包含期货价格的 DataFrame。
    #
    #     日线列：session_date, product, tenor, adj_open, adj_high,
    #     adj_low, adj_close, raw_open, raw_high, raw_low, raw_close, cum_ratio,
    #     instrument_id, raw_symbol, contract_month, volume, bar_count,
    #     session_start, session_end。日线数据没有直接命名为
    #     ``close`` 的列：计算收益率 / 动量 / 波动率 /
    #     标签时使用 ``adj_close``（换月时保持连续），计算持有收益 / 期限结构
    #     / 展期收益率 / 名义价值 / 成本时使用 ``raw_close``（当时的实际成交价）；
    #     ``adj_close == raw_close * cum_ratio``。
    #
    #     小时线列：ts_event, product, tenor, open, high, low,
    #     close, volume。（小时线按单个合约记录，未经换月调整，
    #     因此沿用不带前缀的 OHLC 列名。）
    #
    # 示例：
    #     >>> # 日线数据（默认）——大多数笔记本使用日线数据
    #     >>> df = load_cme_futures(products=["ES", "NQ"], tenors=[0])
    #     >>>
    #     >>> # 小时线数据——第2章按交易时段聚合数据的笔记本
    #     >>> df = load_cme_futures(products=["ES"], frequency="hourly")
    """Load CME futures data.

    Default: session-aligned **daily** bars (used by Ch6-Ch21).
    Use ``frequency="hourly"`` for raw Databento hourly bars (Ch2 only).

    Data pipeline::

        DataBento API → hourly OHLCV → session-aligned daily OHLCV
        (download)      frequency="hourly"   frequency="daily" (default)

    The daily data is generated once in Ch2
    (``05_futures_session_aggregation.py``) and consumed by all later chapters.

    Args:
        products: Product codes (e.g., ``["ES", "NQ", "GC"]``).
                 If None, loads all available products.
        tenors: Volume ranks within each session (0 = most traded contract). A rank is
            not an expiry order: order by ``contract_month`` for the curve, as
            ``data.futures.contracts.expiry_ordered_curve`` does.
        start_date: Filter start date (YYYY-MM-DD).
        end_date: Filter end date (YYYY-MM-DD).
        frequency: ``"daily"`` (default) for session-aligned bars, or
                  ``"hourly"`` for raw Databento bars.
        continuous: If True (default), load volume-rolled continuous contracts.
                   If False, load individual contract data.
                   Only applies when ``frequency="hourly"``.
        lazy: If True, return LazyFrame for deferred execution.
              Only applies when ``frequency="hourly"``.
        max_symbols: Limit to N random products (0 = all). Seed-deterministic.

    Returns:
        DataFrame with futures prices.

        Daily columns: session_date, product, tenor, adj_open, adj_high,
        adj_low, adj_close, raw_open, raw_high, raw_low, raw_close, cum_ratio,
        instrument_id, raw_symbol, contract_month, volume, bar_count,
        session_start, session_end. There is no bare
        ``close``: use ``adj_close`` for returns / momentum / volatility /
        labels (roll-continuous) and ``raw_close`` for carry / term structure
        / roll yield / notional / costs (contemporaneous traded levels);
        ``adj_close == raw_close * cum_ratio``.

        Hourly columns: ts_event, product, tenor, open, high, low,
        close, volume. (Hourly bars are per-contract and not roll-adjusted,
        so they keep bare OHLC.)

    Example:
        >>> # Daily data (default) — most notebooks use this
        >>> df = load_cme_futures(products=["ES", "NQ"], tenors=[0])
        >>>
        >>> # Hourly data — Ch2 session aggregation notebook
        >>> df = load_cme_futures(products=["ES"], frequency="hourly")
    """
    if frequency == "daily":
        return _load_cme_futures_daily(products, tenors, start_date, end_date, max_symbols)
    elif frequency == "hourly":
        return _load_cme_futures_hourly(
            products, tenors, start_date, end_date, continuous, lazy, max_symbols
        )
    else:
        msg = f"frequency must be 'daily' or 'hourly', got {frequency!r}"
        raise ValueError(msg)


def list_cme_products(frequency: str = "hourly") -> list[str]:
    # 中文说明
    # 列出本地数据存储中可用的 CME 期货品种代码。
    #
    # 参数：
    #     frequency: ``"hourly"``（默认）列出采用 Hive 分区的连续合约小时线
    #         存储目录（``futures/continuous/hourly/product={P}/``）中的品种；
    #         ``"individual"`` 列出在以下路径存有原始单合约数据文件的品种：
    #         ``futures/individual/{P}/data.parquet``。
    #
    # 返回值：
    #     排序后的品种代码列表（例如 ``["6A", "6B", ..., "ZW"]``）。
    #
    # 异常：
    #     DataNotFoundError: 相关目录不存在时抛出。
    #
    # 示例：
    #     >>> list_cme_products()[:5]
    #     ['6A', '6B', '6C', '6E', '6J']
    """List CME product codes available in the local data store.

    Args:
        frequency: ``"hourly"`` (default) lists products under the Hive-partitioned
            continuous hourly store (``futures/continuous/hourly/product={P}/``);
            ``"individual"`` lists products with raw per-contract files under
            ``futures/individual/{P}/data.parquet``.

    Returns:
        Sorted list of product codes (e.g., ``["6A", "6B", ..., "ZW"]``).

    Raises:
        DataNotFoundError: If the relevant directory is missing.

    Example:
        >>> list_cme_products()[:5]
        ['6A', '6B', '6C', '6E', '6J']
    """
    if frequency == "hourly":
        root = ML4T_DATA_PATH / "futures" / "market" / "continuous" / "hourly"
        if not root.exists():
            raise DataNotFoundError(
                dataset_name="CME Futures Hourly (Continuous Contracts)",
                path=root,
                download_script="data/futures/market/download.py",
                requires_api_key="DATABENTO_API_KEY",
            )
        return sorted(
            p.name.split("=", 1)[1]
            for p in root.iterdir()
            if p.is_dir() and p.name.startswith("product=")
        )
    elif frequency == "individual":
        root = ML4T_DATA_PATH / "futures" / "market" / "individual"
        if not root.exists():
            raise DataNotFoundError(
                dataset_name="CME Futures Individual Contracts",
                path=root,
                download_script="data/futures/market/download.py",
                requires_api_key="DATABENTO_API_KEY",
            )
        return sorted(
            p.name for p in root.iterdir() if p.is_dir() and (p / "data.parquet").exists()
        )
    else:
        msg = f"frequency must be 'hourly' or 'individual', got {frequency!r}"
        raise ValueError(msg)


def _load_cme_futures_daily(
    products: list[str] | None,
    tenors: list[int] | None,
    start_date: str | None,
    end_date: str | None,
    max_symbols: int = 0,
) -> pl.DataFrame:
    # 中文说明
    # 加载按交易时段对齐的 CME 期货日线数据（内部函数）。
    """Load session-aligned daily CME futures (internal)."""
    daily_path = (
        ML4T_DATA_PATH / "futures" / "market" / "continuous" / "daily" / "continuous_daily.parquet"
    )

    if not daily_path.exists():
        raise DataNotFoundError(
            dataset_name="CME Futures Daily (Session-Aligned)",
            path=daily_path,
            instructions=(
                "This dataset is generated from hourly futures data.\n"
                "\n"
                "Step 1 — Generate daily bars from hourly data:\n"
                "  python 02_financial_data_universe/code/05_futures_session_aggregation.py\n"
                "\n"
                "Step 2 — If hourly data is also missing, download it first:\n"
                "  python data/futures/download.py --estimate-only\n"
                "  python data/futures/download.py\n"
                "  (requires DATABENTO_API_KEY in .env)"
            ),
            readme="data/futures/README.md",
        )

    lf = pl.scan_parquet(daily_path)

    if products:
        lf = lf.filter(pl.col("product").is_in(products))
    if tenors is not None:
        lf = lf.filter(pl.col("tenor").is_in(tenors))
    if start_date:
        lf = lf.filter(pl.col("session_date") >= pl.lit(start_date).str.to_date())
    if end_date:
        lf = lf.filter(pl.col("session_date") <= pl.lit(end_date).str.to_date())

    df = lf.collect()
    df = apply_max_symbols(df, max_symbols, symbol_col="product")

    return df.sort(["product", "tenor", "session_date"])


def _load_cme_futures_hourly(
    products: list[str] | None,
    tenors: list[int] | None,
    start_date: str | None,
    end_date: str | None,
    continuous: bool,
    lazy: bool,
    max_symbols: int = 0,
) -> pl.DataFrame | pl.LazyFrame:
    # 中文说明
    # 从采用 Hive 分区的存储中加载 CME 期货小时线数据（内部函数）。
    """Load hourly CME futures from Hive-partitioned storage (internal)."""
    if continuous:
        hive_path = ML4T_DATA_PATH / "futures" / "market" / "continuous" / "hourly"
        if not hive_path.exists():
            raise DataNotFoundError(
                dataset_name="CME Futures Hourly (Continuous Contracts)",
                path=hive_path,
                download_script="data/futures/market/download.py",
                requires_api_key="DATABENTO_API_KEY",
            )

        scan_opts = {
            "hive_partitioning": True,
            "missing_columns": "insert",
            "extra_columns": "ignore",
        }

        if products:
            product_dirs = [
                hive_path / f"product={p}"
                for p in products
                if (hive_path / f"product={p}").exists()
            ]
            if not product_dirs:
                raise DataNotFoundError(
                    dataset_name=f"CME Futures ({', '.join(products)})",
                    path=hive_path,
                    download_script="data/futures/market/download.py",
                    requires_api_key="DATABENTO_API_KEY",
                )
            lf = pl.concat(
                [pl.scan_parquet(str(d / "year=*/data.parquet"), **scan_opts) for d in product_dirs]
            )
        else:
            lf = pl.scan_parquet(str(hive_path / "product=*/year=*/data.parquet"), **scan_opts)

        schema_names = lf.collect_schema().names()
        if "asset" in schema_names and "symbol" not in schema_names:
            lf = lf.with_columns(pl.col("asset").alias("symbol"))
        # 统一时间列：确保 ts_event（用于内部筛选）
        # 和 timestamp（标准模式中的列）均存在
        if "timestamp" in schema_names and "ts_event" not in schema_names:
            lf = lf.with_columns(pl.col("timestamp").alias("ts_event"))
        elif "ts_event" in schema_names and "timestamp" not in schema_names:
            lf = lf.with_columns(pl.col("ts_event").alias("timestamp"))

        if tenors is not None:
            lf = lf.filter(pl.col("tenor").is_in(tenors))

        if start_date:
            lf = lf.filter(
                pl.col("ts_event").dt.date() >= pl.lit(start_date).str.to_date("%Y-%m-%d")
            )

        if end_date:
            lf = lf.filter(pl.col("ts_event").dt.date() <= pl.lit(end_date).str.to_date("%Y-%m-%d"))

        if max_symbols > 0:
            lf = apply_max_symbols(lf, max_symbols, symbol_col="product")

        if lazy:
            return lf
        return lf.collect()

    else:
        individual_dir = ML4T_DATA_PATH / "futures" / "market" / "individual"
        if not individual_dir.exists():
            raise DataNotFoundError(
                dataset_name="CME Futures Individual Contracts",
                path=individual_dir,
                download_script="data/futures/market/download.py",
                requires_api_key="DATABENTO_API_KEY",
            )

        if products is None:
            products = [
                p.name
                for p in individual_dir.iterdir()
                if p.is_dir() and (p / "data.parquet").exists()
            ]

        if not products:
            raise DataNotFoundError(
                dataset_name="CME Futures Individual Contracts",
                path=individual_dir,
                download_script="data/futures/market/download.py",
                requires_api_key="DATABENTO_API_KEY",
            )

        dfs = []
        missing = []
        for product in products:
            path = individual_dir / product / "data.parquet"
            if path.exists():
                df = pl.read_parquet(path)
                if "product" not in df.columns:
                    df = df.with_columns(pl.lit(product).alias("product"))
                dfs.append(df)
            else:
                missing.append(product)

        if missing:
            raise DataNotFoundError(
                dataset_name=f"CME Futures Individual Contracts ({', '.join(missing)})",
                path=individual_dir / missing[0] / "data.parquet",
                download_script="data/futures/market/download.py",
                requires_api_key="DATABENTO_API_KEY",
            )

        result = pl.concat(dfs).sort(["timestamp", "product"])

        if start_date:
            start_dt = pl.lit(start_date).str.to_datetime("%Y-%m-%d")
            result = result.filter(pl.col("timestamp") >= start_dt)
        if end_date:
            end_dt = pl.lit(end_date).str.to_datetime("%Y-%m-%d")
            result = result.filter(pl.col("timestamp") <= end_dt)

        return apply_max_symbols(result, max_symbols, symbol_col="product")


def load_cot(
    products: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 加载 CFTC 交易者持仓报告（COT）数据。
    #
    # 读取 ``data/futures/positioning/cot_download.py`` 为各品种写入的 Parquet 文件，
    # 路径为 ``$ML4T_DATA_PATH/futures/positioning/cot/{PRODUCT}.parquet``，并将这些文件的内容
    # 合并为一个 DataFrame。合并时使用 ``diagonal_relaxed`` 处理
    # 金融期货报告（TFF）与商品期货报告（分类明细报告）之间的
    # 字段结构差异。
    #
    # 参数：
    #     products: 品种代码（例如 ``["ES", "NQ", "CL"]``）。若为 None，
    #              则加载 ``futures/positioning/cot/`` 下所有可用的品种。
    #     start_date: 保留 ``report_date`` >= 此日期（YYYY-MM-DD）的记录。
    #     end_date: 保留 ``report_date`` <= 此日期（YYYY-MM-DD）的记录。
    #
    # 返回值：
    #     DataFrame，列包括 ``product``、``report_type``、
    #     ``report_date``、``open_interest``，以及按交易者类别划分的多头 / 空头 / 净头寸列，
    #     具体列取决于报告类型。金融期货记录包含
    #     ``dealer_*``、``asset_mgr_*``、``lev_money_*``；商品期货记录包含
    #     ``commercial_*``、``managed_money_*``、``swap_*``。
    #
    # 异常：
    #     DataNotFoundError: CoT 目录不存在或缺少所请求品种的
    #         数据时抛出。
    #
    # 示例：
    #     >>> df = load_cot(products=["ES", "NQ"])
    """Load CFTC Commitment of Traders (COT) data.

    Reads per-product parquets written by ``data/futures/positioning/cot_download.py``
    from ``$ML4T_DATA_PATH/futures/positioning/cot/{PRODUCT}.parquet`` and concatenates
    them into a single DataFrame using ``diagonal_relaxed`` to reconcile
    schema differences between financial (TFF) and commodity (disaggregated)
    report types.

    Args:
        products: Product codes (e.g., ``["ES", "NQ", "CL"]``). If None,
                 loads all products available under ``futures/positioning/cot/``.
        start_date: Filter ``report_date`` >= this date (YYYY-MM-DD).
        end_date: Filter ``report_date`` <= this date (YYYY-MM-DD).

    Returns:
        DataFrame with columns including ``product``, ``report_type``,
        ``report_date``, ``open_interest``, plus per-trader long/short/net
        columns that depend on the report type. Financial futures rows carry
        ``dealer_*``, ``asset_mgr_*``, ``lev_money_*``; commodity rows carry
        ``commercial_*``, ``managed_money_*``, ``swap_*``.

    Raises:
        DataNotFoundError: If the CoT directory is missing or the requested
            products are not present.

    Example:
        >>> df = load_cot(products=["ES", "NQ"])
    """
    root = ML4T_DATA_PATH / "futures" / "positioning" / "cot"
    if not root.exists():
        raise DataNotFoundError(
            dataset_name="CFTC Commitment of Traders",
            path=root,
            download_script="data/futures/positioning/cot_download.py",
        )

    available = sorted(p.stem for p in root.glob("*.parquet"))
    if not available:
        raise DataNotFoundError(
            dataset_name="CFTC Commitment of Traders",
            path=root,
            download_script="data/futures/positioning/cot_download.py",
        )

    if products is None:
        products = available
    else:
        missing = [p for p in products if p not in available]
        if missing:
            raise DataNotFoundError(
                dataset_name=f"CFTC COT ({', '.join(missing)})",
                path=root / f"{missing[0]}.parquet",
                download_script="data/futures/positioning/cot_download.py",
            )

    dfs = [pl.read_parquet(root / f"{p}.parquet") for p in products]
    df = pl.concat(dfs, how="diagonal_relaxed")

    if start_date:
        df = df.filter(pl.col("report_date") >= pl.lit(start_date).str.to_date())
    if end_date:
        df = df.filter(pl.col("report_date") <= pl.lit(end_date).str.to_date())

    return df.sort(["product", "report_date"])


def list_cot_products() -> list[str]:
    # 中文说明
    # 列出本地数据存储中可用的 CoT 品种代码。
    #
    # 返回值：
    #     排序后的品种代码列表，每个品种都有对应的 Parquet 文件，存放在
    #     ``$ML4T_DATA_PATH/futures/positioning/cot/`` 下。
    #
    # 异常：
    #     DataNotFoundError: CoT 目录不存在时抛出。
    """List CoT product codes available in the local data store.

    Returns:
        Sorted list of product codes with per-product parquets under
        ``$ML4T_DATA_PATH/futures/positioning/cot/``.

    Raises:
        DataNotFoundError: If the CoT directory is missing.
    """
    root = ML4T_DATA_PATH / "futures" / "positioning" / "cot"
    if not root.exists():
        raise DataNotFoundError(
            dataset_name="CFTC Commitment of Traders",
            path=root,
            download_script="data/futures/positioning/cot_download.py",
        )
    return sorted(p.stem for p in root.glob("*.parquet"))
