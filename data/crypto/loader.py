# 中文说明
# 加密货币数据加载器，覆盖市场行情（OHLCV、溢价指数）和链上数据（DefiLlama 总锁仓价值、CoinGecko 数据）。
"""Crypto loaders: market (OHLCV, premium index) and on-chain (DefiLlama TVL, CoinGecko)."""

from typing import Literal

import polars as pl

from data.exceptions import DataNotFoundError
from utils import ML4T_DATA_PATH
from utils.data_quality import apply_max_symbols


def list_crypto_perps() -> list[str]:
    # 中文说明
    # 列出本地数据存储中可用的永续合约代码。
    #
    # 返回值：
    #     按序排列的币安 USDT 永续合约代码列表，例如 ``["AAVEUSDT", ..., "XRPUSDT"]``。
    #
    # 异常：
    #     DataNotFoundError：找不到 ``crypto/perps_1h.parquet`` 时抛出。
    #
    # 示例：
    #     >>> list_crypto_perps()[:3]
    #     ['AAVEUSDT', 'ADAUSDT', 'APTUSDT']
    """List perpetual-futures symbols available in the local data store.

    Returns:
        Sorted list of Binance USDT perps (e.g., ``["AAVEUSDT", ..., "XRPUSDT"]``).

    Raises:
        DataNotFoundError: If ``crypto/perps_1h.parquet`` is missing.

    Example:
        >>> list_crypto_perps()[:3]
        ['AAVEUSDT', 'ADAUSDT', 'APTUSDT']
    """
    path = ML4T_DATA_PATH / "crypto" / "market" / "perps_1h.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="Crypto Perpetuals OHLCV",
            path=path,
            download_script="data/crypto/market/download.py",
            readme="data/crypto/README.md",
        )
    return pl.scan_parquet(path).select("symbol").unique().collect().to_series().sort().to_list()


def load_crypto_premium(
    frequency: Literal["1h", "8h"] = "8h",
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    max_symbols: int = 0,
) -> pl.DataFrame:
    # 中文说明
    # 为资金费率套利案例加载加密货币溢价指数。
    #
    # 参数：
    #     frequency：数据频率。"8h" 表示每个资金费率结算周期对应一根行情柱，默认为 "8h"。
    #     symbols：可选，用于筛选的合约代码列表，例如 ["BTCUSDT", "ETHUSDT"]。
    #     start_date：可选，起始日期，格式为 YYYY-MM-DD。
    #     end_date：可选，结束日期，格式为 YYYY-MM-DD。
    #     max_symbols：最多随机选取 N 个合约代码（0 表示全部）。给定相同的随机种子，抽样结果可复现。
    #
    # 返回值：
    #     DataFrame，列为 timestamp、symbol 以及 premium_index_open/high/low/close。
    #     币安以开盘时间标记 K 线，所以 `timestamp` 表示每根行情柱的起点。一根标记为 00:00 的 8h 行情柱覆盖 00:00–08:00，其收盘值就是 08:00 结算所用的溢价。因此应将每根行情柱与其时间戳之后一个周期的结算配对。
    """Load crypto premium index for funding rate arbitrage case study.

    Args:
        frequency: Data frequency. "8h" gives one bar per funding interval. Default is "8h".
        symbols: Optional list of symbols to filter (e.g., ["BTCUSDT", "ETHUSDT"])
        start_date: Optional start date (YYYY-MM-DD format)
        end_date: Optional end date (YYYY-MM-DD format)
        max_symbols: Limit to N random symbols (0 = all). Seed-deterministic.

    Returns:
        DataFrame with columns: timestamp, symbol, premium_index_open/high/low/close.
        `timestamp` is the bar's opening time, as Binance stamps klines, so an 8h bar
        stamped 00:00 spans 00:00-08:00 and its close is the premium entering the 08:00
        funding settlement. Pair a bar with the settlement one interval later.
    """
    filename = f"premium_index_{frequency}.parquet"
    path = ML4T_DATA_PATH / "crypto" / "market" / filename
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="Crypto Premium Index",
            path=path,
            download_script="data/crypto/market/download.py --premium",
            readme="data/crypto/README.md",
        )

    df = pl.read_parquet(path)

    # 应用筛选条件
    if symbols:
        df = df.filter(pl.col("symbol").is_in(symbols))
    if start_date:
        df = df.filter(pl.col("timestamp").dt.date() >= pl.lit(start_date).str.to_date())
    if end_date:
        df = df.filter(pl.col("timestamp").dt.date() <= pl.lit(end_date).str.to_date())

    return apply_max_symbols(df, max_symbols)


def load_crypto_perps(
    frequency: Literal["1h", "8h"] = "1h",
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    max_symbols: int = 0,
) -> pl.DataFrame:
    # 中文说明
    # 加载加密货币永续合约的开盘价、最高价、最低价、收盘价和成交量（OHLCV）。
    #
    # 参数：
    #     frequency：数据频率。"1h" 表示原始小时数据，"8h" 表示与资金费率结算对齐的 8 小时行情柱（UTC 的 00:00、08:00、16:00 为标准资金费率结算时间）。
    #     symbols：可选，按指定合约代码列表筛选，例如 ["BTCUSDT", "ETHUSDT"]。
    #     start_date：可选，起始日期，格式为 YYYY-MM-DD。
    #     end_date：可选，结束日期，格式为 YYYY-MM-DD。
    #     max_symbols：最多随机选取 N 个合约代码（0 表示全部）。给定相同的随机种子，抽样结果可复现。
    #
    # 返回值：
    #     DataFrame，列为 timestamp、symbol、open、high、low、close 和 volume。
    """Load crypto perpetual futures OHLCV data.

    Args:
        frequency: Data frequency. "1h" for raw hourly data, "8h" for funding-aligned
            8-hour bars (00:00, 08:00, 16:00 UTC - standard funding settlement times).
        symbols: Optional list of symbols to filter (e.g., ["BTCUSDT", "ETHUSDT"])
        start_date: Optional start date (YYYY-MM-DD format)
        end_date: Optional end date (YYYY-MM-DD format)
        max_symbols: Limit to N random symbols (0 = all). Seed-deterministic.

    Returns:
        DataFrame with columns: timestamp, symbol, open, high, low, close, volume
    """
    # 一律从 1h 频率的原始数据加载
    filename = "perps_1h.parquet"
    path = ML4T_DATA_PATH / "crypto" / "market" / filename
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="Crypto Perpetuals OHLCV",
            path=path,
            download_script="data/crypto/market/download.py",
            readme="data/crypto/README.md",
        )

    lf = pl.scan_parquet(path)
    ts_type = lf.collect_schema()["timestamp"]
    tz = getattr(ts_type, "time_zone", None)

    def _ts_lit(d: str) -> pl.Expr:
        e = pl.lit(d).str.to_datetime()
        return e.dt.replace_time_zone(tz) if tz else e

    # 先筛选再重采样，利用 Parquet 的行组裁剪将筛选下推到读取阶段
    if symbols:
        lf = lf.filter(pl.col("symbol").is_in(symbols))
    if start_date:
        lf = lf.filter(pl.col("timestamp") >= _ts_lit(start_date))
    if end_date:
        # 对日内数据，纳入 end_date 当天的全部记录
        lf = lf.filter(pl.col("timestamp") < _ts_lit(end_date) + pl.duration(days=1))

    df = lf.collect()
    # 在重采样前应用 max_symbols 限制
    df = apply_max_symbols(df, max_symbols)

    if frequency == "8h":
        # 重采样为 8 小时行情柱，对齐 UTC 00:00、08:00、16:00 的资金费率结算时间
        df = (
            df.sort(["symbol", "timestamp"])
            .group_by_dynamic(
                "timestamp",
                every="8h",
                period="8h",
                by="symbol",
                closed="left",
                label="left",
            )
            .agg(
                pl.col("open").first(),
                pl.col("high").max(),
                pl.col("low").min(),
                pl.col("close").last(),
                pl.col("volume").sum(),
            )
            .sort(["symbol", "timestamp"])
        )

        # 合并溢价指数数据。两边都是币安 K 线，都以行情柱的开盘时间为时间戳，可以直接对齐。
        premium_path = ML4T_DATA_PATH / "crypto" / "market" / "premium_index_8h.parquet"
        if premium_path.exists():
            premium = pl.read_parquet(premium_path)
            if symbols:
                premium = premium.filter(pl.col("symbol").is_in(df["symbol"].unique()))
            df = df.join(premium, on=["symbol", "timestamp"], how="left")

    return df


# --- 链上数据与 DeFi 指标 ---


def load_defillama_chain_tvl(chain: str = "total") -> pl.DataFrame:
    # 中文说明
    # 从 DefiLlama 加载历史总锁仓价值（TVL）。
    #
    # 数据由 `data/crypto/onchain/download.py` 生成。
    #
    # 参数：
    #     chain：默认值 "total" 表示跨所有链汇总的 DeFi 总锁仓价值，也可指定 "Ethereum"、"Solana"、"BSC"、"Arbitrum" 等链名。转成小写后与文件名后缀对应。
    #
    # 返回值：
    #     DataFrame，包含日期列 `timestamp`（Date）和 `tvl_usd`（浮点数）。
    """Load historical Total Value Locked (TVL) from DefiLlama.

    Produced by `data/crypto/onchain/download.py`.

    Args:
        chain: "total" for aggregate DeFi TVL across all chains (default),
            or a chain name like "Ethereum", "Solana", "BSC", "Arbitrum".
            Matches the filename suffix (lowercased).

    Returns:
        DataFrame with `timestamp` (Date) and `tvl_usd` (float) columns.
    """
    suffix = chain.lower()
    path = ML4T_DATA_PATH / "crypto" / "onchain" / f"defillama_tvl_{suffix}.parquet"
    if not path.exists():
        chains_flag = "" if suffix == "total" else f" --chains {chain}"
        raise DataNotFoundError(
            dataset_name=f"DefiLlama TVL ({chain})",
            path=path,
            download_script=f"data/crypto/onchain/download.py --dataset defillama{chains_flag}",
            readme="data/crypto/onchain/README.md",
        )
    return pl.read_parquet(path)


def load_coingecko_ohlcv(coin: str = "ethereum") -> pl.DataFrame:
    # 中文说明
    # 从 CoinGecko 加载单一币种的每日价格和交易量。
    #
    # 数据由 `data/crypto/onchain/download.py --dataset coingecko` 生成。免费层只能访问 365 天的数据，可重新运行下载工具刷新。
    #
    # 参数：
    #     coin：CoinGecko 币种 ID，使用小写，默认为 "ethereum"。
    #
    # 返回值：
    #     DataFrame，包含 `timestamp`（Date）、`price_usd` 和 `volume_usd`。
    """Load daily prices/volume for one coin from CoinGecko.

    Produced by `data/crypto/onchain/download.py --dataset coingecko`.
    Free-tier window is 365 days; re-run the downloader to refresh.

    Args:
        coin: CoinGecko coin id (lowercase). Defaults to "ethereum".

    Returns:
        DataFrame with `timestamp` (Date), `price_usd`, `volume_usd`.
    """
    path = ML4T_DATA_PATH / "crypto" / "onchain" / f"coingecko_{coin.lower()}.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name=f"CoinGecko OHLCV ({coin})",
            path=path,
            download_script=f"data/crypto/onchain/download.py --dataset coingecko --coins {coin}",
            readme="data/crypto/onchain/README.md",
        )
    return pl.read_parquet(path)
