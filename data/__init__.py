# 中文说明
# 《机器学习与交易》（ML4T）第三版的数据加载工具。
#
# 本包为书中使用的所有数据集提供统一的加载函数。
#
# 用法：
#     from data import load_etfs
#     etf_data = load_etfs()
#
# 可用的数据加载函数如下。
#
# 参考数据：
# - load_sp500_index：标普 500 指数的开盘价、最高价、最低价、收盘价和成交量（OHLCV，1980 年至今）
#
# 需要下载的数据（须设置 ML4T_DATA_PATH）：
# - load_etfs：涵盖 100 只 ETF 的跨资产案例数据
# - load_crypto_premium：加密货币资金费率所用的溢价指数
# - load_crypto_perps：加密货币永续合约的小时 OHLCV
# - load_macro：FRED 宏观经济指标
# - load_us_equities：美国股票数据（NASDAQ Data Link，1962–2018 年）
# - load_ff_factors：Fama–French 因子
# - load_aqr_factors：AQR 研究因子
# - load_cme_futures：CME 期货数据（默认 frequency="daily"，也可用 "hourly"）
# - load_cot：CFTC《交易商持仓报告》中各产品的每周持仓
# - load_fx_pairs：外汇货币对（OANDA 与 Yahoo）
# - load_firm_characteristics：用于机器学习资产定价的公司特征（Chen、Pelger 和 Zhu）
# - load_nasdaq100_bars：AlgoSeek 纳斯达克 100 指数成分股的行情柱（默认分钟频率，也支持其他频率，可选报价或完整的市场微观结构数据）
# - load_sp500_daily_bars：AlgoSeek 日频 OHLCV（标普 500）
# - load_sp500_options_eda：第 2 章和第 8 章演示所用的 AlgoSeek 期权链（8 个标的，2019–2020 年，包含完整字段）
# - load_sp500_options_straddles_raw：sp500_options 案例所用的平值附近期权原始数据链（2017–2021 年，保留合约生命周期）
# - load_sp500_options_surface：每日隐含波动率（IV）曲面摘要（衍生数据）
# - load_sp500_options_straddles：每日的 30 天期平值跨式组合（衍生数据）
# - load_nasdaq100_taq：AlgoSeek TAQ 逐笔成交与报价数据（2020 年 3 月）
# - load_mbo_data：DataBento MBO 逐笔订单数据（NVDA，2024 年 11 月的 10 个交易日）
# - load_nasdaq_itch：已解析的纳斯达克 ITCH 消息
# - load_fnspid：FNSPID 金融新闻数据集（Hugging Face）
# - load_financial_phrasebank：Financial Phrasebank 金融情感数据集
# - load_sec_filings：SEC 的 10-K、10-Q 和 8-K 申报文件（统一字段结构）
# - iter_sec_filings：逐条返回 SEC 申报文件记录的生成器（取代 resolve_sec_filings_dir）
# - load_sp500_10q_mda：封装 load_sec_filings("10-Q", "sp500") 的便捷函数
# - load_sec_xbrl_fundamentals：SEC XBRL 基本面面板数据（通过 Frames 和 Submissions API 获取）
# - load_institutional_holdings_13f：机构持仓（13F，按 CIK）
# - load_13f_bulk_holdings：机构持仓（13F，按季度批量覆盖标的）
# - load_defillama_chain_tvl：去中心化金融（DeFi）总锁仓价值（DefiLlama）
# - load_coingecko_ohlcv：单一币种的每日价格与交易量（CoinGecko）
# - load_13f_stock_features：从 13F 数据提取的股票层面特征
# - load_13f_edges：机构与股票之间的边列表（用于构图）
# - load_kalshi：Kalshi 预测市场 OHLCV（受 CFTC 监管，免费）
# - load_polymarket：Polymarket 预测市场 OHLCV（加密货币市场，免费）
#
# 异常：
#     DataNotFoundError：所需数据缺失时抛出。
#     DownloadError：下载失败时抛出。
#     MissingDependencyError：未安装所需软件包时抛出。
"""Data loading utilities for ML4T third edition.

This package provides canonical data loaders for all datasets used in the book.

Usage:
    from data import load_etfs
    etf_data = load_etfs()

Available loaders:

Reference data:
- load_sp500_index: S&P 500 index OHLCV (1980-present)

Downloaded data (requires ML4T_DATA_PATH):
- load_etfs: 100-ETF cross-asset case study
- load_crypto_premium: Crypto funding rate premium index
- load_crypto_perps: Crypto perpetual futures hourly OHLCV
- load_macro: FRED macroeconomic indicators
- load_us_equities: US equities (NASDAQ Data Link, 1962-2018)
- load_ff_factors: Fama-French factors
- load_aqr_factors: AQR research factors
- load_cme_futures: CME futures (frequency="daily" default, or "hourly")
- load_cot: CFTC Commitment of Traders weekly positioning per product
- load_fx_pairs: FX pairs (OANDA + Yahoo)
- load_firm_characteristics: Firm characteristics for ML asset pricing (Chen-Pelger-Zhu)
- load_nasdaq100_bars: AlgoSeek NASDAQ-100 bars (minute default, any frequency; optional quotes or full microstructure)
- load_sp500_daily_bars: AlgoSeek daily OHLCV (S&P 500)
- load_sp500_options_eda: AlgoSeek options chains for Chapter 2 / 8 demos
  (8 symbols × 2019-2020, full schema)
- load_sp500_options_straddles_raw: ATM-band raw chains for the
  sp500_options case study (2017-2021, lifecycle-preserving)
- load_sp500_options_surface: Daily IV surface summary (derived)
- load_sp500_options_straddles: Daily 30D ATM straddles (derived)
- load_nasdaq100_taq: AlgoSeek TAQ tick data (March 2020)
- load_mbo_data: DataBento MBO tick data (NVDA, 10 trading days in Nov 2024)
- load_nasdaq_itch: NASDAQ ITCH parsed messages
- load_fnspid: FNSPID financial news dataset (HuggingFace)
- load_financial_phrasebank: Financial Phrasebank sentiment dataset
- load_sec_filings: SEC 10-K / 10-Q / 8-K filings (canonical schema)
- iter_sec_filings: per-record generator over SEC filings (replaces resolve_sec_filings_dir)
- load_sp500_10q_mda: convenience wrapper for load_sec_filings("10-Q", "sp500")
- load_sec_xbrl_fundamentals: SEC XBRL fundamentals panel (Frames + Submissions APIs)
- load_institutional_holdings_13f: Institutional holdings (13F, per-cik)
- load_13f_bulk_holdings: Institutional holdings (13F, quarterly bulk universe)
- load_defillama_chain_tvl: DeFi Total Value Locked (DefiLlama)
- load_coingecko_ohlcv: Daily prices/volume for a coin (CoinGecko)
- load_13f_stock_features: Stock-level features from 13F data
- load_13f_edges: Institution-stock edge list (for graph construction)
- load_kalshi: Kalshi prediction market OHLCV (CFTC-regulated, free)
- load_polymarket: Polymarket prediction market OHLCV (crypto, free)


Exceptions:
    DataNotFoundError: Raised when required data is missing
    DownloadError: Raised when a download fails
    MissingDependencyError: Raised when a required package is not installed
"""

# 另类数据（跨资产第三方数据，包括新闻和文本语料）
from data.alternative.loader import (
    load_bloomberg_news,
    load_financial_phrasebank,
    load_fnspid,
)

# 加密货币（市场数据和链上数据）
from data.crypto.loader import (
    list_crypto_perps,
    load_coingecko_ohlcv,
    load_crypto_perps,
    load_crypto_premium,
    load_defillama_chain_tvl,
)

# 股票（市场、基本面、持仓及 firm_characteristics）
from data.equities.loader import (
    iter_sec_filings,
    load_13f_bulk_holdings,
    load_13f_edges,
    load_13f_stock_features,
    load_firm_characteristics,
    load_iex_hist,
    load_institutional_holdings_13f,
    load_mbo_data,
    load_nasdaq100_bars,
    load_nasdaq100_taq,
    load_nasdaq_itch,
    load_sec_filings,
    load_sec_xbrl_fundamentals,
    load_sp500_10q_mda,
    load_sp500_daily_bars,
    load_sp500_index,
    load_sp500_options,
    load_sp500_options_eda,
    load_sp500_options_straddles,
    load_sp500_options_straddles_raw,
    load_sp500_options_surface,
    load_us_equities,
)

# 交易所交易基金（ETF）
from data.etfs.loader import list_etfs, load_etfs, load_etfs_unadjusted

# 异常类型
from data.exceptions import (
    DataNotFoundError,
    DownloadError,
    MissingDependencyError,
)

# 因子
from data.factors.loader import load_aqr_factors, load_ff_factors

# 期货
from data.futures.loader import list_cme_products, list_cot_products, load_cme_futures, load_cot

# 外汇
from data.fx.loader import list_fx_pairs, load_fx_pairs

# 宏观经济
from data.macro.loader import load_macro, load_macro_initial_release, load_macro_metadata

# 预测市场
from data.prediction_markets.loader import load_kalshi, load_polymarket

__all__ = [
    # 参考数据
    "load_sp500_index",
    # 交易所交易基金（ETF）
    "list_etfs",
    "load_etfs",
    "load_etfs_unadjusted",
    # 加密货币
    "list_crypto_perps",
    "load_crypto_premium",
    "load_crypto_perps",
    # 宏观经济
    "load_macro",
    "load_macro_initial_release",
    "load_macro_metadata",
    # 股票
    "load_us_equities",
    "load_sp500_daily_bars",
    "load_sp500_options",
    "load_sp500_options_eda",
    "load_sp500_options_straddles_raw",
    "load_sp500_options_surface",
    "load_sp500_options_straddles",
    "load_firm_characteristics",
    # 市场微观结构
    "load_nasdaq100_bars",
    "load_nasdaq100_taq",
    "load_mbo_data",
    "load_nasdaq_itch",
    "load_iex_hist",
    # 因子
    "load_ff_factors",
    "load_aqr_factors",
    # 期货
    "list_cme_products",
    "load_cme_futures",
    "list_cot_products",
    "load_cot",
    # 外汇
    "list_fx_pairs",
    "load_fx_pairs",
    # 另类数据与自然语言处理（NLP）
    "load_institutional_holdings_13f",
    "load_13f_bulk_holdings",
    "load_13f_stock_features",
    "load_13f_edges",
    "load_fnspid",
    "load_bloomberg_news",
    "load_sec_filings",
    "iter_sec_filings",
    "load_sec_xbrl_fundamentals",
    "load_sp500_10q_mda",
    "load_financial_phrasebank",
    "load_defillama_chain_tvl",
    "load_coingecko_ohlcv",
    # 预测市场
    "load_kalshi",
    "load_polymarket",
    # 异常类型
    "DataNotFoundError",
    "DownloadError",
    "MissingDependencyError",
]
