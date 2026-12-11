# 中文说明
# 为第 16-19 章的回测笔记本加载价格和配置。
#
# 统一全部 9 个案例研究的数据模式。
#
# 预测数据并非来自本模块。回测通过
# ``CandidateSet`` 指定参与回测的成员，再调用 ``Study`` 的 ``run_backtests`` 运行回测，
# 预测目录由 ``Study`` 读取。``load_backtest_predictions`` 曾是本模块的预测数据入口，
# 但整个代码仓库都没有调用它。之所以移除这个入口，而没有将它保留为第二条
# 从未使用的路径，是因为其中的排除规则看似会生效，
# 实际上却没有作用于任何数据。
#
# 函数：
#     load_backtest_prices(): 为 DataFeed 加载价格数据并统一其格式
#     build_target_weights(): 将预测 → 转换为投资组合权重（委托给 utils.signals）
#     get_backtest_config(): 从 setup.yaml 提取成本、交易日历和再平衡配置
#     compute_allocator_metrics(): 一次调用即可计算配置器的 11 项汇总指标
#     compute_dsr_table(): 为所有模型变体计算 DSR（考虑选择偏差）
#     extract_daily_returns_frame(): 从 BacktestResult 提取日收益率
#     aggregate_timestamped_returns_to_daily(): 将带时间戳的收益率聚合为日收益率
#     infer_session_alignment(): 判断收益率是否需要按交易时段对齐
#
# 用法：
#     from case_studies.utils.backtest_loaders import (
#         load_backtest_prices,
#         build_target_weights,
#         get_backtest_config,
#         compute_allocator_metrics,
#         compute_dsr_table,
#     )
"""Price and configuration loading for the Ch16-19 backtesting notebooks.

Handles schema normalization across all 9 case studies.

Predictions do NOT come from here. A backtest names its members through a
``CandidateSet`` and runs them through ``run_backtests`` on a ``Study``, which reads the
prediction catalog. ``load_backtest_predictions`` was this module's prediction entry
point and had no caller anywhere in the repository; it was removed rather than kept as a
second, unexercised route, because the exclusions it applied read as enforced while
reaching nothing.

Functions:
    load_backtest_prices(): Load + normalize price data for DataFeed
    build_target_weights(): Convert predictions → portfolio weights (delegated to utils.signals)
    get_backtest_config(): Extract costs, calendar, rebalance config from setup.yaml
    compute_allocator_metrics(): Compute 11-metric allocator summary in one call
    compute_dsr_table(): DSR for all model variants (selection-bias accounting)
    extract_daily_returns_frame(): Extract daily returns from BacktestResult
    aggregate_timestamped_returns_to_daily(): Aggregate timestamped returns to daily
    infer_session_alignment(): Infer whether returns need session alignment

Usage:
    from case_studies.utils.backtest_loaders import (
        load_backtest_prices,
        build_target_weights,
        get_backtest_config,
        compute_allocator_metrics,
        compute_dsr_table,
    )
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from datetime import timedelta
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import polars as pl
import yaml

from case_studies.utils.sp500_price_lineage import adjustment_scale, continuous_adjusted_panel
from utils.artifact_specs import resolve_market_runtime, resolve_market_semantics
from utils.data_quality import top_entities
from utils.paths import get_case_study_dir

if TYPE_CHECKING:
    from ml4t.backtest.result import BacktestResult

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

ALL_CASE_STUDIES = [
    "etfs",
    "crypto_perps_funding",
    "nasdaq100_microstructure",
    "sp500_equity_option_analytics",
    "us_firm_characteristics",
    "fx_pairs",
    "cme_futures",
    "sp500_options",
    "us_equities_panel",
]

MODEL_FAMILIES = ["linear", "gbm", "tabular_dl", "deep_learning", "latent_factors"]

# 预测数据中可能用作实体标识符的列
_ENTITY_COLS = {"symbol", "product", "stock_id", "entity", "instrument_id", "asset"}

# 可能用作时间标识符的列
_TIME_COLS = {"date", "timestamp", "session_date"}

# 预测数据的标准输出模式
_PRED_SCHEMA = ["timestamp", "symbol", "y_score", "y_true", "fold_id", "model_id", "source"]

# 使用向量化回测（不使用 Engine）的案例研究
VECTORIZED_CASE_STUDIES = {"us_firm_characteristics", "sp500_options"}


@cache
def _load_backtest_preset_config(case_study_id: str) -> dict:
    # 中文说明
    # 若案例研究有回测预设配置，则加载该配置。
    """Load the case-study backtest preset if present."""
    case_dir = get_case_study_dir(case_study_id)
    path = case_dir / "config" / "backtest" / "base.yaml"
    if not path.exists():
        return {}
    with path.open() as f:
        data = yaml.safe_load(f) or {}
    return data if isinstance(data, dict) else {}


def _preset_requests_quotes(case_study_id: str) -> bool:
    # 中文说明
    # 回测预设配置要求提供买入价/卖出价列时，返回 True。
    """Return True when the backtest preset requires bid/ask columns."""
    preset = _load_backtest_preset_config(case_study_id)
    feed = preset.get("feed", {})
    execution = preset.get("execution", {})
    return bool(feed.get("bid_col") or feed.get("ask_col")) or (
        execution.get("execution_price") in {"bid", "ask", "quote_mid", "quote_side"}
        or execution.get("mark_price") in {"bid", "ask", "quote_mid", "quote_side"}
    )


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass
class BacktestConfig:
    # 中文说明
    # 从 setup.yaml 提取的回测配置。
    """Configuration extracted from setup.yaml for backtesting."""

    case_study_id: str
    primary_label: str
    label_buffer: str
    calendar: str
    cadence: str
    execution_delay: str
    commission_bps: float  # 统一为单个数值（区间中点）
    slippage_bps: float  # 预估滑点
    costs_class: str  # "material" 或 "negligible"
    long_short: bool
    holdout_start: str
    holdout_end: str
    n_splits: int
    raw_costs: dict  # setup.yaml 中原始的 costs 配置节
    min_weight_change: float = 0.005  # 引擎再平衡阈值（权重变化 < 此值时跳过）
    min_trade_value: float = 100.0  # 引擎再平衡阈值（交易金额 < 此值时跳过，单位为 $）
    initial_cash: float = 100_000.0  # 唯一权威来源 — 取自 setup.yaml::execution.initial_cash
    share_type: str = "integer"  # 唯一权威来源 — 取自 setup.yaml::execution.share_type
    # 各标签的决策频率取自 setup.yaml::decision.cadence_by_label。上面的 `cadence` 是
    # 案例研究的默认频率，调用方未指定标签时仍使用该值。如果案例研究中的标签对应
    # 不同的预测期限，就不能按同一组时间点交易所有标签。依据 5 天期预测持仓 21
    # 个交易日，与标签描述的策略不符。这样一来，标签衡量的就不再是
    # 回测实际交易的策略。
    cadence_by_label: dict[str, str] = field(default_factory=dict)

    def cadence_for(self, label: str | None = None) -> str:
        # 中文说明
        # 返回 ``label`` 的决策频率，未指定时使用案例研究的默认频率。
        #
        # 如果 ``cadence_by_label`` 中没有某个标签的条目，该标签就按 ``cadence`` 交易。因此不声明任何条目，
        # 即可完全复现原先采用单一频率的行为。
        """Return the decision cadence for ``label``, falling back to the case-study default.

        A label with no entry in ``cadence_by_label`` trades on ``cadence``, so declaring nothing
        reproduces the previous single-cadence behaviour exactly.
        """
        if not label:
            return self.cadence
        return self.cadence_by_label.get(label, self.cadence)


def load_contract_specs_from_yaml(yaml_path: Path | None = None):
    # 中文说明
    # 从 YAML 加载期货合约规格，并根据最小价格变动对应的金额推算合约乘数。
    """Load futures contract specs from YAML, deriving multipliers from tick values."""
    from ml4t.backtest import AssetClass, ContractSpec

    if yaml_path is None:
        repo_root = Path(__file__).resolve().parents[2]  # case_studies/utils/ → 仓库根目录
        candidates = [
            repo_root / "data" / "futures" / "market" / "futures_specs.yaml",
            repo_root / "data" / "futures" / "futures_specs.yaml",
            repo_root / "data" / "_archive" / "config" / "futures_specs.yaml",
        ]
        yaml_path = next((path for path in candidates if path.exists()), candidates[0])

    with yaml_path.open() as f:
        raw = yaml.safe_load(f)

    specs = {}
    for symbol, info in raw["products"].items():
        init_pct = info.get("initial_margin_pct")
        maint_pct = info.get("maintenance_margin_pct")
        if (init_pct is None) != (maint_pct is None):
            raise ValueError(
                f"{symbol}: must specify both initial_margin_pct and "
                f"maintenance_margin_pct or neither "
                f"(got init={init_pct}, maint={maint_pct})"
            )
        margin_pct = (init_pct, maint_pct) if init_pct is not None else None
        specs[symbol] = ContractSpec(
            symbol=symbol,
            asset_class=AssetClass.FUTURE,
            multiplier=info["tick_value"] / info["tick_size"],
            tick_size=info["tick_size"],
            margin_pct=margin_pct,
        )
    return specs


def load_futures_market_contract(products: list[str]) -> dict:
    # 中文说明
    # 解析供读者查看的 CME 产品换月与到期规则。
    """Resolve the reader-visible roll and expiry contract for CME products."""
    repo_root = Path(__file__).resolve().parents[2]
    market_config = yaml.safe_load(
        (repo_root / "data" / "futures" / "market" / "config.yaml").read_text()
    )
    product_specs = yaml.safe_load(
        (repo_root / "data" / "futures" / "market" / "futures_specs.yaml").read_text()
    )["products"]
    if market_config.get("roll_type") != "v":
        raise ValueError("CME backtesting requires the volume-rolled continuous series")
    missing = sorted(set(products) - set(product_specs))
    if missing:
        raise ValueError(f"CME products have no expiry specification: {missing}")
    expiry = {}
    for product in sorted(set(products)):
        spec = product_specs[product]
        if not spec.get("expiry_rule") or not spec.get("contract_months"):
            raise ValueError(f"{product} has an incomplete expiry specification")
        expiry[product] = {
            "contract_months": list(spec["contract_months"]),
            "expiry_rule": str(spec["expiry_rule"]),
        }
    return {
        "entity_key": "product",
        "contract_position": 0,
        "roll": {
            "type": "volume",
            "decision_information": "previous_session_volume",
            "adjustment": "multiplicative_ratio",
            "price_identity": "adj_close=raw_close*cum_ratio",
        },
        "expiry": {
            "engine_behavior": "continuous_front_contract_has_no_delivery_event",
            "products": expiry,
        },
    }


# ---------------------------------------------------------------------------
# 加载预测数据
# ---------------------------------------------------------------------------


def _detect_entity_col(df: pl.DataFrame) -> str | None:
    # 中文说明
    # 识别 DataFrame 中的实体列。
    """Detect entity column from a DataFrame."""
    for col in _ENTITY_COLS:
        if col in df.columns:
            return col
    return None


def _detect_time_col(df: pl.DataFrame) -> str | None:
    # 中文说明
    # 识别 DataFrame 中的时间列。
    """Detect time column from a DataFrame."""
    for col in _TIME_COLS:
        if col in df.columns:
            return col
    return None


# ---------------------------------------------------------------------------
# 加载价格数据
# ---------------------------------------------------------------------------

# 各案例研究的价格数据标准化配置
_PRICE_CONFIG = {
    "etfs": {
        "entity_col": "symbol",
        "time_col": "timestamp",
        "close_col": "close",
        "ohlcv": True,
        "loader": "etfs",
        "drop_cols": [],
    },
    "crypto_perps_funding": {
        "entity_col": "symbol",
        "time_col": "timestamp",
        "close_col": "close",
        "ohlcv": True,
        "loader": "crypto_perps",
        "drop_cols": [
            "premium_index_open",
            "premium_index_high",
            "premium_index_low",
            "premium_index_close",
        ],
    },
    "nasdaq100_microstructure": {
        "entity_col": "symbol",
        "time_col": "timestamp",
        "close_col": "close",
        "ohlcv": True,
        "loader": "nasdaq100_bars",
        "drop_cols": [],
    },
    "sp500_equity_option_analytics": {
        "entity_col": "symbol",
        "time_col": "timestamp",
        "close_col": "close",
        "ohlcv": True,
        "loader": "sp500_daily_bars",
        # 回测成交使用经拆股和分红调整的价格序列，
        # 与 02_labels 构建所有标签时使用的序列相同（计算 ``close * adj_factor``，按
        # ``sec_id`` 分组）。按未复权收盘价计算，2017-2021 年有 92 个交易日的涨跌幅
        # 超过 30%，原因是公司行动，并非实际价格变动。例如，GE
        # 每 8 股合为 1 股时为 +677%，NVDA 和 NEE 每 1 股拆为 4 股时均为 -75%
        # （NVDA -75%，NEE -75%）。每次这样的变动都会被计入损益。
        "price_lineage": "sp500_daily_bars",
        "drop_cols": [
            "sec_id",
            "adj_factor",
            "vol_adj_factor",
            "adjustment_factor",
            "adjustment_reason",
        ],
    },
    "us_firm_characteristics": {
        "entity_col": "symbol",
        "time_col": "timestamp",
        "close_col": None,  # 无 OHLCV — 十分位投资组合使用 ret 列
        "ohlcv": False,
        # 无加载器 — 使用已物化的 prices.parquet（仅含收益率，无 OHLCV 数据源）
        "drop_cols": [],
    },
    "fx_pairs": {
        "entity_col": "symbol",
        "time_col": "timestamp",
        "close_col": "close",
        "ohlcv": True,
        "loader": "fx_pairs",
        "drop_cols": [],
    },
    "cme_futures": {
        "entity_col": "product",
        "time_col": "session_date",
        "close_col": "adj_close",
        "ohlcv": True,
        "loader": "cme_futures",
        # 回测成交使用经换月调整的价格序列（损益连续）。将列名从
        # adj_* → 无前缀的 OHLC，并删除原始期限结构序列和换月乘数。
        "rename_cols": {
            "adj_open": "open",
            "adj_high": "high",
            "adj_low": "low",
            "adj_close": "close",
        },
        "drop_cols": [
            "raw_open",
            "raw_high",
            "raw_low",
            "raw_close",
            "cum_ratio",
            "bar_count",
            "session_start",
            "session_end",
        ],
        "filter": {"tenor": 0},  # 仅保留近月合约
    },
    "sp500_options": {
        "entity_col": "symbol",
        "time_col": "timestamp",
        "close_col": "underlying_price",  # 无标准 OHLCV 数据
        "ohlcv": False,
        "loader": "sp500_options_straddles",
        "drop_cols": ["qc_any_estimated_iv"],
    },
    "us_equities_panel": {
        "entity_col": "symbol",
        "time_col": "timestamp",
        "close_col": "adj_close",
        "ohlcv": True,
        "loader": "us_equities",
        "rename_cols": {
            "adj_open": "open",
            "adj_high": "high",
            "adj_low": "low",
            "adj_close": "close",
            "adj_volume": "volume",
        },
        # 重命名 adj_ 列前先删除原始 OHLCV 列，以免列名重复
        "drop_cols": [
            "open",
            "high",
            "low",
            "close",
            "volume",
            "ex-dividend",
            "split_ratio",
            "returns",
            "adv_21d",
        ],
    },
}


@cache
def _sp500_daily_bars_scale() -> pl.DataFrame:
    # 中文说明
    # 使用完整的历史 K 线一次性确定向历史价格回溯调整的系数。
    #
    # 传入规则的面板已通过下推 ``start_date`` /
    # ``end_date`` 条件缩小了范围，但计算调整系数时不能限制范围。系数取决于
    # 每个证券代码的全部历史区段以及哪一行是最后一行。如果只用窗口内的数据推算，
    # 同一交易日的价格就会随查询而变。
    """Resolve the back-adjustment scale once, over the complete bar history.

    The panel handed to the rule is already narrowed by the ``start_date`` /
    ``end_date`` pushdown, and the scale must not be: it depends on every segment
    a ticker has and on which row is its last, so deriving it from the window
    would make the same session's price depend on the query that asked for it.
    """
    from data import load_sp500_daily_bars

    return adjustment_scale(load_sp500_daily_bars())


def _sp500_daily_bars_lineage(df: pl.DataFrame) -> pl.DataFrame:
    return continuous_adjusted_panel(df, scale=_sp500_daily_bars_scale())


# 面板规格可按名称指定价格溯源规则。必须先应用规则，
# 才能删除规则所读取的任何列。
_PRICE_LINEAGE = {"sp500_daily_bars": _sp500_daily_bars_lineage}


def _load_via_canonical(
    loader_name: str,
    max_symbols: int = 0,
    frequency: str = "",
    include_quotes: bool = False,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 调用标准数据加载器，不直接读取 prices.parquet。
    """Dispatch to canonical data loaders instead of reading prices.parquet."""
    if loader_name == "etfs":
        from data import load_etfs

        return load_etfs(max_symbols=max_symbols, start_date=start_date, end_date=end_date)
    if loader_name == "crypto_perps":
        from data import load_crypto_perps

        return load_crypto_perps(
            frequency="8h",
            max_symbols=max_symbols,
            start_date=start_date,
            end_date=end_date,
        )
    if loader_name == "fx_pairs":
        from data import load_fx_pairs

        return load_fx_pairs(
            frequency="daily",
            max_symbols=max_symbols,
            start_date=start_date,
            end_date=end_date,
        )
    if loader_name == "cme_futures":
        from data import load_cme_futures

        return load_cme_futures(
            max_symbols=max_symbols,
            start_date=start_date,
            end_date=end_date,
        )
    if loader_name == "sp500_daily_bars":
        from data.equities.loader import load_sp500_daily_bars

        return load_sp500_daily_bars(
            max_symbols=max_symbols,
            start_date=start_date,
            end_date=end_date,
        )
    if loader_name == "sp500_options_straddles":
        from data import load_sp500_options_straddles

        return load_sp500_options_straddles(
            max_symbols=max_symbols,
            start_date=start_date,
            end_date=end_date,
        )
    if loader_name == "us_equities":
        from data import load_us_equities

        return load_us_equities(
            max_symbols=max_symbols,
            start_date=start_date,
            end_date=end_date,
        )
    if loader_name == "nasdaq100_bars":
        from data.equities.loader import load_nasdaq100_bars

        # 本案例研究采样时使用的 K 线周期。调用方如果需要更长的周期，须显式指定。
        # 默认情况下不能悄然重采样。此前正是这种重采样使十五分钟回测的
        # 持仓区间超出了分钟级标签的预测范围（#187）。
        freq = frequency or "1m"
        return load_nasdaq100_bars(
            frequency=freq,
            max_symbols=max_symbols,
            include_quotes=include_quotes,
            start_date=start_date,
            end_date=end_date,
        )
    msg = f"Unknown loader: {loader_name}"
    raise ValueError(msg)


def load_backtest_prices(
    case_study_id: str,
    max_symbols: int = 0,
    frequency: str = "",
    include_quotes: bool = False,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 加载价格数据并统一其格式，供 DataFeed 使用。
    #
    # 对于标准案例，返回的 DataFrame 包含 [timestamp, symbol, open, high, low, close, volume] 列。
    # 对于特殊案例，则返回该案例专用的列
    # （us_firm：ret，sp500_options：金融工具级数据）。
    #
    # 参数：
    #     case_study_id: 案例研究标识符
    #     max_symbols: 限制标的池大小（0 = 全部）
    #     frequency: 为使用加载器的案例指定 K 线频率，以覆盖默认值（例如 "1m"、
    #         "15m"、"1h"）。空字符串表示使用该案例的默认值。
    #     include_quotes: 若为 True，则包含买入价/卖出价的 OHLCV 列（仅适用于使用加载器的案例）。
    #         在按买卖报价执行交易时，供风险控制层监控止损。
    #     start_date: 可选的日期下限（``YYYY-MM-DD``），下推至 parquet
    #         读取阶段以裁剪行组。调用方应传入标准的
    #         ``(cs, label, split)`` 窗口，使内存用量随窗口大小变化，
    #         而非随完整历史数据量变化。参见便捷函数 ``load_backtest_prices_for``，
    #         该函数通过
    #         ``canonical_window`` 确定窗口。
    #     end_date: 可选的日期上限（``YYYY-MM-DD``），下推至 parquet
    #         读取阶段。
    #
    # 返回值：
    #     可直接供 DataFeed 使用的标准化价格 DataFrame
    """Load and normalize price data for DataFeed consumption.

    Returns a DataFrame with columns [timestamp, symbol, open, high, low, close, volume]
    for standard case studies, or case-study-specific columns for special cases
    (us_firm: ret, sp500_options: instrument-level).

    Args:
        case_study_id: Case study identifier
        max_symbols: Limit universe size (0 = all)
        frequency: Bar frequency override for loader-backed case studies (e.g. "1m",
            "15m", "1h"). Empty string uses the default for the case study.
        include_quotes: If True, include bid/ask OHLCV columns (loader-backed only).
            Use for risk-layer stop monitoring with bid/ask-aware execution.
        start_date: Optional lower bound (``YYYY-MM-DD``) pushed into the parquet
            read for row-group pruning. Callers SHOULD pass the canonical
            ``(cs, label, split)`` window so memory scales with the window
            rather than the full history — see ``load_backtest_prices_for``
            for the convenience that resolves the window from
            ``canonical_window``.
        end_date: Optional upper bound (``YYYY-MM-DD``) pushed into the parquet
            read.

    Returns:
        Normalized price DataFrame ready for DataFeed
    """
    config = dict(_PRICE_CONFIG[case_study_id])
    runtime = resolve_market_runtime(case_study_id)
    if runtime:
        for key in ("entity_col", "time_col", "close_col", "ohlcv", "loader", "prices_file"):
            if runtime.get(key) is not None:
                config[key] = runtime[key]
        if "drop_cols" in runtime:
            config["drop_cols"] = list(runtime["drop_cols"])
        if "rename_cols" in runtime:
            config["rename_cols"] = dict(runtime["rename_cols"])
        if "filter" in runtime:
            config["filter"] = dict(runtime["filter"])

    effective_frequency = frequency or str(runtime.get("frequency", ""))
    effective_include_quotes = (
        include_quotes
        or bool(runtime.get("include_quotes", False))
        or _preset_requests_quotes(case_study_id)
    )
    loader_name = config.get("loader")

    # 调用标准加载器 — 大多数案例研究无需读取已物化的 prices.parquet
    if loader_name:
        df = _load_via_canonical(
            loader_name,
            max_symbols,
            effective_frequency,
            effective_include_quotes,
            start_date=start_date,
            end_date=end_date,
        )
        # 加载后应用筛选条件（例如，CME 近月合约对应 tenor=0）
        if "filter" in config:
            for col, val in config["filter"].items():
                df = df.filter(pl.col(col) == val)
    else:
        # 回退方案是从文件读取，适用于美国企业（仅收益率）和标普 500 期权（跨式组合）案例。
        # 以惰性方式应用日期筛选条件，使 parquet 能跳过不需要的行组。
        case_dir = get_case_study_dir(case_study_id)
        prices_file = config.get("prices_file", "prices.parquet")
        prices_path = case_dir / "labels" / prices_file
        lf = pl.scan_parquet(prices_path)
        if "filter" in config:
            for col, val in config["filter"].items():
                lf = lf.filter(pl.col(col) == val)
        # 下推日期筛选条件 — 按数据类型确定比较方式
        if start_date or end_date:
            ts_col = config.get("time_col", "timestamp")
            if ts_col not in lf.collect_schema().names():
                ts_col = "timestamp" if "timestamp" in lf.collect_schema().names() else "date"
            ts_type = lf.collect_schema()[ts_col]
            tz = getattr(ts_type, "time_zone", None)
            is_date = ts_type == pl.Date
            if start_date:
                lit = (
                    pl.lit(start_date).str.to_date()
                    if is_date
                    else pl.lit(start_date).str.to_datetime()
                )
                if tz and not is_date:
                    lit = lit.dt.replace_time_zone(tz)
                lf = lf.filter(pl.col(ts_col) >= lit)
            if end_date:
                if is_date:
                    lf = lf.filter(pl.col(ts_col) <= pl.lit(end_date).str.to_date())
                else:
                    end_lit = pl.lit(end_date).str.to_datetime()
                    if tz:
                        end_lit = end_lit.dt.replace_time_zone(tz)
                    lf = lf.filter(pl.col(ts_col) < end_lit + pl.duration(days=1))
        df = lf.collect()

    # 在 drop_cols 删除规则所需的列之前，先应用价格溯源规则
    if "price_lineage" in config:
        df = _PRICE_LINEAGE[config["price_lineage"]](df)

    # 删除不需要的列
    drop = [c for c in config.get("drop_cols", []) if c in df.columns]
    if drop:
        df = df.drop(drop)

    # 重命名列（us_equities 的 adj_ 列）
    if "rename_cols" in config:
        renames = {k: v for k, v in config["rename_cols"].items() if k in df.columns}
        if renames:
            df = df.rename(renames)

    # 若收盘价列的名称不符合标准，则重命名
    close_col = config.get("close_col")
    if close_col and close_col != "close" and close_col in df.columns:
        df = df.rename({close_col: "close"})

    # 重命名实体列：entity → symbol
    entity_col = config["entity_col"]
    if entity_col not in df.columns:
        detected_entity = _detect_entity_col(df)
        if detected_entity is None:
            msg = f"No entity column found for {case_study_id}. Columns: {df.columns}"
            raise KeyError(msg)
        entity_col = detected_entity
    if entity_col != "symbol" and entity_col in df.columns:
        df = df.rename({entity_col: "symbol"})

    # 确保 symbol 的类型为 String
    if "symbol" in df.columns and df.schema["symbol"] != pl.String:
        df = df.with_columns(pl.col("symbol").cast(pl.String))

    # 重命名时间列：time → timestamp，并将其转换为 Datetime 类型
    time_col = config["time_col"]
    if time_col not in df.columns:
        detected_time = _detect_time_col(df)
        if detected_time is None:
            msg = f"No time column found for {case_study_id}. Columns: {df.columns}"
            raise KeyError(msg)
        time_col = detected_time
    if time_col != "timestamp" and time_col in df.columns:
        df = df.rename({time_col: "timestamp"})

    if df.schema["timestamp"] == pl.Date:
        df = df.with_columns(pl.col("timestamp").cast(pl.Datetime("ms")))
    elif hasattr(df.schema["timestamp"], "time_zone") and df.schema["timestamp"].time_zone:
        df = df.with_columns(pl.col("timestamp").dt.replace_time_zone(None))

    # 删除已不再需要的筛选列（例如 CME 的 position 列）
    if "filter" in config:
        for col in config["filter"]:
            if col in df.columns:
                df = df.drop(col)

    # 缩减标的池时，使用仓库中其他所有同类操作共用的规则。
    # 原先的本地实现只按行数排序，行数相同时按数据框中的顺序取舍，
    # 不同调用方得到的结果不稳定。us_firm_characteristics 面板中有 423 家公司
    # 恰好各占 300 行，因此这里选出的 20 家公司与
    # 04_evaluation 选出的 20 家公司仅有一家重合。
    if max_symbols > 0 and "symbol" in df.columns:
        top_symbols = top_entities(df, max_symbols, "symbol")
        df = df.filter(pl.col("symbol").is_in(pl.Series("symbol", top_symbols).implode()))

    return df.sort("timestamp", "symbol")


@cache
def _load_case_setup_yaml(case_study_id: str) -> dict:
    # 中文说明
    # 读取案例研究的 setup.yaml 并缓存结果。文件缺失时返回 {}。
    """Cached read of the case study's setup.yaml. Returns {} when missing."""
    setup_path = get_case_study_dir(case_study_id) / "config" / "setup.yaml"
    if not setup_path.exists():
        return {}
    with setup_path.open() as f:
        data = yaml.safe_load(f) or {}
    return data if isinstance(data, dict) else {}


def warmup_periods_for(case_study_id: str) -> int:
    # 中文说明
    # 从 setup.yaml 确定各案例研究需要的预热期数。
    #
    # 返回 ``max(execution.allocator_lookback, max sweep allocator
    # {vol_window, lookback})``。该值取代了原先硬编码的 ``warmup_periods=126``
    # 常量。此前各调用点都被手动绑定到日频默认值，
    # 而非日频案例需要不同数量的 K 线（crypto 为
    # 240，nasdaq100 为 520，us_firm 为 12）。
    #
    # 未声明配置器窗口时返回 0（此时 ``load_backtest_prices_for`` 中不设起点限制的
    # 回退逻辑会完全跳过
    # 窗口前置天数的计算）。
    """Resolve the per-CS warmup period count from setup.yaml.

    Returns ``max(execution.allocator_lookback, max sweep allocator
    {vol_window, lookback})``. Replaces the hardcoded ``warmup_periods=126``
    constant that previously coupled call sites to the daily-cadence
    default by hand; non-daily CSes need a different bar count (crypto
    240, nasdaq100 520, us_firm 12).

    Returns 0 when no allocator window is declared (the unbounded
    fallback in ``load_backtest_prices_for`` will then skip the
    prefix-day calculation entirely).
    """
    setup = _load_case_setup_yaml(case_study_id)
    execution = setup.get("execution") or {}
    candidates: list[int] = []
    base = execution.get("allocator_lookback")
    if base is not None:
        candidates.append(int(base))
    backtest = setup.get("backtest") or {}
    sweep = backtest.get("sweep") or {}
    allocators = sweep.get("allocators") or []
    for alloc in allocators:
        if not isinstance(alloc, dict):
            continue
        for key in ("vol_window", "lookback"):
            value = alloc.get(key)
            if value is not None:
                candidates.append(int(value))
    return max(candidates) if candidates else 0


# 配置器窗口中每根 K 线对应的日历天数，以 setup.yaml 中的
# cadence / bar_frequency 标记为索引。日频采用 1.5× 系数，以计入
# 周末和休市假日。日内频率只计交易时间
# （无需为周末预留时间，因为价格加载器的 start_date 筛选条件
# 只作用于实际存在的时间戳）。每月月末的频率按约一个
# 日历月的间隔估算。
_CADENCE_CALENDAR_DAYS_PER_PERIOD: dict[str, float] = {
    # 日频
    "daily_close": 1.5,
    "daily_ny_close": 1.5,
    # 周频
    "weekly_friday_close": 7.0,
    "weekly_friday": 7.0,
    # 每 8 小时结算资金费
    "8_hour_funding_aligned": 1.0 / 3.0,
    # 股票日内微观结构：每个交易日的常规交易时段（RTH）有 ~26 根十五分钟 K 线，
    # 乘以 1.4 以计入周末。
    "15_minute": (1.0 / 26.0) * 1.4,
    # 双周频率：每隔一个 ISO 周交易一次，适用于预测期限为 ~10 个交易日的标签
    "biweekly": 14.0,
    "biweekly_friday_close": 14.0,
    # 每月月末
    "monthly_month_end": 31.0,
}


# 1970-01-05（星期一）是自 Unix 纪元起点算起的第一个星期一，此处用日序号表示。双周
# 计划以这一天为基准判定周数的奇偶性，因此只取决于日历，与
# 调用方恰好加载了哪个窗口无关。
_BIWEEKLY_EPOCH_DAY = 4


def _calendar_days_per_period(case_study_id: str, label: str | None = None) -> float:
    # 中文说明
    # 本案例研究及标签下，配置器窗口中每根 K 线对应的日历天数。
    #
    # 读取 ``decision.entry_cadence``（或 ``decision.cadence`` 或
    # ``decision.bar_frequency``），并按标签使用
    # ``decision.entry_cadence_by_label`` / ``decision.cadence_by_label`` 覆盖该设置。返回的
    # 日历天数换算系数用于在加载前置预热数据时
    # 将 start_date 向前推算。若无法识别频率标记，则沿用处理未知案例研究的旧方法，
    # 回退到日频的 1.5× 估算系数。
    #
    # 标签之所以重要，是因为前置预热数据必须按*配置器自身*的 K 线周期覆盖其回看窗口。
    # 回看期数相同时，按双周交易的标签所需的日历跨度是按周交易的两倍。
    # 如果读取的前置数据不足，配置器实际用于拟合的窗口
    # 就会在没有提示的情况下缩短。
    """Calendar-day spacing per allocator-window bar for this case study and label.

    Reads ``decision.entry_cadence`` (or ``decision.cadence`` or
    ``decision.bar_frequency``), overridden per label by
    ``decision.entry_cadence_by_label`` / ``decision.cadence_by_label``, and returns
    the calendar-day multiplier used to walk the start_date back during a
    warmup-prefix load. Falls back to the daily 1.5× heuristic when the cadence
    token isn't recognized — old behavior for unknown CSes.

    The label matters because the warmup prefix has to cover the allocator's lookback
    in *its* bars: a label trading biweekly needs twice the calendar span of the same
    lookback traded weekly, and under-reading the prefix silently shortens the window
    the allocator fits on.
    """
    setup = _load_case_setup_yaml(case_study_id)
    decision = setup.get("decision") or {}
    cadence = (
        decision.get("entry_cadence") or decision.get("cadence") or decision.get("bar_frequency")
    )
    if label:
        by_label = decision.get("entry_cadence_by_label") or decision.get("cadence_by_label") or {}
        cadence = by_label.get(label, cadence)
    if cadence and cadence in _CADENCE_CALENDAR_DAYS_PER_PERIOD:
        return _CADENCE_CALENDAR_DAYS_PER_PERIOD[cadence]
    return 1.5


def load_backtest_prices_for(
    case_study_id: str,
    label: str,
    split: Literal["validation", "holdout"] = "validation",
    warmup_periods: int = 0,
    **kwargs,
) -> pl.DataFrame:
    # 中文说明
    # 按 ``canonical_window(case_study_id, label, split)`` 预先限定窗口并加载价格。
    #
    # 当 ``warmup_periods > 0`` 时，不限制加载窗口的起点，
    # 以便使用滚动波动率的配置器（``inverse_vol`` /
    # ``risk_parity`` / ``hrp`` / ``mvo_ledoit_wolf``）能够读取窗口之前的历史数据，
    # 在首次再平衡时据此计算权重，无需回退到
    # 用中位数填补缺失值的预热方式。加载窗口的终点始终
    # 不超过标准窗口的终点。引擎的 port_ret 仅涵盖
    # 预测数据中的再平衡时间戳，因此额外的前置历史数据
    # 仅供配置器的滚动窗口使用，不会
    # 纳入收益率聚合。
    #
    # 参数：
    #     case_study_id: 案例研究标识符。
    #     label: 目标标签（例如 ``"fwd_ret_21d"``）。
    #     split: ``"validation"``（默认值）表示取各验证折窗口的并集，
    #         ``"holdout"`` 表示使用 ``setup.yaml::evaluation.{holdout_start,
    #         holdout_end}`` 指定的留出集窗口。
    #     warmup_periods: 调用方的配置器所需的窗口前置期数
    #         （通常为 ``strategy.allocation.vol_window`` 或
    #         ``lookback``）。当该值 > 0 时，取消加载窗口的起点限制，
    #         使 parquet 读取操作返回截至标准窗口终点的
    #         全部历史数据。取值为 0（默认值）时，仅加载标准
    #         窗口。
    #     **kwargs: 转发给 :func:`load_backtest_prices` 的参数（``max_symbols``、
    #         ``frequency``、``include_quotes``）。在 ``kwargs`` 中显式传入的 ``start_date`` 或
    #         ``end_date`` 优先于标准窗口的
    #         相应边界。
    """Load prices pre-windowed to ``canonical_window(case_study_id, label, split)``.

    When ``warmup_periods > 0``, the start of the load window is left
    unconstrained so rolling-vol allocators (``inverse_vol`` /
    ``risk_parity`` / ``hrp`` / ``mvo_ledoit_wolf``) see pre-window history
    and produce data-driven weights at the first rebalance instead of
    falling back to the median-imputed warmup. The end of the window is
    always capped to the canonical window end; the engine's port_ret only
    covers rebalance timestamps from the predictions, so the extra prefix
    history is consumed by the allocator's rolling window but does not
    enter return aggregation.

    Args:
        case_study_id: Case study identifier.
        label: Target label (e.g. ``"fwd_ret_21d"``).
        split: ``"validation"`` (default) for the union-of-folds window, or
            ``"holdout"`` for ``setup.yaml::evaluation.{holdout_start,
            holdout_end}``.
        warmup_periods: Number of pre-window periods the caller's allocator
            needs (typically ``strategy.allocation.vol_window`` or
            ``lookback``). When > 0, the start of the load window is
            dropped so the parquet read returns the full prefix up to the
            canonical window end. When 0 (default), only the canonical
            window is loaded.
        **kwargs: Forwarded to :func:`load_backtest_prices` (``max_symbols``,
            ``frequency``, ``include_quotes``). Explicit ``start_date`` or
            ``end_date`` in ``kwargs`` take precedence over the canonical
            window.
    """
    import math
    from datetime import timedelta

    from case_studies.utils.cv_window import canonical_window

    win = canonical_window(case_study_id, label, split=split)
    if win is not None:
        kwargs.setdefault("end_date", win[1].isoformat())
        if warmup_periods <= 0:
            kwargs.setdefault("start_date", win[0].isoformat())
        else:
            # 限定预热范围：将 start_date 向前推移 ~warmup_periods 根
            # 配置器窗口 K 线。换算为日历天数时，使用
            # 各案例研究在
            # ``_CADENCE_CALENDAR_DAYS_PER_PERIOD`` 中对应的频率系数。日频用 1.5×
            # （为周末和假日留出余量），周频用 7×，月频用 31×，8h 用
            # ~0.33×，15 分钟用 ~0.054×。此前一律使用 1.5×，
            # 导致日内案例 nasdaq100_microstructure 的预热跨度
            # 约为所需跨度的 ~50×（520 期 × 15 分钟 K 线）。
            # 这里必须使用 ``math.ceil``：如果直接截断浮点运算结果
            # （例如 ``520 * (1.0/26.0) * 1.4`` 可能算出 27.999...），
            # 日内案例的预热窗口就可能在没有提示的情况下
            # 少一根 K 线。将下限设为 7 天，可确保 parquet 读取范围
            # 至少覆盖一个完整的日历周，即使
            # ``warmup_periods`` 很小（例如月频 us_firm
            # 仅需 12 期）也是如此。
            cal_per_period = _calendar_days_per_period(case_study_id, label)
            prefix_days = max(math.ceil(warmup_periods * cal_per_period), 7)
            kwargs.setdefault("start_date", (win[0] - timedelta(days=prefix_days)).isoformat())

    # 前置预热数据是本次运行所交易标的池的额外历史数据，不能用来另选一个
    # 标的池。`max_symbols` 保留行数最多的实体，因此
    # 传入含前置数据的面板，就会让预热数据决定*哪些*标的入选：
    # 窗口前已有报价、窗口内报价稀少的标的，排名可能高于仅在
    # 窗口内有报价的标的。同一流程的两个阶段于是选出了*数量*相同、
    # *成员集合*不同的标的。`sp500_equity_option_analytics/16_risk_management`
    # 核对 `14_backtest` 写入的规格时就遇到了这个问题：声明了 21 个标的，面板中也有 21 个，
    # 但摘要值不同。交易标的池检查因此终止了运行，以免把一个投资组合
    # 登记在另一个组合的标识下。
    #
    # 因此，先根据本次运行的交易窗口确定标的池，再将包含前置数据的读取结果
    # 限定在该标的池内。只有缩减标的池的运行才会执行此分支。生产运行传入
    # `max_symbols=0`，会跳过此分支。
    if warmup_periods > 0 and win is not None and int(kwargs.get("max_symbols") or 0) > 0:
        window_only = dict(kwargs, start_date=win[0].isoformat())
        universe = (
            load_backtest_prices(case_study_id, **window_only)["symbol"].unique().sort().to_list()
        )
        prefixed = load_backtest_prices(case_study_id, **dict(kwargs, max_symbols=0))
        return prefixed.filter(pl.col("symbol").is_in(universe))
    return load_backtest_prices(case_study_id, **kwargs)


# ---------------------------------------------------------------------------
# 根据交易日历确定交易时间表
# ---------------------------------------------------------------------------


_CADENCE_UNIT_SECONDS = {
    "min": 60,
    "minute": 60,
    "hour": 3600,
    "h": 3600,
}


def _intraday_cadence_interval(cadence: str) -> timedelta | None:
    # 中文说明
    # 返回频率标记指定的时间间隔。若标记未指定日内间隔，则返回 None。
    #
    # 标记的格式为 `<n>_<unit>`，末尾可带限定词，例如 `15_minute`、`4_hour`、
    # `8_hour_funding_aligned`。无法按此格式解析的标记（如 `daily_close`、
    # `monthly_month_end`）不属于日内频率，交由上层调用方处理。
    """The interval a cadence token names, or None when it names no intraday interval.

    Tokens are `<n>_<unit>` possibly with a trailing qualifier: `15_minute`, `4_hour`,
    `8_hour_funding_aligned`. Anything that does not parse - `daily_close`,
    `monthly_month_end` - is not an intraday cadence and is left to the callers above.
    """
    parts = cadence.split("_")
    if len(parts) < 2 or not parts[0].isdigit():
        return None
    seconds = _CADENCE_UNIT_SECONDS.get(parts[1])
    if seconds is None:
        return None
    return timedelta(seconds=int(parts[0]) * seconds)


def _on_the_clock(ts: pl.Series, interval: timedelta) -> pl.Series:
    # 中文说明
    # 返回距当日零点的时长恰为 ``interval`` 整数倍的时间戳。
    """The timestamps whose time of day is a whole number of ``interval`` past midnight."""
    seconds = int(interval.total_seconds())
    return (
        pl.DataFrame({"ts": ts})
        .filter(
            (
                pl.col("ts").dt.hour().cast(pl.Int64) * 3600
                + pl.col("ts").dt.minute().cast(pl.Int64) * 60
                + pl.col("ts").dt.second().cast(pl.Int64)
            )
            % seconds
            == 0
        )
        .get_column("ts")
    )


def resolve_rebalance_timestamps(
    available_timestamps: pl.Series,
    cadence: str,
    calendar: str = "NYSE",
) -> pl.Series:
    # 中文说明
    # 根据频率、日历和可用数据确定确切的再平衡时间戳。
    #
    # 此函数不累计经过的秒数，也不按固定间隔逐步推进，
    # 而是从实际存在的时间戳中选出符合所声明时间表的那些：
    #
    # - ``monthly_month_end`` → 每个日历月的最后一个可用时间戳
    # - ``weekly_friday_close`` / ``weekly_friday`` → 每个 ISO 周的最后一个可用时间戳
    #   （通常为周五，若周五休市则为周四）
    # - ``daily_*`` 以及未指定间隔的更低频率 → 每个可用时间戳
    # - ``8_hour_*`` / ``15_minute`` 及其他所有固定间隔的频率 → 按该间隔在时钟上
    #   明确构造的时间点，不能假定数据已经对齐。此处以前写的是
    #   “每个可用时间戳……已经具有正确的粒度”，
    #   但 nasdaq100_microstructure 并不满足这个前提。
    #   自公开提交 ``83141459`` 起，下方分支就已显式构造
    #   时间表，但说明一直没有随之更新。
    #
    # 参数
    # ----------
    # available_timestamps : pl.Series
    #     来自预测或价格数据、已排序且无重复的时间戳。
    # cadence : str
    #     setup.yaml 中的再平衡频率。
    # calendar : str
    #     交易日历名称（供后续筛选交易时段时使用）。
    #
    # 返回值
    # -------
    # pl.Series
    #     available_timestamps 中符合所声明时间表的子集。
    """Resolve exact rebalance timestamps from cadence + calendar + available data.

    Instead of counting elapsed seconds or stepping by fixed intervals, this
    function selects the actual timestamps that match the declared schedule:

    - ``monthly_month_end`` → last available timestamp in each calendar month
    - ``weekly_friday_close`` / ``weekly_friday`` → last available timestamp
      in each ISO week (typically Friday, or Thursday if Friday is a holiday)
    - ``daily_*`` and coarser cadences naming no interval → every available timestamp
    - ``8_hour_*`` / ``15_minute`` and every other fixed-interval cadence → the slots
      on the clock at that interval, constructed rather than assumed. This line used
      to say "every available timestamp ... already at the correct granularity",
      which is the precondition nasdaq100_microstructure did not meet;
      the branch below has constructed the
      schedule since public ``83141459`` and the description had not followed it.

    Parameters
    ----------
    available_timestamps : pl.Series
        Sorted unique timestamps from predictions or prices.
    cadence : str
        Rebalance cadence from setup.yaml.
    calendar : str
        Trading calendar name (used for future session filtering).

    Returns
    -------
    pl.Series
        Subset of available_timestamps matching the declared schedule.
    """
    if available_timestamps.is_empty():
        return available_timestamps

    ts = available_timestamps.unique().sort()

    if cadence == "monthly_month_end":
        # 每个日历月的最后一个可用交易日
        df = pl.DataFrame({"ts": ts}).with_columns(
            year=pl.col("ts").dt.year(),
            month=pl.col("ts").dt.month(),
        )
        month_ends = (
            df.group_by("year", "month").agg(pl.col("ts").max().alias("rebal_ts")).sort("rebal_ts")
        )
        return month_ends["rebal_ts"]

    if cadence in {"weekly", "weekly_friday", "weekly_friday_close"}:
        # 每个 ISO 周的最后一个可用交易日
        df = pl.DataFrame({"ts": ts}).with_columns(
            iso_year=pl.col("ts").dt.iso_year(),
            iso_week=pl.col("ts").dt.week(),
        )
        week_ends = (
            df.group_by("iso_year", "iso_week")
            .agg(pl.col("ts").max().alias("rebal_ts"))
            .sort("rebal_ts")
        )
        return week_ends["rebal_ts"]

    if cadence in {"biweekly", "biweekly_friday_close"}:
        # 每隔一个 ISO 周，取该周的最后一个可用交易日。
        #
        # 按已经过的日历周数判断奇偶性，不能使用解析结果中的列表位置，
        # 也不能使用 `iso_year * 53 + iso_week`。按位置判断会使两组日期交错：如果一个调用方加载的窗口
        # 比另一个晚一周开始，它就会恰好在另一个调用方跳过的那些周进行再平衡。
        # 这样，同一策略会因读取的历史数据长短不同而登记出两份时间表。
        # `* 53` 计数法的问题比表面上更严重：多数 ISO 年只有 52 周，因此计数在这些年份交界时会
        # 一次跳过两个计数单位，悄然产生 7 天或 21 天的间隔。
        #
        # 从一个固定的星期一起计算经过的周数，所得计数自然连续，也不受所选窗口影响。
        df = pl.DataFrame({"ts": ts}).with_columns(
            iso_year=pl.col("ts").dt.iso_year(),
            iso_week=pl.col("ts").dt.week(),
        )
        week_ends = (
            df.group_by("iso_year", "iso_week")
            .agg(pl.col("ts").max().alias("rebal_ts"))
            .with_columns(
                # 该时间戳所在 ISO 周的星期一，以距基准星期一的整周数表示。
                elapsed_weeks=(
                    pl.col("rebal_ts").cast(pl.Date).cast(pl.Int32)
                    - (pl.col("rebal_ts").dt.weekday() - 1)
                    - _BIWEEKLY_EPOCH_DAY
                )
                // 7
            )
            .filter(pl.col("elapsed_weeks") % 2 == 0)
            .sort("rebal_ts")
        )
        return week_ends["rebal_ts"]

    interval = _intraday_cadence_interval(cadence)
    if interval is not None:
        # 显式构造时间表，不能假定面板本身已经符合时间表。
        #
        # 过去，此分支对所有日内频率都原样返回 `ts`，依据是注释所说的
        # “数据已经具有正确的粒度”。代码从未检查过这个前提，
        # 而 nasdaq100_microstructure 并不满足它：其预测面板每分钟都有数据，
        # 所以声明的十五分钟频率实际变成了每分钟决策一次，
        # 回测交易频率是配置值的十五倍
        # 。显式构造时间表后，实际决策时间由声明的频率决定，
        # 任何分辨率的面板都会生成同一份时间表。这正是
        # 第 18 章的频率扫描所需要的，因为各组实验只有这个频率标记不同。
        #
        # 以时钟为基准，不以交易时段的首行为基准。这就是
        # `03_financial_features.py` 已定义的决策时间点（`minute % 15 == 0`），
        # 读者也能明确说出这些时间点：十五分钟频率意味着每个交易时段都在
        # 每一刻钟整点决策，无论面板从几点开始，
        # 也无论当天提早多久收市。如果改用第一行数据作为基准，
        # 那么对于从 10:31 开始的面板（本例计算特征需要一小时预热，
        # 因此正好从这一时刻开始），决策时间就会是 10:31、10:46、11:01，与
        # 案例研究中其他各处对决策时间的说明都不一致。
        return _on_the_clock(ts, interval)

    # 对于未指定间隔的日频及更低频率，每个时间戳都是有效的决策时间点。
    return ts


# ---------------------------------------------------------------------------
# 抽取再平衡时间点
# ---------------------------------------------------------------------------


@cache
def get_rebalance_step(case_study: str, label: str) -> int:
    # 中文说明
    # 从 setup.yaml 返回各标签在向量化回测中抽取时间点的步长。
    #
    # 步长表示每笔交易后要向前推进多少个计划时间点，才能
    # 使持有期互不重叠。它是设计阶段为每个
    # （案例研究，标签）组合确定的属性，写在各案例研究的
    # ``config/setup.yaml`` 的 ``labels.rebalance_step`` 项下。运行时
    # 不进行推断。
    #
    # 参数
    # ----------
    # case_study : str
    #     案例研究标识符（例如 ``"sp500_options"``）。
    # label : str
    #     标签名称（例如 ``"ret_to_expiry"``）。
    #
    # 返回值
    # -------
    # int
    #     再平衡步长（>= 1）。
    #
    # 异常
    # ------
    # KeyError
    #     如果 setup.yaml 中缺少 ``labels.rebalance_step[label]``，则抛出此异常。
    #     必须显式登记新标签。
    """Return the per-label vectorized-backtest thinning step, from setup.yaml.

    The step is the number of schedule slots to advance per trade so that
    holding periods don't overlap. It is a design-time property of the
    (case study, label) pair — authored in each case study's
    ``config/setup.yaml`` under ``labels.rebalance_step``. No inference
    happens at runtime.

    Parameters
    ----------
    case_study : str
        Case study identifier (e.g., ``"sp500_options"``).
    label : str
        Label name (e.g., ``"ret_to_expiry"``).

    Returns
    -------
    int
        Rebalance step (>= 1).

    Raises
    ------
    KeyError
        If ``labels.rebalance_step[label]`` is missing from setup.yaml.
        New labels must be registered explicitly.
    """
    # 始终读取 CASE_STUDIES_DIR 下作为权威配置的 setup.yaml。get_case_study_dir() 使用经环境变量重定向（ML4T_OUTPUT_DIR-redirected）的路径，适用于输出文件。调仓步长声明属于配置，测试也须读取真实值。
    from utils import CASE_STUDIES_DIR

    setup_path = CASE_STUDIES_DIR / case_study / "config" / "setup.yaml"
    setup = yaml.safe_load(setup_path.read_text())
    steps = (setup.get("labels") or {}).get("rebalance_step") or {}
    if label not in steps:
        raise KeyError(
            f"labels.rebalance_step[{label!r}] not declared in "
            f"case_studies/{case_study}/config/setup.yaml. Add it explicitly — "
            f"the step is (schedule cadence, label horizon)-dependent and must "
            f"not be inferred at runtime."
        )
    step = int(steps[label])
    if step < 1:
        raise ValueError(
            f"labels.rebalance_step[{label!r}] = {step!r} in "
            f"case_studies/{case_study}/config/setup.yaml — must be >= 1."
        )
    return step


def resolved_rebalance_step(rebalance_spec: dict | None, case_study: str, label: str) -> int:
    # 中文说明
    # 返回本次运行实际使用的步长。如果规格中记录了步长，就从规格中读取。
    #
    # `setup.yaml` 可以修改，但规格不可变。如果执行时才从 setup.yaml 读取步长，
    # 那么只要在计算哈希值之后、运行之前修改文件，用于计算哈希值的步长与
    # 实际交易的步长就可能不同，而且不会有任何提示。规格记录了实际运行的内容，
    # 因此执行时应读取规格。对于在步长纳入标识之前写成的旧规格，
    # 则回退到 setup.yaml。
    """The step this run executes, taken from the spec when the spec records one.

    `setup.yaml` is mutable and the spec is not. Reading the step from setup.yaml at
    execution time lets a run hash one step and trade another - edit the file between the
    hash and the run and nothing says so. The spec is the record of what was run, so it is
    what execution reads; setup.yaml is the fallback for a spec written before the step
    became part of the identity.
    """
    if rebalance_spec and "step" in rebalance_spec:
        step = int(rebalance_spec["step"])
        if step < 1:
            raise ValueError(f"strategy.rebalance.step must be >= 1, got {step}")
        return step
    return get_rebalance_step(case_study, label)


def resolve_decision_schedule(
    available_timestamps: pl.Series,
    cadence: str,
    step: int = 1,
    calendar: str = "NYSE",
) -> pl.Series:
    # 中文说明
    # 返回策略作出决策的时间戳：在给定频率的时间表上，每次推进 ``step`` 个时间点。
    #
    # 频率和步长共同确定时间表，因此必须一起解析。对于日内频率，
    # 直接把步长计入间隔：八小时频率配合步长三，得到每二十四小时一次的
    # 时间表，无需对已解析的时间点应用 `gather_every`。
    # 两种方法在完整面板上结果相同，在实际面板上却会产生差异。`gather_every` 按行计数，
    # 如果交易场所发生故障，导致缺少一个时间点，此后的每次决策就会永久偏移到
    # 一天中的其他时刻。某个交易时段比其他时段短，也会产生同样的影响。这样一来，
    # 24 小时策略究竟在哪个资金费结算时刻交易，就取决于数据中的缺口，
    # 而非策略本身。
    #
    # 日频及更低频率仍采用按行计数的方式。此时每个计划时间点对应一个交易时段，
    # 正是步长需要计数的单位。而对于月频，即使将步长计入月间隔，
    # 也无法得到固定时长。
    """The timestamps a strategy decides on: the cadence, advanced by ``step`` slots.

    The pair is what fixes the schedule, so it is resolved as a pair. On an intraday cadence
    a step is folded into the interval - eight hours stepped by three is resolved as one
    twenty-four-hour grid - rather than applied as `gather_every` over the resolved slots.
    The two agree on a complete panel and disagree on a real one: `gather_every` counts rows,
    so a venue outage that removes one slot shifts every decision after it to a different
    time of day, permanently, and a session shorter than the rest does the same. Which
    funding time a 24-hour strategy trades on is then a property of the gaps in the data
    rather than of the strategy.

    Daily and coarser cadences keep the row-counting form. A slot there is a session, which
    is the unit the step is meant to count, and folding a step into a monthly interval is not
    a duration in the first place.
    """
    if step < 1:
        raise ValueError(f"rebalance step must be >= 1, got {step}")
    interval = _intraday_cadence_interval(cadence)
    if interval is not None:
        return _on_the_clock(available_timestamps.unique().sort(), interval * step)
    schedule = resolve_rebalance_timestamps(available_timestamps, cadence, calendar)
    return schedule.gather_every(step) if step > 1 else schedule


@cache
def declares_rebalance_step(case_study: str) -> bool:
    # 中文说明
    # *case_study* 是否至少为一个标签声明了 ``labels.rebalance_step``？
    #
    # 要查询单个标签，使用 :func:`declared_rebalance_step`。本函数查询整个案例研究，
    # 因为只有在调用方指定标签时，步长才会写入参与哈希计算的规格。
    # 如果案例研究已声明步长，但调用时未指定标签，所构建规格的标识
    # 就会与运行时登记的标识不同。
    # `build_backtest_spec` 会拒绝这类调用，本函数就是其拒绝调用的判断条件。
    """Does *case_study* declare ``labels.rebalance_step`` for any label at all?

    The per-label question is :func:`declared_rebalance_step`. This is the per-case-study
    one, and it exists because the step is emitted into the hashed spec only for a caller
    that names its label: where a case study declares steps, an unlabelled call builds a
    spec whose identity is not the identity the run registers.
    `build_backtest_spec` refuses such a call, and this is the condition it refuses on.
    """
    from utils import CASE_STUDIES_DIR

    setup_path = CASE_STUDIES_DIR / case_study / "config" / "setup.yaml"
    try:
        setup = yaml.safe_load(setup_path.read_text())
    except (FileNotFoundError, NotADirectoryError):
        return False
    return bool((setup.get("labels") or {}).get("rebalance_step"))


def declared_rebalance_step(case_study: str, label: str) -> int | None:
    # 中文说明
    # 返回为 ``(case_study, label)`` 声明的步长，未声明时返回 None。
    #
    # :func:`get_rebalance_step` 遇到未声明步长的标签会抛出异常。在实际使用步长时，这样处理是恰当的，
    # 因为运行时不得推断步长。构建规格时则需要允许查询返回空值，
    # 因为案例研究没有为某个标签声明步长并不算错误：
    # 它会在每个计划时间点交易，而且其规格必须与步长纳入标识之前生成的规格
    # 逐字节一致。
    """The declared step for ``(case_study, label)``, or None when none is declared.

    :func:`get_rebalance_step` raises for an undeclared label, which is right at the
    point of use: a run must not infer a step. Spec construction needs the softer
    question, because a case study that declares no step for a label is not in error -
    it trades every scheduled slot - and its spec must stay byte-identical to what it
    produced before the step became part of the identity.
    """
    try:
        return get_rebalance_step(case_study, label)
    except (KeyError, FileNotFoundError):
        return None


def thin_to_rebalance_dates(
    predictions: pl.DataFrame,
    cadence: str = "",
    step: int = 1,
    time_col: str = "timestamp",
) -> pl.DataFrame:
    # 中文说明
    # 筛选预测数据，只保留持有期互不重叠的再平衡日期。
    #
    # 向量化回测分两步筛选：
    #
    # 1. **日历对齐** — 只保留符合所声明再平衡频率的预测时间戳
    #    （例如，``weekly_friday`` 只保留周五，
    #    ``monthly_month_end`` 只保留月末）。
    # 2. **无重叠抽样** — 在按日历对齐的日期中，每 ``step`` 个日期保留一个，
    #    避免远期收益率窗口重叠。调用方通过 :func:`get_rebalance_step` 提供
    #    ``step``，该函数从案例研究的 setup.yaml 中查询
    #    ``labels.rebalance_step`` 取得步长。
    #
    # 参数
    # ----------
    # predictions : pl.DataFrame
    #     必须包含 ``time_col`` 列（默认为 ``"timestamp"``）。
    # cadence : str
    #     setup.yaml 中的再平衡频率（例如 ``"monthly_month_end"``）。
    # step : int
    #     每笔交易后向前推进的计划时间点数（1 = 保留每个
    #     已按日历对齐的日期）。必须 >= 1。
    # time_col : str
    #     时间戳列名。
    #
    # 返回值
    # -------
    # pl.DataFrame
    #     筛选后的 DataFrame，仅保留持有期互不重叠的再平衡时间点对应的行。
    """Thin predictions to non-overlapping rebalance dates.

    Two-step thinning for vectorized backtests:

    1. **Calendar alignment** — filter prediction timestamps to those that
       match the declared rebalance cadence (e.g., only Fridays for
       ``weekly_friday``, only month-ends for ``monthly_month_end``).
    2. **Non-overlapping thinning** — keep every ``step``-th calendar-aligned
       date so forward-return windows don't overlap. The caller supplies
       ``step`` via :func:`get_rebalance_step`, which looks it up from
       ``labels.rebalance_step`` in the case study's setup.yaml.

    Parameters
    ----------
    predictions : pl.DataFrame
        Must contain ``time_col`` (default ``"timestamp"``).
    cadence : str
        Rebalance cadence from setup.yaml (e.g., ``"monthly_month_end"``).
    step : int
        Number of schedule slots to advance per trade (1 = keep every
        calendar-aligned date). Must be >= 1.
    time_col : str
        Timestamp column name.

    Returns
    -------
    pl.DataFrame
        Filtered DataFrame with rows at non-overlapping rebalance times.
    """
    all_dates = predictions[time_col].unique().sort()
    n_dates = len(all_dates)
    if n_dates <= 1:
        return predictions

    # 频率和步长共同确定时间表，因此两者一起解析。
    schedule_dates = resolve_decision_schedule(all_dates, cadence, step)

    # 使用半连接筛选，避免 Polars 的 is_in 出现精度不匹配
    # （group_by().agg(max) 可能改变 Datetime 的精度）
    schedule_df = pl.DataFrame({time_col: schedule_dates})
    if schedule_df[time_col].dtype != predictions[time_col].dtype:
        schedule_df = schedule_df.cast({time_col: predictions[time_col].dtype})
    return predictions.join(schedule_df, on=time_col, how="semi")


# ---------------------------------------------------------------------------
# 配置器共用的指标
# ---------------------------------------------------------------------------


def _periods_per_year_from_ann_factor(ann_factor: float) -> int:
    # 中文说明
    # 将年化因子（sqrt(N)）换算回每年的期数。
    """Convert annualization factor (sqrt(N)) back to periods per year."""
    return max(1, round(ann_factor**2))


def compute_allocator_metrics(
    port_returns: pl.Series | list[float],
    weights_df: pl.DataFrame | None = None,
    ann_factor: float = np.sqrt(252),
    time_col: str = "timestamp",
    cost_rate: float = 0.0,
) -> dict:
    # 中文说明
    # 使用 ml4t-diagnostic 的 PortfolioAnalysis 计算配置器的汇总指标。
    #
    # 参数：
    #     port_returns: 各期毛收益率组成的 Series 或列表。如果 cost_rate > 0，
    #         函数会根据换手率扣除成本，计算净收益率。
    #     weights_df: 可选的 DataFrame，包含 [timestamp, symbol, weight] 列，
    #         用于计算集中度和换手率指标。
    #     ann_factor: 年化因子（每年期数的平方根）。
    #     time_col: weights_df 中的时间列名。
    #     cost_rate: 每期按换手率计提成本时使用的费率（例如，0.001 表示 10 个基点）。
    #         当费率 > 0 时，净收益率 = 毛收益率 - 换手率 * cost_rate。
    #
    # 返回值：
    #     字典，包含 PortfolioAnalysis 根据收益率计算的指标，以及根据权重计算的
    #     指标（换手率、HHI、有效押注数、最大权重）。
    """Compute allocator summary metrics using ml4t-diagnostic PortfolioAnalysis.

    Args:
        port_returns: Series or list of per-period gross returns. If cost_rate > 0,
            turnover-adjusted net returns are computed internally.
        weights_df: Optional DataFrame with [timestamp, symbol, weight] for
            computing concentration and turnover metrics.
        ann_factor: Annualization factor (sqrt of periods per year).
        time_col: Time column name in weights_df.
        cost_rate: Per-period cost rate applied to turnover (e.g., 0.001 for 10 bps).
            When > 0, net returns = gross - turnover * cost_rate.

    Returns:
        Dict with return-based metrics from PortfolioAnalysis plus weight-based
        metrics (turnover, HHI, effective bets, max weight).
    """
    import numpy as _np
    from ml4t.diagnostic.evaluation import PortfolioAnalysis

    if isinstance(port_returns, pl.Series):
        rets = port_returns.to_numpy()
    else:
        rets = _np.array(port_returns)

    rets = rets[~_np.isnan(rets)]
    _empty_keys = [
        "sharpe",
        "sortino",
        "calmar",
        "omega",
        "total_return",
        "annual_return",
        "max_drawdown",
        "max_dd_duration",
        "var_95",
        "cvar_95",
        "win_rate",
        "profit_factor",
        "stability",
        "avg_turnover",
        "avg_hhi",
        "eff_bets",
        "avg_max_weight",
    ]
    if len(rets) == 0:
        return {k: 0.0 for k in _empty_keys}

    # --- 基于权重的指标（先计算这些指标，以便扣除成本） ---
    avg_turnover = 0.0
    avg_hhi = 0.0
    eff_bets = 0.0
    avg_max_weight = 0.0
    turnover_per_period = None

    if weights_df is not None and len(weights_df) > 0:
        hhi_ts = (
            weights_df.with_columns(w2=pl.col("weight") ** 2)
            .group_by(time_col)
            .agg(hhi=pl.col("w2").sum(), max_w=pl.col("weight").abs().max())
        )
        avg_hhi = float(hhi_ts["hhi"].mean())
        avg_max_weight = float(hhi_ts["max_w"].mean())
        eff_bets = 1.0 / avg_hhi if avg_hhi > 0 else 0.0

        w_lag = weights_df.sort(time_col, "symbol").with_columns(
            prev_w=pl.col("weight").shift(1).over("symbol").fill_null(0.0)
        )
        to_ts = (
            w_lag.with_columns(delta=(pl.col("weight") - pl.col("prev_w")).abs())
            .group_by(time_col)
            .agg(turnover=pl.col("delta").sum())
        )
        avg_turnover = float(to_ts["turnover"].mean())
        if cost_rate > 0:
            turnover_per_period = to_ts["turnover"].to_numpy()

    # 如果提供了 cost_rate，则扣除交易成本
    if cost_rate > 0 and turnover_per_period is not None:
        n = min(len(rets), len(turnover_per_period))
        rets = rets[:n] - turnover_per_period[:n] * cost_rate
    elif cost_rate > 0:
        rets = rets - avg_turnover * cost_rate

    # --- 使用 PortfolioAnalysis 根据收益率计算的指标 ---
    periods_per_year = _periods_per_year_from_ann_factor(ann_factor)
    pa = PortfolioAnalysis(pl.Series("returns", rets), periods_per_year=periods_per_year)
    stats = pa.compute_summary_stats()
    dd = pa.compute_drawdown_analysis()

    def _safe_round(value: object, digits: int = 4) -> float:
        if isinstance(value, complex):
            value = value.real
        return round(float(value), digits)

    return {
        "sharpe": _safe_round(stats.sharpe_ratio, 4),
        "sortino": _safe_round(stats.sortino_ratio, 4),
        "calmar": _safe_round(stats.calmar_ratio, 4),
        "omega": _safe_round(stats.omega_ratio, 4),
        "total_return": _safe_round(stats.total_return, 6),
        "annual_return": _safe_round(stats.annual_return, 6),
        "max_drawdown": _safe_round(stats.max_drawdown, 6),
        "max_dd_duration": int(dd.max_duration_days),
        "var_95": _safe_round(stats.var_95, 6),
        "cvar_95": _safe_round(stats.cvar_95, 6),
        "win_rate": _safe_round(stats.win_rate, 4),
        "profit_factor": _safe_round(stats.profit_factor, 4),
        "stability": _safe_round(stats.stability, 4),
        "avg_turnover": round(avg_turnover, 6),
        "avg_hhi": round(avg_hhi, 6),
        "eff_bets": round(eff_bets, 2),
        "avg_max_weight": round(avg_max_weight, 6),
    }


def compute_dsr_table(
    returns_by_source: dict[str, pl.Series | np.ndarray],
    periods_per_year: int = 252,
) -> pl.DataFrame:
    # 中文说明
    # 按夏普比率对模型变体排序，并使用 raw-K 方法校正最优变体的选择偏差。
    #
    # 此辅助函数用于对自定义收益率字典做一次性 DSR 分析。它使用
    # **raw-K** 方法统计试验次数（不做 Marchenko-Pastur 或有效秩
    # 校正），因此当变体之间存在相关性时，会高估试验次数。
    #
    # 报告主要 DSR 结果或持久化保存 DSR 数值时，优先使用 cohort_metrics 表：
    #
    #     BacktestExplorer(cs).deflated_sharpe(stage="signal")
    #
    # 此表列出库维护者推荐作为默认值的有效秩（ER）DSR，
    # 同时列出 MP 和 raw-K 结果，供敏感性分析使用。
    #
    # 每个变体都单独计算夏普比率和 PSR（未经多重检验校正的、
    # 策略具有真实投资能力的概率）。最优变体还会得到额外的
    # DSR 列，显示在 K 个受测策略中择优所产生的选择偏差
    # 会使观测到的夏普比率打多少折扣。
    #
    # 参数：
    #     returns_by_source: 将模型名称映射到收益率序列的字典。
    #     periods_per_year: 年化计算使用的每年期数。
    #
    # 返回值：
    #     按夏普比率降序排列的 DataFrame，包含以下列：source, sharpe,
    #     psr_pvalue, deflated_sharpe, expected_max_sharpe, dsr_pvalue,
    #     significant, is_best。
    """Rank model variants by Sharpe with raw-K selection-bias adjustment for the best.

    Ad-hoc utility for one-off DSR analysis over a custom returns dict. Uses
    **raw-K** trial counting (no Marchenko-Pastur or effective-rank
    correction), which overcounts trials when variants are correlated.

    For headline / persisted DSR numbers, prefer the cohort_metrics table:

        BacktestExplorer(cs).deflated_sharpe(stage="signal")

    which surfaces the effective-rank (ER) DSR — the library maintainer's
    recommended default — alongside MP and raw-K for sensitivity.

    Each variant gets its own Sharpe ratio and individual PSR (probability of
    skill without multiple-testing correction). The best variant additionally
    gets DSR columns showing how selection bias across K tested strategies
    deflates the observed Sharpe.

    Args:
        returns_by_source: Dict mapping model name to return series.
        periods_per_year: Annualization periods.

    Returns:
        DataFrame sorted by Sharpe (descending) with columns: source, sharpe,
        psr_pvalue, deflated_sharpe, expected_max_sharpe, dsr_pvalue,
        significant, is_best.
    """
    from ml4t.diagnostic.evaluation.stats import deflated_sharpe_ratio

    freq_map = {252: "daily", 52: "weekly", 12: "monthly", 1: "annual"}
    frequency = freq_map.get(periods_per_year, "daily")

    all_returns = []
    names = []
    for name, ret in returns_by_source.items():
        arr = ret.to_numpy() if isinstance(ret, pl.Series) else np.asarray(ret)
        all_returns.append(arr)
        names.append(name)

    if not all_returns:
        return pl.DataFrame(
            schema={
                "source": pl.Utf8,
                "sharpe": pl.Float64,
                "psr_pvalue": pl.Float64,
                "deflated_sharpe": pl.Float64,
                "expected_max_sharpe": pl.Float64,
                "dsr_pvalue": pl.Float64,
                "significant": pl.Boolean,
                "is_best": pl.Boolean,
            }
        )

    # 各变体的 PSR（单个变体具有真实投资能力的概率，未经多重检验校正）
    per_variant_psr = {}
    sharpes = {}
    for i, name in enumerate(names):
        arr = all_returns[i]
        sr = float(np.mean(arr) / max(np.std(arr, ddof=1), 1e-8) * np.sqrt(periods_per_year))
        sharpes[name] = sr
        try:
            psr = deflated_sharpe_ratio(
                [arr], frequency=frequency, periods_per_year=periods_per_year
            )
            per_variant_psr[name] = psr
        except Exception as exc:
            warnings.warn(f"DSR computation failed for {name}: {exc}", stacklevel=2)
            per_variant_psr[name] = None

    # 综合所有变体的试验结果计算 DSR（校正从 K 个变体中选出最优者所产生的选择偏差）
    # 滤除方差为零的收益率序列（例如测试数据中收益率恒定或全为零的序列）
    valid_returns = [r for r in all_returns if np.std(r, ddof=1) > 1e-10]
    if not valid_returns:
        return pl.DataFrame(
            schema={
                "source": pl.Utf8,
                "sharpe": pl.Float64,
                "psr_pvalue": pl.Float64,
                "deflated_sharpe": pl.Float64,
                "expected_max_sharpe": pl.Float64,
                "dsr_pvalue": pl.Float64,
                "significant": pl.Boolean,
                "is_best": pl.Boolean,
            }
        )
    dsr = deflated_sharpe_ratio(
        valid_returns, frequency=frequency, periods_per_year=periods_per_year
    )

    # 按夏普比率确定最优变体
    best_name = max(sharpes, key=sharpes.get)

    rows = []
    for name in names:
        psr = per_variant_psr.get(name)
        is_best = name == best_name
        rows.append(
            {
                "source": name,
                "sharpe": round(sharpes[name], 4),
                "psr_pvalue": round(psr.p_value, 4) if psr else None,
                "deflated_sharpe": round(dsr.deflated_sharpe, 4) if is_best else None,
                "expected_max_sharpe": round(dsr.expected_max_sharpe, 4) if is_best else None,
                "dsr_pvalue": round(dsr.p_value, 4) if is_best else None,
                "significant": bool(dsr.is_significant) if is_best else None,
                "is_best": is_best,
            }
        )

    # 按夏普比率降序排列，使最优变体位于第 0 行
    df = pl.DataFrame(rows).sort("sharpe", descending=True)
    return df


def print_stage_dsr_summary(
    explorer,
    *,
    stages: tuple[str, ...] = ("signal", "allocation", "cost_sensitivity", "risk_overlay"),
    top_n: int = 20,
    head: int = 10,
    prediction_hashes: tuple[str, ...] | list[str] | None = None,
) -> None:
    # 中文说明
    # 打印案例研究浏览器中各阶段的 DSR / PSR 表。
    #
    # “试过 K 个变体后，排名第一的变体是否具有真实投资能力？”这一选择偏差问题
    # 在流程的每个阶段都有明确含义，适用范围不限于
    # 等权基线。此辅助函数遍历四个阶段，打印各阶段的排名表
    # （列出每个变体的 PSR 和排名第一的变体的 DSR），并
    # 静默跳过没有数据的阶段。
    """Print per-stage DSR / PSR tables for a case-study explorer.

    The selection-bias question — "after K variants were tried, does the leader
    have skill?" — is well-defined at every pipeline stage, not just the
    equal-weight baseline. This helper iterates the four stages, prints the leader
    table for each one (with PSR per variant + DSR for the leader), and
    silently skips stages that have no data.
    """
    for stage in stages:
        display_stage = "equal-weight baseline" if stage == "signal" else stage
        try:
            table = explorer.deflated_sharpe(
                stage=stage, top_n=top_n, prediction_hashes=prediction_hashes
            )
        except ValueError as exc:
            if "zero variance" in str(exc).lower():
                # 显示文字：--- DSR @ `{display_stage}`: 已跳过 (`{exc}`) ---
                print(f"\n--- DSR @ {display_stage}: skipped ({exc}) ---")
                continue
            raise
        except Exception as exc:  # pragma: no cover
            # 显示文字：--- DSR @ `{display_stage}`: 出错 (`{exc}`) ---
            print(f"\n--- DSR @ {display_stage}: error ({exc}) ---")
            continue
        if table is None or table.is_empty():
            continue
        print(f"\n--- DSR @ {display_stage} (K={table.height}) ---")
        print(table.head(head))


def infer_session_alignment(calendar: str | None) -> bool:
    # 中文说明
    # 推断收益率是否应按交易时段对齐。
    """Infer whether returns should be aligned to trading sessions."""
    return bool(calendar and "CME" in str(calendar).upper())


def _extract_session_aligned_returns(result: BacktestResult) -> pl.DataFrame:
    # 中文说明
    # 当 ml4t-backtest 的辅助函数遇到数据类型问题时，重新计算按交易时段对齐的收益率。
    """Rebuild session-aligned returns when ml4t-backtest's helper hits dtype issues."""
    from zoneinfo import ZoneInfo

    from ml4t.backtest.sessions import SessionConfig, assign_session_date

    equity_df = (
        result.to_equity_dataframe()
        .select("timestamp", "equity")
        .with_columns(pl.col("equity").cast(pl.Float64))
    )
    if equity_df.is_empty():
        return pl.DataFrame({"timestamp": pl.Series([], dtype=pl.Date), "daily_return": []})

    session_config = SessionConfig(
        calendar=result.config.calendar,
        timezone=result.config.timezone,
        session_start_time=getattr(result.config, "session_start_time", None),
    )
    tz = ZoneInfo(session_config.timezone)
    session_start_hour = session_config.get_session_start_hour()
    session_start_minute = session_config.get_session_start_minute()
    timestamps = equity_df["timestamp"].to_list()
    session_dates = [
        assign_session_date(ts, tz, session_start_hour, session_start_minute) for ts in timestamps
    ]

    daily = (
        pl.DataFrame(
            {
                "timestamp": timestamps,
                "equity": equity_df["equity"].to_list(),
                "session_date": session_dates,
            },
            strict=False,
        )
        .group_by("session_date")
        .agg(
            pl.col("equity").first().alias("open_equity"),
            pl.col("equity").last().alias("close_equity"),
        )
        .sort("session_date")
    )

    prev_close = daily.select(pl.col("close_equity").shift(1)).to_series()
    return (
        daily.with_columns(
            ((pl.col("close_equity") - prev_close) / prev_close)
            .fill_null(0.0)
            .alias("daily_return")
        )
        .select(pl.col("session_date").cast(pl.Date).alias("timestamp"), "daily_return")
        .sort("timestamp")
        .unique("timestamp", keep="last")
    )


def extract_daily_returns_frame(
    result: BacktestResult,
    calendar: str | None = None,
    session_aligned: bool | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 从 BacktestResult 中提取每日收益率及其对应日期。
    #
    # 优先使用 `to_daily_pnl()`，以便输出包含 date/session_date 标签。
    """Extract daily returns with dates from BacktestResult.

    Prefers `to_daily_pnl()` so output includes date/session_date labels.
    """
    if session_aligned is None:
        cal = calendar
        if cal is None and hasattr(result, "config") and result.config is not None:
            cal = getattr(result.config, "calendar", None)
        session_aligned = infer_session_alignment(cal)

    if hasattr(result, "to_daily_pnl"):
        try:
            daily = result.to_daily_pnl(session_aligned=session_aligned)
        except TypeError:
            if session_aligned and getattr(result, "config", None) is not None:
                return _extract_session_aligned_returns(result)
            daily = None
        if daily is not None:
            if daily.is_empty():
                return pl.DataFrame({"timestamp": pl.Series([], dtype=pl.Date), "daily_return": []})
            date_col = "session_date" if "session_date" in daily.columns else "date"
            if date_col not in daily.columns:
                msg = f"to_daily_pnl() missing date column. Columns: {daily.columns}"
                raise ValueError(msg)
            return (
                daily.select(
                    pl.col(date_col).cast(pl.Date).alias("timestamp"),
                    pl.col("return_pct").cast(pl.Float64).alias("daily_return"),
                )
                .sort("timestamp")
                .unique("timestamp", keep="last")
            )

    if hasattr(result, "to_daily_returns"):
        daily_returns = result.to_daily_returns(
            calendar=calendar,
            session_aligned=session_aligned,
        )
        if not isinstance(daily_returns, pl.Series):
            daily_returns = pl.Series("daily_return", np.asarray(daily_returns, dtype=float))
        return pl.DataFrame(
            {"date_idx": np.arange(len(daily_returns)), "daily_return": daily_returns}
        )

    if hasattr(result, "to_returns_series"):
        rets = result.to_returns_series()
        if not isinstance(rets, pl.Series):
            rets = pl.Series("daily_return", np.asarray(rets, dtype=float))
        return pl.DataFrame({"date_idx": np.arange(len(rets)), "daily_return": rets})

    msg = "BacktestResult has no daily or period returns export method"
    raise AttributeError(msg)


def aggregate_timestamped_returns_to_daily(
    returns_df: pl.DataFrame,
    *,
    timestamp_col: str = "timestamp",
    return_col: str = "ret",
    calendar: str | None = None,
    session_aligned: bool | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 将带时间戳的各期收益率聚合为每日收益率。
    #
    # 对于采用 CME 时段划分方式的交易，若可确定时间戳所属的交易日，则按该交易日汇总。
    """Aggregate timestamped period returns to daily returns.

    For CME-style sessions, uses session-date assignment when available.
    """
    if returns_df.is_empty():
        return pl.DataFrame({"timestamp": pl.Series([], dtype=pl.Date), "daily_return": []})

    if timestamp_col not in returns_df.columns or return_col not in returns_df.columns:
        msg = f"Expected columns '{timestamp_col}' and '{return_col}'. Got: {returns_df.columns}"
        raise ValueError(msg)

    out = returns_df.select([timestamp_col, return_col]).drop_nulls()
    if out.is_empty():
        return pl.DataFrame({"timestamp": pl.Series([], dtype=pl.Date), "daily_return": []})

    if out[timestamp_col].dtype == pl.Utf8:
        out = out.with_columns(pl.col(timestamp_col).str.to_datetime(strict=False))

    if session_aligned is None:
        session_aligned = infer_session_alignment(calendar)

    if session_aligned:
        try:
            from zoneinfo import ZoneInfo

            from ml4t.backtest.sessions import SessionConfig, assign_session_date

            cfg = SessionConfig(calendar=str(calendar or "CME_Equity"))
            tz = ZoneInfo(cfg.timezone)
            sh = cfg.get_session_start_hour()
            sm = cfg.get_session_start_minute()
            ts = out[timestamp_col].to_list()
            session_dates = [assign_session_date(t, tz, sh, sm).date() for t in ts]
            out = out.with_columns(pl.Series("timestamp", session_dates, dtype=pl.Date))
        except Exception:
            out = out.with_columns(pl.col(timestamp_col).dt.date().alias("timestamp"))
    else:
        out = out.with_columns(pl.col(timestamp_col).dt.date().alias("timestamp"))

    return (
        out.group_by("timestamp")
        .agg(daily_return=((1.0 + pl.col(return_col)).product() - 1.0))
        .sort("timestamp")
    )


# ---------------------------------------------------------------------------
# 提取配置
# ---------------------------------------------------------------------------


def get_backtest_config(case_study_id: str) -> BacktestConfig:
    # 中文说明
    # 从 setup.yaml 中提取回测配置。
    #
    # 将结构各异的成本配置统一转换为
    # (commission_bps, slippage_bps) 二元组。
    #
    # 参数：
    #     case_study_id: 案例研究标识符
    #
    # 返回值：
    #     BacktestConfig，包含规范化的成本和执行参数
    """Extract backtesting configuration from setup.yaml.

    Normalizes the heterogeneous costs sections into a uniform
    (commission_bps, slippage_bps) pair.

    Args:
        case_study_id: Case study identifier

    Returns:
        BacktestConfig with normalized cost and execution parameters
    """
    case_dir = get_case_study_dir(case_study_id)
    setup = yaml.safe_load((case_dir / "config" / "setup.yaml").read_text())
    market_semantics = resolve_market_semantics(case_study_id, setup)

    labels = setup["labels"]
    evaluation = setup["evaluation"]
    decision = setup.get("decision", {})
    mapping = setup.get("mapping", {})
    costs = setup.get("costs", {})

    # 将成本统一转换为 (commission_bps, slippage_bps)
    commission_bps, slippage_bps = _normalize_costs(costs, case_study_id)

    # 根据映射配置中表示头寸状态空间的词元，判断是否构建多空组合。
    # 仅含空头的状态（如 short_straddle_hedged）不应触发横截面
    # 多空组合的构建。
    position_space = str(mapping.get("position_state_space", "long_only")).strip().lower()
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", position_space) if tok]
    long_short = "long" in tokens and "short" in tokens

    # 按优先级确定频率：entry_cadence > cadence > bar_frequency > 默认值
    cadence = (
        decision.get("entry_cadence")
        or decision.get("cadence")
        or decision.get("bar_frequency")
        or "monthly_month_end"
    )

    backtest_block = setup.get("backtest", {}) or {}
    rebalance_block = backtest_block.get("rebalance", {}) or {}
    default_rebal = rebalance_block.get("default", {}) or {}

    # 执行参数的默认值统一由引擎提供。笔记本中
    # 绝不能声明局部 INITIAL_CASH / SHARE_TYPE 常量。迁移期间若未配置，
    # 则沿用笔记本原有的默认值。案例研究的 setup.yaml
    # 应显式声明 ``execution:`` 配置块。
    execution = setup.get("execution", {}) or {}
    initial_cash = float(execution.get("initial_cash", 100_000.0))
    share_type = str(execution.get("share_type", "integer"))

    # 按标签覆盖默认设置。`entry_cadence_by_label` 遵循上述 `entry_cadence > cadence`
    # 优先级。若两项设置中都没有某个标签，该标签按案例研究的默认频率交易。
    cadence_by_label = {
        str(k): str(v)
        for k, v in (
            decision.get("entry_cadence_by_label") or decision.get("cadence_by_label") or {}
        ).items()
    }
    _declared = set(labels.get("variants") or []) | {labels["primary"]}
    _unknown = sorted(set(cadence_by_label) - _declared)
    if _unknown:
        raise ValueError(
            f"decision.cadence_by_label names {_unknown} which are not declared in labels "
            f"for {case_study_id}; known labels: {sorted(_declared)}"
        )

    return BacktestConfig(
        case_study_id=case_study_id,
        primary_label=labels["primary"],
        label_buffer=labels.get("buffer", ""),
        calendar=market_semantics.get("calendar") or evaluation.get("calendar", "NYSE"),
        cadence=cadence,
        execution_delay=decision.get("execution_delay", "next_bar_open"),
        commission_bps=commission_bps,
        slippage_bps=slippage_bps,
        costs_class=costs.get("class", "material"),
        long_short=long_short,
        holdout_start=evaluation.get("holdout_start", ""),
        holdout_end=evaluation.get("holdout_end", ""),
        n_splits=evaluation.get("n_splits", 1),
        raw_costs=costs,
        min_weight_change=float(default_rebal.get("min_weight_change", 0.005)),
        min_trade_value=float(default_rebal.get("min_trade_value", 100.0)),
        initial_cash=initial_cash,
        share_type=share_type,
        cadence_by_label=cadence_by_label,
    )


def get_benchmark_rebalance_thresholds(case_study_id: str) -> tuple[float, float]:
    # 中文说明
    # 返回基准组合配置中的 (min_weight_change, min_trade_value)。
    #
    # 从 setup.yaml:backtest.rebalance.benchmark 读取。基准组合对整个
    # 投资范围内的资产等权配置，需要禁用阈值（单项资产的权重 = 1/N，
    # 只要投资范围的规模合理，该权重就低于默认阈值 0.5%），因此此配置
    # 通常返回 (0.0, 0.0)。若未声明
    # 基准配置块，则使用默认配置。
    """Return (min_weight_change, min_trade_value) for the benchmark profile.

    Read from setup.yaml:backtest.rebalance.benchmark. The benchmark — full-
    universe equal-weight — needs thresholds disabled (per-asset weight = 1/N
    is below the default 0.5% for any reasonable universe), so this profile
    typically returns (0.0, 0.0). Falls back to the default profile if no
    benchmark block is declared.
    """
    case_dir = get_case_study_dir(case_study_id)
    setup = yaml.safe_load((case_dir / "config" / "setup.yaml").read_text())
    rebal = (setup.get("backtest", {}) or {}).get("rebalance", {}) or {}
    bench = rebal.get("benchmark") or rebal.get("default") or {}
    return (
        float(bench.get("min_weight_change", 0.0)),
        float(bench.get("min_trade_value", 0.0)),
    )


def _normalize_costs(costs: dict, case_study_id: str) -> tuple[float, float]:
    # 中文说明
    # 将不同的成本结构转换为 (commission_bps, slippage_bps)。
    #
    # 返回值：
    #     (commission_bps, slippage_bps) — 两者均以基点为单位
    """Convert heterogeneous cost structures to (commission_bps, slippage_bps).

    Returns:
        (commission_bps, slippage_bps) — both in basis points
    """
    if not costs or costs.get("class") == "negligible":
        return 0.0, 0.0

    # 大多数案例研究：per_leg_cost_bps_range → 区间中点
    if "per_leg_cost_bps_range" in costs:
        lo, hi = costs["per_leg_cost_bps_range"]
        midpoint = (lo + hi) / 2
        # 将成本按约 60/40 的比例分摊至佣金和滑点
        return midpoint * 0.6, midpoint * 0.4

    # 加密资产：fee_schedule 分列吃单和挂单费率
    if "fee_schedule" in costs:
        fee = costs["fee_schedule"]
        taker = fee.get("taker_bps", 4)
        maker = fee.get("maker_bps", 2)
        # 采用吃单费率作保守估计（大多数散户交易都是吃单）
        return float(taker), 1.0  # 流动性好的加密资产滑点很小

    # 往返交易成本
    if "round_trip_cost_bps" in costs:
        rt = costs["round_trip_cost_bps"]
        per_leg = rt / 2
        return per_leg * 0.6, per_leg * 0.4

    # 备用方案：适用于 cme_futures（commission_per_contract + spread_ticks）
    # 及其他非标准成本结构。对于 CME 期货，要将成本准确换算为基点，
    # 需要知道具体合约的名义价值。对于由 30 个品种组成的投资范围，
    # 以 7 个基点估算总成本是合理的。
    return 5.0, 2.0
