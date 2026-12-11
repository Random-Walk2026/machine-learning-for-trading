# 中文说明
# 用于验证回测结果的 ml4t-backtest 适配器。
#
# 接收预先计算的目标权重，通过 ml4t-backtest 的 Engine 和 TargetWeightExecutor 运行，并返回标准化的 BacktestResult。
#
# 为匹配不同框架的行为，支持以下模式：
# - "backtrader"：整股交易、下一根价格柱开盘价成交，预留佣金资金（与 BT 精确匹配）。
# - "vectorbt"：允许零碎股，当前价格柱收盘价成交（与 VBT 匹配）。
# - "lean"：使用经验证的 LEAN 执行和记账语义，采用案例的成本假设。
# - "default"：库的默认设置（下一根价格柱开盘价成交，允许零碎股）。
"""ml4t-backtest adapter for backtesting validation.

Takes pre-computed target weights and runs them through ml4t-backtest's Engine
with TargetWeightExecutor, returning a standardized BacktestResult.

Supports multiple modes to match different framework behaviors:
- "backtrader": Integer shares, next-bar open fills, commission headroom (matches BT exactly)
- "vectorbt": Fractional shares, same-bar close fills (matches VBT)
- "lean": Verified LEAN execution/account semantics with case-study cost assumptions
- "default": Library defaults (next-bar open, fractional shares)
"""

import math
from datetime import datetime

import numpy as np
import pandas as pd
import polars as pl
from ml4t.backtest import (
    BacktestConfig,
    DataFeed,
    Engine,
    Strategy,
)
from ml4t.backtest.config import (
    CommissionType,
    ExecutionMode,
    ExecutionPrice,
    FillOrdering,
    ShareType,
    SlippageType,
)
from ml4t.backtest.execution.rebalancer import RebalanceConfig, TargetWeightExecutor
from ml4t.backtest.types import OrderSide

from validation._library_validation import load_validation_helper
from validation.result import BacktestResult

# 匹配 Backtrader 适配器中为佣金预留的资金，避免因保证金不足而拒单
COMMISSION_HEADROOM = 0.998


def _forward_fill_prices(prices: pl.DataFrame) -> tuple[pl.DataFrame, set[tuple]]:
    # 中文说明
    # 用最近数据向前填补缺少的行情柱，使已有持仓按最近已知收盘价估值。
    #
    # 部分资产（如 CME 农产品和牲畜期货）在某些节假日停市，而其他资产仍交易。如果不填补行情柱，引擎在这些日期会退回到使用 entry_price 估值，造成虚假的账户权益波动。
    #
    # VBT 通过宽表矩阵在内部处理（NaN → ffill）。这里为缺失的（时间戳，资产）组合插入向前填充的行情柱，以重现这种处理。
    #
    # 返回值：
    #     (filled_prices, synthetic_bars)。其中 synthetic_bars 是所有被向前填充的 (timestamp, asset) 元组的集合。策略不可在合成柱上交易，VBT 也会跳过收盘价为 NaN 的资产。
    """Forward-fill missing bars so held positions are valued at last known close.

    Some assets (e.g., CME ag/livestock) don't trade on certain holidays while
    others do. Without synthetic bars, the engine falls back to entry_price for
    position valuation on those dates, creating artificial equity swings.

    VBT handles this internally via its wide-format matrix (NaN → ffill).
    We replicate by inserting forward-filled bars for missing (timestamp, asset) pairs.

    Returns:
        (filled_prices, synthetic_bars) where synthetic_bars is a set of
        (timestamp, asset) tuples that were forward-filled. The strategy should
        NOT trade on synthetic bars (VBT skips NaN-close assets).
    """
    all_timestamps = prices.select("timestamp").unique().sort("timestamp")
    all_assets = prices.select("symbol").unique().sort("symbol")

    # 记录原始（时间戳，资产）组合
    original = set(zip(prices["timestamp"].to_list(), prices["symbol"].to_list(), strict=False))

    # 构造所有（时间戳，资产）组合的完整网格
    grid = all_timestamps.join(all_assets, how="cross")

    # 将已有价格联接到网格上
    filled = grid.join(prices, on=["timestamp", "symbol"], how="left")

    # 按资产向前填充，先按时间戳排序
    filled = filled.sort(["symbol", "timestamp"]).with_columns(
        pl.col("open").forward_fill().over("symbol"),
        pl.col("high").forward_fill().over("symbol"),
        pl.col("low").forward_fill().over("symbol"),
        pl.col("close").forward_fill().over("symbol"),
        pl.col("volume").forward_fill().over("symbol"),
    )

    # 删除仍为空的行，即该资产首根行情柱之前的日期
    filled = filled.drop_nulls("close")

    # 标记合成行情柱
    synthetic = (
        set(zip(filled["timestamp"].to_list(), filled["symbol"].to_list(), strict=False)) - original
    )

    return filled, synthetic


def _filter_late_assets(
    prices: pl.DataFrame, weights: pd.DataFrame
) -> tuple[pl.DataFrame, pd.DataFrame]:
    # 中文说明
    # 剔除价格数据起始日晚于首个权重日期的资产。
    #
    # Backtrader 的 Cerebro 将所有行情源对齐到其中最晚的起始日。纳入价格数据起步较晚的资产（例如 XLC 的数据始于 2018-06-19），会推迟整个模拟的开始时间。这里先筛除这类资产，使两个引擎使用相同的资产池。
    """Remove assets whose price data starts after the first weight date.

    Backtrader's Cerebro aligns all data feeds to the LATEST start date.
    Including a late-starting asset (e.g., XLC starting 2018-06-19) would delay
    the entire simulation. We filter here so both engines use the same universe.
    """
    weight_start = pd.Timestamp(weights.index[0])
    asset_starts = prices.group_by("symbol").agg(pl.col("timestamp").min().alias("start"))
    late = asset_starts.filter(pl.col("start") > pl.lit(weight_start)).select("symbol")
    late_set = set(late["symbol"].to_list())

    if late_set:
        prices = prices.filter(~pl.col("symbol").is_in(late_set))
        weights = weights[[c for c in weights.columns if c not in late_set]]

    return prices, weights


def _align_prices_to_weight_window(
    prices: pl.DataFrame, weights: pd.DataFrame
) -> tuple[pl.DataFrame, pd.DataFrame]:
    # 中文说明
    # 将模拟限制在目标权重可执行的时间窗口。
    #
    # 预计算的案例权重仅应在其自身的日期范围内交易。如果行情源还保留更早或更晚的价格柱，首次再平衡前会多出一段权益持平的预热期，更重要的是，推迟到下一柱成交的订单可能在最后一个目标日期之后才成交。LEAN 在最后一个目标日期结束，ml4t 的一致性验证路径也必须如此。
    """Restrict the simulation to the executable weight window.

    Pre-computed case-study weights are meant to be traded only over their own
    date range. Leaving earlier or later price bars in the feed creates flat
    warm-up periods before the first rebalance and, more importantly, allows
    next-bar fills to occur after the final target date. LEAN stops at the last
    target date, so the ml4t parity path must do the same.
    """
    if weights.empty:
        return prices, weights

    start = pd.Timestamp(weights.index.min()).to_pydatetime()
    end = pd.Timestamp(weights.index.max()).to_pydatetime()
    prices = prices.filter(
        (pl.col("timestamp") >= pl.lit(start)) & (pl.col("timestamp") <= pl.lit(end))
    )
    weights = weights.loc[pd.Timestamp(start) : pd.Timestamp(end)]
    return prices, weights


def _quantize_prices_for_lean(prices: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 匹配 LEAN 日度行情数据的精度。
    #
    # LEAN 的日度 zip 格式以保留 4 位小数的定点整数保存 OHLC 数值。当目标股数接近整股边界时，若 ml4t 使用原始较高精度的 Parquet 价格，而 LEAN 使用量化值，计算结果可能相差一股。
    """Match LEAN daily data precision.

    The LEAN daily zip format stores OHLC values as 4-decimal fixed-point
    integers. Target sizing near integer-share thresholds can change by one
    share if ml4t uses the original higher-precision parquet prices while LEAN
    uses the quantized values.
    """
    return prices.with_columns(
        pl.col("open").round(4),
        pl.col("high").round(4),
        pl.col("low").round(4),
        pl.col("close").round(4),
    )


def _install_synthetic_execution_guard(broker, synthetic_bars: set[tuple]) -> None:
    # 中文说明
    # 防止排队订单在向前填充的合成行情柱上成交。
    #
    # 在面板报价稀疏的日期，LEAN 会向前填充旧价格，以供计算订单大小及估值，但市价单仍等到下一根真实行情柱时成交。如果只向前填充 ml4t 行情源而不设限制，待下一柱执行的订单会错误地在合成开盘价成交。
    """Prevent queued orders from filling on synthetic forward-filled bars.

    LEAN's fill-forward behavior makes stale prices available for sizing and
    valuation on sparse-panel dates, but market orders still wait for the next
    real bar. Forward-filling the ml4t feed without a guard would let pending
    next-bar orders execute against synthetic opens, which is too aggressive.
    """
    if not synthetic_bars:
        return

    synthetic_by_ts: dict[datetime, set[str]] = {}
    for ts, asset in synthetic_bars:
        synthetic_by_ts.setdefault(ts, set()).add(asset)

    original_process_orders = broker._process_orders
    cache_names = (
        "_current_prices",
        "_current_opens",
        "_current_highs",
        "_current_lows",
        "_current_closes",
        "_current_volumes",
        "_current_bids",
        "_current_asks",
        "_current_mids",
        "_current_bid_sizes",
        "_current_ask_sizes",
        "_current_signals",
    )

    def guarded_process_orders(*, use_open: bool = False):
        current_time = broker._current_time
        synthetic_assets = synthetic_by_ts.get(current_time, set()) if current_time else set()
        if not synthetic_assets:
            return original_process_orders(use_open=use_open)

        removed: dict[str, dict[str, object]] = {}
        for name in cache_names:
            cache = getattr(broker, name)
            removed[name] = {
                asset: cache.pop(asset) for asset in synthetic_assets if asset in cache
            }

        try:
            return original_process_orders(use_open=use_open)
        finally:
            for name, values in removed.items():
                getattr(broker, name).update(values)

    broker._process_orders = guarded_process_orders


class PrecomputedWeightStrategy(Strategy):
    # 中文说明
    # 按时间戳读取预先计算的目标权重的策略。
    """Strategy that reads pre-computed target weights per timestamp."""

    def __init__(
        self,
        weights: dict[datetime, dict[str, float]],
        executor: TargetWeightExecutor,
    ) -> None:
        self.executor = executor
        self._weights = weights

    def on_data(self, timestamp, data, context, broker) -> None:
        if timestamp in self._weights:
            self.executor.execute(self._weights[timestamp], data, broker)


class VBTSequentialStrategy(Strategy):
    # 中文说明
    # 与 VectorBT 按顺序处理订单的方式一致的策略。
    #
    # VBT 设置 auto_call_seq=False（默认）、cash_sharing=True 和 update_value=False 时：
    # 1. 只计算一次投资组合价值，保存交易前的快照，即“冻结价值”。
    # 2. 按列的顺序处理资产（透视后按字母排序）。
    # 3. 对每项资产，target_shares = (weight * frozen_value) / price。
    # 4. delta = target_shares - current_position，持仓已经反映之前的成交。
    # 5. 通过 broker._process_orders() 立即成交；现金和持仓依次更新，但所有目标股数都使用同一个 frozen_value。
    # 6. 以现金为上限：若资金不足，券商拒单或部分成交（reject=True）。
    """Strategy matching VectorBT's sequential order processing.

    VBT with auto_call_seq=False (default), cash_sharing=True, update_value=False:
    1. Compute portfolio value ONCE (pre-trade snapshot, "frozen value")
    2. Process assets in COLUMN ORDER (alphabetical from the pivot)
    3. For each asset: target_shares = (weight * frozen_value) / price
    4. delta = target_shares - current_position (position updated by prior fills)
    5. Fill immediately via broker._process_orders() — cash and positions update
       sequentially, but frozen_value stays constant for all target computations.
    6. Cash-capped: broker rejects/partial-fills when insufficient cash (reject=True).
    """

    def __init__(
        self,
        weights: dict[datetime, dict[str, float]],
        column_order: list[str],
        synthetic_bars: set[tuple] | None = None,
    ) -> None:
        self._weights = weights
        self._column_order = column_order
        self._synthetic_bars = synthetic_bars or set()

    def on_data(self, timestamp, data, context, broker) -> None:
        if timestamp not in self._weights:
            return

        target_w = self._weights[timestamp]
        frozen_value = broker.get_account_value()

        for asset in self._column_order:
            weight = target_w.get(asset, 0.0)
            price = data.get(asset, {}).get("close")
            if not price or price <= 0:
                continue

            # 跳过向前填充的合成柱；VBT 同样跳过收盘价为 NaN 的资产
            if (timestamp, asset) in self._synthetic_bars:
                continue

            position = broker.get_position(asset)
            current_shares = position.quantity if position else 0.0

            target_shares = (weight * frozen_value) / price
            delta = target_shares - current_shares

            # 匹配 VBT 的 min_size 过滤条件（默认 1e-8）
            if abs(delta) < 1e-8:
                continue

            if delta > 0:
                broker.submit_order(asset, delta, OrderSide.BUY)
            else:
                broker.submit_order(asset, abs(delta), OrderSide.SELL)

            broker._process_orders()


class SequentialWeightStrategy(Strategy):
    # 中文说明
    # 匹配 Backtrader 在 COC 模式下执行 order_target_percent 的策略。
    #
    # 按排序顺序逐个处理资产。每次下单后调用 broker._process_orders() 使其立即成交，从而用更新后的投资组合价值计算下一项资产的目标。这样能复现 Backtrader 的 cheat-on-close（按当前柱收盘价成交）行为：循环中每一项 order_target_percent 调用都在下一次调用前完成成交。
    #
    # 按 BT 的股数算法精确计算：target_shares = int(target_value / price)，再计算 delta = target_shares - current_shares，避免与先算 delta_value 再除以价格的办法产生取整差异。
    """Strategy matching Backtrader's order_target_percent with COC.

    Processes each asset sequentially in sorted order. After each order,
    calls broker._process_orders() to fill immediately, so the next asset's
    target is computed from the UPDATED portfolio value. This matches
    Backtrader's cheat-on-close behavior where each order_target_percent
    call fills before the next call in the loop.

    Uses BT's exact share computation: target_shares = int(target_value / price),
    then delta = target_shares - current_shares. This avoids rounding differences
    versus computing delta_value first then dividing.
    """

    def __init__(
        self,
        weights: dict[datetime, dict[str, float]],
        min_trade_pct: float = 0.0,
    ) -> None:
        self._weights = weights
        self._min_trade_pct = min_trade_pct

    def on_data(self, timestamp, data, context, broker) -> None:
        if timestamp not in self._weights:
            return

        target_w = self._weights[timestamp]

        for asset in sorted(target_w.keys()):
            target_pct = target_w[asset]
            price = data.get(asset, {}).get("close")
            if not price or price <= 0:
                continue

            # 严格匹配 BT 的 order_target_percent 计算步骤：
            # 1. 目标金额 target_value = getvalue() * target_pct
            # 2. 当前金额 current_value = getvalue(datas=[data])（等于 position.size * close）
            # 3. 若 target > current，则 size = int((target - current) // price)
            # 4. 若 target < current，则 size = int((current - target) // price)
            equity = broker.get_account_value()
            target_value = equity * target_pct

            position = broker.get_position(asset)
            current_shares = position.quantity if position else 0
            current_value = current_shares * price

            if target_value > current_value:
                delta_value = target_value - current_value
                size = int(delta_value // price)
                if size == 0:
                    continue
                broker.submit_order(asset, size, OrderSide.BUY)
            elif target_value < current_value:
                delta_value = current_value - target_value
                size = int(delta_value // price)
                if size == 0:
                    continue
                broker.submit_order(asset, size, OrderSide.SELL)
            else:
                continue

            # 立即处理，与 BT 的 COC 顺序成交行为一致。
            broker._process_orders()


class LeanWeightStrategy(Strategy):
    # 中文说明
    # 匹配 LEAN 案例目标权重协议的策略。
    #
    # LEAN 在各再平衡日按交易前冻结的账户价值计算目标，取整到整股，为每个参与交易的资产提交一张目标订单。随后按配置好的执行规则成交，因此遍历资产期间不能更新用于确定订单大小的账户价值。
    """Strategy matching the LEAN case-study target-weight protocol.

    LEAN sizes from a frozen pre-trade account value on each rebalance date,
    rounds to integer shares, and submits one target order per active asset.
    Orders fill later under the configured engine semantics, so sizing should
    not update during the loop.
    """

    def __init__(self, weights: dict[datetime, dict[str, float]]) -> None:
        self._weights = weights

    @staticmethod
    def _target_quantity(target_weight: float, equity: float, price: float) -> int:
        raw_qty = (target_weight * equity) / price
        if raw_qty >= 0:
            return int(math.floor(raw_qty + 1e-12))
        return -int(math.floor(abs(raw_qty) + 1e-12))

    def on_data(self, timestamp, data, context, broker) -> None:
        if timestamp not in self._weights:
            return

        target_w = self._weights[timestamp]
        frozen_value = broker.get_account_value()

        active_assets = set(target_w.keys())
        active_assets.update(broker.positions.keys())

        for asset in sorted(active_assets):
            price = data.get(asset, {}).get("close")
            if not price or price <= 0:
                continue

            target_qty = self._target_quantity(target_w.get(asset, 0.0), frozen_value, price)
            position = broker.get_position(asset)
            current_qty = int(position.quantity) if position else 0
            delta = target_qty - current_qty
            if delta == 0:
                continue

            if delta > 0:
                broker.submit_order(asset, delta, OrderSide.BUY)
            else:
                broker.submit_order(asset, abs(delta), OrderSide.SELL)


def _prepare_weights(
    weights: pd.DataFrame,
    mode: str = "default",
    commission_headroom: float = COMMISSION_HEADROOM,
) -> dict[datetime, dict[str, float]]:
    # 中文说明
    # 将权重 DataFrame 转换为 {datetime: {asset: weight}} 字典。
    #
    # 在 backtrader/vectorbt 模式下，纳入所有资产，包括零权重标的，这样在资产被移出目标组合时，策略可以平仓。
    #
    # 在 default 模式下，仅纳入非零权重。
    """Convert weights DataFrame to {datetime: {asset: weight}} dict.

    For backtrader/vectorbt modes: include ALL assets (even zero-weight) so the
    strategy can close positions when an asset drops out of the target portfolio.

    For default mode: include only non-zero weights.
    """
    result: dict[datetime, dict[str, float]] = {}
    scale = commission_headroom if mode == "backtrader" else 1.0
    all_cols = sorted(weights.columns)

    for ts in weights.index:
        ts_dt = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts
        row = weights.loc[ts]

        if mode in ("backtrader", "vectorbt"):
            # 包括所有资产，零权重表示卖出或平仓目标。
            w = {col: float(row[col]) * scale for col in all_cols}
            result[ts_dt] = w
        else:
            # 仅保留非零权重；目标中不再出现的持仓另行关闭
            w = {col: float(row[col]) * scale for col in all_cols if row[col] > 0}
            if any(v > 0 for v in w.values()):
                result[ts_dt] = w

    return result


def run_ml4t(
    prices: pl.DataFrame,
    weights: pd.DataFrame,
    initial_cash: float = 1_000_000,
    commission_rate: float = 0.001,
    mode: str = "default",
    same_bar: bool = False,
) -> BacktestResult:
    # 中文说明
    # 按预先计算的目标权重运行 ml4t-backtest。
    #
    # 参数：
    #     prices：含 [timestamp, asset, open, high, low, close, volume] 的 Polars DataFrame。
    #     weights：以 DatetimeIndex 为索引、各资产为列、各单元格为权重的 Pandas DataFrame。
    #     initial_cash：初始资本。
    #     commission_rate：每笔交易的佣金费率，以小数表示（例如 0.001 = 10 个基点）。
    #     mode：配置模式。
    #         - "backtrader"：匹配 Backtrader（整股、下一柱开盘成交、预留费用）。
    #         - "vectorbt"：匹配 VectorBT（允许零碎股、当前柱收盘成交）。
    #         - "lean"：复用已验证的 LEAN 执行与账户配置。
    #         - "default"：使用库的默认设置。
    #     same_bar：若为 True，使用当前柱成交，覆盖预设的成交时点。
    #         在 backtrader 模式下，same_bar=True 对应 BT 的 cheat-on-close。
    #
    # 返回值：
    #     包含权益曲线、成交和指标的 BacktestResult。
    """Run ml4t-backtest with pre-computed target weights.

    Args:
        prices: Polars DataFrame with [timestamp, asset, open, high, low, close, volume]
        weights: Pandas DataFrame with DatetimeIndex, asset columns, weight values
        initial_cash: Starting capital
        commission_rate: Per-trade commission as fraction (e.g., 0.001 = 10 bps)
        mode: Configuration mode:
            - "backtrader": Match Backtrader (integer shares, next-bar open, headroom)
            - "vectorbt": Match VectorBT (fractional, same-bar close)
            - "lean": Reuse the verified LEAN execution/account profile
            - "default": Library defaults
        same_bar: If True, use same-bar execution (overrides preset's fill timing).
            For backtrader mode with same_bar=True, matches BT's cheat-on-close.

    Returns:
        BacktestResult with equity curve, trades, and metrics
    """
    if mode == "backtrader":
        # 筛除行情数据起始日较晚的资产（BT 将所有行情源对齐到其中最晚的起始日）
        prices, weights = _filter_late_assets(prices, weights)
        return _run_backtrader_mode(prices, weights, initial_cash, commission_rate, same_bar)
    elif mode == "vectorbt":
        # VBT 会保留行情数据起始较晚的资产，使用矩阵中的所有列
        return _run_vectorbt_mode(prices, weights, initial_cash, commission_rate)
    elif mode == "lean":
        prices, weights = _align_prices_to_weight_window(prices, weights)
        prices = _quantize_prices_for_lean(prices)
        return _run_lean_mode(prices, weights, initial_cash, commission_rate)
    else:
        prices, weights = _filter_late_assets(prices, weights)
        return _run_default_mode(prices, weights, initial_cash, commission_rate, same_bar)


def _run_backtrader_mode(
    prices: pl.DataFrame,
    weights: pd.DataFrame,
    initial_cash: float,
    commission_rate: float,
    same_bar: bool,
) -> BacktestResult:
    # 中文说明
    # 按与 Backtrader 兼容的配置运行。
    #
    # 当 same_bar=True（cheat-on-close）时，使用 SequentialWeightStrategy 逐个处理资产，订单立即成交，与 BT 的 COC 模式一致：每一笔 order_target_percent 在下一笔处理前已成交。
    #
    # 当 same_bar=False（下一价格柱）时，使用 backtrader 预设的 TargetWeightExecutor。订单排队，在下一柱开盘时成交。
    """Run with Backtrader-compatible configuration.

    For same_bar=True (cheat-on-close): uses SequentialWeightStrategy that
    processes each asset one at a time with immediate fills, matching BT's
    COC behavior where each order_target_percent fills before the next.

    For same_bar=False (next-bar): uses TargetWeightExecutor with the
    backtrader preset. Orders queue and fill at next bar's open.
    """
    config = BacktestConfig.from_preset("backtrader")
    config.initial_cash = initial_cash
    config.commission_rate = commission_rate
    # BT 的默认滑点为零，而预设为 0.1%，覆盖预设以匹配 BT。
    config.slippage_type = SlippageType.NONE
    config.slippage_rate = 0.0

    # 根据佣金所需预留资金缩减权重，并对键排序，与 BT 适配器保持一致
    weight_dict = _prepare_weights(weights, mode="backtrader")

    if same_bar:
        # 匹配 Backtrader 的 cheat-on-close：逐个处理资产，每张订单立即成交并更新投资组合价值，供下一项资产计算目标时使用。
        config.execution_price = ExecutionPrice.CLOSE
        config.execution_mode = ExecutionMode.SAME_BAR

        strategy = SequentialWeightStrategy(weight_dict)
    else:
        # 下一柱模式：用 TargetWeightExecutor 批量处理。按整股交易，阈值设为零；BT 依靠整数取整过滤微小交易，即 shares==0 时不下单。
        rebalance_config = RebalanceConfig(
            allow_fractional=False,
            min_trade_value=0.0,
            min_weight_change=0.0,
        )
        executor = TargetWeightExecutor(config=rebalance_config)
        strategy = PrecomputedWeightStrategy(weight_dict, executor)

    feed = DataFeed(prices_df=prices)
    engine = Engine.from_config(feed, strategy, config)
    result = engine.run()

    return _convert_result(result, "ml4t", initial_cash)


def _run_vectorbt_mode(
    prices: pl.DataFrame,
    weights: pd.DataFrame,
    initial_cash: float,
    commission_rate: float,
) -> BacktestResult:
    # 中文说明
    # 按与 VectorBT 兼容的配置运行。
    #
    # 精确匹配 VBT 的执行方式：
    # - 允许零碎股，当前柱收盘价成交。
    # - 按列顺序处理（VBT 默认 auto_call_seq=False）。
    # - 所有目标均基于不变的交易前投资组合价值计算。
    # - 资金不足时以现金为上限部分成交（reject_on_insufficient_cash=True）。
    #
    # VBT 按列顺序遍历资产（收盘价透视表按字母排序），逐个计算 target_shares = (weight * frozen_value) / price。每次成交后现金与持仓更新，但用于计算订单大小的价值保持不变。
    """Run with VectorBT-compatible configuration.

    Matches VBT's exact execution model:
    - Fractional shares, same-bar close fills
    - Sequential processing in column order (VBT's default auto_call_seq=False)
    - Frozen pre-trade portfolio value for all target computations
    - Cash-capped partial fills (reject_on_insufficient_cash=True)

    VBT processes assets in column order (alphabetical from pivot), computing
    target_shares = (weight * frozen_value) / price for each. Cash and positions
    update after each fill, but the value used for sizing stays constant.
    """
    # 对缺失的行情柱做向前填充，使持仓估值与 VBT 的 ffill 行为一致。
    # 记录哪些行情柱是合成的，以便策略跳过它们（VBT 会跳过当前时点收盘价为 NaN 的资产）。
    # 说明：这样可以绕过 ml4t-backtest 的一个缺陷。broker._update_time() 会用新价格覆盖整个 _current_prices，而不合并已有价格，导致 get_account_value() 对当前时间戳没有行情柱的资产退回到用 entry_price 估值。
    prices, synthetic_bars = _forward_fill_prices(prices)

    config = BacktestConfig.from_preset("vectorbt")
    config.initial_cash = initial_cash
    config.commission_type = CommissionType.PERCENTAGE
    config.commission_rate = commission_rate
    # 顺序处理：通过 broker._process_orders() 每次执行一张订单
    config.fill_ordering = FillOrdering.FIFO
    # 现金约束：现金不足时 VBT 只部分成交，绝不超额分配
    config.reject_on_insufficient_cash = True
    config.partial_fills_allowed = True

    # 根据收盘价透视表确定 VBT 的列顺序
    vectorbt_runner = load_validation_helper("vectorbt_runner")
    close_wide = vectorbt_runner.prices_to_wide(prices)
    column_order = list(close_wide.columns)

    # 纳入所有资产，零权重代表平仓
    weight_dict = _prepare_weights(weights, mode="vectorbt")

    strategy = VBTSequentialStrategy(weight_dict, column_order, synthetic_bars)
    feed = DataFeed(prices_df=prices)

    engine = Engine.from_config(feed, strategy, config)
    result = engine.run()

    return _convert_result(result, "ml4t", initial_cash)


def _run_default_mode(
    prices: pl.DataFrame,
    weights: pd.DataFrame,
    initial_cash: float,
    commission_rate: float,
    same_bar: bool,
) -> BacktestResult:
    # 中文说明
    # 用库的默认设置运行，保持向后兼容。
    """Run with library defaults (backward compatible)."""
    config = BacktestConfig(
        initial_cash=initial_cash,
        commission_type=CommissionType.PERCENTAGE,
        commission_rate=commission_rate,
        slippage_type=SlippageType.NONE,
        slippage_rate=0.0,
        execution_mode=ExecutionMode.SAME_BAR if same_bar else ExecutionMode.NEXT_BAR,
    )

    rebalance_config = RebalanceConfig(
        allow_fractional=True,
        min_trade_value=1.0,
        min_weight_change=0.0001,
    )

    weight_dict = _prepare_weights(weights, mode="default")

    executor = TargetWeightExecutor(config=rebalance_config)
    strategy = PrecomputedWeightStrategy(weight_dict, executor)
    feed = DataFeed(prices_df=prices)

    engine = Engine.from_config(feed, strategy, config)
    result = engine.run()

    return _convert_result(result, "ml4t", initial_cash)


def _run_lean_mode(
    prices: pl.DataFrame,
    weights: pd.DataFrame,
    initial_cash: float,
    commission_rate: float,
) -> BacktestResult:
    # 中文说明
    # 按经过验证、与 LEAN 兼容的执行和账户配置运行。
    """Run with the verified LEAN-compatible execution/account profile."""
    prices, synthetic_bars = _forward_fill_prices(prices)

    config = BacktestConfig.from_preset("lean")
    config.initial_cash = initial_cash
    config.commission_type = CommissionType.PERCENTAGE
    config.commission_rate = commission_rate
    config.slippage_type = SlippageType.NONE
    config.slippage_rate = 0.0

    weight_dict = _prepare_weights(weights, mode="vectorbt")
    strategy = LeanWeightStrategy(weight_dict)
    feed = DataFeed(prices_df=prices)

    engine = Engine.from_config(feed, strategy, config)
    _install_synthetic_execution_guard(engine.broker, synthetic_bars)
    result = engine.run()

    return _convert_result(result, "ml4t-lean", initial_cash)


def _convert_result(result, framework: str, initial_cash: float) -> BacktestResult:
    # 中文说明
    # 将 ml4t-backtest 结果转换为标准格式的 BacktestResult。
    #
    # 成交列表使用单笔订单的成交记录（fills），而不是完整开平仓往返（trades）。这样与 Backtrader 每次成交在日志中单列一条记录的约定一致。
    """Convert ml4t-backtest result to standardized BacktestResult.

    Uses fills (individual orders) rather than trades (round-trips) for the
    trade list. This matches Backtrader's convention where each fill is a
    separate entry in the trade log.
    """
    # 将权益曲线转换为 pandas Series
    eq_dates, eq_values = (
        zip(*result.equity_curve, strict=False) if result.equity_curve else ([], [])
    )
    equity_series = pd.Series(eq_values, index=pd.DatetimeIndex(eq_dates), name="portfolio_value")

    # 使用单笔订单的成交记录，按相同口径与 BT/VBT 比较。BT 将每次买入或卖出单列为一笔交易，ml4t 的“trades”表示开平仓往返。筛除小于 1e-8 的成交：VBT 的 min_size=1e-8 会在内部拒绝它们，而 ml4t 的券商可能将顺序处理产生的浮点尾差记为成交。它们对经济结果没有影响（数十万笔成交的总金额不足 $0.01）。
    trades_data = []
    for f in result.fills:
        qty = abs(f.quantity)
        if qty < 1e-8:
            continue
        trades_data.append(
            {
                "timestamp": f.timestamp,
                "symbol": f.asset,
                "side": f.side.name.lower(),
                "quantity": qty,
                "price": f.price,
                "commission": f.commission,
            }
        )
    trades_df = (
        pd.DataFrame(trades_data)
        if trades_data
        else pd.DataFrame(
            columns=["timestamp", "symbol", "side", "quantity", "price", "commission"]
        )
    )

    return BacktestResult(
        framework=framework,
        equity_curve=equity_series,
        trades=trades_df,
        positions=pd.DataFrame(),
        metrics=result.metrics,
    )
