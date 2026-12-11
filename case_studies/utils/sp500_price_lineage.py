# 中文说明
# 按各时点的证券身份区分的标普 500 成分股价格。
#
# ``load_sp500_daily_bars`` 返回实际收盘价和累计价格调整因子 ``adj_factor``。
# 在 ``close * adj_factor`` 这一序列中，拆股、
# 反向拆股或派发现金股利不再表现为价格变动。
# ``sp500_equity_option_analytics/02_labels`` 的每个标签都由这一序列构建。
#
# 当交易所将一个交易代码重新分配给另一只证券时，因子会从 1.0 重新开始，
# 因此跨越这一边界的序列会出现跳变。对所持证券而言，这次跳变既不是价格变动，
# 也不是公司行动。这些行情数据的两种用途都需要识别这一边界，
# 但处理方式不同：收益率序列可以将边界处的收益率留空，
# 回测价格面板则不能将该处的价格留空。这里同时提供两种形式，
# 因此边界只需定义一次。
"""Point-in-time S&P 500 prices that respect security identity boundaries.

``load_sp500_daily_bars`` returns the close as it printed plus ``adj_factor``, a
cumulative price factor. ``close * adj_factor`` is the series in which a split, a
reverse split or a cash dividend is no longer a price move, and it is what
``sp500_equity_option_analytics/02_labels`` builds every label from.

The factor restarts at 1.0 when the exchange reassigns a ticker to a new
security, so a series taken across that boundary carries a jump that is neither a
price move nor a corporate action on the security being held. Both consumers of
these bars need that boundary, and they need it in different shapes: a return
series can leave it null, a backtest price panel cannot. Both shapes are here so
the boundary is defined once.
"""

from __future__ import annotations

import polars as pl

PRICE_COLS = ("open", "high", "low", "close")


def validate_reconciled_returns(frame: pl.DataFrame) -> None:
    # 中文说明
    # 如果收益率跨越证券身份边界，则报错。
    #
    # 如果某行的 ``sec_id`` 与同一交易代码上一行的值不同，``identity_boundary`` 就会标记该行，
    # 而 ``clean_log_return`` 是在 ``(symbol, sec_id)`` 组内通过差分计算的。
    # 当一只证券重新使用曾由另一只证券接用的交易代码时，这两者就会不一致：
    # 恢复使用该代码后首行的收益率，会以上次使用该代码时的末行为基准计算，
    # 跨过了另一只证券使用该代码的整段时间。本检查会拒绝这样的收益率。
    """Fail if a return crosses a security identity boundary.

    ``identity_boundary`` marks a row whose ``sec_id`` differs from the previous row of
    its ticker, and ``clean_log_return`` is differenced within ``(symbol, sec_id)``. The
    two disagree when a security returns to a ticker after another held it: the return
    on its first row back is then taken against its last row before, across the other
    security's tenure, and this refuses it.
    """
    required = {"sec_id", "clean_log_return", "identity_boundary"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Reconciled returns missing columns: {sorted(missing)}")
    if frame.filter(pl.col("identity_boundary") & pl.col("clean_log_return").is_not_null()).height:
        raise ValueError("A return crosses a security identity boundary")


def _validated(prices: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 检查两种输出形式都依赖的行情数据列，并标记每个证券身份边界。
    """Check the bar columns both shapes depend on, and mark each identity boundary."""
    required = {"timestamp", "symbol", "sec_id", "close", "adj_factor"}
    missing = required - set(prices.columns)
    if missing:
        raise ValueError(f"Underlying bars missing columns: {sorted(missing)}")
    if prices.select(pl.struct("timestamp", "symbol").is_duplicated().any()).item():
        raise ValueError("Underlying bars contain duplicate timestamp-symbol keys")
    if prices["sec_id"].null_count():
        raise ValueError("Underlying bars contain null sec_id values")
    invalid_levels = prices.filter(
        ((pl.col("close").is_not_null()) & (pl.col("close") <= 0))
        | ((pl.col("adj_factor").is_not_null()) & (pl.col("adj_factor") <= 0))
    )
    if not invalid_levels.is_empty():
        raise ValueError(
            f"Underlying bars contain nonpositive price/factor rows: {invalid_levels.height}"
        )
    return prices.sort(["symbol", "timestamp"]).with_columns(
        (pl.col("close") * pl.col("adj_factor")).alias("adjusted_close"),
        (
            pl.col("sec_id").shift(1).over("symbol").is_not_null()
            & (pl.col("sec_id") != pl.col("sec_id").shift(1).over("symbol"))
        ).alias("identity_boundary"),
    )


def reconcile_underlying_log_returns(prices: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 在 ``sec_id`` 保持不变的各区段内计算复权后的日对数收益率。
    """Compute adjusted daily log returns within stable ``sec_id`` segments."""
    frame = _validated(prices).with_columns(
        pl.col("adjusted_close").log().diff().over(["symbol", "sec_id"]).alias("clean_log_return")
    )
    validate_reconciled_returns(frame)
    return frame


def adjustment_scale(bars: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 返回每个 ``(symbol, timestamp)`` 对应的乘数，用于对实际成交价进行前复权。
    #
    # 这个乘数的计算包含两部分。``adj_factor`` 消除公司行动对价格的影响。随后，
    # 对同一交易代码首段之后的每个 ``sec_id`` 区段重新缩放，使其起点与前一区段的
    # 收盘价衔接。这样，两只证券各自的收益率都得以保留，切换本身产生的收益率为零，
    # 也就不会出现因子从 1.0 重新开始时产生的跳变。
    # 这相当于把 ``cme_futures`` 处理合约换月的方法用于交易代码重新分配。
    # 回测行情源读取的是价格水平，
    # 因此它无法像 :func:`reconcile_underlying_log_returns` 那样
    # 表示某处的收益率不存在。
    #
    # 最后，将每个交易代码的序列锚定在实际收盘价上，使其**最后**一行等于当日实际收盘价。
    # 这样得到的才是前复权价格，而不是指数。价格水平有实际影响：本案例根据固定的
    # 现金预算，以整股为单位确定头寸大小。如果直接使用因子自身的尺度，AAPL 的价格
    # 会接近 4000，而非接近 130，
    # 此时股数取整就会造成不可忽略的配置误差。
    #
    # **请传入完整的历史行情数据。** 上述两部分计算都取决于一个交易代码的所有区段，
    # 也取决于哪一行是最后一行。因此，从按日期筛选的数据框中算出的缩放系数
    # 既取决于交易日，也取决于所选窗口，
    # 两个窗口就会对同一日期给出不同的系数。实际就会出现这种情况：
    # 处理留出集时，程序会将分别加载的验证集和留出集数据拼接起来，
    # 为按滚动波动率分配资金的策略提供预热期。如果缩放系数随窗口而变，
    # 接缝处就会出现虚假收益。GE 的 1-for-8 反向拆股发生在留出集所覆盖的年份，其接缝处的虚假收益就达 8x。
    """Return the per ``(symbol, timestamp)`` multiplier that back-adjusts a printed price.

    Two things go into it. ``adj_factor`` removes the corporate action. Then each
    ``sec_id`` segment after a ticker's first is rescaled to meet the level the
    previous segment closed at, so the two securities keep their own returns and
    the changeover contributes zero rather than the jump a factor restarting at
    1.0 would produce - the treatment ``cme_futures`` gives a contract roll,
    applied to a ticker reassignment. A backtest feed reads a level, so unlike
    :func:`reconcile_underlying_log_returns` it cannot say that a return does not
    exist.

    Finally the series is anchored so each ticker's **last** row equals the close
    that printed, which is what makes it a back-adjusted price rather than an
    index. The level is not cosmetic: this case study sizes positions in whole
    shares against a fixed cash budget, and on the factor's own scale AAPL sits
    near 4000 instead of near 130, which turns integer rounding into a material
    allocation error.

    **Pass the complete bar history.** Both halves depend on every segment a
    ticker has and on which row is its last, so a scale derived from a
    date-filtered frame is a function of the window as well as the session, and
    two windows would disagree about the same date. That is not hypothetical:
    the holdout path concatenates a validation load and a holdout load to give
    the rolling-volatility allocators their burn-in, and a window-dependent
    scale puts a fabricated return on the seam - 8x for GE, whose 1-for-8 falls
    inside the holdout year.
    """
    frame = _validated(bars).with_columns(
        pl.col("identity_boundary").cum_sum().over("symbol").alias("_seg")
    )
    splice = (
        frame.group_by("symbol", "_seg")
        .agg(
            pl.col("adjusted_close").first().alias("_open"),
            pl.col("adjusted_close").last().alias("_close"),
        )
        .sort("symbol", "_seg")
        .with_columns((pl.col("_close").shift(1) / pl.col("_open")).over("symbol").alias("_step"))
    )
    # 交易代码的第一区段没有可供衔接的前一区段，因此该段的 `_step` 为空。
    # 其他位置出现空值，意味着有空的收盘价参与了比值计算，
    # 而 `_validated` 允许收盘价为空。若填补这样的空值，就会在没有提示的情况下跳过拼接，
    # 使所有后续区段都带上错误的偏移量，直到计算盈亏时才会显现。
    unspliceable = splice.filter((pl.col("_seg") > 0) & pl.col("_step").is_null())
    if not unspliceable.is_empty():
        raise ValueError(
            "cannot splice a security identity boundary whose adjusted close is null: "
            f"{unspliceable.select('symbol', '_seg').rows()}"
        )
    splice = (
        splice.with_columns(pl.col("_step").fill_null(1.0))
        .with_columns(pl.col("_step").cum_prod().over("symbol").alias("_splice"))
        .select("symbol", "_seg", "_splice")
    )
    return (
        frame.join(splice, on=["symbol", "_seg"], how="inner")
        .with_columns((pl.col("adj_factor") * pl.col("_splice")).alias("price_scale"))
        .with_columns(
            (
                pl.col("price_scale")
                / pl.col("price_scale").last().over("symbol", order_by="timestamp")
            ).alias("price_scale")
        )
        .select("symbol", "timestamp", "price_scale")
    )


def continuous_adjusted_panel(
    prices: pl.DataFrame,
    *,
    scale: pl.DataFrame,
    price_cols: tuple[str, ...] = PRICE_COLS,
    volume_col: str | None = "volume",
) -> pl.DataFrame:
    # 中文说明
    # 将 :func:`adjustment_scale` 根据完整历史数据算出的缩放系数应用于面板，该面板可以只覆盖其中一个窗口。
    #
    # 将缩放系数作为独立参数传入，结果就只取决于
    # ``(symbol, timestamp)``：调用方在整个序列上计算一次缩放系数，
    # 此后，同一日期无论落在哪个窗口，
    # 结果都一致。
    #
    # 每行的价格乘以一个因子，``volume_col`` 则除以同一因子，
    # 因此 ``price * volume`` 仍等于实际记录的美元成交额。注意，
    # **股数**会随价格水平调整，因此在这个面板上按每股费率计算费用时，
    # 所依据的是调整后的股数，所得费用与实盘按股收取的
    # 佣金不具可比性。
    """Apply a full-history :func:`adjustment_scale` to a panel that may be one window of it.

    Keeping the scale a separate argument is what makes the result a function of
    ``(symbol, timestamp)`` alone: the caller resolves it once over the whole
    series, and every window of that series then agrees about every date it
    contains.

    ``volume_col`` is divided by the same factor its row's price is multiplied
    by, so ``price * volume`` stays the dollar volume that printed. Note that the
    share **count** moves with the level, so a per-share cost schedule evaluated
    on this panel is charged on adjusted share counts and is not comparable to a
    live per-share commission.
    """
    columns = [column for column in price_cols if column in prices.columns]
    if "close" not in columns:
        raise ValueError("the adjusted panel requires a close column")
    if "price_scale" in prices.columns:
        raise ValueError("the panel already carries a price_scale column")

    frame = prices.join(scale, on=["symbol", "timestamp"], how="left")
    unscaled = frame.filter(pl.col("price_scale").is_null())
    if not unscaled.is_empty():
        raise ValueError(
            "the adjustment scale does not cover every panel row; it must be resolved "
            f"over the complete bar history. First uncovered: {unscaled.head(3).rows()}"
        )
    volume = (
        [(pl.col(volume_col) / pl.col("price_scale")).alias(volume_col)]
        if _has(frame, volume_col)
        else []
    )
    return frame.with_columns(
        [(pl.col(column) * pl.col("price_scale")).alias(column) for column in columns] + volume
    ).drop("price_scale")


def _has(frame: pl.DataFrame, column: str | None) -> bool:
    return bool(column) and column in frame.columns
