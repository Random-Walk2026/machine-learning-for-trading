# 中文说明
# 按同一合约、同一交易日历追踪跨式期权组合自身权利金的变动幅度。
"""Absolute moves in a straddle's own premium, followed by contract and by session."""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl

CONTRACT = ["symbol", "strike", "expiration"]


def straddle_premium_moves(
    chains: pl.LazyFrame,
    entries: pl.DataFrame,
    *,
    horizons: Sequence[int],
) -> pl.DataFrame:
    # 中文说明
    # 跨式组合权利金的相对变动绝对值，每次入场一行。
    #
    # 有三处容易写错，而且写错时都不一定报错。第一，期权链保留所有曾经进入平值区间的合约的整个生命周期，因此仅按距到期天数过滤，会追踪到策略在当时根本不会买卖的合约。入场合约应由调用者按实际选择传入，期权链只用于沿时间向前追踪它们。第二，日度面板每天都会重新挑选最接近平值的合约，直接差分会测到切换行权价的影响；因此按 ``(symbol, strike, expiration)`` 配对两条腿，始终跟踪该组特定合约。第三，按行偏移数的是报价条数，不是交易日数。若某合约有一天无报价，就会把价格变动错配到其他日期。用期权链自身的交易日生成索引，并按该索引连接之后的观测；若有缺口，则在该期限得到空值并排除，避免填入错误价格。
    #
    # 参数
    # ----------
    # chains
    #     保留合约完整生命周期的期权链，每个期权腿、交易日及合约组合一行，由 :func:`data.load_sp500_options_straddles_raw` 惰性返回。
    # entries
    #     实际建立的跨式仓位，以 ``symbol``、``strike``、``expiration`` 和 ``timestamp`` 为键。忽略多余的列。
    # horizons
    #     衡量变动所用的交易日偏移量。每个偏移量生成一列 ``h<offset>``。
    #
    # 返回值
    # -------
    # pl.DataFrame
    #     每次入场一行，包含 ``symbol``、``strike``、``expiration``、``timestamp``、``premium``；每个期限另有一列 ``h<offset>``，取值为 ``|premium(t + offset) / premium(t) - 1|``。若该偏移所在交易日没有合约的双边报价，则为空。
    """Absolute relative moves in the straddle premium, one row per entry.

    Three constructions here are easy to get wrong and silent when they are. The chains
    keep the whole life of every contract that reaches the at-the-money band at any point,
    so filtering them by days to maturity alone would follow contracts the strategy would
    never have entered on that date; the entries are therefore supplied by the caller as
    the contracts actually selected, and the chains are read only to follow them forward.
    The daily panel re-picks the contract nearest the money every session, so differencing
    it would measure the switch to a new strike rather than a move in the premium; the
    legs are paired on ``(symbol, strike, expiration)`` and followed through that one
    contract instead. And a row offset counts quotes rather than sessions, so a contract
    that goes unquoted for a day would contribute a mistimed move; the later observation
    is joined on a session index built from the chains' own trading days, and a gap yields
    a null that drops out of the horizon rather than a wrong value.

    Parameters
    ----------
    chains
        Lifecycle-preserving option chains, one row per leg, session and contract, as
        :func:`data.load_sp500_options_straddles_raw` returns them lazily.
    entries
        The straddles actually entered, keyed by ``symbol``, ``strike``, ``expiration``
        and ``timestamp``. Extra columns are ignored.
    horizons
        Session offsets to measure the move over. Each becomes a column ``h<offset>``.

    Returns
    -------
    pl.DataFrame
        One row per entry, carrying ``symbol``, ``strike``, ``expiration``, ``timestamp``,
        ``premium`` and one ``h<offset>`` per horizon holding
        ``|premium(t + offset) / premium(t) - 1|``, null where the contract carries no
        two-sided quote at that offset.
    """
    # 索引要计入期权链有报价的每个交易日，而非只计成功配对的交易日。若用配对后的表构建索引，恰好没有任何合约成功配对的日期就会消失，偏移量也会悄然多走一个交易日。
    sessions = chains.select("timestamp").unique().collect().sort("timestamp").with_row_index("s")
    chain = (
        chains.filter((pl.col("ask") > pl.col("bid")) & (pl.col("bid") > 0))
        .group_by([*CONTRACT, "timestamp"])
        .agg(
            pl.col("call_put").n_unique().alias("n_legs"),
            ((pl.col("ask") + pl.col("bid")) / 2).sum().alias("premium"),
        )
        .filter(pl.col("n_legs") == 2)
        .collect()
        .join(sessions, "timestamp")
    )

    moves = entries.select([*CONTRACT, "timestamp"]).join(
        chain.select([*CONTRACT, "timestamp", "s", "premium"]), on=[*CONTRACT, "timestamp"]
    )
    for horizon in horizons:
        later = chain.select([*CONTRACT, pl.col("s") - horizon, pl.col("premium").alias("later")])
        moves = (
            moves.join(later, on=[*CONTRACT, "s"], how="left")
            .with_columns((pl.col("later") / pl.col("premium") - 1).abs().alias(f"h{horizon}"))
            .drop("later")
        )
    return moves.drop("s")
