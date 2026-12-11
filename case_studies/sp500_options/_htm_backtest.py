# 中文说明
# 持有至到期的卖出跨式策略逐日盯市回测。
#
# 这是 sp500_options 中 ``ret_to_expiry`` 的生产回测路径。
# ``backtest_runner.run_backtest`` 调度器将七个案例交给
# ``_run_engine``（ml4t-backtest 的 ``Engine`` 路径），将一个案例交给 ``_run_vectorized``
# （``us_firm_characteristics``，在调仓日计算权重 × y_true），仅将本案例
# 交给专用的 ``_run_htm_daily_mtm``。两条通用路径都无法表示多个建仓批次重叠、
# 每日进行 delta 对冲的组合：``_run_vectorized`` 对每个标的在每个调仓日只有一个盈亏值，
# 而 ``_run_engine`` 无法表示具有固定到期日
# 和预先计算的 delta 路径的期权链合约。
#
# ``config/setup.yaml`` 中声明的策略如下：
#
# - 在每个以周五为周末的交易周的最后一个可用交易日，按 ``y_score``
#   （由以 ``ret_to_expiry`` 为训练目标的模型给出）对标普 500 指数成分股排序，
#   选取前 K 名（K = 20）。
# - 对这 20 只股票各卖出一组平值跨式期权（距到期 ~30 天，行权价 ≈ 现货价）。
# - 此后直至到期，每个交易日都用标的股票进行 delta 对冲：
#   如果跨式头寸的 |净 delta| 超过 ``delta_threshold``，就买卖股票，
#   使净 delta 重新接近零。
# - 跨式头寸到期时以现金结算（不在市场上平仓 → 不产生平仓买卖价差成本）。
#   如果某份合约的报价记录在到期日前终止，它就不会进入到期结算，
#   而是按最后一次卖价买回。
# - 计入的交易成本包括：两条期权腿各自的建仓买卖价差成本、
#   两条腿各自按合约收取的期权佣金、每次调整对冲头寸时的价差成本和按股收取的佣金，
#   以及对买回平仓而非到期结算的合约
#   计收的期权平仓买卖价差成本和佣金。
#
# 资金模型：按每周五的节奏建仓，但每批头寸持有 ~30 天，
# 所以在稳定状态下同时持有 5 批头寸。每批分配总资金的
# ``1/n_roll``，使组合保持满仓。
#
# 输入：
# - ``labels/contract_returns.parquet`` - 每个 (feature_date, symbol, strike,
#   expiration) 对应一行，包含建仓时看涨和看跌期权的中间价、买价、卖价及到期日。
# - ``data/equities/market/sp500/options_straddles_raw/year=YYYY.parquet`` 中的原始逐日期权链，
#   用来跟踪同一合约直至到期的报价、delta、标的价格
#   和结算所需数据。这是提供给读者的精简数据集，
#   完整保留了合约生命周期。它覆盖平值区间候选筛选器
#   （DTE 25-35、|delta| 0.35-0.65、IV 已收敛、
#   买价 >= 0.01、相对价差 <= 0.30）历次选出的全部合约，
#   并保留从首次挂牌至到期的每条逐日观测记录。回测结果与使用
#   AlgoSeek 交付的完整未裁剪数据运行所得的结果逐字节一致。
#
# 输出：将组合日收益率 Series 和指标字典返回给
# ``backtest_runner``，由它按与其他回测相同的方式
# 写入注册表。
"""Daily mark-to-market backtest for the hold-to-expiry short-straddle strategy.

The production backtest path for ``ret_to_expiry`` in sp500_options. The
``backtest_runner.run_backtest`` dispatcher routes seven case studies through
``_run_engine`` (the ml4t-backtest ``Engine`` path), one through ``_run_vectorized``
(``us_firm_characteristics``, weights × y_true on rebalance dates), and this
single specialization through ``_run_htm_daily_mtm``. Neither generic path can
express an overlapping-cohort book with daily delta hedging: ``_run_vectorized``
has one P&L per rebalance date per symbol, and ``_run_engine`` has no notion
of an option-chain instrument with a fixed expiry and pre-computed delta path.

Strategy as declared in ``config/setup.yaml``:

- At the final available session of each Friday week, rank S&P 500 constituents
  by ``y_score`` (from the model trained on ``ret_to_expiry``) and pick the
  top-K = 20.
- For each of the 20, sell one ATM straddle (~30-day DTE, strike ≈ spot).
- Every subsequent trading day until expiry, delta-hedge using the underlying
  stock: if the straddle's |net delta| exceeds ``delta_threshold``, trade shares
  to push net delta back toward zero.
- Let the straddle cash-settle at expiry (no market exit → no exit bid-ask).
  A contract whose quote history ends before its expiration date never reaches
  that settlement and is bought back at its last quoted ask instead.
- Transaction costs applied: entry option bid-ask on both legs, per-contract
  option commission on both legs, per-hedge spread and per-share commission on
  every hedge rebalance, and an exit option bid-ask plus commission on the
  contracts that are bought back rather than settled.

Capital model: the entry cadence is weekly Friday but each cohort holds ~30 days,
so at steady state 5 cohorts are open simultaneously. Each cohort is sized at
``1/n_roll`` of capital so the book is fully invested.

Inputs:
- ``labels/contract_returns.parquet`` - one row per (feature_date, symbol, strike,
  expiration) with entry call/put mid, bid, ask and expiration date.
- Raw daily option chain at ``data/equities/market/sp500/options_straddles_raw/year=YYYY.parquet``
  for tracking same-contract quotes, deltas, underlying prices, and settlement
  inputs through expiration. This is the reader-distributed slim dataset, a
  lifecycle-preserving superset of every contract
  the ATM-band candidate filter (DTE 25-35, |delta| 0.35-0.65, converged IV,
  bid >= 0.01, relative spread <= 0.30) ever picks, with every daily observation
  from first listing through expiration. Backtest results are byte-identical
  to a run against the full unsliced AlgoSeek delivery.

Outputs: a daily portfolio-return Series and a metrics dict, returned to
``backtest_runner`` which handles registry writes identically to any other
backtest.
"""

from __future__ import annotations

import hashlib
import math
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

import numpy as np
import polars as pl

CASE_STUDY_ID = "sp500_options"
TOP_K_DEFAULT = 20
N_ROLL_DEFAULT = 5  # 同时持有 5 批头寸（每周建仓 × 距到期 ~30 天）
DELTA_THRESHOLD_DEFAULT = 0.10  # setup.yaml 中的 hedging_protocol.delta_threshold

# 成本默认值来自 setup.yaml.costs。每条腿的建仓价差取自 contract_returns 的实际
# 买卖报价；这里的数值仅供回退使用。即将推出的券商选择 API 将允许读者
# 在需要按实际收费设置每笔交易的最低费用时，选用特定券商的收费方案；
# 这里默认不强制采用最低收费。
HEDGE_SPREAD_BPS_DEFAULT = 0.5  # 对冲交易名义金额的 0.5 个基点
EQUITY_COMMISSION_PER_SHARE_DEFAULT = 0.0035  # 美元 / 股，IBKR Pro 阶梯收费的最高费率档
OPTION_COMMISSION_PER_CONTRACT_DEFAULT = 1.00  # 美元 / 份合约，含交易所费用、清算费和监管费
OPTION_CONTRACT_MULTIPLIER_DEFAULT = 100


# : 借用的到期日收盘价相对于合约自身最后一个盯市日的标的价格，
# : 允许偏离到什么程度，超过这一范围即视为两者的报价口径不同。拆股时，
# : 标的价格按拆股比例调整，原挂牌行权价却不随之调整，因此一拆二时价格比为
# : 0.50，一拆四时为 0.25，远在此区间之外。此类报价缺口通常持续两周，
# : 这期间正常的市场波动一般远在区间之内。区间有意设得较宽，目的是
# : 区分公司行动与市场波动，而非给市场波动设限。
SPLIT_GUARD_LOW: float = 0.7
SPLIT_GUARD_HIGH: float = 1.4


def option_accounting_parameters(signal: dict[str, Any]) -> dict[str, Any]:
    # 中文说明
    # 解析专用期权引擎使用的所有参与确定回测标识的输入。
    """Resolve every identity-bearing input used by the specialized option engine."""
    import yaml

    from utils.paths import get_case_study_dir

    setup_path = get_case_study_dir(CASE_STUDY_ID) / "config" / "setup.yaml"
    setup = yaml.safe_load(setup_path.read_text())
    costs = setup["costs"]["components"]
    exit_at_max_days = signal.get("exit_at_max_days")
    if exit_at_max_days is not None:
        exit_at_max_days = int(exit_at_max_days)
        if exit_at_max_days < 1:
            raise ValueError("exit_at_max_days must be positive")
    n_roll = int(signal.get("n_roll", N_ROLL_DEFAULT))
    if n_roll < 1:
        raise ValueError("n_roll must be positive")
    option_spread_fraction = float(signal.get("option_spread_fraction", 1.0))
    if not 0 <= option_spread_fraction <= 1:
        raise ValueError("option_spread_fraction must be between zero and one")
    delta_threshold = float(setup["hedging_protocol"]["delta_threshold"])
    if delta_threshold < 0:
        raise ValueError("delta_threshold cannot be negative")
    return {
        # 版本号是 2，不是 1。如果借用的到期日收盘价采用不同的报价口径，
        # 现在会转为平仓处理，不再将挂牌行权价与调整后的标的价格配对结算，
        # 因此入账收益会改变。在版本 1 中，回测标识无法体现这一变化：
        # 引入这项检查前完成的回测具有相同的哈希值，注册表便直接提供了旧结果，
        # 导致修正后的引擎仍返回修正前的数值。出于同样的原因，
        # 允许偏离的区间也是标识的一部分：调整区间就会改变结果。
        "schema_version": 2,
        "settlement_regime_guard": "borrowed_expiration_close_within_split_guard_band",
        "settlement_regime_guard_low": SPLIT_GUARD_LOW,
        "settlement_regime_guard_high": SPLIT_GUARD_HIGH,
        "n_roll": n_roll,
        "portfolio_sizing": "equal_premium_within_cohort_and_fixed_cohort_fraction",
        "delta_hedge": True,
        "delta_threshold": delta_threshold,
        "hedge_spread_bps": float(costs["hedge_spread"]["estimate_bps_of_notional"]),
        "equity_commission_per_share": float(costs["commission"]["equity_per_share"]),
        "option_commission_per_contract": float(costs["commission"]["option_per_contract"]),
        "option_contract_multiplier": OPTION_CONTRACT_MULTIPLIER_DEFAULT,
        "option_spread_fraction": option_spread_fraction,
        "exit_at_max_days": exit_at_max_days,
        "entry_quote": "bid_for_short_call_and_put",
        "daily_mark": "paired_midpoint",
        # 两种处理方式分别命名。持有至到期的头寸按内在价值现金结算；
        # 如果公司行动使合约从期权链中移除，则以期权链最后记录的盯市价格为基准
        # 买回平仓。只声明第一种方式，就会让同一个标识指代两种行为，
        # 回测哈希值也就失去了意义。
        "settlement": (
            "cash_intrinsic_at_expiration"
            if exit_at_max_days is None
            else "ask_for_buy_to_close_at_holding_limit"
        ),
        "delisted_contract_exit": "ask_for_buy_to_close_on_first_unquoted_session_at_prior_mark",
        "hedge_liquidation": "final_observation_close",
    }


def option_data_paths() -> tuple[Path, Path]:
    # 中文说明
    # 解析标准期权数据产物与原始生命周期数据各自的根目录。
    """Resolve the canonical option artifact and raw lifecycle roots."""
    from utils import ML4T_DATA_PATH
    from utils.paths import get_case_study_dir

    labels_dir = get_case_study_dir(CASE_STUDY_ID) / "labels"
    raw_options_dir = ML4T_DATA_PATH / "equities" / "market" / "sp500" / "options_straddles_raw"
    if not (labels_dir / "contract_returns.parquet").is_file():
        raise FileNotFoundError("sp500_options contract_returns.parquet is missing")
    if not raw_options_dir.is_dir():
        raise FileNotFoundError(f"raw option lifecycle directory is missing: {raw_options_dir}")
    return labels_dir, raw_options_dir


@lru_cache(maxsize=64)
def _file_sha256(path_string: str, size: int, modified_ns: int) -> str:
    del size, modified_ns
    digest = hashlib.sha256()
    with Path(path_string).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest_file(path: Path) -> str:
    stat = path.stat()
    return _file_sha256(str(path.resolve()), stat.st_size, stat.st_mtime_ns)


def option_contract_source_identity(labels_dir: Path) -> str:
    # 中文说明
    # 返回精确标识合约筛选结果文件的值。
    """Return the exact contract-selection artifact identity."""
    contract_returns = labels_dir / "contract_returns.parquet"
    if not contract_returns.is_file():
        raise FileNotFoundError(f"option contract artifact is missing: {contract_returns}")
    return _digest_file(contract_returns)


def option_source_identity(labels_dir: Path, raw_options_dir: Path) -> dict[str, Any]:
    # 中文说明
    # 将专用引擎绑定到具体版本的合约文件和生命周期文件。
    """Bind the specialized engine to exact contract and lifecycle files."""
    raw_files = sorted(raw_options_dir.glob("year=*.parquet"))
    if not raw_files:
        raise FileNotFoundError(f"raw option lifecycle directory is empty: {raw_options_dir}")
    return {
        "contract_returns": option_contract_source_identity(labels_dir),
        "raw_lifecycle": {path.name: _digest_file(path) for path in raw_files},
    }


def raw_lifecycle_identity(raw_options_dir: Path) -> str:
    # 中文说明
    # 严格按照回测标识记录原始生命周期文件的方式计算其摘要。
    """Digest the raw lifecycle files exactly as a backtest identity records them."""
    from case_studies.utils.registry import canonical_json, compute_hash

    raw_files = sorted(raw_options_dir.glob("year=*.parquet"))
    if not raw_files:
        raise FileNotFoundError(f"raw option lifecycle directory is empty: {raw_options_dir}")
    return compute_hash(canonical_json({path.name: _digest_file(path) for path in raw_files}))


_PRIMED_LIFECYCLE: dict[str, pl.DataFrame] = {}


def prime_option_lifecycle(cohorts: pl.DataFrame, raw_options_dir: Path) -> str:
    # 中文说明
    # 在包含多个请求的一次运行中只加载一次生命周期数据，以所读文件的摘要为键。
    #
    # 在同一组决策上回测数百种变体时，期权链应当只读取一次。
    # 最直观的做法是加载数据框，再把它传给每个请求，
    # 但这种做法有问题：请求必须信任一个并非由它生成的
    # 数据框。请求内部的任何检查都无法弥补这一点。将数据框与同一调用方
    # 提供的数据源字典比对，相当于只核对箱子上的标签。与决策比对
    # 可以识别无关的数据框，却无法识别过时的数据框：其建仓报价仍然相同，
    # 后续报价、delta 和结算记录却已发生变化。数据框自身的摘要也不能
    # 纳入回测标识，因为在规划请求时标识就已确定，
    # 而此时数据框尚未生成。
    #
    # 因此不传递数据框。加载器读取原始文件，针对实际读取的那些文件计算摘要，
    # 并以此摘要为键存储生成的数据框。请求按自身声明的摘要查找，
    # 要么得到由那些文件生成的数据框，要么什么也得不到；调用方传入任何内容
    # 都无法让请求取到其他数据框。
    """Load the lifecycle once for a run of many requests, keyed by the files it was read from.

    A run that backtests hundreds of variants over one decision set should read the option
    chain once. The obvious way to arrange that is to load the frame and hand it to each
    request, and it is the wrong way: the request then has to trust a frame it did not
    produce. No check inside the request closes that. Comparing the frame against a source
    dictionary the same caller supplies checks the label on the box. Comparing it against the
    decision catches an unrelated frame but not a stale one, whose entry quotes are unchanged
    and whose later quotes, deltas and settlement rows are not. The frame's own digest cannot
    go into the identity either, because the identity is fixed when the request is planned,
    before any frame exists.

    So no frame is handed over. The loader reads the raw files, digests exactly those files,
    and stores what it built under that digest. A request looks up its own declared digest and
    gets either the frame those files produce or nothing at all, and nothing a caller passes
    can make it get anything else.
    """
    key = raw_lifecycle_identity(raw_options_dir)
    frame = _load_option_lifecycle(cohorts, raw_options_dir)
    if raw_lifecycle_identity(raw_options_dir) != key:
        raise RuntimeError("the raw option lifecycle files changed while they were being read")
    _PRIMED_LIFECYCLE.clear()
    _PRIMED_LIFECYCLE[key] = frame
    return key


def primed_option_lifecycle(identity: str | None) -> pl.DataFrame | None:
    # 中文说明
    # 返回由这些确切的原始文件预加载的生命周期数据，或返回 None 以便按标准流程加载。
    """Return the primed lifecycle for these exact raw files, or None to load canonically."""
    if identity is None:
        return None
    return _PRIMED_LIFECYCLE.get(identity)


def _quote_is_ordered() -> pl.Expr:
    # 中文说明
    # 凡用于跨式头寸盯市的报价，卖价都必须大于或等于买价。
    #
    # 到期日不受此限。当天跨式头寸按两条腿的内在价值现金结算，
    # 内在价值由标的价格和行权价计算得到，
    # :func:`_load_option_lifecycle` 用各腿的内在价值覆盖相应的中间价，
    # 因此没有任何环节读取数据商当天的收盘买卖报价。若要求这些报价也满足卖价不低于买价，
    # 就会因为一条不影响任何入账数值的报价而拒绝一项决策。
    #
    # ``_defective_lifecycle_contracts`` 在统计仅一条腿有报价的交易日时，
    # 已经出于同一原因豁免了到期日。这里原先漏掉了这项豁免，
    # 导致 2020-01-03 到期的 COST 295 未通过配对交易日计数检查：其看涨期权在最后一个交易日收盘时买价为 0.02 / 卖价为 0.01，
    # 是 20.5 百万行数据中的一条买卖价倒挂记录。整个回测因此中止，
    # 报错“1711 项入选期权决策中有 1 项缺少两条腿完整配对的
    # 生命周期记录”。凡核算中实际读取价格的交易日，仍然逐日检查。
    """An ask at or above its bid, everywhere the quote is used to mark the straddle.

    The expiration session is exempt. The straddle settles there in cash at the intrinsic
    value of its legs, computed from the underlying and the strike, and
    :func:`_load_option_lifecycle` overwrites both mids with that value - so the vendor's
    end-of-session bid and ask on that date are read by nothing. Requiring them to be
    ordered rejects a decision over a quote that cannot reach a single accounted number.

    This is the same exemption ``_defective_lifecycle_contracts`` already makes when it
    counts half-quoted sessions, and it is drawn for the same reason. It was missing here,
    so COST 295 expiring 2020-01-03 - whose call closed its last session bid 0.02 / ask 0.01,
    a crossed quote in one of 20.5 million rows - failed the paired-session count and halted
    the whole backtest at "1 of 1711 selected option decisions have no complete paired
    lifecycle". Every session whose prices the accounting does read is still checked.
    """
    return (pl.col("ask") >= pl.col("bid")) | (pl.col("date") == pl.col("expiration"))


def _price_end_of_session_quotes(chain: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 有卖价而买价为空时，将买价视为零。
    #
    # 期权链记录 AlgoSeek 的收盘报价：``LastBidPrice``、``LastAskPrice`` 和
    # ``LastMidPrice``。卖价为正而买价为空，并不代表缺少观测记录，
    # 而是表示收盘时有人愿卖、无人出价。没人愿意花钱买的期权就会出现这种情况。
    # 由于没有双边报价可供计算中点，数据商也不记录中间价。
    # 验证窗口的 20.5 百万行数据中有 9,140 行属于这种情况，
    # 集中在到期前最后几个交易日。
    #
    # 对这项策略而言，将这些记录视作缺失会使结果产生偏差。卖出跨式头寸的某条腿
    # 恰恰会在标的价格偏离行权价足够远、使这条腿变得一文不值时失去买价，
    # 而同一价格变动会使另一条腿变得昂贵。筛掉这些交易日，
    # 就会筛掉亏损的决策，此后计算的每一项业绩指标
    # 都只反映保留下来的头寸。
    #
    # 因此将买价取为零，中间价取为卖价的一半，这仍是对报价实际覆盖的区间
    # 采用同样的中点计算方法。
    #
    # 对于数据商完全未报价的腿，保留原状。当它处于虚值时，人们很容易认为它毫无价值，
    # 但这里没有证据支持这一判断：在窗口内全部 1,705 行完全无报价的记录中，
    # 期权链填写的 delta 都恰好为 0.0，其中包括一些价值远非零的期权。
    # 因此这个 delta 是填充值，不能作为实测值来支持这一判断。
    # 只要有一条腿没有报价，当天就无法给头寸盯市。
    # :func:`_load_option_lifecycle` 的处理方式是当天不更新头寸估值，
    # 而不为它虚构价格。如果报价始终未恢复，则在首个无报价交易日，
    # 以前一个交易日的盯市价格为基准将平仓入账。
    #
    # ``_source_quoted`` 记录本规则改写数据之前数据商实际提供的内容。某个交易日
    # 能否盯市取决于原始数据；若从定价后的数据框反推，
    # 判断依据就会变成这个函数的处理结果。
    """Read a null bid beside a quoted ask as a bid of zero.

    The chain carries AlgoSeek's end-of-session quote: ``LastBidPrice``, ``LastAskPrice`` and
    ``LastMidPrice``. A null bid beside a positive ask is not a missing observation. It is a
    session that ended with an offer and no bid, which is what happens to an option nobody will
    pay for, and the vendor writes no mid because it has no two-sided quote to take the midpoint
    of. There are 9,140 such rows in the 20.5 million the validation window holds, and they
    cluster in the last sessions before expiry.

    Reading them as missing is not a neutral simplification for this strategy. A leg of a short
    straddle loses its bid exactly when the underlying has moved far enough from the strike to
    leave it worthless, which is the same move that makes the other leg expensive. A screen that
    discards those sessions discards the decisions that lost money, and every performance number
    computed afterwards would be measured on the survivors.

    The bid is therefore zero and the mid is half the ask, which is the same midpoint convention
    applied to the interval the quote actually spans.

    A leg the vendor did not quote at all is left alone. It is tempting to call it worthless
    when it is out of the money, but nothing here establishes that: the chain writes a delta of
    exactly 0.0 on every one of the 1,705 fully unquoted rows in the window, including ones that
    are not remotely worthless, so the delta is a filler rather than a measurement and cannot
    carry the argument. An unquoted leg makes its session one the position cannot be marked at,
    which :func:`_load_option_lifecycle` handles by not remarking the position that day, rather
    than by inventing a price for it. Where no quote ever returns, it books the exit on the
    first unquoted session against the mark the previous one carried.

    ``_source_quoted`` records what the vendor wrote, before this rule rewrites it. Whether a
    session can be marked at all is a fact about the source, and reading it back off the priced
    frame would make it a fact about this function instead.
    """
    unquoted = pl.col("bid").is_null() & pl.col("ask").is_null() & pl.col("mid_price").is_null()
    return chain.with_columns(
        _source_quoted=~unquoted,
        bid=pl.when(pl.col("bid").is_null() & pl.col("ask").is_not_null())
        .then(pl.lit(0.0))
        .otherwise(pl.col("bid")),
        mid_price=pl.when(
            pl.col("mid_price").is_null() & pl.col("bid").is_null() & pl.col("ask").is_not_null()
        )
        .then(pl.col("ask") / 2.0)
        .otherwise(pl.col("mid_price")),
    )


def _defective_lifecycle_contracts(
    contract_returns: pl.DataFrame,
    raw_options_dir: Path,
) -> pl.DataFrame:
    # 中文说明
    # 返回期权链中两条腿的生命周期记录自相矛盾的建仓合约。
    #
    # 本函数读取从建仓到到期的报价，所以每个输入日期都晚于其对应的决策日。
    # 对已选合约应用该检查，是为了核对引擎即将用于核算的数据；
    # 若对候选全集应用检查，就等于用决策时尚不存在的数据
    # 决定当时有哪些合约可供选择。
    #
    # 这里只报告数据矛盾，不把单纯的报价不足判为缺陷。数据商停止为某份合约报价并非
    # 数据缺陷，不得因此剔除任何已选合约：否则，实际组合的构成就会取决于
    # 建仓时无人知晓的公司行动，该头寸此前产生的盈亏也会被抹去，
    # 腾出的权重则会分给碰巧留存的标的。
    # :func:`_load_option_lifecycle` 会在首个无报价交易日，
    # 以前一交易日的盯市价格为基准将平仓入账。
    """Return the entry contracts whose paired lifecycle the chain contradicts itself about.

    Reads quotes from entry through expiration, so every input date is later than the decision
    it belongs to. Apply it to a selection to check the data the engine is about to account
    with; applying it to the candidate universe would decide the decision-time universe from
    data that does not exist yet.

    It reports a defect and never a shortfall. A contract the vendor stops quoting is not a
    defect and must not remove anything from a selection: doing so would condition the realized
    portfolio on a corporate action nobody knew about at entry, throw away the P&L the position
    earned before it, and hand the missing weight to the names that happened to survive.
    :func:`_load_option_lifecycle` books a liquidation on the first unquoted session instead,
    against the previous session's mark.
    """
    if contract_returns.is_empty():
        return contract_returns
    candidate_keys = ["feature_date", "symbol", "strike", "expiration", "entry_date"]
    if contract_returns.n_unique(candidate_keys) != contract_returns.height:
        raise ValueError("candidate option contracts are not unique by decision and entry keys")
    candidates = contract_returns.with_row_index("_candidate_id")
    entry_min = candidates["entry_date"].min()
    exp_max = candidates["expiration"].max()
    if not isinstance(entry_min, (date, datetime)) or not isinstance(exp_max, (date, datetime)):
        raise TypeError("candidate option entry and expiration columns must contain dates")

    contracts = candidates.select("symbol", "strike", "expiration").unique()
    symbols = candidates.get_column("symbol").unique().to_list()
    raw_parts = []
    calendars = []
    for year in range(entry_min.year, exp_max.year + 1):
        parquet_path = raw_options_dir / f"year={year}.parquet"
        if not parquet_path.exists():
            continue
        raw = pl.scan_parquet(parquet_path)
        in_window = pl.col("date").is_between(entry_min, exp_max, closed="both")
        raw_parts.append(
            raw.select(
                "date",
                "symbol",
                "strike",
                "expiration",
                "call_put",
                "mid_price",
                "bid",
                "ask",
                "delta",
                "underlying_price",
            )
            .filter(pl.col("symbol").is_in(symbols) & in_window)
            .join(contracts.lazy(), on=["symbol", "strike", "expiration"], how="semi")
            .collect()
        )
        calendars.append(raw.select("date").filter(in_window).unique().collect())
    if not raw_parts or not calendars:
        raise FileNotFoundError(f"No raw option data in {raw_options_dir}")

    raw_lookup = _price_end_of_session_quotes(pl.concat(raw_parts))
    calendar = pl.concat(calendars).unique().sort("date").with_row_index("_session")
    bounds = (
        candidates.join(
            calendar.rename({"date": "entry_date", "_session": "_entry_session"}),
            on="entry_date",
            how="left",
        )
        .join(
            calendar.rename({"date": "expiration", "_session": "_expiry_session"}),
            on="expiration",
            how="left",
        )
        .with_columns(
            (pl.col("_expiry_session") - pl.col("_entry_session") + 1).alias("_expected_dates")
        )
    )

    required_values = ["mid_price", "bid", "ask", "delta", "underlying_price"]
    valid = raw_lookup.filter(
        ~pl.any_horizontal(
            [
                pl.col(column).is_null() | ~pl.col(column).cast(pl.Float64).is_finite()
                for column in required_values
            ]
        )
        & (pl.col("mid_price") >= 0)
        & (pl.col("bid") >= 0)
        & _quote_is_ordered()
        & (pl.col("underlying_price") > 0)
    )
    join_keys = ["date", "symbol", "strike", "expiration"]
    calls = valid.filter(pl.col("call_put") == "C").select(
        *join_keys,
        pl.col("mid_price").alias("_raw_call_mid"),
        pl.col("underlying_price").alias("_call_underlying"),
    )
    puts = valid.filter(pl.col("call_put") == "P").select(
        *join_keys,
        pl.col("mid_price").alias("_raw_put_mid"),
        pl.col("underlying_price").alias("_put_underlying"),
    )
    paired = calls.join(puts, on=join_keys, how="inner").filter(
        (pl.col("_call_underlying") - pl.col("_put_underlying")).abs() <= 1e-10
    )

    contract_join = ["symbol", "strike", "expiration"]
    # 统计每个交易日两条腿中有几条获得了数据商的报价。如果两条腿都没有报价，
    # 当天就无法给头寸盯市，无论是期权链中没有这两条腿的记录，
    # 还是两条记录都存在但所有价格均为空。如果当天只记录了一条腿的报价，
    # 且期权链仍保留该合约却丢了另一条腿，这就是数据缺陷。区分这些情况要看数据源
    # 实际记录了什么，而非哪些记录通过了验证，这样上面的定价规则就不会
    # 把完全没有报价的交易日变成看似只有一条腿有报价的交易日。
    quoted_legs = (
        bounds.select("_candidate_id", "entry_date", *contract_join)
        .join(
            raw_lookup.select("date", *contract_join, "_source_quoted"),
            on=contract_join,
            how="left",
        )
        .filter(pl.col("date").is_between(pl.col("entry_date"), pl.col("expiration")))
        .group_by("_candidate_id", "expiration", "date")
        .agg(
            pl.len().alias("_legs_on_date"),
            pl.col("_source_quoted").sum().alias("_quoted_on_date"),
        )
        .group_by("_candidate_id")
        .agg(
            # 统计只记录一条腿的交易日时排除到期日。跨式头寸在到期日
            # 按两条腿的内在价值现金结算，内在价值由标的价格和行权价
            # 计算得出，报价中的中间价直接弃用。因此，期权链在当天
            # 不再记录的是毫无价值的那条腿；它的缺失
            # 不能说明合约是否完整。
            ((pl.col("_legs_on_date") == 1) & (pl.col("date") < pl.col("expiration")))
            .sum()
            .alias("_one_leg_dates"),
            (pl.col("_quoted_on_date") == 2).sum().alias("_fully_quoted_dates"),
        )
    )
    observed_pairs = (
        bounds.select(
            "_candidate_id",
            "entry_date",
            "entry_call_mid",
            "entry_put_mid",
            *contract_join,
        )
        .join(paired, on=contract_join, how="left")
        .filter(pl.col("date").is_between(pl.col("entry_date"), pl.col("expiration")))
        .group_by("_candidate_id")
        .agg(
            pl.len().alias("_observed_dates"),
            pl.col("date").max().alias("_last_paired_date"),
            (
                (pl.col("date") == pl.col("entry_date"))
                & ((pl.col("_raw_call_mid") - pl.col("entry_call_mid")).abs() <= 1e-10)
                & ((pl.col("_raw_put_mid") - pl.col("entry_put_mid")).abs() <= 1e-10)
            )
            .any()
            .alias("_entry_matches"),
        )
    )
    judged = (
        bounds.join(quoted_legs, on="_candidate_id", how="left")
        .join(observed_pairs, on="_candidate_id", how="left")
        .filter(pl.col("_expected_dates").is_not_null() & (pl.col("_expected_dates") > 0))
    )
    # 数据商对两条腿都有报价的每个交易日，都必须得到一对有效记录。如果当天
    # 两条腿都有报价却未通过配对验证，例如价格不是有限值、卖价低于买价，
    # 或两条腿记录的标的价格不一致，就属于数据缺陷，会引发异常。
    # 如果期权链中一条腿有记录、另一条腿连一行记录都没有，也同样处理：
    # 这说明期权链仍保留该合约，却丢失了一条腿。
    #
    # 如果某条腿的记录确实存在，只是没有买价也没有卖价，情况就不同了，这不属于数据缺陷。
    # 它意味着当天无人愿意交易这条腿。标的价格偏离行权价后，跨式头寸中落入深度虚值的那条腿
    # 就可能如此。例如，2019-02-15 到期的 KEYS 67.5
    # 在某个交易日的看涨期权报价为 9.45，看跌期权的买价和卖价均为空、delta 为零，
    # 而在前后相邻的两个交易日，该看跌期权的报价都是 0.05。跨式头寸盯市
    # 需要两条腿的报价，所以当天无法盯市，与期权链对两条腿都未报价的交易日
    # 一样。这两种情况都不会导致合约被剔除：
    # 如果报价随后恢复，`_load_option_lifecycle` 会跳过当天的盯市；如果标的已永久退出期权链，
    # 则在当天平仓。
    defective = (
        (pl.col("_one_leg_dates").fill_null(0) > 0)
        | (pl.col("_observed_dates").fill_null(0) != pl.col("_fully_quoted_dates").fill_null(0))
        | ~pl.col("_entry_matches").fill_null(False)
    )
    judged = judged.with_columns(_defective=defective.fill_null(True))
    return (
        candidates.join(
            judged.filter(pl.col("_defective")).select("_candidate_id"),
            on="_candidate_id",
            how="semi",
        )
        .drop("_candidate_id")
        .sort("feature_date", "symbol")
    )


def _select_cohorts(
    predictions: pl.DataFrame,
    contract_returns: pl.DataFrame,
    *,
    method: str = "equal_weight_top_k",
    top_k: int = TOP_K_DEFAULT,
    percentile: float = 90.0,
    raw_options_dir: Path | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 在每周的决策日按建仓方法选择标的，并附上
    # 行权价、到期日、建仓报价和批次内权重。
    #
    # 支持的方法与向量化信号调度器一致
    # （``case_studies.utils.signals.build_target_weights_from_config``）：
    #
    # - ``equal_weight_top_k``：按 y_score 选取前 K 名，批次内等权。
    # - ``score_weighted_top_k``：按 y_score 选取前 K 名，在批次内按正分数的比例
    #   分配权重（负分截为 0；若所有分数均非正数，
    #   则回退为等权）。
    # - ``cross_sectional_percentile``：逐日保留 y_score 高于当日第 p 百分位数的
    #   标的，批次内等权。
    #
    # 每个 (cohort, symbol) 返回一行，包含 ``weight`` 列；每个 ``timestamp``（批次）内
    # 该列之和为 1.0。
    """For each weekly decision date, select symbols by the entry method and
    attach strike, expiration, entry quotes, and within-cohort weight.

    Supported methods mirror the vectorized signal dispatcher
    (``case_studies.utils.signals.build_target_weights_from_config``):

    - ``equal_weight_top_k``: top-K by y_score, equal weight within cohort.
    - ``score_weighted_top_k``: top-K by y_score, positive-score-proportional
      weight within cohort (negative scores clipped to 0; all-non-positive
      falls back to equal weight).
    - ``cross_sectional_percentile``: keep names above the p-th percentile of
      y_score per date, equal weight within cohort.

    Returns one row per (cohort, symbol) with a ``weight`` column summing to
    1.0 per ``timestamp`` (cohort).
    """
    from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

    pred = predictions.with_columns(pl.col("timestamp").cast(pl.Date).alias("date"))
    weekly_dates = resolve_rebalance_timestamps(
        pred["date"].unique().sort(),
        "weekly_friday",
    )
    pred = pred.filter(pl.col("date").is_in(weekly_dates.implode()))

    cr = contract_returns.select(
        pl.col("feature_date").alias("timestamp"),
        "symbol",
        "strike",
        "expiration",
        "entry_date",
        "entry_straddle_mid",
        "entry_call_mid",
        "entry_call_bid",
        "entry_call_ask",
        "entry_put_mid",
        "entry_put_bid",
        "entry_put_ask",
    )
    if cr.n_unique(["timestamp", "symbol"]) != cr.height:
        raise ValueError("contract-return rows are not unique by decision timestamp and symbol")
    # 在决策日已知的是，期权链为这一标的列出了某份合约。`entry_date` 是
    # 决策后的下一个交易日，建仓报价要到那天才能读取，因此不能让报价缺失
    # 决定哪些标的可以参与排名。否则，得分较高的标的会被剔除，
    # 排名紧随其后的标的会在没有任何提示的情况下递补。
    # 所以下面只对入选标的检查这些列。
    decision_time_keys = ("strike", "expiration")
    entry_values = (
        "entry_date",
        "entry_straddle_mid",
        "entry_call_mid",
        "entry_call_bid",
        "entry_call_ask",
        "entry_put_mid",
        "entry_put_bid",
        "entry_put_ask",
    )
    eligible = cr.filter(
        ~pl.any_horizontal([pl.col(column).is_null() for column in decision_time_keys])
    )
    pred = pred.join(
        eligible.select(pl.col("timestamp").alias("date"), "symbol"),
        on=["date", "symbol"],
        how="semi",
    )

    if method == "cross_sectional_percentile":
        q = max(0.0, min(100.0, float(percentile))) / 100.0
        ranked = (
            pred.with_columns(
                _threshold=pl.col("y_score").quantile(q).over("date"),
            )
            .filter(pl.col("y_score") >= pl.col("_threshold"))
            .select([pl.col("date").alias("timestamp"), "symbol", "y_score"])
        )
    elif method in ("equal_weight_top_k", "score_weighted_top_k"):
        ranked = (
            pred.with_columns(
                pl.col("y_score").rank("ordinal", descending=True).over("date").alias("_rank"),
            )
            .filter(pl.col("_rank") <= int(top_k))
            .select([pl.col("date").alias("timestamp"), "symbol", "y_score"])
        )
    else:
        raise ValueError(
            f"Unknown entry method for HTM: {method!r}. Supported: "
            f"equal_weight_top_k, score_weighted_top_k, cross_sectional_percentile."
        )

    # `pred` 已经只包含在 `cr` 中有合约的标的，而 `cr` 中每个
    # (timestamp, symbol) 对应一行，因此此次连接会保留所有入围的行。
    cohorts = ranked.join(cr, on=["timestamp", "symbol"], how="inner")
    incomplete = cohorts.filter(
        pl.any_horizontal([pl.col(column).is_null() for column in entry_values])
    )
    if not incomplete.is_empty():
        raise ValueError(
            f"{incomplete.height} of {cohorts.height} selected option decisions have no complete "
            f"entry quote on the session after the decision "
            f"(first: {incomplete.select('timestamp', 'symbol').head(5).to_dicts()})"
        )
    if raw_options_dir is not None:
        # 只对已入选的合约检查完整性，不对候选合约做这项检查。
        # 筛查会读取从建仓到到期的报价，因此若将其用于整个候选范围，
        # 决策日之后才出现的数据缺口就会反过来决定模型
        # 在决策日可以对哪些标的排序。
        defective = _defective_lifecycle_contracts(
            cohorts.rename({"timestamp": "feature_date"}), raw_options_dir
        )
        if not defective.is_empty():
            raise ValueError(
                f"{defective.height} of {cohorts.height} selected option decisions have no "
                f"complete paired lifecycle from entry through expiration "
                f"(first: {defective.select('feature_date', 'symbol').head(5).to_dicts()})"
            )
    if method == "score_weighted_top_k":
        cohorts = _score_proportional_weights(cohorts)
    else:
        cohorts = (
            cohorts.with_columns(
                _n=pl.len().over("timestamp"),
            )
            .with_columns(
                weight=1.0 / pl.col("_n").cast(pl.Float64),
            )
            .drop("_n")
        )

    return cohorts


def _load_option_lifecycle(
    cohorts: pl.DataFrame,
    raw_options_dir: Path,
) -> pl.DataFrame:
    # 中文说明
    # 加载截至到期日的两腿配对期权报价、delta 和显式现金结算记录。
    """Load paired option quotes, deltas, and explicit cash settlement through expiry."""
    contracts = cohorts.select(["symbol", "strike", "expiration"]).unique()
    entry_min = cohorts["entry_date"].min()
    exp_max = cohorts["expiration"].max()
    if not isinstance(entry_min, (date, datetime)) or not isinstance(exp_max, (date, datetime)):
        raise TypeError("option cohort entry and expiration columns must contain dates")
    years = list(range(entry_min.year, exp_max.year + 1))
    parts = []
    calendars = []
    underlyings = []
    symbols = cohorts.get_column("symbol").unique().to_list()
    for year in years:
        parquet_path = raw_options_dir / f"year={year}.parquet"
        if not parquet_path.exists():
            continue
        raw = pl.scan_parquet(parquet_path)
        selected = (
            raw.select(
                [
                    "date",
                    "symbol",
                    "strike",
                    "expiration",
                    "call_put",
                    "mid_price",
                    "bid",
                    "ask",
                    "delta",
                    "underlying_price",
                ]
            )
            .filter(pl.col("symbol").is_in(symbols))
            .filter(pl.col("date").is_between(entry_min, exp_max, closed="both"))
            .join(contracts.lazy(), on=["symbol", "strike", "expiration"], how="semi")
            .collect()
        )
        calendar = (
            raw.select("date")
            .filter(pl.col("date").is_between(entry_min, exp_max, closed="both"))
            .unique()
            .collect()
        )
        # 按 (date, symbol) 读取标的收盘价，取价范围包括该标的的全部合约，
        # 不限于入选合约。按定义，平仓日是入选合约已无报价的交易日，
        # 所以无法从该合约自身的记录中取得解除已有对冲头寸所需的股价。
        # 不过，同一标的的任何其他合约仍可提供这一价格，
        # 期权链为这些合约记录的 underlying_price 都相同。
        underlyings.append(
            raw.select(["date", "symbol", "underlying_price"])
            .filter(pl.col("symbol").is_in(symbols))
            .filter(pl.col("date").is_between(entry_min, exp_max, closed="both"))
            .filter(pl.col("underlying_price") > 0)
            .unique(subset=["date", "symbol"])
            .collect()
        )
        parts.append(selected)
        calendars.append(calendar)
    if not parts:
        raise FileNotFoundError(f"No raw option data in {raw_options_dir}")
    raw_lookup = _price_end_of_session_quotes(pl.concat(parts))
    key_columns = ["date", "symbol", "strike", "expiration", "call_put"]
    if raw_lookup.n_unique(key_columns) != raw_lookup.height:
        raise ValueError("raw option lifecycle contains duplicate contract-leg dates")
    # 只验证数据商实际给出报价的行。
    #
    # `_price_end_of_session_quotes` 有意保留完全无报价的腿的空值：买价、卖价
    # 和中间价均为空，是因为期权链本来就没有报价，而非已有报价
    # 丢失。若检查这些行并拒绝空值，恰好会拒绝本函数后续逻辑专门处理的两种情况：
    # 当天无法盯市，或当天应触发平仓。
    # 而且检查会在这些逻辑执行前就拒绝相应记录。期权链在验证窗口内有 1,705 行
    # 这样的记录，因此标准回测确实会遇到这种情况，并非罕见的边界情形。
    # 测试之所以没有发现问题，是因为测试通过删除行来模拟数据商停止报价，
    # 而从这里开始，缺行与行内为空分别走不同的处理路径。
    quoted = raw_lookup.filter(pl.col("_source_quoted"))
    required_values = ["mid_price", "bid", "ask", "delta", "underlying_price"]
    invalid = quoted.filter(
        pl.any_horizontal(
            [
                pl.col(column).is_null() | ~pl.col(column).cast(pl.Float64).is_finite()
                for column in required_values
            ]
        )
        | (pl.col("mid_price") < 0)
        | (pl.col("bid") < 0)
        | ~_quote_is_ordered()
        | (pl.col("underlying_price") <= 0)
    )
    if not invalid.is_empty():
        raise ValueError(f"raw option lifecycle contains {invalid.height} invalid quote rows")
    calls = quoted.filter(pl.col("call_put") == "C").select(
        [
            "date",
            "symbol",
            "strike",
            "expiration",
            pl.col("mid_price").alias("call_mid"),
            pl.col("bid").alias("call_bid"),
            pl.col("ask").alias("call_ask"),
            pl.col("delta").alias("call_delta"),
            "underlying_price",
        ]
    )
    puts = quoted.filter(pl.col("call_put") == "P").select(
        [
            "date",
            "symbol",
            "strike",
            "expiration",
            pl.col("mid_price").alias("put_mid"),
            pl.col("bid").alias("put_bid"),
            pl.col("ask").alias("put_ask"),
            pl.col("delta").alias("put_delta"),
            pl.col("underlying_price").alias("put_underlying_price"),
        ]
    )
    paired = calls.join(puts, on=["date", "symbol", "strike", "expiration"], how="inner")
    if paired.filter(
        (pl.col("underlying_price") - pl.col("put_underlying_price")).abs() > 1e-10
    ).height:
        raise ValueError("call and put rows disagree on the underlying settlement price")

    # 确定头寸在何时结束，并区分使头寸结束的两种不同事件。
    #
    # 通常头寸在到期日结束，跨式头寸按两条腿的内在价值现金结算。
    # 计算内在价值只需标的价格和行权价，而两条腿都记录标的价格，
    # 因此只要期权链仍对其中一条腿报价，就可以据此构造结算行，
    # 无需两条腿配对。到期日事先已知，因此当天按内在价值盯市
    # 不会用到未来信息，而且只有在到期日，内在价值才是正确的盯市价格。
    #
    # 受公司行动调整的原合约会在到期前停止报价，而头寸延续所依据的调整后
    # 行权价并未列在这条期权链中。在最后一次报价当天，持有人无法知道
    # 这就是最后一次报价；直到首个没有报价的交易日，持有人才能察觉。
    # 因此在该日将平仓入账，以前一交易日的盯市价格为基准，
    # 取实际交易方向对应的对手方报价。如果改在最后一个有报价的交易日记录平仓，
    # 就是事后倒推平仓日期，无论采用当天的中间价（相当于平仓时不承担价差），
    # 还是当天的卖价（相当于按一个在合约仍有报价时持有人没有理由接受的价格
    # 成交），都是如此。
    #
    # 该交易日之后，收回的资金以现金持有。`_aggregate_portfolio` 使用固定的
    # `n_roll` 作除数，而非除以仍存续的头寸数。因此，合约停止出现后，
    # 其原有权重在剩余持有期内贡献的收益为零，这正是持有现金
    # 的结果。再为此生成数据行是重复表达，而给存续头寸重新分配权重
    # 则代表完全不同的持仓方式。
    # 如果在到期日前的某个交易日，期权链中一条腿有记录，而另一条腿连一行记录都没有，
    # 这属于数据缺陷，并非头寸终止。从下游看，它和两条腿都没有报价的交易日一样，
    # 都无法产生配对记录，但两者反映的数据情况不同：
    # 期权链中没有任何记录，说明它已不再收录该合约；若仍有一条腿的记录，
    # 则说明合约还在，只是丢了另一条腿。若将后一种情况解释为头寸终止，
    # 就会仅凭一个交易日只写入了一半的记录，提前结束头寸，
    # 并为其记入一笔平仓交易。
    #
    # 统计的是期权链中实际存在的行，而非其中有报价的行。如果某条腿的记录存在，
    # 但买价和卖价均为空，说明当天没有人愿意交易这条腿，期权链并未将它删除。
    # 由于盯市需要两条腿的报价，当天只需跳过跨式头寸的盯市。
    # 若改为统计有报价的腿数，一次包含 1,923 项决策的回测就会在 2019-02-15 到期的
    # KEYS 67.5 上中止：其深度虚值看跌期权仅有一个交易日无人报价，
    # 前后相邻两个交易日的报价均为 0.05。
    #
    # 按规则 2 给出的理由，到期日不受此限：结算采用内在价值，因此期权链
    # 在当天删除的是毫无价值的那条腿，不能据此判断
    # 合约本身的状况。
    entry_window = cohorts.group_by(["symbol", "strike", "expiration"]).agg(
        pl.col("entry_date").min().alias("_held_from")
    )
    one_legged = (
        raw_lookup.group_by(["date", "symbol", "strike", "expiration"])
        .len(name="_legs")
        .join(entry_window, on=["symbol", "strike", "expiration"], how="inner")
        .filter(
            (pl.col("_legs") == 1)
            & (pl.col("date") >= pl.col("_held_from"))
            & (pl.col("date") < pl.col("expiration"))
        )
    )
    if not one_legged.is_empty():
        raise ValueError(
            f"raw option lifecycle is missing {one_legged.height} contract-leg dates "
            f"(first: {one_legged.select('date', 'symbol').head(5).to_dicts()})"
        )

    quote_columns = [
        "date",
        "symbol",
        "strike",
        "expiration",
        "call_mid",
        "call_bid",
        "call_ask",
        "call_delta",
        "put_mid",
        "put_bid",
        "put_ask",
        "put_delta",
        "underlying_price",
    ]
    marked = (
        paired.filter(pl.col("date") < pl.col("expiration"))
        .select(quote_columns)
        .with_columns(cash_settled=pl.lit(False), liquidated=pl.lit(False))
    )

    contract_keys = ["symbol", "strike", "expiration"]
    underlying_panel = (
        pl.concat(underlyings)
        .unique(subset=["date", "symbol"])
        .filter(pl.col("underlying_price").is_not_null())
        if underlyings
        else pl.DataFrame(
            schema={
                "date": paired.schema["date"],
                "symbol": pl.Utf8,
                "underlying_price": pl.Float64,
            }
        )
    )

    at_expiry = quoted.filter(pl.col("date") == pl.col("expiration"))
    expiry_underlying = at_expiry.group_by(contract_keys).agg(
        pl.col("underlying_price").min().alias("_underlying_low"),
        pl.col("underlying_price").max().alias("_underlying_high"),
    )
    if expiry_underlying.filter(
        (pl.col("_underlying_high") - pl.col("_underlying_low")).abs() > 1e-10
    ).height:
        raise ValueError("option legs disagree on the underlying settlement price at expiration")
    # 头寸如何结束，以及为何以此为界区分两种结束方式。
    #
    # 持有至到期的跨式头寸按两条腿的内在价值结算，该价值由
    # 标的收盘价和行权价决定。即使两条腿都没有报价，内在价值也依然可以计算，
    # 因此只要该标的的某份合约记录了到期日收盘价，就可以据此结算：
    # 若所持合约仍有报价，就取自该合约；否则取自同一标的的其他任一合约。
    # 到期日无报价时，另一种做法是按下述逻辑平仓，
    # 以前一交易日的期权盯市价格将平仓入账。然而，该价格取自头寸在持有期间经历的
    # 最后这次价格变动之前，而且无人能以此价格成交。
    # 因此只要能取得收盘价，采用上一交易日盯市价格都是两种方案中较差的一种。
    #
    # 区分两种结束方式的依据是标的股票是否仍在期权链中，
    # 而非所持合约是否仍有报价：
    #
    # - 标的股票在到期日有收盘价。头寸持有至到期，
    # 按内在价值结算。这是把持有期中途出现报价缺口时的处理原则
    # 延伸到缺口一直持续至到期的情况：无人报价只表示当天无法盯市，
    # 并不表示头寸结束。卖出的跨式头寸若两条腿都停止报价，就没有可供买回的市场，
    # 因此无法买回平仓，只能继续持有。
    # - 到期日时，标的股票已从期权链中消失。当天没有可用于给头寸定价的观测值，
    # 因此按跨式头寸生命周期规则的第 3 条，在首个无报价交易日，
    # 以期权链最后记录的盯市价格为基准平仓。该价格也不是可成交价格，
    # 因此这条处理路径仅限于退市情形：此时另一种选择并非使用较差的价格，
    # 而是根本无价可用。
    #
    # 只对期权链实际给出过价格的合约进行结算。若合约从未有过可盯市的交易日，
    # 就没有需要结束的头寸；为它生成结算行会在生命周期中引入一笔持仓，
    # 随后又不得不在下面的建仓检查中将其拒绝。
    held = marked.select(contract_keys).unique()
    # 借用同一标的其他合约记录的到期日收盘价，前提是行权价与该收盘价采用相同的
    # 报价口径，而拆股恰恰会打破这一前提。ISRG 于
    # 2021-10-05 实施一拆三：当天期权链将标的价格从 970.75 调整为 330.23，最后一次列出
    # 拆股前的行权价，买价、卖价和中间价均为空，次日便将这些行权价移除。这样一来，
    # 行权价 K=1080 的头寸会用 328.44 结算，算出的内在价值为 751.56，而四个交易日前
    # 该跨式头寸最后一次真实的盯市价格仅为 110.68。问题并非结算规则在两个合理价格中
    # 选错了一个，而是计算 |S - K| 时混用了公司行动前后的价格。
    # 这条路径上 322 份可持有的合约中，有 180 份出现了这一问题。
    #
    # 合约自身最后一个可盯市的交易日决定了其行权价属于哪种报价口径。
    # 若结算收盘价与当天标的价格之间的差异无法用市场波动解释，
    # 借用的收盘价实际上对应另一种证券，头寸便转入下述平仓流程，
    # 按期权链为该合约本身实际记录的最后价格估值。
    last_marked_underlying = (
        marked.sort("date")
        .group_by(contract_keys)
        .agg(pl.col("underlying_price").last().alias("_underlying_at_last_mark"))
    )
    borrowed = (
        held.join(expiry_underlying.select(contract_keys), on=contract_keys, how="anti")
        .join(
            underlying_panel.select(
                pl.col("date").alias("expiration"), "symbol", "underlying_price"
            ),
            on=["symbol", "expiration"],
            how="inner",
        )
        .join(last_marked_underlying, on=contract_keys, how="inner")
        .filter(
            (pl.col("_underlying_at_last_mark") > 0)
            & (pl.col("underlying_price") / pl.col("_underlying_at_last_mark")).is_between(
                SPLIT_GUARD_LOW, SPLIT_GUARD_HIGH
            )
        )
        .select(*contract_keys, "underlying_price")
    )
    settlement_underlying = pl.concat(
        [
            expiry_underlying.select(
                *contract_keys, pl.col("_underlying_low").alias("underlying_price")
            ),
            borrowed,
        ]
    )
    settled = (
        settlement_underlying.select(
            pl.col("expiration").alias("date"),
            "symbol",
            "strike",
            "expiration",
            "underlying_price",
        )
        .with_columns(
            call_mid=(pl.col("underlying_price") - pl.col("strike")).clip(lower_bound=0.0),
            put_mid=(pl.col("strike") - pl.col("underlying_price")).clip(lower_bound=0.0),
        )
        .with_columns(
            # 现金结算不涉及交易，因此结算行没有需要按对手方报价成交的买卖盘，
            # 也没有需要对冲的 delta。把按内在价值确定的中间价同时写入买价和卖价，
            # 就能直接体现这一点；若保留原来的买卖报价，后续成本规则就会在
            # 无需通过市场交易、也无需支付价差的结算日算出一笔价差成本。
            call_bid=pl.col("call_mid"),
            call_ask=pl.col("call_mid"),
            call_delta=pl.lit(0.0),
            put_bid=pl.col("put_mid"),
            put_ask=pl.col("put_mid"),
            put_delta=pl.lit(0.0),
            cash_settled=pl.lit(True),
            liquidated=pl.lit(False),
        )
        .select(*quote_columns, "cash_settled", "liquidated")
    )

    sessions = (
        pl.concat(calendars)
        .unique()
        .sort("date")
        .with_row_index("_session")
        .select("date", pl.col("_session").cast(pl.Int64))
    )
    last_marked = marked.group_by(contract_keys).agg(pl.col("date").max().alias("_last_marked"))
    liquidating = last_marked.join(
        settled.select(contract_keys), on=contract_keys, how="anti"
    ).join(
        sessions.select(pl.col("date").alias("_last_marked"), "_session"),
        on="_last_marked",
        how="inner",
    )
    liquidation_rows = (
        liquidating.with_columns(_session=pl.col("_session") + 1)
        .join(
            sessions.select(pl.col("date").alias("_liquidation_date"), "_session"),
            on="_session",
            how="inner",
        )
        .filter(pl.col("_liquidation_date") <= pl.col("expiration"))
        .join(
            marked,
            left_on=[*contract_keys, "_last_marked"],
            right_on=[*contract_keys, "date"],
            how="inner",
        )
        .join(
            underlying_panel.select(
                pl.col("date").alias("_liquidation_date"),
                "symbol",
                pl.col("underlying_price").alias("_liquidation_underlying"),
            ),
            on=["_liquidation_date", "symbol"],
            how="left",
        )
        .with_columns(
            date=pl.col("_liquidation_date"),
            # 股票按本交易日的收盘价盯市，而不是按上一交易日的收盘价。
            # 期权无法这样处理：根据规则 3，平仓以期权链中最后一次盯市的报价为依据，
            # 因为当天没有可供交易的报价。股票没有这个问题：
            # 它仍在交易，原有对冲头寸按当天的股价平仓。
            # 标的股价当天很可能已经变动，沿用前收盘价会把当天的对冲损益悄然归零。
            # 如果该标的的所有合约都已从期权链中消失，就没有收盘价可读，
            # 此时沿用前收盘价，并明确说明这只是一个假设，
            # 不是观测值。
            underlying_price=pl.coalesce(
                pl.col("_liquidation_underlying"), pl.col("underlying_price")
            ),
            # 跨式组合在此买回平仓，因此不会将任何 delta 敞口带入下一交易日。
            call_delta=pl.lit(0.0),
            put_delta=pl.lit(0.0),
            cash_settled=pl.lit(False),
            liquidated=pl.lit(True),
        )
        .select(*quote_columns, "cash_settled", "liquidated")
    )

    # 跨式组合生命周期规则第 4 条：如果头寸既无法结算也无法平仓，
    # 就停止回测，不能丢弃该头寸。否则，报告中的投资组合
    # 就会悄然漏掉策略实际持有的一个头寸。
    unendable = contracts.join(
        pl.concat([settled.select(contract_keys), liquidation_rows.select(contract_keys)]).unique(),
        on=contract_keys,
        how="anti",
    )
    if not unendable.is_empty():
        raise ValueError(
            f"{unendable.height} selected option contracts can be neither settled at expiration "
            f"nor liquidated against a prior mark "
            f"(first: {unendable.head(5).to_dicts()})"
        )

    lifecycle = (
        pl.concat([marked, settled, liquidation_rows])
        .with_columns(
            instr_mid=pl.col("call_mid") + pl.col("put_mid"),
            instr_delta=pl.col("call_delta") + pl.col("put_delta"),
        )
        .select(
            [
                "date",
                "symbol",
                "strike",
                "expiration",
                "instr_mid",
                "call_mid",
                "call_bid",
                "call_ask",
                "put_mid",
                "put_bid",
                "put_ask",
                "call_delta",
                "put_delta",
                "instr_delta",
                "underlying_price",
                "cash_settled",
                "liquidated",
            ]
        )
    )
    cohort_keys = cohorts.select(
        pl.col("timestamp").alias("cohort_feature_date"),
        "symbol",
        "strike",
        "expiration",
        "entry_date",
        "entry_call_mid",
        "entry_put_mid",
    ).unique()
    # 从建仓到持仓结束，不逐个交易日检查数据完整性。
    #
    # 以前要求该窗口内交易日历上的每一天都有一行记录，因此持仓期间只要有一天
    # 没有报价，`_select_cohorts` 已经接受的回测也会被拒绝。两处对同一合约的
    # 判断不一致，抛出异常的是生命周期检查。数据商在某个交易日对两条腿都没有报价，
    # 并不意味着数据有缺陷，只意味着当天无法对头寸盯市。
    # 如果报价后来恢复，缺报价当天就不重新盯市，等报价恢复时再确认价格变动。
    # 如果报价始终没有恢复，就按上文的处理，在最后一次盯市后的
    # 下一个交易日记录平仓。仍须满足两个条件：头寸在建仓日有盯市记录，
    # 并且有明确的结束记录。下文会检查这两点。
    endpoints = cohort_keys.join(
        lifecycle, on=["symbol", "strike", "expiration"], how="inner"
    ).filter(pl.col("date") == pl.col("entry_date"))
    if endpoints.height != cohort_keys.height:
        raise ValueError("selected option contracts do not all have an entry observation")
    if endpoints.filter(
        ((pl.col("call_mid") - pl.col("entry_call_mid")).abs() > 1e-10)
        | ((pl.col("put_mid") - pl.col("entry_put_mid")).abs() > 1e-10)
    ).height:
        raise ValueError("contract-return entry quotes disagree with the raw option lifecycle")
    expiry_keys = cohort_keys.select("cohort_feature_date", "symbol", "strike", "expiration").join(
        lifecycle.filter(pl.col("cash_settled") | pl.col("liquidated")).select(
            "symbol", "strike", "expiration"
        ),
        on=["symbol", "strike", "expiration"],
        how="semi",
    )
    if expiry_keys.height != cohort_keys.height:
        raise ValueError("selected option contracts do not all have an end-of-position observation")
    return lifecycle.sort(["symbol", "strike", "expiration", "date"])


_load_daily_contract_mids = _load_option_lifecycle


def _compute_cohort_daily_pnl(
    cohorts: pl.DataFrame,
    contract_mids: pl.DataFrame,
    *,
    delta_hedge: bool,
    hedge_spread_bps: float,
    equity_commission_per_share: float,
    option_commission_per_contract: float,
    option_contract_multiplier: int = OPTION_CONTRACT_MULTIPLIER_DEFAULT,
    delta_threshold: float,
    exit_at_max_days: int | None = None,
    option_spread_fraction: float = 1.0,
) -> pl.DataFrame:
    # 中文说明
    # 对每个选中的合约，计算期权及原有对冲头寸各自的每日损益。
    """Compute daily option and retained-hedge P&L for every selected contract."""
    if not 0 <= option_spread_fraction <= 1:
        raise ValueError("option_spread_fraction must be between zero and one")
    if delta_threshold < 0:
        raise ValueError("delta_threshold cannot be negative")
    if option_contract_multiplier < 1:
        raise ValueError("option_contract_multiplier must be positive")
    cohort_keys = cohorts.select(
        [
            pl.col("timestamp").alias("cohort_feature_date"),
            "symbol",
            "strike",
            "expiration",
            "entry_date",
            "entry_straddle_mid",
            "entry_call_mid",
            "entry_call_bid",
            "entry_put_mid",
            "entry_put_bid",
            "weight",
        ]
    )

    daily = (
        cohort_keys.join(contract_mids, on=["symbol", "strike", "expiration"], how="inner")
        .filter(pl.col("date") >= pl.col("entry_date"))
        .filter(pl.col("date") <= pl.col("expiration"))
        .sort(["cohort_feature_date", "symbol", "strike", "expiration", "date"])
    )
    partition = ["cohort_feature_date", "symbol", "strike", "expiration"]
    expected_cohorts = cohort_keys.n_unique(partition)
    if daily.n_unique(partition) != expected_cohorts:
        raise ValueError("option lifecycle silently dropped one or more selected cohorts")
    entry_coverage = daily.group_by(partition).agg(pl.col("date").min().alias("first_date"))
    if (
        entry_coverage.join(cohort_keys.select(*partition, "entry_date"), on=partition, how="left")
        .filter(pl.col("first_date") != pl.col("entry_date"))
        .height
    ):
        raise ValueError("option lifecycle does not begin on every selected entry date")
    if exit_at_max_days is None:
        settlement_coverage = daily.group_by(partition).agg(
            pl.col("date").max().alias("last_date"),
            pl.col("cash_settled").last().alias("cash_settled"),
            pl.col("liquidated").last().alias("liquidated"),
        )
        # 每个头寸都要结束，这里检查最后一个交易日是否记录了结束方式。
        # 因公司行动提前结束的头寸按平仓处理，其余头寸到期结算。
        # 如果记录直接中断，两种结束方式都没有，就拒绝该头寸：
        # 生命周期记录耗尽，意味着头寸没有最终估值。根据跨式组合生命周期规则第 4 条，
        # 无法如实估值的回测不得发布结果。
        if settlement_coverage.filter(~(pl.col("cash_settled") | pl.col("liquidated"))).height:
            raise ValueError("option lifecycle does not end every selected contract")

    # 往返交易模式：持仓窗口最晚到建仓日 + exit_at_max_days
    # 个交易日（第 1 天 = 建仓日，因此保留序号 1 .. exit_at_max_days+1）。
    if exit_at_max_days is not None:
        partition_pre = ["cohort_feature_date", "symbol", "strike", "expiration"]
        daily = daily.with_columns(
            _pre_rank=pl.col("date").rank("ordinal").over(partition_pre),
        )
        daily = daily.filter(pl.col("_pre_rank") <= int(exit_at_max_days) + 1).drop("_pre_rank")

    daily = daily.with_columns(
        dmid=pl.col("instr_mid") - pl.col("instr_mid").shift(1).over(partition),
        dS=pl.col("underlying_price") - pl.col("underlying_price").shift(1).over(partition),
        _day_rank=pl.col("date").rank("ordinal").over(partition),
        _last_rank=pl.len().over(partition),
    )
    daily = daily.with_columns(
        premium_pnl_norm=(-pl.col("dmid") / pl.col("entry_straddle_mid")).fill_null(0.0),
    )
    day_rank = daily.get_column("_day_rank").to_numpy()
    last_rank = daily.get_column("_last_rank").to_numpy()
    deltas = daily.get_column("instr_delta").cast(pl.Float64).to_numpy()
    underlying_moves = daily.get_column("dS").fill_null(0.0).cast(pl.Float64).to_numpy()
    entry_mids = daily.get_column("entry_straddle_mid").cast(pl.Float64).to_numpy()
    underlying_prices = daily.get_column("underlying_price").cast(pl.Float64).to_numpy()
    hedge_positions = np.zeros(daily.height, dtype=np.float64)
    hedge_trades = np.zeros(daily.height, dtype=np.float64)
    hedge_pnl = np.zeros(daily.height, dtype=np.float64)
    hedge_cost = np.zeros(daily.height, dtype=np.float64)
    retained_position = 0.0
    hedge_spread_rate = hedge_spread_bps / 10_000.0
    for index in range(daily.height):
        if day_rank[index] == 1:
            retained_position = 0.0
        hedge_pnl[index] = retained_position * underlying_moves[index] / entry_mids[index]
        if delta_hedge:
            final_observation = day_rank[index] == last_rank[index]
            if final_observation:
                next_position = 0.0
            elif abs(deltas[index] - retained_position) > delta_threshold:
                next_position = deltas[index]
            else:
                next_position = retained_position
            trade = next_position - retained_position
            hedge_trades[index] = trade
            retained_position = next_position
            hedge_cost[index] = (
                abs(trade)
                * (underlying_prices[index] * hedge_spread_rate + equity_commission_per_share)
                / entry_mids[index]
            )
        hedge_positions[index] = retained_position
    daily = daily.with_columns(
        pl.Series("hedge_position", hedge_positions),
        pl.Series("hedge_trade", hedge_trades),
        pl.Series("hedge_pnl_norm", hedge_pnl),
        pl.Series("hedge_cost_norm", hedge_cost),
    )

    daily = daily.with_columns(
        entry_cost_norm=(
            pl.when(pl.col("_day_rank") == 1)
            .then(
                (
                    option_spread_fraction
                    * (
                        (pl.col("entry_call_mid") - pl.col("entry_call_bid"))
                        + (pl.col("entry_put_mid") - pl.col("entry_put_bid"))
                    )
                    + (2.0 * option_commission_per_contract / option_contract_multiplier)
                )
                / pl.col("entry_straddle_mid")
            )
            .otherwise(0.0)
        ).fill_null(0.0),
    )

    # 在所有模式下，买回平仓都要支付价差，不仅限于往返交易模式。
    # 平仓记录的日期是期权链首次没有报价的交易日，记录中沿用上一交易日的报价，
    # 因此从该盯市价跨至卖价买回平仓，另付佣金。
    # 这与往返交易的平仓价格相同，因为执行的是同一笔交易。只有到期日
    # 不收取这笔费用，唯一的原因是现金结算不涉及交易。
    if exit_at_max_days is None:
        daily = daily.with_columns(
            exit_cost_norm=(
                pl.when(pl.col("liquidated"))
                .then(
                    (
                        option_spread_fraction
                        * (
                            (pl.col("call_ask") - pl.col("call_mid"))
                            + (pl.col("put_ask") - pl.col("put_mid"))
                        )
                        + (2.0 * option_commission_per_contract / option_contract_multiplier)
                    )
                    / pl.col("entry_straddle_mid")
                )
                .otherwise(0.0)
            ).fill_null(0.0),
        )
    else:
        daily = daily.with_columns(
            exit_cost_norm=(
                # 到期日不计平仓买卖价差：跨式组合当天以现金结算，
                # 无需在市场上平仓，也就无需跨越价差。若计入价差，
                # 还得读取到期日报价，而 _quote_is_ordered 之所以豁免该日的
                # 报价倒挂检查，正是因为没有任何计算会读取该报价。
                pl.when(
                    (pl.col("_day_rank") == pl.col("_last_rank"))
                    & (pl.col("date") != pl.col("expiration"))
                )
                .then(
                    (
                        option_spread_fraction
                        * (
                            (pl.col("call_ask") - pl.col("call_mid"))
                            + (pl.col("put_ask") - pl.col("put_mid"))
                        )
                        + (2.0 * option_commission_per_contract / option_contract_multiplier)
                    )
                    / pl.col("entry_straddle_mid")
                )
                .otherwise(0.0)
            ).fill_null(0.0),
        )

    return daily.select(
        [
            "cohort_feature_date",
            "symbol",
            "strike",
            "expiration",
            "entry_date",
            "date",
            "weight",
            "cash_settled",
            "liquidated",
            "hedge_position",
            "hedge_trade",
            "premium_pnl_norm",
            "hedge_pnl_norm",
            "hedge_cost_norm",
            "entry_cost_norm",
            "exit_cost_norm",
        ]
    )


def _aggregate_portfolio(
    daily_cohort: pl.DataFrame,
    *,
    n_roll: int,
) -> pl.DataFrame:
    # 中文说明
    # 投资组合日收益率 = (1 / n_roll) × 所有未平仓批次的
    # （扣除成本后的批次加权收益率）之和。
    #
    # 每个批次的日收益率 = sum_i weight_i × (premium_pnl_norm +
    # hedge_pnl_norm − hedge_cost_norm − entry_cost_norm)_i，其中 weight_i 是
    # 建仓方法设定的批次内权重（等权或按得分比例加权），
    # 每个批次的权重之和为 1.0。
    #
    # 投资组合日收益率 = (1 / n_roll) × 所有未平仓批次的
    # 批次收益率之和。
    """Daily portfolio return = (1 / n_roll) × sum over open cohorts of
    (weighted cohort return after costs).

    Per-cohort per-day return = sum_i weight_i × (premium_pnl_norm +
    hedge_pnl_norm − hedge_cost_norm − entry_cost_norm)_i, where weight_i is
    the within-cohort weight set by the entry method (equal or
    score-proportional) and weights sum to 1.0 per cohort.

    Portfolio daily return = (1 / n_roll) × sum over open cohorts of
    per-cohort return.
    """
    has_exit_cost = "exit_cost_norm" in daily_cohort.columns
    if not has_exit_cost:
        daily_cohort = daily_cohort.with_columns(exit_cost_norm=pl.lit(0.0))
    daily_cohort = daily_cohort.with_columns(
        total_pnl_norm=(
            pl.col("premium_pnl_norm")
            + pl.col("hedge_pnl_norm")
            - pl.col("hedge_cost_norm")
            - pl.col("entry_cost_norm")
            - pl.col("exit_cost_norm")
        ),
        gross_pnl_norm=(pl.col("premium_pnl_norm") + pl.col("hedge_pnl_norm")),
    )
    cohort_daily = (
        daily_cohort.group_by(["cohort_feature_date", "date"])
        .agg(
            cohort_pnl_norm=(pl.col("total_pnl_norm") * pl.col("weight")).sum(),
            cohort_gross_norm=(pl.col("gross_pnl_norm") * pl.col("weight")).sum(),
            cohort_entry_cost=(pl.col("entry_cost_norm") * pl.col("weight")).sum(),
            cohort_hedge_cost=(pl.col("hedge_cost_norm") * pl.col("weight")).sum(),
            cohort_exit_cost=(pl.col("exit_cost_norm") * pl.col("weight")).sum(),
        )
        .sort(["date", "cohort_feature_date"])
    )
    port = (
        cohort_daily.group_by("date")
        .agg(
            portfolio_ret=(pl.col("cohort_pnl_norm").sum() / n_roll),
            gross_ret=(pl.col("cohort_gross_norm").sum() / n_roll),
            entry_cost_day=(pl.col("cohort_entry_cost").sum() / n_roll),
            hedge_cost_day=(pl.col("cohort_hedge_cost").sum() / n_roll),
            exit_cost_day=(pl.col("cohort_exit_cost").sum() / n_roll),
            n_open=pl.len(),
        )
        .sort("date")
    )
    return port


def _compute_metrics(port: pl.DataFrame) -> dict:
    # 中文说明
    # 根据投资组合日收益率序列计算夏普比率 / 复合年增长率 / 最大回撤 / 胜率。
    """Sharpe / CAGR / MaxDD / win-rate from the daily portfolio return series."""
    ret = port["portfolio_ret"].to_numpy()
    if len(ret) < 2:
        return {"sharpe": float("nan")}
    mean = float(ret.mean())
    std = float(ret.std(ddof=1))
    sharpe = mean / std * math.sqrt(252) if std > 0 else float("nan")
    wealth = np.cumprod(1.0 + ret)
    final = float(wealth[-1])
    years = len(ret) / 252.0
    cagr = final ** (1 / years) - 1 if final > 0 and years > 0 else float("nan")
    peak = np.maximum.accumulate(wealth)
    drawdown = (wealth - peak) / peak
    maxdd = float(drawdown.min())
    return {
        "sharpe": sharpe,
        "cagr": cagr,
        "max_drawdown": maxdd,
        "volatility": std * math.sqrt(252),
        "total_return": final - 1.0,
        "n_periods": len(ret),
        "win_rate": float((ret > 0).mean()),
        "mean_daily_return": mean,
    }


def _load_underlying_price_panel(
    raw_options_dir: Path, symbols: list[str], date_min, date_max
) -> pl.DataFrame:
    # 中文说明
    # 为给定的股票代码构建去重后的标的股票价格面板 [date, symbol, close]，
    # 覆盖 [date_min, date_max] 区间。价格取自原始期权链中的
    # underlying_price（对于同一 (date, symbol)，所有合约记录的
    # underlying_price 都相同）。
    """Build a deduplicated [date, symbol, close] panel of underlying-stock
    prices over [date_min, date_max] for the given symbols, by reading
    underlying_price out of the raw options chain (where the same
    underlying_price appears for every contract on the same (date, symbol)).
    """
    years = list(range(date_min.year, date_max.year + 1))
    parts = []
    for year in years:
        p = raw_options_dir / f"year={year}.parquet"
        if not p.exists():
            continue
        df = (
            pl.scan_parquet(p)
            .select(["date", "symbol", "underlying_price"])
            .filter(pl.col("symbol").is_in(symbols))
            .filter(pl.col("date") >= date_min)
            .filter(pl.col("date") <= date_max)
            .filter(pl.col("underlying_price") > 0)
            .unique(subset=["date", "symbol"])
            .collect()
        )
        parts.append(df)
    if not parts:
        return pl.DataFrame(schema={"timestamp": pl.Date, "symbol": pl.Utf8, "close": pl.Float64})
    panel = pl.concat(parts).rename({"date": "timestamp", "underlying_price": "close"})
    return panel.sort(["timestamp", "symbol"])


def _score_proportional_weights(frame: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 为每个建仓日添加与正得分成比例的 `weight`。
    #
    # 如果某天的得分全部非正，就没有可用于确定头寸大小的比例，
    # 因此仅在当天改用等权。建仓方法
    # `score_weighted_top_k` 和配置器 `score_weighted` 共用此函数，
    # 因为两者对按得分比例加权的定义必须一致。
    """Add a positive-score-proportional `weight` within each entry date.

    A date whose scores are all non-positive has no proportion to size by, so
    it falls back to equal weight for that date alone. Shared by the entry
    method `score_weighted_top_k` and the allocator `score_weighted`, which
    have to agree on what score-proportional means.
    """
    return (
        frame.with_columns(
            _pos_score=pl.max_horizontal(pl.col("y_score"), pl.lit(0.0)),
        )
        .with_columns(
            _score_sum=pl.col("_pos_score").sum().over("timestamp"),
            _n=pl.len().over("timestamp"),
        )
        .with_columns(
            weight=pl.when(pl.col("_score_sum") > 0)
            .then(pl.col("_pos_score") / pl.col("_score_sum"))
            .otherwise(1.0 / pl.col("_n").cast(pl.Float64)),
        )
        .drop(["_pos_score", "_score_sum", "_n"])
    )


def _apply_cohort_allocator(
    cohorts: pl.DataFrame,
    raw_options_dir: Path,
    allocation_spec: dict,
    *,
    prediction_hash: str | None = None,
    label: str | None = None,
) -> pl.DataFrame:
    # 中文说明
    # 用配置器计算的权重替换批次的 `weight` 列。
    #
    # 在每个批次的建仓日，将批次中的标的作为已选资产，
    # 逐一计算权重。计算依据可以是预测得分
    # （`score_weighted`）、各标的共形预测区间的宽度
    # （`conformal_weighted`），或滚动窗口内的标的股票
    # 收益率（`inverse_vol`、`risk_parity`、`mvo_ledoit_wolf`、`hrp`）。
    #
    # 只有在使用 `equal_weight` 时才原样返回 `cohorts`，因为
    # `_select_cohorts` 已经按这种方法加权。如果 `long_short=True`、
    # 标的价格面板为空、配置器输出为空，或方法无法识别，
    # 就抛出异常。以某个配置器名义运行回测时，
    # 绝不会悄然改用等权。
    """Replace cohort `weight` column with allocator-derived weights.

    For each cohort entry date, treats the cohort's symbols as the asset
    selection and computes per-symbol weights: from the predicted score
    (`score_weighted`), from the width of each conformal prediction interval
    (`conformal_weighted`), or from a rolling window of underlying-stock
    returns (`inverse_vol`, `risk_parity`, `mvo_ledoit_wolf`, `hrp`).

    Returns `cohorts` unchanged only for `equal_weight`, which is the weighting
    `_select_cohorts` has already applied. Raises for `long_short=True`, an
    empty underlying price panel, an empty allocator output, or any
    unrecognized method - never falls through silently to equal-weight under
    an allocator-named run.
    """
    method = allocation_spec.get("method", "equal_weight")
    if method == "equal_weight":
        return cohorts

    if bool(allocation_spec.get("long_short", False)):
        # HTM 批次核算模拟将一篮子头寸持有至到期，每个批次内的
        # 权重必须非负且总和为 1。下游的
        # `.abs()` + 重新归一化会悄然消除空头方向，实际生成纯多头收益率序列，
        # 却把回测保存为 `long_short=True`。因此拒绝这种配置。
        raise ValueError(
            "HTM dispatch does not support long_short=True (would silently "
            "strip the short leg in cohort weight normalization). Use the "
            "vectorized path or set long_short=False."
        )

    max_weight = float(allocation_spec.get("max_weight", 0.0))

    # 根据持仓批次构建预测数据框（已按每个周五的得分筛选出前 K 名）。
    # 这里需要排序，因为 `unique` 按哈希处理产生的顺序返回各行，
    # 而下列每个配置器的数值结果都受该顺序影响：`score_weighted` 对同一天的浮点数求和，
    # 基于协方差的配置器则从
    # `preds["symbol"].unique()` 获取列顺序。只有行顺序稳定，两类计算结果
    # 才能精确到最后一个比特都一致。如果不排序，同一请求解析两次会得到不同的摘要，
    # 而在全新进程中重放决策时，恰恰不允许这种差异。
    preds = (
        cohorts.select(
            pl.col("timestamp"),
            pl.col("symbol"),
            pl.col("y_score"),
        )
        .unique(subset=["timestamp", "symbol"])
        .sort("timestamp", "symbol")
    )

    max_cohort_size = cast(int, preds.group_by("timestamp").len()["len"].max())
    top_k_for_alloc = max(int(allocation_spec.get("top_k", 0)), max_cohort_size)

    if method == "score_weighted":
        # 信号阶段可能采用任一建仓方法选出该批次，
        # 因此必须在此计算权重，不能预设权重。过去直接沿用信号权重，
        # 导致每当信号使用 `equal_weight_top_k` 时，
        # `score_weighted` 回测实际采用的都是等权。
        weights = _score_proportional_weights(preds).select("timestamp", "symbol", "weight")
    elif method == "conformal_weighted":
        from case_studies.utils.allocation import compute_conformal_weights
        from case_studies.utils.conformal import (
            CALIBRATION_VERSION,
            DEFAULT_ALPHA,
            DEFAULT_MIN_CALIBRATION_N,
            load_conformal_widths,
        )

        if not prediction_hash:
            raise ValueError(
                "conformal_weighted sizes each position by the width of its conformal "
                "prediction interval, which is calibrated per prediction set; the caller "
                "must pass prediction_hash."
            )
        # 请求中要一并传入标签。如果还没有区间宽度文件，
        # `load_conformal_widths` 就会生成一个。生成时需要设置隔离期，
        # 如果没有给定具体数值，就根据标签查取。过去这里遗漏了标签，
        # 导致每个预测集的首次共形请求都未能执行校准，而是报错“共形
        # 校准需要以标签的预测期作为隔离期”，
        # 13_portfolio_management 就是因此中止的。通用运行器一直都会传入标签。
        widths = load_conformal_widths(
            CASE_STUDY_ID,
            prediction_hash,
            alpha=float(allocation_spec.get("alpha", DEFAULT_ALPHA)),
            min_calibration_n=int(
                allocation_spec.get("min_calibration_n", DEFAULT_MIN_CALIBRATION_N)
            ),
            calibration_version=str(
                allocation_spec.get("calibration_version", CALIBRATION_VERSION)
            ),
            label=label or None,
        )
        if widths["timestamp"].dtype != preds["timestamp"].dtype:
            widths = widths.cast({"timestamp": preds["timestamp"].dtype})
        # 如果建仓日早于首个校准窗口，就没有仅用此前数据校准的区间宽度，
        # 因此无法用这种方法确定头寸大小。应剔除这些批次，
        # 而不能用等权填补，因为该配置器的目的正是替代等权。
        # 向量化路径也会剔除相同的决策日。
        calibrated = widths.select("timestamp").unique()
        cohorts = cohorts.join(calibrated, on="timestamp", how="inner")
        preds = preds.join(calibrated, on="timestamp", how="inner")
        if preds.is_empty():
            raise RuntimeError(
                "conformal_weighted: no cohort entry date has prior-only calibrated "
                "widths. Refuse to silently fall back to equal-weight."
            )
        weights = compute_conformal_weights(
            preds,
            widths,
            top_k_for_alloc,
            long_short=False,
            floor_quantile=float(allocation_spec.get("floor_quantile", 0.01)),
        )
    else:
        from case_studies.utils.allocation import (
            compute_hrp_weights,
            compute_inverse_vol_weights,
            compute_mvo_weights,
            compute_risk_parity_weights,
        )

        # 两个参数分别取默认值，以保留原有计算结果：`vol_window=63`
        # （inverse_vol/risk_parity/hrp 的滚动标准差窗口）和
        # `lookback=126`（MVO 的协方差窗口）。下方的面板数据回填公式
        # 使用 max(vol_window, lookback)，以覆盖两者中较长的窗口。
        vol_window = int(allocation_spec.get("vol_window", 63))
        lookback = int(allocation_spec.get("lookback", 126))

        symbols = sorted(preds["symbol"].unique().to_list())
        date_min = preds["timestamp"].min()
        date_max = preds["timestamp"].max()
        # 协方差估计所需的回填窗口：所用最长回溯期的 2x。
        if not isinstance(date_min, (date, datetime)) or not isinstance(date_max, (date, datetime)):
            raise TypeError("option allocation timestamps must contain dates")
        # 读取最早批次建仓前 ~1 年的数据，确保覆盖滚动窗口。
        backfill_days = max(vol_window, lookback) * 2
        panel_start = date_min - timedelta(days=backfill_days + 30)

        prices = _load_underlying_price_panel(raw_options_dir, symbols, panel_start, date_max)
        if prices.is_empty():
            # 使用非等权配置器标签时，禁止悄然改用等权，否则保存的
            # 回测记录会声称采用了
            # `method=hrp/mvo/etc.`，实际执行的却是 equal_weight，
            # 使下游的配置器比较分析失真。
            raise RuntimeError(
                f"HTM allocator '{method}' requires an underlying price panel; "
                f"none available for {len(symbols)} symbols in [{panel_start}, "
                f"{date_max}]. Refuse to silently fall back to equal-weight."
            )

        # 统一数据类型：预测表和批次表的时间戳都使用 Date 类型。配置器
        # 内部执行 pct_change 时需要可排序的时间戳，Date 满足要求。
        if prices["timestamp"].dtype != preds["timestamp"].dtype:
            prices = prices.cast({"timestamp": preds["timestamp"].dtype})

        if method == "inverse_vol":
            weights = compute_inverse_vol_weights(
                preds, prices, top_k_for_alloc, vol_window=vol_window, long_short=False
            )
        elif method == "risk_parity":
            weights = compute_risk_parity_weights(
                preds, prices, top_k_for_alloc, vol_window=vol_window, long_short=False
            )
        elif method in ("mvo", "mvo_ledoit_wolf"):
            weights = compute_mvo_weights(
                preds,
                prices,
                top_k_for_alloc,
                lookback=lookback,
                max_weight=max_weight if max_weight > 0 else 0.15,
                long_short=False,
            )
        elif method == "hrp":
            weights = compute_hrp_weights(
                preds, prices, top_k_for_alloc, vol_window=vol_window, long_short=False
            )
        else:
            raise ValueError(
                f"HTM dispatch: unsupported allocation method '{method}'. "
                "Supported: equal_weight, score_weighted, conformal_weighted, "
                "inverse_vol, risk_parity, mvo, mvo_ledoit_wolf, hrp."
            )

    if weights.is_empty():
        raise RuntimeError(
            f"HTM allocator '{method}' returned no weights for "
            f"{preds['timestamp'].n_unique()} cohort dates. Refuse to silently "
            "fall back to equal-weight."
        )

    # 应用 max_weight 上限（与向量化路径一致）。两种 MVO 变体
    # 都已在 compute_mvo_weights 内部限制权重，因此跳过外部限制，
    # 避免重复设限（即使 max_weight 相同，重复设限也会改变权重分布的尾部）。
    if max_weight > 0 and method not in ("mvo", "mvo_ledoit_wolf"):
        from case_studies.utils.allocation import _cap_weights

        weights = _cap_weights(weights, max_weight)

    # 按时间戳重新归一化，使权重之和为 1.0（配置器可能产生带符号的权重，
    # 而批次内的权重必须非负且总和为 1）。
    weights = weights.with_columns(pl.col("weight").abs().alias("weight"))
    weights = weights.with_columns(
        (pl.col("weight") / pl.col("weight").sum().over("timestamp")).alias("weight")
    )

    # 通过左连接，用配置器给出的权重替换 cohorts.weight 列。
    out = cohorts.drop("weight").join(
        weights.select(["timestamp", "symbol", "weight"]),
        on=["timestamp", "symbol"],
        how="left",
    )
    # 如果某些标的因历史数据不足等原因未出现在配置器输出中，
    # 就用批次内的等权权重回填，以免丢弃已选标的。
    out = out.with_columns(
        pl.when(pl.col("weight").is_null())
        .then(1.0 / pl.len().over("timestamp").cast(pl.Float64))
        .otherwise(pl.col("weight"))
        .alias("weight")
    )
    # 最后再归一化一次，以防填补空值后权重之和不再为 1。
    out = out.with_columns(
        (pl.col("weight") / pl.col("weight").sum().over("timestamp")).alias("weight")
    )
    # 权重为零表示配置器决定不持有该标的，因此将其移出批次。
    #
    # `_select_cohorts` 按得分选出前 k 名，这里的每个配置器都可以不给
    # 其中某个标的分配资金：如果区间太宽，无法据此确定头寸大小，`conformal_weighted` 就将该标的权重置零，
    # `mvo_ledoit_wolf` 的角点解也会给出零权重。以零权重保留该标的，
    # 就等于发布了一项交易量为零的合约交易决策。决策验证器
    # 会拒绝它，这样处理是正确的，因为决策文件记录的是实际交易的合约。
    # 删除该行后，其余权重之和仍然为一，
    # 因为去掉零不会改变总和。
    #
    # 如果配置器将某个建仓日的全部权重置零，情况就不同了：当天没有发生交易，
    # 上面的归一化也已因除数为零而产生空值或 NaN，
    # 因此要抛出异常，不能悄然丢弃该日。
    held = out.filter(pl.col("weight") > 0)
    emptied = set(out["timestamp"].unique().to_list()) - set(held["timestamp"].unique().to_list())
    if emptied:
        raise ValueError(
            f"HTM allocator '{method}' left {len(emptied)} of "
            f"{out['timestamp'].n_unique()} entry dates with no positive weight, so those "
            "cohorts have nothing to hold"
        )
    return held


# : 具有指定类型的跨式空头决策数据框除权重外还必须包含的字段。如果调用方
# : 仅根据预测推导权重（留出集重训练就是如此），它就不具备这些字段。
# : 若仍将这样的数据框当作指定类型传入，下方的检查会发现问题。为这组字段命名，
# : 是为了让调用方在决定传入什么之前也能做同样的检查。
OPTION_DECISION_COLUMNS: frozenset[str] = frozenset(
    {
        "timestamp",
        "symbol",
        "strike",
        "expiration",
        "entry_date",
        "entry_straddle_mid",
        "entry_call_mid",
        "entry_call_bid",
        "entry_call_ask",
        "entry_put_mid",
        "entry_put_bid",
        "entry_put_ask",
        "weight",
    }
)


def run_htm_daily_mtm(
    case_study: str,
    predictions: pl.DataFrame,
    labels_dir: Path,
    raw_options_dir: Path,
    *,
    method: str = "equal_weight_top_k",
    top_k: int = TOP_K_DEFAULT,
    percentile: float = 90.0,
    n_roll: int = N_ROLL_DEFAULT,
    delta_hedge: bool = True,
    delta_threshold: float = DELTA_THRESHOLD_DEFAULT,
    hedge_spread_bps: float = HEDGE_SPREAD_BPS_DEFAULT,
    equity_commission_per_share: float = EQUITY_COMMISSION_PER_SHARE_DEFAULT,
    option_commission_per_contract: float = OPTION_COMMISSION_PER_CONTRACT_DEFAULT,
    option_contract_multiplier: int = OPTION_CONTRACT_MULTIPLIER_DEFAULT,
    exit_at_max_days: int | None = None,
    allocation_spec: dict | None = None,
    decisions: pl.DataFrame | None = None,
    option_lifecycle: pl.DataFrame | None = None,
    option_spread_fraction: float = 1.0,
    prediction_hash: str | None = None,
    label: str | None = None,
) -> dict:
    # 中文说明
    # 运行持有至到期（HTM）的跨式空头策略逐日盯市回测，并返回结果字典。
    #
    # ``method`` 选择建仓和加权方案（与向量化信号分派器一致）：
    # ``equal_weight_top_k`` 按 y_score 选出前 K 名并等权配置；
    # ``score_weighted_top_k`` 选出前 K 名，按正得分的比例加权；
    # ``cross_sectional_percentile`` 选出得分高于
    # y_score 第 p 百分位数的标的，并等权配置。
    #
    # 返回的字典包含：
    #   - ``daily_returns``: pl.DataFrame [date, portfolio_ret, gross_ret, n_open,
    #     entry_cost_day, hedge_cost_day]
    #   - ``metrics``: 字典，包含 sharpe, cagr, max_drawdown, volatility, total_return,
    #     n_periods, win_rate, mean_daily_return
    """Run the HTM daily-MTM short-straddle backtest and return a result dict.

    ``method`` selects the entry-and-weighting scheme (mirrors the vectorized
    signal dispatcher): ``equal_weight_top_k`` picks top-K by y_score with
    equal weight; ``score_weighted_top_k`` picks top-K with positive-score-
    proportional weight; ``cross_sectional_percentile`` picks names above the
    p-th y_score percentile with equal weight.

    Returns a dict with:
      - ``daily_returns``: pl.DataFrame [date, portfolio_ret, gross_ret, n_open,
        entry_cost_day, hedge_cost_day]
      - ``metrics``: dict with sharpe, cagr, max_drawdown, volatility, total_return,
        n_periods, win_rate, mean_daily_return
    """
    assert case_study == CASE_STUDY_ID, f"htm_daily_mtm is sp500_options only, got {case_study!r}"
    if n_roll < 1:
        raise ValueError("n_roll must be positive")

    if decisions is None:
        contract_returns = pl.read_parquet(labels_dir / "contract_returns.parquet")
        cohorts = _select_cohorts(
            predictions,
            contract_returns,
            method=method,
            top_k=top_k,
            percentile=percentile,
            raw_options_dir=raw_options_dir,
        )
    else:
        missing = OPTION_DECISION_COLUMNS - set(decisions.columns)
        if missing:
            raise ValueError(f"typed option decisions are missing columns: {sorted(missing)}")
        cohorts = decisions
    if cohorts.is_empty():
        raise ValueError("No cohorts selected from predictions")

    # 应用配置器（第 17 章）。当 `allocation_spec.method` 取
    # inverse_vol/risk_parity/mvo_ledoit_wolf/hrp 之一时，用标的股票
    # 收益率滚动窗口计算出的权重替换 `_select_cohorts` 为各标的
    # 设定的权重（等权或按得分加权）。每个批次的
    # 建仓日都对应一个独立的配置问题，交由标准的
    # `case_studies.utils.allocation` 辅助函数处理。这些函数已实现
    # 采用协方差收缩估计的均值方差优化、层次风险平价等方法。
    if allocation_spec and decisions is None:
        cohorts = _apply_cohort_allocator(
            cohorts,
            raw_options_dir,
            allocation_spec,
            prediction_hash=prediction_hash,
            label=label,
        )

    contract_mids = (
        option_lifecycle
        if option_lifecycle is not None
        else _load_option_lifecycle(cohorts, raw_options_dir)
    )

    daily_cohort = _compute_cohort_daily_pnl(
        cohorts,
        contract_mids,
        delta_hedge=delta_hedge,
        hedge_spread_bps=hedge_spread_bps,
        equity_commission_per_share=equity_commission_per_share,
        option_commission_per_contract=option_commission_per_contract,
        option_contract_multiplier=option_contract_multiplier,
        delta_threshold=delta_threshold,
        exit_at_max_days=exit_at_max_days,
        option_spread_fraction=option_spread_fraction,
    )

    port = _aggregate_portfolio(daily_cohort, n_roll=n_roll)
    metrics = _compute_metrics(port)

    return {
        "daily_returns": port,
        "metrics": metrics,
    }
