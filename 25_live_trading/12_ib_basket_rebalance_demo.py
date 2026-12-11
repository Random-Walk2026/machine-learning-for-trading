# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="interactive-brokers-basket-rebalance-demo"></a>
#
# # 盈透证券一篮子股票再平衡演示
#
# **第 25 章：实盘交易系统**
# **对应小节**：25.2（接入盈透证券 Interactive Brokers）。
#
# **Docker 镜像**：`ml4t`（需要在主机的 7497 端口运行 IB TWS/Gateway）。
#
# 本笔记本将 `03_ib_paper_trading_demo` 的单笔订单流程扩展为完整的每日调仓流程，使用固定的 20 只美国大盘股。生成发布结果时只制定计划；显式启用模拟账户提交后，还能演示单笔订单无法体现的三项机制：
#
# 1. **核对持仓。** 将 IB 当前头寸与模型目标头寸比较，计算弥合差距所需的一篮子订单。在生产环境中，这是纠正持仓偏离的*唯一*环节；如果缺失，偏差会逐次累积。
# 2. **制定篮子计划并选择是否提交。** 构造完整差额订单篮子。只有明确授权的模拟账户运行才会通过 `SafeBroker` 并发提交。
# 3. **成交后归因约定。** 可选的模拟账户流程将成交价格与最近一个已完成交易日的收盘价比较。发布模式仅报告计划名义金额，不改变经纪商账户状态。
#
# **资产范围**：固定 20 只美国大盘股（AAPL、MSFT、GOOGL、AMZN、META、NVDA、JPM、V、JNJ、PG、UNH、HD、DIS、MA、BAC、KO、PEP、XOM、CVX、WMT）。
#
# **交叉参考**
# - 第 25.2 节：接入盈透证券概述。
# - 第 25.5 节：订单生命周期管理（`SafeBroker` 所用的状态机）。
# - 第 25.7 节：运行准备（对整篮订单生效的紧急停机与风险限额）。
#
# **学习目标**
# - 比较经纪商当前头寸与模型目标，将差额表达为具体订单列表。
# - 检查不改变账户状态的订单计划，并查看每笔订单保留的风险检查输入。
# - 理解明确授权的模拟运行如何核对成交并估算执行成本。
#
# **预备知识**
# - 第 25.2 节介绍 IB 连接，第 25.5 节介绍订单状态机。
# - 运行已启用模拟账户 API 访问的 IB TWS 或 Gateway。这是必要条件：若无法连接会话，笔记本会明确报错，不会用模拟对象代替。

# %% [markdown]
# <a id="1-setup-and-configuration"></a>
#
# ## 1. 设置与配置
#
# 参数单元确定部署所需的运行范围：要连接的主机和端口、每次调仓部署的名义金额，以及多头部分包含多少只股票。生产配置通过 Papermill 覆盖默认值。

# %%
# 中文说明
# IB 篮子再平衡演示：通过 IB 模拟账户为固定的 20 只美国大盘股组成的资产池进行每日调仓。
"""IB Basket Rebalance Demo: daily rebalance of a 20-name US large-cap universe via IB paper."""

import asyncio
import hashlib
import json
import logging
import warnings
from datetime import UTC, datetime

import matplotlib.pyplot as plt
import polars as pl
from async_utils import run_async
from ib_async import Stock
from ml4t.backtest import OrderSide, OrderType
from ml4t.live import LiveRiskConfig, SafeBroker
from ml4t.live.brokers.ib import IBBroker

from utils.paths import display_path, get_output_dir
from utils.style import COLORS, add_message_title, show_with_alt


def run_demo(awaitable):
    # 中文说明
    # 运行异步演示，仅过滤 nest_asyncio 在 Python 3.14 下的弃用警告。
    """Run an async demo while suppressing only nest_asyncio's Python 3.14 deprecation."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"nest_asyncio")
        return run_async(awaitable)


# %% [markdown]
# `MARKET_DATA_TYPE` 决定 TWS 返回哪种行情。将其保留为 `None` 会沿用当前会话的配置，适合已订阅实时 Level 1 行情的模拟账户。没有这类订阅的模拟账户会拒绝 MARKET 市价单，并提示“No market data available...”，因此本笔记本请求延迟报价。TWS 接受四个值：1 表示实时行情，2 表示冻结行情，3 表示延迟行情，4 表示延迟冻结行情。

# %% tags=["parameters"]
IB_HOST = "127.0.0.1"
IB_PORT = 7497
CLIENT_ID = 12
ACCOUNT = ""
UNIVERSE = [
    "AAPL",
    "MSFT",
    "GOOGL",
    "AMZN",
    "META",
    "NVDA",
    "JPM",
    "V",
    "JNJ",
    "PG",
    "UNH",
    "HD",
    "DIS",
    "MA",
    "BAC",
    "KO",
    "PEP",
    "XOM",
    "CVX",
    "WMT",
]
TOP_K_LONG = 5
TARGET_NOTIONAL_USD = 50_000
MAX_POSITION_USD = 15_000
MAX_ORDER_USD = 12_000
MAX_DAILY_LOSS_USD = 5_000
WARMUP_DAYS = 60
OUTSIDE_RTH = False  # 设为 True 允许市价单在常规交易时段外执行
MARKET_DATA_TYPE: int | None = 3  # 使用延迟报价，说明见上文
SUBMIT_PAPER_ORDERS = False  # 必须显式启用；生成发布结果时只读

# %%
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("basket_demo")
logging.getLogger("ib_async").setLevel(logging.WARNING)
logging.getLogger("ml4t.live.brokers.ib").setLevel(logging.WARNING)

print("=" * 60)
print("IB BASKET REBALANCE DEMO")
print("=" * 60)
# 显示文字：资产池：`{len(UNIVERSE)}` 只股票（`{', '.join(UNIVERSE[:5])}`，……）
print(f"Universe: {len(UNIVERSE)} names ({', '.join(UNIVERSE[:5])}, ...)")
# 显示文字：多头部分：按信号排名前 `{TOP_K_LONG}` 的股票
print(f"Long leg: top {TOP_K_LONG} by signal")
# 显示文字：每条腿的目标名义金额：$`{TARGET_NOTIONAL_USD:,}`
print(f"Target notional per leg: ${TARGET_NOTIONAL_USD:,}")
# 显示文字：头寸上限：$`{MAX_POSITION_USD:,}` | 订单上限：$`{MAX_ORDER_USD:,}`
print(f"Position cap: ${MAX_POSITION_USD:,}  |  Order cap: ${MAX_ORDER_USD:,}")
# 显示文字：主机/端口：`{IB_HOST}`:`{IB_PORT}`，client_id=`{CLIENT_ID}`
print(f"Host/port: {IB_HOST}:{IB_PORT}  client_id={CLIENT_ID}")
# 显示文字：是否提交订单：`{('ENABLED' if SUBMIT_PAPER_ORDERS else 'DISABLED (planning only)')}`
print(f"Order submission: {'ENABLED' if SUBMIT_PAPER_ORDERS else 'DISABLED (planning only)'}")

# %% [markdown]
# 配置摘要明确展示部署边界。头寸及订单上限由 `SafeBroker` 强制执行，任何一项超限都会在订单抵达 IB 之前报错。

# %% [markdown]
# <a id="2-connect-to-ib-paper-session"></a>
#
# ## 2. 连接 IB 模拟账户会话
#
# 笔记本要求实际可连通的 IB 模拟会话，不会悄然退回其他模式。如果在配置的主机与端口上没有运行 TWS 或 IB Gateway，该单元会打印具体设置说明并退出。在真实经纪商缺失时暗中用模拟状态替代，与本章要展示的运维纪律不符。

# %%
OUTPUT_DIR = get_output_dir(25, "ib_basket_rebalance_demo")
STATE_FILE = OUTPUT_DIR / "risk_state.json"
STATE_FILE.parent.mkdir(parents=True, exist_ok=True)


# %% [markdown]
# 连接检查会拒绝不可达的服务，也会拒绝任何不属于 IB 模拟账户的受管账户。


# %%
async def open_ib_session() -> IBBroker:
    # 中文说明
    # 连接 IB 模拟账户会话；失败时抛出异常并给出可操作的说明。
    """Connect to the IB paper session. Raises on failure with actionable instructions."""
    broker = IBBroker(
        host=IB_HOST,
        port=IB_PORT,
        client_id=CLIENT_ID,
        account=ACCOUNT or None,
        market_data_type=MARKET_DATA_TYPE,
    )
    try:
        await asyncio.wait_for(broker.connect(), timeout=10.0)
    except (TimeoutError, ConnectionRefusedError, OSError) as exc:
        print()
        print("=" * 60)
        # 显示文字：错误：无法连接 IB 模拟账户会话
        print("ERROR: IB paper session unreachable")
        print("=" * 60)
        # 显示文字：无法连接 `{IB_HOST}`:`{IB_PORT}`（client_id=`{CLIENT_ID}`）
        print(f"Could not connect to {IB_HOST}:{IB_PORT} (client_id={CLIENT_ID})")
        # 显示文字：底层错误：`{type(exc).__name__}`：`{exc}`
        print(f"Underlying error: {type(exc).__name__}: {exc}")
        print()
        # 显示文字：设置检查清单：
        print("Setup checklist:")
        # 显示文字：1. 启动 TWS 或 IB Gateway，登录模拟账户。
        print("  1. Start TWS or IB Gateway and log into a paper account.")
        # 显示文字：2. 打开 Edit → Global Configuration → API → Settings（编辑 → 全局配置 → API → 设置）：
        print("  2. Edit -> Global Configuration -> API -> Settings:")
        # 显示文字：- 必须勾选“Enable ActiveX and Socket Clients”（启用 ActiveX 与套接字客户端）。
        print("     - 'Enable ActiveX and Socket Clients' must be checked.")
        # 显示文字：- 套接字端口应为 `{IB_PORT}`（TWS 模拟账户=7497，Gateway 模拟账户=4002）。
        print(f"     - Socket port must be {IB_PORT} (TWS paper=7497, Gateway paper=4002).")
        # 显示文字：- 将 127.0.0.1 加入“Trusted IPs”（受信任 IP），或取消勾选“Read-Only API”（只读 API）。
        print("     - 127.0.0.1 must be in 'Trusted IPs', or unchecked 'Read-Only API'.")
        # 显示文字：3. 确认没有其他客户端使用 client_id=`{CLIENT_ID}`。
        print(f"  3. Confirm no other client is using client_id={CLIENT_ID}.")
        print()
        # 显示文字：待 TWS 可连接后，再次运行本笔记本。
        print("Re-run this notebook once TWS is reachable.")
        raise SystemExit(1) from exc
    accounts = [str(account) for account in broker.ib.managedAccounts()]
    if not accounts or any(not account.upper().startswith("DU") for account in accounts):
        await broker.disconnect()
        raise RuntimeError(
            "Refusing non-paper IB session: every managed account must start with 'DU'"
        )
    logger.info("Connected to IB paper session at %s:%s", IB_HOST, IB_PORT)
    return broker


# %%
broker = run_demo(open_ib_session())
# 显示文字：已验证 IB 模拟账户会话连接至 `{IB_HOST}`:`{IB_PORT}`
print(f"\nVerified IB paper session connected at {IB_HOST}:{IB_PORT}")

# %% [markdown]
# 运行到此表示确实连接了模拟账户。此后的订单、头寸快照与对账差异均反映经纪商的权威状态，不是进程内自行生成的模拟结果。

# %% [markdown]
# <a id="3-wrap-in-safebroker-and-reconcile-persisted-state"></a>
#
# ## 3. 使用 SafeBroker 封装，并核对持久化状态
#
# `SafeBroker` 强制执行头寸与订单上限，跨多次运行保留紧急停机开关状态，并在 `connect()` 时将上一会话持久化的快照与经纪商当前头寸、挂单进行比较。报告出现差异，说明两次会话之间发生了变动，例如盘后订单尚未清除、手工平仓，或上次落盘后又有部分成交。此时必须停下来让操作员调查，不能直接提交篮子。

# %%
risk_config = LiveRiskConfig(
    max_position_value=MAX_POSITION_USD,
    max_order_value=MAX_ORDER_USD,
    max_daily_loss=MAX_DAILY_LOSS_USD,
    max_data_staleness_seconds=120,
    shadow_mode=not SUBMIT_PAPER_ORDERS,
    state_file=str(STATE_FILE),
)
safe_broker = SafeBroker(broker, risk_config)
run_demo(safe_broker.connect())

report = safe_broker.reconciliation_report
if report is None or not report["clean"]:
    print()
    print("=" * 60)
    # 显示文字：错误：启动对账存在差异
    print("ERROR: Startup reconciliation is not clean")
    print("=" * 60)
    # 显示文字：状态文件：`{STATE_FILE}`
    print(f"State file: {STATE_FILE}")
    if report is not None:
        for key in (
            "missing_positions",
            "unexpected_positions",
            "quantity_mismatches",
            "missing_pending_orders",
            "unexpected_pending_orders",
        ):
            value = report.get(key)
            if value:
                print(f"  {key}: {value}")
    print()
    # 显示文字：重新运行篮子调仓循环前，请先在 TWS 中调查差异。
    print("Investigate the divergence in TWS before re-running the basket loop.")
    # 显示文字：若差异在预期之内（例如手工清仓），可删除 `{STATE_FILE}` 以重置。
    print(f"If the divergence is expected (manual flatten, etc.), delete {STATE_FILE} to reset.")
    raise SystemExit(1)

# 显示文字：SafeBroker 配置为 max_position=$`{MAX_POSITION_USD:,}`, max_order=$`{MAX_ORDER_USD:,}`，max_daily_loss=$`{MAX_DAILY_LOSS_USD:,}`
print(
    f"SafeBroker configured with max_position=${MAX_POSITION_USD:,}, "
    f"max_order=${MAX_ORDER_USD:,}, max_daily_loss=${MAX_DAILY_LOSS_USD:,}"
)
# 显示文字：对账一致（状态文件 `{display_path(STATE_FILE)}`）
print(f"Reconciliation: clean (state file {display_path(STATE_FILE)})")

# %% [markdown]
# `SafeBroker.connect()` 是集中发现上一会话残留问题的环节。例如上次运行留下盘后挂单、在图形界面手工平仓，或在最后一次落盘后出现部分成交，都会使对账报告不一致。笔记本在操作员解决差异前拒绝启动篮子。后续每条腿都通过 `safe_broker`，因此统一应用相同的头寸与订单上限。

# %% [markdown]
# <a id="4-fetch-warmup-bars-from-ib"></a>
#
# ## 4. 从 IB 获取预热期 K 线
#
# 为了按 20 日动量信号对股票排序，需要约三个月的近期日线历史。实际交易笔记本应从将负责订单执行的同一经纪商会话取得预热 K 线。如果改用研究阶段的加载器，可能用过期价格排序，甚至根据已不能代表当前行情的历史水平确定头寸大小。这里使用 `reqHistoricalDataAsync` 为资产池中每只股票提取 `WARMUP_DAYS` 的日线，并借助 `asyncio.gather` 并行处理 20 个请求。


# %%
IB_BAR_AUDIT: list[dict] = []


# %% [markdown]
# 在解析前先对 IB 原始 K 线计算哈希和行数，使经纪商数据入口可复核。


# %%
def audit_ib_bars(symbol: str, bars: list) -> dict:
    # 中文说明
    # 返回原始记录标识与重复日期诊断信息。
    """Return raw-record identity and duplicate-date diagnostics."""
    canonical = [
        {
            "date": str(bar.date),
            "open": float(bar.open),
            "high": float(bar.high),
            "low": float(bar.low),
            "close": float(bar.close),
            "volume": float(bar.volume or 0),
        }
        for bar in bars
    ]
    dates = [row["date"] for row in canonical]
    payload = json.dumps(canonical, separators=(",", ":"), sort_keys=True).encode()
    return {
        "symbol": symbol,
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "raw_rows": len(canonical),
        "duplicate_dates": len(dates) - len(set(dates)),
    }


# %% [markdown]
# 各品种的解析器保留其身份，一根原始 IB K 线转换为一行标准数据。


# %%
async def fetch_one_symbol_bars(ib_app: object, symbol: str, days: int) -> list[dict]:
    # 中文说明
    # 从 IB 获取 `symbol` 的每日 OHLCV K 线；若该合约没有数据，返回 []。
    """Return daily OHLCV bars for `symbol` from IB. Returns [] when IB has no data for the contract."""
    contract = Stock(symbol, "SMART", "USD")
    qualified = await ib_app.qualifyContractsAsync(contract)
    if not qualified:
        logger.warning("IB could not qualify %s; skipping", symbol)
        return []
    raw_bars = await ib_app.reqHistoricalDataAsync(
        qualified[0],
        endDateTime="",
        durationStr=f"{days} D",
        barSizeSetting="1 day",
        whatToShow="TRADES",
        useRTH=True,
        # `timeout=0` 禁用 ib_async 内部的 `asyncio.wait_for` 包装器，该包装器在 Python 3.14 的 nest_asyncio 环境中会失败。IB 请求仍使用自身的网络超时设置。
        timeout=0,
    )
    audit = audit_ib_bars(symbol, raw_bars)
    rows = []
    for bar in raw_bars:
        ts = bar.date
        if not isinstance(ts, datetime):
            ts = datetime.combine(ts, datetime.min.time())
        rows.append(
            {
                "symbol": symbol,
                "timestamp": ts,
                "open": float(bar.open),
                "high": float(bar.high),
                "low": float(bar.low),
                "close": float(bar.close),
                "volume": float(bar.volume or 0),
            }
        )
    audit["parsed_rows"] = len(rows)
    IB_BAR_AUDIT.append(audit)
    return rows


# %% [markdown]
# 通过 `asyncio.gather` 在全部股票间并行拉取数据，再将各行拼成一张 OHLCV 面板供下游使用。


# %%
async def fetch_warmup_bars(ib_app: object, universe: list[str], days: int) -> pl.DataFrame:
    # 中文说明
    # 并行从 IB 拉取 `universe` 中所有股票的每日 K 线。
    """Pull daily bars for every name in `universe` from IB in parallel."""
    per_symbol = await asyncio.gather(*[fetch_one_symbol_bars(ib_app, s, days) for s in universe])
    rows = [r for symbol_rows in per_symbol for r in symbol_rows]
    if not rows:
        raise RuntimeError(
            "IB returned zero bars for the entire universe; check market-data subscriptions"
        )
    return pl.DataFrame(rows).sort(["symbol", "timestamp"])


# %%
bars = run_demo(fetch_warmup_bars(broker.ib, UNIVERSE, WARMUP_DAYS))
ib_audit_frame = pl.DataFrame(IB_BAR_AUDIT)
if len(ib_audit_frame) == 0:
    raise RuntimeError("No IB bar payload reached the parser audit")
assert (ib_audit_frame["raw_rows"] == ib_audit_frame["parsed_rows"]).all()
assert ib_audit_frame["duplicate_dates"].sum() == 0


# %% [markdown]
# 决策面板排除当前 UTC 日期，并以原始计数核对被排除的记录。


# %%
bars = bars.filter(pl.col("timestamp").dt.date() < datetime.now(UTC).date())
if len(bars) == 0:
    raise RuntimeError("IB returned no completed daily bars before the current UTC date")

completed_counts = bars.group_by("symbol").len().rename({"len": "completed_rows"})
ib_audit_frame = (
    ib_audit_frame.join(completed_counts, on="symbol", how="left")
    .with_columns(pl.col("completed_rows").fill_null(0))
    .with_columns(current_or_future_rows_excluded=pl.col("parsed_rows") - pl.col("completed_rows"))
)
assert (ib_audit_frame["current_or_future_rows_excluded"] >= 0).all()
print(
    ib_audit_frame.select(
        "symbol",
        "payload_sha256",
        "raw_rows",
        "completed_rows",
        "current_or_future_rows_excluded",
    )
)

# 显示文字：预热 K 线：`{bars['symbol'].n_unique()}` 个品种，共 `{len(bars):,}` 行（最后收盘：`{bars['timestamp'].max().date()}`）
print(
    f"\nWarmup bars: {len(bars):,} rows over {bars['symbol'].n_unique()} symbols (last close: {bars['timestamp'].max().date()})"
)
latest_close = (
    bars.group_by("symbol")
    .agg(
        pl.col("close").last().alias("last_close"),
        pl.col("timestamp").last().alias("timestamp"),
    )
    .sort("symbol")
)
# 显示文字：最新收盘价表：`{len(latest_close)}` 个品种
print(f"Latest close table: {len(latest_close)} symbols")

# %% [markdown]
# <a id="5-signal-computation-and-target-basket"></a>
#
# ## 5. 计算信号与目标篮子
#
# 信号使用简单的 20 日动量代理指标，足以演示实际执行机制。第 6 章已说明，单靠朴素动量还不足以形成达到研究标准的因子。目标篮子做多信号排名前 `TOP_K_LONG` 的股票，其余不持仓。


# %%
def compute_target_basket(bars_frame: pl.DataFrame, top_k: int, notional: float) -> pl.DataFrame:
    # 中文说明
    # 返回当前调仓所需的数据表，包含 `symbol`、`signal`、`target_qty`。
    """Return a frame with `symbol`, `signal`, `target_qty` for the current rebalance."""
    log_close = pl.col("close").log()
    with_momentum = bars_frame.with_columns(
        momentum_20d=(log_close - log_close.shift(20)).over("symbol"),
        last_close=pl.col("close").last().over("symbol"),
    )
    latest = (
        with_momentum.group_by("symbol", maintain_order=True)
        .agg(
            pl.col("momentum_20d").last().alias("signal"),
            pl.col("last_close").last().alias("last_close"),
        )
        .sort("signal", descending=True)
    )
    longs = latest.head(top_k).with_columns(
        target_notional=pl.lit(notional / top_k),
        target_qty=(pl.lit(notional / top_k) / pl.col("last_close")).round(0).cast(pl.Float64),
    )
    flats = latest.tail(len(latest) - top_k).with_columns(
        target_notional=pl.lit(0.0), target_qty=pl.lit(0.0)
    )
    return pl.concat([longs, flats], how="vertical").sort("signal", descending=True)


target = compute_target_basket(bars, TOP_K_LONG, TARGET_NOTIONAL_USD)
# 显示文字：目标篮子（按信号排名前 5）：
print("\nTarget basket (top 5 by signal):")
target.head(TOP_K_LONG)

# %% [markdown]
# 动量排名图明确展示每只股票为何入选或落选目标篮子，此时还不可能改变经纪商账户状态。

# %%
plot_target = target.sort("signal")
target_symbols = set(target.head(TOP_K_LONG)["symbol"].to_list())
bar_colors = [
    COLORS["positive"] if symbol in target_symbols else COLORS["neutral"]
    for symbol in plot_target["symbol"].to_list()
]
fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(
    plot_target["symbol"].to_list(),
    plot_target["signal"].to_list(),
    color=bar_colors,
)
ax.axvline(0, linestyle="--", color=COLORS["neutral"], linewidth=1)
# 显示文字：20 日对数收益率（小数）
# 显示文字：美国股票
ax.set(xlabel="20-day log return (decimal)", ylabel="US equity")
# 显示文字：20 日动量最强的股票组成目标篮子
# 显示文字：使用 IB 已收盘的日线；绿色表示计划持有的多头
add_message_title(
    ax,
    "The strongest 20-day momentum names form the target basket",
    subtitle="Completed IB daily bars; green identifies the planned long leg",
)
# 显示文字：水平条形图按信号排序展示资产池内各股票的 20 日对数收益率，零处标出虚线。用颜色区分：被选入目标篮子多头部分的股票用一种颜色，计划空仓的股票用另一种颜色。
show_with_alt(
    fig,
    "Horizontal bar chart of the 20-day log return for each name in the universe, sorted by "
    "signal, with a dashed line at zero. Colour marks membership: the names taken as the "
    "long leg of the target basket are drawn in one colour and the names left flat in another.",
)

# %% [markdown]
# 在发送任何订单前打印目标篮子前几行，可以核查希望达到的组合状态。在生产环境中应把同一张表记入日志并保存为调仓意图，随后即可与成交后的状态比较。

# %% [markdown]
# <a id="6-reconciliation-current-positions-versus-target"></a>
#
# ## 6. 对账：比较当前头寸与目标头寸
#
# 将实际交易循环与只发送信号、从不核对结果的流程区分开来的，是对账步骤。`current` 表来自经纪商，`target` 表来自模型；`delta` 表列出从当前状态走到目标状态所需的一篮子差额订单。


# %%
async def fetch_current_positions(active_broker: object, universe: list[str]) -> pl.DataFrame:
    # 中文说明
    # 返回按品种设键的当前经纪商头寸表，确保资产池中每只股票都有记录。
    """Return current broker positions as a frame keyed by symbol, with every universe name represented."""
    raw = await active_broker.get_positions_async()
    rows = []
    for sym in universe:
        pos = raw.get(sym)
        rows.append(
            {
                "symbol": sym,
                "current_qty": float(pos.quantity) if pos else 0.0,
                "entry_price": float(pos.entry_price) if pos else 0.0,
            }
        )
    return pl.DataFrame(rows)


current_positions = run_demo(fetch_current_positions(broker, UNIVERSE))

# %% [markdown]
# `reconcile` 连接当前头寸与目标头寸，并输出 `delta_qty` 列。该列给出各品种的订单指令，供后续篮子提交步骤使用。


# %%
def reconcile(current: pl.DataFrame, target_frame: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 连接当前与目标头寸，以 `delta_qty` 列输出每个品种的下单指令。
    """Join current and target positions, emit a `delta_qty` column as the order instruction per symbol."""
    joined = current.join(target_frame, on="symbol", how="full", coalesce=True).with_columns(
        pl.col("target_qty").fill_null(0.0),
        pl.col("current_qty").fill_null(0.0),
    )
    return joined.with_columns(
        delta_qty=pl.col("target_qty") - pl.col("current_qty"),
    ).filter(pl.col("delta_qty").abs() > 0)


orders_needed = reconcile(current_positions, target)
# 显示文字：对账：达到目标需要 `{len(orders_needed)}` 笔订单
print(f"\nReconciliation: {len(orders_needed)} orders needed to reach target")
print(orders_needed.select(["symbol", "current_qty", "target_qty", "delta_qty", "last_close"]))

# %% [markdown]
# 差额表提供审计依据。每行说明为什么需要一笔订单；没有出现在表中的股票差额已为零，隐含表示其头寸一致。生产运行会在提交前将该表保存为检查点，使调仓中途崩溃后也能从相同意图恢复。

# %% [markdown]
# <a id="6b-cache-reference-prices-for-safebroker"></a>
#
# ## 6b. 为 SafeBroker 缓存参考价格
#
# 如果资产没有近期缓存的价格快照，`SafeBroker.submit_order_async` 会拒绝订单。使用第 4 节提供信号的同一份 `reqHistoricalDataAsync` 数据，用各股票最近已完成的日线收盘价初始化缓存。选择前已经排除当前 UTC 日期，避免未收完的日线进入头寸规模计算。
#
# 持续运行的部署会用 `LiveEngine` 驱动的流式 `IBDataFeed` 替代这一初始化过程，让每次调仓前都有持续刷新的报价。对于本次单轮规划演示，已完成的收盘价提供了可复现的安全检查参考。

# %%
for row in latest_close.iter_rows(named=True):
    safe_broker.record_market_snapshot(
        row["symbol"], float(row["last_close"]), timestamp=row["timestamp"]
    )
# 显示文字：已为 SafeBroker 过期检查缓存 `{len(latest_close)}` 个来自 IB 的参考价格
print(f"Cached {len(latest_close)} IB-sourced reference prices for SafeBroker staleness guard")

# %% [markdown]
# <a id="7-basket-submission"></a>
#
# ## 7. 提交一篮子订单
#
# 通过 `asyncio.gather` 提交篮子可使 I/O 并行，同时保留每笔订单的处理语义。每条腿仍经过 `SafeBroker`，因此限额和紧急停机开关会对所有订单一致生效。


# %%
def dry_run_basket(basket: pl.DataFrame) -> list[dict]:
    # 中文说明
    # 将订单差额转化为可审计的下单意图，不调用经纪商。
    """Convert order deltas to auditable intents without broker calls."""
    return [
        {
            "symbol": row["symbol"],
            "side": "buy" if row["delta_qty"] > 0 else "sell",
            "quantity": abs(row["delta_qty"]),
            "delta_qty": row["delta_qty"],
            "order_id": None,
            "last_close": row["last_close"],
            "status": "dry_run",
        }
        for row in basket.to_dicts()
    ]


# %% [markdown]
# 每个提交的篮子成分都附上其收盘价，供风险检查参考；IB 收到的仍是市价单。


# %%
async def submit_one_basket_order(active_broker: SafeBroker, row: dict) -> dict:
    # 中文说明
    # 通过 `SafeBroker` 提交一个差额订单，并返回审计记录。
    """Submit one delta through `SafeBroker` and return its audit record."""
    qty = abs(row["delta_qty"])
    side = OrderSide.BUY if row["delta_qty"] > 0 else OrderSide.SELL
    record = {
        "symbol": row["symbol"],
        "side": side.value,
        "quantity": qty,
        "delta_qty": row["delta_qty"],
        "order_id": None,
        "last_close": row["last_close"],
    }
    try:
        order = await active_broker.submit_order_async(
            asset=row["symbol"],
            quantity=qty,
            side=side,
            order_type=OrderType.MARKET,
            limit_price=float(row["last_close"]),
            outsideRth=OUTSIDE_RTH,
        )
        record.update(status="submitted", order_id=getattr(order, "order_id", None))
    except Exception as exc:  # noqa: BLE001
        record["status"] = f"rejected: {exc}"
    return record


# %% [markdown]
# 是否提交篮子由显式开关控制：发布模式仅返回下单意图，明确授权的模拟账户运行才通过风控封装并发提交各条腿。


# %%
async def submit_basket(active_broker: SafeBroker, basket: pl.DataFrame) -> list[dict]:
    # 中文说明
    # 为所有非零调仓差额生成计划或提交订单。
    """Plan or submit every non-zero rebalance delta."""
    if not SUBMIT_PAPER_ORDERS:
        return dry_run_basket(basket)
    tasks = [submit_one_basket_order(active_broker, row) for row in basket.to_dicts()]
    return await asyncio.gather(*tasks)


# %%
submissions = run_demo(submit_basket(safe_broker, orders_needed))
submissions_frame = pl.DataFrame(submissions) if submissions else pl.DataFrame()
if not SUBMIT_PAPER_ORDERS:
    assert all(record["status"] == "dry_run" for record in submissions)
label = "submitted" if SUBMIT_PAPER_ORDERS else "planned"
# 显示文字：篮子 `{label}`：`{len(submissions_frame)}` 笔订单
print(f"\nBasket {label}: {len(submissions_frame)} orders")
if len(submissions_frame):
    print(submissions_frame)

# %% [markdown]
# 执行问题最早会在成交记录表中显现。如果某行的状态是 `rejected`，或者 `fill_price` 与 `last_close` 之间差距很大，操作员应在下一次调仓前调查。

# %% [markdown]
# <a id="8-wait-for-fills-and-reconcile-post-submission-state"></a>
#
# ## 8. 等待成交，并核对提交后的状态
#
# `submit_order_async` 在订单进入队列时就会返回，成交结果通过 IB 回调异步送达。短暂等待路由处理后再获取头寸，能看到已执行的篮子。此时如果仍有差额，可能存在未成交或被拒绝的订单，这正是操作员在下一轮调仓前需要看到的情况。


# %%
async def wait_for_basket_to_settle(
    active_broker: object, expected_symbols: list[str], timeout_s: float = 15.0
) -> dict:
    # 中文说明
    # 轮询经纪商头寸更新，直到所有预期品种均已反映，或达到超时上限。
    """Poll the broker for position updates until every expected symbol is reflected, or timeout."""
    deadline = asyncio.get_event_loop().time() + timeout_s
    while asyncio.get_event_loop().time() < deadline:
        if hasattr(active_broker, "_sync_positions"):
            await active_broker._sync_positions()
        positions = await active_broker.get_positions_async()
        present = {s for s, p in positions.items() if p.quantity != 0}
        missing = [s for s in expected_symbols if s not in present]
        if not missing:
            return positions
        await asyncio.sleep(1.0)
    return await active_broker.get_positions_async()


if SUBMIT_PAPER_ORDERS:
    expected_long = orders_needed.filter(pl.col("delta_qty") > 0)["symbol"].to_list()
    raw_post = run_demo(wait_for_basket_to_settle(broker, expected_long, timeout_s=15.0))
    post_positions = run_demo(fetch_current_positions(broker, UNIVERSE))
    post_delta = reconcile(post_positions, target)
    # 显示文字：提交后剩余差额：`{len(post_delta)}`
    print(f"\nPost-submission residual deltas: {len(post_delta)}")
    if len(post_delta):
        print(post_delta.select(["symbol", "current_qty", "target_qty", "delta_qty"]))
    else:
        # 显示文字：所有头寸均已与目标对平。
        print("All positions reconciled to target.")
else:
    raw_post = run_demo(broker.get_positions_async())
    post_positions = current_positions
    post_delta = orders_needed
    # 显示文字：跳过提交后对账：规划模式没有改变经纪商状态。
    print("\nPost-submission reconciliation skipped: planning mode made no broker mutations.")

# %% [markdown]
# **观察结果：** 提交后仍有差额不一定是程序缺陷。也可能是紧急停机或风险上限在篮子执行途中被触发，阻止了某条腿。两者的区分需要第 7 步的逐笔订单状态，因此要把两份结果并列打印。

# %% [markdown]
# <a id="9-execution-cost-and-expected-versus-realised-pl"></a>
#
# ## 9. 执行成本，以及预期损益和实际损益的差异
#
# 最后估算每条腿的执行成本，并相对于已部署名义金额进行汇总。在生产中，这一数字进入第 26 章的 MLOps 与治理监控：若 `fill_price` 和 `last_close` 之间持续偏离，可能是交易场所或路由假设已发生变化的最早信号。


# %%
def execution_summary(submissions: pl.DataFrame, raw_positions: dict) -> dict:
    # 中文说明
    # 将已提交订单与成交后的头寸交叉核对，并报告相对 last_close 的滑点。
    #
    # 对于新开的多头，成交后的 `entry_price` 是该品种的加权平均成交价。将其与提交时的 `last_close` 比较，以基点估算日内滑点。
    """Cross-reference submitted orders with post-fill positions and report slippage vs last_close.

    For a new long position, the post-fill `entry_price` is the weighted-average fill price for that
    symbol. We compare it to the `last_close` at submission time to estimate intraday slippage in bps.
    """
    if not len(submissions):
        return {"orders": 0, "notional": 0.0, "slippage_bps": 0.0, "buys": 0, "sells": 0}

    def fill_price_for(symbol: str) -> float | None:
        pos = raw_positions.get(symbol)
        return float(pos.entry_price) if pos and pos.quantity != 0 else None

    enriched = submissions.with_columns(
        fill_price=pl.col("symbol").map_elements(fill_price_for, return_dtype=pl.Float64),
    ).with_columns(
        slippage_bps=(
            (pl.col("fill_price") - pl.col("last_close")) / pl.col("last_close") * 10_000.0
        ).cast(pl.Float64),
        notional=(pl.col("fill_price") * pl.col("quantity")).cast(pl.Float64),
    )
    filled = enriched.filter(pl.col("fill_price").is_not_null())
    total_notional = float(filled["notional"].sum()) if len(filled) else 0.0
    vwap_slip = (
        float((filled["slippage_bps"] * filled["notional"]).sum() / total_notional)
        if total_notional
        else 0.0
    )
    return {
        "orders_submitted": len(submissions),
        "orders_filled": len(filled),
        "notional": total_notional,
        "slippage_bps_vwap": vwap_slip,
        "buys": int((submissions["side"] == "buy").sum()),
        "sells": int((submissions["side"] == "sell").sum()),
    }


# %%
if SUBMIT_PAPER_ORDERS:
    summary = execution_summary(submissions_frame, raw_post)
else:
    summary = {
        "orders_planned": len(submissions_frame),
        "broker_mutations": 0,
        "planned_notional": (
            float((submissions_frame["quantity"] * submissions_frame["last_close"]).sum())
            if len(submissions_frame)
            else 0.0
        ),
    }
# 显示文字：执行汇总：
print("\nExecution summary:")
for key, value in summary.items():
    if key in {"notional", "planned_notional"}:
        print(f"  {key:18s}: ${value:,.2f}")
    elif key == "slippage_bps_vwap":
        print(f"  {key:18s}: {value:+.2f} bps")
    else:
        print(f"  {key:18s}: {value}")

# %% [markdown]
# <a id="10-end-of-day-flatten-via-market-on-close"></a>
#
# ## 10. 通过收盘市价单在日终平仓
#
# 每日篮子策略若在开盘时建立头寸、下一次调仓才重新评估，除非显式平仓，否则会留下隔夜敞口。适合实现这种平仓的订单类型是收盘市价单（Market-On-Close，MOC）：IB 将其排入收盘集合竞价队列，以正式收盘价为目标。交易所截止时间、停牌和经纪商拒单仍可能令成交无法保证。
#
# 本单元只针对本次笔记本运行新开的头寸，提交方向相反的 MOC。账户既有持仓和订单不在本例可修改的范围内。若改成连续运行，是否执行这一步将取决于下一次调仓决定：若信号仍将该股票纳入多头则隔夜持有，否则用 MOC 平仓。操作员需采用当前经纪商和交易所的截止时间；过晚提交可能被拒绝。


# %% [markdown]
# `submit_eod_flatten` 为本轮新开的每个头寸发出一笔 MOC。该订单类型将每条腿路由到收盘集合竞价，订单方向与当前头寸相反。


# %%
async def submit_eod_flatten(
    active_broker: SafeBroker, symbols_with_qty: list[tuple[str, float]]
) -> list[dict]:
    # 中文说明
    # 对每个非零头寸提交一笔 MOC，经收盘集合竞价平仓。
    """Submit one MOC order per non-zero position to flatten via the closing auction."""

    async def one_flatten(symbol: str, qty: float) -> dict:
        side = OrderSide.SELL if qty > 0 else OrderSide.BUY
        try:
            order = await active_broker.submit_order_async(
                asset=symbol,
                quantity=abs(qty),
                side=side,
                order_type=OrderType.MOC,
            )
            return {
                "symbol": symbol,
                "side": side.value,
                "quantity": abs(qty),
                "order_id": getattr(order, "order_id", None),
                "status": "submitted",
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "symbol": symbol,
                "side": side.value,
                "quantity": abs(qty),
                "order_id": None,
                "status": f"rejected: {exc}",
            }

    tasks = [one_flatten(s, q) for s, q in symbols_with_qty]
    return await asyncio.gather(*tasks)


# %% [markdown]
# `confirm_orders_accepted` 在断开连接前等待 IB 确认每一笔 MOC。若缺少这一步，快速关闭流程可能早于接单确认，致使本地已排队的订单未进入收盘竞价队列。


# %%
async def confirm_orders_accepted(
    active_ib: object, expected_count: int, timeout_s: float = 5.0
) -> list[dict]:
    # 中文说明
    # 等待 IB 确认所有预期的未结订单（status != 'PendingSubmit'）。
    """Wait until IB acknowledges all expected open orders (status != 'PendingSubmit')."""
    deadline = asyncio.get_event_loop().time() + timeout_s
    while asyncio.get_event_loop().time() < deadline:
        trades = active_ib.openTrades()
        statuses = [t.orderStatus.status for t in trades]
        if len(trades) >= expected_count and all(s != "PendingSubmit" for s in statuses):
            break
        await asyncio.sleep(0.5)
    return [
        {
            "symbol": t.contract.symbol,
            "order_type": t.order.orderType,
            "tif": t.order.tif,
            "ib_status": t.orderStatus.status,
        }
        for t in active_ib.openTrades()
    ]


# %%
if SUBMIT_PAPER_ORDERS:
    opened_symbols = {
        row["symbol"]
        for row in submissions
        if row["status"] == "submitted" and row["delta_qty"] > 0
    }
    post_flatten_positions = run_demo(fetch_current_positions(broker, UNIVERSE))
    to_flatten = [
        (row["symbol"], row["current_qty"])
        for row in post_flatten_positions.iter_rows(named=True)
        if row["symbol"] in opened_symbols and row["current_qty"] != 0
    ]
    if to_flatten:
        flatten_records = run_demo(submit_eod_flatten(safe_broker, to_flatten))
        flatten_frame = pl.DataFrame(flatten_records)
        # 显示文字：日终平仓：已提交 `{len(flatten_frame)}` 笔 MOC 订单
        print(f"\nEnd-of-day flatten: submitted {len(flatten_frame)} MOC order(s)")
        print(flatten_frame)

        ack = run_demo(confirm_orders_accepted(broker.ib, expected_count=len(to_flatten)))
        # 显示文字：IB 确认结果（IB 处有 `{len(ack)}` 笔未结订单）：
        print(f"\nIB acknowledgement ({len(ack)} orders open at IB):")
        for row in ack:
            # 显示文字：`{row['symbol']}`：订单类型 orderType=`{row['order_type']}`，有效期 tif=`{row['tif']}`，状态 status=`{row['ib_status']}`
            print(
                f"  {row['symbol']}: orderType={row['order_type']} "
                f"tif={row['tif']} status={row['ib_status']}"
            )
    else:
        # 显示文字：日终平仓：本次运行未建立任何头寸。
        print("\nEnd-of-day flatten: this run opened no positions.")
else:
    # 显示文字：已跳过日终平仓：规划模式没有创建头寸或订单。
    print("\nEnd-of-day flatten skipped: planning mode created no positions or orders.")

# %% [markdown]
# **观察结果：** 使用 MOC，每条腿只需调用一次库函数即可提交日终平仓单。没有这种订单类型时，篮子策略要么在美国东部时间 16:00 之前提交市价单，要么承担隔夜敞口。MOC 平仓流程明确且可审计，订单仍须经交易所受理并由经纪商确认。
#
# **操作说明：** 在大多数模拟账户中，TWS 的 `Global Configuration → API → Settings → Auto-cancel API orders on disconnect` 默认*启用*。启用该设置时，笔记本一断开连接，IB 就会撤销这些 MOC 订单，导致日终平仓无法完成。操作员若明确启用了模拟账户下单，在依赖已排队的 DAY 订单前，必须核实这项账户级设置与平仓安排相符。

# %% [markdown]
# <a id="11-teardown"></a>
#
# ## 11. 断开连接并清理

# %%
run_demo(broker.disconnect())
# 显示文字：IB 模拟账户会话已于 `{datetime.now(UTC).isoformat(timespec='seconds')}` 关闭
print(f"\nIB paper session closed at {datetime.now(UTC).isoformat(timespec='seconds')}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **对账是调仓循环的核心。** 每日调仓要先比较当前头寸与目标头寸，再仅针对差额下单。差额表就是审计凭据。
# 2. **篮子订单的 I/O 由 `asyncio.gather` 并行处理，订单控制仍由 `SafeBroker` 负责。** 并行提交用于降低延迟，强制执行限额用于控制风险。将这两层分开，可避免一层覆盖另一层的控制。
# 3. **成交后须单独对账。** 用来*规划*篮子的同一套对账程序也用来*验证*篮子。剩余差额指出具体的故障情形。
# 4. **执行成本是监控信号，不是关键绩效指标（KPI）。** 启用模拟账户下单后，连续多次调仓中平均滑点的漂移就是第 26 章监控流程的输入。
# 5. **程序化平仓是调仓循环的一环，无须由操作员手工完成。** 每日开盘时建仓的篮子策略需要明确的平仓流程。`OrderType.MOC` 为每个新开头寸提交收盘集合竞价平仓单，订单须遵守交易所的受理规则和截止时间。规划模式不会产生需要平仓的敞口。
# 6. **实盘交易数据来自经纪商。** 本笔记本的预热 K 线和提交订单前的报价均来自 IB。研究阶段的数据加载器可能采用不同的数据截止日期、不同的存续证券池或不同的数据供应商。训练流程通过这类加载器读取数据，实盘执行流程则不使用它。第 25.6 节关于特征一致性的讨论同样适用：实盘与训练数据源不同时，信号会对模型从未在其上验证过的证券进行排名。
#
# **下一步：** 参阅 `10_safety_risk_demo`，了解 `SafeBroker` 对篮子中的每条腿实施的紧急停机和状态持久化机制。
