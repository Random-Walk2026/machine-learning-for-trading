# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="fx-pairs-deployment-loop"></a>
#
# # 外汇货币对部署循环
#
# **第 25 章：实盘交易系统**
# **对应小节**：25.6（通过流水线验证确保技术一致性）。
#
# **Docker 镜像**：`ml4t`（主机的 7497 端口须运行已开通外汇权限的 IB TWS/Gateway）。
#
# 本笔记本演示外汇策略的部署循环。*第 12 章*的外汇案例用 20 个主要与交叉货币对训练日度横截面模型（从 `AUD_JPY` 到 `USD_JPY`）。这里通过盈透证券（IB）模拟账户重现该策略的部署周期。IB 同时提供实时数据通道（通过 `reqHistoricalDataAsync` 从 IDEALPRO 获取外汇日线）和执行通道（在 IDEALPRO 上提交现货外汇订单）。整个循环分六步：
#
# 1. **连接** TWS 或 IB Gateway 模拟账户会话。
# 2. **训练**岭回归：在包含 20 个货币对的历史日度面板上，用本笔记本内定义的一小组特征（收益、动量、波动率）拟合模型。
# 3. **保存**部署文件到配置指定的独立输出目录。
# 4. **预测**最新横截面：从 IB 拉取外汇日线，给全部 20 个货币对评分。
# 5. **规划**预测排名前 K 的多头篮子，使用已在 IB 完成确认的 IDEALPRO 外汇合约；只有显式启用才会向模拟账户提交。
# 6. **记录**此次运行，将 JSON 文件保存供监控与审计。
#
# **为什么只用一个场所？** 外汇是少数能让同一家经纪商同时提供数据与执行的资产类别之一。IB 的 IDEALPRO 在外汇交易周内提供连续的银行间报价，模拟账户通过相同的数据和订单流程接入（当然，模拟成交不会影响真实市场）。笔记本 NB09 的加密资产部署循环则必须将数据（OKX）与执行（Alpaca 模拟账户）分开，因为该例中没有一家面向散户的场所同时提供两者。
#
# **本例的定位。** 本笔记本演练的是部署工程，不提供投资建议。IB 模拟交易会用实际账户凭证连接真实的经纪商会话，但不动用真实资金。示例用于教授部署循环的运行机制，不代表建议以实资交易此策略。
#
# **交叉参考**
# - 第 12 章：外汇货币对案例（模型训练与登记）。
# - 第 7 章：日度外汇的前瞻收益标签。
# - 第 25.2 节：接入盈透证券。
# - 第 25.6 节：验证不同场所之间的流水线。
# - 第 26 章：多次运行的模型服务与监控。
#
# **学习目标**
# - 为外汇货币对策略完成实际的再训练和部署周期，全部组件均为真实实现。
# - 让一家经纪商（IB 模拟账户）的会话同时提供数据和执行，理解相对于 NB09 这种对称结构简化了什么。
# - 识别外汇部署特有的执行问题，例如合约确认及 IDEALPRO 的最低数量要求。
#
# **预备条件**
# - **本机运行 TWS 或 IB Gateway**，已启用 API 访问并登入模拟账户。默认端口为 7497（TWS）或 4002（Gateway）。
# - 在 `ML4T_DATA_PATH/fx_pairs` 下备有历史外汇面板，通过 `data.load_fx_pairs` 加载。
# - 在 `case_studies/fx_pairs/labels/fwd_ret_1d.parquet` 备有包含前瞻收益标签的 parquet 文件。

# %%
# 中文说明
# 外汇货币对部署循环：在 IB 上训练、预测、进行模拟交易并持久化结果。
"""FX Pairs Deployment Loop: train, predict, paper-trade, persist on IB."""

import asyncio
import hashlib
import json
import logging
import pickle
import warnings
from datetime import UTC, datetime, timedelta

import matplotlib.pyplot as plt
import polars as pl
from async_utils import run_async
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from data import load_fx_pairs
from utils.config import CASE_STUDIES_DIR
from utils.paths import display_path, get_chapter_dir, get_output_dir
from utils.style import COLORS, add_message_title, show_with_alt

try:
    from ib_async import Forex
except ImportError as exc:
    raise RuntimeError(
        "ib_async is required for the IB data and execution planes. "
        "Install with: uv pip install ib_async"
    ) from exc

from ml4t.backtest import OrderSide
from ml4t.live.brokers.ib import IBBroker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("fx_pairs_deployment")
logging.getLogger("ml4t").setLevel(logging.WARNING)
# ib_async 通过 `Wrapper.error` 以 INFO 级别记录 IB 的 2100-2199 状态代码（例如“Market data farm connection is OK”，行情服务器连接正常）；因此 basicConfig(INFO) 会在连接单元写入十四条此类消息。订单校验警告和所有错误仍以 WARNING 或更高级别显示。
logging.getLogger("ib_async").setLevel(logging.WARNING)
logging.getLogger("ml4t.live.brokers.ib").setLevel(logging.WARNING)


def run_demo(awaitable):
    # 中文说明
    # 运行异步演示，仅过滤 nest_asyncio 在 Python 3.14 下的弃用警告。
    """Run an async demo while suppressing only nest_asyncio's Python 3.14 deprecation."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"nest_asyncio")
        return run_async(awaitable)


# %% tags=["parameters"]
TRAIN_END_DATE = "2024-12-31"
RIDGE_ALPHA = 1.0
TOP_K = 5  # 做多预测收益排名前 K 的货币对
BASE_QTY_PER_LEG = 20_000.0  # 每条腿的基础货币单位数；IDEALPRO 对主要货币对接受 1k 为步长
IB_HOST = "127.0.0.1"
IB_PORT = 7497  # TWS 模拟账户 = 7497，Gateway 模拟账户 = 4002
IB_CLIENT_ID = 11
IB_HISTORICAL_DURATION = "60 D"
IB_CONNECT_TIMEOUT_S = 30.0  # 防止网关接受套接字连接却始终不完成同步时永久阻塞
SUBMIT_PAPER_ORDERS = False  # 仅显式启用时提交；发布结果采用空运行

# %% [markdown]
# <a id="1-setup-and-ib-connection"></a>
#
# ## 1. 设置与连接 IB
#
# 同一个 TWS/Gateway 会话支持数据与执行。如果连接不到会话，笔记本将明确报错，而不是悄然降级。隐藏故障的部署演示无法教会读者如何真正运行系统。

# %%
CHAPTER_DIR = get_chapter_dir(25)
ARTIFACTS_DIR = get_output_dir(25, "fx_deployment")
RUNS_DIR = ARTIFACTS_DIR / "runs"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)

CASE_STUDY_UNIVERSE = [
    "AUD_JPY",
    "AUD_NZD",
    "AUD_USD",
    "CAD_JPY",
    "CHF_JPY",
    "EUR_AUD",
    "EUR_CAD",
    "EUR_CHF",
    "EUR_GBP",
    "EUR_JPY",
    "EUR_USD",
    "GBP_AUD",
    "GBP_CHF",
    "GBP_JPY",
    "GBP_USD",
    "NZD_JPY",
    "NZD_USD",
    "USD_CAD",
    "USD_CHF",
    "USD_JPY",
]

# IB 外汇品种代码去掉下划线（EUR_USD 在 IDEALPRO 中写作 EURUSD）。
IB_SYMBOL = {sym: sym.replace("_", "") for sym in CASE_STUDY_UNIVERSE}


# %% [markdown]
# 实时特征结构与下方训练的精简日度模型一致。


# %%
FEATURE_COLS = [
    "ret_1d",
    "ret_5d",
    "ret_21d",
    "vol_5d",
    "vol_21d",
    "vol_ratio",
    "rsi_14",
    "dist_ma_21d",
]


# %% [markdown]
# 启动摘要明确显示服务、数据、执行、输出文件及改变账户状态的范围。


# %%
print("=" * 70)
print("FX PAIRS DEPLOYMENT LOOP")
print("=" * 70)
# 显示文字：策略资产池：`{len(CASE_STUDY_UNIVERSE)}` 个货币对（沿用案例中带下划线的代码）
print(f"Strategy universe: {len(CASE_STUDY_UNIVERSE)} pairs (case-study underscored)")
# 显示文字：单一场所：盈透证券模拟账户（`{IB_HOST}`:`{IB_PORT}`）
print(f"  Single venue:    Interactive Brokers paper ({IB_HOST}:{IB_PORT})")
# 显示文字：数据通道：reqHistoricalDataAsync，MIDPOINT 日线
print("  Data plane:      reqHistoricalDataAsync, daily MIDPOINT bars")
# 显示文字：执行通道：IDEALPRO 现货外汇
print("  Execution plane: Forex spot on IDEALPRO")
# 显示文字：输出文件目录：`{display_path(ARTIFACTS_DIR)}`
print(f"Artifacts dir:     {display_path(ARTIFACTS_DIR)}")
# 显示文字：是否提交订单：`{('ENABLED' if SUBMIT_PAPER_ORDERS else 'DISABLED (dry-run)')}`
print(f"Order submission:  {'ENABLED' if SUBMIT_PAPER_ORDERS else 'DISABLED (dry-run)'}")

# %%
# 显示文字：正在连接 IB 模拟账户会话……
print("\nConnecting to IB paper session ...")


# %% [markdown]
# 如果服务不可达，或会话中的受管账户并非全部为 IB 模拟账户，连接检查就会拒绝该连接。连接调用设有超时限制，因为网关可能接受套接字连接，却始终不响应持仓和订单的同步请求。若不设时限，笔记本就会一直等待，既不报错，也不显示排查清单。`12_ib_basket_rebalance_demo` 也以同样的方式设置连接超时。


# %%
async def open_ib() -> IBBroker:
    broker = IBBroker(host=IB_HOST, port=IB_PORT, client_id=IB_CLIENT_ID)
    try:
        await asyncio.wait_for(broker.connect(), timeout=IB_CONNECT_TIMEOUT_S)
    except Exception as exc:
        msg = (
            f"Could not connect to IB at {IB_HOST}:{IB_PORT} "
            f"within {IB_CONNECT_TIMEOUT_S:.0f}s: {exc}\n"
            "Checklist:\n"
            "  1. Start TWS or IB Gateway and log into a paper account.\n"
            "  2. Configure → API → Settings: enable ActiveX/Socket Clients.\n"
            f"     Socket port must be {IB_PORT} (TWS paper=7497, Gateway paper=4002).\n"
            "  3. Allow 127.0.0.1 in Trusted IPs.\n"
            "  4. Re-run this notebook once TWS is reachable."
        )
        raise RuntimeError(msg) from exc
    accounts = [str(account) for account in broker.ib.managedAccounts()]
    if not accounts or any(not account.upper().startswith("DU") for account in accounts):
        await broker.disconnect()
        raise RuntimeError(
            "Refusing non-paper IB session: every managed account must start with 'DU'"
        )
    # 显示文字：已连接并验证 IB 模拟账户会话（`{len(accounts)}` 个受管账户）。
    print(f"Connected to a verified IB paper session ({len(accounts)} managed account(s)).")
    return broker


# %%
broker = run_demo(open_ib())

# %% [markdown]
# <a id="qualify-forex-contracts"></a>
#
# ### 确认外汇合约
#
# 要获取报价或交易，必须先在 IB 的合约目录中解析每个货币对。本例一次性确认全部 20 个案例货币对，并在经纪商对象上缓存经过确认的 Forex 合约，便于后续 `submit_order_async` 调用找到它们。


# %%
async def qualify_forex_contracts():
    # 中文说明
    # 为本案例的货币对解析并缓存 `Forex(symbol)` 合约。
    #
    # `IBBroker._contracts` 是经纪商在 `submit_order_async` 中查阅的缓存。在此预先填入，能让提交路径使用已经确认的 Forex 合约（IDEALPRO），而不误用默认的 `Stock(symbol, "SMART", "USD")`。
    """Resolve and cache `Forex(symbol)` contracts for the case-study pairs.

    `IBBroker._contracts` is the cache the broker consults from
    `submit_order_async`; populating it here means the submit path uses
    the qualified Forex contract (IDEALPRO) rather than the default
    `Stock(symbol, "SMART", "USD")`.
    """
    pairs_to_qualify = [Forex(IB_SYMBOL[sym]) for sym in CASE_STUDY_UNIVERSE]
    qualified = await broker.ib.qualifyContractsAsync(*pairs_to_qualify)
    qualified_by_local = {q.localSymbol.replace(".", ""): q for q in qualified if q.conId}
    out = {}
    missing = []
    for sym in CASE_STUDY_UNIVERSE:
        ib_sym = IB_SYMBOL[sym]
        if ib_sym in qualified_by_local:
            contract = qualified_by_local[ib_sym]
            out[sym] = contract
            broker._contracts[ib_sym] = contract
        else:
            missing.append(sym)
    return out, missing


qualified_contracts, missing_contracts = run_demo(qualify_forex_contracts())
# 显示文字：已在 IDEALPRO 确认 `{len(qualified_contracts)}`/`{len(CASE_STUDY_UNIVERSE)}` 个外汇合约。
print(
    f"\nQualified {len(qualified_contracts)}/{len(CASE_STUDY_UNIVERSE)} Forex contracts "
    f"on IDEALPRO."
)
if missing_contracts:
    print(f"  Missing: {', '.join(missing_contracts)}")

# %% [markdown]
# 上方合约确认表是本轮运行实际覆盖范围的最终依据。未找到的合约会清楚显示，也不会进入实时横截面。显式检查能避免把经纪商覆盖全部合约当作隐含前提。

# %% [markdown]
# <a id="2-build-training-panel"></a>
#
# ## 2. 构建训练面板
#
# 训练数据取自 `load_fx_pairs` 的历史日线。将特征与前瞻收益标签连接，得到拟合岭回归所用的面板。

# %%
print("\n" + "=" * 70)
print("STEP 2: BUILD TRAINING PANEL")
print("=" * 70)

prices = (
    load_fx_pairs()
    .select(["symbol", "timestamp", "open", "high", "low", "close", "volume"])
    .sort(["symbol", "timestamp"])
)
# load_fx_pairs 返回日内 K 线；取每个时段最后一根 K 线，将数据聚合为每个 (symbol, date) 一行。
prices = (
    prices.with_columns(pl.col("timestamp").dt.date().alias("_session_date"))
    .group_by(["symbol", "_session_date"], maintain_order=True)
    .agg(
        [
            pl.col("open").first(),
            pl.col("high").max(),
            pl.col("low").min(),
            pl.col("close").last(),
            pl.col("volume").sum(),
        ]
    )
    .rename({"_session_date": "timestamp"})
    .sort(["symbol", "timestamp"])
)
# 显示文字：已加载的日度价格：`{prices.shape}`
print(f"Loaded daily prices: {prices.shape}")

# %% [markdown]
# <a id="feature-schema"></a>
#
# ### 特征结构
#
# 部署循环使用的八项特征由日度 OHLCV 数据计算得出。窗口长度以交易日为单位。训练面板（步骤 2）和实时特征横截面（步骤 4）都使用这套特征。


# %%
def daily_rsi_expression(window: int = 14) -> pl.Expr:
    # 中文说明
    # 返回各品种在规定取值范围内的滚动 RSI 表达式。
    """Return the bounded rolling RSI expression for each symbol."""
    change = pl.col("close") - pl.col("close").shift(1).over("symbol")
    avg_gain = change.clip(lower_bound=0).rolling_mean(window_size=window).over("symbol")
    avg_loss = (-change).clip(lower_bound=0).rolling_mean(window_size=window).over("symbol")
    return (100 * avg_gain / (avg_gain + avg_loss).clip(lower_bound=1e-10)).alias("rsi_14")


# %% [markdown]
# 先计算收益，因为后续的波动率以及短期与长期波动率之比都依赖收益。


# %%
def compute_features_daily(panel: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 在日度面板上计算部署循环所需的八项特征。
    """Compute the eight-feature deployment-loop schema on a daily panel."""
    returns = [
        ((pl.col("close") / pl.col("close").shift(h).over("symbol")) - 1).alias(f"ret_{h}d")
        for h in (1, 5, 21)
    ]
    volatility = [
        pl.col("ret_1d").rolling_std(window_size=h).over("symbol").alias(f"vol_{h}d")
        for h in (5, 21)
    ]
    distance = (
        (pl.col("close") / pl.col("close").rolling_mean(window_size=21).over("symbol")) - 1
    ).alias("dist_ma_21d")
    return (
        panel.sort(["symbol", "timestamp"])
        .with_columns(returns)
        .with_columns(volatility + [daily_rsi_expression(), distance])
        .with_columns(
            (pl.col("vol_5d") / pl.col("vol_21d").clip(lower_bound=1e-8)).alias("vol_ratio")
        )
    )


# %%
panel = compute_features_daily(prices)
# 显示文字：已计算的特征：`{panel.shape}`
print(f"Features computed: {panel.shape}")

# %% [markdown]
# <a id="join-forward-return-labels"></a>
#
# ### 连接前瞻收益标签
#
# 将八项特征的面板与 fx_pairs 案例的 1 日前瞻收益标签 parquet 文件连接，得到监督训练面板。

# %%
labels_path = CASE_STUDIES_DIR / "fx_pairs" / "labels" / "fwd_ret_1d.parquet"
labels = pl.read_parquet(labels_path)
# 显示文字：已加载标签：`{labels.shape}`；列：`{labels.columns}`
print(f"Labels loaded: {labels.shape}, cols: {labels.columns}")

labels = labels.with_columns(pl.col("timestamp").cast(pl.Date))
train_panel = panel.with_columns(
    pl.col("timestamp").shift(-1).over("symbol").alias("_label_end")
).join(
    labels.select(["symbol", "timestamp", "fwd_ret_1d"]),
    on=["symbol", "timestamp"],
    how="inner",
)
# 显示文字：连接标签后：`{train_panel.shape}`
print(f"After label join: {train_panel.shape}")

# %% [markdown]
# <a id="3-train-and-persist"></a>
#
# ## 3. 训练并持久化
#
# 在这八项特征上拟合岭回归，为每个货币对生成日度预期收益预测。

# %%
TRAIN_CUTOFF_EXCLUSIVE = datetime.fromisoformat(TRAIN_END_DATE).date() + timedelta(days=1)
train_full = train_panel.filter(pl.col("_label_end") < TRAIN_CUTOFF_EXCLUSIVE).drop_nulls(
    subset=FEATURE_COLS + ["fwd_ret_1d"]
)
# 显示文字：1D 标签终点早于 `{TRAIN_CUTOFF_EXCLUSIVE}` 的训练行数：`{train_full.shape[0]:,}`
print(
    f"\nTraining rows with 1D label endpoints before "
    f"{TRAIN_CUTOFF_EXCLUSIVE}: {train_full.shape[0]:,}"
)

X_train = train_full.select(FEATURE_COLS).to_numpy()
y_train = train_full["fwd_ret_1d"].to_numpy()

scaler = StandardScaler().fit(X_train)
X_train_scaled = scaler.transform(X_train)

model = Ridge(alpha=RIDGE_ALPHA).fit(X_train_scaled, y_train)
# 显示文字：岭回归拟合：alpha=`{RIDGE_ALPHA}`，n=`{len(y_train):,}`
print(f"Ridge fit: alpha={RIDGE_ALPHA}, n={len(y_train):,}")

# %% [markdown]
# 将模型、标准化器、特征结构和训练元数据保存到独立输出目录。把特征结构和二进制文件放在一起，使推断路径可以在评分前验证输入。

# %%
model_path = ARTIFACTS_DIR / "model.pkl"
scaler_path = ARTIFACTS_DIR / "scaler.pkl"
features_path = ARTIFACTS_DIR / "feature_columns.json"
metadata_path = ARTIFACTS_DIR / "training_metadata.json"

with open(model_path, "wb") as f:
    pickle.dump(model, f)
with open(scaler_path, "wb") as f:
    pickle.dump(scaler, f)
with open(features_path, "w") as f:
    json.dump(FEATURE_COLS, f, indent=2)
metadata = {
    "case_study": "fx_pairs",
    "label": "fwd_ret_1d",
    "task": "regression",
    "train_end_date": TRAIN_END_DATE,
    "train_rows": int(train_full.shape[0]),
    "num_features": len(FEATURE_COLS),
    "ridge_alpha": RIDGE_ALPHA,
    "trained_at_utc": datetime.now(UTC).isoformat(),
    "training_data_source": "load_fx_pairs (canonical FX panel)",
    "inference_data_source": "IB reqHistoricalDataAsync (IDEALPRO daily MIDPOINT)",
}
with open(metadata_path, "w") as f:
    json.dump(metadata, f, indent=2)
# 显示文字：已将部署文件保存至 `{display_path(ARTIFACTS_DIR)}`
print(f"Persisted artefacts to {display_path(ARTIFACTS_DIR)}")

# %% [markdown]
# <a id="4-live-cross-section-from-ib"></a>
#
# ## 4. 从 IB 获取实时横截面
#
# 通过 IB 的 `reqHistoricalDataAsync` 为每个货币对获取近期日线，合并成面板，计算八项特征，并为每个品种选出最新的一行有效特征。

# %%
print("\n" + "=" * 70)
print("STEP 4: LIVE CROSS-SECTION FROM IB")
print("=" * 70)
IB_BAR_AUDIT: list[dict] = []


# %% [markdown]
# 在解析前先对 IB 原始 K 线计算哈希及计数，使实时记录的输入边界可复核。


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
# 每个货币对的解析器保留品种身份，将一根原始 IB K 线转换为一行标准数据。


# %%
async def fetch_one_pair(sym, contract):
    bars = await broker.ib.reqHistoricalDataAsync(
        contract,
        endDateTime="",
        durationStr=IB_HISTORICAL_DURATION,
        barSizeSetting="1 day",
        whatToShow="MIDPOINT",
        # 外汇不按股票的常规交易时段（RTH）来划界。IB 外汇使用 useRTH=True 时，则会限制在经纪商定义的交易时间窗口内，跳过周末休市与维护暂停期。
        useRTH=True,
        formatDate=1,
        # timeout=0 disables ib_async's internal asyncio.wait_for, which
        # 在 Python 3.14 的 nest_asyncio 环境中会抛出“Timeout should be used inside a task”（超时应在任务内部使用）；IB 仍保留其自身的网络超时。
        timeout=0,
    )
    audit = audit_ib_bars(sym, bars)
    if not bars:
        audit["parsed_rows"] = 0
        IB_BAR_AUDIT.append(audit)
        return pl.DataFrame()
    rows = [
        {
            "symbol": sym,
            "timestamp": (b.date.date() if hasattr(b.date, "date") else b.date),
            "open": float(b.open),
            "high": float(b.high),
            "low": float(b.low),
            "close": float(b.close),
            "volume": float(b.volume or 0),
        }
        for b in bars
    ]
    audit["parsed_rows"] = len(rows)
    IB_BAR_AUDIT.append(audit)
    return pl.DataFrame(rows)


# %% [markdown]
# 通过 `asyncio.gather` 在案例资产池中并行请求，并收集各货币对的获取错误，使这些错误能写入运行记录。


# %%
async def fetch_all_pairs():
    # 中文说明
    # 并行为本案例资产池中的所有货币对提取日线。
    """Fetch daily bars for the whole case-study universe in parallel."""
    syms_with_contracts = [
        (sym, qualified_contracts[sym]) for sym in CASE_STUDY_UNIVERSE if sym in qualified_contracts
    ]
    missing_now = [sym for sym in CASE_STUDY_UNIVERSE if sym not in qualified_contracts]

    async def safe_fetch(sym, contract):
        try:
            df = await fetch_one_pair(sym, contract)
            return sym, df, None
        except Exception as exc:
            return sym, None, repr(exc)[:160]

    fetched = await asyncio.gather(*[safe_fetch(s, c) for s, c in syms_with_contracts])
    out_frames = []
    errors = [(sym, "no qualified contract") for sym in missing_now]
    for sym, df, err in fetched:
        if err is not None:
            errors.append((sym, err))
        elif df is None or len(df) == 0:
            errors.append((sym, "empty bars"))
        else:
            out_frames.append(df)
    if not out_frames:
        return pl.DataFrame(), errors
    return pl.concat(out_frames).sort(["symbol", "timestamp"]), errors


# %%
live_prices, fetch_errors = run_demo(fetch_all_pairs())

if fetch_errors:
    # 显示文字：数据获取失败：`{len(CASE_STUDY_UNIVERSE)}` 个货币对中有 `{len(fetch_errors)}` 个
    print(f"Fetch errors: {len(fetch_errors)} of {len(CASE_STUDY_UNIVERSE)} pairs")
    for sym, e in fetch_errors[:8]:
        print(f"  {sym}: {e}")

if len(live_prices) == 0:
    raise RuntimeError(
        "IB returned no bars for any pair, so the cross-section cannot be built. "
        f"Check TWS market-data permissions. First 3 errors: {fetch_errors[:3]}"
    )


# %% [markdown]
# 在排除可能尚未完整的当日日线之前，必须先确认解析前后记录计数相符。


# %%
ib_audit_frame = pl.DataFrame(IB_BAR_AUDIT)
if len(ib_audit_frame) == 0:
    raise RuntimeError("No IB bar payload reached the parser audit")
assert (ib_audit_frame["raw_rows"] == ib_audit_frame["parsed_rows"]).all()
assert ib_audit_frame["duplicate_dates"].sum() == 0


# %% [markdown]
# 标有今天日期的日线可能仍在形成，因此只保留严格早于当前 UTC 日期的交易时段。这样决策边界偏保守，而且在一天中任何时刻重跑都会一致。

# %%
live_prices = live_prices.filter(pl.col("timestamp") < datetime.now(UTC).date())
if len(live_prices) == 0:
    raise RuntimeError("IB returned no completed daily bars before the current UTC date")

completed_counts = live_prices.group_by("symbol").len().rename({"len": "completed_rows"})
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

n_pairs = live_prices["symbol"].n_unique()
# 显示文字：实时 K 线数据形状：`{live_prices.shape}`，覆盖 `{n_pairs}` 个货币对
print(f"Live bars: {live_prices.shape} across {n_pairs} pairs")

# %% [markdown]
# 在实时面板上计算这八项特征，为每个品种选出最新的有效行，将该行作为模型推断输入。

# %%
live_panel = compute_features_daily(live_prices)
latest_features = (
    live_panel.filter(pl.all_horizontal([pl.col(c).is_not_null() for c in FEATURE_COLS]))
    .group_by("symbol")
    .agg(pl.all().last())
    .sort("symbol")
)
# 显示文字：最新有效特征行：`{len(CASE_STUDY_UNIVERSE)}` 个货币对中有 `{latest_features.shape[0]}` 个
print(f"Latest valid feature rows: {latest_features.shape[0]} of {len(CASE_STUDY_UNIVERSE)} pairs")

# %% [markdown]
# <a id="5-predict-and-rank"></a>
#
# ## 5. 预测与排名
#
# 对最新横截面评分，按照预测收益排序，选择前 K 个货币对做多。演示只做多排名靠前的货币对；生产版本还可以做空排名最后的 K 个（IB 外汇支持做空），但本例保留单一多头篮子，以突出部署机制。
#
# 先筛选预测收益为正的货币对，再取前 K 名。如果横截面长期处于避险环境，全部预测可能均为负；如果省略正值筛选，排在前 K 名的也可能全是模型预计会亏损的头寸。

# %%
print("\n" + "=" * 70)
print("STEP 5: PREDICT AND RANK")
print("=" * 70)

X_live = latest_features.select(FEATURE_COLS).to_numpy()
X_live_scaled = scaler.transform(X_live)
y_pred = model.predict(X_live_scaled)

predictions = (
    latest_features.select(["symbol", "timestamp", "close"])
    .with_columns(pl.Series("pred_ret_1d", y_pred))
    .sort("pred_ret_1d", descending=True)
)

top_k = predictions.filter(pl.col("pred_ret_1d") > 0).head(TOP_K)
# 显示文字：预测收益排名前 `{TOP_K}` 的货币对（多头篮子）：
print(f"\nTop-{TOP_K} predicted-return pairs (long basket):")
print(top_k)
# 显示文字：完整横截面：
print("\nFull cross-section:")
print(predictions)

# %% [markdown]
# 预测排名图使决策边界清晰可见。零以上的柱有资格进入多头篮子，预测为负的货币对则保持空仓。

# %%
plot_predictions = predictions.sort("pred_ret_1d")
colors = [
    COLORS["positive"] if value > 0 else COLORS["neutral"]
    for value in plot_predictions["pred_ret_1d"].to_list()
]
fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(
    plot_predictions["symbol"].to_list(),
    plot_predictions["pred_ret_1d"].to_list(),
    color=colors,
)
ax.axvline(0, linestyle="--", color=COLORS["neutral"], linewidth=1)
# 显示文字：预测 1 日收益率（小数）
# 显示文字：外汇货币对
ax.set(xlabel="Predicted 1-day return (decimal)", ylabel="FX pair")
# 显示文字：只有外汇预测收益为正的货币对才有资格进入多头篮子
# 显示文字：使用已完成的 IB 日线；绿色标示可选多头头寸
add_message_title(
    ax,
    "Only positive FX forecasts qualify for the long basket",
    subtitle="Completed IB daily bars; green identifies eligible long positions",
)
# 显示文字：水平条形图按预测值排序，展示实时横截面中每个货币对的一日预测收益，零处标出虚线。颜色区分正负：零线右侧的货币对有资格做多，多头篮子从该侧选择。
show_with_alt(
    fig,
    "Horizontal bar chart of the predicted one-day return for each FX pair in the live "
    "cross-section, sorted by forecast, with a dashed line at zero. Colour marks the sign: "
    "bars to the right of zero are the pairs eligible for the long basket, and the basket "
    "is taken from that side.",
)

# %% [markdown]
# <a id="6-plan-ib-paper-orders"></a>
#
# ## 6. 规划 IB 模拟账户订单
#
# 针对已经确认的外汇合约构建多头篮子。发布运行只记录演练意图，明确启用后才会向 IB 模拟账户发送市价单。各条腿固定为 `BASE_QTY_PER_LEG` 单位基础货币，并取整至 1k 的步长。如果篮子按美元名义金额配置，就要为每个货币对显式换算交叉汇率（例如 EUR/USD 以美元报价，EUR/JPY 却以日元报价）。演示采用固定基础货币数量来避免复杂的换算。

# %%
print("\n" + "=" * 70)
print("STEP 6: PAPER EXECUTION (IB)")
print("=" * 70)


def round_to_step(qty: float, step: float = 1000.0) -> float:
    return float(int(qty // step) * step)


# %% [markdown]
# 前 K 名的每一行均以固定的基础货币数量传入 `IBBroker.submit_order_async`。记录中保留已解析的 IB 品种符号、参考价、提交状态及可能的错误，方便直接解读运行 JSON。


# %%
async def submit_fx_intent(row: dict) -> dict:
    # 中文说明
    # 规划或提交一个外汇多头订单意图，并返回审计记录。
    """Plan or submit one long FX intent and return an audit record."""
    symbol = row["symbol"]
    ib_symbol = IB_SYMBOL[symbol]
    record = {
        "symbol": symbol,
        "ib_symbol": ib_symbol,
        "pred_ret_1d": row["pred_ret_1d"],
        "ref_price": row["close"],
    }
    qty = round_to_step(BASE_QTY_PER_LEG, step=1000.0)
    if qty <= 0:
        return record | {"status": "qty_too_small"}
    if not SUBMIT_PAPER_ORDERS:
        return record | {"status": "dry_run", "qty": qty}
    try:
        order = await broker.submit_order_async(
            asset=ib_symbol,
            quantity=qty,
            side=OrderSide.BUY,
        )
        order_id = getattr(order, "id", None)
        return record | {
            "status": "submitted",
            "qty": qty,
            "order_id": order_id if order_id is not None else str(order),
        }
    except Exception as exc:
        logger.warning("IB submit failed for %s (%s): %s", symbol, ib_symbol, exc)
        return record | {"status": "submit_failed", "error": repr(exc)[:200]}


# %% [markdown]
# 无论只做规划还是执行经授权的模拟账户提交，篮子处理器都保持确定的品种顺序。


# %%
async def submit_basket(intents: list[dict]) -> list[dict]:
    # 中文说明
    # 按排名顺序处理选定的外汇订单意图。
    """Process the selected FX intents in rank order."""
    return [await submit_fx_intent(row) for row in intents]


# %%
exec_results = run_demo(submit_basket(top_k.to_dicts()))
if not SUBMIT_PAPER_ORDERS:
    assert all(record["status"] == "dry_run" for record in exec_results)

status_counts = {}
for r in exec_results:
    status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1

# 显示文字：执行汇总：
print("\nExecution summary:")
for status, n in sorted(status_counts.items()):
    print(f"  {status:<22} {n}")

# 显示文字：逐品种明细：
print("\nPer-symbol detail:")
for r in exec_results:
    extras = []
    if "qty" in r:
        extras.append(f"qty={r['qty']:.0f}")
    if "order_id" in r:
        extras.append(f"order={str(r['order_id'])[:24]}")
    if "error" in r:
        extras.append(r["error"][:60])
    extra = " ".join(extras)
    print(f"  {r['symbol']:<8} pred={r['pred_ret_1d']:+.5f} → {r['status']:<16} {extra}")

# %% [markdown]
# <a id="7-persist-run-json"></a>
#
# ## 7. 保存本次运行的 JSON
#
# 每个循环保存一份审计记录。文件写入配置指定的独立输出目录，因此可以持续累积运行记录，不会使工作树混入生成文件。

# %%
print("\n" + "=" * 70)
print("STEP 7: PERSIST RUN")
print("=" * 70)

run_ts = datetime.now(UTC)
run = {
    "run_ts_utc": run_ts.isoformat(),
    "case_study": "fx_pairs",
    "model_metadata": metadata,
    "ib_session": {
        "host": IB_HOST,
        "port": IB_PORT,
        "client_id": IB_CLIENT_ID,
        "qualified_contracts": list(qualified_contracts.keys()),
        "missing_contracts": missing_contracts,
        "fetch_errors": [{"symbol": s, "error": e} for s, e in fetch_errors],
        "bar_parser_audit": ib_audit_frame.to_dicts(),
    },
    "predictions": predictions.to_dicts(),
    "top_k_basket": top_k.to_dicts(),
    "execution": exec_results,
    "summary": {
        "n_pairs_predicted": len(predictions),
        "top_k": TOP_K,
        "status_counts": status_counts,
    },
}
run_path = RUNS_DIR / f"{run_ts.strftime('%Y%m%dT%H%M%SZ')}.json"
with open(run_path, "w") as f:
    json.dump(run, f, indent=2, default=str)
# 显示文字：运行记录已保存：`{display_path(run_path)}`
print(f"Run persisted: {display_path(run_path)}")


# %% [markdown]
# 正常断开连接，避免笔记本留下仍然打开的 IB 会话。


# %%
async def close_ib():
    try:
        await broker.disconnect()
    except Exception as exc:
        logger.warning("IB disconnect: %s", exc)


run_demo(close_ib())
# 显示文字：已断开与 IB 的连接。
print("Disconnected from IB.")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **在外汇部署中，一个场所就能同时提供实时数据与执行。** 加密资产的 NB09 分别使用 OKX 的数据及 Alpaca 的执行，而本例为外汇货币对资产池通过 IB 获得这两条通路，部署循环也因此简化。
# 2. **合约确认是一个独立的部署步骤。** Forex 合约（IDEALPRO、6 个字符的 localSymbol）与案例品种代码（`AUD_JPY`）是不同对象，必须在获取数据或提交订单前通过 IB 解析。将确认后的合约缓存在经纪商对象上，是显式记录并复用解析结果的简便方式。
# 3. **部署文件与研究文件使用不同的特征结构。** 第 12 章 fx_pairs 案例以 `case_studies/fx_pairs/03_financial_features` 生成的金融特征矩阵拟合模型；该矩阵远比部署循环可从经纪商行情重新计算的特征集宽。本例直接根据原始 OHLCV 在代码中计算八项特征。数据和标签相同，但特征范围与代码路径不同。
# 4. **IDEALPRO 最低数量要求与基础货币语义都会影响执行。** 数量按 1k 个基础货币单位取整。每条腿固定使用基础货币单位数，而不是美元名义金额，因为 `Forex('EURUSD')` 是用美元报价的欧元，`Forex('EURJPY')` 是用日元报价的欧元。如果不额外换算交叉汇率，统一的“美元名义金额”目标并不明确。
# 5. **提交订单必须显式启用。** 发布运行保留 `SUBMIT_PAPER_ORDERS=False`，仅记录计划篮子，不改变经纪商模拟账户状态。
#
# **下一步**：`08_pipeline_verification.ipynb` 对流程各阶段进行系统化一致性检验，`10_safety_risk_demo.ipynb` 介绍生产部署中会封装在此循环之外的 SafeBroker 风险控制。
