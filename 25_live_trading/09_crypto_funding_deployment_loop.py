# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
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
# <a id="crypto-funding-deployment-loop"></a>
#
# # 加密资产资金费率策略的部署循环
#
# **对应书中内容**：第 25 章第 25.6 节（通过流水线验证确保技术一致性）。
#
# **依赖**：需要 `live` 可选依赖组（`uv sync --extra live`），其中 `python-okx` 用于获取数据，`alpaca-py` 用于订单执行。
#
# 本笔记本演示加密资产策略的部署循环。*第 12 章*的资金费率案例使用源自 Binance 的永续合约数据训练。这里在两个不同的场所重现策略的部署周期：OKX 提供实时数据通道，包括研究所用 19 个永续合约中目前仍可获取的品种的 OHLCV K 线及 8 小时资金费率；Alpaca 模拟账户则为其上市的、以美元报价的加密资产现货交易对提供执行通道。循环分六步：
#
# 1. **连接** OKX 公共 API（数据）与 Alpaca 模拟账户（执行）。
# 2. **训练**三分类（3 类）LightGBM 方向模型：在源自 Binance 的 8 小时历史面板上，使用与实时流水线一致的 13 项特征结构。
# 3. **保存**部署文件，与案例研究登记表中的研究文件分开。
# 4. **预测**最新横截面：从 OKX 获取当前 K 线与资金费率，计算特征，给所有当前可用的永续合约评分。
# 5. **交易**所得篮子：在 Alpaca 模拟账户上使用其列出的十一个美元报价的现货交易对。对于其余永续合约，只记录信号。
# 6. **记录**本次运行，以 JSON 形式保存供监控与审计。
#
# **场所分工**（Binance 研究数据 → OKX 实时数据 → Alpaca 执行），以及美元报价现货少覆盖的八个品种，其原因见第 25.3 和 25.6 节。
#
# **本例的定位。** 本笔记本演练部署工程，不提供投资建议。Alpaca 模拟交易会用真实账户凭证连接实际经纪商会话，但不动用资金。这里讲解部署循环的运行机制，不代表建议以实资交易这项策略。
#
# **交叉参考**
# - 第 12 章：资金费率案例（模型训练与登记）。
# - 第 7 章：三重障碍与方向标签。
# - 第 25.3 节：接入 Alpaca。
# - 第 25.6 节：通过流水线验证确保技术一致性。
# - 第 26 章：多次运行的模型服务与监控。
#
# **学习目标**
# - 为资金费率策略运行一个包含真实组件的再训练与部署周期，无须使用模拟组件代替。
# - 区分数据来源（OKX）及执行场所（Alpaca 模拟账户），并分别分析各自的运行状况。
# - 识别研究资产范围与实际执行能力不匹配造成的覆盖代价。
#
# **预备条件**
# - 能访问 OKX 公共 API，OHLCV 和资金费率端点均无需密钥。
# - 仅在操作员授权并配置 `SUBMIT_PAPER_ORDERS=True` 时才需要 Alpaca 模拟账户凭证；生成发布结果时只做演练。
# - `ML4T_DATA_PATH/crypto_perps` 下备有历史 8 小时永续合约数据，`ML4T_DATA_PATH/crypto_premium` 下备有溢价指数数据。
# - 方向标签 parquet 文件位于 `case_studies/crypto_perps_funding/labels/fwd_dir_8h_3c.parquet`。

# %%
# 中文说明
# 加密资产资金费率部署循环：更新数据、重新拟合、生成预测、执行模拟交易及持久化。
"""Crypto Funding Deployment Loop: refresh, refit, predict, paper-trade, persist."""

import hashlib
import json
import logging
import os
import pickle
import sys
import warnings
from datetime import UTC, datetime, timedelta
from pathlib import Path

warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message=r"\s*Use of plotly\.io\.kaleido\.scope\..*",
)
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message=r"\s*websockets\.legacy is deprecated.*",
)

import lightgbm as lgb
import numpy as np
import plotly.graph_objects as go
import polars as pl
from async_utils import run_async
from sklearn.preprocessing import StandardScaler

from data import load_crypto_perps, load_crypto_premium
from utils.paths import display_path, get_chapter_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("crypto_funding_deployment")
logging.getLogger("ml4t").setLevel(logging.WARNING)

# %% tags=["parameters"]
TRAIN_END_DATE = "2024-12-31"  # 历史训练数据截止点
NUM_BOOST_ROUND = 200
LEARNING_RATE = 0.05
NUM_LEAVES = 31
NUM_THREADS = 4
SEED = 42
TRAIN_DEVICE = "cpu"  # 在 CPU 上确定性训练，以便读者逐比特复现生成的模型文件
PROB_LONG_THRESHOLD = (
    0.30  # P(up) 有一定概率质量即可；演示的上行门槛较宽松（生产设置：≥0.45）
)
PROB_SHORT_THRESHOLD = (
    0.30  # P(down) 有一定概率质量即可；演示的下行门槛较宽松（生产设置：≥0.45）
)
NOTIONAL_PER_LEG_USD = 100.0  # 每个品种的模拟交易名义金额
SUBMIT_PAPER_ORDERS = False  # 仅显式启用时提交；发布结果采用空运行
MIN_OKX_LIVE_COVERAGE = 0.75
MAX_FUNDING_AGE_HOURS = 8.0  # 资金费用每 8h 结算一次，最多允许错过一次结算。

# %% [markdown]
# <a id="1-setup-and-venue-connections"></a>
#
# ## 1. 设置与连接交易场所
#
# 两个场所各司其职。所需场所若不可达，笔记本会明确报错，避免静默降级。隐藏失败情景的部署演示会让读者误解实际运行机制。

# %%
CHAPTER_DIR = get_chapter_dir(25)
CASE_STUDIES_ROOT = Path(os.environ.get("CASE_STUDIES_DIR", CHAPTER_DIR.parent / "case_studies"))
ARTIFACTS_DIR = get_output_dir(25, "crypto_funding_deployment")
RUNS_DIR = ARTIFACTS_DIR / "runs"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)


# %% [markdown]
# 部署时请求的品种固定为研究案例使用的十九个永续合约。交易场所可能下架某个合约，因此部署循环会记录当前可用的合约子集，只有其覆盖率达到最低要求才会继续。这样，个别合约下架也不会悄然改变研究资产池。


# %%
CASE_STUDY_UNIVERSE = [
    "AAVEUSDT",
    "ADAUSDT",
    "APTUSDT",
    "ATOMUSDT",
    "AVAXUSDT",
    "BNBUSDT",
    "BTCUSDT",
    "COMPUSDT",
    "DOGEUSDT",
    "DOTUSDT",
    "ETHUSDT",
    "INJUSDT",
    "LINKUSDT",
    "MKRUSDT",
    "NEARUSDT",
    "SOLUSDT",
    "SUIUSDT",
    "UNIUSDT",
    "XRPUSDT",
]

# 从案例研究中的永续合约代码到 OKX 合约 ID 的映射
OKX_INSTRUMENT = {sym: f"{sym[:-4]}-USDT-SWAP" for sym in CASE_STUDY_UNIVERSE}


# %% [markdown]
# 模拟执行演练使用显式列出的十一个交易对映射。


# %% [markdown]
# 采用明列映射而不是查询实时目录，这个选择有两层含义。首先选择 USD 而非 USDT 报价，因为模拟账户以 USD 入金，计价货币不同就是另一种工具。其次采用固定清单，因为场所上架品种会变；若笔记本自动追随这些变化，每次运行可能都使用不同的资产池，却没有留下实际使用范围的记录。
#
# 代价是清单可能过时，但在这里值得承担：显式映射遇到已下架的品种会产生可见的错误，静默映射则会在读者没有察觉时改变策略。

# %%
ALPACA_USD_PAIR = {
    "AAVEUSDT": "AAVE/USD",
    "ADAUSDT": "ADA/USD",
    "AVAXUSDT": "AVAX/USD",
    "BTCUSDT": "BTC/USD",
    "DOGEUSDT": "DOGE/USD",
    "DOTUSDT": "DOT/USD",
    "ETHUSDT": "ETH/USD",
    "LINKUSDT": "LINK/USD",
    "SOLUSDT": "SOL/USD",
    "UNIUSDT": "UNI/USD",
    "XRPUSDT": "XRP/USD",
}


# %% [markdown]
# 序列化保存的特征顺序，也是模型输入的约定。


# %%
FEATURE_COLS = [
    "premium_zscore",
    "premium_change_1bar",
    "premium_change_3bar",
    "ret_1bar",
    "ret_3bar",
    "ret_21bar",
    "vol_3bar",
    "vol_21bar",
    "vol_ratio_3bar",
    "rsi_14",
    "dist_vwap_3bar",
    "premium_level",
    "funding_zscore_21bar",
]


# %% [markdown]
# 启动摘要明确列出研究、数据、执行、输出文件及可能改变账户状态的范围。


# %%
print("=" * 70)
print("CRYPTO FUNDING DEPLOYMENT LOOP")
print("=" * 70)
# 显示文字：策略资产池：`{len(CASE_STUDY_UNIVERSE)}` 个永续合约（采用 Binance 风格、以 USDT 报价）
print(f"Strategy universe: {len(CASE_STUDY_UNIVERSE)} perps (Binance-style USDT-quoted)")
# 显示文字：数据通道：OKX 公共 API（请求 `{len(CASE_STUDY_UNIVERSE)}` 个 *-USDT-SWAP 合约）
print(
    f"  Data plane:      OKX public API "
    f"(requesting {len(CASE_STUDY_UNIVERSE)} *-USDT-SWAP instruments)"
)
# 显示文字：执行通道：Alpaca 模拟账户美元报价的加密现货（`{len(ALPACA_USD_PAIR)}`/`{len(CASE_STUDY_UNIVERSE)}` 个品种）
print(
    f"  Execution plane: Alpaca paper crypto on USD pairs "
    f"({len(ALPACA_USD_PAIR)}/{len(CASE_STUDY_UNIVERSE)} symbols)"
)
unmatched = sorted(set(CASE_STUDY_UNIVERSE) - set(ALPACA_USD_PAIR))
# 显示文字：只记录信号：`{len(unmatched)}` 个永续合约在 Alpaca 没有对应的 USD 品种
print(f"  Signal-only:     {len(unmatched)} perps with no Alpaca USD listing")
print(f"                   {', '.join(unmatched)}")
# 显示文字：输出文件目录：`{display_path(ARTIFACTS_DIR)}`
print(f"Artifacts dir:     {display_path(ARTIFACTS_DIR)}")
# 显示文字：是否提交订单：`{('ENABLED' if SUBMIT_PAPER_ORDERS else 'DISABLED (dry-run)')}`
print(f"Order submission:  {'ENABLED' if SUBMIT_PAPER_ORDERS else 'DISABLED (dry-run)'}")

set_global_seeds(SEED)

# %% [markdown]
# 十九个研究用永续合约中有八个未列入本演示的 Alpaca 固定映射。研究资产池按资金费率历史数据的深度选取，执行演练却使用范围较窄的现货资产池。这项预先披露的缺口说明了第 25.6 节讨论的研究与部署对齐成本，清单并不声称完整反映该交易场所当前的全部品种。

# %% [markdown]
# <a id="1a-okx-data-plane"></a>
#
# ### 1a. OKX 数据通道
#
# 实时资金费率与 OHLCV K 线均来自 OKX。笔记本访问公开 REST 端点，无需 OKX API 密钥。缺少 OKX SDK 或 API 不可达时，流程在此停止，不会拿历史数据顶替；预测步骤的重点正是最新实时横截面。

# %%
try:
    import okx.MarketData as MarketData
    import okx.PublicData as PublicData
except ImportError as e:
    raise RuntimeError(
        "OKX SDK is required for the data plane. Install with: uv pip install python-okx"
    ) from e

market_api = MarketData.MarketAPI(flag="0")  # 0 表示实盘模式
public_api = PublicData.PublicAPI(flag="0")
OKX_CANDLE_AUDIT: list[dict] = []
OKX_FUNDING_AUDIT: list[dict] = []

# %% [markdown]
# <a id="fetch-1h-ohlcv-bars"></a>
#
# #### 获取 1H OHLCV K 线
#
# OKX v5 API 的 SWAP 产品支持 `1H`、`4H` 和 `1D` 蜡烛图，不支持 `8H`。因此先获取小时线，再在下游聚合，使实时数据的频率匹配策略按 8 小时资金费率结算安排的决策时点。


# %%
def audit_okx_candle_payload(inst_id: str, rows: list[list[str]]) -> dict:
    # 中文说明
    # 在解析前汇总一份 OKX 原始 K 线响应。
    """Summarize one raw OKX candle payload before parsing."""
    well_formed = [row for row in rows if len(row) > 8]
    confirmed = [row for row in well_formed if row[8] == "1"]
    timestamps = [row[0] for row in confirmed]
    payload = json.dumps(rows, separators=(",", ":"), sort_keys=True).encode()
    return {
        "instrument": inst_id,
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "raw_rows": len(rows),
        "malformed_rows": len(rows) - len(well_formed),
        "unconfirmed_rows": len(well_formed) - len(confirmed),
        "confirmed_rows": len(confirmed),
        "duplicate_confirmed_timestamps": len(timestamps) - len(set(timestamps)),
    }


# %% [markdown]
# 在转换已确认的 K 线之前，解析器记录原始行数核对信息与响应内容哈希。


# %%
def fetch_okx_candles_1h(inst_id: str, limit: int = 300) -> pl.DataFrame:
    # 中文说明
    # 获取一个 OKX 永续合约的 1H OHLCV K 线；`limit` 上限为 300。
    """Fetch 1H OHLCV bars for an OKX perpetual swap. `limit` capped at 300."""
    result = market_api.get_candlesticks(instId=inst_id, bar="1H", limit=str(min(limit, 300)))
    if result.get("code") != "0":
        raise RuntimeError(f"OKX candles error for {inst_id}: {result}")
    rows = result["data"]
    audit = audit_okx_candle_payload(inst_id, rows)
    confirmed_rows = [row for row in rows if len(row) > 8 and row[8] == "1"]
    if not confirmed_rows:
        audit["parsed_rows"] = 0
        OKX_CANDLE_AUDIT.append(audit)
        return pl.DataFrame(
            schema={
                "timestamp": pl.Datetime("ms", "UTC"),
                "open": pl.Float64,
                "high": pl.Float64,
                "low": pl.Float64,
                "close": pl.Float64,
                "volume": pl.Float64,
            }
        )
    df = pl.DataFrame(
        {
            "timestamp": [int(r[0]) for r in confirmed_rows],
            "open": [float(r[1]) for r in confirmed_rows],
            "high": [float(r[2]) for r in confirmed_rows],
            "low": [float(r[3]) for r in confirmed_rows],
            "close": [float(r[4]) for r in confirmed_rows],
            "volume": [float(r[5]) for r in confirmed_rows],
        }
    )
    parsed = df.with_columns(
        pl.col("timestamp").cast(pl.Datetime("ms")).dt.replace_time_zone("UTC")
    ).sort("timestamp")
    audit["parsed_rows"] = len(parsed)
    OKX_CANDLE_AUDIT.append(audit)
    return parsed


# %% [markdown]
# <a id="aggregate-1h-bars-to-8h-windows"></a>
#
# #### 将 1H K 线聚合为 8H 窗口
#
# 窗口标签是 8 小时区间的*起点*，与案例研究面板的约定一致；面板每一行的时间戳表示策略作出决策的资金费率结算时点。


# %%
def aggregate_to_8h(bars_1h: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 将 1H OHLCV K 线聚合为按 UTC 00/08/16 时对齐的 8H 窗口。
    """Aggregate 1H OHLCV bars into 8H windows aligned with UTC 00/08/16."""
    if len(bars_1h) == 0:
        return bars_1h
    return (
        bars_1h.sort("timestamp")
        .group_by_dynamic("timestamp", every="8h", period="8h", closed="left")
        .agg(
            [
                pl.col("open").first().alias("open"),
                pl.col("high").max().alias("high"),
                pl.col("low").min().alias("low"),
                pl.col("close").last().alias("close"),
                pl.col("volume").sum().alias("volume"),
                pl.len().alias("_n_hours"),
            ]
        )
        .filter(pl.col("_n_hours") == 8)
        .drop("_n_hours")
    )


# %% [markdown]
# <a id="fetch-funding-rate-history"></a>
#
# #### 获取资金费率历史
#
# OKX 每 8 小时公布已实现的资金费率。第 4 节构建实时面板时，会按时点向后匹配，为每根 8H K 线连接最近一期已公布的费率。


# %%
def audit_okx_funding_payload(inst_id: str, rows: list[dict]) -> dict:
    # 中文说明
    # 在解析前汇总一份 OKX 原始资金费率响应。
    """Summarize one raw OKX funding payload before parsing."""
    well_formed = [
        row
        for row in rows
        if row.get("fundingTime") is not None and row.get("fundingRate") is not None
    ]
    timestamps = [row["fundingTime"] for row in well_formed]
    payload = json.dumps(rows, separators=(",", ":"), sort_keys=True).encode()
    return {
        "instrument": inst_id,
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "raw_rows": len(rows),
        "malformed_rows": len(rows) - len(well_formed),
        "parsed_rows": len(well_formed),
        "duplicate_timestamps": len(timestamps) - len(set(timestamps)),
    }


# %% [markdown]
# 与 K 线解析器一样，资金费率解析器也记录原始响应标识并检查行数是否对得上。


# %%
def fetch_okx_funding_history(inst_id: str, limit: int = 100) -> pl.DataFrame:
    # 中文说明
    # 获取一个 OKX 永续合约已实现的历史资金费率。
    """Fetch realized funding-rate history for a single OKX perpetual swap."""
    result = public_api.funding_rate_history(instId=inst_id, limit=str(limit))
    if result.get("code") != "0":
        raise RuntimeError(f"OKX funding history error for {inst_id}: {result}")
    rows = result["data"]
    audit = audit_okx_funding_payload(inst_id, rows)
    OKX_FUNDING_AUDIT.append(audit)
    parsed_rows = [
        row
        for row in rows
        if row.get("fundingTime") is not None and row.get("fundingRate") is not None
    ]
    if not parsed_rows:
        return pl.DataFrame(
            schema={
                "timestamp": pl.Datetime("ms", "UTC"),
                "funding_rate": pl.Float64,
            }
        )
    df = pl.DataFrame(
        {
            "timestamp": [int(row["fundingTime"]) for row in parsed_rows],
            "funding_rate": [float(row["fundingRate"]) for row in parsed_rows],
        }
    )
    return df.with_columns(
        pl.col("timestamp").cast(pl.Datetime("ms")).dt.replace_time_zone("UTC")
    ).sort("timestamp")


# %% [markdown]
# 在开始获取完整横截面之前，先用单一品种进行连接探测，以便及早发现故障。


# %%
# 以单个品种检查 OKX 连接
# 显示文字：正用 BTC-USDT-SWAP 检查 OKX 连接……
print("\nOKX connectivity check on BTC-USDT-SWAP ...")
test_1h = fetch_okx_candles_1h("BTC-USDT-SWAP", limit=24)
test_8h = aggregate_to_8h(test_1h)
test_funding = fetch_okx_funding_history("BTC-USDT-SWAP", limit=5)
# 显示文字：1H K 线：`{len(test_1h)}` 根，聚合为 `{len(test_8h)}` 根 8H K 线
print(f"  1H candles: {len(test_1h)} bars; aggregated to {len(test_8h)} 8H bars")
# 显示文字：最新 8H 收盘价为 $`{test_8h['close'][-1]:,.2f}`，时间 `{test_8h['timestamp'][-1]}`
print(f"  latest 8H close = ${test_8h['close'][-1]:,.2f} at {test_8h['timestamp'][-1]}")
# 显示文字：资金费率：`{len(test_funding)}` 条记录；最新费率 = `{test_funding['funding_rate'][-1]:.4%}`
print(
    f"  funding:    {len(test_funding)} entries; latest funding = "
    f"{test_funding['funding_rate'][-1]:.4%}"
)
OKX_CANDLE_AUDIT.clear()
OKX_FUNDING_AUDIT.clear()

# %% [markdown]
# <a id="1b-alpaca-paper-execution-plane"></a>
#
# ### 1b. Alpaca 模拟账户执行通道
#
# 执行渠道为 Alpaca 加密资产模拟账户。发布模式禁用提交，因而不加载或查看凭证。操作员授权提交时才从环境中读取凭证；如果缺失，会记录明确的 `no_credentials` 处置结果。

# %%
if SUBMIT_PAPER_ORDERS:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

ALPACA_API_KEY = os.environ.get("ALPACA_API_KEY") if SUBMIT_PAPER_ORDERS else None
ALPACA_SECRET_KEY = os.environ.get("ALPACA_SECRET_KEY") if SUBMIT_PAPER_ORDERS else None
HAS_ALPACA = bool(ALPACA_API_KEY and ALPACA_SECRET_KEY)

if HAS_ALPACA and SUBMIT_PAPER_ORDERS:
    from ml4t.backtest import OrderSide
    from ml4t.live.brokers.alpaca import AlpacaBroker

    broker = AlpacaBroker(
        api_key=ALPACA_API_KEY,
        secret_key=ALPACA_SECRET_KEY,
        paper=True,
    )
    # 显示文字：已检测到 Alpaca 模拟账户凭证，且已明确启用提交。
    print("\nAlpaca paper credentials detected and explicit submission enabled.")
else:
    broker = None
    reason = "submission disabled" if HAS_ALPACA else "credentials not set"
    # 显示文字：Alpaca 执行通道仅作演练（`{reason}`）。
    print(f"\nAlpaca execution plane will dry-run only ({reason}).")

# %% [markdown]
# <a id="2-build-training-panel"></a>
#
# ## 2. 构建训练面板
#
# 训练面板将源自 Binance 的历史 8 小时永续合约数据与案例研究的方向标签连接起来。特征按策略决策频率计算（每 8 小时一次，对齐资金费率结算），因此同一套特征流程可直接应用于 OKX 实时数据，无须变换频率。

# %%
print("\n" + "=" * 70)
print("STEP 2: BUILD TRAINING PANEL")
print("=" * 70)

prices = (
    load_crypto_perps(frequency="8h")
    .select(["symbol", "timestamp", "open", "high", "low", "close", "volume"])
    .sort(["symbol", "timestamp"])
)
premium = (
    load_crypto_premium(frequency="8h")
    .select(["symbol", "timestamp", "premium_index_close"])
    .rename({"premium_index_close": "premium"})
    .sort(["symbol", "timestamp"])
)
funding_proxy = premium.with_columns((pl.col("premium") / 3.0).alias("funding_rate")).select(
    ["symbol", "timestamp", "funding_rate"]
)
# 显示文字：已加载价格数据：`{prices.shape}`
print(f"Loaded prices : {prices.shape}")
# 显示文字：已加载溢价数据：`{premium.shape}`
print(f"Loaded premium: {premium.shape}")
panel = prices.join(premium, on=["symbol", "timestamp"], how="left").join(
    funding_proxy, on=["symbol", "timestamp"], how="left"
)
# 显示文字：连接后的面板：`{panel.shape}`
print(f"Joined panel  : {panel.shape}")


# %% [markdown]
# <a id="feature-computation"></a>
#
# ### 计算特征
#
# 在 8 小时频率上构造十三项特征，组合溢价形态、收益、波动率、RSI 与距 VWAP 的偏离。使用小型表达式构造函数，让训练与实时路径采用相同计算。


# %%
def rolling_zscore_expression(column: str, alias: str, window: int = 21) -> pl.Expr:
    # 中文说明
    # 返回逐品种计算滚动 z 分数的表达式。
    """Return a per-symbol rolling z-score expression."""
    values = pl.col(column)
    center = values.rolling_mean(window_size=window).over("symbol")
    scale = values.rolling_std(window_size=window).over("symbol").clip(lower_bound=1e-8)
    return ((values - center) / scale).alias(alias)


# %% [markdown]
# RSI 使用平均上涨幅度除以平均总变动幅度，使结果保持在 0-100 之间。


# %%
def crypto_rsi_expression(window: int = 14) -> pl.Expr:
    # 中文说明
    # 返回逐品种计算滚动 RSI 的表达式。
    """Return the per-symbol rolling RSI expression."""
    change = pl.col("close") - pl.col("close").shift(1).over("symbol")
    avg_gain = change.clip(lower_bound=0).rolling_mean(window_size=window).over("symbol")
    avg_loss = (-change).clip(lower_bound=0).rolling_mean(window_size=window).over("symbol")
    return (100 * avg_gain / (avg_gain + avg_loss).clip(lower_bound=1e-10)).alias("rsi_14")


# %% [markdown]
# 用三根 K 线计算 VWAP，使价格偏离特征与短期波动率同样使用 24 小时窗口。


# %%
def vwap_distance_expression(window: int = 3) -> pl.Expr:
    # 中文说明
    # 返回各品种收盘价相对其滚动 VWAP 的偏离。
    """Return close relative to rolling per-symbol VWAP."""
    value = (pl.col("close") * pl.col("volume")).rolling_sum(window_size=window).over("symbol")
    volume = pl.col("volume").rolling_sum(window_size=window).over("symbol").clip(lower_bound=1e-8)
    return (pl.col("close") / (value / volume) - 1).alias("dist_vwap_3bar")


# %% [markdown]
# 按依赖次序应用各项表达式构造特征：先算收益，再算波动率。


# %%
def compute_features_8h(panel: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 在 8 小时面板上计算部署所需的 13 项特征。
    """Compute the 13-feature deployment schema on an 8-hour panel."""
    shape = [
        rolling_zscore_expression("premium", "premium_zscore"),
        (pl.col("premium") - pl.col("premium").shift(1).over("symbol")).alias(
            "premium_change_1bar"
        ),
        (pl.col("premium") - pl.col("premium").shift(3).over("symbol")).alias(
            "premium_change_3bar"
        ),
        pl.col("premium").alias("premium_level"),
        rolling_zscore_expression("funding_rate", "funding_zscore_21bar"),
    ]
    returns = [
        ((pl.col("close") / pl.col("close").shift(h).over("symbol")) - 1).alias(f"ret_{h}bar")
        for h in (1, 3, 21)
    ]
    volatility = [
        pl.col("ret_1bar").rolling_std(window_size=h).over("symbol").alias(f"vol_{h}bar")
        for h in (3, 21)
    ]
    ratio = (pl.col("vol_3bar") / pl.col("vol_21bar").clip(lower_bound=1e-8)).alias(
        "vol_ratio_3bar"
    )
    return (
        panel.sort(["symbol", "timestamp"])
        .with_columns(shape + returns)
        .with_columns(volatility + [crypto_rsi_expression(), vwap_distance_expression()])
        .with_columns(ratio)
    )


# %%
panel_features = compute_features_8h(panel)
# 显示文字：已计算的特征：`{panel_features.shape}`
print(f"Features computed: {panel_features.shape}")

# 连接 3 类方向标签。以 CHAPTER_DIR.parent 为定位基准，使笔记本不论从哪个工作目录启动都能找到标签，这也与 02_etfs_deployment_loop 采用的约定一致。
labels_path = CASE_STUDIES_ROOT / "crypto_perps_funding" / "labels" / "fwd_dir_8h_3c.parquet"
labels = pl.read_parquet(labels_path)
labels_sha256 = hashlib.sha256(labels_path.read_bytes()).hexdigest()
# 显示文字：已加载标签：`{labels.shape}`
print(f"Labels loaded: {labels.shape}")
# 显示文字：标签 SHA-256：`{labels_sha256}`
print(f"Label SHA-256: {labels_sha256}")

train_panel = panel_features.join(labels, on=["symbol", "timestamp"], how="inner")
# 显示文字：连接标签后：`{train_panel.shape}`
print(f"After label join: {train_panel.shape}")

# %% [markdown]
# <a id="3-train-and-persist"></a>
#
# ## 3. 训练并持久化
#
# 在截止日之前的历史面板上训练 3 类 LightGBM 分类器，依据案例研究的 `fwd_dir_8h_3c` 标签评分，即将下一根 K 线的方向按三分位划为 {down, flat, up}（跌、平、涨），再重新编码为 {0, 1, 2}。模型足够小，每个循环都能在数秒内重新拟合，这也是本部署循环的设计方式。

# %%
TRAIN_CUTOFF_EXCLUSIVE = datetime.fromisoformat(TRAIN_END_DATE).replace(tzinfo=UTC) + timedelta(
    days=1
)
train_full = train_panel.filter(
    pl.col("timestamp") + pl.duration(hours=8) < TRAIN_CUTOFF_EXCLUSIVE
).drop_nulls(subset=FEATURE_COLS + ["fwd_dir_8h_3c"])
# 显示文字：8H 标签终点早于 `{TRAIN_CUTOFF_EXCLUSIVE.date()}` 的训练行数：`{train_full.shape[0]:,}`
print(
    f"\nTraining rows with 8H label endpoints before "
    f"{TRAIN_CUTOFF_EXCLUSIVE.date()}: {train_full.shape[0]:,}"
)

X_train = train_full.select(FEATURE_COLS).to_numpy()
y_train = (train_full["fwd_dir_8h_3c"].to_numpy() + 1).astype(int)  # 将 {-1,0,1} 重新映射为 {0,1,2}

scaler = StandardScaler().fit(X_train)
X_train_scaled = scaler.transform(X_train)


# %% [markdown]
# 使用固定随机种子在 CPU 上训练 LightGBM；特征标准化器只在训练行上拟合，因此验证行和实时行都不会影响所用均值及尺度。


# %%
train_dataset = lgb.Dataset(X_train_scaled, label=y_train)
model = lgb.train(
    {
        "objective": "multiclass",
        "num_class": 3,
        "metric": "multi_logloss",
        "learning_rate": LEARNING_RATE,
        "num_leaves": NUM_LEAVES,
        "verbose": -1,
        "device_type": TRAIN_DEVICE,
        "deterministic": True,
        "force_col_wise": True,
        "num_threads": NUM_THREADS,
        "max_bin": 63,
        "seed": SEED,
        "feature_fraction_seed": SEED,
        "bagging_seed": SEED,
        "data_random_seed": SEED,
    },
    train_dataset,
    num_boost_round=NUM_BOOST_ROUND,
)
# 显示文字：模型已训练：`{NUM_BOOST_ROUND}` 轮，`{NUM_LEAVES}` 个叶节点
print(f"Model trained: {NUM_BOOST_ROUND} rounds, {NUM_LEAVES} leaves")


# %% [markdown]
# `deterministic` 与 `force_col_wise` 固定 LightGBM 构建直方图的顺序，使相同输入在同一个锁定环境中重新运行能得到相同的 booster。换平台或换用不同编译方式的 LightGBM 仍可能有差异；CUDA 构建甚至在同一环境的两次运行间也可能不同。因此跨环境核验应比较预测结果，而非文件哈希。

# %% [markdown]
# 模型、标准化器与特征顺序共同构成一套部署文件约定。


# %%
model_path = ARTIFACTS_DIR / "model.txt"
scaler_path = ARTIFACTS_DIR / "scaler.pkl"
features_path = ARTIFACTS_DIR / "feature_columns.json"
metadata_path = ARTIFACTS_DIR / "training_metadata.json"

model.save_model(str(model_path))
with open(scaler_path, "wb") as f:
    pickle.dump(scaler, f)
with open(features_path, "w") as f:
    json.dump(FEATURE_COLS, f, indent=2)


# %% [markdown]
# 元数据记录确切的时间边界、设备、随机种子，以及从研究到实时部署时数据来源的变化。


# %%
metadata = {
    "case_study": "crypto_perps_funding",
    "label": "fwd_dir_8h_3c",
    "class_labels": [-1, 0, 1],
    "class_remap": {"-1": 0, "0": 1, "1": 2},
    "train_end_date": TRAIN_END_DATE,
    "train_rows": int(train_full.shape[0]),
    "num_features": len(FEATURE_COLS),
    "num_boost_round": NUM_BOOST_ROUND,
    "learning_rate": LEARNING_RATE,
    "num_leaves": NUM_LEAVES,
    "num_threads": NUM_THREADS,
    "seed": SEED,
    "train_device": TRAIN_DEVICE,
    "labels_sha256": labels_sha256,
    "trained_at_utc": datetime.now(UTC).isoformat(),
    "training_data_source": "load_crypto_perps + load_crypto_premium (Binance-derived)",
    "inference_data_source": "OKX public API (USDT-SWAP perpetuals)",
}
with open(metadata_path, "w") as f:
    json.dump(metadata, f, indent=2)
# 显示文字：已将部署文件保存至 `{display_path(ARTIFACTS_DIR)}`
print(f"Persisted artefacts to {display_path(ARTIFACTS_DIR)}")

# %% [markdown]
# 部署模型与案例研究模型是*分别拟合*的。数据和标签相同，但特征子集不同（部署只取实时流水线能计算的十三项），代码路径也不同（使用本笔记本的 `compute_features_8h`，而非 `case_studies/crypto_perps_funding/03_financial_features.py`）。承接研究阶段的是超参数选择，训练出的权重不会直接复用。按照这一架构，研究文件保存在登记表中，部署文件存放在 `25_live_trading/output/crypto_funding_deployment/` 下。

# %% [markdown]
# <a id="4-live-cross-section-from-okx"></a>
#
# ## 4. 从 OKX 构建实时横截面
#
# 为研究资产池请求 OKX 最近的八小时 K 线与资金费率，记录不可用的合约，将可用子集合并为面板，并计算相同的 13 项特征。最长滚动窗口需要 21 根完整的八小时 K 线。获取 250 根小时线约可构成 31 个完整分组，并为不完整分组留出余量。

# %%
print(f"\n{'=' * 70}\nSTEP 4: LIVE CROSS-SECTION FROM OKX\n{'=' * 70}")

live_frames = []
live_funding_frames = []
fetch_errors = []
available_symbols = []
for sym, inst_id in OKX_INSTRUMENT.items():
    try:
        bars_1h = fetch_okx_candles_1h(inst_id, limit=250)
        bars_8h = aggregate_to_8h(bars_1h)
        OKX_CANDLE_AUDIT[-1].update(
            eight_hour_rows=len(bars_8h),
            confirmed_rows_dropped_in_incomplete_groups=len(bars_1h) - 8 * len(bars_8h),
        )
        funding = fetch_okx_funding_history(inst_id, limit=50)
        if len(bars_8h) == 0 or len(funding) == 0:
            raise RuntimeError(
                f"Incomplete OKX data for {inst_id}: "
                f"{len(bars_8h)} aggregated bars and {len(funding)} funding rows"
            )
        live_frames.append(bars_8h.with_columns(pl.lit(sym).alias("symbol")))
        live_funding_frames.append(funding.with_columns(pl.lit(sym).alias("symbol")))
        available_symbols.append(sym)
    except Exception as e:
        OKX_CANDLE_AUDIT[:] = [row for row in OKX_CANDLE_AUDIT if row["instrument"] != inst_id]
        OKX_FUNDING_AUDIT[:] = [row for row in OKX_FUNDING_AUDIT if row["instrument"] != inst_id]
        fetch_errors.append((sym, repr(e)))
        logger.info("OKX venue coverage skip for %s: %s", sym, e)

coverage = len(available_symbols) / len(CASE_STUDY_UNIVERSE)
# 显示文字：OKX 场所覆盖：请求的 `{len(CASE_STUDY_UNIVERSE)}` 个永续合约中可用 `{len(available_symbols)}` 个（`{coverage:.1%}`）
print(
    f"OKX venue coverage: {len(available_symbols)} of "
    f"{len(CASE_STUDY_UNIVERSE)} requested perps ({coverage:.1%})"
)
if fetch_errors:
    # 显示文字：在 OKX 不可用的品种：
    print("Unavailable at OKX: " + ", ".join(sym for sym, _ in fetch_errors))
if coverage < MIN_OKX_LIVE_COVERAGE:
    raise RuntimeError(
        f"OKX venue coverage {coverage:.1%} is below the "
        f"{MIN_OKX_LIVE_COVERAGE:.0%} deployment floor"
    )


# %% [markdown]
# 只有原始、已确认、已解析和聚合各阶段的记录数都能对得上，才可接受实时面板。


# %%
audit_frame = pl.DataFrame(OKX_CANDLE_AUDIT)
if len(audit_frame) == 0:
    raise RuntimeError("No OKX candle payload reached the parser audit")
audit_frame = audit_frame.with_columns(
    conserved=(
        pl.col("raw_rows")
        == pl.col("malformed_rows") + pl.col("unconfirmed_rows") + pl.col("confirmed_rows")
    ),
    parsed_matches_confirmed=pl.col("parsed_rows") == pl.col("confirmed_rows"),
    aggregation_conserved=(
        pl.col("parsed_rows")
        == 8 * pl.col("eight_hour_rows") + pl.col("confirmed_rows_dropped_in_incomplete_groups")
    ),
)
assert audit_frame["conserved"].all()
assert audit_frame["parsed_matches_confirmed"].all()
assert audit_frame["aggregation_conserved"].all()
assert audit_frame["duplicate_confirmed_timestamps"].sum() == 0
assert len(audit_frame) == len(available_symbols)
assert set(audit_frame["instrument"]) == {OKX_INSTRUMENT[sym] for sym in available_symbols}
print(
    audit_frame.select(
        "instrument",
        "payload_sha256",
        "raw_rows",
        "confirmed_rows",
        "eight_hour_rows",
    )
)

# %% [markdown]
# 资金费率响应也须使每条原始记录都有去向，每个发布时间戳均唯一。

# %%
funding_audit_frame = pl.DataFrame(OKX_FUNDING_AUDIT)
if len(funding_audit_frame) == 0:
    raise RuntimeError("No OKX funding payload reached the parser audit")
funding_audit_frame = funding_audit_frame.with_columns(
    conserved=pl.col("raw_rows") == pl.col("malformed_rows") + pl.col("parsed_rows")
)
assert funding_audit_frame["conserved"].all()
assert funding_audit_frame["duplicate_timestamps"].sum() == 0
assert len(funding_audit_frame) == len(available_symbols)
assert set(funding_audit_frame["instrument"]) == {OKX_INSTRUMENT[sym] for sym in available_symbols}
print(
    funding_audit_frame.select(
        "instrument",
        "payload_sha256",
        "raw_rows",
        "parsed_rows",
    )
)


# %%
if not live_frames:
    raise RuntimeError(
        f"OKX returned no live bars for any of the {len(OKX_INSTRUMENT)} perps. "
        f"Errors: {fetch_errors}"
    )


# %% [markdown]
# 拼接时保留各品种的获取边界，并在计算特征前报告覆盖情况。


# %%
live_prices = pl.concat(live_frames).sort(["symbol", "timestamp"])
# 显示文字：实时 K 线数据表的形状为 `{live_prices.shape}`，涵盖 `{live_prices['symbol'].n_unique()}` 个永续合约。
print(f"Live bars: {live_prices.shape} across {live_prices['symbol'].n_unique()} perps")

live_funding = pl.DataFrame()
if live_funding_frames:
    live_funding = pl.concat(live_funding_frames).sort(["symbol", "timestamp"])
    # 显示文字：实时资金费率数据表的形状为 `{live_funding.shape}`，涵盖 `{live_funding['symbol'].n_unique()}` 个永续合约。
    print(f"Live funding: {live_funding.shape} across {live_funding['symbol'].n_unique()} perps")


# %% [markdown]
# 资金费率每八小时结算一次，而 K 线的到达频率更高，必须先在时间上对齐才能用作特征。按品种向后匹配，每根 K 线只取与自身时间戳相同或更早的最近一笔费率，因为那才是该 K 线收盘时已存在的费率。向前或按最近距离匹配，可能将较晚发布的费率放入较早的 K 线，使特征不知不觉包含一点未来信息。


# %%
if len(live_funding) > 0:
    parts = []
    for sym in live_prices["symbol"].unique().to_list():
        sym_bars = live_prices.filter(pl.col("symbol") == sym).sort("timestamp")
        sym_fund = live_funding.filter(pl.col("symbol") == sym).sort("timestamp")
        if len(sym_fund) == 0:
            sym_bars = sym_bars.with_columns(
                [
                    pl.lit(None, dtype=pl.Float64).alias("funding_rate"),
                    pl.lit(None, dtype=pl.Float64).alias("premium"),
                    pl.lit(None, dtype=pl.Datetime("ms", "UTC")).alias("funding_asof"),
                ]
            )
        else:
            sym_fund_asof = sym_fund.select(["timestamp", "funding_rate"]).with_columns(
                pl.col("timestamp").alias("funding_asof")
            )
            joined = sym_bars.join_asof(sym_fund_asof, on="timestamp", strategy="backward")
            sym_bars = joined.with_columns((pl.col("funding_rate") * 3.0).alias("premium"))
        parts.append(sym_bars)
    live_panel = pl.concat(parts).sort(["symbol", "timestamp"])
else:
    live_panel = live_prices.with_columns(
        [
            pl.lit(None, dtype=pl.Float64).alias("funding_rate"),
            pl.lit(None, dtype=pl.Float64).alias("premium"),
            pl.lit(None, dtype=pl.Datetime("ms", "UTC")).alias("funding_asof"),
        ]
    )


# %% [markdown]
# 每个品种只有最新且特征齐全的行能候选进入实时推断，但字段齐全不代表数据仍然新鲜。按时点连接会在数据源停止更新后一直延用最后一个费率，因此只要收到过一条记录，`funding_rate` 与由其派生的 `premium` 就不再为空。即便某个品种一周前就不再发布资金费率，仍能生成完整特征行，检查空值分辨不出它与正常行情的区别。空值计数只反映序列何时开始，无法说明它是否持续更新。将匹配费率的年龄与八小时结算时间表比较，才可判断后者；读取到的费率若早于 `MAX_FUNDING_AGE_HOURS` 的容忍界限，该品种就退出横截面，不再评分。


# %%
live_features = compute_features_8h(live_panel).with_columns(
    ((pl.col("timestamp") - pl.col("funding_asof")).dt.total_minutes() / 60.0).alias(
        "funding_age_hours"
    )
)

# 每个品种的最新有效特征行是候选预测输入
latest_candidates = (
    live_features.filter(pl.all_horizontal([pl.col(c).is_not_null() for c in FEATURE_COLS]))
    .group_by("symbol")
    .agg(pl.all().last())
    .sort("symbol")
)
# 显示文字：最新有效特征行：`{len(CASE_STUDY_UNIVERSE)}` 个永续合约中有 `{latest_candidates.shape[0]}` 个
print(
    f"Latest valid feature rows: {latest_candidates.shape[0]} of {len(CASE_STUDY_UNIVERSE)} perps"
)
assert set(latest_candidates["symbol"]) == set(available_symbols)

funding_age = latest_candidates["funding_age_hours"]
# 显示文字：推断行所用资金费率的年龄：中位数 `{funding_age.median():.1f}` 小时，最大值 `{funding_age.max():.1f}` 小时（容许 `{MAX_FUNDING_AGE_HOURS:.0f}` 小时）
print(
    f"Funding age at the inference row: median {funding_age.median():.1f}h, "
    f"max {funding_age.max():.1f}h (tolerance {MAX_FUNDING_AGE_HOURS:.0f}h)"
)
is_fresh = pl.col("funding_age_hours").is_not_null() & (
    pl.col("funding_age_hours") <= MAX_FUNDING_AGE_HOURS
)
stale_funding = latest_candidates.filter(~is_fresh).select("symbol", "funding_age_hours")
if len(stale_funding) > 0:
    # 显示文字：因资金费率过期而剔除：
    print("Dropped for stale funding: " + ", ".join(stale_funding["symbol"]))
    print(stale_funding)

latest_features = latest_candidates.filter(is_fresh)
fresh_coverage = len(latest_features) / len(CASE_STUDY_UNIVERSE)
# 显示文字：推断横截面：请求的 `{len(CASE_STUDY_UNIVERSE)}` 个永续合约中保留 `{len(latest_features)}` 个（`{fresh_coverage:.1%}`）
print(
    f"Inference cross-section: {len(latest_features)} of "
    f"{len(CASE_STUDY_UNIVERSE)} requested perps ({fresh_coverage:.1%})"
)
if fresh_coverage < MIN_OKX_LIVE_COVERAGE:
    raise RuntimeError(
        f"Coverage after the funding-freshness gate is {fresh_coverage:.1%}, below the "
        f"{MIN_OKX_LIVE_COVERAGE:.0%} deployment floor"
    )

# %% [markdown]
# <a id="5-predict-direction-probabilities"></a>
#
# ## 5. 预测方向概率
#
# 用刚训练的模型为最新横截面评分，对每个品种输出一个 `P(down) / P(flat) / P(up)` 分布。交易步骤将 `P(up)` 和 `P(down)` 分别与配置阈值比较。

# %%
print("\n" + "=" * 70)
print("STEP 5: PREDICT")
print("=" * 70)

if len(latest_features) == 0:
    raise RuntimeError(
        "No valid feature rows for any symbol; cannot predict. Check OKX data fetch."
    )

X_live = latest_features.select(FEATURE_COLS).to_numpy()
X_live_scaled = scaler.transform(X_live)
probs = model.predict(X_live_scaled)  # 形状 (n, 3) → [P(down), P(flat), P(up)]，即下跌、持平、上涨概率
assert np.isfinite(probs).all()
assert np.allclose(probs.sum(axis=1), 1.0, rtol=0, atol=1e-6)


# %% [markdown]
# 概率表为每行保留品种与时间戳，并同时列出三种类别的概率。


# %%
predictions = latest_features.select(["symbol", "timestamp", "close"]).with_columns(
    [
        pl.Series("p_down", probs[:, 0]),
        pl.Series("p_flat", probs[:, 1]),
        pl.Series("p_up", probs[:, 2]),
    ]
)
assert predictions.select(pl.struct(["symbol", "timestamp"]).n_unique()).item() == len(predictions)

# %% [markdown]
# 当持平概率足够小、两端概率分别满足各自门槛时，多空阈值可能同时触发。此时采用概率较高的方向，使头寸反映模型自身对两种方向的排序，而不由代码先检查哪个条件来决定。


# %%
predictions = predictions.with_columns(
    pl.when((pl.col("p_up") >= PROB_LONG_THRESHOLD) & (pl.col("p_up") >= pl.col("p_down")))
    .then(pl.lit("long"))
    .when((pl.col("p_down") >= PROB_SHORT_THRESHOLD) & (pl.col("p_down") > pl.col("p_up")))
    .then(pl.lit("short"))
    .otherwise(pl.lit("flat"))
    .alias("intent")
)

print(predictions.sort(pl.col("p_up"), descending=True).head(10))

# %% [markdown]
# 方向概率差将方向与强度集中在一个视图中。正值更倾向上涨，负值更倾向下跌。

# %%
plot_predictions = predictions.with_columns(
    (pl.col("p_up") - pl.col("p_down")).alias("direction_edge")
).sort("direction_edge")
intent_colors = {
    "long": COLORS["positive"],
    "short": COLORS["negative"],
    "flat": COLORS["neutral"],
}
fig = go.Figure()
for intent in ["short", "flat", "long"]:
    subset = plot_predictions.filter(pl.col("intent") == intent)
    if len(subset) == 0:
        continue
    fig.add_bar(
        x=subset["direction_edge"].to_list(),
        y=subset["symbol"].to_list(),
        name=intent,
        orientation="h",
        marker_color=intent_colors[intent],
    )
# 显示文字：交易意图由类别概率决定，方向概率差的大小不参与判定
# 显示文字：P(up) 减去 P(down)
# 显示文字：永续合约
fig.update_layout(
    title="Intent follows class probability, not the size of the directional edge",
    xaxis_title="P(up) minus P(down)",
    yaxis_title="Perpetual swap",
    barmode="stack",
    legend_title_text="Intent",
)
# 显示文字：水平条形图展示实时横截面中各永续合约的方向概率差，即 P(up) 减去 P(down)，按值排序，并按其产生的交易意图着色。
show_plotly_with_alt(
    fig,
    "Horizontal bar chart of the directional edge, P(up) minus P(down), for each perpetual in "
    "the live cross-section, sorted and coloured by the intent it produced. "
    + ", ".join(
        f"{intent}: {len(plot_predictions.filter(pl.col('intent') == intent))}"
        for intent in ["short", "flat", "long"]
    )
    + ".",
)

# %% [markdown]
# <a id="6-trade-alpaca-paper-crypto"></a>
#
# ## 6. 交易：在 Alpaca 模拟账户中交易加密资产
#
# 对于十一个以美元报价的现货交易对，将交易意图转换为 Alpaca 加密资产模拟订单。其余八个没有对应交易对的永续合约仅记录信号。Alpaca 交易的是以 *USD* 报价的*现货*，而策略研究使用的是以 *USDT* 报价的*永续合约*，其损益包含资金费用的收付。因此，模拟执行环节用于演练策略与经纪商的对接，检验订单在真实经纪商会话中如何处理，无法忠实复现资金费率策略的损益。这里有意保留了两项差异。第一项涉及现货与永续合约：Alpaca 的现货交易没有资金费用收付。第二项涉及 USD 与 USDT：模拟账户会自动获得 USD，但不会自动获得 USDT。在操作员手动存入 USDT 之前，USDT 交易对的订单会因余额不足而失败。

# %%
print("\n" + "=" * 70)
print("STEP 6: PAPER EXECUTION (ALPACA)")
print("=" * 70)


# %% [markdown]
# 状态分类区分模型本身不行动、交易场所无匹配品种、禁用执行，以及无法支持的做空意图。


# %%
def classify_crypto_intent(row: dict) -> dict:
    # 中文说明
    # 构建审计记录，为所有未提交的情况标注原因。
    """Build the audit record and classify all non-submission outcomes."""
    symbol, intent = row["symbol"], row["intent"]
    record = {
        "symbol": symbol,
        "intent": intent,
        "p_up": row["p_up"],
        "p_down": row["p_down"],
        "p_flat": row["p_flat"],
        "ref_price": row["close"],
    }
    if intent == "flat":
        return record | {"status": "skipped_flat"}
    alpaca_pair = ALPACA_USD_PAIR.get(symbol)
    if alpaca_pair is None:
        return record | {
            "status": "signal_only",
            "reason": "no Alpaca USD-quoted spot listing",
        }
    record["alpaca_pair"] = alpaca_pair
    if intent == "short":
        record["status"] = "short_unsupported"
    elif not SUBMIT_PAPER_ORDERS:
        record["status"] = "dry_run"
    elif not HAS_ALPACA:
        record["status"] = "no_credentials"
    return record


# %% [markdown]
# 只有获授权的多头意图才会抵达经纪商；发布默认配置中的每条记录都会提前返回。


# %%
async def submit_crypto_intent(row: dict) -> dict:
    # 中文说明
    # 为一个加密资产意图生成计划，或提交相应订单。
    """Plan or submit one crypto intent."""
    record = classify_crypto_intent(row)
    if "status" in record:
        return record
    ref_price = float(record["ref_price"])
    quantity = round(NOTIONAL_PER_LEG_USD / ref_price, 6) if ref_price > 0 else 0.0
    try:
        order = await broker.submit_order_async(
            asset=record["alpaca_pair"],
            quantity=quantity,
            side=OrderSide.BUY,
        )
        record.update(
            status="submitted",
            qty=quantity,
            order_id=getattr(order, "id", None) or str(order),
        )
    except Exception as exc:
        record.update(status="submit_failed", error=repr(exc))
        logger.warning("Alpaca submit failed for %s: %s", record["symbol"], exc)
    return record


# %% [markdown]
# 仅在具备凭证且明确获准提交模拟订单时，才开启该场所的会话。


# %%
async def submit_basket(intents: list[dict]) -> list[dict]:
    # 中文说明
    # 在有明确生命周期边界的经纪商会话中处理整个预测横截面。
    """Process the full prediction cross-section with a bounded broker session."""
    if broker is not None:
        await broker.connect()
    try:
        return [await submit_crypto_intent(row) for row in intents]
    finally:
        if broker is not None:
            await broker.disconnect()


# %%
intents = predictions.to_dicts()
exec_results = run_async(submit_basket(intents))
if not SUBMIT_PAPER_ORDERS:
    assert all(record["status"] != "submitted" for record in exec_results)

status_counts: dict[str, int] = {}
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
    if "alpaca_pair" in r:
        extras.append(r["alpaca_pair"])
    if "qty" in r:
        extras.append(f"qty={r['qty']}")
    if "order_id" in r:
        extras.append(f"order={str(r['order_id'])[:16]}")
    if "error" in r:
        extras.append(r["error"][:60])
    extra = " ".join(extras)
    print(f"  {r['symbol']:<10} {r['intent']:<6} p_up={r['p_up']:.2f} → {r['status']:<20} {extra}")

# %% [markdown]
# 执行汇总将空仓意图、缺少映射、不支持现货做空、刻意空运行及凭证缺失逐一区分。它们需要操作员采取不同响应。发布模式下关闭了订单提交，因此不应出现任何 `submitted` 记录。

# %% [markdown]
# <a id="7-persist-run-json"></a>
#
# ## 7. 保存运行 JSON
#
# 每个周期的运行记录构成审计轨迹，包含模型指纹、参与预测的横截面，以及每个品种的执行处置结果。运行 JSON 保存在输出目录下，由 Git 忽略，并随部署循环持续累积。

# %%
print("\n" + "=" * 70)
print("STEP 7: PERSIST RUN")
print("=" * 70)

run_ts = datetime.now(UTC)
run = {
    "run_ts_utc": run_ts.isoformat(),
    "case_study": "crypto_perps_funding",
    "model_metadata": metadata,
    "data_plane": {
        "venue": "OKX",
        "instruments_requested": CASE_STUDY_UNIVERSE,
        "instruments_fetched": available_symbols,
        "coverage": coverage,
        "minimum_coverage": MIN_OKX_LIVE_COVERAGE,
        "instruments_scored": latest_features["symbol"].to_list(),
        "coverage_after_funding_freshness": fresh_coverage,
        "maximum_funding_age_hours": MAX_FUNDING_AGE_HOURS,
        "stale_funding": stale_funding.to_dicts(),
        "fetch_errors": [{"symbol": s, "error": e} for s, e in fetch_errors],
        "latest_bar_ts_utc": str(live_prices["timestamp"].max()),
        "candle_parser_audit": audit_frame.to_dicts(),
        "funding_parser_audit": funding_audit_frame.to_dicts(),
    },
    "execution_plane": {
        "venue": "Alpaca paper crypto",
        "credentials_present": HAS_ALPACA,
        "submit_enabled": SUBMIT_PAPER_ORDERS,
        "alpaca_supported_universe": list(ALPACA_USD_PAIR.keys()),
    },
    "predictions": predictions.to_dicts(),
    "execution": exec_results,
    "summary": {
        "n_symbols_predicted": len(predictions),
        "n_long": int((predictions["intent"] == "long").sum()),
        "n_short": int((predictions["intent"] == "short").sum()),
        "n_flat": int((predictions["intent"] == "flat").sum()),
        "status_counts": status_counts,
    },
}
run_path = RUNS_DIR / f"{run_ts.strftime('%Y%m%dT%H%M%SZ')}.json"
with open(run_path, "w") as f:
    json.dump(run, f, indent=2, default=str)
# 显示文字：运行记录已保存：`{display_path(run_path)}`
print(f"Run persisted: {display_path(run_path)}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **两个场所、两种职能、两类风险。** OKX 提供策略依赖的资金费率信号，Alpaca 模拟账户负责加密资产执行演练。笔记本分别显示两个通道的故障：OKX 没有回应与 Alpaca 缺少交易对，是不同的运维事件。
# 2. **研究资产池未必等于部署资产池。** 固定的教学映射把十一个永续合约对应到 Alpaca 模拟账户，其余八个仅记录信号。OKX 数据通道还会单独记录实时场所已下架的合约，覆盖低于声明下限时停止。此外，有些品种虽然还返回数据，也可能不再可用：按时点连接会在费率停止发布后继续延用最后一个值，因此需要相对八小时结算网格检查数据年龄，而不能只查空值。这三种缺口都是显式的部署输入。
# 3. **部署模型与研究模型分别拟合。** 数据和标签相同，但实时可计算的十三项特征形成了不同子集，代码路径也不同。研究端的超参数可以沿用，训练权重则不直接复用。
# 4. **现货与永续、USD 与 USDT 的差别确实影响执行。** Alpaca 模拟账户用 USD 交易加密现货，案例策略交易带资金费率收入的 USDT 报价永续合约。现货没有资金费率现金流；而模拟账户自动获得 USD、不会自动获得 USDT，手工入金前提交 USDT 交易对订单会因余额不足而失败。模拟执行用真实凭证检验实际经纪商会话机制，并不能忠实复现资金费率策略的损益。
# 5. **订单提交必须显式启用。** 生成发布结果时保留 `SUBMIT_PAPER_ORDERS=False`，记录各项演练结果，不连接 Alpaca。是否用模拟账户执行由操作员另外决定。
#
# **下一步**：`08_pipeline_verification.ipynb` 在流水线各阶段系统检验一致性；`10_safety_risk_demo.ipynb` 展示生产部署中会用来封装此循环的 SafeBroker 风控。
