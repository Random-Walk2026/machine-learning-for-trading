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
# <a id="information-driven-bars-beyond-time-sampling"></a>
#
# # 信息驱动柱线：超越按时间采样
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 用 AAPL 单个交易日的 ITCH 数据构建 §3.4 介绍的四类基本柱线（按时间、成交笔数、成交量和成交额），以及不平衡柱和游程柱这两类信息柱。比较不同柱线的统计性质（正态性、自相关），并绘制采样方法对比图。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本笔记本后，你将能够：
# - 使用 `ml4t.engineer.bars`（结合 Polars 向量化运算和 Numba）从原始逐笔成交构建成交笔数柱、成交量柱、成交额柱和不平衡柱。
# - 通过 JB 统计量和峰度的降幅，量化从时间柱改用成交量柱或成交额柱后，收益率分布向正态分布靠近了多少。
# - 对缺少主动方字段的 ITCH 数据应用 Lee–Ready 方法判定成交主动方，并比较用价格跳动检验和报价中点法判定方向后构建的不平衡柱。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# §3.4《采样的艺术：从逐笔数据到柱线》。本笔记本用 AAPL 单个交易日的 ITCH 数据完成该节讨论的采样比较。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# - 标准加载路径中须有 `01_itch_parser` 生成的 ITCH `P`/`A`/`F`/`D`/`X`/`E`/`C`/`U` 消息 Parquet 文件。Lee–Ready 小节会用这些消息即时重建限价订单簿。
#
# ---

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
# 中文说明
# 信息驱动柱线：用原始成交构建成交笔数柱、成交量柱、成交额柱及不平衡柱。
"""Information-Driven Bars — constructing tick, volume, dollar, and imbalance bars from raw trades."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from limit_orderbook import classify_trades_lee_ready

# ML4T Engineer 的柱线采样器。
from ml4t.engineer.bars import (
    DollarBarSampler,
    FixedTickImbalanceBarSampler,
    TickBarSampler,
    VolumeBarSampler,
)
from ml4t.engineer.bars.run import TickRunBarSampler
from scipy import stats

from data.equities.loader import load_nasdaq_itch
from utils import ML4T_PATH
from utils.paths import get_output_dir
from utils.style import COLORS, add_message_title, show_with_alt

# %% tags=["parameters"]
SYMBOL = "AAPL"
TRADING_DATE = "2020-01-30"
MAX_TRADES = 0  # 0 = all trades

# %%
# 统一 MAX_TRADES 参数，0 表示不限。
if MAX_TRADES == 0:
    MAX_TRADES = None

# %%
# 输入：标准数据位置中已解析的 ITCH 消息。
MESSAGE_DIR = load_nasdaq_itch(get_base_path=True)

# 输出：本笔记本生成的柱线。
OUTPUT_DIR = get_output_dir(3, "nasdaq_itch") / "bars"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _repo_relative(path: Path) -> Path:
    # 中文说明
    # 若路径位于仓库内，返回相对仓库根目录的路径，否则返回绝对路径。
    #
    # ``ML4T_DATA_PATH`` 可以指向任意位置，例如共享数据卷，或多个工作树共用同一份数据时的相邻检出目录。因此数据目录不一定在仓库中。
    """Path relative to the repo root, or absolute when it lives outside it.

    ``ML4T_DATA_PATH`` may point anywhere - a shared data volume, or a sibling
    checkout when several worktrees share one copy - so the data directory is not
    always under the repo.
    """
    try:
        return path.relative_to(ML4T_PATH)
    except ValueError:
        return path


# 尽可能输出仓库相对路径，便于在不同机器之间迁移。
# 显示文字：输入目录（消息）：`{_repo_relative(MESSAGE_DIR)}`
print(f"Input directory (messages): {_repo_relative(MESSAGE_DIR)}")
# 显示文字：柱线输出目录：`{_repo_relative(OUTPUT_DIR)}`
print(f"Output directory (bars): {_repo_relative(OUTPUT_DIR)}")

# 验证由 01_itch_parser 或 Rust 解析器生成的 ITCH 数据
assert MESSAGE_DIR.exists(), (
    f"Parsed ITCH data not found at {MESSAGE_DIR}.\n"
    "Run the ITCH pipeline first:\n"
    "  1. Download: uv run python data/equities/market/microstructure/nasdaq_itch_download.py\n"
    "  2. Parse:    Run 01_itch_parser.py (Section 4) or Rust parser (Section 6)"
)
msg_types = sorted([d.name for d in MESSAGE_DIR.iterdir() if d.is_dir()])
assert "P" in msg_types, f"Trade messages (P) not found in {MESSAGE_DIR}. Available: {msg_types}"
# 显示文字：可用消息类型：`{msg_types}`
print(f"\nAvailable message types: {msg_types}")

# %% [markdown]
# <a id="1-load-trade-data-from-itch"></a>
#
# ## 1. 从 ITCH 载入成交数据
#
# 使用 ITCH 中类型为 'P' 的成交消息。它们记录交易所实际发生的成交，为构建柱线提供原始逐笔序列。


# %%
def load_itch_trades(symbol: str, max_trades: int | None = None) -> pl.DataFrame:
    # 中文说明
    # 从 ITCH Parquet 文件载入成交消息，并按价格跳动检验判定方向。
    #
    # 参数：
    #     symbol：用于筛选的证券代码
    #     max_trades：按时间顺序最多返回的成交笔数
    #
    # ml4t.engineer.bars 模块需要：
    # - timestamp：日期时间列
    # - price：数值型价格
    # - volume：成交数量
    # - side：买方发起为 1，卖方发起为 -1
    #
    # ITCH 的 Trade（P）消息对*每笔*成交都给出 ``buy_sell_indicator='B'``。该字段表示原簿上非显示订单的方向，而非主动方，无法据此判断买卖主动方向。因此用**价格跳动检验**（Lee 与 Ready，1991）：上跳判为主动买入（+1），下跳判为主动卖出（-1），同价成交继承上一次非零变动方向。这种低成本方法的准确率约为 78%。§7 重建订单簿，用基于报价中点、准确率约 94% 的 Lee–Ready 方法分类，并比较两者。
    """Load trade messages from ITCH parquet files, tick-test classified.

    Args:
        symbol: Stock symbol to filter
        max_trades: Maximum (chronological) trades to return

    The ml4t.engineer.bars module expects:
    - timestamp: datetime column
    - price: numeric price
    - volume: trade size
    - side: 1 for buyer-initiated, -1 for seller-initiated

    ITCH Trade (P) messages carry ``buy_sell_indicator='B'`` for *every*
    execution — the field reflects the resting (non-displayed) order's side,
    not the aggressor, so it cannot signal direction. We therefore infer the
    aggressor with the **tick test** (Lee & Ready 1991): an uptick is
    buyer-initiated (+1), a downtick seller-initiated (-1), and a zero-tick
    inherits the previous non-zero direction. This is the cheap ~78%-accurate
    classifier; §7 reconstructs the LOB for the ~94%-accurate Lee-Ready
    quote-midpoint version and contrasts the two.
    """
    trade_dir = MESSAGE_DIR / "P"
    assert trade_dir.exists(), f"No trade data at {trade_dir}"

    # 使用惰性扫描和谓词下推，把筛选操作放到读取 Parquet 的环节，以节省内存。
    df = (
        pl.scan_parquet(trade_dir / "*.parquet")
        .filter(pl.col("stock") == symbol)
        .collect()
        # 跳动检验依赖先后路径，须按成交时间顺序分类。限制笔数时，也要选时间上最早的 N 笔，不能从 Parquet 的存储顺序中任意截取。
        .sort("timestamp")
        .with_columns((pl.col("price") / 10000).alias("price"))
    )
    if max_trades is not None:
        df = df.head(max_trades)

    # 跳动检验取价格变动的符号，同价则沿用上次方向。第一笔成交没有前一笔可比，默认归为买方发起。
    trades = (
        df.with_columns(
            pl.when(pl.col("price").diff() > 0)
            .then(1)
            .when(pl.col("price").diff() < 0)
            .then(-1)
            .otherwise(None)
            .alias("side")
        )
        .with_columns(pl.col("side").forward_fill().fill_null(1).cast(pl.Int64))
        .select(
            [
                pl.col("timestamp"),
                pl.col("price"),
                pl.col("shares").alias("volume"),
                pl.col("side"),
            ]
        )
    )

    n_buy = trades.filter(pl.col("side") == 1).height
    n_sell = trades.filter(pl.col("side") == -1).height
    # 显示文字：跳动检验分类：主动买 `{n_buy:,}` 笔，主动卖 `{n_sell:,}` 笔（卖方占 `{100 * n_sell / max(len(trades), 1):.1f}`%）
    print(
        f"Tick-test classification: {n_buy:,} buyer-initiated, {n_sell:,} seller-initiated "
        f"({100 * n_sell / max(len(trades), 1):.1f}% sells)"
    )

    return trades


# %% [markdown]
# **说明**：`classify_trades_lee_ready` 导入自本章的 `limit_orderbook` 模块。它与 `02_itch_lob_reconstruction` 共用订单簿重建逻辑，对订单池的跟踪方式一致，也能正确处理连续的替换（U）消息。

# %% [markdown]
# <a id="load-trades-and-classify-aggressor-side"></a>
#
# ### 载入成交并判断主动方
#
# 先将各柱线变量初始化为 `None`，以便在 ITCH 数据不可用时，后续单元仍能妥善处理。随后载入 `SYMBOL` 按跳动检验判定方向的成交流。

# %%
all_trades = None
trades = None
time_1m = None
tick_bars = None
volume_bars = None
dollar_bars = None
imbalance_bars = None
run_bars = None

if MESSAGE_DIR.exists():
    all_trades = load_itch_trades(SYMBOL, max_trades=MAX_TRADES)
    print(f"Symbol: {SYMBOL}")
    # 显示文字：交易日期：`{TRADING_DATE}`
    print(f"Trading Date: {TRADING_DATE}")
    # 显示文字：成交总笔数：`{len(all_trades):,}`
    print(f"Total trades: {len(all_trades):,}")

    if len(all_trades) > 0:
        # 显示文字：样本：
        print("\nSample:")
        print(all_trades.head(5))
        print("\nStats:")
        # 显示文字：价格范围：$`{all_trades['price'].min():.2f}` 至 $`{all_trades['price'].max():.2f}`
        print(f"  Price range: ${all_trades['price'].min():.2f} - ${all_trades['price'].max():.2f}")
        # 显示文字：总成交量：`{all_trades['volume'].sum():,.0f}` 股
        print(f"  Total volume: {all_trades['volume'].sum():,.0f} shares")
        # 显示文字：成交金额：$`{(all_trades['price'] * all_trades['volume']).sum():,.0f}`
        print(f"  Dollar volume: ${(all_trades['price'] * all_trades['volume']).sum():,.0f}")

# %% [markdown]
# 构建柱线时只使用常规交易时段。ITCH 时间戳表示自交易所当地午夜以来的纳秒数，不含时区标记。因此下面的窗口已使用交易所本地时间，无需转换；后续步骤也绝不能把这些时间戳当作 UTC。

# %%
if all_trades is not None and len(all_trades) > 0:
    start_time = pd.Timestamp(f"{TRADING_DATE} 09:30:00")
    end_time = pd.Timestamp(f"{TRADING_DATE} 16:00:00")

    trades = all_trades.filter(
        (pl.col("timestamp") >= start_time) & (pl.col("timestamp") <= end_time)
    ).sort("timestamp")  # 使用 group_by_dynamic 前必须排序。

    # 显示文字：常规交易时段的成交笔数：`{len(trades):,}`
    print(f"\nTrades in regular hours: {len(trades):,}")
    # 显示文字：已排除的盘前成交笔数：`{len(all_trades) - len(trades):,}`
    print(f"Pre-market trades excluded: {len(all_trades) - len(trades):,}")

# %% [markdown]
# <a id="2-create-all-bar-types-using-ml4tengineer"></a>
#
# ## 2. 使用 ml4t.engineer 创建各类柱线
#
# `ml4t.engineer.bars` 模块提供向量化的柱线构建方法：
# - **TickBarSampler**：每根柱线包含固定笔数的成交。
# - **VolumeBarSampler**：每根柱线对应固定总成交量。
# - **DollarBarSampler**：每根柱线对应固定美元成交额。
# - **FixedTickImbalanceBarSampler**：带符号成交笔数的不平衡超过固定阈值时收柱。这种方式较稳定，避免自适应反馈循环。
# - **TickRunBarSampler**：当同一方向成交的“游程”超过预期长度时收柱。
#
# 不平衡柱和游程柱依赖符号，每笔成交都必须有主动买卖标签。这里先使用载入时 §1 算出的**跳动检验**方向。§7 再以更准确的 Lee–Ready 报价中点法重建不平衡柱，并比较两者。

# %%
if trades is not None and len(trades) > 0:
    # 显示文字：正在用 ml4t.engineer 创建柱线……
    print("Creating bars using ml4t.engineer...")

    # 时间柱用 Polars 重采样，这是标准做法。
    time_1m = (
        trades.group_by_dynamic("timestamp", every="1m")
        .agg(
            [
                pl.col("price").first().alias("open"),
                pl.col("price").max().alias("high"),
                pl.col("price").min().alias("low"),
                pl.col("price").last().alias("close"),
                pl.col("volume").sum().alias("volume"),
                pl.len().alias("tick_count"),
            ]
        )
        .drop_nulls()
    )
    # 显示文字：时间柱（1 分钟）：`{len(time_1m):,}`
    print(f"Time bars (1-min): {len(time_1m):,}")

    # 成交笔数柱，每柱 100 笔。
    tick_sampler = TickBarSampler(ticks_per_bar=100)
    tick_bars = tick_sampler.sample(trades)
    # 显示文字：成交笔数柱（100 笔）：`{len(tick_bars):,}`
    print(f"Tick bars (100): {len(tick_bars):,}")

    # 成交量柱，每柱 10K 股。AAPL 拆股前的股价约为 $320。
    volume_sampler = VolumeBarSampler(volume_per_bar=10_000)
    volume_bars = volume_sampler.sample(trades)
    # 显示文字：成交量柱（10K 股）：`{len(volume_bars):,}`
    print(f"Volume bars (10K): {len(volume_bars):,}")

    # 成交额柱，每柱 $3M。按约 $320 的股价匹配阈值，以使柱数可比。
    dollar_sampler = DollarBarSampler(dollars_per_bar=3_000_000)
    dollar_bars = dollar_sampler.sample(trades)
    # 显示文字：成交额柱（$3M）：`{len(dollar_bars):,}`
    print(f"Dollar bars ($3M): {len(dollar_bars):,}")

# %% [markdown]
# <a id="imbalance-bars-close-on-a-fixed-signed-tick-threshold"></a>
#
# ### 带符号成交笔数的不平衡达到固定阈值时收柱
#
# 带符号的累计订单流跨过阈值时，一根成交笔数不平衡柱就结束：
#
# $$\theta_T = \sum_{t=1}^{T} b_t, \qquad b_t \in \{-1, +1\}, \qquad
# \text{close when } |\theta_T| \ge \tau.$$
#
# 我们选用**固定**阈值 $\tau$，而非自适应目标 $E[\theta_T] = E[T]\,\lvert 2P[b_t{=}1] - 1\rvert$。自适应形式会受自身柱线长度反馈的影响；若订单流持续偏向一侧，阈值会螺旋变化。这正是 §3.4 提醒的不稳定性，库也因此建议生产环境采用固定采样器。此外，带符号柱线必须确有双边成交：若消息流全为同一方向（例如未经跳动检验的原始 ITCH `buy_sell_indicator`），$\theta_T$ 将单调变化，不平衡柱会退化成普通成交笔数柱。因此先要求两个方向都出现过。

# %%
if trades is not None and len(trades) > 0:
    n_buy = trades.filter(pl.col("side") == 1).height
    n_sell = trades.filter(pl.col("side") == -1).height
    has_valid_sides = n_buy > 0 and n_sell > 0

    if has_valid_sides:
        imbalance_sampler = FixedTickImbalanceBarSampler(threshold=20)
        imbalance_bars = imbalance_sampler.sample(trades)
        # 显示文字：成交笔数不平衡柱：`{len(imbalance_bars):,}`
        print(f"Tick imbalance bars: {len(imbalance_bars):,}")
    else:
        # 显示文字：跳过不平衡柱（成交数据中的方向信息不足）
        print("Imbalance bars skipped (insufficient side attribution in trade data)")
        imbalance_bars = pl.DataFrame()

# %% [markdown]
# <a id="run-bars-close-when-one-side-sustains-a-directional-run"></a>
#
# ### 单侧方向性游程持续时结束一根游程柱
#
# 成交笔数游程柱跟踪累计买入与卖出游程中较长的一侧，记为 $\theta_T = \max\!\left(\sum b_t^{+},\, \sum b_t^{-}\right)$，超过预期游程长度时收柱。只有一侧占主导时才形成柱线，可用来标记持续单向的订单流。较小的 EWMA 衰减系数有助于保持自适应预期游程阈值稳定。

# %%
if trades is not None and len(trades) > 0 and has_valid_sides:
    try:
        run_sampler = TickRunBarSampler(
            expected_ticks_per_bar=50,  # 初始 E[T]
            alpha=0.001,  # 较小的 EWMA 衰减系数使自适应阈值保持稳定。
        )
        run_bars = run_sampler.sample(trades)
        # 显示文字：成交笔数游程柱：`{len(run_bars):,}`
        print(f"Tick run bars: {len(run_bars):,}")
    except Exception as e:
        # 显示文字：跳过游程柱（需要成交方向）：`{e}`
        print(f"Run bars skipped (requires trade direction): {e}")
        run_bars = pl.DataFrame()
elif trades is not None and len(trades) > 0:
    # 显示文字：跳过游程柱（成交数据中的方向信息不足）
    print("Run bars skipped (insufficient side attribution in trade data)")
    run_bars = pl.DataFrame()

# %% [markdown]
# <a id="3-compare-statistical-properties"></a>
#
# ## 3. 比较统计性质
#
# 比较影响机器学习模型表现的几项性质：
# - **收益率分布**：越接近正态越好。
# - **自相关**：越低越好，更接近独立同分布。
# - **异方差性**：方差越稳定越好。


# %%
def analyze_returns(bars: pl.DataFrame, bar_type: str) -> dict | None:
    # 中文说明
    # 分析一种柱线的收益率统计量。
    """Analyze return statistics for a bar type."""
    if "close" not in bars.columns or len(bars) < 10:
        return None

    # 转为 pandas 格式，供 SciPy 计算统计量。
    returns = bars["close"].pct_change().drop_nulls().to_numpy()

    if len(returns) < 10:
        return None

    # 正态性检验（Jarque–Bera）。
    jb_stat, jb_pval = stats.jarque_bera(returns)

    # 滞后 1 期的自相关。
    autocorr = np.corrcoef(returns[:-1], returns[1:])[0, 1] if len(returns) > 1 else 0

    return {
        "bar_type": bar_type,
        "n_bars": len(bars),
        "mean_return": np.mean(returns) * 100,
        "std_return": np.std(returns) * 100,
        "skewness": stats.skew(returns),
        "kurtosis": stats.kurtosis(returns),
        "jb_stat": jb_stat,
        "jb_pval": jb_pval,
        "autocorr_1": autocorr,
    }


# %%
if time_1m is not None:
    # 分析全部柱线类型。
    results = []

    bar_list = [
        (time_1m, "Time (1-min)"),
        (tick_bars, "Tick (100)"),
        (volume_bars, "Volume (10K)"),
        (dollar_bars, "Dollar ($3M)"),
        (imbalance_bars, "Imbalance"),
    ]
    # 若存在游程柱，则将其纳入。
    if run_bars is not None and len(run_bars) > 0:
        bar_list.append((run_bars, "Run"))

    for bars, name in bar_list:
        result = analyze_returns(bars, name)
        if result:
            results.append(result)

    stats_df = pd.DataFrame(results).set_index("bar_type")
    stats_df.round(4)

# %% [markdown]
# 上方参考表列出完整的矩统计量，其中最值得关注的是**超额峰度**。它在正态分布下为 0，数值越高，尾部越厚。下图直接展示该指标。
#
# | 指标 | 含义 | 较理想的值 |
# |--------|---------|--------------|
# | JB 统计量 | 偏离正态分布的程度 | 越低越好 |
# | 自相关（滞后 1 期） | 序列依赖 | 越接近 0 越好 |
# | 峰度 | 超额峰度，反映厚尾（0 = 正态） | 越低越好 |

# %% [markdown]
# <a id="volume-and-dollar-bars-trim-the-fat-tails-that-time-bars-leave-in"></a>
#
# ### 成交量柱和成交额柱削薄了时间柱留下的厚尾
#
# 依据市场活动而非钟点采样，会使收益率的峰度向高斯分布的基准靠拢。下图按超额峰度排列各类柱线，虚线标出正态分布的参考值 0。

# %%
if time_1m is not None:
    kurt = stats_df["kurtosis"].sort_values()
    bar_colors = [
        COLORS["copper"] if name == "Time (1-min)" else COLORS["blue"] for name in kurt.index
    ]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(kurt.index, kurt.to_numpy(), color=bar_colors, alpha=0.9)
    ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=1, label="Normal (0)")
    # 显示文字：各类柱线的日内收益率超额峰度
    # 显示文字：`{SYMBOL}` 各类柱线的日内收益率超额峰度，`{TRADING_DATE}`
    add_message_title(
        ax,
        "Intraday return excess kurtosis by bar type",
        subtitle=f"{SYMBOL} intraday return excess kurtosis by bar type, {TRADING_DATE}",
    )
    # 显示文字：柱线类型
    ax.set_xlabel("Bar type")
    # 显示文字：超额峰度（0 = 正态）
    ax.set_ylabel("Excess kurtosis (0 = normal)")
    ax.legend()
    plt.xticks(rotation=20, ha="right")
    # 显示文字：每种柱线一根柱，显示日内收益率超额峰度，从左至右由低到高排列。零处虚线是正态分布的参考值，最右侧的时间柱以对比色突出。
    show_with_alt(
        fig,
        "A vertical bar chart of intraday return excess kurtosis with one bar per bar type, sorted from lowest at the left to highest at the right, and a dashed reference line at zero marking the normal distribution. The rightmost bar, for time bars, is highlighted in a contrasting colour.",
    )

# %% [markdown]
# <a id="4-visualize-return-distributions"></a>
#
# ## 4. 绘制收益率分布

# %%
if time_1m is not None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    bar_types = [
        (time_1m, "Time (1-min)"),
        (tick_bars, "Tick (100)"),
        (volume_bars, "Volume (10K)"),
        (dollar_bars, "Dollar ($3M)"),
        (imbalance_bars, "Imbalance"),
    ]

    for i, (bars, name) in enumerate(bar_types):
        ax = axes[i]
        if "close" in bars.columns and len(bars) > 10:
            returns = bars["close"].pct_change().drop_nulls().to_numpy() * 100
            returns = returns[(returns > -2) & (returns < 2)]  # 截去离群值。

            if len(returns) > 5:
                ax.hist(returns, bins=50, density=True, alpha=0.7, color=COLORS["blue"])

                # 叠加拟合的正态分布，作为直观的正态性参照。
                x = np.linspace(returns.min(), returns.max(), 100)
                # 显示文字：拟合的正态分布
                ax.plot(
                    x,
                    stats.norm.pdf(x, returns.mean(), returns.std()),
                    color=COLORS["amber"],
                    linewidth=2,
                    label="Fitted normal",
                )

            ax.set_title(name)
            # 显示文字：单根柱线收益率（%）
            ax.set_xlabel("Bar return (%)")
            # 显示文字：密度
            ax.set_ylabel("Density")
            ax.legend()

    # 隐藏空的子图。
    axes[5].axis("off")

    # 显示文字：`{SYMBOL}` 各类柱线的日内收益率分布，已截去尾端
    plt.suptitle(
        f"{SYMBOL} intraday return distribution by bar type, tails clipped",
        fontsize=14,
    )
    # 显示文字：每种柱线对应一幅图，以密度直方图展示其收益率，并叠加拟合的正态曲线。横轴为百分比收益率，截去尾端方便比较各组分布的中心部分。
    show_with_alt(
        fig,
        "A grid of panels, one per bar type, each a histogram of that sampler's bar returns as a density with a fitted normal curve drawn over it. The horizontal axis is the bar return as a percentage, clipped at the tails so the centre of each distribution is comparable across panels.",
    )

# %% [markdown]
# <a id="5-bar-duration-analysis"></a>
#
# ## 5. 分析柱线的持续时间
#
# 信息驱动柱线的时间跨度可变，交易活跃时更快形成，市场平静时较慢。

# %%
if tick_bars is not None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    bar_types = [
        (tick_bars, "Tick (100)"),
        (volume_bars, "Volume (10K)"),
        (dollar_bars, "Dollar ($3M)"),
        (imbalance_bars, "Imbalance"),
    ]

    for i, (bars, name) in enumerate(bar_types):
        ax = axes[i // 2, i % 2]

        # 计算相邻柱线之间的时长。
        timestamps = bars["timestamp"].to_numpy()
        if len(timestamps) > 1:
            durations = np.diff(timestamps).astype("timedelta64[s]").astype(float)

            ax.plot(
                range(len(durations)),
                durations,
                color=COLORS["blue"],
                alpha=0.6,
                linewidth=0.6,
            )
            # 显示文字：平均：`{np.mean(durations):.1f}` 秒
            ax.axhline(
                np.mean(durations),
                color=COLORS["amber"],
                linestyle="--",
                label=f"Mean: {np.mean(durations):.1f}s",
            )

            # 显示文字：`{name}` 柱线持续时间
            ax.set_title(f"{name} bar duration")
            # 显示文字：柱线序号（按时间顺序）
            ax.set_xlabel("Bar index (chronological)")
            # 显示文字：持续时间（秒）
            ax.set_ylabel("Duration (seconds)")
            ax.legend()

    # 显示文字：`{SYMBOL}` 各类柱线的持续时间，`{TRADING_DATE}`
    plt.suptitle(
        f"{SYMBOL} bar duration by bar type, {TRADING_DATE}",
        fontsize=14,
    )
    # 显示文字：每类柱线一幅图，横轴以时间顺序排列该交易时段中的柱线，纵轴为形成每根柱线所需的秒数。因此图上展示的是按时间排列的序列。各面板内的水平虚线及其标注给出该采样器的平均时长。
    show_with_alt(
        fig,
        "A grid of panels, one per bar type, each plotting how long a bar took to fill in seconds against the bar's position in the session, so the series runs chronologically rather than as a distribution. A dashed horizontal line in each panel marks that sampler's mean duration and is labelled with it.",
    )

# %% [markdown]
# <a id="6-buysell-volume-decomposition"></a>
#
# ## 6. 成交量分解为主动买入与主动卖出
#
# ml4t.engineer 的采样器依据逐笔 `side` 标签分别累计买入量和卖出量。**ITCH 的 Trade（P）消息没有真实主动方向**；本数据中每笔成交的 `buy_sell_indicator` 字段一律为 'B'。因此，下面的分解依赖 §1 的**跳动检验**。这是推断而非交易所标签，`15_itch_lee_ready` 通过与场所自带的标签对比，衡量这种推断有多准。
#
# 更准确的选项：
# - **Lee–Ready 算法**：用成交价与报价中点比较（见下文 §7）。
# - **订单匹配**：跟踪执行时哪侧簿上挂单被扣减。
# - **DataBento MBO+MBP-1**：使用含真实成交方向字段的标准化数据。

# %%
if volume_bars is not None and "buy_volume" in volume_bars.columns:
    # 检查买卖方向是否确有变化。
    volume_bars_pd = volume_bars.to_pandas()
    has_sell_volume = volume_bars_pd["sell_volume"].sum() > 0

    if has_sell_volume:
        # 计算范围为 [-1, 1] 的带符号不平衡。buy_volume/sell_volume 是无符号 uint32，必须在相减前转为浮点数，否则卖出占优的每根柱线都会因下溢而得到约 2^32 的数。
        buy_v = volume_bars_pd["buy_volume"].astype("float64")
        sell_v = volume_bars_pd["sell_volume"].astype("float64")
        volume_bars_pd["imbalance"] = (buy_v - sell_v) / (buy_v + sell_v)

        # 显示文字：平均不平衡：`{volume_bars_pd['imbalance'].mean():.4f}`
        print(f"Mean imbalance: {volume_bars_pd['imbalance'].mean():.4f}")
        # 显示文字：不平衡标准差：`{volume_bars_pd['imbalance'].std():.4f}`
        print(f"Std imbalance: {volume_bars_pd['imbalance'].std():.4f}")
    else:
        # 显示文字：ITCH 的 Trade（P）消息不提供主动方向；所有
        print("ITCH Trade (P) messages do not provide aggressor direction: all")
        # 显示文字：成交的 buy_sell_indicator='B'。§7 将展示 Lee–Ready 分类
        print("trades show buy_sell_indicator='B' uniformly. See §7 for Lee-Ready")
        # 显示文字：如何使用限价订单簿的报价中点判断方向。
        print("classification using the LOB midpoint.")

# %%
if volume_bars is not None and "buy_volume" in volume_bars.columns:
    if volume_bars_pd["sell_volume"].sum() > 0:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 不平衡随时间的变化。
        ax = axes[0]
        bar_colors = [
            COLORS["positive"] if x > 0 else COLORS["negative"] for x in volume_bars_pd["imbalance"]
        ]
        ax.bar(
            range(len(volume_bars_pd)),
            volume_bars_pd["imbalance"],
            color=bar_colors,
            alpha=0.7,
            width=1.0,
        )
        ax.axhline(0, color=COLORS["neutral"], linewidth=0.6)
        # 显示文字：按顺序排列的各根柱线订单流不平衡
        ax.set_title("Order-flow imbalance per bar, in sequence")
        # 显示文字：柱线序号（按时间顺序）
        ax.set_xlabel("Bar index (chronological)")
        # 显示文字：（买入量 − 卖出量）/ 总成交量
        ax.set_ylabel("(Buy - Sell) / total volume")

        # 不平衡与收益率。
        ax = axes[1]
        volume_bars_pd["return"] = volume_bars_pd["close"].pct_change()
        ax.scatter(
            volume_bars_pd["imbalance"].iloc[:-1],
            volume_bars_pd["return"].iloc[1:] * 100,
            alpha=0.3,
            s=5,
            color=COLORS["blue"],
        )
        ax.axhline(0, color=COLORS["neutral"], linewidth=0.6)
        ax.axvline(0, color=COLORS["neutral"], linewidth=0.6)
        # 显示文字：本根柱线的不平衡与下一根柱线的收益率
        ax.set_title("Bar imbalance against the following bar's return")
        # 显示文字：柱线 t 的不平衡
        ax.set_xlabel("Imbalance at bar t")
        # 显示文字：柱线 t+1 的收益率（%）
        ax.set_ylabel("Return at bar t+1 (%)")

        # 显示文字：`{SYMBOL}` 的成交量柱订单流（跳动检验方向，`{TRADING_DATE}`）
        plt.suptitle(
            f"{SYMBOL} volume-bar order flow (tick-test sides, {TRADING_DATE})",
            fontsize=14,
        )
        # 显示文字：左图按柱线序号绘制每根柱线的订单流不平衡，零线上方为绿色、下方为红色。右图以每根柱线为一个点，将其不平衡与下一根柱线的收益配对，两个坐标轴都标出零值参考线。
        show_with_alt(
            fig,
            "Two panels. The left is a bar chart of each bar's order-flow imbalance in sequence, green above the zero line and red below, against bar index. The right scatters that same imbalance against the return over the following bar, one point per bar, with reference lines at zero on both axes.",
        )

# %% [markdown]
# <a id="7-lee-ready-trade-classification"></a>
#
# ## 7. Lee–Ready 成交方向分类
#
# ITCH `P` 消息不含主动方向，因此需要推断。**Lee–Ready** 规则依次应用两项检验，`15_itch_lee_ready` 将它们与交易场所自己的主动方标签对照评分。
#
# **报价检验**（主要方法）：
# - 将成交价与最优买卖报价的中点比较。
# - 成交价 > 中点 → 买方发起。
# - 成交价 < 中点 → 卖方发起。
#
# **价格跳动检验**（在中点成交时的后备方法）：
# - 相对上一笔成交上跳 → 买。
# - 下跳 → 卖。
# - 同价成交 → 沿用最近的跳动方向。
#
# **为什么跳动检验前面要有报价检验？** 大多数相邻成交价格相同。对这些交易，跳动检验没有新信息，只能沿用上次方向。一旦判错，在价格再次变化前，后续每一笔同价成交都会继承这一错误，所以误差并不独立。报价检验则能直接依据当时报价作判断。
#
# 为此必须重建每笔成交时的订单簿状态，完整的簿面状态机见 `02_itch_lob_reconstruction`。

# %%
# Lee–Ready 分类需要重建订单簿，所以比跳动检验慢。
lee_ready_trades = None
lee_ready_imbalance_bars = None

if MESSAGE_DIR.exists():
    # 显示文字：正在重建订单簿，以报价中点判断成交方向……
    print("Reconstructing LOB state to classify trades by quote midpoint...")

    try:
        # 使用本章 limit_orderbook 模块共用的 classify_trades_lee_ready，限制在常规交易时段（美东时间上午 9:30 至下午 4:00）。
        from datetime import datetime

        start_time = datetime.strptime(f"{TRADING_DATE} 09:30:00", "%Y-%m-%d %H:%M:%S")
        end_time = datetime.strptime(f"{TRADING_DATE} 16:00:00", "%Y-%m-%d %H:%M:%S")

        lee_ready_trades = classify_trades_lee_ready(
            itch_dir=MESSAGE_DIR,
            symbol=SYMBOL,
            start_time=start_time,
            end_time=end_time,
        )

        # 将 'shares' 改名为 'volume'，以兼容 ImbalanceBarSampler。
        if lee_ready_trades is not None and len(lee_ready_trades) > 0:
            lee_ready_trades = lee_ready_trades.rename({"shares": "volume"})

    except Exception as e:
        # 显示文字：Lee–Ready 分类失败：`{e}`
        print(f"Lee-Ready classification failed: {e}")
        # 显示文字：此步骤需要完整 ITCH 数据（A、D、E、X、P 消息）。
        print("This requires complete ITCH data (A, D, E, X, P messages).")

# %%
if lee_ready_trades is not None and len(lee_ready_trades) > 0:
    # 用 Lee–Ready 分类结果构建不平衡柱。
    usable = lee_ready_trades.filter(pl.col("side") != 0)
    if len(usable) > len(lee_ready_trades) * 0.5:
        # 显示文字：正在使用 Lee–Ready 分类构建成交笔数不平衡柱……
        print("\nBuilding tick imbalance bars with Lee-Ready classification...")
        # 与 §2 的跳动检验不平衡柱使用同一采样器（固定阈值=20），以确保下面比较的是分类方法的差异，采样分组方式相同。
        imb_sampler = FixedTickImbalanceBarSampler(threshold=20)
        lee_ready_imbalance_bars = imb_sampler.sample(lee_ready_trades)
        # 显示文字：Lee–Ready 不平衡柱：`{len(lee_ready_imbalance_bars):,}`
        print(f"Lee-Ready Imbalance bars: {len(lee_ready_imbalance_bars):,}")

        # 与按价格跳动检验分类的不平衡柱比较。
        if imbalance_bars is not None:
            # 显示文字：分类方法对比：
            print("\nClassification method comparison:")
            # 显示文字：跳动检验不平衡柱：`{len(imbalance_bars):,}`
            print(f"Tick-test imbalance bars: {len(imbalance_bars):,}")
            print(f"Lee-Ready imbalance bars: {len(lee_ready_imbalance_bars):,}")

            # 比较 JB 统计量。
            from scipy import stats as sp_stats

            def jb_stat(bars):
                closes = bars["close"].to_numpy()
                returns = np.diff(np.log(closes))
                return sp_stats.jarque_bera(returns)[0]

            tick_jb = jb_stat(imbalance_bars) if len(imbalance_bars) > 30 else None
            lr_jb = (
                jb_stat(lee_ready_imbalance_bars) if len(lee_ready_imbalance_bars) > 30 else None
            )

            if tick_jb and lr_jb:
                # Jarque–Bera 越低表示越接近正态。列出两者，让差异直接可见。
                diff = abs(lr_jb - tick_jb)
                closer = "Lee-Ready" if lr_jb < tick_jb else "Tick-test"
                # 显示文字：Jarque–Bera（越低越接近正态）：
                print("\nJarque-Bera (lower = closer to normal):")
                print(f"  Tick-test: {tick_jb:.1f}")
                print(f"  Lee-Ready: {lr_jb:.1f}")
                # 显示文字：差值：`{diff:.1f}`（较接近正态的是 `{closer}`）
                print(f"  Difference: {diff:.1f} (closer to normal: {closer})")

# %% [markdown]
# <a id="8-intraday-pattern-analysis"></a>
#
# ## 8. 日内模式分析
#
# ITCH 数据覆盖整个交易日，可以观察柱线形成过程的日内规律。

# %%
if tick_bars is not None and len(tick_bars) > 0:
    # 添加小时列。
    tick_bars_pd = tick_bars.to_pandas()
    tick_bars_pd["hour"] = tick_bars_pd["timestamp"].dt.hour

    # 统计每小时形成的柱数。
    bars_per_hour = tick_bars_pd.groupby("hour").size()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 每小时柱数。
    ax = axes[0]
    bars_per_hour.plot(kind="bar", ax=ax, color=COLORS["blue"], alpha=0.9)
    # 显示文字：每小时形成的成交笔数柱
    ax.set_title("Tick bars formed per hour")
    # 显示文字：小时（美东时间）
    ax.set_xlabel("Hour (ET)")
    # 显示文字：成交笔数柱数量
    ax.set_ylabel("Number of tick bars")
    ax.set_xticklabels([f"{h}:00" for h in bars_per_hour.index], rotation=45)

    # 每小时成交量。
    ax = axes[1]
    volume_per_hour = tick_bars_pd.groupby("hour")["volume"].sum()
    volume_per_hour.plot(kind="bar", ax=ax, color=COLORS["amber"], alpha=0.9)
    # 显示文字：分时段的成交量
    ax.set_title("Traded volume by time of day")
    ax.set_xlabel("Hour (ET)")
    # 显示文字：成交量（股）
    ax.set_ylabel("Volume (shares)")
    ax.set_xticklabels([f"{h}:00" for h in volume_per_hour.index], rotation=45)

    # 显示文字：`{SYMBOL}` 日内各时段的柱线形成与成交量，`{TRADING_DATE}`
    plt.suptitle(
        f"{SYMBOL} bar formation and traded volume by time of day, {TRADING_DATE}",
        fontsize=14,
    )
    # 显示文字：两幅柱状图并排，横轴均为交易时段的小时。左图统计每小时形成的成交笔数柱数量，右图汇总相同时段的成交股数。
    show_with_alt(
        fig,
        "Two bar charts side by side against hour of the trading session. The left counts the tick bars formed in each hour; the right sums the shares traded in the same hours.",
    )

    # 显示文字：日内 U 形：开盘时集中处理隔夜信息，第一小时活动密集；收盘时会有再平衡与收盘市价单（MOC）带来的订单流。
    print(
        "Intraday U-shape: the opening hour concentrates activity as overnight "
        "information is processed, and the close draws rebalancing and MOC flow."
    )

# %% [markdown]
# <a id="9-save-results"></a>
#
# ## 9. 保存结果

# %%
if time_1m is not None:
    # 保存柱线数据。
    bar_outputs = [
        (time_1m, "time_1m"),
        (tick_bars, "tick_100"),
        (volume_bars, "volume_10k"),
        (dollar_bars, "dollar_3m"),
        (imbalance_bars, "imbalance_tick"),
        (lee_ready_imbalance_bars, "imbalance_lee_ready"),
    ]
    for bars, name in bar_outputs:
        if bars is not None and len(bars) > 0:
            output_file = OUTPUT_DIR / f"{SYMBOL}_{name}_bars.parquet"
            bars.write_parquet(output_file)
            print(f"Saved: {output_file.name}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# <a id="bar-type-selection-guidelines"></a>
#
# ### 如何选择柱线类型
#
# | 柱线类型 | 适用情形 | 优点 | 局限 |
# |----------|----------|------|------|
# | **时间柱** | 按时钟对齐 | 简单、通用 | 每柱信息量不等 |
# | **成交笔数柱** | 订单流分析 | 每柱成交笔数相同 | 忽略成交规模 |
# | **成交量柱** | 按活跃度采样 | 按成交量加权 | 时间间隔不规则 |
# | **成交额柱** | 衡量经济活动 | 计入价格影响 | 计算较复杂 |
# | **不平衡柱** | 知情交易 | 捕捉信号 | 对参数敏感 |
#
# <a id="where-trade-direction-comes-from"></a>
#
# ### 成交方向从哪里来
#
# | 来源 | 含义 | 前提 |
# |--------|------------|---------------|
# | 交易场所自己的标签 | 直接记录哪方跨价差 | 行情源必须发布，如 DataBento MBO 或 CME FIX |
# | Lee–Ready | 比较成交价与报价推断方向 | 逐笔成交还需配合重建的订单簿 |
# | 单独的跳动检验 | 根据最近一次价格变动推断 | 只需成交价 |
#
# 这个次序比任何准确率数值更重要。交易场所自有标签是记录，后两者是估计；已有记录时，无需推断。两种估计中，报价检验依据成交当时的报价，而跳动检验依据成交之前的变化。当最近一次价格变化与成交价相对中点的位置给出相反方向，两者就会分歧。例如，某笔成交虽然上跳却仍低于中点，跳动检验判为买，报价检验判为卖。最常见的例子是同价成交：跳动检验没有新信息可读，只能沿用上次判断。
#
# `15_itch_lee_ready` 在同一组成交上比较三种方法，并报告差距。
#
# <a id="itch-data-advantages"></a>
#
# ### ITCH 数据的优点
#
# 1. **覆盖完整交易日**：包含全天所有股票的所有消息。
# 2. **消息级粒度**：可见每次新增、撤单和委托成交。
# 3. **免费样本**：纳斯达克提供研究用样本文件。
# 4. **可应用 Lee–Ready**：可重建订单簿以判断成交方向。
#
# <a id="ml4tengineer-bar-library"></a>
#
# ### ml4t.engineer 柱线库
#
# 1. **向量化**：在上述比较中，Polars/Numba 每秒处理 10,000 行以上。
# 2. **买卖方向跟踪**：柱线输出内置订单流分解。
# 3. **统一 API**：成交笔数、成交量、成交额和不平衡柱使用相同接口。
# 4. **类型标注与测试**：全库有类型提示，并有库的测试套件覆盖。
#
# ---
#
# **参考文献**：López de Prado, M. (2018). *Advances in Financial Machine Learning*（《金融机器学习进阶》）。Wiley。
