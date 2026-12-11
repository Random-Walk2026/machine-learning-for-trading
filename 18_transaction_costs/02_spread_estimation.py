# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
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
# <a id="spread-estimation-from-market-data"></a>
#
# # 从市场数据估计买卖价差
#
# **Docker 镜像**：`ml4t`
#
# **买卖价差**是卖方愿意接受的最低价与买方当前愿付的最高价之差。必须立即成交的订单需要跨越价差，相对买卖报价的中间价付出约半个价差。对多数策略而言，这是最大的一项交易成本。只有具备报价数据才能直接观察价差，而大多数历史数据集只包含每日开盘价、最高价、最低价、收盘价和成交量。
#
# 两种经典估计器仅凭这些日线数据就能推算价差。本笔记本实现了这两种方法，先用 NASDAQ-100 的实际报价核验估计结果，再将两种方法用于六个市场的日线面板。这六个面板中，只有 NASDAQ-100 有报价可供核验，其余五个只能得到估计值。各市场采用相同的方法，因此可以比较估计器的输出，但不能将其等同于实际观察到的成本。
#
# **学习目标：**
# - 用 Corwin–Schultz 估计器根据每日最高价和最低价估计价差，并说明该方法假设这两个极值通常分别在哪一侧报价上成交。
# - 用 Roll 估计器根据相邻两期收益率的协方差估计价差，并说明何时该协方差无法再提供估计所需的信息。
# - 对照实际报价检验估计器，分别考察它能否按价差大小给标的正确*排序*、能否准确估计价差*水平*，并报告两项结果。
# - 比较不同采样频率的面板前，先将它们按统一的日频汇总。
# - 识别因计量单位不同而无法直接比较的两个成本数值，并说明各自需要补充哪些信息。
#
# **对应章节：** 第 18 章第 18.3 节。
#
# **前置条件：** 能访问六套 OHLCV 数据集，并获准使用包含市场微观结构字段的 NASDAQ-100 成分股分钟线数据。

# %%
# 中文说明
# 从市场数据估计价差，并按适当的计量单位验证结果。
"""Spread estimation from market data with unit-aware validation."""

import logging

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from _cost_analysis import corwin_schultz_spread, roll_spread
from IPython.display import Markdown, display

from data import (
    load_cme_futures,
    load_crypto_perps,
    load_etfs,
    load_fx_pairs,
    load_macro,
    load_nasdaq100_bars,
    load_sp500_daily_bars,
)
from utils.paths import get_case_study_source_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# %% tags=["parameters"]
MAX_SYMBOLS = 50
NQ100_SYMBOLS = 12
NQ100_START_DATE = "2021-10-01"
NQ100_END_DATE = "2021-12-31"
CS_WINDOW = 20
ROLL_WINDOW = 20

# %% [markdown]
# 各参数的作用如下：
#
# - `MAX_SYMBOLS` 限定六个跨资产面板各自纳入多少工具。每个面板保留最活跃的标的，因为若工具交易稀少，估计器衡量的主要是两次成交之间的空档。
# - `NQ100_SYMBOLS` 限定纳斯达克 100 验证样本的标的数。十二只是小样本，验证部分会明确相关系数是按这十二个点算出的，避免让读者高估精确度。
# - `NQ100_START_DATE` 与 `NQ100_END_DATE` 限定验证所用季度。带报价的分钟数据须经授权且体积较大，一个季度已经能比较估计结果与实际报价；更长窗口会改变样本，不会改变此处的教学重点。
# - `CS_WINDOW` 与 `ROLL_WINDOW` 都取 20 个交易日，约一个交易月。两个估计器均对噪声较大的分期统计量求平均，所以窗口需要权衡反应速度与平滑噪声的程度。较短窗口能更快跟踪价差扩大，但估计更不稳定。

# %% [markdown]
# <a id="1-two-ohlcv-estimators"></a>
#
# ## 1. 两种 OHLCV 估计器
#
# Corwin–Schultz 估计器从日内极值通常出现在哪里出发：最高价多为按卖价成交，最低价多为按买价成交，因此高低价区间中既含一次完整价差，也含真实价格运动。波动随区间长度变化，价差则不随之扩张，比较单日和两日的区间就能将两者分离。对相邻两期：
#
# $$
# \beta = \mathbb{E}\left[\sum_{j=1}^{2}
# \ln\left(\frac{H_j}{L_j}\right)^2\right], \qquad
# \gamma = \mathbb{E}\left[
# \ln\left(\frac{H_{[1,2]}}{L_{[1,2]}}\right)^2\right].
# $$
#
# 价差估计由下式得到：
#
# $$
# \alpha = \frac{\sqrt{2\beta}-\sqrt{\beta}}{3-2\sqrt{2}}
# -\sqrt{\frac{\gamma}{3-2\sqrt{2}}}, \qquad
# \widehat{S}_{CS}=\frac{2(e^\alpha-1)}{1+e^\alpha}.
# $$
#
# 若某天价格波动淹没了价差，$\alpha$ 可能降到零以下，意味着算出的价差为负，这类估计被截断为零。推导与实证验证见 Corwin, S. A. 与 Schultz, P.，《A Simple Way to Estimate Bid-Ask Spreads from Daily High and Low Prices》（从每日高低价估计买卖价差的简便方法），*Journal of Finance* 67(2)，719–760。

# %% [markdown]
# Roll 估计器出发点不同。假如股票真实价值不变，买卖订单随机到达，成交价就会在买价与卖价间来回跳动，即**买卖价反弹**。仅此交替就能使相邻收益出现负相关。反过来，观察到的负协方差有多大，就可以推算要有多宽的价差才能由这种反弹解释。共享实现使用百分比收益，因此输出的是相对价差：
#
# $$
# r_t=\frac{P_t}{P_{t-1}}-1, \qquad
# \widehat{S}_{Roll}=2\sqrt{-\operatorname{Cov}(r_t,r_{t-1})}.
# $$
#
# 实际收益还会反映真实的价格发现，它在较短期限内可能呈正相关，抵消买卖价反弹。若算出的协方差为正，根号项无定义，估计便设为零。这是此样本中估计器的前提可能不再成立的第一个迹象。见 Roll, R.，《A Simple Implicit Measure of the Effective Bid-Ask Spread in an Efficient Market》（有效市场中实际买卖价差的简易隐含度量），*Journal of Finance* 39(4)，1127–1139。

# %% [markdown]
# <a id="2-a-regular-session-quote-benchmark"></a>
#
# ## 2. 正常交易时段的报价基准
#
# 只有先了解估计器在真值可核查时表现如何，才知道是否值得使用。纳斯达克 100 分钟线含有每分钟收盘时的买价与卖价，因此可在这个市场直接观察价差，并用它评估两种估计器。
#
# 比较前需要做好两件事。首先，原始微观结构数据有意绕过加载器的正常交易时段过滤，因此在选取资产或汇总日线之前，必须恢复美东时间 09:30–16:00 的交易时段。隔夜及盘前分钟的价差远宽得多，可能主导平均值。其次，成交面板应与报价面板分开。如果某分钟只因报价错误被剔除，不能因此丢掉同一分钟内创下当日最高或最低价的一笔有效成交。


# %%
def load_nq_microstructure() -> tuple[pl.LazyFrame, pl.LazyFrame, pl.LazyFrame]:
    # 中文说明
    # 加载纳斯达克 100 分钟线的原始面板、正常交易时段面板和有效报价面板。
    """Load raw, regular-session, and valid-quote NASDAQ-100 minute panels."""
    raw = load_nasdaq100_bars(
        start_date=NQ100_START_DATE,
        end_date=NQ100_END_DATE,
        include_microstructure=True,
        lazy=True,
    ).select(
        "timestamp",
        "symbol",
        "volume",
        "close_bid_price",
        "close_ask_price",
        "high_trade_price",
        "low_trade_price",
        "first_trade_price",
        "last_trade_price",
    )
    hour = pl.col("timestamp").dt.hour()
    minute = pl.col("timestamp").dt.minute()
    regular = raw.filter(((hour > 9) | ((hour == 9) & (minute >= 30))) & (hour < 16))
    valid_quotes = (
        regular.filter(
            pl.col("close_bid_price").is_not_null()
            & pl.col("close_ask_price").is_not_null()
            & (pl.col("close_bid_price") > 0)
            & (pl.col("close_ask_price") > pl.col("close_bid_price"))
            & (pl.col("volume").fill_null(0) > 0)
        )
        .with_columns(
            midpoint=(pl.col("close_bid_price") + pl.col("close_ask_price")) / 2,
            quoted_spread=pl.col("close_ask_price") - pl.col("close_bid_price"),
        )
        .with_columns(quoted_spread_rel=pl.col("quoted_spread") / pl.col("midpoint"))
    )
    return raw, regular, valid_quotes


# %% [markdown]
# <a id="select-a-descriptive-liquid-sample"></a>
#
# ### 选取用于描述的高流动性样本
#
# 按整个季度的成交量对标的排序，相当于用窗口结束时才获得的信息决定哪些证券在窗口起点入选。在这里目的只是描述一组流动性较好的大盘股，因此可以采用这种方式。回测则不能这样做，因为策略会提前知道一个当时无人能够选出的资产范围。

# %%
raw_nq_lf, regular_nq_lf, quote_nq_lf = load_nq_microstructure()

if NQ100_SYMBOLS > 0:
    top_symbols = (
        regular_nq_lf.group_by("symbol")
        .agg(pl.col("volume").sum())
        .sort("volume", descending=True)
        .head(NQ100_SYMBOLS)
        .collect()["symbol"]
        .to_list()
    )
    raw_nq_lf = raw_nq_lf.filter(pl.col("symbol").is_in(top_symbols))
    regular_nq_lf = regular_nq_lf.filter(pl.col("symbol").is_in(top_symbols))
    quote_nq_lf = quote_nq_lf.filter(pl.col("symbol").is_in(top_symbols))

# %% [markdown]
# <a id="account-for-every-minute-the-filters-remove"></a>
#
# ### 逐项核对被过滤的每一分钟
#
# 上述各个筛选条件都会删除记录。如果不统计被删除的行数，基准可能在不知不觉中改变口径。下表各项合计等于原始行数，因此每类剔除都可见。报价筛选排除无报价、买价非正、无成交的分钟，以及两种表明报价簿过期或异常的情况：**锁定报价**指买价等于卖价，**交叉报价**指买价高于卖价。这两种异常盘口都不能按所示方式实际执行，因而不代表真实交易成本。

# %%
raw_rows = raw_nq_lf.select(pl.len()).collect().item()
regular_rows = regular_nq_lf.select(pl.len()).collect().item()
valid_quote_rows = quote_nq_lf.select(pl.len()).collect().item()
regular_keys = regular_nq_lf.select(pl.struct("symbol", "timestamp").n_unique()).collect().item()

quote_integrity = pl.DataFrame(
    {
        "population": [
            "Selected raw minutes",
            "Outside regular session",
            "Regular-session minutes",
            "Invalid/locked/zero-volume quotes",
            "Valid quote minutes",
            "Duplicate keys",
        ],
        "rows": [
            raw_rows,
            raw_rows - regular_rows,
            regular_rows,
            regular_rows - valid_quote_rows,
            valid_quote_rows,
            regular_rows - regular_keys,
        ],
    }
)
quote_integrity

# %% [markdown]
# <a id="aggregate-trades-and-quotes-independently"></a>
#
# ### 分开汇总成交与报价
#
# 估计器所用日线由正常时段内全部有成交的分钟构建：最高、最低价分别为当日最高、最低成交价，开盘收盘分别取首笔、末笔成交。用来检验它的基准只取报价有效的分钟，以各分钟成交量为权重计算相对价差。这样，没有多少人交易时挂出的宽价差，权重低于真正有大量成交跨越的宽价差。最后按证券代码和日期连接两者，只保留同时有日线和基准报价的日期。

# %%
nq_trade_daily = (
    regular_nq_lf.filter(
        pl.col("high_trade_price").is_not_null()
        & pl.col("low_trade_price").is_not_null()
        & (pl.col("low_trade_price") > 0)
    )
    .with_columns(date=pl.col("timestamp").dt.date())
    .sort(["symbol", "timestamp"])
    .group_by(["date", "symbol"])
    .agg(
        high=pl.col("high_trade_price").max(),
        low=pl.col("low_trade_price").min(),
        open=pl.col("first_trade_price").drop_nulls().first(),
        close=pl.col("last_trade_price").drop_nulls().last(),
        volume=pl.col("volume").fill_null(0).sum(),
    )
    .filter(
        pl.col("open").is_not_null()
        & pl.col("close").is_not_null()
        & (pl.col("high") > pl.col("low"))
    )
    .collect()
)

# %% tags=["results"]
nq_quote_daily = (
    quote_nq_lf.with_columns(date=pl.col("timestamp").dt.date())
    .group_by(["date", "symbol"])
    .agg(
        quoted_close_spread=(
            (pl.col("quoted_spread_rel") * pl.col("volume")).sum() / pl.col("volume").sum()
        ),
        quote_minutes=pl.len(),
    )
    .collect()
)

nq_daily = nq_trade_daily.join(nq_quote_daily, on=["date", "symbol"], how="inner").sort(
    ["symbol", "date"]
)
if nq_daily.is_empty():
    raise ValueError("No regular-session NASDAQ-100 symbol-days remain after quote validation.")

median_quote_bps = nq_daily["quoted_close_spread"].median() * 10_000
# 显示文字：基准包含 **`{len(nq_daily):,}` 个“证券－交易日”观测**，覆盖 **`{nq_daily['symbol'].n_unique()}` 只证券**。以成交量加权的分钟收盘报价价差，其中位数为 **`{median_quote_bps:.1f}` 个基点**。
display(
    Markdown(
        f"The benchmark contains **{len(nq_daily):,} symbol-days** across "
        f"**{nq_daily['symbol'].n_unique()} symbols**. Its median volume-weighted minute-close "
        f"quoted spread is **{median_quote_bps:.1f} bps**."
    )
)

# %% [markdown]
# <a id="3-estimating-one-symbol-at-a-time"></a>
#
# ## 3. 按证券分别估计
#
# 两个估计器都回看历史：Corwin–Schultz 同时读取昨日与今日的高低价区间，Roll 计算今天和昨天收益的协方差。在逐证券堆叠的面板上，一家公司的第一天前面紧挨着另一家公司的最后一天。若不设防，移位会将两家公司的收益配在一起，滚动窗口也会跨越这个接缝求平均。用 `over("symbol")` 包住整个表达式，能让移位和滚动运算都在各证券边界重新开始。


# %%
def estimate_spreads(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 为每只证券单独加入 Corwin–Schultz 和 Roll 相对价差估计。
    """Add symbol-isolated Corwin-Schultz and Roll relative-spread estimates."""
    return df.sort(["symbol", "timestamp"]).with_columns(
        cs_spread=corwin_schultz_spread(pl.col("high"), pl.col("low"), window=CS_WINDOW).over(
            "symbol"
        ),
        roll_spread_est=roll_spread(pl.col("close"), window=ROLL_WINDOW).over("symbol"),
    )


# %%
nq_estimator_input = nq_daily.select(
    pl.col("date").cast(pl.Datetime).alias("timestamp"),
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quoted_close_spread",
)
nq_estimated = estimate_spreads(nq_estimator_input).filter(
    pl.col("cs_spread").is_not_null()
    & pl.col("roll_spread_est").is_not_null()
    & pl.col("quoted_close_spread").is_not_null()
)
if nq_estimated.is_empty():
    raise ValueError("The configured windows leave no matched NASDAQ-100 observations.")

nq_validation = (
    nq_estimated.group_by("symbol")
    .agg(
        quoted_bps=pl.col("quoted_close_spread").median() * 10_000,
        cs_bps=pl.col("cs_spread").median() * 10_000,
        roll_bps=pl.col("roll_spread_est").median() * 10_000,
    )
    .sort("quoted_bps")
)
if len(nq_validation) < 2:
    raise ValueError("At least two symbols are required for validation metrics.")

# %% [markdown]
# <a id="separate-getting-the-order-right-from-getting-the-level-right"></a>
#
# ### 将排序的对错与绝对水平的准确性分开
#
# 估计器的用途有两类，可能分别失效。它可以正确地给工具**排序**，让实际价差更宽的证券也获得较宽的估计，足以在两个候选标的之间选择。它也可以估准**水平**，这才足以在回测中将数值直接从收益中扣除。下面使用四项指标区分这两种能力，均先对每只证券取中位数，使每只证券只占一个观测：
#
# - 估计值与报价价差之间的 **Pearson $r$** 描述两者的相对变化关系，用于考察排序；它不随尺度变化，因而不能判断水平准不准。
# - **平均绝对误差**表示估计值与报价价差之间通常相差多少个基点。
# - **偏差**是带符号误差的平均值；正值表示估计器给出的价差比实际报价宽。
# - **相对恒等线的 $R^2$** 即 $1-\sum(y-\hat y)^2/\sum(y-\bar y)^2$，按 45 度恒等线评估，而不以重新拟合的直线为基准。只要估计比直接使用基准均值更偏离真值，就会得到负值，很容易暴露水平失准。它并非上述相关系数的平方。


# %%
def compute_validation_metrics(validation: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 按各证券中位数，分别计算两种估计器的关联性和相对恒等线的准确性。
    """Compute association and identity-line accuracy for both estimators, over symbol medians."""
    observed = validation["quoted_bps"].to_numpy()
    rows = []
    for column, estimator in (("cs_bps", "Corwin-Schultz"), ("roll_bps", "Roll")):
        estimated = validation[column].to_numpy()
        mask = np.isfinite(observed) & np.isfinite(estimated)
        y, y_hat = observed[mask], estimated[mask]
        sst = np.sum((y - y.mean()) ** 2)
        rows.append(
            {
                "estimator": estimator,
                "pearson_r": np.corrcoef(y, y_hat)[0, 1],
                "identity_r2": 1 - np.sum((y - y_hat) ** 2) / sst,
                "mae_bps": np.mean(np.abs(y - y_hat)),
                "bias_bps": np.mean(y_hat - y),
            }
        )
    return pl.DataFrame(rows)


# %% tags=["results"]
validation_metrics = compute_validation_metrics(nq_validation)
metric_rows = {row["estimator"]: row for row in validation_metrics.to_dicts()}
cs_metrics = metric_rows["Corwin-Schultz"]
roll_metrics = metric_rows["Roll"]

# 显示文字：将 `{len(nq_estimated):,}` 个匹配的“证券－交易日”先按证券取中位数，所以下面四项指标都基于 **`{len(nq_validation)}` 个点**。Corwin–Schultz 的 Pearson $r=`{cs_metrics['pearson_r']:.2f}`$，平均绝对误差为 **`{cs_metrics['mae_bps']:.1f}` 个基点**，偏差为 **`{cs_metrics['bias_bps']:+.1f}` 个基点**。Roll 的 $r=`{roll_metrics['pearson_r']:.2f}`$，平均绝对误差为 **`{roll_metrics['mae_bps']:.1f}` 个基点**，偏差为 **`{roll_metrics['bias_bps']:+.1f}` 个基点**。二者相对恒等线的 $R^2$ 分别为 **`{cs_metrics['identity_r2']:.1f}`** 和 **`{roll_metrics['identity_r2']:.1f}`**。点数这样少，单靠相关系数能说明的问题有限；旁边几个水平误差指标仍可直接解读，因为对这份样本的偏差作描述不需要抽样推断。
display(
    Markdown(
        f"The {len(nq_estimated):,} matched symbol-days reduce to one median per symbol, so all "
        f"four measures below are computed over **{len(nq_validation)} points**. Corwin-Schultz "
        f"has Pearson $r={cs_metrics['pearson_r']:.2f}$, MAE **{cs_metrics['mae_bps']:.1f} bps**, "
        f"and bias **{cs_metrics['bias_bps']:+.1f} bps**. Roll has "
        f"$r={roll_metrics['pearson_r']:.2f}$, MAE **{roll_metrics['mae_bps']:.1f} bps**, and bias "
        f"**{roll_metrics['bias_bps']:+.1f} bps**. Their identity-line $R^2$ values are "
        f"**{cs_metrics['identity_r2']:.1f}** and **{roll_metrics['identity_r2']:.1f}**. A "
        "correlation on that few points is a weak reading on its own; the level measures beside it "
        "are not, because they need no sampling argument to be interpreted."
    )
)

# %% [markdown]
# <a id="estimated-versus-quoted-spreads"></a>
#
# ### 估计价差与报价价差
#
# 每只证券一个点，横轴为报价价差，纵轴为估计价差。校准完全准确时，所有点都应落在 45 度虚线上；线上的点若向上偏，表示估得比报价更宽，向下偏则估得更窄。两幅子图使用相同坐标范围，因此可以直观看哪种估计偏离线更远。

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True, sharey=True)
plot_specs = (
    (axes[0], "cs_bps", "Corwin-Schultz", COLORS["blue"]),
    (axes[1], "roll_bps", "Roll", COLORS["amber"]),
)
limit = 1.08 * max(
    nq_validation["quoted_bps"].max(),
    nq_validation["cs_bps"].max(),
    nq_validation["roll_bps"].max(),
)

for ax, column, estimator, color in plot_specs:
    ax.scatter(
        nq_validation["quoted_bps"],
        nq_validation[column],
        color=color,
        alpha=0.75,
        s=28,
    )
    ax.plot([0, limit], [0, limit], color=COLORS["neutral"], linestyle="--", linewidth=1)
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    # 显示文字：收盘时报价价差（基点）
    ax.set_xlabel("Quoted close spread (bps)")
    # 显示文字：估计价差（基点）
    ax.set_ylabel("Estimated spread (bps)")
    # 显示文字：`{estimator}` 估计与报价价差的比较，每只证券一个点
    # 显示文字：纳斯达克 100 分钟面板；虚线表示完全一致，两图使用相同坐标范围
    add_message_title(
        ax,
        f"{estimator} estimate against quoted spread, one point per symbol",
        subtitle="NASDAQ-100 minute panel; the dashed line is exact agreement, both panels "
        "on the same limits",
    )

# 显示文字：两幅上下排列的散点图比较估计价差与报价价差，坐标轴相同，每只证券一个点，对角虚线表示完全一致。所有报价价差都压在靠近纵轴的窄小范围，因此两片点云都紧贴左边缘且明显高于对角线。Roll 点云在纵轴上延伸的高度是 Corwin–Schultz 的数倍。
show_with_alt(
    fig,
    "Two stacked scatter panels of estimated against quoted spread, one point per symbol, on "
    "identical axes with a dashed diagonal marking exact agreement. Every quoted spread is "
    "compressed against the vertical axis, so both clouds hug the left edge and sit well above "
    "the diagonal; the Roll cloud reaches several times higher up the axis than the "
    "Corwin-Schultz one.",
)

# %% [markdown]
# 本例采用的报价价差反映的是每分钟收盘时市场展示的买卖报价。**有效价差**衡量实际成交价相对中间价的偏离，**已实现价差**衡量价格随后变化后流动性提供者实际保留多少，两者均不同于报价价差。足以推动市场的订单可能支付更多，挂单并被动成交则可能支付更少。

# %% [markdown]
# <a id="4-a-frequency-aligned-cross-asset-map"></a>
#
# ## 4. 在统一频率下绘制跨资产分布
#
# 两种估计器都是按行计数：20 行在日线上约为一个月，在 8 小时 K 线上约为一周。因此，比较不同市场前应先将所有面板放到共同的日度网格上。加密资产与资金费结算对齐的 8 小时 K 线在应用任何窗口前先汇总为 UTC 日历日，其余面板本身都是日频。


# %%
def keep_top_symbols(df: pl.DataFrame, symbol_col: str) -> pl.DataFrame:
    # 中文说明
    # 在含成交量的面板中，按全样本成交情况限制为流动性较好的子集。
    """Restrict a volume-bearing panel to a full-sample liquid subset."""
    if MAX_SYMBOLS <= 0:
        return df
    top = (
        df.group_by(symbol_col)
        .agg(pl.col("volume").mean())
        .sort("volume", descending=True)
        .head(MAX_SYMBOLS)[symbol_col]
        .to_list()
    )
    return df.filter(pl.col(symbol_col).is_in(top))


# %% [markdown]
# 加密永续合约连续交易，没有可作为日界的交易时段收盘。采用 UTC 日历日，是因为资金费 K 线已经与其对齐，而且任何读者都能复现这个边界。日开盘取第一根 K 线的开盘价，最高价取全天最高，最低价取全天最低，收盘取最后一根的收盘价，成交量则将三根相加。


# %%
def aggregate_crypto_daily(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 将与资金费结算对齐的加密资产 K 线，按 UTC 日历日汇总为 OHLCV。
    """Aggregate funding-aligned crypto bars to UTC calendar-day OHLCV."""
    return (
        df.with_columns(day=pl.col("timestamp").dt.date())
        .sort(["symbol", "timestamp"])
        .group_by(["symbol", "day"])
        .agg(
            open=pl.col("open").first(),
            high=pl.col("high").max(),
            low=pl.col("low").min(),
            close=pl.col("close").last(),
            volume=pl.col("volume").sum(),
        )
        .rename({"day": "timestamp"})
        .with_columns(pl.col("timestamp").cast(pl.Datetime))
        .sort(["symbol", "timestamp"])
    )


# %% [markdown]
# <a id="assemble-the-six-panels"></a>
#
# ### 准备六个面板
#
# 期货合约会到期，因此连续期货价格序列需要将前后相继的合约拼接起来，并通过乘法因子**向后复权**，避免换月接缝表现为跳价。两种估计器都能在这种复权序列上使用：Corwin–Schultz 读取高低价之比，共同因子会约掉；Roll 读取百分比收益，而这种调整的目的正是保留收益变化。成交量不做调整，只用于确定保留哪些产品。

# %%
datasets: dict[str, pl.DataFrame] = {}
datasets["ETFs"] = keep_top_symbols(load_etfs(), "symbol")

crypto_8h = keep_top_symbols(load_crypto_perps(frequency="8h"), "symbol")
datasets["Crypto Perps"] = aggregate_crypto_daily(crypto_8h)

datasets["CME Futures"] = (
    keep_top_symbols(load_cme_futures(tenors=[0]), "product")
    .rename({"session_date": "timestamp", "product": "symbol"})
    .with_columns(
        pl.col("adj_open").alias("open"),
        pl.col("adj_high").alias("high"),
        pl.col("adj_low").alias("low"),
        pl.col("adj_close").alias("close"),
    )
    .select("timestamp", "symbol", "open", "high", "low", "close", "volume")
)

# %%
fx = load_fx_pairs(frequency="daily")
if MAX_SYMBOLS > 0:
    fx_symbols = fx["symbol"].unique().sort().head(MAX_SYMBOLS).to_list()
    fx = fx.filter(pl.col("symbol").is_in(fx_symbols))
datasets["FX Pairs"] = fx

sp500 = load_sp500_daily_bars()
if "timestamp" not in sp500.columns:
    raise ValueError("S&P 500 loader must provide canonical timestamp keys.")
datasets["S&P 500 Equities"] = keep_top_symbols(sp500, "symbol").select(
    "timestamp", "symbol", "open", "high", "low", "close", "volume"
)

datasets["NASDAQ-100"] = nq_estimator_input.select(
    "timestamp", "symbol", "open", "high", "low", "close", "volume"
)

# %% [markdown]
# <a id="what-each-panel-actually-contains"></a>
#
# ### 各面板实际包含什么？
#
# 先读这张表，再看后面的图。由于授权数据集和公开数据集的起止日期各不相同，六个面板覆盖的历史时期也不同。此外，各面板共采用了三种不同的方法筛选高流动性标的。因此，图中任意两行的价差估计水平之差，部分反映了两个样本的差异。读者可以借助这张表判断，所见差距中有多大一部分可能来自样本差异。

# %%
inventory_rows = []
for asset_class, panel in datasets.items():
    inventory_rows.append(
        {
            "asset_class": asset_class,
            "frequency": "daily",
            "start": str(panel["timestamp"].min())[:10],
            "end": str(panel["timestamp"].max())[:10],
            "rows": len(panel),
            "symbols": panel["symbol"].n_unique(),
            "selection": "full-sample liquid subset"
            if asset_class not in {"FX Pairs", "NASDAQ-100"}
            else ("alphabetical subset" if asset_class == "FX Pairs" else "validation subset"),
        }
    )

panel_inventory = pl.DataFrame(inventory_rows).sort("asset_class")
panel_inventory

# %% [markdown]
# <a id="estimate-symbol-level-spreads"></a>
#
# ### 在证券层面估计价差
#
# 现在按证券逐一将同样的两个表达式应用到各个日度面板。只有纳斯达克 100 面板有报价可供核验，其余五个的结果都只是估计器的输出，第 3 节已经展示这些数字可能与实际观察到的价差相差多远。
#
# 两种估计器都可能返回恰好为零，但原因不同：Corwin–Schultz 在窗口内波动淹没价差、导致 $\alpha$ 为负时截断为零；Roll 在收益协方差为正时返回零。零并非测得真实价差为零，只表示估计器无法把价差与价格波动分开。因此在估计水平旁还记录这种情况出现的频率。如果一列大多是零，其中位数说明的是估计器的表现，而非市场价差。

# %% tags=["results"]
spread_results = []
clamp_rows = []
for asset_class, panel in datasets.items():
    estimated = estimate_spreads(panel).filter(
        pl.col("cs_spread").is_not_null() | pl.col("roll_spread_est").is_not_null()
    )
    clamp_rows.append(
        {
            "asset_class": asset_class,
            "sessions": len(estimated),
            "cs_zero_share": estimated.select((pl.col("cs_spread") == 0).mean()).item(),
            "roll_zero_share": estimated.select((pl.col("roll_spread_est") == 0).mean()).item(),
        }
    )
    spread_results.append(
        estimated.group_by("symbol")
        .agg(
            cs_bps=pl.col("cs_spread").median() * 10_000,
            roll_bps=pl.col("roll_spread_est").median() * 10_000,
        )
        .with_columns(asset_class=pl.lit(asset_class))
    )

all_spreads = pl.concat(spread_results)
clamp_summary = pl.DataFrame(clamp_rows)
spread_summary = (
    all_spreads.group_by("asset_class")
    .agg(
        symbols=pl.col("symbol").n_unique(),
        cs_median=pl.col("cs_bps").median(),
        cs_p25=pl.col("cs_bps").quantile(0.25),
        cs_p75=pl.col("cs_bps").quantile(0.75),
        roll_median=pl.col("roll_bps").median(),
    )
    .join(clamp_summary, on="asset_class")
    .sort("cs_median")
)

most_clamped = clamp_summary.sort("cs_zero_share", descending=True).row(0, named=True)
largest_cs = spread_summary.sort("cs_median", descending=True).row(0, named=True)
# 显示文字：频率对齐后的图涵盖 **`{len(all_spreads)}` 项证券层面估计**。Corwin–Schultz 中位数最高的是**`{largest_cs['asset_class']}`（`{largest_cs['cs_median']:.1f}` 个基点）**。在另一端，Corwin–Schultz 在 **`{most_clamped['asset_class']}`** 的 **`{most_clamped['cs_zero_share']:.0%}`** 交易日返回恰好为零，因此该市场的中位数为零，不能据此判断其真实价差。
display(
    Markdown(
        f"The aligned map contains **{len(all_spreads)} symbol-level estimates**. The largest "
        f"median Corwin-Schultz output is **{largest_cs['asset_class']} "
        f"({largest_cs['cs_median']:.1f} bps)**. At the other end, Corwin-Schultz returns exactly "
        f"zero on **{most_clamped['cs_zero_share']:.0%}** of "
        f"**{most_clamped['asset_class']}** sessions, so that market's median is zero and says "
        "nothing about its spread."
    )
)

# %% [markdown]
# <a id="estimator-choice-changes-the-level-and-sometimes-there-is-no-level"></a>
#
# ### 估计水平因方法而异，有时根本得不到可用水平
#
# 上图在同一样本上展示两种估计器，用线连接各自的中位数，以便直接看到差距。穿过 Corwin–Schultz 标记的线段是该市场证券估计的四分位距，表示市场内标的之间差别有多大，并非置信区间。
#
# 要解读上图还需要看下图，那里显示每种估计器在各市场返回零的频率。若占比较高，则上图的标记主要反映截断，而不是一项碰巧很小的可靠价差估计。

# %%
summary_pd = spread_summary.to_pandas()
y = np.arange(len(summary_pd))
fig, (ax, ax_zero) = plt.subplots(
    2,
    1,
    figsize=FIGSIZE["dual_v"],
    gridspec_kw={"height_ratios": [2, 1]},
)

for idx, row in summary_pd.iterrows():
    ax.hlines(
        y[idx],
        row["cs_median"],
        row["roll_median"],
        color=COLORS["silver_muted"],
        linewidth=2,
        zorder=1,
    )
    # 显示文字：Corwin–Schultz 中位数与四分位距
    ax.errorbar(
        row["cs_median"],
        y[idx],
        xerr=[
            [max(row["cs_median"] - row["cs_p25"], 0)],
            [max(row["cs_p75"] - row["cs_median"], 0)],
        ],
        fmt="o",
        color=COLORS["blue"],
        capsize=3,
        label="Corwin-Schultz median and IQR" if idx == 0 else None,
        zorder=3,
    )
    # 显示文字：Roll 中位数
    ax.scatter(
        row["roll_median"],
        y[idx],
        marker="s",
        color=COLORS["amber"],
        label="Roll median" if idx == 0 else None,
        zorder=3,
    )

ax.set_yticks(y, summary_pd["asset_class"])
ax.set_xlim(left=0)
# 显示文字：估计的相对价差（基点）
ax.set_xlabel("Estimated relative spread (bps)")
ax.set_ylabel("")
# 显示文字：各市场 Corwin–Schultz 与 Roll 价差估计的中位数
# 显示文字：对高流动性日频样本使用 20 个交易日窗口；连线连接两种方法的中位数
add_message_title(
    ax,
    "Corwin-Schultz and Roll median spread estimates by market",
    subtitle="20-session windows on daily liquid samples; lines connect paired medians",
)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)

bar_height = 0.38
ax_zero.barh(
    y - bar_height / 2,
    summary_pd["cs_zero_share"],
    height=bar_height,
    color=COLORS["blue"],
    label="Corwin-Schultz",
)
ax_zero.barh(
    y + bar_height / 2,
    summary_pd["roll_zero_share"],
    height=bar_height,
    color=COLORS["amber"],
    label="Roll",
)
ax_zero.set_yticks(y, summary_pd["asset_class"])
ax_zero.set_xlim(0, 1)
# 显示文字：估计器返回零的交易日比例
ax_zero.set_xlabel("Share of sessions the estimator returned zero")
# 显示文字：各市场两种估计器返回零的交易日比例
# 显示文字：零表示窗口内波动掩盖了价差，并非市场价差为零
add_message_title(
    ax_zero,
    "Share of sessions each estimator returned zero, by market",
    subtitle="A zero means the window's volatility hid the spread, not that the spread was zero",
)
# 显示文字：上图每行一个市场，圆点表示 Corwin–Schultz 中位数，方块表示 Roll 中位数，两点以线连接。每行 Roll 都在右侧，有些相距几乎贯穿整个子图。下图用成对水平柱表示两种估计器返回零的频率。ETF 和标普 500 两行的 Corwin–Schultz 柱几乎铺满全宽，其余市场较短；Roll 各市场的柱长则大致相同。
show_with_alt(
    fig,
    "Upper panel: one row per market with a circle for the Corwin-Schultz median, a square for "
    "the Roll median, and a line joining them; Roll sits to the right on every row, sometimes "
    "by the width of the panel. Lower panel: paired horizontal bars of how often each "
    "estimator returned zero. The Corwin-Schultz bar is near the full width on the ETF and "
    "S&P 500 rows and shorter on each remaining market, while the Roll bars are all much the "
    "same length.",
)

# %% [markdown]
# <a id="5-which-configured-costs-are-even-spreads"></a>
#
# ## 5. 配置里的哪些成本才是价差？
#
# 本笔记本估计的价差只有一个明确含义：以价格比例计量、完成一次往返交易所对应的完整价差。九个案例各有一项成本假设，却几乎没有直接记录这个量。有些记录的是在价差之外另收的费用；有些是已经包含价差、佣金与冲击的综合成本；还有些按每股多少美元或每合约几个最小变动单位记录，未给出价格前，不能当成任何比例。
#
# 下方分类器读取每个案例 `costs:` 块内实际存在的键来判定每行，所以修改配置后表格也会更新。


# %%
def classify_cost_units(costs: dict) -> tuple[str, bool, str]:
    # 中文说明
    # 返回成本块所声明的单位、它是否为基点表示的完整价差，以及还缺少什么信息。
    """Return the unit a costs block states, whether it is a spread in bps, and what is missing."""
    if "spread_bps" in costs:
        return (
            "spread in bps, as a range per pair class",
            False,
            "one rate per pair, and whether the range is a half or a full spread",
        )
    if "fee_schedule" in costs:
        return (
            "exchange fee in bps per side",
            False,
            "a spread; the configured figure is a fee charged on top of one",
        )
    if "round_trip_cost_bps" in costs:
        return (
            "all-in round trip in bps",
            False,
            "the spread's share of an all-in figure that also holds commission and impact",
        )
    if "per_leg_cost_bps_range" in costs:
        return (
            "all-in cost per leg in bps, as a range",
            False,
            "the spread's share of the range, and a point inside it",
        )
    if costs.get("model") == "per_share_plus_spread":
        return (
            "USD per share commission plus a USD half spread",
            False,
            "the share price, to turn dollars into a fraction of it",
        )
    if "commission_per_contract" in costs:
        return (
            "USD per contract plus a spread counted in ticks",
            False,
            "each product's tick size and price, to turn ticks into a fraction",
        )
    if isinstance(costs.get("components"), dict):
        return (
            "percent of option premium, bps of hedge notional, and per-contract fees",
            False,
            "a single cost base; the components are quoted against three different ones",
        )
    return ("unrecognized", False, "a rule for this schema")


# %%
case_studies = [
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

cost_rows = []
for case_study in case_studies:
    setup_path = get_case_study_source_dir(case_study) / "config" / "setup.yaml"
    if not setup_path.exists():
        raise FileNotFoundError(f"Missing required setup: {case_study}")
    costs = yaml.safe_load(setup_path.read_text()).get("costs", {})
    if not costs:
        raise ValueError(f"Missing costs configuration: {case_study}")
    native_unit, is_spread_bps, missing = classify_cost_units(costs)
    cost_rows.append(
        {
            "case_study": case_study,
            "native_representation": native_unit,
            "is_full_spread_bps": "Yes" if is_spread_bps else "No",
            "still_needed": missing,
        }
    )

cost_inventory = pl.DataFrame(cost_rows)
unrecognized = cost_inventory.filter(pl.col("native_representation") == "unrecognized")
if not unrecognized.is_empty():
    raise ValueError(f"Unclassified cost schemas: {unrecognized['case_study'].to_list()}")
cost_inventory

# %% tags=["results"]
comparable_count = cost_inventory.filter(pl.col("is_full_spread_bps") == "Yes").height
# 显示文字：程序已读取并分类全部 **`{len(cost_inventory)}`** 份配置，其中 **`{comparable_count}`** 份直接以基点给出完整价差。每行 `still_needed` 列列出必须补齐什么，才能将案例成本假设与本笔记本估计放到同一尺度比较。
display(
    Markdown(
        f"All **{len(cost_inventory)}** configurations were read and classified, and "
        f"**{comparable_count}** of them state a full spread in basis points. Each row's "
        "`still_needed` column names what would have to be supplied before that case study's cost "
        "assumption and this notebook's estimate could be placed on the same axis."
    )
)

# %% [markdown]
# <a id="6-does-the-estimate-move-with-market-stress"></a>
#
# ## 6. 估计值是否随市场压力变化？
#
# 将成本假设固定为单一数值，会把平静期与危机日同等对待，这正是第 18.3 节讨论的问题。VIX 是衡量市场压力的标准指标：它从期权价格中提取市场对标普 500 接下来一个月波动率的预期，以年化百分点报价，因此很适合用作划分市场状态的条件变量。
#
# 下方四种状态按 VIX 整段历史的四分位数划定，也就是说边界使用了所有观测，包括之后才会出现的观测。这适用于描述历史。若策略需要在某一天当场判断自身所处状态，这种做法就会使用未来信息。
#
# 解读本节时还要注意：Corwin–Schultz 读取高低价区间，价格变动更大时，该区间自然会变宽。所以下文现象中可能有一部分只是估计器响应波动率，并非价差自身扩大。第 3 节的报价基准能够区分两者，但仅覆盖一个市场的一个季度。

# %%
vix = (
    load_macro(series=["vixcls"])
    .select(
        pl.col("timestamp").cast(pl.Date),
        pl.col("vixcls").alias("vix"),
    )
    .filter(pl.col("vix").is_not_null())
    .sort("timestamp")
)
vix_q = tuple(vix["vix"].quantile(q) for q in (0.25, 0.50, 0.75))

etf_with_spreads = estimate_spreads(datasets["ETFs"]).filter(pl.col("cs_spread").is_not_null())
etf_vix = (
    etf_with_spreads.join(
        vix,
        left_on=pl.col("timestamp").cast(pl.Date),
        right_on="timestamp",
        how="inner",
    )
    .with_columns(cs_bps=pl.col("cs_spread") * 10_000)
    .with_columns(
        vix_regime=pl.when(pl.col("vix") < vix_q[0])
        .then(pl.lit("Q1 (Low)"))
        .when(pl.col("vix") < vix_q[1])
        .then(pl.lit("Q2"))
        .when(pl.col("vix") < vix_q[2])
        .then(pl.lit("Q3"))
        .otherwise(pl.lit("Q4 (High)"))
    )
)

# %% tags=["results"]
regime_order = {"Q1 (Low)": 1, "Q2": 2, "Q3": 3, "Q4 (High)": 4}
regime_summary = (
    etf_vix.group_by("vix_regime")
    .agg(
        mean_bps=pl.col("cs_bps").mean(),
        positive_share=(pl.col("cs_bps") > 0).mean(),
        mean_when_positive_bps=pl.col("cs_bps").filter(pl.col("cs_bps") > 0).mean(),
        observations=pl.len(),
    )
    .with_columns(order=pl.col("vix_regime").replace_strict(regime_order))
    .sort("order")
)

low_regime = regime_summary.filter(pl.col("vix_regime") == "Q1 (Low)")
high_regime = regime_summary.filter(pl.col("vix_regime") == "Q4 (High)")
low_mean, high_mean = low_regime["mean_bps"].item(), high_regime["mean_bps"].item()
low_share, high_share = (
    low_regime["positive_share"].item(),
    high_regime["positive_share"].item(),
)
low_level, high_level = (
    low_regime["mean_when_positive_bps"].item(),
    high_regime["mean_when_positive_bps"].item(),
)
# 显示文字：全样本 VIX 的三个分界值为 **`{vix_q[0]:.1f}`**、**`{vix_q[1]:.1f}`** 与 **`{vix_q[2]:.1f}`**。ETF 的 Corwin–Schultz 平均输出从最平静四分位组的 **`{low_mean:.2f}` 个基点**，升至压力最大组的 **`{high_mean:.2f}` 个基点**。这并非因为估计器更常得到结果：在平静组和压力组中，得到正估计的交易日比例分别为 **`{low_share:.1%}`** 和 **`{high_share:.1%}`**，大体相同。改变的是有正估计时的平均大小，从 **`{low_level:.1f}` 个基点**升到 **`{high_level:.1f}` 个基点**。
display(
    Markdown(
        f"The full-sample VIX boundaries are **{vix_q[0]:.1f}**, **{vix_q[1]:.1f}**, and "
        f"**{vix_q[2]:.1f}**. Mean ETF Corwin-Schultz output moves from **{low_mean:.2f} bps** "
        f"in the calmest quartile to **{high_mean:.2f} bps** in the most stressed. That rise is "
        "not the estimator producing an answer more often: it returns a positive estimate on "
        f"**{low_share:.1%}** of calm-quartile sessions and **{high_share:.1%}** of stressed "
        "ones, which is essentially the same rate. What changes is the size of the estimate on "
        f"the sessions that produce one, from **{low_level:.1f} bps** to **{high_level:.1f} bps**."
    )
)

# %% [markdown]
# <a id="the-level-rises-how-often-an-estimate-appears-does-not"></a>
#
# ### 有结果时的水平上升，得到结果的频率未变
#
# 对所有交易日求均值混合了两件事：估计器有多常得到可用估计，以及有结果时数值有多大。拆开后才能判断平均值上升来自哪里，其中只有一项直接涉及价差水平。如果出现率上升，表示波动不再在那么多交易日的高低价区间中掩盖价差；如果水平上升，则说明在估计器确能读出价差的交易日，它读出的价差更宽。

# %%
regime_pd = regime_summary.to_pandas()
x = np.arange(len(regime_pd))
fig, (ax_rate, ax_level) = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)

ax_rate.bar(x, regime_pd["positive_share"], color=COLORS["blue"])
# 显示文字：有可用估计的交易日比例
ax_rate.set_ylabel("Share of sessions with an estimate")
ax_rate.set_ylim(bottom=0)
# 显示文字：按 VIX 四分位组划分，获得正估计的交易日比例
# 显示文字：未得到估计的交易日，是指波动在高低价区间中掩盖了价差
add_message_title(
    ax_rate,
    "Share of sessions with a positive estimate, by VIX quartile",
    subtitle="A session with no estimate is one where volatility swamped the high-low range",
)

ax_level.bar(x, regime_pd["mean_when_positive_bps"], color=COLORS["amber"])
ax_level.set_xticks(x, regime_pd["vix_regime"])
ax_level.set_ylim(bottom=0)
# 显示文字：全样本 VIX 四分位组
ax_level.set_xlabel("Full-sample VIX quartile")
# 显示文字：估计为正时的均值（基点）
ax_level.set_ylabel("Mean estimate when positive (bps)")
# 显示文字：按 VIX 四分位组，在有正估计的交易日计算的平均值
# 显示文字：ETF 日度面板；按 VIX 完整历史确定四分位边界
add_message_title(
    ax_level,
    "Mean estimate on the sessions that produce one, by VIX quartile",
    subtitle="ETF daily panel; quartile boundaries set on the whole VIX history",
)
# 显示文字：上下两幅柱状图按 VIX 的四个四分位组排列。上图为 Corwin–Schultz 返回正估计的交易日比例，各组差异很小，没有明显趋势；最短的柱位于第二组，并非最平静组。下图为有正估计的交易日上的平均值，从一个四分位组到下一个持续上升，压力最大组的数值是最平静组的两倍以上。
show_with_alt(
    fig,
    "Two stacked bar panels across the four VIX quartiles. The upper panel, the share of "
    "sessions on which Corwin-Schultz returns a positive estimate, stays inside a narrow band "
    "with no trend across the quartiles - its shortest bar is the second quartile, not the "
    "calmest. The lower panel, the mean estimate on those sessions, climbs from one quartile "
    "to the next and more than doubles between the calmest and the most stressed.",
)

# %% [markdown]
# <a id="keep-vix-and-spread-estimates-on-separate-axes"></a>
#
# ### 将 VIX 与价差估计放在各自的纵轴上
#
# 两条序列上下并排，共用时间轴，而不在同一图框内放置两条尺度不同的纵轴。若任意拉伸双轴，几乎任意两条序列都能制造出同步变动的观感；上下分图能让读者自己判断变化时点是否吻合。

# %%
etf_ts = (
    etf_vix.group_by(pl.col("timestamp").cast(pl.Date).alias("timestamp"))
    .agg(mean_spread_bps=pl.col("cs_bps").mean())
    .sort("timestamp")
    .join(vix, on="timestamp", how="inner")
)
etf_ts_pd = etf_ts.to_pandas()
daily_association = etf_ts.select(pl.corr("mean_spread_bps", "vix")).item()

fig, (ax_spread, ax_vix) = plt.subplots(
    2,
    1,
    figsize=FIGSIZE["dual_v"],
    sharex=True,
    gridspec_kw={"height_ratios": [2, 1]},
)
ax_spread.plot(
    etf_ts_pd["timestamp"],
    etf_ts_pd["mean_spread_bps"],
    color=COLORS["blue"],
    linewidth=1,
)
# 显示文字：CS 估计的均值（基点）
ax_spread.set_ylabel("Mean CS estimate (bps)")
# 显示文字：ETF 面板：日均 Corwin–Schultz 估计与 VIX
# 显示文字：ETF 面板的横截面均值，每个交易日一个点
add_message_title(
    ax_spread,
    "Daily mean Corwin-Schultz estimate and the VIX, ETF panel",
    subtitle="Cross-sectional mean across the ETF panel, one point per session",
)

ax_vix.plot(etf_ts_pd["timestamp"], etf_ts_pd["vix"], color=COLORS["amber"], linewidth=1)
# 显示文字：VIX（指数点）
ax_vix.set_ylabel("VIX (index points)")
# 显示文字：日期
ax_vix.set_xlabel("Date")
ax_vix.xaxis.set_major_locator(mdates.YearLocator(3))
ax_vix.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
# 显示文字：上下两条时间序列覆盖 ETF 样本，共用日期轴。上图为 Corwin–Schultz 估计每日的横截面均值，下图为 VIX。两者在很长时段里都十分平静，也在相近的事件阶段变得活跃，但各自的最高峰出现在不同年份。
show_with_alt(
    fig,
    "Two stacked time series over the ETF sample: the daily cross-sectional mean Corwin-Schultz "
    "estimate above, the VIX below, on a shared date axis. Both are quiet for long stretches "
    "and become active in the same episodes, though each series has its tallest spike in a "
    "different year.",
)

# %% tags=["results"]
cs_lead = spread_summary.sort("cs_median", descending=True).row(0, named=True)
# 显示文字：相对于实际报价基准，Corwin–Schultz 的偏差为 **`{cs_metrics['bias_bps']:+.1f}` 个基点**，Roll 为 **`{roll_metrics['bias_bps']:+.1f}` 个基点**。在六个频率对齐的面板中，Corwin–Schultz 输出中位数最高的是 **`{cs_lead['asset_class']}`**，为 **`{cs_lead['cs_median']:.1f}` 个基点**；在 **`{most_clamped['asset_class']}`** 上，同一估计器则有 **`{most_clamped['cs_zero_share']:.0%}`** 的交易日返回零。在 ETF 面板中，压力组与平静组获得正估计的频率接近（分别为 **`{high_share:.1%}`** 与 **`{low_share:.1%}`**），但在有结果时，压力组的平均估计为 **`{high_level:.1f}` 个基点**，是平静组 **`{low_level:.1f}` 个基点**的两倍以上。九个案例配置中有 **`{comparable_count}`** 个以基点给出完整价差。
display(
    Markdown(
        f"Corwin-Schultz reads **{cs_metrics['bias_bps']:+.1f} bps** and Roll "
        f"**{roll_metrics['bias_bps']:+.1f} bps** against the quoted benchmark. Across the six "
        f"aligned panels, **{cs_lead['asset_class']}** carries the largest median Corwin-Schultz "
        f"output at **{cs_lead['cs_median']:.1f} bps**, while on "
        f"**{most_clamped['asset_class']}** the same estimator returns zero on "
        f"**{most_clamped['cs_zero_share']:.0%}** of sessions. Over the ETF panel the estimate "
        f"appears about as often in stressed states as in calm ones (**{high_share:.1%}** against "
        f"**{low_share:.1%}** of sessions) and is more than twice as large when it does, "
        f"**{high_level:.1f} bps** against **{low_level:.1f} bps**. Of the nine case-study "
        f"configurations, **{comparable_count}** state a full spread in basis points."
    )
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **先在有真值可核对的市场检验估计器。** 本例在各个市场运行相同的两行代码，但只有一个市场能判断结果是否接近真实价差。先做这项检查，再据此决定其余数字有多大参考价值。
#
# 2. **排序与水平要分别评估。** 一个工具即使能排对标的，也可能将绝对水平估错一个数量级。前者足以在两个候选中做选择，但若回测直接从收益扣除该数值，后者会造成严重失真。相关系数发现不了这个问题，相对 45 度线的误差可以。
#
# 3. **先读估计假设，再判断数据是否满足。** Roll 要求买卖价反弹是收益自相关的主要来源。对于日频的高流动性大盘股，这一点不成立，真实价格发现淹没了反弹作用，估计器会按其推导所预示的方式失准。
#
# 4. **比较前统一时间网格。** 两种估计器按行计数，因此 20 行窗口对 8 小时 K 线和日线的实际时间跨度不同。先汇总，再估计。
#
# 5. **比较前确认两个成本数字是否属于同一种量。** 手续费、综合成本、每股多少美元的佣金和价差是四种量。即使混用，计算程序也可能照常给出数字。
#
# 6. **算平均值前先检查有多少交易日根本没有得到估计。** 两个估计器在假设失效时都截断为零。一列数据若大多为零，中位数看起来像狭窄的价差，实际反映的是估计器未能读出结果。本例的两个股票类面板上，零值比例高到使中位数失去意义。
#
# 7. **让成本假设随市场状态变化，也要拆解这种变化。** 全体交易日的均值混合了测量出现的频率和出现时的大小。本例将二者分开后可见，波动上升时均值的增加完全来自正估计水平，这才是与价差幅度相关的部分。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 验证仅覆盖一个市场中十二只证券的一个季度，只支持对高流动性美国大盘股中价差水平校准情况的判断。
# - 基准是每分钟收盘时的报价价差，既非成交实际支付的有效价差，也非流动性提供者保留的已实现价差。
# - 六个面板的历史不同，且用三种不同方式筛出流动性较高的标的，因此面板间的水平差异部分来自样本差异。
# - VIX 四分位边界使用完整历史，仅能描述过去，不能当作策略当时已知的状态。
# - Corwin–Schultz 读取高低价区间，该区间本身就会随波动扩大。第 6 节的波动率分组无法将这一作用与真实价差变宽分开。
# - 在 ETF 和标普 500 面板中，Corwin–Schultz 在大多数交易日都返回零，因此跨资产图这两行反映的主要是截断，而非价差水平。图中记录了截断比例，没有修复其局限。
#
# **下一步：** `03_market_impact_calibration` 估计不由价差覆盖、并随订单规模增加的那部分交易成本，即价格冲击。
#
# **教材：** 第 18 章第 18.3 节。
