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
# <a id="crypto-perps-exploratory-data-analysis"></a>
#
# # 加密货币永续合约：探索性数据分析
#
# **Docker 镜像**: `ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 考察币安合约平台上 19 种永续合约的小时级 OHLCV 数据，以及每 8 小时记录一次、反映永续合约与现货之间基差的溢价指数。本笔记本在第 6 章开展策略研究之前，先确认数据维度、单位和覆盖范围，并检查 OHLC 数据的完整性。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 使用标准加载器加载小时级 OHLCV 数据和每 8 小时一次的溢价指数数据。
# - 明确溢价指数的单位（以小数存储，乘以 100 即得百分数）。
# - 量化 OHLCV 与溢价数据跨频率连接时的匹配覆盖率。
# - 检查 OHLC 是否满足不变条件，并排查时间戳缺口。
#
# <a id="book-reference"></a>
#
# ## 对应书中章节
#
# §2.2“各资产类别的市场数据概览”中的数字资产部分。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 熟悉股票日频 OHLCV 数据（`01_us_equities_eda`）。
# - 备有 `$ML4T_DATA_PATH/crypto/` 下的币安合约 Parquet 数据（OHLCV + 溢价）。
# - `11_crypto_premium_analysis` 将继续介绍分析方法。案例研究的处理流程位于 `case_studies/crypto_perps_funding/` 下。

# %%
# 中文说明
# 加密货币永续合约探索性数据分析：考察小时级 OHLCV 和溢价指数。
"""Crypto perps EDA: hourly OHLCV and premium index exploration."""

import plotly.graph_objects as go
import polars as pl

from data import load_crypto_perps, load_crypto_premium
from utils.data_quality import check_ohlc_invariants, per_asset_stats
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 参数声明
#
# `MAX_SYMBOLS` 为零时加载所有交易品种。持续集成（CI）会覆盖此值，以缩小笔记本处理的数据规模，因此必须将它传给加载器，仅在一旁声明并不起作用。

# %% tags=["parameters"]
MAX_SYMBOLS = 0

# 溢价直方图横轴范围的半宽，以百分比表示。分布的标准差约为百分之零点一，因此横轴在零点两侧各覆盖数个标准差，但仍只占尾部延伸范围的一小部分。
PREMIUM_AXIS_PCT = 0.5

# %% [markdown]
# <a id="1-load-and-inspect-ohlcv"></a>
#
# ## 1. 加载并检查 OHLCV 数据
#
# 币安合约平台提供 19 种加密货币的小时级 OHLCV 数据。
# 交易 24/7 不间断（每年交易 8,760 小时，而股票每年交易 252 天）。

# %%
ohlcv = load_crypto_perps(frequency="1h", max_symbols=MAX_SYMBOLS)

# 显示文字：=== OHLCV 数据集 ===
print("=== OHLCV Dataset ===")
print(f"Shape: {ohlcv.shape}")
print(f"Columns: {ohlcv.columns}")

# %%
# 数据模式概览
print("\nSchema:")
for col, dtype in ohlcv.schema.items():
    print(f"  {col}: {dtype}")

# %% [markdown]
# <a id="2-coverage-summary"></a>
#
# ## 2. 数据覆盖概况

# %%
# 交易品种与日期范围
symbols = ohlcv["symbol"].unique().sort().to_list()
print("=== Coverage ===")
# 显示文字：交易品种数：`{len(symbols)}`
print(f"Number of symbols: {len(symbols)}")
print(f"\nSymbols: {', '.join(symbols)}")

# %%
# 总体日期范围
date_range = ohlcv.select(
    [
        pl.col("timestamp").min().alias("start"),
        pl.col("timestamp").max().alias("end"),
        pl.col("timestamp").n_unique().alias("unique_hours"),
    ]
)

# 显示文字：日期范围：`{date_range['start'][0]}` 至 `{date_range['end'][0]}`
print(f"\nDate range: {date_range['start'][0]} to {date_range['end'][0]}")
# 显示文字：去重后的小时数：`{date_range['unique_hours'][0]:,}`
print(f"Unique hours: {date_range['unique_hours'][0]:,}")

# %%
# 各交易品种的统计数据
symbol_stats = per_asset_stats(
    ohlcv,
    time_col="timestamp",
    asset_col="symbol",
    price_col="close",
    volume_col="volume",
)

# 显示文字：交易品种统计（按成交量排名前 5）：
print("\nSymbol Statistics (top 5 by volume):")
symbol_stats.sort("avg_volume", descending=True).head(5)

# %% [markdown]
# <a id="contracts-list-at-different-dates"></a>
#
# ### 合约上市日期各不相同
#
# 合约池并非固定不变：BTC 和少数主流品种从 2020 年起就有数据，较新的合约则在此后才加入（SUI 于 2023 年上市）。逐月统计不重复的交易品种数，就能清楚看到合约分批上市的过程。计算任何横截面信号，都必须考虑这种覆盖范围的变化。

# %%
active_by_month = (
    ohlcv.with_columns(pl.col("timestamp").dt.truncate("1mo").alias("month"))
    .group_by("month")
    .agg(pl.col("symbol").n_unique().alias("contracts"))
    .sort("month")
)

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=active_by_month["month"].to_list(),
        y=active_by_month["contracts"].to_list(),
        mode="lines",
        line=dict(color=COLORS["blue"], width=2, shape="hv"),
        name="Contracts with data",
    )
)
# 显示文字：各月有数据的永续合约数
# 显示文字：月份
fig.update_layout(
    title="Perpetual contracts with data, by month",
    xaxis_title="Month",
    yaxis_title="Contracts",
    yaxis_range=[0, 20],
    height=420,
)
# 显示文字：阶梯线显示从 2020 年到样本期末每个月有数据的永续合约数。随着新合约上市，曲线逐级上升，期间没有下降。
show_plotly_with_alt(
    fig,
    "A step line counting how many perpetual contracts have data in each month, from 2020 to the end of the sample. It rises in discrete jumps as new contracts list and does not fall.",
)

# %% [markdown]
# <a id="3-premium-index-data"></a>
#
# ## 3. 溢价指数数据
#
# 溢价指数衡量永续合约的交易价格偏离标的指数的程度。人们常将它描述为这两个价格的简单相对差。这种说法有助于建立直观认识，却忽略了一个会影响后续分析的细节：币安将*冲击买价和冲击卖价*与价格指数比较来计算溢价指数。只要价格指数位于这两个报价之间，公式中的价差项就为零。下文的数据质量一节给出了确切定义，并说明了这一点的影响。
#
# - 正溢价：永续合约可成交的买价高于指数
# - 负溢价：永续合约可成交的卖价低于指数
#
# 仅凭溢价的正负无法判断由哪一方支付资金费用。资金费率由溢价与正利率之间的限幅调整决定。在整段溢价区间内，包括零溢价和轻微负溢价，这一机制都将资金费率固定在利率本身，由多头支付。`11_crypto_premium_analysis` 推导了公式，并统计了各种情况出现的频率。
#
# <a id="units"></a>
#
# ### 单位
#
# 溢价以**小数**存储，而非百分数：千分之一表示百分之零点一。显示为百分数前需乘以一百。列名没有注明这一约定，因此要看下方打印的取值范围才能确定单位：只有一种解读能给出合理的数量级。

# %%
premium = load_crypto_premium(frequency="8h", max_symbols=MAX_SYMBOLS)
# 显示文字：=== 溢价数据集 ===
print("=== Premium Dataset ===")
print(f"Shape: {premium.shape}")
print(f"Columns: {premium.columns}")

# %%

premium_range = premium.select(
    [
        pl.col("premium_index_close").min().alias("min"),
        pl.col("premium_index_close").max().alias("max"),
        pl.col("premium_index_close").mean().alias("mean"),
        pl.col("premium_index_close").std().alias("std"),
    ]
)

# 显示文字：溢价范围（小数）：
print("\nPremium Range (decimals):")
# 显示文字：均值：`{premium_range['mean'][0]:.6f}`（`{premium_range['mean'][0] * 100:.4f}`%）
print(f"  Mean: {premium_range['mean'][0]:.6f} ({premium_range['mean'][0] * 100:.4f}%)")
print(f"  Std:  {premium_range['std'][0]:.6f} ({premium_range['std'][0] * 100:.4f}%)")
print(f"  Min:  {premium_range['min'][0]:.6f} ({premium_range['min'][0] * 100:.4f}%)")
print(f"  Max:  {premium_range['max'][0]:.6f} ({premium_range['max'][0] * 100:.4f}%)")

# %% [markdown]
# <a id="the-basis-is-small-until-it-is-not"></a>
#
# ### 基差通常很小，偶尔却很大
#
# 几乎所有时候，溢价的绝对值都不到百分之一，上面打印的范围显示了极端值能达到什么程度。分布在中央密集区域的两侧并不对称，而案例研究中的资金费率策略正是以这种不对称性为基础，因此这里值得画图，而不只是列表。
#
# 只有截短横轴，才能看清中央密集区域。否则，一次价格错位就足以决定整个横轴范围，把策略实际交易时对应的观测值挤进同一根柱子。截取范围的半宽声明为参数，并未写死在绘图代码里。图中也标出了截取范围以外的极值，因此这一选择没有掩盖信息。

# %%
premium_pct = (premium["premium_index_close"] * 100).to_list()

fig = go.Figure()
fig.add_trace(
    go.Histogram(
        x=premium_pct,
        xbins=dict(start=-PREMIUM_AXIS_PCT, end=PREMIUM_AXIS_PCT, size=PREMIUM_AXIS_PCT / 40),
        marker_color=COLORS["slate"],
        name="Premium (%)",
    )
)
fig.add_vline(x=0, line_color=COLORS["amber"], line_width=1)
# 显示文字：尾部延伸至 `{min(premium_pct):.1f}`%
fig.add_annotation(
    x=-PREMIUM_AXIS_PCT,
    y=1,
    xref="x",
    yref="paper",
    text=f"tail reaches {min(premium_pct):.1f}%",
    showarrow=False,
    xanchor="left",
    yanchor="top",
    font=dict(color=COLORS["copper"]),
)
# 显示文字：每 8 小时一次的溢价指数分布（横轴已截短）
# 显示文字：溢价 (%)
# 显示文字：8 小时观测数
fig.update_layout(
    title="Premium index distribution, 8-hourly, axis clipped",
    xaxis_title="Premium (%)",
    yaxis_title="8-hour observations",
    xaxis_range=[-PREMIUM_AXIS_PCT, PREMIUM_AXIS_PCT],
    height=420,
)
# 显示文字：直方图以百分比显示每八小时一次的溢价指数，零点处有一条竖线，横轴截取范围为正负 `{PREMIUM_AXIS_PCT}` 个百分点。观测值集中成一个以零为中心的窄峰，峰顶高于相邻柱，两侧各在约零点二个百分点的范围内逐渐降低。左上角的标注给出了负向尾部在横轴范围以外延伸到的位置。
show_plotly_with_alt(
    fig,
    f"A histogram of the eight-hourly premium index in percent, with a vertical line at zero "
    f"and the horizontal axis clipped to plus or minus {PREMIUM_AXIS_PCT} percent. The mass is "
    f"a single narrow spike centred on zero, taller than its neighbours, tapering within about "
    f"a fifth of a percent in both directions. An annotation at the top left names how far the "
    f"negative tail runs beyond the clipped range.",
)

# %% [markdown]
# <a id="4-data-quality"></a>
#
# ## 4. 数据质量
#
# 这里使用的是交易所原始 K 线，而非复权后的面板数据，因此 OHLC 各价格之间的约束关系严格成立：最高价是该时段实际成交价的最大值，最低价则是同一组成交价的最小值。所有价格都没有乘过调整系数，所以最高价与收盘价若本来相等，就不会因运算而出现细微差异。
#
# `check_ohlc_invariants` 在比较时采用相对容差。复权面板数据需要这种容差，`03_etfs_eda` 说明了原因。本文件没有需要容差吸收的误差，因此代码单元将百分比换算回越界 K 线的根数：无论偏差多小，任何越界都意味着数据采集存在缺陷，而非舍入所致。越界数为零，比四舍五入后为百分之百的合格率更能说明这一点。

# %%
# OHLC 不变条件
invariants = check_ohlc_invariants(ohlcv)
# 显示文字：`{len(ohlcv):,}` 根原始小时 K 线的 OHLC 不变条件检查结果：
print(f"OHLC invariants over {len(ohlcv):,} raw hourly bars:")
for row in invariants.iter_rows(named=True):
    breaches = round((100 - row["valid_pct"]) / 100 * len(ohlcv))
    status = "[OK]" if breaches == 0 else "[FAIL]"
    # 显示文字：`{status}` `{row['check']}`：`{row['valid_pct']:.4f}`%  （`{breaches}` 根 K 线越界）
    print(f"  {status} {row['check']}: {row['valid_pct']:.4f}%  ({breaches} bars outside)")

# %%
ohlcv_nulls = ohlcv.null_count().sum_horizontal()[0]
premium_nulls = premium.null_count().sum_horizontal()[0]
# 显示文字：空值数：OHLCV=`{ohlcv_nulls}`，溢价=`{premium_nulls}`
print(f"Null values: OHLCV={ohlcv_nulls}, Premium={premium_nulls}")

# %% [markdown]
# <a id="a-point-mass-and-how-to-tell-what-makes-one"></a>
#
# ### 如何判断单点概率质量的成因
#
# 两个文件都没有空值。这个结果能说明多少问题，取决于缺失数据的编码方式：缺失若记为空值，空值检查就能发现；若记为看似有效的数值，检查就发现不了。因此值得检查是否存在后一种情况。
#
# 溢价指数中有一个明显值得检查的值。该指数是连续量，存储时保留八位小数，标准差约为千分之一，但相当一部分收盘值恰好为零。在这样的精度下，连续分布几乎不应产生恰好为零的观测值。

# %%
_close = pl.col("premium_index_close")
_zero_rows = premium.filter(_close == 0)
_nonzero = premium.filter(_close != 0)["premium_index_close"].abs()

# 显示文字：溢价收盘值恰好为零：`{_zero_rows.height:,}` 条，共 `{len(premium):,}` 条（`{100 * _zero_rows.height / len(premium):.2f}`%）
print(
    f"Premium closes of exactly zero: {_zero_rows.height:,} of {len(premium):,} "
    f"({100 * _zero_rows.height / len(premium):.2f}%)"
)
# 显示文字：文件中非零值的最小绝对值：`{_nonzero.min():.10f}`
print(f"Smallest non-zero magnitude in the file: {_nonzero.min():.10f}")
# 显示文字：收盘值的标准差：         `{premium['premium_index_close'].std():.6f}`
print(f"Standard deviation of the close:         {premium['premium_index_close'].std():.6f}")
# 显示文字：因此，最小存储单位相当于一个标准差的 1/`{premium['premium_index_close'].std() / _nonzero.min():,.0f}`
print(
    f"  so the storage quantum is 1/{premium['premium_index_close'].std() / _nonzero.min():,.0f} "
    f"of a standard deviation"
)

# %% [markdown]
# 每七个观测值中就有一个恰好落在零点，其余观测值都不取这个值。一个很容易想到的解释是，缺失值被写成了零：数据模式接受这个占位值，所以空值计数什么也发现不了。
#
# **这种解读是错的，而它错在哪里，正是本节要讨论的问题。** 在把单点概率质量视为数据缺陷之前，应先读一读这个量的定义。币安按下式计算溢价指数：
#
# $$\frac{\max(0,\ \text{Impact Bid} - \text{Price Index}) - \max(0,\ \text{Price Index} - \text{Impact Ask})}{\text{Price Index}}$$
#
# 只要价格指数落在冲击买价与冲击卖价之间，分子中的两项就都为零。公式存在一个**死区**，宽度恰好等于冲击买卖价差。在这个区间内，输出值严格等于零，而非近似为零。按定义，零点就应该聚集概率质量。此时零表示“没有应付溢价”，是测量结果，并非缺少测量。
#
# <a id="distinguishing-a-dead-zone-from-missing-data"></a>
#
# ### 区分死区与数据缺失
#
# 两者都会产生单点概率质量，因此仅凭计数无法区分。区分的线索在于零值比例与什么因素相关。未能发布数据属于运行故障，没有理由按市场结构呈现规律性差异。死区则有充分理由呈现这种规律：它的宽度等于冲击买卖价差，而流动性越差，价差越宽，价格指数也就越容易落在死区内。

# %%
zero_rate_by_symbol = (
    premium.group_by("symbol")
    .agg((_close == 0).mean().alias("zero_rate"))
    .join(
        ohlcv.with_columns((pl.col("close") * pl.col("volume")).alias("dollar_volume"))
        .group_by("symbol")
        .agg(pl.col("dollar_volume").median().alias("median_hourly_dollar_volume")),
        on="symbol",
        how="inner",
    )
    .sort("zero_rate")
)
# 显示文字：溢价收盘值恰好为零的比例与流动性代理指标对照：
print("Share of premium closes at exactly zero, against a liquidity proxy:")
zero_rate_by_symbol

# %% [markdown]
# 在整个合约池中，从流动性最好到最差的合约，零值比例几乎单调上升，首尾相差五十倍以上。这符合死区机制的预期：死区宽度等于冲击买卖价差，流动性越差，价差越宽，因此这类合约的价格指数更容易落在死区内。数据中断没有类似的机制，发布故障本身没有理由按流动性呈现这种次序。不过，这种相关性支持死区解释，并不能证明没有发生过中断。单凭相关性排除不了任何一种解释。真正能回答问题的是，按定义，公式本来就会产生精确的零值，因此无需假设存在缺陷，就能解释零点的概率质量。
#
# 还有一项计数值得看，也有一种解读应避免。在溢价收盘值为零的行中，四个溢价字段全为零的行不到百分之一，可见这些零值并非来自成批的空白记录。下表显示零值比例逐年下降，这一趋势很容易引起过度解读：仅凭年度频率，无法区分究竟是价差收窄、故障得到修复，还是新合约上市改变了合约池的构成。这里列出年度数据，是为了展示趋势，其本身无法确定原因。

# %%
_all_four_zero = premium.filter(
    (pl.col("premium_index_open") == 0)
    & (pl.col("premium_index_high") == 0)
    & (pl.col("premium_index_low") == 0)
    & (_close == 0)
).height

zero_by_year = (
    premium.with_columns(pl.col("timestamp").dt.year().alias("year"))
    .group_by("year")
    .agg(pl.len().alias("observations"), (_close == 0).mean().alias("share_exactly_zero"))
    .sort("year")
)
# 显示文字：四个溢价字段均为零的行数：`{_all_four_zero:,}` 行，共 `{_zero_rows.height:,}` 行
print(f"Rows where all four premium fields are zero: {_all_four_zero:,} of {_zero_rows.height:,}")
# 显示文字：涉及的交易品种数：`{_zero_rows['symbol'].n_unique()}` 个，共 `{premium['symbol'].n_unique()}` 个
print(f"Symbols affected: {_zero_rows['symbol'].n_unique()} of {premium['symbol'].n_unique()}")
zero_by_year

# %% [markdown]
# <a id="what-to-carry-forward"></a>
#
# ### 后续分析应注意什么
#
# 不要按零值筛除记录。根据定义，正常市场条件就能产生精确的零值，因此零值本身不能说明数据有问题。删除所有零值会损失七分之一的观测值，对于流动性最差的合约，还会丢掉三分之一的历史数据。
#
# 这个判断针对的是筛选规则，不能用来判定某一行。仅凭本文件无法确定某个零值究竟是死区内的读数，还是发布失败后写入的零：两者产生的值相同，文件里没有信息可以区分。要判定具体记录，需要交易所自身的发布记录。定义能够确定的是，零点的概率质量无需用数据缺陷来解释，因此也就没有理由按零值筛除记录。
#
# 可以确定的是，`premium_index_close` 中有大量恰好等于零的并列值，对流动性最差的合约，这些值占观测总数的三分之一。对这些品种而言，凡是通过对该列排序或标准化构造的特征，例如回看窗口内的百分位或 z 分数，面对的都是三分之一概率质量集中在同一点的分布。基于秩的变换有不同的并列值处理方式，值得有意识地选择，而非沿用默认做法。
#
# 这里还有一条适用于其他数据集的经验：**遇到派生量的单点概率质量，应先考察公式的性质，再判断数据是否有缺陷。** 阅读定义只需几分钟。前面算出的各项统计都与两种解释相容：无论是哪种情况，零值频率、非零极值、逐年下降的趋势和空值数看起来都可以一样。因此，无论对本文件做多少次计数，都无法决定该按哪种解释处理。定义给出了答案，因为即使完全没有缺陷，也会出现这种现象。
#
# <a id="gaps-in-the-hourly-grid"></a>
#
# ### 小时时间网格中的缺口
#
# 检查涵盖每一个交易品种。若只检查 BTC，抽到的恰好是最不可能出现缺口的合约，因为它的流动性最好，上市时间也最长。这样就会把它的数据完整程度当成整个数据集的情况。真正有可能出现缺口的是交易清淡和新近上市的合约，这正是需要做这项检查的原因。

# %%
gaps = (
    ohlcv.sort(["symbol", "timestamp"])
    .with_columns(
        pl.col("timestamp").diff().dt.total_hours().over("symbol").alias("hours_since_previous")
    )
    .filter(pl.col("hours_since_previous") > 1)
)

gaps_by_symbol = (
    gaps.group_by("symbol")
    .agg(
        pl.len().alias("gaps"),
        pl.col("hours_since_previous").max().alias("longest_gap_hours"),
        (pl.col("hours_since_previous") - 1).sum().alias("missing_hours"),
    )
    .sort("missing_hours", descending=True)
)

# 显示文字：至少有一个缺口的交易品种数：`{gaps_by_symbol.height}` 个，共 `{ohlcv['symbol'].n_unique()}` 个
print(f"Symbols with at least one gap: {gaps_by_symbol.height} of {ohlcv['symbol'].n_unique()}")
if gaps_by_symbol.height:
    # 显示文字：最长单次缺口：`{gaps['hours_since_previous'].max():.0f}` 小时
    print(f"Longest single gap: {gaps['hours_since_previous'].max():.0f} hours")
gaps_by_symbol.head(10)

# %% [markdown]
# <a id="5-joining-ohlcv-and-premium"></a>
#
# ## 5. 连接 OHLCV 与溢价数据
#
# 两张表的数据按不同频率发布：OHLCV 每小时一次，溢价指数每八小时一次。因此，按时间戳精确匹配时，每八根小时 K 线只有一根能匹配到溢价值，其余各行的溢价值都为空。
#
# 这样的连接值得做一次，因为它给出的数字看似是覆盖率，实际衡量的却是两种发布频率之比。这些未匹配行并不表示溢价文件缺少数据，无论怎样改善数据质量，都无法提高这个比率。

# %%
exact = ohlcv.join(premium, on=["timestamp", "symbol"], how="left")
_matched = exact.filter(pl.col("premium_index_close").is_not_null()).height

# 显示文字：OHLCV 行数：   `{len(ohlcv):,}`
print(f"OHLCV rows:   {len(ohlcv):,}")
# 显示文字：溢价数据行数：`{len(premium):,}`
print(f"Premium rows: {len(premium):,}")
# 显示文字：时间戳精确匹配：`{_matched:,}` 行，共 `{len(exact):,}` 行（`{100 * _matched / len(exact):.1f}`%）
print(f"Exact-timestamp match: {_matched:,} of {len(exact):,} ({100 * _matched / len(exact):.1f}%)")
# 显示文字：两种发布频率之比：1 比 `{len(ohlcv) / len(premium):.1f}`
print(f"Ratio of the two publication frequencies: 1 in {len(ohlcv) / len(premium):.1f}")

# %% [markdown]
# 匹配率与发布频率之比数值相同，这正是判断依据。如果把匹配率当作数据质量检查的结果，描述的其实只是发布时间表。
#
# **后续分析需要的是每个小时当时有效的溢价值**，也就是截至该小时实际可得的最新值。时间戳匹配与当时实际可得是两回事，混淆两者很容易引入前视偏差。
#
# 币安用每根 K 线的**开盘**时间作为时间戳。标记为零点的溢价 K 线覆盖零点至八点，因此直到八点才能知道其收盘值。若从零点起就把这个收盘值连接到小时数据上，笔记本便提前用了未来八小时的信息。案例研究说明了同一时间戳约定，也采用了相同的校正方法（`case_studies/crypto_perps_funding/02_labels.py`，B 节）。
#
# 因此，先把溢价时间戳向后推移一个 K 线周期。移动之后，每行的时间戳就是其收盘值开始可用的时刻。以此进行时点连接（as-of join），才能确保匹配到的值在当时确实可得，而不只是表面上时间对齐。
#
# 两张表都先按交易品种、再按时间戳排序，以满足分组时点连接的要求。`check_sortedness=False` 表示数据已按要求排序，无需 Polars 验证。使用 `by` 分组后，Polars 无法验证这一点。若保留默认设置，每次运行都会发出相应警告，而且警告会出现在渲染后的笔记本中。

# %%
PREMIUM_BAR_HOURS = 8

premium_available = premium.with_columns(
    (pl.col("timestamp") + pl.duration(hours=PREMIUM_BAR_HOURS)).alias("timestamp"),
    pl.col("timestamp").alias("premium_bar_opened"),
    (pl.col("timestamp") + pl.duration(hours=PREMIUM_BAR_HOURS)).alias("premium_published"),
).sort(["symbol", "timestamp"])

combined = ohlcv.sort(["symbol", "timestamp"]).join_asof(
    premium_available,
    on="timestamp",
    by="symbol",
    strategy="backward",
    check_sortedness=False,
    suffix="_premium",
)

missing_premium = combined.filter(pl.col("premium_index_close").is_null()).height
# 显示文字：时点连接后缺少溢价值的小时 K 线：`{missing_premium:,}` 根，共 `{len(combined):,}` 根（`{100 * missing_premium / len(combined):.2f}`%）
print(
    f"As-of join leaves {missing_premium:,} of {len(combined):,} hourly bars without a premium "
    f"({100 * missing_premium / len(combined):.2f}%)"
)

# %% [markdown]
# 单凭这一计数很难检查覆盖情况，不能只报出数字而不说明原因。不限制匹配时间差的向后时点连接，会为每个品种首次发布溢价值之后的每个小时匹配到*某个值*。即使交易所在一次结算时漏发了数据，连接也不会报告缺口，而是直接沿用前一个值。因此，未匹配行数为零，既可能对应完整的数据，也可能对应一个缺口遍布的文件。
#
# 要区分这两种情况，需要看数据是否陈旧。应从数值开始可用的时刻计算其年龄，而不是从对应 K 线开盘时算起。两者相差整整一个结算周期，选错起点，每个值的年龄就都会偏差一个周期。按八小时间隔发布的数值应在八小时后更新，因此读取时，其年龄应始终小于一个周期。年龄恰好等于一个周期，就已经意味着新一期数据未按时发布，所以检查陈旧值时要把等号考虑在内。

# %%
staleness = combined.drop_nulls("premium_index_close").with_columns(
    (pl.col("timestamp") - pl.col("premium_published")).dt.total_hours().alias("premium_age_hours")
)
_stale = staleness.filter(pl.col("premium_age_hours") >= PREMIUM_BAR_HOURS)

# 显示文字：读取溢价值时距发布已过的时间：中位数 `{staleness['premium_age_hours'].median():.0f}`h，最大值 `{staleness['premium_age_hours'].max():.0f}`h
print(
    f"Premium age when read, from publication: median "
    f"{staleness['premium_age_hours'].median():.0f}h, max "
    f"{staleness['premium_age_hours'].max():.0f}h"
)
# 显示文字：读取了本应已更新的溢价值的小时 K 线数：`{_stale.height:,}`（`{100 * _stale.height / staleness.height:.2f}`%）
print(
    f"Hourly bars reading a premium that should already have been replaced: "
    f"{_stale.height:,} ({100 * _stale.height / staleness.height:.2f}%)"
)
if _stale.height:
    print(
        _stale.group_by("symbol")
        .agg(pl.len().alias("bars"), pl.col("premium_age_hours").max().alias("worst_age_hours"))
        .sort("bars", descending=True)
        .head(10)
    )

# %% [markdown]
# 检查数据是否陈旧，发现了匹配计数揭示不了的问题。几乎每根小时 K 线都匹配到了值，其中百分之零点五匹配到的却是交易所本应已经更新的值。最严重的情况远不止略有延迟：有一个品种读到的是两个多月前的溢价值。另一次中断时间较短，持续数天，在同一段日期内波及合约池中的大多数品种。
#
# 这两种情况都是溢价文件内部的缺口：合约仍在交易，但溢价指数在某些结算时点没有记录。案例研究中的 `02_labels.py` 从另一个角度说明了同一特征：某些结算时点有合约交易，却没有指数数据，因此两者对应的并不是同一组记录。
#
# 这条经验也适用于其他文件。时点连接不会因中途缺少记录而失败，因此也不会报告缺口，只会返回最近找到的值。用连接后的空值数来判断覆盖情况，只能说明序列是否曾经开始，无法说明此后是否持续更新。要发现缺口，需要将匹配值的年龄与数据源的发布周期进行比较。

# %% [markdown]
# 这里仍未匹配的记录与精确连接所反映的缺失性质不同，下一个代码单元将检查它们属于哪种情况。如果这些小时都早于相应品种首次发布溢价值的时间，缺口就位于历史数据的起始边界，并会在首次发布时自行消失。如果它们散布于品种上市后的中间时段，就说明溢价文件内部存在缺口。比较时必须与连接操作一样采用发布时间：若改用 K 线的开盘时间，每个品种历史数据的第一个周期都会被误报为内部缺口。

# %%
_first_premium = premium_available.group_by("symbol").agg(
    pl.col("timestamp").min().alias("premium_starts")
)
_unmatched = (
    combined.filter(pl.col("premium_index_close").is_null())
    .join(_first_premium, on="symbol", how="left")
    .with_columns((pl.col("timestamp") < pl.col("premium_starts")).alias("before_first_premium"))
)

if _unmatched.height:
    _before = _unmatched.filter(pl.col("before_first_premium")).height
    # 显示文字：位于相应品种首次发布溢价值之前的未匹配 K 线：`{_before:,}` 根，共 `{_unmatched.height:,}` 根
    print(f"Unmatched bars before the symbol's first premium: {_before:,} of {_unmatched.height:,}")
    # 显示文字：按交易品种统计的其余未匹配 K 线：
    print("Remaining unmatched bars by symbol:")
    print(
        _unmatched.filter(~pl.col("before_first_premium"))
        .group_by("symbol")
        .agg(pl.len().alias("bars"), pl.col("timestamp").min().alias("earliest"))
        .sort("bars", descending=True)
        .head(10)
    )
else:
    # 显示文字：每根小时 K 线都匹配到了溢价值。
    print("Every hourly bar carries a premium.")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **加密货币连续交易**，因此每个品种每年约有 8,760 行小时数据，而股票每年有 252 行日频数据。上文的各项计数都以此为基础。每当数据快照扩展，计数也会变化，因此这里不再引用具体数值。
#
# 2. **合约池并非固定不变。** 各合约的上市日期不同，样本期内的合约数只增不减，因此计算任何横截面信号时，所涵盖的品种都会随时间变化。按月绘图可直接看出合约分批上市的过程，无需等到后续分析时才发现。
#
# 3. **溢价指数以小数存储，而非百分数。** 混淆两者，会使每个基差数值都相差一百倍。列名没有注明文件采用的单位，打印出的取值范围才是判断依据。
#
# 4. **跨频率精确连接反映的是发布时间表，不能据此判断数据质量。** OHLCV 每小时发布一次，溢价指数每八小时发布一次，因此按时间戳精确连接时，每八根 K 线只有一根能匹配。这一比例是两种发布频率之比，并不表示覆盖范围有问题。
#
# 5. **时点连接需要两项校正才能用于分析。** 币安用 K 线的*开盘*时间作为时间戳。直接按原始时间戳连接，会把再过八小时才能知道的溢价收盘值提前用于小时数据，因此应先将溢价时间戳向后推移一个 K 线周期。此外，时点连接不会因序列中途缺少记录而失败，而会返回最近找到的值，因此空值数只能说明序列是否曾经开始。将每个匹配值的年龄与发布周期比较，才能发现内部缺口。这里就发现一个品种读到的溢价值已经陈旧了两个多月。
#
# 6. **缺口检查涵盖所有交易品种**，因为交易清淡和新近上市的合约正是需要做这项检查的原因。在十九种合约中，BTC 流动性最好，上市时间也最长。若只检查 BTC，就等于选了最不可能发现问题的合约，再把它的情况当成整个数据集的情况。
#
# 7. **遇到单点概率质量，应先考察公式的性质，再判断数据是否有缺陷。** 每七个溢价收盘值中就有一个恰好为零，看似占位值，其实并非如此。按币安的定义，公式有一个与冲击买卖价差等宽的死区，区内的指数值按构造就严格等于零。能帮助判定原因的观测结果，正是公式所预示的：在整个合约池中，零值比例随流动性变化，交易最活跃的合约远低于百分之一，交易最清淡的合约则达到三分之一。零值出现的频率、非零极值和逐年下降的趋势都同样符合占位值的解释，因此单凭这些现象无法作出判断。应先读定义。
#
# 8. **这里使用的是交易所原始 K 线，因此 OHLC 价格之间的约束关系严格成立。** 检查报告的是违反各项边界条件的 K 线根数，而非给定容差下的合格率，因为未复权的数据没有需要容差吸收的舍入误差。
#
# <a id="next-steps"></a>
#
# ## 后续学习
#
# - `11_crypto_premium_analysis`：溢价的动态变化、基差的季节性，以及如何与每 8 小时一次的资金费结算周期对齐。
# - 第 8 章：溢价信号的特征工程（`case_studies/crypto_perps_funding/03_financial_features.py`）。
# - 第 16 章：资金费率套利案例研究的回测。
