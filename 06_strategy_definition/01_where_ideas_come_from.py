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
# <a id="where-a-trading-idea-meets-the-data--cross-asset-momentum-eda"></a>
#
# # 交易想法如何接受数据检验：跨资产动量的探索性分析
#
# **Docker 镜像**：`ml4t`
#
# **目的**：在锁定研究设定或拟合模型之前，先检验一个具体想法能否在数据中留下痕迹：由 100 只 ETF 组成的投资范围中，是否存在**跨资产动量**？这一步位于*故事*（“最近上涨的资产还会继续上涨”）与*策略*之间。本例使用这类问题中最有信息量的一种探索性数据分析（EDA）方法：**按信号排序分组，再看各组未来的收益率。**
#
# <a id="the-idea-and-its-mechanism"></a>
#
# ## 想法与作用机制
#
# 这个想法认为，过去一年上涨的资产，未来一个月往往还能跑赢投资范围内的其他资产，而且这种规律*跨越*资产类别，包括股票、行业、国家、债券和商品。先别急着做统计检验，请先说清机制：*谁站在交易的另一边？他们为什么愿意与我们成交？* 这个想法属于“对手慢了一步”的一类。我们押注的是其他参与者反应较慢或落后一步，而非因承担某种风险获得补偿。
#
# - **SLOW（反应慢）**：不同市场彼此分隔，宏观信息的传递存在时滞；资金也会慢慢移向已经形成的趋势。这种逐步调整的过程*本身就是*收益来源。
# - **WRONG（判断有偏）**：投资者先对新闻反应不足，随后又追逐业绩，趋势因而延伸到超出基本面支撑的程度。
#
# 可见，这个想法结合了 SLOW 与 WRONG 两种机制。由此也能事先推断它会怎样失效：到市场转折处，动量可能急剧反转；而且，既然人人都能读取同一段价格历史，这类优势就可能**逐渐衰减**。请先记住这个假设，后面的数据可以用来检验它。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 从 ETF 日度数据构建月度横截面面板。
# - 构造经典的 **12-1 个月动量**信号，跳过最近一个月。
# - **按信号分为五组并计算条件收益率**，从*单调性、幅度和形状*三个方面解读结果。
# - **按时代分段**检验结果是否稳健，分辨数据中真实的痕迹和样本造成的假象。
# - 根据实测结果理解本章后续步骤的必要性：固定研究设定、向前滚动验证，并充分考虑成本和有效样本量。
#
# **对应书中内容**：第 6 章 §6.1–§6.2（从想法走向证据，梳理策略及其优势来源）；第 7 章（定义可交易的标签，以及以特征为条件研究标签表现）。
#
# **前置条件**：`PYTHONPATH` 中可找到 `data` 包，且 ETF 的 Parquet 数据文件已保存在 `ML4T_DATA_PATH/etfs/market/`。缺少数据时运行 `python data/etfs/market/download.py`。

# %%
# 中文说明
# 跨资产动量的探索性数据分析：从一个故事走向可度量的证据。
"""Cross-asset momentum EDA — from a story to a measured footprint."""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from data import load_etfs
from utils.style import COLORS, add_message_title, show_with_alt

# %% tags=["parameters"]
# 正式运行的默认值；持续集成（CI）时，Papermill 会注入覆盖参数。
LOOKBACK = 12  # 信号回看过去多少个月的收益率
SKIP = 1  # 跳过最近一个月（“12-1”惯例）
N_QUANTILES = 5  # 分为五个等分组
MIN_NAMES = 30  # 一个月内至少需要多少只符合条件的 ETF，才能纳入该月

# %% [markdown]
# <a id="1-build-the-monthly-panel"></a>
#
# ## 1. 构建月度面板
#
# 信号与结果都采用**月度**频率：每月给标的排一次名，并在下个月持仓。对每只 ETF，取当月最后一个收盘价。`load_etfs()` 返回的 `close` 已按拆股与分红调整，因此用它计算的简单收益率就是总收益率。

# %%
prices = load_etfs().select("timestamp", "symbol", "close")
monthly = (
    prices.sort("timestamp")
    .group_by_dynamic("timestamp", every="1mo", group_by="symbol")
    .agg(pl.col("close").last())
    .with_columns(pl.col("timestamp").dt.month_end())
    .sort(["symbol", "timestamp"])
)

n_days, n_symbols = prices["timestamp"].n_unique(), prices["symbol"].n_unique()
span = monthly["timestamp"]
# 显示文字：日度面板：`{n_days:>4}` 个交易日 × `{n_symbols}` 只 ETF
print(f"Daily panel:   {n_days:>4} days x {n_symbols} ETFs")
# 显示文字：月度面板：`{span.n_unique():>4}` 个月 × `{n_symbols}` 只 ETF
print(f"Monthly panel: {span.n_unique():>4} months x {n_symbols} ETFs")
# 显示文字：覆盖区间：`{span.min():%Y-%m}` 至 `{span.max():%Y-%m}`
print(f"Span:          {span.min():%Y-%m} to {span.max():%Y-%m}")

# %% [markdown]
# <a id="2-the-signal-and-the-outcome"></a>
#
# ## 2. 信号与结果变量
#
# **信号——12-1 动量**：从 12 个月前到*一个月前*的累计收益率。刻意跳过最近一个月，是为了避开会混入原始 12 个月收益率的短期反转。反转背后是*另一种*机制，即提供流动性，其信号方向恰好相反。
#
# **结果变量——未来 1 个月的收益率**：即下个月实际持有资产所获得的收益率。这里已经出现两种不同的时间尺度：信号有 12 个月的**回看期**，之后的**持有期**则为 1 个月。把两者分清，是策略研究框架的一项基本要求（§6.3–§6.5）。

# %%
monthly = monthly.with_columns(
    momentum=(pl.col("close").shift(SKIP) / pl.col("close").shift(LOOKBACK) - 1).over("symbol"),
    fwd_ret=(pl.col("close").shift(-1) / pl.col("close") - 1).over("symbol"),
)

# %% [markdown]
# <a id="3-the-simplest-test-sort-into-quintiles-look-at-forward-returns"></a>
#
# ## 3. 最简单的检验：按动量分成五组，再看远期收益
#
# 每个月，把所有符合条件的 ETF 按动量信号排名，并分成数量相近的五组（第 1 组过去一年的表现最差，第 5 组最好）。对每一组构建**等权投资组合**，记录*下一个月*的收益。若动量机制确实留下了痕迹，各组就应该呈现相应次序：过去动量越高 → 未来收益率越高。
#
# 每组报告两种收益率：
#
# - **毛收益率**：该组原始的远期收益率。
# - **相对市场的净收益率**：从该组收益率中减去同月全体合资格 ETF 的等权收益率，得到它的*相对*表现。这个计算扣除市场整体带来的贝塔收益，即只要持有资产就能获得的那部分收益，留下与动量*倾斜*有关的部分。这里扣除的是**基准收益**，并未扣除**交易成本**。整本笔记本中，我们连一个基点的交易成本都没有扣。
#
# 看结果时，请回答三个问题：
#
# - **单调性**：从第一组到第五组，*所有*组是否都大体排列有序，还是仅有头尾两组存在差异？
# - **幅度**：最高组与最低组的收益率差在经济意义上是否足够大？
# - **形状**：效应是否平滑分布在各组之间，像一种持续的溢价？还是主要集中在尾部，更像由少数事件触发？

# %% [markdown]
# 构建合资格横截面时，要求信号和结果变量同时可得，并且当月至少有 `MIN_NAMES` 只 ETF 符合条件。按 `(timestamp, momentum,
# symbol)` 排序；若动量相同，使用交易代码打破并列，从而确保每次运行都得到相同的排名。随后在排名的分位点 $1 + k(n-1)/5$ 处分为五组，这正是 pandas 对排名使用 `qcut` 时的做法。这样既能使各组规模均衡，也不会因为数值并列而把两组合并。

# %%
elig = (
    monthly.drop_nulls(["momentum", "fwd_ret"])
    .filter(pl.len().over("timestamp") >= MIN_NAMES)
    .sort(["timestamp", "momentum", "symbol"])
)
rank = pl.col("momentum").rank("ordinal").over("timestamp")
n_names = pl.len().over("timestamp")
quintile = pl.lit(1)
for k in (1, 2, 3, 4):
    quintile = quintile + (rank > 1 + 0.2 * k * (n_names - 1)).cast(pl.Int32)
elig = elig.with_columns(quintile=quintile)
qs = list(range(1, N_QUANTILES + 1))
# 显示文字：横截面观测数：`{elig.height:,}`，覆盖 `{elig['timestamp'].n_unique()}` 个月
print(f"Cross-sectional observations: {elig.height:,} over {elig['timestamp'].n_unique()} months")

# %% [markdown]
# 每个月，都为每一组构建一个等权组合，同时以全体标的的等权组合作为基准；然后分别对各组和基准的月收益率取跨月平均。报告的收益期应与研究设计一致。这里每月排序一次并持有一个月，因此月收益率才是恰当的单位。把单月横截面排序得到的结果直接按十二次方复合，就等于假设这种优势一年中每个月都会重复出现。下面按年代分组的结果将说明为什么不能直接作此假设。

# %%
benchmark = elig.group_by("timestamp").agg(bench=pl.col("fwd_ret").mean())
buckets = elig.group_by(["timestamp", "quintile"]).agg(ret=pl.col("fwd_ret").mean())
wide = (
    buckets.pivot(values="ret", index="timestamp", on="quintile")
    .join(benchmark, on="timestamp")
    .sort("timestamp")
)

bench_pct = benchmark["bench"].mean() * 100  # %/month
gross = [wide[str(q)].mean() * 100 for q in qs]  # %/month, quintile 1..5
net_bps = [(wide[str(q)] - wide["bench"]).mean() * 1e4 for q in qs]  # 基点/月，已扣除基准收益

# 显示文字：基准（全体标的等权）：`{bench_pct:.2f}`% / 月
print(f"\nBenchmark (equal-weight universe): {bench_pct:.2f}% / month")
# 显示文字：各动量五分组未来 1 个月的收益率：
print("Forward 1-month return by momentum quintile:")
print(
    pl.DataFrame(
        {
            "quintile": qs,
            "gross_%/mo": [round(g, 3) for g in gross],
            "net_bps/mo": [round(b, 1) for b in net_bps],
        }
    )
)

# 最高组减最低组的收益率差，在扣除基准前后都一样，因为相减时基准会抵消。
long_short = (wide["5"] - wide["1"]).drop_nulls()  # 可交易的 Q5-Q1 组合，多空名义金额相等
spread_bps = net_bps[-1] - net_bps[0]
ls_t = long_short.mean() / long_short.std() * np.sqrt(long_short.len())
# 显示文字：最高组减最低组的收益率差：`{spread_bps:.0f}` 基点/月（扣除基准前后相同）
print(f"\nTop-minus-bottom spread: {spread_bps:.0f} bps / month (same gross or net)")
# 显示文字：可交易的多空组合（Q5-Q1）：`{long_short.mean() * 10000.0:.0f}` 基点/月，t = `{ls_t:.2f}`（n = `{long_short.len()}`），未扣交易成本
print(
    f"Tradable long-short (Q5-Q1): {long_short.mean() * 1e4:.0f} bps / month, "
    f"t = {ls_t:.2f} (n = {long_short.len()}) — before costs"
)

# %%
fig, (axg, axn) = plt.subplots(1, 2, figsize=(11, 4.6))
labels = [str(q) for q in qs]

bg = axg.bar(labels, gross, color=COLORS["slate"], width=0.68)
bg[-1].set_color(COLORS["amber"])
axg.axhline(bench_pct, ls="--", lw=1, color="grey")
# 显示文字：各动量五分组未来 1 个月的毛收益率
# 显示文字：标的范围为 100 只 ETF，每月调仓；虚线代表全体标的的等权组合
add_message_title(
    axg,
    "Forward 1-month return by momentum quintile, gross",
    subtitle="100-ETF universe, monthly rebalance; dashed line is the equal-weight universe",
)
# 显示文字：动量五分组
axg.set_xlabel("Momentum quintile")
# 显示文字：未来 1 个月的收益率，%
axg.set_ylabel("Forward 1-month return, %")
for x, v in zip(labels, gross):
    axg.text(x, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=10)
axg.margins(y=0.16)

bn = axn.bar(labels, net_bps, color=COLORS["slate"], width=0.68)
bn[-1].set_color(COLORS["amber"])
axn.axhline(0, ls="--", lw=1, color="grey")
# 显示文字：同一批分组扣除等权基准收益后的表现
# 显示文字：各组收益率减同月全体标的收益率，单位为基点
add_message_title(
    axn,
    "The same buckets net of the equal-weight universe",
    subtitle="Bucket return minus the universe return in the same month, in basis points",
)
# 显示文字：动量五分组（1 = 最差 → 5 = 最好）
axn.set_xlabel("Momentum quintile  (1 = worst  →  5 = best)")
# 显示文字：扣除市场基准后的收益率，基点/月
axn.set_ylabel("Net of market, bps / month")
for x, v in zip(labels, net_bps):
    axn.text(
        x,
        v + (0.8 if v >= 0 else -0.8),
        f"{v:.0f}",
        ha="center",
        va="bottom" if v >= 0 else "top",
        fontsize=10,
    )
axn.margins(y=0.20)
# 显示文字：两幅柱状图均展示五个动量组。左图按百分比绘出各组未来 1 个月的毛收益率，虚线标示全体标的等权组合的收益率。右图按基点绘出相同分组扣除该基准后的收益率，虚线标示零值。两图都以琥珀色突出最高组，每根柱子均标注其数值。
show_with_alt(
    fig,
    "Two bar panels over the five momentum quintiles. The left panel plots each "
    "bucket's gross forward 1-month return in percent against a dashed line at the "
    "equal-weight universe return; the right panel plots the same buckets net of that "
    "universe, in basis points, against a dashed zero line. The top quintile is "
    "highlighted in amber in both panels and every bar is labelled with its value.",
)

# %% [markdown]
# **读图。** 看毛收益，五组彼此接近，也都靠近代表基准的虚线。各组所赚收益的大部分是贝塔收益，即标的整体上涨期间，仅仅持有资产就能获得的回报。右图减去全体标的的收益后，留下了动量*倾斜*：较低组的相对收益为负，较高组为正，整体排序大体符合过去动量的高低。上表给出了具体收益率，图的用处是看清各组次序，以及它们与基准之间的差距。由于同一个基准会被抵消，最高组减最低组的收益率差在扣除基准前后都一样。旁边还列出了多空组合的 t 统计量，应先看它，再解读收益率差。全样本中的确看到了动量的痕迹，但幅度很小。一个横跨二十年的平均数可能掩盖很多细节，所以下一节按年代拆分样本。

# %% [markdown]
# <a id="4-is-it-lumpy-but-present-or-an-artifact-split-by-era"></a>
#
# ## 4. 效应虽不均匀却始终存在，还是纯属样本现象？按年代拆分
#
# 真实机制的影响往往*强弱不均，却仍有迹可循*。按时间划分样本后，它应该还能看得到，只是各时期未必同样强。如果某种效应完全局限在一个时期，它的这种表现本身就揭示了它的性质。把样本分成前后两半，在两段中分别重做排序。请记住从机制本身就能推出的一个警示：一旦人人都会解读相同的价格历史，来自信息的优势便会**衰减**。

# %%
wide_era = wide.with_columns(
    era=pl.when(pl.col("timestamp") < pl.date(2016, 1, 1))
    .then(pl.lit("2006–2015"))
    .otherwise(pl.lit("2016–2025"))
)
rows = []
for era in ["2006–2015", "2016–2025"]:
    e = wide_era.filter(pl.col("era") == era)
    q1 = (e["1"] - e["bench"]).mean() * 1e4
    q5 = (e["5"] - e["bench"]).mean() * 1e4
    ls_e = (e["5"] - e["1"]).drop_nulls()
    rows.append(
        {
            "era": era,
            "Q1_net_bps": round(q1),
            "Q5_net_bps": round(q5),
            "spread_bps": round(q5 - q1),
            "ls_t": round(ls_e.mean() / ls_e.std() * np.sqrt(ls_e.len()), 2),
            "months": e.height,
        }
    )
era_tbl = pl.DataFrame(rows)
print(era_tbl)

# %%
fig, ax = plt.subplots(figsize=(9, 5))
eras = era_tbl["era"].to_list()
q1_bps, q5_bps, spreads = (
    era_tbl["Q1_net_bps"].to_list(),
    era_tbl["Q5_net_bps"].to_list(),
    era_tbl["spread_bps"].to_list(),
)
x = np.arange(len(eras))
w = 0.38
# 显示文字：最差五分组（Q1）
ax.bar(x - w / 2, q1_bps, w, label="Worst quintile (Q1)", color=COLORS["slate"])
# 显示文字：最佳五分组（Q5）
ax.bar(x + w / 2, q5_bps, w, label="Best quintile (Q5)", color=COLORS["amber"])
for xi, (q1, q5, sp) in enumerate(zip(q1_bps, q5_bps, spreads)):
    ax.text(
        xi - w / 2, q1, f"{q1:.0f}", ha="center", va="bottom" if q1 >= 0 else "top", fontsize=10
    )
    ax.text(
        xi + w / 2, q5, f"{q5:.0f}", ha="center", va="bottom" if q5 >= 0 else "top", fontsize=10
    )
    # 显示文字：收益率差 `{sp:.0f}` 个基点
    ax.text(xi, max(q1, q5) + 3, f"spread {sp:.0f} bps", ha="center", va="bottom", fontsize=11)
ax.axhline(0, lw=0.8, color="grey")
ax.set_xticks(x)
ax.set_xticklabels(eras)
# 显示文字：未来 1 个月扣除市场基准后的收益率，基点/月
ax.set_ylabel("Forward 1-month return, net of market, bps / month")
# 显示文字：按十年分段，第 1 组和第 5 组相对于全体标的的净收益
# 显示文字：以基点表示的月均值；标注的差距为第 5 组减第 1 组
add_message_title(
    ax,
    "Quintile 1 and quintile 5 net of the universe, by decade",
    subtitle="Monthly average in basis points; the labelled gap is quintile 5 minus quintile 1",
)
ax.legend(frameon=False, loc="lower right")
ax.margins(y=0.2)
# 显示文字：一张分组柱状图，每个十年对应一对柱子：灰蓝色代表动量最差组，琥珀色代表最好组。柱高为扣除等权基准后的月均收益率，以基点计，与零线对照。每根柱子都标上数值，每对柱子上方还标出第 5 组减第 1 组的收益率差。
show_with_alt(
    fig,
    "A grouped bar chart with one pair of bars per decade: the worst momentum quintile "
    "in slate and the best in amber, each plotted as its monthly average net of the "
    "equal-weight universe in basis points, against a zero line. Every bar is labelled "
    "with its value and the quintile 5 minus quintile 1 gap is annotated above each pair.",
)

# %% [markdown]
# **读图。** 扣除市场基准后，前十年最高组与最低组的差距较大，后十年则明显收窄；两段时期的收益率差都列在表中。一种解释是，来自信息的优势随着广为人知而减弱，这正是笔记本开头提出的机制所预期的结果。但目前只有提示性证据，还不足以证明这一解释。其一，在两个时期，可交易多空组合的收益均未达到统计显著，见 `ls_t` 列；其二，只把时间分成两段，切得仍然太粗。练习中会移动分界点，检查衰减现象是否稳定。

# %% [markdown]
# <a id="5-one-feasibility-check-how-fast-does-the-signal-turn-over"></a>
#
# ## 5. 一项可行性检查：信号换手有多快？
#
# 交易成本取决于换手，而换手又取决于每月排名的变化程度。这里用信号排名相邻两个月的自相关系数衡量其持续性。自相关越高，本月排名与上月越接近，需要交易的数量就越少。

# %% [markdown]
# 斯皮尔曼秩相关，就是对排名计算皮尔逊相关。对每两个相邻月份，按交易代码匹配两个月都出现的 ETF，只保留至少有 `MIN_NAMES` 个标的匹配成功的月份对，再对各对月份的相关系数取平均。

# %%
mom = monthly.select("timestamp", "symbol", "momentum").drop_nulls("momentum")
months = mom["timestamp"].unique().sort().to_list()
month_index = {t: i for i, t in enumerate(months)}
mom = mom.with_columns(mi=pl.col("timestamp").replace_strict(month_index, return_dtype=pl.Int32))
this_month = mom.select("symbol", "momentum", "mi")
prev_month = mom.select(
    "symbol", pl.col("momentum").alias("mom_prev"), (pl.col("mi") + 1).alias("mi")
)
pairs = (
    this_month.join(prev_month, on=["symbol", "mi"])
    .filter(pl.len().over("mi") >= MIN_NAMES)
    .with_columns(
        r_curr=pl.col("momentum").rank("average").over("mi"),
        r_prev=pl.col("mom_prev").rank("average").over("mi"),
    )
)
autocorr = pairs.group_by("mi").agg(rho=pl.corr("r_curr", "r_prev"))["rho"].mean()
# 显示文字：相邻月份排名的平均自相关系数：`{autocorr:.3f}`
print(f"Mean month-over-month rank autocorrelation: {autocorr:.3f}")
# 显示文字：（自相关高 → 排名持续性强 → 换手与成本相对较低。）
print("(High → the ranking is persistent → turnover and costs are modest.)")

# %% [markdown]
# <a id="6-what-the-eda-established-and-what-comes-next"></a>
#
# ## 6. 这次探索性分析说明了什么，下一步做什么？
#
# 由这次分析可以得到以下判断，并应同时注意各项结论的**限度**：
#
# - 扣除市场基准后，动量机制留下的倾斜主要**集中在排名靠前的组**。这个现象值得进一步做特征工程，但不足以单独据此交易。根据上面列出的 t 统计量，可交易的多空组合**并未达到统计显著**，而且所有结果都**尚未扣除成本**。
# - 这种效应**取决于市场环境**，后十年的组间差明显小于前十年。评估时必须考虑优势*在哪段时间*出现，因此我们采用**向前滚动验证**，不能依赖打乱时间顺序的评估或全样本平均值。
# - 上面的排名自相关系数显示，信号具有**持续性**。这意味着换手较低，成本不太可能将这点倾斜完全抵消。不过，到目前为止我们仍未扣除哪怕一个基点的交易成本。
#
# 这里做的还不是回测。图形提供的证据只是确认了存在*值得建模的现象*，同时也指出几项注意事项。本章接下来会把这些初步发现纳入严谨的评估流程：**固定研究设定**（§6.3）、**在没有信息泄漏的前提下向前滚动验证**（§6.5），并让搜索过程中的**每次尝试都可计数、可审查**（§6.7）。第 7 章再定义**可交易的标签**，把**观测重叠与有效样本量**考虑在内，然后才判断统计显著性是否可信。
