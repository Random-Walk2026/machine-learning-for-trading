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
# <a id="on-chain-fundamentals-defi-tvl-as-alternative-data"></a>
#
# # 链上基本面：将 DeFi 总锁仓价值用作另类数据
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应小节**：第 4.4 节（认识另类数据）
#
# <a id="purpose"></a>
#
# ## 目的
#
# 公有区块链记录每一笔交易，因此在其他市场可能属于商业秘密的信息，在链上却能直接读取：每个借贷池、交易所和金库中各存有多少资金。把一条链上各个协议中的存款价值加总，就是**总锁仓价值**，也是去中心化金融领域最接近传统基本面的指标。
#
# 它恰好可以用来探讨本节的问题：除了了解数据集衡量什么，更重要的是判断它值不值得接入。本笔记本检验一个直观假设，即资金流入 DeFi 是否领先于以太币价格上涨。大部分工作最终用来厘清现有数据能说明的其实非常有限。这是严谨评估另类数据时常见的结果，也是应该先评估、再集成的原因。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 学完本笔记本，你将能够：
#
# - 定义总锁仓价值，说明它能量度什么、又有哪些信息无法从中得到。
# - 加载单条区块链的 TVL 历史与配套价格序列，识别哪一项制约了可研究的时间范围。
# - 展示构成占比时，以真实总量为分母，而不只看选中的子集。
# - 将水平值转换成动量与状态特征，并明确各自的测量窗口。
# - 检验信号能否预测未来收益，并针对前瞻收益窗口的重叠调整检验。
# - 统计结论背后的独立观测数，并据此判断证据是否足以采取行动。
#
# <a id="prerequisites"></a>
#
# ## 先修知识
#
# 两项数据均免费，由同一个下载器缓存到本地，因此本笔记本无需联网：
#
# ```bash
# python data/crypto/onchain/download.py --dataset defillama
# python data/crypto/onchain/download.py --dataset coingecko
# ```
#
# <a id="cross-references"></a>
#
# ## 相关资料
#
# - **相关示例**：[`07_macro_data_alignment`](07_macro_data_alignment.ipynb)（对宏观序列同样严格处理公布时间）
# - **后续示例**：[`11_defi_tvl_evaluation`](11_defi_tvl_evaluation.ipynb)（将完整尽调框架用于相同的数据集）
#
# <a id="key-concepts"></a>
#
# ## 基本概念
#
# - **总锁仓价值（TVL）**：存入某条链的去中心化金融协议的加密资产，按当前价格折算的美元价值。
# - **链级 TVL**：一条区块链的总锁仓价值。**协议级 TVL** 则衡量单个应用。
# - **前瞻收益**：观察到信号*之后*，在指定时间窗口内实现的收益。信号要有价值，就必须能预测这个量。
# - **窗口重叠**：若前瞻收益的计算窗口长于采样间隔，相邻收益的大部分日期相同。因此相邻观测并不独立，假设彼此独立的检验会夸大显著性。

# %%
# 中文说明
# 链上基本面：获取并分析 DeFi 总锁仓价值，将其作为加密资产交易信号的候选另类数据。
"""On-Chain Fundamentals: DeFi TVL as Alternative Data - source and analyze DeFi TVL for crypto trading signals."""

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import statsmodels.api as sm
from plotly.subplots import make_subplots

from data import load_coingecko_ohlcv, load_defillama_chain_tvl
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 前瞻期限决定实际检验的问题。采用三十天，是考察 TVL 能否预测一个月的以太币收益，与常见市场叙事的时间尺度一致。同时日频观测会使这一期限的前瞻收益彼此重叠，第 6 部分须为此校正。

# %% tags=["parameters"]
CHAINS = ["Ethereum", "Solana", "BSC", "Arbitrum"]  # 按 TVL 排名前四的区块链
FORWARD_DAYS = 30  # 检验信号时所用的收益期限
MOMENTUM_DAYS = 30  # 衡量 TVL 增长的窗口
ZSCORE_DAYS = 90  # 判断 TVL 水平是否异常的参照窗口
REGIME_Z = 1.0  # 用于划分三个状态的偏离均值标准差倍数
RECENT_DAYS = 30  # 计算构成平均占比所用的回看窗口

# %% [markdown]
# <a id="1-what-total-value-locked-measures"></a>
#
# ## 1. 总锁仓价值衡量什么？
#
# 有人将以太币存入借贷协议后，这笔存款便由智能合约持有，任何人都能查看合约余额。将一条链上各协议的这些余额按当前价格折算成美元后加总，就得到 TVL。
#
# 这个定义有两项性质，都会影响对 TVL 的解读。第一，TVL 是**存量**，衡量不了资金流量。它无法区分新资金流入和已有存款升值。如果一条链的 TVL 与其原生代币价格同时翻倍，那么这条链并没有吸引任何新资金。第二，**锁仓资产以加密货币持有，TVL 以美元计价**。因此，币价下跌时，即使无人提款，TVL 也会下降。
#
# 下表列出数据供应商在推介材料中常给出的解读。这些都是假设，第 6 部分将检验其中一个。
#
# | 现象 | 常见解读 |
# |---------|----------------------|
# | TVL 增幅超过以太币价格涨幅 | 增长来自新资金流入，而非已有存款升值 |
# | 价格持稳，TVL 下降 | 资金流出，风险偏好下降 |
# | TVL 急升 | 新协议或新的收益机会吸引了存款 |
# | TVL 骤降 | 漏洞遭利用、发生连锁清算或市场普遍恐慌 |

# %% [markdown]
# <a id="2-the-tvl-history"></a>
#
# ## 2. TVL 的历史序列
#
# DeFi Llama 免费发布该序列，可以追溯到行业兴起之初。应先查看其完整长度，因为后面连接后的面板只保留其中一小部分，理解原因才能正确读懂结果。

# %%
total_tvl = (
    load_defillama_chain_tvl("total").sort("timestamp").with_columns(tvl_bn=pl.col("tvl_usd") / 1e9)
)
# 显示文字：观测数：`{len(total_tvl):,}`
print(f"Observations: {len(total_tvl):,}")
# 显示文字：历史范围：`{total_tvl['timestamp'].min()}` 至 `{total_tvl['timestamp'].max()}`
print(f"History: {total_tvl['timestamp'].min()} to {total_tvl['timestamp'].max()}")
# 显示文字：历史最高值：`{total_tvl['tvl_bn'].max():.0f}` 十亿美元
print(f"Highest level reached: ${total_tvl['tvl_bn'].max():.0f}bn")

# %% [markdown]
# 下方打印图形转折的几个关键点。峰值之后的各个关键点都以快照中还有后续数据为前提。下载器抓取截至当日的历史，因此若刷新时恰创新高，峰值后便没有数据；若当日恰是峰值之后的最低点，谷底之后也没有数据。两者都是正常快照，因此列表按条件构建。

# %%
_peak = total_tvl.filter(pl.col("tvl_bn") == pl.col("tvl_bn").max())
_peak_bn, _peak_at = _peak["tvl_bn"][0], _peak["timestamp"][0]
_landmarks = [("peak", _peak_bn, _peak_at)]
_post = total_tvl.filter(pl.col("timestamp") > _peak_at)
if len(_post):
    _trough = _post.filter(pl.col("tvl_bn") == pl.col("tvl_bn").min())
    _landmarks.append(("post-peak trough", _trough["tvl_bn"][0], _trough["timestamp"][0]))
    _rec = _post.filter(pl.col("timestamp") > _trough["timestamp"][0])
    if len(_rec):
        _high = _rec.filter(pl.col("tvl_bn") == _rec["tvl_bn"].max())
        _landmarks.append(("recovery high", _high["tvl_bn"][0], _high["timestamp"][0]))
_landmarks.append(("latest", total_tvl["tvl_bn"][-1], total_tvl["timestamp"][-1]))
for _label, _bn, _at in _landmarks:
    # 显示文字：`{_label:<18}`：`{_at}` 时为 `{_bn:>6.1f}` 十亿美元，相当于峰值的 `{_bn / _peak_bn:>5.0%}`
    print(f"  {_label:<18} ${_bn:>6.1f}bn on {_at}   {_bn / _peak_bn:>5.0%} of peak")
total_tvl.tail(3)

# %%
fig = px.line(
    total_tvl.to_pandas(),
    x="timestamp",
    y="tvl_bn",
    title="Total value locked across DeFi, full history",
    labels={"timestamp": "Date", "tvl_bn": "Total value locked (USD billions)"},
    color_discrete_sequence=[COLORS["blue"]],
)
fig.update_layout(height=380)
# 显示文字：折线图按日期展示公开完整历史期间整个 DeFi 市场的总锁仓价值，单位为十亿美元。
show_plotly_with_alt(
    fig,
    "Line chart of total value locked across DeFi over the full published history, in billions "
    "of dollars, against a date axis.",
)

# %% [markdown]
# <a id="which-chains-hold-it"></a>
#
# ### 哪些区块链承载了这些资产？
#
# 链级序列可用于拆解总量。这里加载规模居前的链，但各链占比均以**公布的总量**为分母，这样未被选中的其他链所占份额仍然可见。
#
# 剩余项那根柱是所有未单独加载链的合计，单列展示，不参与各条具名链的排名。如果所载各链合计占比少于一半，剩余项就会成为最长的一根柱。若将它混入排名，便会错把几百条链的总和当成某条链独占了大半市场。

# %%
chain_tvl = {}
for chain in CHAINS:
    series = load_defillama_chain_tvl(chain).sort("timestamp")
    chain_tvl[chain] = series
    # 显示文字：`{chain}`：自 `{series['timestamp'].min()}` 起有 `{len(series):,}` 条观测
    print(f"{chain}: {len(series):,} observations from {series['timestamp'].min()}")

# %%
recent_total = float(total_tvl.tail(RECENT_DAYS)["tvl_bn"].mean())
composition = pl.DataFrame(
    [
        {
            "chain": chain,
            "tvl_bn": float(series.tail(RECENT_DAYS)["tvl_usd"].mean()) / 1e9,
        }
        for chain, series in chain_tvl.items()
    ]
).sort("tvl_bn", descending=True)
composition = pl.concat(
    [
        composition,
        pl.DataFrame(
            {"chain": ["All other chains"], "tvl_bn": [recent_total - composition["tvl_bn"].sum()]}
        ),
    ]
).with_columns(share=pl.col("tvl_bn") / recent_total)

# 剩余项与具名链分开展示，不与它们一同排名。
_named = composition.head(composition.height - 1).sort("share", descending=True)
_residual = composition.row(-1, named=True)
_top = _named.row(0, named=True)
# 显示文字：已加载的最大链：`{_top['chain']}`，占总量的 `{_top['share']:.1%}`
print(f"Largest chain loaded:   {_top['chain']}, {_top['share']:.1%} of the total")
# 显示文字：其他已加载链：占总量的 `{_named['share'].sum() - _top['share']:.1%}`
print(f"Other chains loaded:    {_named['share'].sum() - _top['share']:.1%} of the total")
# 显示文字：未单独加载的链：占总量的 `{_residual['share']:.1%}`，并为一根剩余项柱
print(f"Not loaded separately:  {_residual['share']:.1%} of the total, in one residual bar")
# 显示文字：已加载的最大链，与其余所有柱之和相比为 `{('more' if _top['share'] > 1 - _top['share'] else 'less')}`
print(
    f"The largest chain loaded holds "
    f"{'more' if _top['share'] > 1 - _top['share'] else 'less'} than every other bar combined"
)
composition

# %%
# 显示文字：各链占总锁仓价值的比例，取 `{RECENT_DAYS}` 天平均
fig = px.bar(
    composition.to_pandas(),
    x="share",
    y="chain",
    orientation="h",
    title=f"Share of total value locked by chain, {RECENT_DAYS}-day average",
    labels={"share": "Share of total value locked", "chain": ""},
    color_discrete_sequence=[COLORS["blue"]],
)
fig.update_layout(height=320, xaxis_tickformat=".0%", yaxis=dict(categoryorder="total ascending"))
# 显示文字：水平柱状图展示回看窗口中各链占总锁仓价值的平均比例。每条已加载的链各占一根柱，未单独加载的链合并为剩余项。分母均为公布的总量。
show_plotly_with_alt(
    fig,
    "Horizontal bar chart of each chain's share of total value locked, averaged over the "
    "trailing window, with one bar per chain loaded and a residual bar for the chains not "
    "loaded separately. Shares are measured against the published total.",
)

# %% [markdown]
# 上面打印的占比正是拆解构成的目的。用公布总量作分母，样本外各链的份额就不会消失，剩余项表示所选链未覆盖的行业部分。若一条链超过其他各柱之和，「DeFi 总量」主要反映该链的走势；有关总量的发现未必适用于整个行业。

# %% [markdown]
# <a id="3-the-price-series-and-what-bounds-the-study"></a>
#
# ## 3. 价格序列与研究范围的限制
#
# 检验 TVL 是否预测收益需要价格。CoinGecko 的免费层仅提供最近 365 天。因此无论 TVL 历史多长，连接后最多只剩一年。这是限制结论的核心条件，第 6 部分还会再次考察。
#
# 免费层还会在当日零点记录后追加盘中实时快照，最后一个自然日因此可能出现两次。任何连接之前，先将每天压缩至最新一行。

# %%
eth = load_coingecko_ohlcv("ethereum").unique(subset="timestamp", keep="last", maintain_order=True)
# 显示文字：价格观测数：`{len(eth):,}`
print(f"Price observations: {len(eth):,}")
# 显示文字：窗口：`{eth['timestamp'].min()}` 至 `{eth['timestamp'].max()}`
print(f"Window: {eth['timestamp'].min()} to {eth['timestamp'].max()}")
# 显示文字：该窗口舍弃的 TVL 历史：`{(eth['timestamp'].min() - total_tvl['timestamp'].min()).days:,}` 天
print(
    f"TVL history that window discards: {(eth['timestamp'].min() - total_tvl['timestamp'].min()).days:,} days"
)

# %%
panel = (
    total_tvl.join(
        eth.rename({"price_usd": "eth_price", "volume_usd": "eth_volume"}),
        on="timestamp",
        how="inner",
    )
    .sort("timestamp")
    .select("timestamp", "tvl_bn", "eth_price", "eth_volume")
)
# 显示文字：连接后的面板：`{len(panel):,}` 行，从 `{panel['timestamp'].min()}` 至 `{panel['timestamp'].max()}`
print(
    f"Joined panel: {len(panel):,} rows, {panel['timestamp'].min()} to {panel['timestamp'].max()}"
)
panel.tail(3)

# %%
_level_corr = float(panel.select(pl.corr("tvl_bn", "eth_price")).item())
# 显示文字：在交集窗口内，两个水平序列的皮尔逊相关系数：`{_level_corr:.2f}`
print(f"Pearson correlation of the two levels over the joined window: {_level_corr:.2f}")

# %%
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.1,
    subplot_titles=("Total value locked", "Ether price"),
)
fig.add_trace(
    go.Scatter(
        x=panel["timestamp"],
        y=panel["tvl_bn"],
        line=dict(color=COLORS["blue"]),
        fill="tozeroy",
        fillcolor="rgba(10, 22, 40, 0.15)",  # COLORS["blue"] 的半透明色
        name="TVL",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=panel["timestamp"], y=panel["eth_price"], line=dict(color=COLORS["amber"]), name="ETH"
    ),
    row=2,
    col=1,
)
# 显示文字：十亿美元
fig.update_yaxes(title_text="USD billions", row=1, col=1)
fig.update_yaxes(title_text="USD", row=2, col=1)
# 显示文字：共同窗口内的总锁仓价值与以太币价格
fig.update_layout(
    height=560,
    showlegend=False,
    title="Total value locked and the ether price over the joined window",
)
# 显示文字：两幅图上下排列，共用合并后面板的日期轴。上图是总锁仓价值（十亿美元），下图是以太币价格（美元）。
show_plotly_with_alt(
    fig,
    "Two stacked panels sharing one date axis over the joined panel's window: total value "
    "locked in billions of dollars above, the ether price in dollars below.",
)

# %% [markdown]
# 上面的相关性源于 TVL 的构造。它是加密资产持仓折算的美元价值，天然会随资产价格变动，并不代表发现了值得检验的预测关系。因此，若要检验 TVL 能否预测价格，就不能简单再用另一种形式的价格。本例的特征采用增长率及 z 分数，而不直接使用水平值。

# %% [markdown]
# <a id="4-features"></a>
#
# ## 4. 构建特征
#
# 这里计算三个量，并在各自的名称里标明窗口。它们是动量窗口内的增长率、将水平值相对于较长窗口标准化所得的 z 分数（使「高」与「低」有明确参照），以及 z 分数对应的状态标签。

# %%
features = panel.with_columns(
    tvl_growth=pl.col("tvl_bn").pct_change(MOMENTUM_DAYS),
    eth_return=pl.col("eth_price").pct_change(MOMENTUM_DAYS),
    tvl_zscore=(pl.col("tvl_bn") - pl.col("tvl_bn").rolling_mean(ZSCORE_DAYS))
    / pl.col("tvl_bn").rolling_std(ZSCORE_DAYS),
).with_columns(
    # z 分数的回看窗口尚未填满时，该行应保持未分类。若将预热期归入中性区间，就会把一百天「没有测量」的日期放进后来被当作有效测量的一组。
    tvl_regime=pl.when(pl.col("tvl_zscore").is_null())
    .then(pl.lit(None, dtype=pl.String))
    .when(pl.col("tvl_zscore") > REGIME_Z)
    .then(pl.lit("expansion"))
    .when(pl.col("tvl_zscore") < -REGIME_Z)
    .then(pl.lit("contraction"))
    .otherwise(pl.lit("neutral"))
)
features.select("timestamp", "tvl_bn", "tvl_growth", "tvl_zscore", "tvl_regime").tail(5)

# %% [markdown]
# <a id="5-the-forward-return"></a>
#
# ## 5. 前瞻收益
#
# 信号必须预测在观察到它*之后*实现的收益，所以用前瞻窗口两端的价格直接计算。不要将历史收益简单平移，因为历史收益按动量窗口衡量；只有该窗口与前瞻期限碰巧等长时，将其平移才恰好得到所求的前瞻收益。

# %%
tested = features.with_columns(
    forward_return=pl.col("eth_price").shift(-FORWARD_DAYS) / pl.col("eth_price") - 1
).drop_nulls(["tvl_growth", "forward_return"])

# 显示文字：同时有信号与前瞻收益的行数：`{len(tested):,}`
print(f"Rows with both a signal and a forward return: {len(tested):,}")
# 显示文字：信号日期：`{tested['timestamp'].min()}` 至 `{tested['timestamp'].max()}`
print(f"Signal dates: {tested['timestamp'].min()} to {tested['timestamp'].max()}")

# %% [markdown]
# <a id="6-testing-the-hypothesis-and-counting-the-evidence"></a>
#
# ## 6. 检验假设，清点证据
#
# 最直观的是按市场状态分组，比较各组平均前瞻收益。另类数据评估也最容易在这里出错，因为这张表看上去像证据，仅凭均值却还不能说明问题。

# %%
by_regime = (
    tested.drop_nulls("tvl_regime")
    .group_by("tvl_regime")
    .agg(
        pl.len().alias("days"),
        pl.col("forward_return").mean().alias("mean_forward_return"),
        pl.col("forward_return").std().alias("std_forward_return"),
    )
    .sort("mean_forward_return", descending=True)
)
by_regime

# %% [markdown]
# <a id="what-those-means-are-worth"></a>
#
# ### 这些均值究竟有多可靠？
#
# 均值需要配标准误，常规算法要除以行数的平方根。这里有两重问题：相邻行的前瞻窗口重叠；属于同一状态的日子又不一定首尾相接，简单改一个除数无法描述其依赖结构。
#
# 下面的回归所用估计量可以同时处理二者。以前瞻收益对三个状态指示变量作无截距回归，各系数就是对应状态的均值；再于按时间排序的日频样本上计算 Newey-West 协方差，就能依据窗口实际重叠的位置为每个均值估算标准误。

# %%
regimes = sorted(tested.drop_nulls("tvl_regime")["tvl_regime"].unique().to_list())
labelled = tested.drop_nulls("tvl_regime").sort("timestamp")
indicators = np.column_stack(
    [(labelled["tvl_regime"] == regime).to_numpy().astype(float) for regime in regimes]
)
regime_fit = sm.OLS(labelled["forward_return"].to_numpy(), indicators).fit(
    cov_type="HAC", cov_kwds={"maxlags": FORWARD_DAYS - 1}
)
regime_means = pl.DataFrame(
    {
        "tvl_regime": regimes,
        "mean_forward_return": regime_fit.params,
        "standard_error": regime_fit.bse,
        "t_statistic": regime_fit.tvalues,
    }
).sort("mean_forward_return", descending=True)
regime_means

# %% [markdown]
# 上面的每个 t 统计量检验某个状态的均值是否为零，这与问题并不相同。「TVL 是否预测收益」意味着状态*之间*应有差异。因此应在同样校正后的协方差下比较各系数，拟合后的模型可直接完成该检验。

# %%
contrasts = []
for left in range(len(regimes)):
    for right in range(left + 1, len(regimes)):
        weights = np.zeros(len(regimes))
        weights[left], weights[right] = 1.0, -1.0
        test = regime_fit.t_test(weights)
        contrasts.append(
            {
                "comparison": f"{regimes[left]} minus {regimes[right]}",
                # `t_test` 返回的各项是数组。转换前先用 ravel 展平，否则 NumPy 会提示将数组转为标量的警告，警告也会被保存在执行后的笔记本中。
                "difference": float(np.ravel(test.effect)[0]),
                "standard_error": float(np.ravel(test.sd)[0]),
                "t_statistic": float(np.ravel(test.tvalue)[0]),
                "p_value": float(np.ravel(test.pvalue)[0]),
            }
        )
pl.DataFrame(contrasts)

# %%
# 显示文字：各 TVL 状态的平均前瞻收益及 Newey-West 标准误
fig = px.bar(
    regime_means.to_pandas(),
    x="tvl_regime",
    y="mean_forward_return",
    error_y="standard_error",
    title="Mean forward return by TVL regime, with Newey-West standard errors",
    labels={
        "tvl_regime": f"TVL regime, {ZSCORE_DAYS}-day z-score",
        "mean_forward_return": f"Mean {FORWARD_DAYS}-day forward return",
    },
    color_discrete_sequence=[COLORS["blue"]],
)
fig.update_layout(height=400, yaxis_tickformat=".0%")
# 显示文字：柱状图展示各 TVL 状态下以太币的平均前瞻收益，误差线表示 Newey-West 标准误。分组由回看窗口的 TVL z 分数确定。
show_plotly_with_alt(
    fig,
    "Bar chart of the mean forward ether return in each TVL regime, with Newey-West standard "
    "errors as error bars. The regimes are the buckets the trailing TVL z-score falls into.",
)

# %% [markdown] tags=["results"]
# 应先读系数差异检验表。待检验的假设是 TVL 扩张后收益较高、收缩后收益较低，因此应看按校正协方差估计的收缩与扩张两组之差；这里的估计不支持该假设。三个组的排列也值得看：如果 z 分数与收益单调相关，定义为无信号的中间组就不该在任何一个方向上给出最极端的均值。一种可能只是把噪声分成了三份，现有样本无法区分这一解释与其他解释。三个对比还是在下文所数的少量独立窗口上做的三次检验，因此其中某一次达到阈值也不足以说明太多。
#
# <a id="the-same-question-as-a-regression"></a>
#
# ### 让回归回答同一个问题
#
# 线性检验以前瞻收益对 TVL 增长率回归。未经校正的 t 统计量将各天视作独立抽样，这与窗口重叠相矛盾。Newey-West 校正按观测到的序列依赖程度扩大标准误。最大滞后阶数取前瞻期限减一，因为重叠正好延伸到那里。

# %%
signal = tested["tvl_growth"].to_numpy()
outcome = tested["forward_return"].to_numpy()
design = sm.add_constant(signal)

naive = sm.OLS(outcome, design).fit()
corrected = sm.OLS(outcome, design).fit(cov_type="HAC", cov_kwds={"maxlags": FORWARD_DAYS - 1})

# 显示文字：TVL 增长率与前瞻收益的相关系数：`{tested.select(pl.corr('tvl_growth', 'forward_return')).item():+.3f}`
print(
    f"Correlation between TVL growth and the forward return: {tested.select(pl.corr('tvl_growth', 'forward_return')).item():+.3f}"
)
print(f"Slope: {naive.params[1]:+.3f}")
# 显示文字：假设各天独立时的 t 统计量：`{naive.tvalues[1]:+.2f}`
print(f"t-statistic assuming independent days: {naive.tvalues[1]:+.2f}")
# 显示文字：对窗口重叠校正后的 t 统计量：`{corrected.tvalues[1]:+.2f}`
print(f"t-statistic with the overlap corrected: {corrected.tvalues[1]:+.2f}")
# 显示文字：样本中独立的三十天窗口数：`{len(tested) / FORWARD_DAYS:.0f}`
print(f"Independent thirty-day windows in the sample: {len(tested) / FORWARD_DAYS:.0f}")

# %% [markdown] tags=["results"]
# 最后一行的窗口数决定了如何解读本节结果。对于跨度为一个月的前瞻收益，即使每天观测，一年也只能提供少数几个独立窗口。无论日频数据有多少行，这样的样本量都不足以证实这种强度的关系。
#
# **研究的瓶颈在于价格数据源，而非 TVL 序列。** DeFi Llama 免费提供整个行业的完整 TVL 历史，但价格数据的免费档只覆盖最近一年。要扩展这项研究，需要更长的价格历史，第 2 章介绍的交易所数据源可以提供。只有延长价格历史，才能使这个问题有望得到回答，再怎么微调信号也无法弥补这一限制。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. TVL 是以美元计价的加密资产存量，因其构造本就会随资产价格波动。检验价格预测能力时，应使用增长率或标准化水平，不能直接用原始水平值。
# 2. 展示构成须以真实总量为分母。若只比较选中的四条链，无论它们实际占多少市场，图表永远都会被填满。
# 3. 以窗口两端价格直接计算前瞻收益。平移历史收益仅在回看窗口与前瞻期限等长时成立，任一参数一改变，结果就会悄然出错。
# 4. 每天取一个三十日前瞻收益，相当于对各窗口进行三十次彼此重叠的观察，行数不能视为样本量。应以实际重叠长度为滞后阶数，使用 Newey-West 协方差校正。直接把行数除以某个数会预设一种数据未必具有的依赖结构。
# 5. 将状态划为三组总能排出一个均值次序。应在同一套校正协方差下，把各组均值估计为状态指示变量的系数，将标准误画在图上。同时看统计量与均值排列：如果定义为「无信号」的那组均值最极端，这本来就符合把噪声分成三份的样子，个别 t 统计量并不能推翻这种可能。
# 6. 另类数据研究的瓶颈往往来自配套数据。这里免费 TVL 序列覆盖整个行业历史，而免费价格仅有最近一年，最终能得出多强的结论由价格覆盖期决定。
#
# **下一步**：[`11_defi_tvl_evaluation`](11_defi_tvl_evaluation.ipynb) 将本章的完整
# 尽调框架用于同一数据集，考察信号、质量、法律风险和成本。
