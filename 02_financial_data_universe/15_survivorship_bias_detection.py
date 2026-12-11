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

# %% [markdown] tags=[]
# <a id="survivorship-bias-detection-and-quantification"></a>
#
# # 检测并量化幸存者偏差
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# `01_us_equities_eda` 最后留下一个疑点：**美国股票面板**记录有 777 个代码退出，而每次退出都发生在 2014 年或之后。本篇接着研究一个对回测结果有直接影响的问题：
#
# > 在面板*确实记录了退出*的窗口内，如果一个组合悄悄删去后来退出的证券，它的收益会被高估多少？
#
# 要分三步回答，最费工夫的是中间一步：
#
# 1. **查看退出记录**，弄清面板对退出证券记录了什么，又缺少什么。
# 2. **修复收益序列。** 名为复权的价格中仍有未经调整的公司行为。若不纠正，它们不只是增加噪声，甚至会把结论的正负号颠倒。
# 3. **量化偏差**，为面板无法观测的那一项建模：最后一次报价*之后*，持有人究竟收到了多少。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 区分已退出面板与一直留到最后日期的证券。
# - 分清价格面板能看到的内容（价格路径到末次报价为止）与退市研究需要的内容（最终结果），理解为何这道缺口迫使我们建模。
# - 根据收益特征发现未调整的拆并股或重组，追踪少数错误行怎样影响主要结论。
# - 利用 CRSP 数据校准退市情景，给偏差估计加上百分位区间。
# - 区分*幸存情况*的完整性和*投资范围*的完整性。
#
# <a id="book-reference"></a>
#
# ## 对应书中章节
#
# 第 2 章 §2.3（数据质量框架中的幸存者偏差）。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - `ML4T_DATA_PATH` 下已有美国股票 Parquet 数据，加载器为 `data.load_us_equities`。
# - 请先阅读 `01_us_equities_eda`。

# %% tags=[]
# 中文说明
# 幸存者偏差检测：量化美国股票面板中的偏差。
"""Survivorship Bias Detection — quantifying bias in the US equities panel."""

import pickle
from datetime import date, timedelta

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display
from plotly.subplots import make_subplots

from data import load_us_equities
from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt, show_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 声明参数
#
# 本章引用的蒙特卡洛偏差估计以此随机种子为准，覆盖种子会改变报告的数字。
#
# `ANALYSIS_START` 是需要说明选择依据的参数。§1 表明面板在 2014 年以前没有记录任何退出，若窗口开始得更早，最早几年测量的退市率便会按构造等于零。从 2014 年到面板最后一天，是它唯一像实际动态投资范围一样记录成员变化的区间。
#
# `MAX_TRUSTED_RETURN` 是单侧阈值，原因在于它所表达的含义：多头最多亏光全部投入，因此可能大得离谱的日收益只会出现在盈利方向。`MIN_SESSION_COVERAGE` 是将某日认定为真实交易日所需的最低报价覆盖比例。§3 会同时使用这两个参数。

# %% tags=["parameters"]
SEED = 42
N_SIMS = 1000  # 每种情景的蒙特卡洛抽样次数
MC_BAND = (10, 90)  # 为每种情景的偏差报告的百分位区间
ANALYSIS_START = "2014-01-01"
MAX_TRUSTED_RETURN = 1.0
MIN_SESSION_COVERAGE = 0.2

# %% tags=[]
set_global_seeds(SEED)

PALETTE = {  # 下方所有图统一取用该设置，不在各绘图单元内自行定义
    "survivors": COLORS["copper"],  # 有偏组合：只纳入幸存者，会给出错误答案
    "universe": COLORS["blue"],  # 全体起始投资范围：参照组合
    "bull": COLORS["slate"],
    "stress": COLORS["neutral"],
    "gap": COLORS["amber_light"],
    "rule": COLORS["neutral"],
}

# %% [markdown] tags=[]
# <a id="1-the-exit-record"></a>
#
# ## 1. 退出记录
#
# 若某代码最后一条记录早于面板的最后日期，就说它已经*退出*面板。其他代码在行情源停止时仍有报价。

# %% tags=[]
wiki = load_us_equities()

# 显示文字：面板形状：`{wiki.shape}`
print(f"Panel shape: {wiki.shape}")
# 显示文字：日期范围：`{wiki['timestamp'].min()}` 至 `{wiki['timestamp'].max()}`
print(f"Date range: {wiki['timestamp'].min()} to {wiki['timestamp'].max()}")
# 显示文字：不同代码数：`{wiki['symbol'].n_unique():,}`
print(f"Unique symbols: {wiki['symbol'].n_unique():,}")

# %% tags=[]
dataset_end = wiki["timestamp"].max()

lifespans = (
    wiki.group_by("symbol")
    .agg(
        [
            pl.col("timestamp").min().alias("first_date"),
            pl.col("timestamp").max().alias("last_date"),
            pl.len().alias("trading_days"),
        ]
    )
    .with_columns((pl.col("last_date") < dataset_end).alias("has_left"))
)

n_total = lifespans.height
n_left = lifespans.filter(pl.col("has_left")).height
n_survived = n_total - n_left

# 显示文字：面板最后日期：`{dataset_end}`
print(f"Panel final date: {dataset_end}")
# 显示文字：代码总数：`{n_total:,}`
print(f"Total symbols:    {n_total:,}")
# 显示文字：仍有报价：`{n_survived:,}`（`{n_survived / n_total:.1%}`）
print(f"Still quoted:     {n_survived:,} ({n_survived / n_total:.1%})")
# 显示文字：已退出面板：`{n_left:,}`（`{n_left / n_total:.1%}`）
print(f"Left the panel:   {n_left:,} ({n_left / n_total:.1%})")

# %% tags=[]
exits_by_year = (
    lifespans.filter(pl.col("has_left"))
    .with_columns(pl.col("last_date").dt.year().alias("year"))
    .group_by("year")
    .agg(pl.len().alias("exits"))
    .sort("year")
)
exits_by_year

# %% [markdown] tags=[]
# <a id="the-exit-record-starts-abruptly"></a>
#
# ### 退出记录在某个时点突然出现

# %% tags=[]
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=exits_by_year["year"].to_list(),
        y=exits_by_year["exits"].to_list(),
        marker_color=PALETTE["survivors"],
        name="Symbols leaving the panel",
    )
)
# 显示文字：按最后观测年份统计退出面板的代码数
# 显示文字：最后观测年份
fig.update_layout(
    title="Symbols leaving the panel, by year of last observation",
    xaxis_title="Year of last observation",
    yaxis_title="Symbols",
    xaxis=dict(range=[lifespans["first_date"].min().year - 1, dataset_end.year + 1]),
    height=420,
    showlegend=False,
)
# 显示文字：柱状图展示各年最后一次出现的代码数，横轴覆盖五十多年，几乎整条轴都是空的。只有最后几个年份出现柱形，最高一根位于面板结束的右端。
show_plotly_with_alt(
    fig,
    "A bar chart of how many symbols were last observed in each year, over an axis "
    "spanning more than five decades. The axis is empty for almost its whole length. Bars "
    "appear only in the final handful of years, rising to their tallest at the right-hand "
    "edge where the panel ends.",
)

# %% [markdown] tags=[]
# <a id="reading-the-chart"></a>
#
# ### 解读图表
#
# 这个面板长达五十六年，柱形却只占据最后五个日历年，即从 2014 年一直到 2018 年 3 月停止更新。其余年份全部空白。
#
# 这不能用来描述股票市场。面板所覆盖的历史中，一直都有企业被收购、私有化或破产；安然早在 2002 年 1 月就从纽约证券交易所退市。本文件的退出记录里没有它，是因为整个文件里根本没有它。这张图揭示的是**数据的收集过程**：早先并未采集退出信息，直到约 2014 年才开始记录。
#
# 原因在于面板的数据来源。它取自社区维护的 Quandl WIKI 行情源：先选项目运行时仍存在的证券，再把每个证券的历史回填到自身 IPO。此前已经消失的代码从未被加入，因此也没有退出记录。行情源上线后，在其运行期间离开的代码*才*被记录。后来贡献者的兴趣逐渐减退，行情源于 2018 年 3 月停止。
#
# 这就是使用免费公开数据的代价，具体后果是：**对于 2014 年以前的时期，面板无法告诉我们漏掉了什么。** 并非偏差很小，而是根本不知道。只有从 2014 年到最终日期，这个面板才表现得像持续跟踪的投资范围，所以本篇只测量这段窗口。

# %% [markdown] tags=[]
# <a id="2-what-the-panel-cannot-tell-us"></a>
#
# ## 2. 面板无法告诉我们什么？
#
# 即使准确知道哪些代码退出，为什么还要对退出结果建模，不能直接查它们后来怎样了吗？
#
# 因为面板没有记录。它只有十四列：`symbol`、`timestamp`、原始 OHLCV、`ex-dividend`、`split_ratio` 以及五个 `adj_*` 复权字段，再无其他信息。
#
# | 所需信息 | 通常记录在哪里 | 本面板是否提供？ |
# |---|---|---|
# | 交易期间的价格路径 | `adj_close` | 是 |
# | 证券*为什么*停止交易 | CRSP `DLSTCD`（退市原因代码） | **否** |
# | 末次报价*之后*持有人实际收到的价值 | CRSP `DLRET`（退市收益率） | **否** |
#
# 末次报价不等于终值。公司被收购时，股票停止报价后股东才收到交易对价。公司清算时，股东获得剩余财产，金额往往接近零，有时还需等待数月。这两类支付都不会出现在价格文件里。
#
# 问题甚至不止缺一列：面板连退出*日期*都未必能准确观察。§3 的一些代码消失之前好几天成交量为零、价格照搬旧报价，同时整个行情源的覆盖质量一直在下降。一个代码从本文件消失，可能表示“被收购”“已清算”，也可能只是“贡献者不再更新”。
#
# 因此，终端收益率**在这里不可观测，必须建模**。§4 利用已发表的 CRSP 结果比例构造三种情景。这是免费面板的实际代价，而非叙述风格的选择：用 CRSP 时，退市收益率已经是一列数据，§4 至 §6 的工作可以简化成一次 `join`。

# %% [markdown] tags=[]
# <a id="3-the-adjusted-prices-are-not-clean"></a>
#
# ## 3. 复权价格并不干净
#
# 测量前先做一项检查。偏差是两条复合收益序列之差，因此单条错误的日收益就会传导到总结果。要寻找的是市场不可能正常产生的收益。
#
# 多头仓位最多亏光本金，因此检查只看一侧：只有盈利可能大得难以置信。日收益若超过 `MAX_TRUSTED_RETURN`，要么是真正罕见的事件，要么是未经调整的公司行为。

# %% tags=[]
window_start = date.fromisoformat(ANALYSIS_START)
window_end = dataset_end  # 加载器返回 `date`

panel = wiki.filter(
    (pl.col("timestamp").dt.date() >= window_start) & (pl.col("timestamp").dt.date() <= window_end)
)

# Universe = symbols quoted within the first month of the window.
first_month = window_start + timedelta(days=30)
universe = (
    panel.group_by("symbol")
    .agg(pl.col("timestamp").min().alias("first_date"))
    .filter(pl.col("first_date").dt.date() <= first_month)["symbol"]
    .to_list()
)
panel = panel.filter(pl.col("symbol").is_in(universe))

returns = (
    panel.sort(["symbol", "timestamp"])
    .with_columns(
        [
            (pl.col("adj_close") / pl.col("adj_close").shift(1).over("symbol") - 1).alias("ret"),
            pl.col("volume").shift(1).over("symbol").alias("prev_volume"),
        ]
    )
    .drop_nulls("ret")
)

# 显示文字：窗口：`{window_start}` 至 `{window_end}`
print(f"Window: {window_start} to {window_end}")
# 显示文字：起始投资范围：`{len(universe):,}` 个代码、`{len(returns):,}` 条日收益
print(f"Universe at start: {len(universe):,} symbols, {len(returns):,} daily returns")

# %% tags=[]
# 查看窗口内最大的单日涨幅，并在旁边列出公司的行为调整字段。
returns.sort("ret", descending=True).head(6).select(
    ["symbol", "timestamp", "close", "adj_close", "split_ratio", "prev_volume", "ret"]
)

# %% [markdown] tags=[]
# 这些都是复权流程漏掉的公司行为，而 `split_ratio` 列没有为其中任何一次记录拆并股：
#
# - **HERO**（Hercules Offshore）于 2015-11-06 完成美国《破产法》第 11 章重组。旧股注销，又用相同代码发行新股。跳点两侧是两种不同证券的报价，因此比值并非收益率。请注意跳点前几日成交量为零：重组完成前只是沿用陈旧报价。
# - **PCO**（Pendrell）于 2017-12-05 实施一百股并一股的反向拆股，但 `split_ratio` 列没有记录。
# - **EXXI**（Energy XXI）在破产重组后使用原代码重新上市。
#
# 价格已列于上表。共同点在于，这些跨越两个数量级的台阶都被打印成一个普通交易日的变动。
#
# 由此得到两条诊断规则。目的不是让数据看起来平滑，而是明确标记*“无法跨过这个事件计算收益”*，从而剔除该项，不把它缩减成看似合理的数：
#
# 1. 不采信大于 `MAX_TRUSTED_RETURN` 的日收益。
# 2. 如果前一交易日的**成交量为零**，也不采信根据它计算的日收益，因为分母是陈旧报价。
#
# 两条规则都以可观测证据触发，且不影响真实的暴跌。GT Advanced Technologies 于 2014-10-06 申请第 11 章破产保护，当日损失大部分市值，伴随数百万股真实成交。这是有效收益：亏损方向不受第一条单侧规则检查，成交量也通过第二条规则。

# %% tags=[]
returns = returns.with_columns(
    ((pl.col("ret") > MAX_TRUSTED_RETURN) | (pl.col("prev_volume") == 0)).alias("suspect")
)

n_suspect = returns.filter(pl.col("suspect")).height
n_suspect_symbols = returns.filter(pl.col("suspect"))["symbol"].n_unique()
# 显示文字：不采信的收益数：`{n_suspect:,}` / `{len(returns):,}`（`{n_suspect / len(returns):.4%}`）
print(f"Untrusted returns: {n_suspect:,} of {len(returns):,} ({n_suspect / len(returns):.4%})")
# 显示文字：受影响的代码数：`{n_suspect_symbols}` / `{len(universe):,}`
print(f"Symbols affected:  {n_suspect_symbols} of {len(universe):,}")

gtat = returns.filter((pl.col("symbol") == "GTAT") & (pl.col("ret") < -0.9))
# 显示文字：对照例：GTAT 申请第 11 章破产保护时确实发生了暴跌：
print("\nControl — GTAT's Chapter 11 filing, a real crash:")
print(gtat.select(["symbol", "timestamp", "ret", "prev_volume", "suspect"]))

# %% [markdown] tags=[]
# <a id="phantom-sessions"></a>
#
# ### 幽灵交易日
#
# 另一项异常来自日历而非价格。少数证券，尤以 LFVN 和 END 为代表，在美国市场休市日仍有报价。只有极少部分代码有交易记录的日期不应当作一个交易日，其横截面均值也不能当作组合收益。

# %% tags=[]
session_coverage = returns.group_by("timestamp").agg(pl.len().alias("quoted")).sort("timestamp")
real_sessions = session_coverage.filter(pl.col("quoted") >= MIN_SESSION_COVERAGE * len(universe))
phantom = session_coverage.filter(pl.col("quoted") < MIN_SESSION_COVERAGE * len(universe))

# 显示文字：保留的交易日：`{real_sessions.height:,}`
print(f"Sessions kept:    {real_sessions.height:,}")
# 显示文字：幽灵交易日：`{phantom.height}` 个（有报价的代码不足投资范围的 `{MIN_SESSION_COVERAGE:.0%}`）
print(
    f"Phantom sessions: {phantom.height} (fewer than {MIN_SESSION_COVERAGE:.0%} of the universe quoted)"
)
phantom

# %% [markdown] tags=[]
# 其中六个是美国市场假日：马丁·路德·金纪念日、总统日、耶稣受难日、阵亡将士纪念日、独立日和劳动节；2017-04-14 又是一次耶稣受难日。面板本不应该在这些日子出现报价。
#
# `2014-01-02` 则不同，它说明一条坏记录怎样引出另一条。当天市场确实开放，但看起来没有数据，因为计算*收益率*需要前一条报价，只有 LFVN 在 2014-01-01 有可供作差的报价——它偏偏在元旦也产生了记录。规则仍能抓到这个问题，这正是以数据证据而非仅以节假日日历定义规则的好处。

# %% tags=[]
returns = returns.filter(pl.col("timestamp").is_in(real_sessions["timestamp"].to_list()))

# %% [markdown] tags=[]
# <a id="4-delisting-outcome-scenarios"></a>
#
# ## 4. 退市结果情景
#
# 终端收益即末次报价后持有人收到的价值，在这里无法观测（§2）。因此我们对结果的*组合比例*建模，不预测某个具体退出证券的结局。
#
# 每种情景指定退出证券在三类退出原因中的比例，以及每一类给持有人的收益。比例来自 CRSP 汇总统计，收益率取自退市收益相关文献。
#
# **来源**
#
# - Eckbo 与 Lithell（2025），*Merger-Driven Listing Dynamics*（《并购驱动的上市动态》），JFQA，表 A1 的 B 面板，涵盖 2010–2020 年 2,805 次 CRSP 退市。
# - Doidge、Karolyi 与 Stulz（2017），*Are There Too Few Publicly Listed Firms?*（《公开上市公司是否太少？》）。
# - 退市收益研究见 Shumway（1997）以及 Beaver、McNichols 与 Price（2007）。
#
# **支撑模型的事实**：美国退市以并购为主，彻底破产很少见，此处没有为其单设一行。因故退市通常源于不符合上市规定，例如价格过低或申报逾期，不一定是企业倒闭。各类占比和收益写在下方 `SCENARIOS`，随后会打印表格。
#
# **下文沿用的一项限定。** 我们在*退市当日*施加终端收益，这对收购情景较为乐观：随着传言扩散、交易价格向收购要约靠近，并购溢价会逐渐兑现；到最后报价时，大部分溢价已计入观测路径。退出时再施加一次就会重复计算。§6 衡量这一假设对结果有多大影响。

# %% tags=[]
SCENARIOS = {
    "Empirical 2010-2020": {
        "description": "CRSP empirical rates (Eckbo & Lithell 2025)",
        "cause_share": 0.257,  # 合规或业绩不达标
        "acquisition_share": 0.655,  # 并购，包括私有化交易
        "other_share": 0.088,  # 主动退出及原因未知
        "cause_return": -0.60,  # 合规问题：股价原已低迷
        "acquisition_return": 0.25,  # 典型并购溢价
        "other_return": 0.0,  # 按市场价格退出
    },
    "Bull Market": {
        "description": "High M&A activity (2014-2018 pattern)",
        "cause_share": 0.18,
        "acquisition_share": 0.73,  # 并购占比高峰（2018 年）
        "other_share": 0.09,
        "cause_return": -0.50,
        "acquisition_return": 0.30,  # 竞争性竞价带来更高溢价
        "other_return": 0.0,
    },
    "Stress Period": {
        "description": "Higher distress (2010, 2020 pattern)",
        "cause_share": 0.32,
        "acquisition_share": 0.53,  # 并购减少
        "other_share": 0.15,
        "cause_return": -0.80,
        "acquisition_return": 0.15,
        "other_return": -0.10,
    },
}

OUTCOMES = ["cause", "acquisition", "other"]
OUTCOME_LABELS = {
    "cause": "Cause (compliance)",
    "acquisition": "Acquisition (M&A)",
    "other": "Other (voluntary)",
}


def expected_terminal(params: dict) -> float:
    # 中文说明
    # 计算某情景中按各类占比加权的终端收益。
    """Share-weighted terminal return for one scenario."""
    return sum(params[f"{o}_share"] * params[f"{o}_return"] for o in OUTCOMES)


scenario_table = pl.DataFrame(
    [
        {
            "scenario": name,
            **{f"{o}_share": p[f"{o}_share"] for o in OUTCOMES},
            **{f"{o}_return": p[f"{o}_return"] for o in OUTCOMES},
            "expected_terminal": round(expected_terminal(p), 4),
        }
        for name, p in SCENARIOS.items()
    ]
)
scenario_table

# %% [markdown] tags=[]
# 下方两幅图完整定义了各情景：哪些证券因何退出，持有人在退出时得到多少。右图的预期终端收益是按占比加权的平均值。注意，三个情景中有两个为*正*，因为收购占主导，而收购通常支付溢价。

# %% tags=[]
scenario_names = list(SCENARIOS)
bar_colors = [PALETTE["universe"], PALETTE["bull"], PALETTE["stress"]]

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Share of exits by outcome", "Terminal return by outcome"),
    horizontal_spacing=0.15,
)
for i, outcome in enumerate(OUTCOMES):
    fig.add_trace(
        go.Bar(
            x=scenario_names,
            y=[SCENARIOS[s][f"{outcome}_share"] for s in scenario_names],
            name=OUTCOME_LABELS[outcome],
            marker_color=bar_colors[i],
            legendgroup=outcome,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=scenario_names,
            y=[SCENARIOS[s][f"{outcome}_return"] for s in scenario_names],
            name=OUTCOME_LABELS[outcome],
            marker_color=bar_colors[i],
            legendgroup=outcome,
            showlegend=False,
        ),
        row=1,
        col=2,
    )
fig.add_trace(
    go.Scatter(
        x=scenario_names,
        y=[expected_terminal(SCENARIOS[s]) for s in scenario_names],
        mode="markers",
        marker=dict(
            color=PALETTE["survivors"], size=13, symbol="diamond", line=dict(color="white", width=1)
        ),
        name="Expected terminal (share-weighted)",
    ),
    row=1,
    col=2,
)
# 把菱形标记的标签移到侧面，以免分组柱遮住它们。
for name in scenario_names:
    value = expected_terminal(SCENARIOS[name])
    fig.add_annotation(
        x=name,
        y=value,
        text=f"{value:+.1%}",
        showarrow=False,
        xshift=42,
        font=dict(size=11, color=PALETTE["survivors"]),
        bgcolor="rgba(255,255,255,0.85)",
        row=1,
        col=2,
    )
fig.add_hline(y=0, line_color=PALETTE["rule"], line_width=1, row=1, col=2)
# 显示文字：占全部退出的比例
fig.update_yaxes(title_text="Share of exits", tickformat=".0%", row=1, col=1)
# 显示文字：终端收益率
fig.update_yaxes(title_text="Terminal return", tickformat=".0%", row=1, col=2)
fig.update_xaxes(tickangle=-20)
# 显示文字：各情景的退市结果占比和终端收益率
fig.update_layout(
    barmode="group",
    height=470,
    title="Delisting outcome shares and terminal returns, by scenario",
    legend=dict(orientation="h", yanchor="bottom", y=-0.42, xanchor="center", x=0.5),
)
# 显示文字：左右两图横轴均为三种情景，各用分组柱表示三类退出。左图展示各类退出占比：每种情景下都是收购最高、因故退市其次、其他退出最少。右图展示各类终端收益率：收购柱高于零，因故退市柱远低于零；菱形标出每个情景的加权平均，旁边注明数值。
show_plotly_with_alt(
    fig,
    "Two panels side by side, each with three scenarios along the horizontal axis and "
    "grouped bars for the three exit types. The left panel shows the share of exits of "
    "each type: acquisitions are the tallest bar in every scenario, cause delistings the "
    "second, and other exits the smallest. The right panel shows the terminal return of "
    "each type: acquisition bars sit above zero, cause bars well below it, and a diamond "
    "marks the share-weighted average for each scenario with its value labelled beside it.",
)

# %% [markdown] tags=[]
# <a id="5-the-two-portfolios"></a>
#
# ## 5. 两个投资组合
#
# 两个组合均等权并每日再平衡，也采用**相同约定**：持仓期间每个交易日都将该证券纳入平均，当日没有报价则贡献零收益。唯一差别是成员：
#
# - **有偏组合**：只纳入幸存者。这正是使用“当前成分”清单回测会得到的错误答案。
# - **完整投资范围**：纳入起始日有报价的全部代码。后来退出的证券持有至其退出交易日，按 `1 + terminal_return` 清算。
#
# `bias = biased − full universe`。**偏差为正，表示只纳入幸存者的组合高估了收益。**

# %% tags=[]
window_lifespans = panel.group_by("symbol").agg(pl.col("timestamp").max().alias("last_date"))
exit_threshold = window_end - timedelta(days=15)  # 为假日休市留出缓冲

leavers = window_lifespans.filter(pl.col("last_date").dt.date() < exit_threshold)
survivors = window_lifespans.filter(pl.col("last_date").dt.date() >= exit_threshold)

# 显示文字：起始投资范围：`{len(universe):,}`
print(f"Universe at start:   {len(universe):,}")
# 显示文字：窗口内退出：`{leavers.height:,}`（`{leavers.height / len(universe):.1%}`）
print(f"Left during window:  {leavers.height:,} ({leavers.height / len(universe):.1%})")
# 显示文字：留存至窗口结束：`{survivors.height:,}`
print(f"Survived the window: {survivors.height:,}")


# %% tags=[]
def build_panel_matrices(returns: pl.DataFrame, drop_suspect: bool) -> dict:
    # 中文说明
    # 预计算两个组合的日收益及退出日程。
    #
    # `drop_suspect` 会将 §3 标记的可疑收益置为空值；该证券当日没有收益观测，效果与没有报价相同。
    #
    # *加入终端效应之前，整个投资范围*的逐日等权收益不依赖终端收益，所以这里只算一次，供每次蒙特卡洛抽样复用。变动的只有退出日的贡献。
    """Precompute both portfolios' daily returns and the exit schedule.

    `drop_suspect` nulls the returns flagged in §3; the symbol then simply has no return that
    session, exactly as if it had not been quoted.

    The per-session equal-weight return of the *full universe before terminal effects* does not
    depend on the terminal returns, so it is computed once here and reused across every Monte
    Carlo draw. Only the exit-session contribution varies.
    """
    frame = returns
    if drop_suspect:
        frame = frame.with_columns(
            pl.when(pl.col("suspect")).then(None).otherwise(pl.col("ret")).alias("ret")
        )

    wide = frame.pivot(on="symbol", index="timestamp", values="ret").sort("timestamp")
    symbols = [c for c in wide.columns if c != "timestamp"]
    sessions = wide["timestamp"].to_numpy()
    ret = wide.drop("timestamp").to_numpy()  # 证券当日未报价则为 NaN

    last = dict(zip(window_lifespans["symbol"], window_lifespans["last_date"], strict=True))
    last_session = np.array([np.datetime64(last[s]) for s in symbols])
    is_survivor = np.isin(symbols, survivors["symbol"].to_numpy())

    alive = sessions[:, None] <= last_session[None, :]  # 在 t 时仍处于面板内
    held = np.vstack([np.ones((1, len(symbols)), bool), alive[:-1]])  # 在 t-1 的收盘时持有
    # 只有退出证券才触发退出。若某个幸存证券的行情提前几个交易日断流，并不等于退市。
    exits = (~alive) & held & ~is_survivor[None, :]

    contribution = np.nan_to_num(ret) * held  # 仍持有但未报价的证券贡献 0
    n_held_universe = np.maximum(held.sum(1), 1)
    n_held_survivors = np.maximum(held[:, is_survivor].sum(1), 1)

    exit_session, exit_symbol = np.nonzero(exits)  # 每个退出证券一对记录

    return {
        "symbols": symbols,
        "sessions": sessions,
        "is_survivor": is_survivor,
        "n_held_universe": n_held_universe,
        # 未计入终端效应前的等权日收益。
        "base_universe": contribution.sum(1) / n_held_universe,
        "base_survivors": contribution[:, is_survivor].sum(1) / n_held_survivors,
        "exit_session": exit_session,
        "exit_symbol": exit_symbol,
    }


def universe_path(m: dict, terminal: np.ndarray | float) -> np.ndarray:
    # 中文说明
    # 完整投资范围组合从 $100 起步的净值路径。
    #
    # `terminal` 表示各退出证券在退出交易日实现的收益；可以是逐代码数组，也可以是对所有退出证券应用同一个标量。
    """$100-based value path of the full-universe portfolio.

    `terminal` is the return each leaver realises on its exit session — a per-symbol array, or
    a scalar applied to every leaver.
    """
    terminal_by_exit = (
        np.full(m["exit_symbol"].size, terminal)
        if np.isscalar(terminal)
        else np.asarray(terminal)[m["exit_symbol"]]
    )
    daily = m["base_universe"].copy()
    np.add.at(daily, m["exit_session"], terminal_by_exit / m["n_held_universe"][m["exit_session"]])
    return 100.0 * np.cumprod(1 + daily)


def survivor_path(m: dict) -> np.ndarray:
    # 中文说明
    # 只含幸存者的组合从 $100 起步的净值路径。按定义没有终端事件。
    """$100-based value path of the survivors-only portfolio. No terminal events by definition."""
    return 100.0 * np.cumprod(1 + m["base_survivors"])


def total_return(path: np.ndarray) -> float:
    # 中文说明
    # 以 $100 为初始值的净值路径对应的百分比总收益率。
    """Percentage total return of a $100-based value path."""
    return float(path[-1]) - 100.0


# %% [markdown] tags=[]
# <a id="how-much-does-the-repair-in-3-matter"></a>
#
# ### §3 的修复到底有多重要？
#
# 分别用原始和修复后的收益运行两个组合，关闭终端收益，保证唯一变化的是上面标记的不可信记录。

# %% tags=[]
matrices = {
    "raw": build_panel_matrices(returns, drop_suspect=False),
    "repaired": build_panel_matrices(returns, drop_suspect=True),
}

repair_rows = []
for label, mat in matrices.items():
    biased = total_return(survivor_path(mat))
    full = total_return(universe_path(mat, 0.0))
    repair_rows.append(
        {
            "returns": label,
            "survivors_only_pct": round(biased, 1),
            "full_universe_pct": round(full, 1),
            "bias_pp": round(biased - full, 1),
        }
    )
repair_table = pl.DataFrame(repair_rows)
repair_table

# %% [markdown] tags=[]
# 正负号翻转。使用原始序列，看起来只纳入幸存者的组合*跑输*完整投资范围；使用修复后的序列，则确实高估收益，与文献报告的方向一致。决定这一翻转的记录占比已打印在上方，远低于百分之一。原因是每日等权再平衡的组合会把交给它的每条记录复合进去；若将一次重组记成两百倍上涨，就足以让包含两千只股票的组合在一个交易日产生两位数的百分比变动。
#
# 第 2 章的经验同样适用于它自己的分析：先检查公司行为，再检查幸存者偏差。以下均使用修复后的序列。

# %% tags=[]
m = matrices["repaired"]
leaver_symbols = [s for s, surv in zip(m["symbols"], m["is_survivor"], strict=True) if not surv]
n_leavers = m["exit_symbol"].size

biased_path = survivor_path(m)
biased_return = total_return(biased_path)
# 显示文字：有偏组合（仅幸存者）：`{biased_return:+.1f}`%
print(f"Biased portfolio (survivors only): {biased_return:+.1f}%")
# 显示文字：有已记录退出交易日的退出证券数：`{n_leavers:,}`
print(f"Leavers with a recorded exit session: {n_leavers:,}")

# %% [markdown] tags=[]
# <a id="6-quantify-the-bias"></a>
#
# ## 6. 量化偏差
#
# 每个情景按给定概率向量为每个退出证券抽取一种结局，赋予对应终端收益，再复合计算完整投资范围组合的收益。重复 `N_SIMS` 次，得到偏差的百分位区间。
#
# 抽样在数百个代码间彼此独立，因此区间会很窄。但区间窄衡量的只是**抽样**不确定性，无法说明设定的结果占比是否正确。§6.1 表明后者才是真正主要的不确定性。

# %% tags=[]
rng = np.random.default_rng(SEED)


def run_monte_carlo(params: dict, n_sims: int) -> np.ndarray:
    # 中文说明
    # 偏差分布，以百分点计；每次模拟为各退出证券抽取一次结果。
    """Bias distribution in percentage points, one draw of leaver outcomes per simulation."""
    shares = [params[f"{o}_share"] for o in OUTCOMES]
    payoffs = np.array([params[f"{o}_return"] for o in OUTCOMES])

    bias = np.empty(n_sims)
    for i in range(n_sims):
        drawn = rng.choice(len(OUTCOMES), size=n_leavers, p=shares)
        # `universe_path` 按代码索引终端收益，因此要把抽样结果分派回对应代码。
        terminal = np.zeros(len(m["symbols"]))
        terminal[m["exit_symbol"]] = payoffs[drawn]
        bias[i] = biased_return - total_return(universe_path(m, terminal))
    return bias


scenario_results = {}
for name, params in SCENARIOS.items():
    bias = run_monte_carlo(params, N_SIMS)
    scenario_results[name] = {
        "bias_median": float(np.median(bias)),
        "bias_low": float(np.percentile(bias, MC_BAND[0])),
        "bias_high": float(np.percentile(bias, MC_BAND[1])),
        # 书中绘图脚本按名称从下方产物读取 10–90 百分位区间，所以无论 MC_BAND 如何设置，此处都计算这两个分位数。
        "bias_p10": float(np.percentile(bias, 10)),
        "bias_p90": float(np.percentile(bias, 90)),
        # 代表性路径：将该情景的预期终端收益率赋给每一只退出证券。
        "path": universe_path(m, expected_terminal(params)),
        "expected_cause": int(n_leavers * params["cause_share"]),
        "expected_acquisition": int(n_leavers * params["acquisition_share"]),
        "expected_other": int(n_leavers * params["other_share"]),
    }

bias_summary = pl.DataFrame(
    [
        {
            "scenario": name,
            "expected_cause": r["expected_cause"],
            "expected_acquisition": r["expected_acquisition"],
            "expected_other": r["expected_other"],
            "bias_median_pp": round(r["bias_median"], 2),
            f"bias_p{MC_BAND[0]}_pp": round(r["bias_low"], 2),
            f"bias_p{MC_BAND[1]}_pp": round(r["bias_high"], 2),
        }
        for name, r in scenario_results.items()
    ]
)
bias_summary

# %% [markdown] tags=[]
# <a id="where-the-uncertainty-actually-lives"></a>
#
# ### 不确定性真正来自哪里？
#
# 对偏差估错有两种途径，蒙特卡洛只衡量了其中一种。

# %% tags=[]
mc_width = np.mean([r["bias_high"] - r["bias_low"] for r in scenario_results.values()])
scenario_spread = max(r["bias_median"] for r in scenario_results.values()) - min(
    r["bias_median"] for r in scenario_results.values()
)
no_terminal_bias = biased_return - total_return(universe_path(m, 0.0))

# 显示文字：| 不确定性来源 | 幅度 |
# |---|---:|
# | 抽样：哪个退出证券抽到哪种结局（`{N_SIMS:,}` 次） | `{mc_width:.1f}` 个百分点 |
# | 假设：哪种情景的结果占比才正确 | `{scenario_spread:.1f}` 个百分点 |
# | 数据质量：是否实施 §3 的修复 | `{abs(repair_table['bias_pp'][0] - repair_table['bias_pp'][1]):.1f}` 个百分点 |
#
# 完全不计终端收益时，偏差为 **`{no_terminal_bias:+.1f}` 个百分点**；经验情景下为 **`{scenario_results['Empirical 2010-2020']['bias_median']:+.1f}` 个百分点**。整套蒙特卡洛计算——三种情景，每种抽样 `{N_SIMS:,}` 次——只使答案移动 **`{abs(scenario_results['Empirical 2010-2020']['bias_median'] - no_terminal_bias):.1f}` 个百分点**。大部分偏差来自退出证券*已观测到的*收益，而非它们退出后的模型估计收益。建模投入也应据此分配。
display(
    Markdown(
        f"| Source of uncertainty | Magnitude |\n"
        f"|---|---:|\n"
        f"| Sampling — which leaver draws which outcome ({N_SIMS:,} draws) | {mc_width:.1f} pp |\n"
        f"| Assumption — which scenario's outcome shares are right | {scenario_spread:.1f} pp |\n"
        f"| Data quality — whether §3's repair is applied | "
        f"{abs(repair_table['bias_pp'][0] - repair_table['bias_pp'][1]):.1f} pp |\n\n"
        f"The bias with no terminal return at all is **{no_terminal_bias:+.1f} pp**, against "
        f"**{scenario_results['Empirical 2010-2020']['bias_median']:+.1f} pp** under the empirical "
        f"scenario. The entire Monte Carlo apparatus — three scenarios, {N_SIMS:,} draws each — "
        f"moves the answer by "
        f"**{abs(scenario_results['Empirical 2010-2020']['bias_median'] - no_terminal_bias):.1f} pp**. "
        f"Most of the bias is the *observed* returns of the symbols that left, not the modelled "
        f"returns of what happened to them afterwards. Spend the modelling effort accordingly."
    )
)

# %% [markdown] tags=[]
# <a id="7-summary-figure"></a>
#
# ## 7. 汇总图
#
# 左图画出两类组合的净值路径，并给二者间的差距着色；右图给出每种情景的偏差，以及由 `MC_BAND` 指定的蒙特卡洛区间。

# %% tags=[]
sessions = m["sessions"]
empirical = scenario_results["Empirical 2010-2020"]
# 仅用颜色无法分清三条藏青色情景曲线；为每种再配一种线型。
scenario_colors = {
    "Empirical 2010-2020": PALETTE["universe"],
    "Bull Market": PALETTE["bull"],
    "Stress Period": PALETTE["stress"],
}
scenario_linestyles = {"Empirical 2010-2020": "--", "Bull Market": ":", "Stress Period": "-."}


def plot_paths(ax: plt.Axes) -> None:
    # 中文说明
    # 左图：只含幸存者的组合与各情景下完整投资范围组合的比较。
    """Left panel: survivors-only against the full universe under each scenario."""
    # 显示文字：仅幸存者：`{biased_return:+.1f}`%
    ax.plot(
        sessions,
        biased_path,
        color=PALETTE["survivors"],
        linewidth=2.5,
        label=f"Survivors only: {biased_return:+.1f}%",
    )
    for name, results in scenario_results.items():
        # 显示文字：`{name}`：偏差 `{results['bias_median']:+.1f}` 个百分点
        ax.plot(
            sessions,
            results["path"],
            color=scenario_colors[name],
            linewidth=1.6,
            linestyle=scenario_linestyles[name],
            label=f"{name}: bias {results['bias_median']:+.1f} pp",
        )
    ax.fill_between(sessions, biased_path, empirical["path"], alpha=0.3, color=PALETTE["gap"])
    ax.axhline(100, color=PALETTE["rule"], linestyle=":", alpha=0.5)
    # 显示文字：日期
    ax.set_xlabel("Date")
    # 显示文字：组合价值（初始 $100）
    ax.set_ylabel("Portfolio value ($100 initial)")
    # 显示文字：等权组合：仅幸存者与完整投资范围
    ax.set_title("Equal-weight portfolio: survivors only vs full universe")
    ax.legend(loc="upper left", fontsize=9)


def plot_bias(ax: plt.Axes) -> None:
    # 中文说明
    # 右图：各情景偏差中位数，以及先前声明的百分位区间。
    """Right panel: median bias per scenario, with the declared percentile band."""
    names = list(scenario_results)
    medians = [scenario_results[s]["bias_median"] for s in names]
    lower = [medians[i] - scenario_results[s]["bias_low"] for i, s in enumerate(names)]
    upper = [scenario_results[s]["bias_high"] - medians[i] for i, s in enumerate(names)]
    x = np.arange(len(names))

    ax.bar(
        x,
        medians,
        color=[scenario_colors[s] for s in names],
        alpha=0.85,
        edgecolor="black",
        linewidth=1.0,
    )
    ax.errorbar(
        x, medians, yerr=[lower, upper], fmt="none", color="black", capsize=7, linewidth=1.5
    )
    for i, name in enumerate(names):
        r = scenario_results[name]
        ax.annotate(
            f"{r['bias_median']:+.1f} pp",
            xy=(i, r["bias_high"]),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    # 显示文字：退市结果情景
    ax.set_xlabel("Delisting outcome scenario")
    # 显示文字：幸存者偏差（百分点）
    ax.set_ylabel("Survivorship bias (percentage points)")
    # 显示文字：各情景的偏差与蒙特卡洛区间
    ax.set_title("Bias by scenario, with Monte Carlo band")


fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
plot_paths(axes[0])
plot_bias(axes[1])
# 显示文字：仅幸存者组合、完整投资范围组合及二者差距
fig.suptitle(
    "Survivors-only and full-universe portfolios, and the gap between them",
    fontsize=13,
    fontweight="bold",
)
# 显示文字：两幅图。左图展示四年间从一百美元起步的等权组合价值：粗线为仅幸存者组合，三条较细的虚线和点线分别为各情景下的全体组合。所有曲线都上行，终点处幸存者曲线高于其余曲线，它与经验情景之间的区域已着色。右图用三根柱表示各情景偏差，误差线表示蒙特卡洛区间；三根柱都高于零，压力情景最高。
show_with_alt(
    fig,
    "Two panels. The left plots equal-weight portfolio value from a hundred dollars over "
    "four years: a thick line for survivors only and three thinner dashed and dotted lines "
    "for the full universe under each scenario, all rising together, with the survivors "
    "line finishing above the others and the region between it and the empirical scenario "
    "shaded. The right plots the bias for each of the three scenarios as a bar with a "
    "whisker for the Monte Carlo band; all three bars stand above the zero line, the "
    "stress scenario tallest.",
)

# %% tags=[]
# 保存书中绘图脚本需要的图表产物（硬性规则 15）。
artifacts_dir = get_chapter_dir(2) / "output" / "book_figure_artifacts"
artifacts_dir.mkdir(parents=True, exist_ok=True)

payload = {
    "biased_dates": list(sessions),
    "biased_values": biased_path.tolist(),
    "biased_return": float(biased_return),
    "scenarios": {
        name: {
            "portfolio_timestamps": list(sessions),
            "portfolio_values": r["path"].tolist(),
            "bias_median": r["bias_median"],
            "bias_p10": r["bias_p10"],
            "bias_p90": r["bias_p90"],
        }
        for name, r in scenario_results.items()
    },
    "metadata": {
        "n_sims": int(N_SIMS),
        "start_year": int(window_start.year),
        "end_year": int(window_end.year),
        "n_stocks_at_start": int(len(universe)),
        "n_delisted": int(n_leavers),
        "delisted_pct": float(n_leavers / len(universe) * 100),
        "seed": int(SEED),
        "untrusted_returns_dropped": int(n_suspect),
        "phantom_sessions_dropped": int(phantom.height),
    },
}
with open(artifacts_dir / "figure_2_2_survivorship_bias.pkl", "wb") as f:
    pickle.dump(payload, f)
# 显示文字：已保存 figure_2_2_survivorship_bias.pkl（`{len(sessions)}` 个交易日，`{len(payload['scenarios'])}` 种情景）
print(
    f"Persisted figure_2_2_survivorship_bias.pkl ({len(sessions)} sessions, {len(payload['scenarios'])} scenarios)"
)

# %% [markdown] tags=[]
# <a id="8-what-happened-to-the-symbols-that-left"></a>
#
# ## 8. 那些退出面板的证券表现如何？
#
# §4 通过情景建模估计持有人在最后一次报价*之后*能收回多少。本节考察面板能直接观测到的部分：这些退出面板的证券在*仍有报价时*表现如何。

# %% tags=[]
# 若某个代码的收益全部不可信，首末价格比也无法解释。
suspect_symbols = returns.filter(pl.col("suspect"))["symbol"].unique().to_list()

leaver_stats = (
    panel.filter(pl.col("symbol").is_in(leaver_symbols))
    .sort(["symbol", "timestamp"])
    .group_by("symbol")
    .agg(
        [
            pl.col("adj_close").first().alias("first_price"),
            pl.col("adj_close").last().alias("last_price"),
            pl.len().alias("sessions"),
        ]
    )
    .with_columns(((pl.col("last_price") / pl.col("first_price") - 1) * 100).alias("total_return"))
    .filter(~pl.col("symbol").is_in(suspect_symbols))
)

survivor_stats = (
    panel.filter(pl.col("symbol").is_in(survivors["symbol"].to_list()))
    .sort(["symbol", "timestamp"])
    .group_by("symbol")
    .agg(
        [
            pl.col("adj_close").first().alias("first_price"),
            pl.col("adj_close").last().alias("last_price"),
        ]
    )
    .with_columns(((pl.col("last_price") / pl.col("first_price") - 1) * 100).alias("total_return"))
    .filter(~pl.col("symbol").is_in(suspect_symbols))
)

# 显示文字：退出者（n=`{leaver_stats.height}`）：平均 `{leaver_stats['total_return'].mean():+.1f}`%，中位数 `{leaver_stats['total_return'].median():+.1f}`%，收益为负的占比 `{leaver_stats.filter(pl.col('total_return') < 0).height / leaver_stats.height:.0%}`
print(
    f"Leavers   (n={leaver_stats.height}): mean {leaver_stats['total_return'].mean():+.1f}%, "
    f"median {leaver_stats['total_return'].median():+.1f}%, "
    f"negative {leaver_stats.filter(pl.col('total_return') < 0).height / leaver_stats.height:.0%}"
)
# 显示文字：幸存者（n=`{survivor_stats.height}`）：平均 `{survivor_stats['total_return'].mean():+.1f}`%，中位数 `{survivor_stats['total_return'].median():+.1f}`%，收益为负的占比 `{survivor_stats.filter(pl.col('total_return') < 0).height / survivor_stats.height:.0%}`
print(
    f"Survivors (n={survivor_stats.height}): mean {survivor_stats['total_return'].mean():+.1f}%, "
    f"median {survivor_stats['total_return'].median():+.1f}%, "
    f"negative {survivor_stats.filter(pl.col('total_return') < 0).height / survivor_stats.height:.0%}"
)

# %% tags=[]
# 较大组的规模是较小组的 3 倍，因此应绘制每个分箱内的证券数占各自组总数的比例，而非直接绘制数量。
bins = dict(start=-100, end=300, size=20)

fig = go.Figure()
for stats, label, color in [
    (leaver_stats, "Left the panel", PALETTE["survivors"]),
    (survivor_stats, "Survived", PALETTE["universe"]),
]:
    fig.add_trace(
        go.Histogram(
            x=stats["total_return"].to_list(),
            xbins=bins,
            histnorm="percent",
            name=f"{label} (n={stats.height:,}, median {stats['total_return'].median():+.0f}%)",
            marker_color=color,
            opacity=0.65,
        )
    )
    # 把中位数放在图例中，不在图内注释。两个中位数相差 17 个百分点，图内标签会重叠。
    fig.add_vline(x=stats["total_return"].median(), line_dash="dash", line_color=color)
fig.add_vline(x=0, line_color=PALETTE["rule"], line_width=1)
# 显示文字：有报价期间的总收益率：退出者与幸存者
# 显示文字：总收益率（%，分箱）
# 显示文字：占本组比例（%）
fig.update_layout(
    title="Total return while quoted, leavers against survivors",
    xaxis_title="Total return (%), binned",
    yaxis_title="Share of group (%)",
    xaxis=dict(range=[-100, 300]),
    barmode="overlay",
    height=440,
)
# 显示文字：两幅重叠的直方图，一组为退出面板的代码，一组为末日仍报价的代码，各按本组比例绘制其报价期间的总收益。两组都右偏，右侧有高收益构成的长尾。退出者更多分布在零以下，其中位数虚线位于幸存者中位数的左侧。垂直实线表示零收益。
show_plotly_with_alt(
    fig,
    "Two overlapping histograms of total return while quoted, one for symbols that left "
    "the panel and one for those still quoted at the end, each as a share of its own "
    "group. Both are right-skewed with a long tail of large gains. The leavers carry more "
    "of their mass below zero and their dashed median line sits to the left of the "
    "survivors. A solid vertical line marks zero return.",
)

# %% [markdown] tags=[]
# 退出者的可持有窗口更短，而它们在这段窗口中确实跑输幸存者。这解释了 §6 的正偏差：从投资范围删除它们，会删去分布中较弱的一部分。终端收益情景只会在边际上调整估计，并不是正偏差的来源。

# %% [markdown] tags=[]
# <a id="9-detecting-bias-in-your-own-data"></a>
#
# ## 9. 在自己的数据中查找偏差
#
# 有两项成本很低的测试。第一项识别是否只保留今天仍在的成员；第二项识别本面板的情形，即有退出记录，但仅覆盖部分历史。


# %% tags=[]
def check_survivorship_bias(data: pl.DataFrame, symbol_col: str, date_col: str) -> dict:
    # 中文说明
    # 标记只保留幸存者的投资范围的两种典型迹象。
    """Flag the two signatures of a survivorship-filtered universe."""
    lifespans = data.group_by(symbol_col).agg(
        [pl.col(date_col).min().alias("first_date"), pl.col(date_col).max().alias("last_date")]
    )

    # 迹象 1：几乎所有代码都在同一天结束，似乎从来没有成员退出。
    end_dates = lifespans["last_date"].n_unique()
    all_same_end = end_dates < 10

    # 迹象 2：退市率低到不像真实投资范围。
    latest_date = lifespans["last_date"].max()
    early_ends = lifespans.filter(pl.col("last_date") < latest_date).height
    delisting_rate = early_ends / lifespans.height

    # 迹象 3：面板只在部分历史区间记录退出。
    exit_years = lifespans.filter(pl.col("last_date") < latest_date)["last_date"].dt.year()
    span_years = latest_date.year - lifespans["first_date"].min().year + 1
    exit_span_years = (exit_years.max() - exit_years.min() + 1) if len(exit_years) else 0

    return {
        "total_symbols": lifespans.height,
        "unique_end_dates": end_dates,
        "all_same_end_date": all_same_end,
        "early_ending_symbols": early_ends,
        "delisting_rate": delisting_rate,
        "panel_span_years": span_years,
        "exit_span_years": exit_span_years,
        "exits_cover_full_span": exit_span_years >= 0.8 * span_years,
        "likely_biased": all_same_end
        or delisting_rate < 0.05
        or exit_span_years < 0.8 * span_years,
    }


bias_check = check_survivorship_bias(wiki, "symbol", "timestamp")
bias_check

# %% [markdown] tags=[]
# 该面板通过了前两项关于退市率和不同退出日期数的测试，却没有通过第三项。单凭一个退市率不能证明面板已妥善考虑幸存者，因为只在历史末几年记录退出也会产生相同的退市率。**务必追问退市究竟发生在什么时候。**

# %% [markdown] tags=[]
# <a id="10-universe-completeness"></a>
#
# ## 10. 投资范围的完整性
#
# 幸存者问题关注退出是否得到记录；完整性还要问镜像问题：是否记录了**新进入者**？一个面板即使包含全部退市，也可能漏掉所有 IPO。


# %% tags=[]
def check_universe_completeness(
    data: pl.DataFrame,
    symbol_col: str,
    date_col: str,
    expected_market_size: int = 4500,
    expected_ipo_rate: tuple[int, int] = (100, 400),
) -> dict:
    # 中文说明
    # 逐年统计进入和退出，并列出覆盖情况警告。
    """Annual entry/exit flows plus coverage warnings."""
    lifespans = (
        data.group_by(symbol_col)
        .agg(
            [pl.col(date_col).min().alias("first_date"), pl.col(date_col).max().alias("last_date")]
        )
        .with_columns(
            [
                pl.col("first_date").dt.year().alias("first_year"),
                pl.col("last_date").dt.year().alias("last_year"),
            ]
        )
    )
    min_year, max_year = lifespans["first_year"].min(), lifespans["last_year"].max()

    new_by_year = (
        lifespans.group_by("first_year")
        .agg(pl.len().alias("new_listings"))
        .rename({"first_year": "year"})
    )
    exits_by_year = (
        lifespans.filter(pl.col("last_year") < max_year)
        .group_by("last_year")
        .agg(pl.len().alias("delistings"))
        .rename({"last_year": "year"})
    )
    annual_flows = (
        pl.DataFrame({"year": list(range(min_year, max_year + 1))})
        .join(new_by_year, on="year", how="left")
        .join(exits_by_year, on="year", how="left")
        .with_columns(
            [
                pl.col("new_listings").fill_null(0).cast(pl.Int64),
                pl.col("delistings").fill_null(0).cast(pl.Int64),
            ]
        )
        .with_columns((pl.col("new_listings") - pl.col("delistings")).alias("net_change"))
        .sort("year")
    )

    total_symbols = lifespans.height
    middle = annual_flows.filter((pl.col("year") > min_year) & (pl.col("year") < max_year))
    recent_new = annual_flows.filter(pl.col("year") >= max_year - 2)["new_listings"].sum()
    years_with_zero_new = annual_flows.filter(pl.col("new_listings") == 0).height
    coverage_ratio = total_symbols / expected_market_size

    warnings = []
    if recent_new < 50:
        warnings.append(f"Coverage frozen: only {recent_new} new listings in the final 3 years")
    if len(middle) and middle["new_listings"].mean() < expected_ipo_rate[0]:
        warnings.append(
            f"Avg new listings ({middle['new_listings'].mean():.0f}/yr) below the expected "
            f"{expected_ipo_rate[0]}-{expected_ipo_rate[1]} range"
        )
    if coverage_ratio < 0.9:
        warnings.append(
            f"Coverage ratio {coverage_ratio:.0%} — the panel is a subset of the market"
        )

    return {
        "annual_flows": annual_flows,
        "total_symbols": total_symbols,
        "expected_market_size": expected_market_size,
        "coverage_ratio": coverage_ratio,
        "years_with_zero_new": years_with_zero_new,
        "avg_new_listings": middle["new_listings"].mean() if len(middle) else 0,
        "avg_delistings": middle["delistings"].mean() if len(middle) else 0,
        "warnings": warnings,
    }


# %% [markdown] tags=[]
# 作为参照，据世界银行数据，美国上市公司数在 1996 年约以 8,090 家见顶，自 2010 年以来约为 4,000–5,000 家。约含 3,200 个代码的面板是市场的子集，不是整个市场。

# %% tags=[]
completeness = check_universe_completeness(wiki, symbol_col="symbol", date_col="timestamp")

# 显示文字：共有 `{completeness['total_symbols']:,}` 个代码，而预期约 `{completeness['expected_market_size']:,}` 个（覆盖率 `{completeness['coverage_ratio']:.1%}`）
print(
    f"{completeness['total_symbols']:,} symbols vs ~{completeness['expected_market_size']:,} expected "
    f"({completeness['coverage_ratio']:.1%} coverage)"
)
# 显示文字：样本中段的流量：年均新增上市 `{completeness['avg_new_listings']:.0f}` 家，年均退市 `{completeness['avg_delistings']:.0f}` 家
print(
    f"Middle-of-panel flows: {completeness['avg_new_listings']:.0f} new listings/yr, "
    f"{completeness['avg_delistings']:.0f} delistings/yr"
)
for w in completeness["warnings"]:
    print(f"  WARNING: {w}")

# %% [markdown] tags=[]
# <a id="interpretation"></a>
#
# ### 解读
#
# 进入与退出都不完整，而且问题分别出现在面板的两端：
#
# 1. **约 2014 年以前缺少退出记录**——面板由当时存续代码的快照向前回填（§1）。
# 2. **约 2014 年后新增成员渐趋枯竭**——贡献者不再添加 IPO，到 2018 年 3 月行情源完全停止。
# 3. **面板只覆盖一部分市场**——约 3,200 个代码，而整个市场约有 4,000–5,000 家，并且样本偏向流动性较好的证券。
#
# 没有幸存者偏差与完整覆盖不是一回事；纵观其全部历史，这个面板两者都不满足。不过它*确实*能用于研究 2014–2018 年的幸存者偏差，这也是 §6 所测量的区间。若研究更长时间，应使用明确规定投资范围并提供退市收益的来源，例如 CRSP、Compustat 或商业供应商。

# %% [markdown] tags=[]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# **做了什么。** 取美国股票面板唯一记录退市的时期，测量同样使用等权规则时，只纳入幸存者的组合相较完整的起始投资范围高估多少收益。
#
# **发现了什么。**
#
# 1. **面板只在历史最后几年记录退出。** 数据始于 1960 年代，但 §1 的图显示，退出记录全部集中在 2014 年以后。此前也有公司退出，只是收集过程没有捕捉到。缺乏证据绝非证明没有退市，而且缺失部分无法从本文件中找回。
# 2. **复权价格仍含未经调整的公司行为。** 并股以及破产后沿用同一代码的重组可能在单一交易日造成横跨两个数量级的台阶，根本不是投资收益，而 `split_ratio` 列没有记录任何一次。这类行远不足总数的百分之一，§3 逐项列示并计数。
# 3. **正是这些行决定了答案的正负。** 不修正时，看起来只持有幸存者反而*跑输*完整组合；修复后才显示收益被高估，与文献方向一致。幸存者检查不能先于公司行为检查。
# 4. **终端收益模型是对估计影响最小的部分。** 将所有终端收益设为零，经验情景下的偏差变化远不足一个百分点。偏差主要来自退出证券*已经观测到的*收益，而非后来支付给股东的金额。情景选取的假设风险比蒙特卡洛区间体现的抽样风险大一个数量级。
# 5. **没有偏差不等于完整。** 2014 年后面板几乎没有新增上市证券，§10 衡量了其市场覆盖水平。一个数据集可以记录所有退市，却漏掉所有新股上市。
#
# **意味着什么。** 幸存者偏差不是查表就有的事实，而是要构造的估计，会继承底层数据的一切缺陷。偏差方向取决于退市方式的构成，幅度取决于退出者已观测到的收益；在这里，甚至连*正负号*都取决于是否先检查公司行为。对退市证券一律赋予零终值并不能消除偏差，只是不符合现实。
#
# **下一篇**：`16_provider_comparison` 从单个面板的内在偏差转向多数据源拼接，考察供应商之间不同的投资范围和覆盖定义。**对应书中章节**：§2.3。
