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
# <a id="har-and-rough-volatility"></a>
#
# # HAR 模型与粗糙波动率
#
# **第 9 章｜第 9.3 节**
#
# **Docker 镜像**：`ml4t`
#
# 上一篇的 GARCH 只有一种记忆，由单一衰减率决定冲击持续多久。本篇讨论这种记忆无法表达的两件事。**HAR** 同时使用三种期限，因为按日、按周与按月操作的往往是不同的交易者。**粗糙度**问的是另一个问题：波动率路径究竟有多锯齿，而非波动率能记住过去多久。真实市场的路径比沿用三十年的标准模型所假定的粗糙得多。
#
# 两种分析首先都要有合适的波动率度量。本篇前三分之一用于辨明应如何测量。
#
# **学习目标**
#
# - 用日内数据计算波动率，并用它检查只靠日线就能计算的估计量实际衡量什么。
# - 拟合三个期限共同解释波动率的模型，根据系数判断哪个期限在驱动当前水平。
# - 考虑回归变量的窗口重叠，校正拟合的标准误。
# - 估计一条路径随时间变化有多粗糙，将方法分别用于收益率和波动率，并区分两种结果的含义。
#
# **对应书中内容**
#
# 第 9 章第 9.3 节（波动率特征）。
#
# **先修知识**
#
# 条件波动率和持续性的含义见 `08_garch_volatility`。第 8 章介绍了本篇将检验的基于高低价区间的估计量。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备工作

# %%
# 中文说明
# HAR 与粗糙波动率：多期限波动率及 Hurst 指数。
"""HAR and rough volatility - multi-horizon volatility and the Hurst exponent."""

import warnings

import exchange_calendars as xcals
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import statsmodels.api as sm
from arch import arch_model
from IPython.display import display
from ml4t.engineer.features.regime import hurst_exponent
from ml4t.engineer.features.volatility import (
    garman_klass_volatility,
    parkinson_volatility,
    realized_volatility,
    rogers_satchell_volatility,
    yang_zhang_volatility,
)
from pandas.errors import PerformanceWarning
from scipy import stats

from data import load_etfs, load_nasdaq100_bars
from utils.style import COLORS, FIGSIZE, show_with_alt

# 构建交易所交易日索引时需逐个应用日期偏移，pandas 会重复二十次提示该操作较慢。这些只是建立同一份日历时的速度提示。
warnings.filterwarnings(
    "ignore", category=PerformanceWarning, module="exchange_calendars.exchange_calendar"
)

# %% tags=["parameters"]
START_DATE = "2006-01-01"
END_DATE = "2024-12-31"
INTRADAY_SYMBOL = "AAPL"
DAILY_SYMBOL = "SPY"
MINIMUM_BARS_PER_SESSION = 360  # 完整交易时段约有 390 根一分钟价格柱
EXCHANGE = "XNYS"  # 判断哪些日期实际开市的交易所日历
SESSIONS_PER_YEAR = 252
ROLLING_WINDOW = 20  # 下方各滚动平均所用交易日数，约一个月

# %% [markdown]
# <a id="part-1-what-volatility-is-being-measured"></a>
#
# # 第 1 部分：这里测量的「波动率」究竟是什么？
#
# 本篇所有模型都围绕所谓已实现波动率展开，但同一名称可能指不同的量。最贴近原始定义的做法是使用日内数据：将交易时段内每分钟收益的平方相加，所得总量估计该时段方差；采样粒度提高时，相应估计误差会降低。
#
# $$RV_t = \sum_{i=1}^{M} r_{t,i}^2$$
#
# 这只衡量**开市交易时段**。要先分清这一点，因为日频估计量往往用于描述全天。本节在同时具备两种来源的一只证券上考察两者的关系，途中将遇到两个数据陷阱。

# %%
minute_bars = (
    load_nasdaq100_bars(symbols=[INTRADAY_SYMBOL], include_microstructure=True, lazy=True)
    .filter((pl.col("time") >= "09:30") & (pl.col("time") < "16:00"))
    .select(["date", "time", "first_trade_price", "last_trade_price"])
    .collect()
    .sort(["date", "time"])
)

# 显示文字：`{INTRADAY_SYMBOL}` 分钟线：`{minute_bars.height:,}` 行，覆盖 `{minute_bars['date'].n_unique()}` 个交易日，`{minute_bars['date'].min()}` 至 `{minute_bars['date'].max()}`
print(
    f"{INTRADAY_SYMBOL} minute bars: {minute_bars.height:,} rows over "
    f"{minute_bars['date'].n_unique()} sessions, "
    f"{minute_bars['date'].min()} to {minute_bars['date'].max()}"
)

# %% [markdown]
# 上述单元有两处选择值得说清。其一，收益采用每分钟的**最后成交价**，而非该分钟的成交量加权均价。后者是分钟内平均数，跨分钟连成的价格序列会比实际价格平滑，算出的平方收益便低估方差。本样本中差距并不小。
#
# 其二，价格柱只覆盖 09:30 至 16:00，故下方的平方和仅是开市时段方差。前日收盘至次日开盘之间的变化属于另一项，本例另行测量。
#
# 下方计算还有三个关键细节。应从加载的原始价格柱取当日开盘和收盘。若先只保留存在前收盘价的分钟再取开盘，就会取到第二分钟的价格，导致隔夜收益吞进开盘首分钟。同样，首分钟自身的开盘至收盘收益应计入方差和，否则平方和会比用于比较的整段开收盘收益少一分钟。
#
# 再者，只有当相邻两行对应交易所日历中的连续交易日时，才是真正的隔夜收益。仅凭价格柱数量或自然日差都无法确认。若周二数据缺失，从周一到周三虽横跨三个自然日期，却还混入了整个周二的交易。应借助独立于行情记录的交易所日历，要求两行恰好相隔一个交易日。这样会保留假日长周末，排除缺失的工作日。测试用的精简数据只保留彼此分隔的若干日期块，若不核查，间隔甚至可能长达数周。

# %%
boundaries = (
    minute_bars.group_by("date")
    .agg(
        session_open=pl.col("first_trade_price").first(),
        session_close=pl.col("last_trade_price").last(),
        bars=pl.len(),
    )
    .sort("date")
)

variances = (
    minute_bars.with_columns(
        # 每个时段的首根柱没有上一个分钟收盘，直接删除就会让日内平方和漏掉首分钟，而整段开收盘收益仍包含它。此处应使用首根柱自身的开盘至收盘收益。
        minute_return=pl.when(pl.col("last_trade_price").log().diff().over("date").is_null())
        .then((pl.col("last_trade_price") / pl.col("first_trade_price")).log())
        .otherwise(pl.col("last_trade_price").log().diff().over("date"))
    )
    .group_by("date")
    .agg(minute_variance=pl.col("minute_return").pow(2).sum())
)

exchange_sessions = xcals.get_calendar(EXCHANGE).sessions_in_range(
    minute_bars["date"].min(), minute_bars["date"].max()
)
session_numbers = pl.DataFrame(
    {
        "date": pl.Series("date", exchange_sessions).cast(pl.Date),
        "session_number": np.arange(len(exchange_sessions), dtype=np.int64),
    }
)

intraday = (
    boundaries.join(variances, on="date", how="left")
    .join(session_numbers, on="date", how="inner")
    .sort("date")
    .with_columns(
        previous_close=pl.col("session_close").shift(1),
        previous_bars=pl.col("bars").shift(1),
        sessions_apart=pl.col("session_number") - pl.col("session_number").shift(1),
        days_apart=(pl.col("date") - pl.col("date").shift(1)).dt.total_days(),
    )
    .with_columns(
        session_return=(pl.col("session_close") / pl.col("session_open")).log(),
        overnight_return=(pl.col("session_open") / pl.col("previous_close")).log(),
        close_to_close_return=(pl.col("session_close") / pl.col("previous_close")).log(),
    )
    .filter(
        (pl.col("bars") >= MINIMUM_BARS_PER_SESSION)
        & (pl.col("previous_bars") >= MINIMUM_BARS_PER_SESSION)
        & (pl.col("sessions_apart") == 1)
    )
    .drop_nulls()
)

# 显示文字：保留的交易日：共 `{boundaries.height}` 个，保留 `{intraday.height:,}` 个
print(f"Sessions kept: {intraday.height:,} of {boundaries.height}")
# 显示文字：样本期间交易所的交易日数：`{len(exchange_sessions):,}`
print(f"Exchange sessions in the sample period: {len(exchange_sessions):,}")
# 显示文字：保留的交易日配对中，两日期相隔最久的为 `{intraday['days_apart'].max()}` 天
print(f"Longest calendar gap among the kept pairs: {intraday['days_apart'].max()} days")

# %% [markdown]
# <a id="the-first-trap-these-prices-are-not-adjusted"></a>
#
# ## 第一个陷阱：这些价格没有复权
#
# 直接用原始成交价计算收盘到收盘的收益，会将跨过的公司行动误当市场涨跌。下方筛查大到不像正常价格变动的交易日，在本证券和本时段恰好发现一次。

# %%
IMPLAUSIBLE_RETURN = 0.25  # 将绝对值超过此阈值的单日对数收益标为可能的公司行动

implausible = intraday.filter(pl.col("close_to_close_return").abs() > IMPLAUSIBLE_RETURN)
# 显示文字：收益超过 `{IMPLAUSIBLE_RETURN:.0%}` 的交易日数：`{implausible.height}`
print(f"Sessions with a return beyond {IMPLAUSIBLE_RETURN:.0%}: {implausible.height}")
for row in implausible.iter_rows(named=True):
    # 显示文字：`{row['date']}`：对数收益为 `{row['close_to_close_return']:+.3f}`
    print(f"  {row['date']}: {row['close_to_close_return']:+.3f} in logs")

clean = intraday.filter(pl.col("close_to_close_return").abs() <= IMPLAUSIBLE_RETURN)

# %% [markdown]
# 唯一一日对应一拆四的拆股。该日的日内方差不受影响，因为拆股发生在两个交易时段之间，时段内每分钟的收益都是真实价格变动。受损的是跨越边界的计算。这种不对称很重要：同样的原始数据对某个统计量可以可靠，对另一个却不适用，关键是计算是否跨越时段边界。

# %% [markdown]
# <a id="the-second-trap-a-session-is-not-a-day"></a>
#
# ## 第二个陷阱：交易时段不等于全天
#
# 收盘到收盘的对数收益严格等于隔夜收益加随后交易时段的收益。由于使用对数，下面的恒等式逐项精确成立，无须近似：
#
# $$\mathbb{E}[r_{cc}^2] = \mathbb{E}[r_{on}^2] + \mathbb{E}[r_{oc}^2]
#   + 2\,\mathbb{E}[r_{on} r_{oc}]$$
#
# 其中 $r_{oc}$ 是整个时段从开盘到收盘的**合计**收益。这与分钟线计算的已实现方差不同：前者的平方是分钟收益之和的平方，后者是逐分钟平方再求和，两者相差各分钟之间的交叉乘积。下方分别报告，因为两者回答不同问题，混淆就会让一个本来不精确的分解看起来精确。

# %%
annualize = np.sqrt(SESSIONS_PER_YEAR)

overnight_variance = float((clean["overnight_return"] ** 2).mean())
session_aggregate_variance = float((clean["session_return"] ** 2).mean())
cross_product = float((clean["overnight_return"] * clean["session_return"]).mean())
close_to_close_variance = float((clean["close_to_close_return"] ** 2).mean())
realized_variance = float(clean["minute_variance"].mean())

display(
    pd.DataFrame(
        [
            {"term": "overnight, squared", "value": overnight_variance},
            {"term": "session open to close, squared", "value": session_aggregate_variance},
            {"term": "twice their cross-product", "value": 2 * cross_product},
            {
                "term": "the three added",
                "value": overnight_variance + session_aggregate_variance + 2 * cross_product,
            },
            {"term": "close to close, squared", "value": close_to_close_variance},
        ]
    )
)
# 显示文字：日收益平方中隔夜部分的份额：`{overnight_variance / close_to_close_variance:.1%}`
print(
    f"Share of the daily square that happens overnight: {overnight_variance / close_to_close_variance:.1%}"
)
# 显示文字：根据分钟收益计算的交易时段方差：年化 `{np.sqrt(realized_variance) * annualize:.4f}`（译注：原文标签称“方差”，表达式显示的是该方差开平方后得到的年化波动率。）
print(f"Session variance minute by minute: {np.sqrt(realized_variance) * annualize:.4f} annualized")
# 显示文字：根据整个交易时段的开盘至收盘收益估计的时段方差：年化 `{np.sqrt(session_aggregate_variance) * annualize:.4f}`（译注：原文标签称“方差”，表达式显示的是该方差开平方后得到的年化波动率。）
print(
    "Session variance from the aggregate open-to-close return: "
    f"{np.sqrt(session_aggregate_variance) * annualize:.4f} annualized"
)
# 显示文字：两者之比：`{realized_variance / session_aggregate_variance:.3f}`
print(f"Ratio of the two: {realized_variance / session_aggregate_variance:.3f}")

# %% [markdown]
# 恒等式精确到最后一位，这是必然的；真正获得的信息是各项有多大。该市场每天二十四小时中只开市六个半小时，隔夜收益平方占日收益平方的比例不小。交叉项相对于其余两项很小，说明两段收益接近不相关。
#
# 最后一个比值回答不同问题。单分钟收益平方和与整段开收盘收益的平方，都可估计交易时段方差，但不一定相同。分钟平方和会记录收盘前已反向抵消的变动，整段收益却不会。两者的适用性取决于策略是否暴露于盘中往返过程。整段持有的头寸面对首尾合计变化，盘中交易则会面对过程中各次变化。
#
# 无论如何，将日内测量与日频估计量比较时必须考虑隔夜部分。隔夜持仓承担的那一段风险，是日内指标看不到的。

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)

sessions = clean["date"].to_list()
ax = axes[0]
# 显示文字：开市交易时段
ax.plot(
    sessions,
    clean["minute_variance"].sqrt() * annualize,
    linewidth=0.7,
    color=COLORS["blue"],
    label="Trading session",
)
ax.plot(
    sessions,
    clean["overnight_return"].abs() * annualize,
    linewidth=0.5,
    alpha=0.7,
    color=COLORS["amber"],
    label="Overnight",
)
# 显示文字：年化波动率
ax.set_ylabel("Annualized volatility")
# 显示文字：同一收盘至收盘区间的两个组成部分
ax.set_title("Two components of the same day")
ax.legend(fontsize=7)

ax = axes[1]
ax.plot(
    sessions,
    (clean["minute_variance"].sqrt() * annualize).rolling_mean(ROLLING_WINDOW),
    linewidth=1,
    color=COLORS["blue"],
    label="Trading session",
)
ax.plot(
    sessions,
    (clean["overnight_return"].abs() * annualize).rolling_mean(ROLLING_WINDOW),
    linewidth=1,
    color=COLORS["amber"],
    label="Overnight",
)
ax.set_ylabel("Annualized volatility")
ax.set_xlabel("Session")
# 显示文字：相同两项在 `{ROLLING_WINDOW}` 个交易日上的均值
ax.set_title(f"The same two, averaged over {ROLLING_WINDOW} sessions")
ax.legend(fontsize=7)

# 显示文字：市场一天大部分时间休市，休市期间价格也会变化
fig.suptitle("The market is shut for most of the day, and it moves then too")
# 显示文字：上下两幅图共用横跨两年的时间轴。上图对照分钟线测得的时段波动率与隔夜变动绝对值，二者逐日都较嘈杂，时段波动率一般更高，并且都在 2020 年 3 月出现尖峰。下图取二十个交易日平均，时段波动率全程高于隔夜指标，两者同步起伏。
show_with_alt(
    fig,
    "Two stacked panels sharing a time axis over two years. The top draws the session "
    "volatility measured from minute bars against the absolute overnight move, both noisy "
    "day to day, with the session series generally the larger and both spiking in March "
    "2020. The bottom draws the same two averaged over twenty sessions, where the session "
    "series stays above the overnight one throughout and the two move together.",
)

# %% [markdown]
# <a id="which-daily-estimator-to-use"></a>
#
# ## 应选哪种日频估计量？
#
# 要按准确度排名，需要一致口径的目标。上一节已经说明这里没有这样的目标：日内测量只覆盖交易时段，各种日频估计的覆盖范围又不尽相同。
#
# 以下改用 ETF 面板复权日线，逐个交易日衡量各估计量**围绕自身历史移动平均的离散程度**。应明确它并非估计量的抽样误差：真实波动率在二十个交易日内确实会改变，所以该量包含真实变化，而分母里的移动平均也含估计量自身的噪声。四种估计量也未针对完全相同的区间，收盘到收盘的估计跨交易时段边界，其余三种不跨。
#
# 它能说明的是：模型实际读到的特征列有多锯齿。这是输出列的性质，可以帮助决定使用前需不需要平滑。


# %%
def range_volatility(frame: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 计算单个交易日的 Garman-Klass 波动率并年化，同时给出收盘到收盘的收益。
    """Per-session Garman-Klass volatility, annualized, plus the close-to-close return."""
    return frame.with_columns(
        log_return=pl.col("close").log().diff(),
        volatility=(
            (
                0.5 * (pl.col("high") / pl.col("low")).log().pow(2)
                - (2 * np.log(2) - 1) * (pl.col("close") / pl.col("open")).log().pow(2)
            ).clip(lower_bound=0)
            * SESSIONS_PER_YEAR
        ).sqrt(),
    ).drop_nulls()


spy = (
    load_etfs(symbols=[DAILY_SYMBOL])
    .filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    .filter(pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
    .sort("timestamp")
    .select(["timestamp", "open", "high", "low", "close"])
)

per_session = spy.with_columns(
    close_to_close=(pl.col("close").log().diff().pow(2) * SESSIONS_PER_YEAR).sqrt(),
    parkinson=(
        (pl.col("high") / pl.col("low")).log().pow(2) / (4 * np.log(2)) * SESSIONS_PER_YEAR
    ).sqrt(),
    garman_klass=(
        (
            0.5 * (pl.col("high") / pl.col("low")).log().pow(2)
            - (2 * np.log(2) - 1) * (pl.col("close") / pl.col("open")).log().pow(2)
        ).clip(lower_bound=0)
        * SESSIONS_PER_YEAR
    ).sqrt(),
    rogers_satchell=(
        (
            (pl.col("high") / pl.col("close")).log() * (pl.col("high") / pl.col("open")).log()
            + (pl.col("low") / pl.col("close")).log() * (pl.col("low") / pl.col("open")).log()
        ).clip(lower_bound=0)
        * SESSIONS_PER_YEAR
    ).sqrt(),
).drop_nulls()

ESTIMATORS = ["close_to_close", "parkinson", "garman_klass", "rogers_satchell"]

efficiency = pd.DataFrame(
    [
        {
            "estimator": name,
            "mean, annualized": per_session[name].mean(),
            "dispersion around its trailing average": float(
                (per_session[name] / per_session[name].rolling_mean(ROLLING_WINDOW))
                .drop_nulls()
                .std()
            ),
            "sessions estimated at zero": int((per_session[name] < 1e-6).sum()),
        }
        for name in ESTIMATORS
    ]
).sort_values("dispersion around its trailing average")
display(efficiency)

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
smooth = per_session.select(
    [pl.col("timestamp")]
    + [pl.col(name).rolling_mean(ROLLING_WINDOW).alias(name) for name in ESTIMATORS]
).drop_nulls()
for name, color in zip(
    ESTIMATORS, [COLORS["recede"], COLORS["amber"], COLORS["blue"], COLORS["copper"]]
):
    ax.plot(smooth["timestamp"], smooth[name], linewidth=0.8, alpha=0.9, color=color, label=name)
# 显示文字：年化波动率
ax.set_ylabel("Annualized volatility")
ax.set_xlabel("Session")
# 显示文字：同一目标的四种估计，各在 `{ROLLING_WINDOW}` 个交易日上取均值
ax.set_title(f"Four estimators of the same thing, averaged over {ROLLING_WINDOW} sessions")
ax.legend(fontsize=7)
# 显示文字：图中绘出同一证券全样本的四种波动率估计，均经二十个交易日平均。它们在相近日期同步升降，几乎贴在一起。收盘到收盘的序列噪声最大、峰值最高，三种区间估计更集中，峰值处也略低。
show_with_alt(
    fig,
    "Four volatility estimators for the same symbol, each averaged over twenty sessions and "
    "drawn over the whole sample. All four rise and fall together at the same dates and are "
    "sit almost on top of one another, with the close-to-close series the noisiest and "
    "reaching the highest peaks and the three range-based ones tighter and a little "
    "below it there.",
)

# %% [markdown]
# 在所报告的两项指标上，收盘到收盘这一列都与其余各列有明显区别。它围绕自身均值的离散程度最高，也是唯一有相当数量交易日取值为零的一列。原文称，只要某日收盘价回到当日开盘价，无论盘中如何波动，收盘到收盘的变动都是零。（译注：当日收盘价等于当日开盘价，只能说明开盘到收盘的收益为零。收盘到收盘的收益为零，要求当日收盘价等于上一交易日收盘价。）纳入最高价和最低价，就能捕捉只看端点会漏掉的盘中波动。各公式效率的理论推导见第 8 章。
#
# 均值列按各估计量的水平排序，这个次序无法说明哪种估计更准确。各公式对价格过程各有假设，覆盖的时段也不同，本笔记本没有可供核验的共同目标。应把这个水平理解为各估计量自身的尺度。在同一特征中混用两种估计量之前，必须先调整尺度。

# %% [markdown]
# <a id="the-librarys-versions-and-the-one-that-sees-the-gap"></a>
#
# ## 库中的实现，以及能捕捉隔夜缺口的估计量
#
# `ml4t.engineer.features.volatility` 以 Polars 表达式提供全部五种估计量。它们按窗口计算，先对窗口内的方差取平均，再开平方。前面的单元则逐个交易日计算，先开平方，再取平均。因此，即使采用同一公式，两种实现的结果也不完全相同。平方根的均值与均值的平方根之间的差别，远小于不同估计量之间的差异。
#
# 运行这项比较，是为了看第五种估计量。**Yang-Zhang** 将隔夜成分与日内成分相加。原文据此认为，五种估计量中只有它以第 1 部分所分解的全天为目标，因此预期它的水平高于其余四种。（译注：如下文所示，收盘到收盘估计量也覆盖全天。Yang-Zhang 的独特之处在于单独估计隔夜成分，再将其与日内成分合并。仅凭覆盖时段，无法断定它的水平高于收盘到收盘估计量。）

# %%
library = (
    per_session.with_columns(log_return=pl.col("close").log().diff())
    .with_columns(
        library_close=realized_volatility("log_return", period=ROLLING_WINDOW),
        library_parkinson=parkinson_volatility("high", "low", period=ROLLING_WINDOW),
        library_garman_klass=garman_klass_volatility(
            "open", "high", "low", "close", period=ROLLING_WINDOW
        ),
        library_rogers_satchell=rogers_satchell_volatility(
            "open", "high", "low", "close", period=ROLLING_WINDOW
        ),
        library_yang_zhang=yang_zhang_volatility(
            "open", "high", "low", "close", period=ROLLING_WINDOW
        ),
    )
    .drop_nulls()
)

display(
    pd.DataFrame(
        [
            {
                "expression": name.removeprefix("library_"),
                "mean, annualized": library[name].mean(),
                "sees the overnight gap": name.endswith(("close", "yang_zhang")),
            }
            for name in library.columns
            if name.startswith("library_")
        ]
    )
)

# %% [markdown]
# Yang-Zhang 与收盘到收盘的估计都会跨过交易时段边界，二者的目标均覆盖全天，而不仅是开市时段。三种纯日内估计衡量的范围较小，不能直接按水平与之比较。第 1 部分的分解揭示了同一点，也解释了为什么特征集不该混用这些量。

# %% [markdown]
# <a id="part-2-three-horizons-instead-of-one"></a>
#
# # 第 2 部分：用三个期限代替一个期限
#
# **异质自回归**模型（HAR；Corsi，2009）使用三个期限的历史波动率预测下一交易日，即最近一日、过去一周平均和过去一月平均。
#
# $$RV_{t+1} = c + \beta_d\,RV^{(d)}_t + \beta_w\,RV^{(w)}_t + \beta_m\,RV^{(m)}_t + \varepsilon_{t+1}$$
#
# 这种形式的依据来自经济行为。按不同频率交易的人观察不同期限的波动率，并据此行动，市场波动率相当于多种反应叠加，很难用单一衰减表示。HAR 是线性回归，比 GARCH 更易拟合和解释，每个系数就是相应期限的权重。
#
# 基于第 1 部分的比较，回归变量由区间波动率构建，并分别施加滞后，保证预测右侧的所有量都在作出预测的交易日已知。

# %%
HORIZONS = {"daily": 1, "weekly": 5, "monthly": 22}

spy = (
    load_etfs(symbols=[DAILY_SYMBOL])
    .filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    .filter(pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
    .sort("timestamp")
    .select(["timestamp", "open", "high", "low", "close"])
)


def range_volatility(frame: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 计算单个交易日的 Garman-Klass 波动率并年化，同时给出收盘到收盘的收益。
    """Per-session Garman-Klass volatility, annualized, plus the close-to-close return."""
    return frame.with_columns(
        log_return=pl.col("close").log().diff(),
        volatility=(
            (
                0.5 * (pl.col("high") / pl.col("low")).log().pow(2)
                - (2 * np.log(2) - 1) * (pl.col("close") / pl.col("open")).log().pow(2)
            ).clip(lower_bound=0)
            * SESSIONS_PER_YEAR
        ).sqrt(),
    ).drop_nulls()


def har_frame(frame: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 将三个滞后平均值和下一交易日波动率放在同一张表中。
    """The three lagged averages and the next session's volatility, as one table."""
    return (
        frame.with_columns(
            [
                pl.col("volatility").shift(1).rolling_mean(length).alias(name)
                for name, length in HORIZONS.items()
            ]
        )
        .rename({"volatility": "target"})
        .drop_nulls()
    )


spy_volatility = range_volatility(spy)
har = har_frame(spy_volatility)
# 显示文字：`{DAILY_SYMBOL}`：`{spy_volatility.height:,}` 个交易日，其中 `{har.height:,}` 个可用于模型
print(f"{DAILY_SYMBOL}: {spy_volatility.height:,} sessions, {har.height:,} usable for the model")
display(har.select(["timestamp", *HORIZONS, "target"]).tail(3))

# %% [markdown]
# <a id="fitting-it-and-correcting-the-standard-errors"></a>
#
# ## 拟合模型并校正标准误
#
# 回归采用普通最小二乘法。教科书中的标准误假定残差同方差且无序列相关。对于波动率序列，这两个假设都不能想当然地接受。波动率序列几乎按定义就具有异方差性，而动态结构一旦设定有误，残差中便会留下自相关。
#
# 要分清回归变量的窗口重叠意味着什么。周度和月度回归变量都是滚动均值，相邻两行共用大部分输入，因此*回归变量*在不同行之间相关。普通最小二乘法可以处理这种相关性。单凭窗口重叠无法断定*残差*也相关。即使采用这种形式，只要模型设定正确，新息仍可能相互独立。因此，窗口重叠提示我们应当检查残差是否相关，本身不足以证明存在问题。
#
# 下面为同一组系数计算四套标准误。之所以需要四套，是因为要单独考察放宽某一个假设的影响，就必须固定估计方法的其他设定。教科书方法假设残差同方差且无序列相关。`HC3` 通过杠杆值调整放宽同方差假设。最后两套使用同一个 **Newey-West** 估计量，一次将滞后窗口设为零，另一次将其设为模型中的最长期限，以覆盖回归变量的窗口重叠可能引起的依赖所能延伸的范围。这两套估计只有滞后窗口不同，因此二者的比值反映了加入滞后协方差项对标准误的影响。另将 `HC3` 与教科书方法的结果比较，可以单独考察异方差修正的影响。

# %%
NEWEY_WEST_LAGS = max(HORIZONS.values())


def fit_har(frame: pl.DataFrame):
    # 中文说明
    # 用 OLS 拟合，Newey-West 标准误覆盖最长期限的重叠区间。
    """OLS with Newey-West standard errors over the longest horizon's overlap."""
    design = sm.add_constant(frame.select(list(HORIZONS)).to_pandas())
    return sm.OLS(frame["target"].to_numpy(), design).fit(
        cov_type="HAC", cov_kwds={"maxlags": NEWEY_WEST_LAGS}
    )


design = sm.add_constant(har.select(list(HORIZONS)).to_pandas())
target = har["target"].to_numpy()

har_fit = fit_har(har)
plain_fit = sm.OLS(target, design).fit()
leverage_fit = sm.OLS(target, design).fit(cov_type="HC3")
zero_lag_fit = sm.OLS(target, design).fit(cov_type="HAC", cov_kwds={"maxlags": 0})

display(
    pd.DataFrame(
        {
            "coefficient": har_fit.params,
            "standard error, textbook": plain_fit.bse,
            "standard error, HC3": leverage_fit.bse,
            "standard error, Newey-West at zero lags": zero_lag_fit.bse,
            f"standard error, Newey-West at {NEWEY_WEST_LAGS} lags": har_fit.bse,
            "ratio, HC3 to textbook": leverage_fit.bse / plain_fit.bse,
            "ratio, the two Newey-West columns": har_fit.bse / zero_lag_fit.bse,
        }
    )
)
print(f"R-squared: {har_fit.rsquared:.4f}")

# %% [markdown]
# 各系数完全未变。改变的是拟合对这些系数报告的不确定性，两列比值说明变化来自哪里。
#
# 第一列比值单独衡量异方差修正，第二列固定其他设定，只衡量滞后窗口。若第二个比值接近一，说明在零阶基础上添加滞后协方差项带来的改变不大。这是关于估计值的结论，不能直接推断残差不相关。Newey-West 在窗口内加总的是「解释变量乘以残差」所得乘积的协方差；即使残差自己相关，乘上这些解释变量后碰巧接近不相关，也会得到相同比值。
#
# HAR 的优势在于系数本身有直观含义。每个系数对应一个期限，彼此大小说明当前波动率由哪个期限承载，能辅助实际判断。GARCH 也预测波动率，却以单一衰减率概括，无法给出相同分解。
#
# 阅读时注意两点。系数并未被约束为正，一个期限出现负系数，通常反映它与其他期限共线，并不一定表示该期限波动越强、下期波动就越弱。对于持续性序列，三个系数和接近一，因此一项权重上升时往往另一项下降。应合在一起阅读。

# %% [markdown]
# <a id="against-garch-out-of-sample"></a>
#
# ## 与 GARCH 作样本外比较
#
# 两个模型使用相同训练段拟合，并在同一测试段给出一步预测。先说明目标并不完全一样：HAR 面向用于构建它的区间波动率，GARCH 面向收盘到收盘收益的方差。因此两者的水平差异有一部分源于定义，下面的误差指标也会包含这部分。

# %%
TRAIN_FRACTION = 0.7

split = int(har.height * TRAIN_FRACTION)
train, test = har.head(split), har.tail(har.height - split)

har_out_of_sample = fit_har(train).predict(sm.add_constant(test.select(list(HORIZONS)).to_pandas()))

returns_percent = pd.Series(
    spy_volatility["log_return"].to_numpy() * 100,
    index=pd.DatetimeIndex(spy_volatility["timestamp"].to_list()),
)
split_timestamp = pd.Timestamp(test["timestamp"][0])
garch_fit = arch_model(returns_percent, mean="Constant", vol="GARCH", p=1, q=1).fit(
    disp="off", last_obs=split_timestamp
)
origin = returns_percent.index[returns_percent.index.get_loc(split_timestamp) - 1]
garch_out_of_sample = (
    np.sqrt(garch_fit.forecast(horizon=1, start=origin, reindex=False).variance["h.1"].to_numpy())
    * np.sqrt(SESSIONS_PER_YEAR)
    / 100
)[: test.height]

actual = test["target"].to_numpy()
display(
    pd.DataFrame(
        [
            {
                "model": name,
                "root mean squared error": float(np.sqrt(np.mean((forecast - actual) ** 2))),
                "mean absolute error": float(np.mean(np.abs(forecast - actual))),
                "mean forecast": float(np.mean(forecast)),
                "correlation with the target": float(np.corrcoef(forecast, actual)[0, 1]),
            }
            for name, forecast in [
                ("HAR", har_out_of_sample.to_numpy()),
                ("GARCH", garch_out_of_sample),
            ]
        ]
        + [{"model": "the target itself", "mean forecast": float(np.mean(actual))}]
    )
)

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)

test_sessions = test["timestamp"].to_list()
ax = axes[0]
# 显示文字：目标
ax.plot(test_sessions, actual, linewidth=0.5, alpha=0.6, color=COLORS["neutral"], label="Target")
ax.plot(test_sessions, har_out_of_sample, linewidth=0.9, color=COLORS["blue"], label="HAR")
ax.plot(test_sessions, garch_out_of_sample, linewidth=0.9, color=COLORS["amber"], label="GARCH")
# 显示文字：年化波动率
ax.set_ylabel("Annualized volatility")
# 显示文字：一步预测，参数在该区间开始前拟合
ax.set_title("One-step-ahead forecasts, parameters fitted before the block")
ax.legend(fontsize=7)

ax = axes[1]
ax.plot(test_sessions, har_out_of_sample - actual, linewidth=0.5, color=COLORS["blue"], label="HAR")
ax.plot(
    test_sessions, garch_out_of_sample - actual, linewidth=0.5, color=COLORS["amber"], label="GARCH"
)
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
# 显示文字：预测值减目标值
ax.set_ylabel("Forecast minus target")
ax.set_xlabel("Session")
# 显示文字：同一刻度上的误差
ax.set_title("Errors, on the same scale")
ax.legend(fontsize=7)

# 显示文字：两种波动率模型，预测目标的具体口径不同
fig.suptitle("Two models of the same thing, forecasting two slightly different things")
# 显示文字：两幅图覆盖测试段。上图对照目标波动率、HAR 及 GARCH 预测，两者都能跟随较大变动，但 HAR 更贴近目标，GARCH 全程高出一截。下图绘预测减目标的误差，GARCH 误差整体偏正，二者在相近日期一同扩大。
show_with_alt(
    fig,
    "Two stacked panels over the test block. The top draws the target volatility against "
    "the HAR and GARCH forecasts: both track its large movements, the HAR line sitting "
    "closer to the target and the GARCH line at a visibly higher level throughout. The "
    "bottom draws each forecast minus the target, with the GARCH errors offset above zero "
    "and both widening at the same dates.",
)

# %% [markdown]
# 先看预测均值，再看误差列。两个模型估计的量不同，因而平均水平不同。若预测与目标采用不同测量方法，平方误差就会把口径差异也当成预测不准。相关系数不随恒定水平差异改变，更适合阅读这部分比较。
#
# 因此能够证明的比表面看起来少。可以说的是：只用三个滞后均值做线性回归，跟踪已实现波动率的程度与拟合的 GARCH 大致相当，所需实现却简单得多。这就是 HAR 成为已实现波动率研究中标准基准的原因。

# %% [markdown]
# <a id="the-coefficients-as-features"></a>
#
# ## 将回归系数用作特征
#
# 在移动窗口上重估，使三个权重形成三个缓慢变化的列，其变化反映当前哪个期限在主导波动率。系数需要估计，所以窗口取长；步长取一个月，因为每日重估很可能使列的变化主要来自估计噪声。

# %%
REFIT_WINDOW = 504  # 每次拟合读取的交易日数，约两年
REFIT_STEP = 22  # 两次拟合间隔的交易日数，约一个月

rolling_rows = []
for start in range(0, har.height - REFIT_WINDOW, REFIT_STEP):
    window = har.slice(start, REFIT_WINDOW)
    fit = fit_har(window)
    rolling_rows.append(
        {
            "timestamp": window["timestamp"][-1],
            **{name: fit.params[name] for name in HORIZONS},
            "r_squared": fit.rsquared,
        }
    )

rolling_har = pd.DataFrame(rolling_rows).set_index("timestamp")
# 显示文字：重估 `{len(rolling_har)}` 次，每次使用 `{REFIT_WINDOW}` 个交易日
print(f"Refits: {len(rolling_har)}, each on {REFIT_WINDOW} sessions")

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)

ax = axes[0]
for name, color in zip(HORIZONS, [COLORS["blue"], COLORS["amber"], COLORS["copper"]]):
    ax.plot(rolling_har.index, rolling_har[name], linewidth=1, color=color, label=name)
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
# 显示文字：系数
ax.set_ylabel("Coefficient")
# 显示文字：各个时期由哪个期限承担主要权重？
ax.set_title("Which horizon carries the weight, and when")
ax.legend(fontsize=7)

ax = axes[1]
ax.fill_between(rolling_har.index, 0, rolling_har["r_squared"], alpha=0.3, color=COLORS["blue"])
ax.plot(rolling_har.index, rolling_har["r_squared"], linewidth=1, color=COLORS["blue"])
ax.set_ylabel("R-squared")
# 显示文字：窗口结束的交易日
ax.set_xlabel("Session the window ends")
# 显示文字：拟合能解释多少波动
ax.set_title("How much of the variation the fit explains")

# 显示文字：每 `{REFIT_STEP}` 个交易日重估一次，每次读取 `{REFIT_WINDOW}` 个交易日
fig.suptitle(f"Refitted every {REFIT_STEP} sessions, each fit reading {REFIT_WINDOW}")
# 显示文字：两幅图沿重估日期上下排列。上图绘三个 HAR 系数，它们变化明显，多次互相交叉。周度系数在许多时期最大，日度系数偶有超越，月度系数在几个窗口低于零。下图的决定系数 R² 在全样本内约于六分之一至四分之三之间起伏。
show_with_alt(
    fig,
    "Two stacked panels over the refit dates. The top draws the three HAR coefficients, "
    "which move substantially and cross each other repeatedly; the weekly one is the "
    "largest over much of the sample, the daily one overtakes it in places, and the monthly "
    "one dips below zero in a few windows. The bottom draws the fit's R-squared, which "
    "rises and falls between about a sixth and three quarters across the sample.",
)

# %% [markdown]
# <a id="the-shape-of-the-term-structure"></a>
#
# ## 期限结构的形状
#
# 短期限除以长期限，用一个数字表明当前波动率比近期历史高还是低。大于一，即最近比过去一个月更波动；小于一则更平静。它在实际中变化有一定范围，不同年份具有相同含义。与 `08_garch_volatility` 讨论排名的原因相同，作为状态条件特征往往需要这种形式。图中使用约一个月的平滑线，因为原始日度比值受分子中那一个交易日主导，峰值可达平均数的好几倍。

# %%
term_structure = (
    spy_volatility.with_columns(
        short=pl.col("volatility").rolling_mean(HORIZONS["daily"]),
        long=pl.col("volatility").rolling_mean(HORIZONS["monthly"]),
    )
    .with_columns(ratio=pl.col("short") / pl.col("long"))
    .drop_nulls()
)

frame = term_structure.select(["timestamp", "ratio"]).to_pandas().set_index("timestamp")
smoothed = frame["ratio"].rolling(HORIZONS["monthly"]).mean()

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.plot(frame.index, frame["ratio"], linewidth=0.4, alpha=0.4, color=COLORS["recede"])
ax.plot(frame.index, smoothed, linewidth=1, color=COLORS["blue"])
ax.axhline(1.0, color=COLORS["neutral"], linestyle="--", linewidth=0.6)
ax.fill_between(
    frame.index, 1.0, smoothed, where=smoothed > 1.0, alpha=0.25, color=COLORS["copper"]
)
ax.fill_between(frame.index, 1.0, smoothed, where=smoothed <= 1.0, alpha=0.25, color=COLORS["blue"])
# 显示文字：短期限除以长期限
ax.set_ylabel("Short horizon over long")
ax.set_xlabel("Session")
# 显示文字：波动率何时高于、何时低于自身的月均水平？
ax.set_title("Volatility above its own month, and below it")
# 显示文字：单个交易日波动率与二十二日平均的比值，用浅线画每日原值，叠加平滑线，以一为虚线参考。平滑线围绕参考线振荡，上下分别着色；最剧烈的抛售时，高于参考线的偏幅最大。
show_with_alt(
    fig,
    "The ratio of a one-session volatility to a twenty-two-session average, drawn faintly "
    "day by day with a smoothed line over it and a dashed reference at one. The smoothed "
    "line oscillates around the reference, shaded on one side when above and the other "
    "when below, with the largest excursions above during the sharpest sell-offs.",
)

# %% [markdown]
# <a id="part-3-how-jagged-is-the-path"></a>
#
# # 第 3 部分：路径有多粗糙？
#
# **Hurst 指数** $H$ 描述序列的移动幅度怎样随时间间隔长度缩放。对随机游走，移动距离按间隔的平方根增长，对应 $H = 1/2$。指数超过二分之一时有持续性：一次移动之后更可能沿相同方向再动，所以走得比随机游走更远。低于二分之一表示反持续，或称
# **粗糙**：变动更常被反转，路径更锯齿，净移动距离更小。
#
# 估计前要区分两种用途。用于**收益率**的 $H$ 反映价格更偏趋势还是回归，流动性强的市场通常接近二分之一，否则可能存在可交易规律。用于**对数波动率**时，衡量的是波动率路径的粗糙程度。Gatheral、Jaisson 和 Rosenbaum（2018）在所研究的各项资产上得到接近十分之一的结果，远低于传统波动率模型数十年来假定的二分之一。

# %% [markdown]
# <a id="two-ways-to-estimate-it"></a>
#
# ## 两种估计方法
#
# **重标极差法**是原始方法。把序列按 $s$ 大小分窗。在各窗口内累计相对该窗均值的偏差，取累计值的极差，除以该窗的标准差。然后跨窗口取平均，并对若干窗口长度重复。在双对数尺度上，平均重标极差相对于窗口长度的斜率即为 $H$。
#
# **去趋势波动分析**做类似的事，但能消除趋势影响。先对序列积分，再分别从每个窗口去掉一条拟合直线而非仅去均值，测量剩余波动。将其对窗口长度作双对数回归，斜率对应同一指数。当序列有漂移、重标极差会吸收这一漂移时，去趋势方法的估计相对不受这类漂移影响。
#
# 两种方法都在对数尺度拟合直线，因此除指数外都报告 $R^2$。旁边的 $R^2$ 可检查这种方法所假定的幂律关系是否确实成立。若散点本来不落在直线附近，从中读出的斜率就很难视为有关标度的有效估计。

# %%
MINIMUM_WINDOW = 10
WINDOW_GROWTH = 1.5


def window_sizes(n: int, minimum: int, maximum: int | None = None) -> list[int]:
    # 中文说明
    # 窗口长度按几何级数取值，使其在对数轴上均匀分布。
    """Geometrically spaced window sizes, so the log axis is evenly covered."""
    maximum = maximum if maximum is not None else n // 4
    sizes, size = [], minimum
    while size <= maximum:
        sizes.append(size)
        size = int(size * WINDOW_GROWTH)
    return sorted(set(sizes))


def rescaled_range(series: np.ndarray, minimum: int = 20, maximum: int | None = None):
    # 中文说明
    # 通过重标极差估计 Hurst 指数，并返回直线所拟合的各点。
    """Hurst exponent by rescaled range, with the points the line was fitted to."""
    log_sizes, log_statistic = [], []
    for size in window_sizes(len(series), minimum, maximum):
        values = []
        for index in range(len(series) // size):
            window = series[index * size : (index + 1) * size]
            spread = window.std(ddof=1)
            if spread > 0:
                deviations = np.cumsum(window - window.mean())
                values.append((deviations.max() - deviations.min()) / spread)
        if values:
            log_sizes.append(np.log(size))
            log_statistic.append(np.log(np.mean(values)))
    fit = stats.linregress(log_sizes, log_statistic)
    return np.array(log_sizes), np.array(log_statistic), fit.slope, fit.rvalue**2


def detrended_fluctuation(
    series: np.ndarray, minimum: int = MINIMUM_WINDOW, maximum: int | None = None, order: int = 1
):
    # 中文说明
    # 通过去趋势波动分析估计 Hurst 指数，并返回对应拟合点。
    """Hurst exponent by detrended fluctuation analysis, with its fitted points."""
    profile = np.cumsum(series - series.mean())
    log_sizes, log_fluctuation = [], []
    for size in window_sizes(len(series), minimum, maximum):
        steps = np.arange(size)
        fluctuations = []
        for index in range(len(series) // size):
            segment = profile[index * size : (index + 1) * size]
            trend = np.polyval(np.polyfit(steps, segment, order), steps)
            fluctuations.append(np.sqrt(np.mean((segment - trend) ** 2)))
        if fluctuations:
            log_sizes.append(np.log(size))
            log_fluctuation.append(np.log(np.mean(fluctuations)))
    fit = stats.linregress(log_sizes, log_fluctuation)
    return np.array(log_sizes), np.array(log_fluctuation), fit.slope, fit.rvalue**2


# %% [markdown]
# <a id="the-two-series-and-what-each-one-says"></a>
#
# ## 两条不同序列，各自说明什么？
#
# 收益率直接输入。对波动率则先取**对数的一阶增量**。粗糙波动率的发现针对的正是这种增量：它所质疑的模型认为这些增量像随机游走的增量，而实测并非如此。

# %%
returns_series = spy_volatility["log_return"].to_numpy()
log_volatility = np.log(spy_volatility["volatility"].to_numpy().clip(min=1e-10))
log_volatility_increments = np.diff(log_volatility)

estimates = []
for name, series in [
    ("returns", returns_series),
    ("log-volatility increments", log_volatility_increments),
]:
    rs_sizes, rs_values, rs_exponent, rs_fit = rescaled_range(series)
    dfa_sizes, dfa_values, dfa_exponent, dfa_fit = detrended_fluctuation(series)
    estimates.append(
        {
            "series": name,
            "H, rescaled range": rs_exponent,
            "R-squared, rescaled range": rs_fit,
            "H, detrended fluctuation": dfa_exponent,
            "R-squared, detrended fluctuation": dfa_fit,
            "_points": (rs_sizes, rs_values, dfa_sizes, dfa_values),
        }
    )

display(pd.DataFrame(estimates).drop(columns="_points"))

# %%
fig, axes = plt.subplots(2, 2, figsize=FIGSIZE["grid_3x2"])

for row, estimate in enumerate(estimates):
    rs_sizes, rs_values, dfa_sizes, dfa_values = estimate["_points"]
    for column, (sizes, values, exponent, label) in enumerate(
        [
            (rs_sizes, rs_values, estimate["H, rescaled range"], "Rescaled range"),
            (dfa_sizes, dfa_values, estimate["H, detrended fluctuation"], "Detrended fluctuation"),
        ]
    ):
        ax = axes[row, column]
        ax.scatter(sizes, values, s=14, color=COLORS["blue"], zorder=3)
        ax.plot(
            sizes,
            exponent * sizes + (values[0] - exponent * sizes[0]),
            linestyle="--",
            linewidth=1,
            color=COLORS["negative"],
        )
        ax.set_title(f"{label}, {estimate['series']}")
        # 显示文字：窗口长度的对数
        ax.set_xlabel("Log window size")
        # 显示文字：统计量的对数
        ax.set_ylabel("Log statistic")

# 显示文字：指数是斜率，所以先看各点是否近似成直线
fig.suptitle("The exponent is a slope, so the points have to be on a line")
# 显示文字：二行二列的双对数散点图分别叠加虚线拟合。上行为收益率，下行为对数波动率增量；左列是重标极差，右列是去趋势波动。收益率的点靠近有清晰正斜率的直线；对数波动率的直线则平坦得多。
show_with_alt(
    fig,
    "A two by two grid of log-log scatter plots with a dashed fitted line through each. "
    "The top row is for returns and the bottom for log-volatility increments; the left "
    "column is the rescaled range and the right the detrended fluctuation. The returns "
    "points lie close to their lines with a clear positive slope; the log-volatility "
    "points lie on much flatter lines.",
)

# %%
for estimate in estimates:
    # 显示文字：`{estimate['series']}`：重标极差 `{estimate['H, rescaled range']:.3f}`，去趋势波动 `{estimate['H, detrended fluctuation']:.3f}`；随机游走的参照为 0.5
    print(
        f"{estimate['series']}: "
        f"rescaled range {estimate['H, rescaled range']:.3f}, "
        f"detrended fluctuation {estimate['H, detrended fluctuation']:.3f}, "
        f"against 0.5 for a random walk"
    )

# %% [markdown]
# 以二分之一为参照，也将两行互相对比。无论方法如何，两类序列都落在不同位置，差异方向才是发现：收益的标度接近随机游走，而对数波动率增量的指数远低于此，说明波动率改变方向的频率远高于随机游走。
#
# 这就是「粗糙」的实际含义。多数传统波动率模型将对数波动率建模为随机游走一类的过程，所假定的路径比数据更平滑。因此尖峰过后，它们可能追随下行得太慢：模型预计高水平持续，而数据中下一次增量更可能反转上一次变动。
#
# 两种方法不会完全一致，任何一个结果也都不是物理常数。斜率仅从少数平均点估计，这些点依赖相互重叠的序列结构，所选窗口长度范围也会影响估值。读指数时应一起读旁边的 $R^2$，两种方法间几个百分之一的差距宜视作噪声。

# %% [markdown]
# <a id="roughness-over-time"></a>
#
# ## 随时间变化的粗糙度
#
# 将指数在移动窗口上计算，便得到一列特征。收益率的指数缓慢描述市场更偏趋势还是回归；对数波动率的指数则说明当前波动状态有多突发和锯齿。

# %%
HURST_WINDOW = 252
HURST_STEP = 10  # 两次估计之间相隔的交易日数。每次估计都综合多个子窗口的统计量进行一次拟合。

rolling_rows = []
for end in range(HURST_WINDOW, len(returns_series), HURST_STEP):
    _, _, returns_exponent, _ = detrended_fluctuation(
        returns_series[end - HURST_WINDOW : end], maximum=HURST_WINDOW // 4
    )
    # 增量序列比收益序列少一个观测，其窗口结束索引因此提前一位，实际覆盖相同的交易日。
    _, _, volatility_exponent, _ = detrended_fluctuation(
        log_volatility_increments[max(0, end - HURST_WINDOW - 1) : end - 1],
        maximum=HURST_WINDOW // 4,
    )
    rolling_rows.append(
        {
            "timestamp": spy_volatility["timestamp"][end],
            "returns": returns_exponent,
            "log-volatility": volatility_exponent,
        }
    )

rolling_hurst = pd.DataFrame(rolling_rows).set_index("timestamp")
# 显示文字：滚动估计次数：`{len(rolling_hurst)}`，每次用 `{HURST_WINDOW}` 个交易日拟合
print(f"Rolling estimates: {len(rolling_hurst)}, each fitted on {HURST_WINDOW} sessions")
# 显示文字：指数中位数：收益率 `{rolling_hurst['returns'].median():.3f}`，对数波动率 `{rolling_hurst['log-volatility'].median():.3f}`
print(
    "Median exponent: "
    f"returns {rolling_hurst['returns'].median():.3f}, "
    f"log-volatility {rolling_hurst['log-volatility'].median():.3f}"
)
# 显示文字：指数高于二分之一的窗口占比：收益率 `{(rolling_hurst['returns'] > 0.5).mean():.1%}`，对数波动率 `{(rolling_hurst['log-volatility'] > 0.5).mean():.1%}`
print(
    "Share of windows above one half: "
    f"returns {(rolling_hurst['returns'] > 0.5).mean():.1%}, "
    f"log-volatility {(rolling_hurst['log-volatility'] > 0.5).mean():.1%}"
)

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)

for ax, column, color, title in [
    (axes[0], "returns", COLORS["blue"], "Returns: trending above the line, reverting below"),
    (axes[1], "log-volatility", COLORS["copper"], "Log-volatility: rough throughout"),
]:
    ax.plot(rolling_hurst.index, rolling_hurst[column], linewidth=0.9, color=color)
    ax.axhline(0.5, color=COLORS["negative"], linestyle="--", linewidth=0.7)
    # 显示文字：随机游走
    ax.annotate(
        "A random walk",
        xy=(0.995, 0.5),
        xycoords=("axes fraction", "data"),
        xytext=(0, 3),
        textcoords="offset points",
        ha="right",
        fontsize=7,
        color=COLORS["negative"],
    )
    ax.set_ylabel("Exponent")
    ax.set_title(title)
# 显示文字：窗口结束的交易日
axes[1].set_xlabel("Session the window ends")

# 显示文字：在 `{HURST_WINDOW}` 个交易日的移动窗口上估计指数
fig.suptitle(f"The exponent on a {HURST_WINDOW}-session moving window")
# 显示文字：上下两图将滚动 Hurst 指数与二分之一的虚线参照比较。上图是收益率，围绕参考值反复穿越；下图是对数波动率增量，全程明显低于参考值，甚至没有接近。
show_with_alt(
    fig,
    "Two stacked panels, each drawing a rolling Hurst exponent against a dashed reference "
    "at one half. The top, for returns, oscillates around the reference and crosses it "
    "repeatedly. The bottom, for log-volatility increments, stays well below the reference "
    "throughout the sample without approaching it.",
)

# %% [markdown]
# 上图的变化可作区分时期的特征，下图更像是关于市场的一条稳定事实。收益率指数可双向越过参考线，保留这一列能区分时期；对数波动率指数几乎从不靠近参考线，因此仅用它难以区分时段，其取值更像是该资产类别的性质。
#
# 这项不对称是粗糙波动率研究的实践含义。它重要，是因为说明标准模型在粗糙度上有系统偏差；它难当作有区分力的特征，也是因为这种偏差在各处、各时期都朝相同方向。

# %% [markdown]
# <a id="the-library-expression-and-what-it-measures"></a>
#
# ## 库中的表达式实际测量什么？
#
# `hurst_exponent` 用 Polars 表达式计算滚动指数，接收的是**价格**列。这是第三种不同的序列：它对价格水平本身做重标极差，而非对收益率或波动率计算。三者回答不同问题，结果不必相同。

# %%
library_hurst = spy.with_columns(hurst=hurst_exponent("close", period=HURST_WINDOW))
library_values = library_hurst["hurst"].drop_nulls()

display(
    pd.DataFrame(
        [
            {
                "series": "close price, library expression",
                "median": library_values.median(),
                "share above one half": float((library_values > 0.5).mean()),
            },
            {
                "series": "returns, detrended fluctuation",
                "median": rolling_hurst["returns"].median(),
                "share above one half": float((rolling_hurst["returns"] > 0.5).mean()),
            },
        ]
    )
)

# %% [markdown]
# 这里两个结果的差别来自输入，不是实现错误。如果目标是价格水平的滚动指数，而在整个面板手工计算的成本过高，就使用库表达式。如果要刻画收益或波动率，应采用前面的手工计算，本章多数情况下都是后一种需求。

# %% [markdown]
# <a id="part-4-across-the-panel"></a>
#
# # 第 4 部分：扩展到面板
#
# 以上数字均来自单只证券。用相同方法在 ETF 面板上估计这三类量，可以判断哪些仅属该证券、哪些更像是资产类别的共同性质。

# %%
MINIMUM_PANEL_SESSIONS = 600

panel_source = (
    load_etfs()
    .filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    .filter(pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
    .sort(["symbol", "timestamp"])
)


def panel_row(symbol: str) -> dict | None:
    # 中文说明
    # 针对单只证券估计 HAR 系数及两种序列的指数；历史过短则返回 None。
    """HAR coefficients and both exponents for one symbol, or None where the history is short."""
    frame = panel_source.filter(pl.col("symbol") == symbol).select(
        ["timestamp", "open", "high", "low", "close"]
    )
    if frame.height < MINIMUM_PANEL_SESSIONS:
        return None

    volatility = range_volatility(frame)
    model_frame = har_frame(volatility)
    if model_frame.height < MINIMUM_PANEL_SESSIONS // 2:
        return None

    fit = fit_har(model_frame)
    increments = np.diff(np.log(volatility["volatility"].to_numpy().clip(min=1e-10)))
    _, _, returns_exponent, _ = detrended_fluctuation(volatility["log_return"].to_numpy())
    _, _, volatility_exponent, _ = detrended_fluctuation(increments)

    return {
        "symbol": symbol,
        **{name: fit.params[name] for name in HORIZONS},
        "r_squared": fit.rsquared,
        "H returns": returns_exponent,
        "H log-volatility": volatility_exponent,
    }


panel = pd.DataFrame(
    [row for symbol in panel_source["symbol"].unique().sort() if (row := panel_row(symbol))]
)
# 显示文字：已拟合证券数：共 `{panel_source['symbol'].n_unique()}` 只，其中 `{len(panel)}` 只完成
print(f"Symbols fitted: {len(panel)} of {panel_source['symbol'].n_unique()}")
display(panel.describe().loc[["mean", "std", "min", "max"]].round(4))

# %%
fig, axes = plt.subplots(2, 2, figsize=FIGSIZE["grid_3x2"])

ax = axes[0, 0]
for name, color in zip(HORIZONS, [COLORS["blue"], COLORS["amber"], COLORS["copper"]]):
    ax.hist(panel[name], bins=25, alpha=0.6, color=color, label=name)
ax.axvline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.6)
# 显示文字：系数
ax.set_xlabel("Coefficient")
ax.set_ylabel("Symbols")
# 显示文字：面板中各证券的三个 HAR 权重
ax.set_title("The three HAR weights across the panel")
ax.legend(fontsize=7)

ax = axes[0, 1]
ax.hist(panel["r_squared"], bins=25, color=COLORS["blue"])
ax.set_xlabel("R-squared")
ax.set_ylabel("Symbols")
# 显示文字：模型解释了多少波动率变化
ax.set_title("How much of volatility the model explains")

for ax, column, reference, title in [
    (axes[1, 0], "H returns", 0.5, "Exponent on returns"),
    (axes[1, 1], "H log-volatility", 0.5, "Exponent on log-volatility"),
]:
    ax.hist(panel[column], bins=25, color=COLORS["copper"])
    ax.axvline(reference, color=COLORS["negative"], linestyle="--", linewidth=0.8)
    ax.set_xlabel("Exponent")
    ax.set_ylabel("Symbols")
    ax.set_title(title)

# 显示文字：哪些指标在证券之间差异大，哪些较一致？
fig.suptitle("What varies across symbols, and what does not")
# 显示文字：二行二列的面板直方图。左上叠画三种 HAR 系数，其范围有别、部分重合；右上是 R²，集中于中等区间。左下的收益率指数聚在二分之一虚线附近，右下的对数波动率指数远低于同一基准，与收益指数的分布没有重合。
show_with_alt(
    fig,
    "A two by two grid of histograms across the ETF panel. Top left overlays the three HAR "
    "coefficients, which occupy different and partly overlapping ranges. Top right is the "
    "R-squared, concentrated over a moderate range. Bottom left is the exponent on returns, "
    "clustered near the dashed reference at one half. Bottom right is the exponent on "
    "log-volatility, clustered far below that reference with no overlap between the two.",
)

# %%
# 显示文字：收益率指数：中位数 `{panel['H returns'].median():.3f}`，共 `{len(panel)}` 只证券，`{(panel['H returns'] > 0.5).sum()}` 只高于二分之一
print(
    "Exponent on returns: "
    f"median {panel['H returns'].median():.3f}, "
    f"{(panel['H returns'] > 0.5).sum()} of {len(panel)} symbols above one half"
)
# 显示文字：对数波动率指数：中位数 `{panel['H log-volatility'].median():.3f}`，共 `{len(panel)}` 只证券，`{(panel['H log-volatility'] > 0.5).sum()}` 只高于二分之一
print(
    "Exponent on log-volatility: "
    f"median {panel['H log-volatility'].median():.3f}, "
    f"{(panel['H log-volatility'] > 0.5).sum()} of {len(panel)} symbols above one half"
)
# 显示文字：中位数最大的 HAR 系数：
print(
    "HAR coefficient with the largest median: "
    + max(HORIZONS, key=lambda name: panel[name].median())
)

# %% [markdown]
# 底部两图回答了运行整个面板想解决的问题。收益率指数集中于二分之一附近，证券分布在其两侧，符合流动性市场的预期。每只证券的对数波动率指数都远低于二分之一，两类分布完全不重叠。这让粗糙波动率现象在约一百只资产上得到重现。
#
# 在把指数当作固定水平之前，将这里的收益率结果与前两节的滚动估计比较。这里对每只证券的全部历史只估一次；前面每次只取 252 个交易日，两者中位数不同。指数是通过若干平均点拟合的斜率，会随计算时所用窗口尺度的范围而变。两者回答的是略有区别的问题，一致的是方向：收益率接近二分之一，波动率明显偏离。
#
# HAR 系数在证券间的差异大于任何一种指数。因此适合为各证券分别携带系数，不宜只估一套通用参数。

# %% [markdown]
# <a id="the-features-this-notebook-produces"></a>
#
# ## 本笔记本生成的特征
#
# | 列 | 含义 | 是否只用当时及此前信息 |
# |---|---|---|
# | `daily`、`weekly`、`monthly` | 三个期限上的滞后区间波动率均值 | 是 |
# | HAR 系数 | 各期限的权重，在移动窗口中重新拟合 | 是，只在过去窗口拟合 |
# | 期限结构比值 | 短期限波动率除以长期限波动率 | 是 |
# | 收益率指数 | 移动窗口内价格偏趋势还是偏回归 | 是 |
# | 对数波动率指数 | 波动率路径的粗糙程度 | 是 |
#
# 分钟线计算的已实现波动率未列入，因为相应日内数据只覆盖两只证券、两年时间。第 1 部分的目的在于辨明哪些日频估计可以作它的代理。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **有直接测量值时，用它核验估计量。** 如果价格在交易时段内波动后回到原位，收盘到收盘收益率的平方捕捉不到这段往返波动，基于价格区间的估计量却能捕捉到。将各估计量与用分钟线测得的波动率比较，可以看出各自偏差的大小和方向。
# 2. **HAR 的优势正在于它是线性回归。** 三个滞后均值跟踪已实现波动率的效果与拟合后的 GARCH 大致相当，而且 HAR 的每个系数都能直接解读为对应期限的权重。
# 3. **回归变量的窗口重叠是考虑调大标准误的理由，但不能据此断定残差相关。** 即使回归变量采用滚动均值，只要模型设定正确，新息仍可能相互独立。要衡量放宽某一假设的影响，就只改变这一项设定。对同一个 Newey-West 估计量，分别将滞后窗口设为零和模型中的最长期限，两次估计就只有窗口不同。比较两个不同的协方差估计量无法做到这一点。
# 4. **两个模型预测的目标若采用不同度量口径，就不能按误差给模型排名。** 将各模型的预测均值与目标均值并列报告，并查看不受这种水平差异影响的相关系数。
# 5. **粗糙度揭示了市场的一项性质，但作为特征的区分力很弱。** 面板中每只证券的对数波动率指数都远低于二分之一。这既说明标准模型对粗糙度的假设有误，也解释了为什么把该指数列为特征起不到区分作用。收益率指数则会上下穿越二分之一，值得保留为特征。
#
# **已知局限。** 第 1 部分仅对一只证券在两年内的不同估计量进行了比较。证券和时段的选择都取决于日内数据的可得性，并未按代表性选取。HAR 与 GARCH 的比较只用了一个日期来划分训练集和测试集。每个 Hurst 指数都是从少数几个取过平均的点拟合出的斜率，估计值会随所选窗口长度的范围而变化，因此不同方法之间相差几个百分之一并无信息价值。面板中各 ETF 的持仓高度重叠，一百行数据所代表的独立观测远少于一百个。
#
# **上一篇**：`08_garch_volatility` 介绍单一期限的波动率模型。
# **下一篇**：`10_uncertainty_features` 将模型估计值所带的不确定性用作特征，替代估计值本身。
