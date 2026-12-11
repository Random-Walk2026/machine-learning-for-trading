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
# <a id="nasdaq-100-microstructure-feature-engineering"></a>
#
# # NASDAQ-100 微观结构：特征工程
#
# AlgoSeek 的分钟 K 线记录了日 K 线无法呈现的信息：每分钟结束时的订单簿状态，以及当时的主动成交打在订单簿的哪一侧。本笔记本将这两类信息转化为特征矩阵，刻画获取流动性的成本、订单流偏向哪一侧、订单流推动价格变动多少，以及该 K 线在交易时段中所处的位置。笔记本还列明了每个特征族的窗口和延迟，并验证其中没有任何特征读取时间戳等于或晚于决策时点的报价。
#
# 本案例与日频案例的区别在于各项统计量的计算窗口。每个回看窗口都以**股票与交易时段的组合**为界，绝不只按股票划分，因此没有统计量跨越隔夜跳空。每个横截面统计量都只使用**该分钟内**有报价的股票，这正是实际决策所面对的横截面。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 从原始微观结构数据字段构建报价、订单流、价格冲击和交易时段状态特征，并指出哪些是信号，哪些描述解读信号时所处的状态
# - 将每个回看窗口限定在同一交易时段内，使窗口不会跨夜
# - 依据交易所的**预定**收盘时间衡量交易时段的进度，而不用事后才知道的实际 K 线数
# - 对延迟发布的输入设置滞后，不假设一分钟 K 线的粒度足以吸收这段延迟
# - 验证去掉较晚日期的数据后，此前的每个特征值都保持不变，以此区分回看统计量与在全样本上拟合的统计量
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 对应章节、前置条件与产物
#
# 第 8 章，第 8.1-8.6 节。本笔记本通过 `load_nasdaq100_bars()` 读取 AlgoSeek 的 NASDAQ-100 分钟 K 线，其中包含完整的 NBBO 字段和成交价相对报价的位置字段。数据覆盖范围已由 [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 确认。笔记本还读取 `config/setup.yaml`，其中声明了特征规格、所有窗口、交易日历和留出集边界。输出为 `features/financial.parquet` 及其 `.digest.json` 附属文件。[`05_evaluation`](05_evaluation.ipynb) 读取矩阵中的数值，逐折检验是否有特征具备预测能力。[`04_model_based_features`](04_model_based_features.ipynb) 用同一批分钟 K 线构建第二个矩阵，读取本矩阵仅为确认两者具有相同的 `symbol` 和 `timestamp` 键。这里不筛选具有预测能力的特征，该筛选由 `05_evaluation` 按折执行。

# %%
# 中文说明
# NASDAQ-100 微观结构：特征工程。
"""NASDAQ-100 Microstructure: Feature Engineering."""

import warnings
from datetime import date

import polars as pl
import yaml
from ml4t.diagnostic.splitters.calendar import TradingCalendar
from ml4t.engineer.features.microstructure import amihud_illiquidity

from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.feature_engineering import (
    EPS,
    assert_values_agree,
    assign_families,
    families_from_config,
    family_coverage,
    plot_coverage_through_time,
    plot_cross_sectional_dispersion,
    plot_feature_distributions,
    plot_persistence,
    plot_redundancy_clusters,
    plot_timing_contract,
    register_frame,
    warmup_audit,
)
from data import load_nasdaq100_bars
from utils.paths import display_path, get_case_study_dir

warnings.filterwarnings("ignore")

CASE_STUDY_ID = "nasdaq100_microstructure"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
FEATURES_DIR = CASE_DIR / "features"

# %% [markdown]
# 下面会读取全部三个参数。三者都能通过缩小数据面板来缩短运行时间。`MAX_SYMBOLS` 只保留股票池中由随机种子确定的子集，两个日期则截取历史区间。C 节的每个横截面统计量都在同一分钟内对整个股票池进行排序，因此限制股票数量会改变所计算的统计量本身，而不只是缩小结果规模。这也是 CI 只检查矩阵形状、从不检查具体数值的原因。

# %% tags=["parameters"]
MAX_SYMBOLS = 0
START_DATE = "2020-01-01"
END_DATE = "2021-12-31"

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 特征规格、所有窗口、交易日历和留出集边界都在 `config/setup.yaml` 中声明，并在此绑定。特征规格、预热期断言和时序图必须使用相同的窗口设置。在单元格中重新输入窗口值，就会让同一项设置有两个来源，第一次修改其中一处，两者就会出现偏差。
#
# 下面用完整的语句打印设置，因为只有知道窗口决定什么，单独的窗口值才有意义。这些设置分为三组：决策频率、各回看统计量向前追溯的长度，以及数据处理规则设定的界限。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
FEATURES = setup["features"]
FAMILIES = families_from_config(setup)
W = FEATURES["windows"]
PRIMARY_SIGNAL = FEATURES["carrier"]
PRIMARY_LABEL = setup["labels"]["primary"]
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])
DECISION_MINUTES = int(setup["decision"]["bar_frequency"].removesuffix("_minute"))
CALENDAR = setup["evaluation"]["calendar"]
UNIVERSE = sorted(setup["universe"]["symbols"])

# 面板的键、限定每个回看窗口的实体，以及计算每个横截面统计量所用的分组。
PANEL_KEY = ["symbol", "timestamp"]
ENTITY = ["symbol", "session_date"]
WITHIN_MINUTE = "timestamp"

# %%
# 显示文字：每 `{DECISION_MINUTES}` 分钟按 `{CALENDAR}` 交易日历做一次决策，持久性图按这一决策间隔衡量特征排序的稳定性。这些决策按标签 `{PRIMARY_LABEL}` 评分，其执行约定由 `02_labels` 定义，即在哪根 K 线上建仓、在哪根 K 线上平仓。
print(
    f"A decision is taken every {DECISION_MINUTES} minutes on the {CALENDAR} calendar, and it "
    f"is what the persistence figure measures a feature's ordering against. The label those "
    f"decisions are scored on is {PRIMARY_LABEL}, whose execution convention - which bar the "
    f"position is entered on and which one it is closed on - `02_labels` defines."
)
# 显示文字：回看窗口以分钟 K 线根数计：最短期的聚合使用 `{W['fast']}` 根，一个决策周期使用 `{W['decision']}` 根，已实现波动率和每美元成交额的平均价格冲击使用 `{W['slow']}` 根，价格冲击回归和场外成交占比使用 `{W['hour']}` 根。
print(
    f"Trailing windows, in minute bars: {W['fast']} for the fastest aggregates, "
    f"{W['decision']} for one decision bar, {W['slow']} for realized volatility and for the "
    f"average of price impact per dollar traded, {W['hour']} for the impact regression and "
    f"the off-exchange share."
)
# 显示文字：`{W['hour']}` 根 K 线的窗口最长，因此它决定了每个交易时段的第一行数据进入矩阵前所需的预热期。
print(
    f"The {W['hour']}-bar window is the longest, so it sets the warmup every session pays "
    f"before its first row can enter the matrix."
)
# 显示文字：波动率还采用指数加权平均的形式，半衰期为 `{W['ewma_half_life']}` 根 K 线，使长窗口仍能对最近半小时的变化作出反应。
print(
    f"Volatility is also carried as an exponentially weighted average with a half-life of "
    f"{W['ewma_half_life']} bars, which keeps a long window responsive to the last half hour."
)
# 显示文字：数据处理规则：一旦全美最优买卖报价连续超过 `{W['stale_cap']}` 根 K 线没有更新，就将 K 线结束时的买价、卖价及两侧挂单量置空。交易时钟标志分别标记预定交易时段最初和最后的 `{W['edge_block']}` 根 K 线。
print(
    f"Data policy: the closing bid and ask, and the size on each, are nulled once the national "
    f"best bid and offer has failed to update for more than {W['stale_cap']} consecutive bars. "
    f"The session-clock flags mark the first and last {W['edge_block']} bars of the scheduled "
    f"session."
)
# 显示文字：共声明了 `{len(FAMILIES)}` 个特征族。研究假设提出的指标是 `{PRIMARY_SIGNAL}`，F2、F3 和 F6 节将使用该指标。
print(
    f"{len(FAMILIES)} feature families are declared; the quantity the thesis puts forward is "
    f"{PRIMARY_SIGNAL}, and Sections F2, F3 and F6 read it."
)
# 显示文字：留出集始于 `{HOLDOUT_START}`。矩阵也覆盖留出集，因为读取此文件的后续阶段同样需要这段时期的特征。但此前任何一行的值都不得依赖留出集中的值。D 节只用此前的数据行重建矩阵，检查这些行是否全部保持不变。
print(
    f"The holdout begins {HOLDOUT_START}. The matrix is built across it, because the stages "
    f"that read this file need features there too, but no value on an earlier row is allowed "
    f"to depend on one inside it - Section D rebuilds the matrix from the earlier rows alone "
    f"and checks that every one of them is unchanged."
)

# %% [markdown]
# <a id="a-what-the-thesis-says-should-carry-information"></a>
#
# ## A. 按研究假设，哪些量应当含有信息
#
# 这一短期假设关注买卖压力，而非价值：在接下来的十五分钟内，NASDAQ-100 成分股的价格会沿着过去几分钟主动成交量推动的方向漂移。漂移幅度很小，利用它交易后能否留下收益，取决于交易成本。由此引出三点。
#
# **研究假设提出的指标**是一个决策周期内的订单流不平衡度：跨越价差主动买入的成交量减去跨越价差主动卖出的成交量，再除以该根决策 K 线的总成交量。除以成交量消除了规模影响，使超大盘股和中盘股可以一起排序。同一不平衡指标使用四种窗口长度，因为主动订单流会持续涌入多久是个实证问题，不能在建模时预先假定。该指标的单根 K 线形式也是 `12_causal_dml` 估计其效应的处理变量。
#
# **条件变量**描述解读不平衡度时所处的环境：往返交易成本、订单簿深度、给定数量的订单流能推动价格变动多少、时段内有多大比例的成交发生在交易所之外，以及该根 K 线位于交易时段的什么位置。我们并不预期这些变量能单独对股票排序。下方的 `role` 列记录了这一角色定位，任何断言都无法仅从数值推断出它。
#
# **各统计量的计算窗口**取决于计算方向：所有回看统计量都限于同一只股票的同一交易时段，所有横截面统计量都限于同一分钟。一美分的价差对于股价一百美元的股票算宽，对于股价五百美元的股票则算窄。因此，每项指标都同时保留原始值和该分钟内的 z 分数。下表将两者列在同一行，因为它们是同一假设在两种尺度上的表示。
#
# 下表是**特征登记表**。每个特征族占一行，列明其输入、回看长度、延迟，以及可能失效的情形。该表在 `config/setup.yaml` 中声明，而不在这里另写一份，以便预热期断言、时序图和后续阶段读取相同的数值。各行按**可观测性**而非经济含义划分：从报价数据读取的三个特征族没有滞后，从逐笔成交记录构建的三个特征族滞后一根 K 线，原因见 B 节。这也解释了为什么波动率与价格冲击虽然描述同一现象，却分列两行：基于报价的方差在对应 K 线结束时就已可知，基于美元成交额的统计量则不然，而一行不能对应两种滞后。

# %%
register_frame(FAMILIES).select(
    ["family", "role", "inputs", "lookback (bars)", "lag (bars)", "frame"]
)

# %% [markdown]
# <a id="b-inputs-and-their-observability"></a>
#
# ## B. 输入及其可观测性
#
# 每一行对应一只股票在一个交易时段内的一分钟。AlgoSeek 原始数据的字段很多：每根 K 线都记录了订单簿买卖两侧的开盘、最高、最低和收盘报价、相对于这些报价的成交情况，以及各自发生的时间。本笔记本只读取其中少数字段，分为两组。**报价**列描述全美最优买卖报价，即该时点全美所有交易所中可供买入和卖出的最优价格。**逐笔成交**列描述实际成交，分别按每笔成交价相对于当时报价的位置，以及成交价是向上还是向下变动来分类。下面的单元格打印每组读取的列数。在扫描时就选取所需列，而不是在扫描后再选，才能将全股票池运行的内存占用控制在几 GB 以内。
#
# 仅使用常规交易时段的数据。盘前和盘后订单簿深度很浅，其报价反映的是另一种市场环境。
#
# **有两类输入在其时间戳对应的 K 线结束时尚不可知，两者都在这里处理，不留到下游。**
#
# 报价中的 `nbbo_quote_count == 0` 表示 NBBO 在该根 K 线内从未更新，所列价格沿用的是最近一次更新的报价。单根这样的 K 线无伤大雅，但如果连续出现，就会让过时的价差看起来仍是实时报价，在订单簿已经停止更新时制造出盘口平静的假象。报价连续未更新的 K 线数超过配置上限后，就将每根 K 线**结束时**的买价、卖价和两侧挂单量置空。这是本笔记本后续部分统一沿用的数据处理规则，影响不限于上述四列：中间价由期末买卖报价计算，各期收益率来自中间价的差分，而 E 节只保留收益率有值的行。因此，触及上限的 K 线会整行移出矩阵，不会以部分列有值、部分列为空的形式输出。
#
# FINRA/TRF 成交记录的报告延迟最长可达十秒。因此，某笔交易如果在一根 K 线的最后几秒执行，可能被归入该根 K 线，但在这根 K 线结束时尚未公布。
#
# 需要特别留意的是，这一延迟不仅影响场外成交占比。按成交位置和价格变动方向划分的组别都包含 TRF 成交，因此从逐笔成交记录构建的**每个**特征，包括订单流占比、美元成交额、Amihud 指标和成交价格区间，都含有同样尚未公布的成交。数据契约并未说明供应商是按执行时间还是按成交记录进入行情带的时间为 TRF 成交打上时间戳，因此这里采用保守的解释。
#
# 这些特征仍先在各自描述的那根 K 线上**计算**，然后才按登记表中相应行声明的滞后期移位。顺序很重要：Amihud 指标和 Kyle 的 λ 都将收益率与推动价格变动的订单流联系起来。如果用滞后的成交记录搭配未滞后的报价收益率来构建指标，就会把当前 K 线的价格变动与上一根 K 线的订单流配对，因而测不出要衡量的关系。先用同一根 K 线的数据计算，再延迟发布结果。

# %%
OPEN_HOUR, OPEN_MINUTE, CLOSE_HOUR = 9, 30, 16
_hour, _minute = pl.col("timestamp").dt.hour(), pl.col("timestamp").dt.minute()
REGULAR_HOURS = ((_hour > OPEN_HOUR) | ((_hour == OPEN_HOUR) & (_minute >= OPEN_MINUTE))) & (
    _hour < CLOSE_HOUR
)
QUOTE_INPUTS = [
    "close_bid_price",
    "close_ask_price",
    "close_bid_size",
    "close_ask_size",
    "high_ask_price",
    "low_bid_price",
    "nbbo_quote_count",
]
# 六个成交位置组按每笔成交价相对于当时报价的位置划分一根 K 线的成交量。五个价格变动方向组则根据每笔成交相对于前一笔的价格变动方向划分同一批成交量。C.2 节将这两套分组分别与两个成交量列核对。
LOCATION_BUCKETS = [
    "trade_at_bid",
    "trade_at_bid_mid",
    "trade_at_mid",
    "trade_at_mid_ask",
    "trade_at_ask",
    "trade_at_cross",
]
TICK_BUCKETS = [
    "uptick_volume",
    "downtick_volume",
    "repeat_uptick_volume",
    "repeat_downtick_volume",
    "unknown_tick_volume",
]
TAPE_INPUTS = [
    "high_trade_price",
    "low_trade_price",
    "vwap",
    "volume",
    "total_trades",
    "finra_volume",
    "finra_vwap",
    "trade_to_mid_vol_weight_rel",
    *LOCATION_BUCKETS,
    *TICK_BUCKETS,
]
READ = ["timestamp", "symbol", *QUOTE_INPUTS, *TAPE_INPUTS]

_archive = load_nasdaq100_bars(
    start_date=START_DATE,
    end_date=END_DATE,
    include_microstructure=True,
    max_symbols=MAX_SYMBOLS,
    symbols=UNIVERSE,
    lazy=True,
)
ARCHIVE_COLUMNS = _archive.collect_schema().names()
bars = (
    _archive.select(READ)
    .filter(REGULAR_HOURS)
    .with_columns(pl.col("timestamp").dt.date().alias("session_date"))
    .collect()
    .sort([*ENTITY, "timestamp"])
)

LOADER_COLS = {*READ, "session_date"}
# 显示文字：读取了 `{len(READ)}` 列，归档数据共有 `{len(ARCHIVE_COLUMNS)}` 列。其中 `{len(QUOTE_INPUTS)}` 列来自报价数据，`{len(TAPE_INPUTS)}` 列来自逐笔成交记录，另有两列构成面板的键。
print(
    f"{len(READ)} of the archive's {len(ARCHIVE_COLUMNS)} columns are read: "
    f"{len(QUOTE_INPUTS)} from the quote feed, {len(TAPE_INPUTS)} from the trade tape, "
    f"and the two that key the panel."
)
# 显示文字：`{bars.height:,}` 根常规交易时段 K 线，`{bars['symbol'].n_unique()}` 只股票
print(f"{bars.height:,} regular-hours bars, {bars['symbol'].n_unique()} symbols")
# 显示文字：`{bars['session_date'].n_unique():,}` 个交易时段，从 `{bars['timestamp'].min()}` 至 `{bars['timestamp'].max()}`
print(
    f"{bars['session_date'].n_unique():,} sessions, {bars['timestamp'].min()} to {bars['timestamp'].max()}"
)


# %%
QUOTE_COLS = ["close_bid_price", "close_ask_price", "close_bid_size", "close_ask_size"]


def cap_stale_quotes(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 当 NBBO 连续未更新的 K 线数过多时，将买卖两侧的报价数据置空。
    #
    # 连续长度在同一只股票的同一交易时段内向前回看计数，因此判断当前 K 线只依据既往 K 线，不使用后续 K 线。
    """Null the quote sides once the NBBO has failed to update for too many bars.

    The run length is a trailing count within the symbol-session, so a bar is judged on
    the bars before it and never on the bars after it.
    """
    cap = W["stale_cap"]
    run = (pl.col("nbbo_quote_count") == 0).cast(pl.Int32).rolling_sum(cap + 1).over(ENTITY)
    return df.with_columns(run.alias("_stale_run")).with_columns(
        pl.when(pl.col("_stale_run") > cap).then(None).otherwise(pl.col(c)).alias(c)
        for c in QUOTE_COLS
    )


# %%
_capped = cap_stale_quotes(bars)["_stale_run"]
# 显示文字：报价陈旧上限：有 `{(_capped > W['stale_cap']).sum():,}` 根 K 线（`{(_capped > W['stale_cap']).mean():.3%}`）的报价连续超过 `{W['stale_cap']}` 根 K 线未更新
print(
    f"Staleness cap: {(_capped > W['stale_cap']).sum():,} bars "
    f"({(_capped > W['stale_cap']).mean():.3%}) ran more than {W['stale_cap']} stale quotes"
)

# %% [markdown]
# 交易时段长度取自交易所日历，而不从 K 线推算。在完整交易时段，两种方法结果一致，但在提前收盘日并不一致：供应商每天都会把数据补齐为 390 根 K 线，因此半日交易时段的实际记录数也是 390，而交易所在 210 根 K 线后就已收盘。交易者在开盘时也只有依据交易日程才能得知这一长度，D.1 节的论述正是以此为依据。
#
# 哪些 K 线真正存在由交易日程决定，因此在构建任何特征前就要按日程筛选。交易所收盘后供应商输出的 K 线并不代表交投清淡：其报价沿用的是收盘前的数据，当时已不可能建仓。这里直接删除这些 K 线，不加标记保留，因为用它们计算的特征对应的时点根本没有交易决策。
#
# 这些 K 线连续出现在三个交易时段的尾部，并非时段内部的缺口，因此删除它们只会缩短这些时段，不会造成断档。每个回看窗口仍然读取连续的分钟数据，`04_model_based_features` 读取的也是同样完整连贯的序列。

# %%
_schedule = TradingCalendar(CALENDAR).calendar.schedule(start_date=START_DATE, end_date=END_DATE)
sessions = pl.DataFrame(
    {
        "session_date": [d.date() for d in _schedule.index],
        "session_bars": (
            (_schedule["market_close"] - _schedule["market_open"]).dt.total_seconds() // 60
        ).astype("int32"),
    }
)
SHORT = sessions.filter(pl.col("session_bars") < sessions["session_bars"].max())
# 下面使用内连接。如果某个交易时段出现在面板中却不在交易日历上，它就会被无提示地删除，并被计为填充数据。因此要显式检查面板中的每个时段都在日历上。
_unscheduled = set(bars["session_date"].unique()) - set(sessions["session_date"])
assert not _unscheduled, f"{len(_unscheduled)} session dates are not on the {CALENDAR} calendar"
# 显示文字：共 `{sessions.height}` 个预定交易时段，其中 `{SHORT.height}` 个提前收盘
print(f"{sessions.height} scheduled sessions, {SHORT.height} of them early closes")
# 显示文字：预定时段长度（以 K 线根数计）：`{sorted(sessions['session_bars'].unique().to_list())}`
print(f"scheduled lengths in bars: {sorted(sessions['session_bars'].unique().to_list())}")
_early = ", ".join(str(d) for d in SHORT["session_date"].to_list())
# 显示文字：提前收盘日期：`{_early or 'none in this window'}`
print(f"early closes: {_early or 'none in this window'}")
# 显示文字：面板中的 `{bars['session_date'].n_unique()}` 个交易时段均在交易日历上
print(f"every one of the panel's {bars['session_date'].n_unique()} sessions is on the calendar")

# %%
_minute_of_day = (
    pl.col("timestamp").dt.hour().cast(pl.Int32) * 60
    + pl.col("timestamp").dt.minute().cast(pl.Int32)
    - (OPEN_HOUR * 60 + OPEN_MINUTE)
)
_padded = bars.height
bars = (
    bars.join(sessions, on="session_date", how="inner")
    .filter(_minute_of_day < pl.col("session_bars"))
    .drop("session_bars")
    .sort([*ENTITY, "timestamp"])
)
# 显示文字：已删除 `{_padded - bars.height:,}` 根超出预定收盘时间的 K 线，涉及 `{SHORT.height}` 个提前收盘日
print(
    f"{_padded - bars.height:,} bars dropped past the scheduled close on {SHORT.height} early closes"
)
# 显示文字：预定交易时间内共有 `{bars.height:,}` 根 K 线
print(f"{bars.height:,} bars inside scheduled hours")

# %% [markdown]
# <a id="c-feature-construction"></a>
#
# ## C. 特征构建
#
# <a id="c1-quote-liquidity-and-the-microprice"></a>
#
# ### C.1 报价流动性与微观价格
#
# 每根 K 线结束时的 NBBO 中间价代表公允价值，相邻中间价用于计算收益率。买卖价差相对于中间价的比值，是信号必须覆盖的往返交易成本。按盘口深度加权的价格称为微观价格，它偏向挂单较薄的一侧。真正含有信息的是微观价格相对于中间价的**偏离**，而非微观价格本身（Stoikov, 2018）：微观价格是一个价格水平，会随股价变动，偏离则反映买卖压力，不会随股价同步变动。
#
# 这里所有比值的分母都以同一个很小的常数为下限。这样，即使某根 K 线的订单簿两侧都为空，得到的也是有界数值，不会出现支配下游所有统计量的无穷大。


# %%
def quote_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 从每根 K 线结束时的 NBBO 读取交易成本、盘口深度和买卖压力。
    """Cost, depth and pressure, read off the closing NBBO of each bar."""
    bid, ask = pl.col("close_bid_price"), pl.col("close_ask_price")
    bid_size, ask_size = pl.col("close_bid_size"), pl.col("close_ask_size")
    mid = (bid + ask) / 2
    depth = (bid_size + ask_size).clip(lower_bound=EPS)
    micro = (ask * bid_size + bid * ask_size) / depth
    return df.with_columns(
        mid.alias("mid_close"),
        ((ask - bid) / mid.clip(lower_bound=EPS)).alias("rel_spread_close"),
        (micro - mid).alias("microprice_dev"),
        ((bid_size - ask_size) / depth).alias("depth_imb"),
        pl.col("nbbo_quote_count").cast(pl.Float64).alias("quote_rate"),
    )


# %% [markdown]
# <a id="c2-order-flow"></a>
#
# ### C.2 订单流
#
# AlgoSeek 按成交价相对于当时报价的位置拆分每根 K 线的成交量，因此无需使用价格变动方向规则即可计算有符号成交量。在中间价或更高价位主动成交的量归为买方发起，在中间价或更低价位主动成交的量归为卖方发起。两者之差是主动净需求，再除以同一统计范围内的成交量，就得到可用于全股票池排序的占比。逐笔价格变动不平衡度衡量的也是买卖双方哪一方占优，但依据的是连续成交价的变动方向，而非成交价相对于报价的位置。
#
# **结果是否真正代表占比，完全取决于选用哪种成交量作分母。** 按成交位置和价格变动方向划分的组别都涵盖该根 K 线内的每笔交易，包括报送 FINRA 交易报告设施而非交易所的交易，而 `volume` 只统计交易所成交。因此，用 `volume` 作分母就相当于用总体除以其中一部分，结果可能超出 $[-1, 1]$，无法维持占比应有的尺度。`total_trades` 同样按全部成交计数：一根 K 线即使没有交易所成交量，只要有一笔场外成交，仍会报告一笔交易。
#
# 下面的单元格将各组的合计值与两个候选分母逐一核对，让分母的选择有据可查。它报告每套分组的合计值比单计交易所成交量多出多少，以及与场内外成交量之和吻合到什么程度。

# %%
_location = sum(pl.col(c) for c in LOCATION_BUCKETS)
_tick = sum(pl.col(c) for c in TICK_BUCKETS)
_both_venues = pl.col("volume") + pl.col("finra_volume")
_reconciliation = bars.select(
    (_location - pl.col("volume")).max().alias("location_over_exchange"),
    (_tick - pl.col("volume")).max().alias("tick_over_exchange"),
    (_location - _both_venues).abs().max().alias("location_vs_both"),
    ((_location - _both_venues) != 0).sum().alias("location_disagreeing"),
    (_tick - _both_venues).abs().max().alias("tick_vs_both"),
)
_r = _reconciliation.row(0, named=True)
# 显示文字：与单计交易所成交量相比，按成交位置分组的合计值最多多出 `{_r['location_over_exchange']:,}` 股，按价格变动方向分组的合计值最多多出 `{_r['tick_over_exchange']:,}` 股。
print(
    f"Against the exchange prints alone, the buckets over-count by up to "
    f"{_r['location_over_exchange']:,} shares by location and "
    f"{_r['tick_over_exchange']:,} by tick direction."
)
# 显示文字：与场内外成交量之和相比，按价格变动方向分组的合计值最多相差 `{_r['tick_vs_both']:,}` 股。在 `{bars.height:,}` 根 K 线中，按成交位置分组的合计值有 `{_r['location_disagreeing']:,}` 根与之不符，最大差额为 `{_r['location_vs_both']:,}` 股。
print(
    f"Against both venues added together, the tick buckets differ by at most "
    f"{_r['tick_vs_both']:,} shares. Of {bars.height:,} bars the location buckets disagree "
    f"on {_r['location_disagreeing']:,}, and the largest gap in shares is "
    f"{_r['location_vs_both']:,}."
)

# %% [markdown]
# 因此，这个特征族的每个占比都*以场内外总成交量为分母*，即交易所成交量加上在交易所之外报告的成交量，与各组本身的统计口径一致。

# %% [markdown]
# `DOLLAR_VOLUME` 是上述成交量对应的美元成交额，涵盖场内和场外。各自的 VWAP 当且仅当该场所没有成交时为空，此时将相应的价量乘积取为零。只有当两个场所均无成交时，该根 K 线的成交额才置空。唯有在这种情况下，“美元成交额”没有取值，而非数值很小。

# %%
TRADED_VOLUME = (pl.col("volume") + pl.col("finra_volume")).clip(lower_bound=1)
DOLLAR_VOLUME = (
    pl.when((pl.col("volume") + pl.col("finra_volume")) > 0)
    .then(
        pl.col("vwap").fill_null(0.0) * pl.col("volume")
        + pl.col("finra_vwap").fill_null(0.0) * pl.col("finra_volume")
    )
    .otherwise(None)
)


def order_flow_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 用主动买卖成交量之差占该根 K 线总成交量的比例，表示哪一侧支付了价差。
    """Which side paid the spread, as a share of everything the bar traded."""
    signed = (pl.col("trade_at_ask") + pl.col("trade_at_mid_ask")) - (
        pl.col("trade_at_bid") + pl.col("trade_at_bid_mid")
    )
    ticked = (pl.col("uptick_volume") + pl.col("repeat_uptick_volume")) - (
        pl.col("downtick_volume") + pl.col("repeat_downtick_volume")
    )
    return df.with_columns(
        signed.alias("signed_vol"),
        ticked.alias("tick_imb_vol"),
        (signed / TRADED_VOLUME).alias("signed_vol_share"),
        (ticked / TRADED_VOLUME).alias("tick_imb_share"),
        pl.col("trade_to_mid_vol_weight_rel").alias("trade_to_mid_rel"),
        (pl.col("total_trades") / TRADED_VOLUME * 1000).alias("trades_per_1k_shares"),
        (pl.col("trade_at_cross") / TRADED_VOLUME).alias("cross_locked_share"),
    )


# %% [markdown]
# <a id="c3-volatility-range-and-price-impact"></a>
#
# ### C.3 波动率、价格区间与价格冲击
#
# 收益率按报价中间价的变化计算，而不按成交价计算。随着买方和卖方相继入场，成交价会在买价和卖价之间交替，按这样的成交价计算收益率会混入不含信息的买卖价反弹（Hasbrouck, 2007）。三个期限的已实现波动率和对同一序列计算的指数加权移动平均（EWMA），共同刻画解读信号时所面对的不确定性。
#
# 两种价格冲击指标用不同数据回答同一个问题。**Amihud 非流动性指标**（Amihud, 2002）是每美元成交额对应的绝对收益率在回看窗口内的*平均值*，这里使用库中的估计器计算。正因为取了平均，它描述的是一只股票的市场深度，而非单根 K 线的状况。如果只看单根 K 线的收益率与成交额之比，碰巧交投最清淡的 K 线就会主导结果，数值尺度也不同。若一根 K 线内没有成交，该比值就没有定义，因为无成交时谈不上每美元成交额的价格冲击。估计器会将这根 K 线排除在平均值计算之外，不会将整个窗口置空，因此只有窗口内所有 K 线均无成交时，该特征才为空。**Kyle 的 λ** 在一小时滚动窗口内将收益率对有符号成交量占比作回归。这里直接实现该估计：下面的恒等式只需预热一个窗口，而分两遍计算协方差需要两倍的预热长度。
#
# **美元成交额涵盖场内和场外，原因与订单流占比的分母相同。** `vwap` 和 `volume` 只描述交易所成交。如果仅用这两列，当一根 K 线内的所有成交均报送至 TRF 时，就会显示没有美元成交额，也没有价格冲击。这并不表示该分钟交投清淡，只是因为本笔记本只看了一个场所。这里将两个场所的美元成交额相加，并向 Amihud 估计器传入场内外合并的成交量加权平均价，这样每个场所的成交股数都按其实际成交均价计价。


# %%
def volatility_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 在以交易时段为界的窗口内衡量不确定性与价格冲击。
    """Uncertainty and price impact, over windows bounded by the session."""
    ret = pl.col("mid_close").log().diff().over(ENTITY)
    df = df.with_columns(ret.alias("r1m"))
    return df.with_columns(
        *[
            pl.col("r1m").rolling_std(w).over(ENTITY).alias(f"rv_{w}m")
            for w in (W["fast"], W["decision"], W["slow"])
        ],
        pl.col("r1m")
        .pow(2)
        .ewm_mean(half_life=W["ewma_half_life"])
        .over(ENTITY)
        .sqrt()
        .alias(f"rv_ewma_{W['ewma_half_life']}m"),
        (pl.col("high_trade_price").log() - pl.col("low_trade_price").log()).alias("trade_range"),
        (pl.col("high_ask_price").log() - pl.col("low_bid_price").log()).alias("quote_range"),
        DOLLAR_VOLUME.alias("dollar_vol"),
        amihud_illiquidity(
            returns=pl.col("r1m"),
            volume=TRADED_VOLUME,
            price=DOLLAR_VOLUME / TRADED_VOLUME,
            period=W["slow"],
        )
        .over(ENTITY)
        .alias("illiq"),
    )


# %%
def kyle_lambda(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 在一小时滚动窗口内衡量每单位有符号订单流的价格冲击（Kyle, 1985）。
    #
    # 利用单遍计算的恒等式 cov(r, s) = E[rs] - E[r]E[s] 和
    # var(s) = E[s^2] - E[s]^2，因此预热期恰好等于窗口长度，而不是其两倍。
    """Price impact per unit of signed order flow, over a rolling hour (Kyle, 1985).

    Built from the single-pass identities cov(r, s) = E[rs] - E[r]E[s] and
    var(s) = E[s^2] - E[s]^2, so the warmup is exactly the window rather than twice it.
    """
    window = W["hour"]
    r, s = pl.col("r1m"), pl.col("signed_vol_share")
    return (
        df.with_columns(
            r.rolling_mean(window).over(ENTITY).alias("_r"),
            s.rolling_mean(window).over(ENTITY).alias("_s"),
            (r * s).rolling_mean(window).over(ENTITY).alias("_rs"),
            s.pow(2).rolling_mean(window).over(ENTITY).alias("_ss"),
        )
        .with_columns(
            (
                (pl.col("_rs") - pl.col("_r") * pl.col("_s"))
                / (pl.col("_ss") - pl.col("_s").pow(2)).clip(lower_bound=EPS)
            ).alias("kyle_lambda")
        )
        .drop("_r", "_s", "_rs", "_ss")
    )


# %% [markdown]
# <a id="c4-hidden-liquidity-and-the-session-clock"></a>
#
# ### C.4 隐性流动性与交易时钟
#
# FINRA 占比是一根 K 线内场外成交量占总成交量的比例。和其他指标一样，先在其对应的 K 线上计算，再由 `publish_with_lag` 将它与另外两个源自成交记录的特征族一起移位。
#
# 交易时钟以交易时段的比例表示一根 K 线在日内所处的位置。这个比例的分子和分母来自时钟和交易所公布的日程，因此两者在开盘前就可以确定。一个直观的替代办法是除以该交易时段实际出现的 K 线数，但这会悄然出错：该计数汇总了这只股票在整个交易时段内的数据，只有时段结束后才可知，因此据此构建的特征在决策时还不存在。时段标志分别标记预定交易时段起止两端配置的窗口，因此供应商在提前收盘后输出的 K 线不属于任何一个窗口。


# %%
def regime_and_clock_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 缓慢变化的场外市场状态，以及 K 线在预定交易时段中所处的位置。
    """The slow off-exchange regime, and where in the scheduled session a bar sits."""
    finra = pl.col("finra_volume") / TRADED_VOLUME
    # `dt.hour()` 和 `dt.minute()` 都是 Int8 类型，Int8 运算溢出时会回绕，不会抛出异常：
    # 9 * 60 的结果是 28，而非 540。乘法前先将两者转换为更宽的整数类型。
    hour = pl.col("timestamp").dt.hour().cast(pl.Int32)
    minute = pl.col("timestamp").dt.minute().cast(pl.Int32)
    bar = hour * 60 + minute - (OPEN_HOUR * 60 + OPEN_MINUTE)
    length = pl.col("session_bars")
    edge = W["edge_block"]
    return df.with_columns(
        finra.rolling_mean(W["hour"]).over(ENTITY).alias("finra_share_60m"),
        bar.alias("bar_of_day"),
        (bar / length).clip(0.0, 1.0).alias("time_since_open"),
        (1.0 - bar / length).clip(0.0, 1.0).alias("time_to_close"),
        (bar < edge).cast(pl.Float64).alias("is_first_30m"),
        ((bar >= length - edge) & (bar < length)).cast(pl.Float64).alias("is_last_30m"),
    )


# %% [markdown]
# <a id="c5-multi-resolution-aggregates-and-the-cross-section"></a>
#
# ### C.5 多时间尺度聚合与横截面
#
# 微观结构信号的衰减速度各不相同：订单流不平衡会在几分钟内回归，而价差偏离会持续更久。因此，快速变化的特征族同时采用短期窗口、决策窗口和一小时窗口，由模型学习哪个期限含有信息。聚合时先分别求和再取比值，而不对各根 K 线的比值取平均。对于五根 K 线，要回答的是主动成交量占*这五分钟总成交量*的比例。只有五根 K 线成交量相等时，五个单根占比的平均值才给出同一答案。
#
# 横截面 z 分数在**同一分钟内**对有报价的股票计算。这正是决策所面对的横截面，也是唯一能在不跨时点的情况下消除全市场共同变动的分组方式。z 分数是同一假设的另一种表示，没有引入新假设，因此登记表将原始值与其 z 分数列在同一行。

# %% [markdown]
# 下面每一项都列出一个源列、用于命名其聚合结果的词干，以及聚合窗口。`SHARES` 将窗口内的总和除以同一窗口的成交量。`MEANS` 则对本身已是比率的量取平均。

# %%
SHARES = {
    "signed_vol": ("signed_vol_share", (W["fast"], W["decision"], W["hour"])),
    "tick_imb_vol": ("tick_imb_share", (W["fast"], W["decision"])),
}
MEANS = {
    "rel_spread_close": ("rel_spread", (W["fast"], W["decision"], W["hour"])),
    "trade_to_mid_rel": ("trade_to_mid", (W["fast"],)),
    "microprice_dev": ("microprice_dev", (W["fast"], W["decision"])),
}


def multi_resolution(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 分别在短窗口、决策窗口和一小时窗口上重新计算快速变化的特征族。
    """The fast families again, over the fast, decision and hourly windows."""
    return df.with_columns(
        [
            (
                pl.col(source).rolling_sum(w).over(ENTITY)
                / TRADED_VOLUME.rolling_sum(w).over(ENTITY)
            ).alias(f"{stem}_{w}m")
            for source, (stem, windows) in SHARES.items()
            for w in windows
        ]
        + [
            pl.col(source).rolling_mean(w).over(ENTITY).alias(f"{stem}_{w}m")
            for source, (stem, windows) in MEANS.items()
            for w in windows
        ]
    )


# %% [markdown]
# 计算 z 分数时只按分钟分组。哪些列需要计算 z 分数由特征登记表决定，无须在此重新列举。每个特征族的原始值都参与横截面排序，交易时钟除外。按其定义，同一分钟所有股票的时钟值都相同，计算 z 分数时整列的分子和分母都会是零。
#
# 下面列出的是构造各特征族所用的中间变量，任何模型都不能读取。如果把同期价格或未经归一化的成交量与从同一中间价序列推导出的标签一起交给模型，就等于让模型看到了自己的答案。

# %%
INTERMEDIATE = {
    "mid_close",
    "signed_vol",
    "tick_imb_vol",
    "bar_of_day",
    "session_bars",
    "_stale_run",
}
RANKED_FAMILIES = [f.name for f in FAMILIES if f.name != "session_clock"]
LAGGED_FAMILIES = {f.name for f in FAMILIES if f.lag > 0}


def publish_with_lag(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 按特征登记表中各族声明的滞后期数，将该族的原始值后移。
    #
    # 每个特征都在它所描述的那根 K 线上计算，因此价格冲击估计量将收益率与推动本期价格变动的订单流联系起来，而不会与上一根 K 线的订单流配对。先算出特征值，再将它后移，这就是“延迟发布”的含义：该值描述的是第 t 根 K 线，到 t + lag 时才能读取。
    #
    # 对于单个实体上的回溯窗口，后移已算出的特征与后移其输入等效。对于读取两个数据源的计算，两种做法并不等效。这正是需要这个函数的原因。
    """Shift each family's levels by the lag its register row declares.

    Every feature is computed on the bar it describes, so a price-impact estimator
    relates a return to the flow that moved it rather than to the previous bar's flow.
    The shift is applied afterwards, to the finished quantity, which is what "published
    late" means: the value is about bar t and it is not readable until t + lag.

    Shifting the finished feature and shifting its inputs are the same thing for a
    trailing window over one entity, and they are not the same thing for anything that
    reads two sources. That is the whole of this function's reason to exist.
    """
    levels = [c for c in df.columns if c not in LOADER_COLS and c not in INTERMEDIATE]
    claimed = assign_families(levels, FAMILIES)
    lag = {f.name: f.lag for f in FAMILIES}
    return df.with_columns(
        pl.col(c).shift(lag[family]).over(ENTITY)
        for c, family in claimed.items()
        if family in LAGGED_FAMILIES
    )


def cross_sectional(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 对每个特征原始值，在其所属分钟内以所有有报价的股票为横截面计算 z 分数。
    """The z-score of each level within its own minute, across the quoted universe."""
    levels = [c for c in df.columns if c not in LOADER_COLS and c not in INTERMEDIATE]
    claimed = assign_families(levels, FAMILIES)
    columns = sorted(c for c, family in claimed.items() if family in RANKED_FAMILIES)
    return df.with_columns(
        (
            (pl.col(c) - pl.col(c).mean().over(WITHIN_MINUTE))
            / pl.col(c).std().over(WITHIN_MINUTE).clip(lower_bound=EPS)
        ).alias(f"{c}_xs")
        for c in columns
    )


# %% [markdown]
# 六个小节的计算合并成一个函数，因此 D.3 节可以在较短的面板上重新运行整个构造过程，再比较结果。构造交易时钟特征族之前，先关联交易时段的计划时长，因为该族描述的是交易所当天的交易时段，不能用面板行数来衡量。


# %%
def build_features(bars: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 在按股票、交易时段和时间排序的面板上，依赖项优先，依次构造各特征族。
    """Every family, in dependency order, on a panel sorted by symbol-session and time."""
    return (
        bars.join(sessions, on="session_date", how="left")
        .pipe(cap_stale_quotes)
        .pipe(quote_features)
        .pipe(order_flow_features)
        .pipe(volatility_features)
        .pipe(kyle_lambda)
        .pipe(regime_and_clock_features)
        .pipe(multi_resolution)
        .pipe(publish_with_lag)
        .pipe(cross_sectional)
        .drop("_stale_run")
    )


# %%
built = build_features(bars)
feature_cols = sorted(c for c in built.columns if c not in LOADER_COLS and c not in INTERMEDIATE)
assignment = assign_families(feature_cols, FAMILIES)
# 显示文字：`{built.height:,}` 行，含 `{len(feature_cols)}` 个特征，分属 `{len(FAMILIES)}` 个特征族
print(f"{built.height:,} rows carrying {len(feature_cols)} features in {len(FAMILIES)} families")

# %% [markdown]
# 四种窗口长度都必须满足同一条件：成交量的一部分不能超过总成交量。先前使用的分母未能通过这项断言。直接检查断言，比绘制那张最终揭示问题的图成本更低。

# %%
SHARE_COLUMNS = [
    c
    for c in feature_cols
    if c.startswith(("signed_vol_share", "tick_imb_share")) and not c.endswith("_xs")
]
_worst = built.select(pl.max_horizontal([pl.col(c).abs().max() for c in SHARE_COLUMNS])).item()
assert _worst <= 1.0, f"an order-flow share reached {_worst:.1f}, so its denominator is a part"
# 显示文字：`{len(SHARE_COLUMNS)}` 个订单流占比，最大绝对值为 `{_worst:.4f}`
print(f"{len(SHARE_COLUMNS)} order-flow shares, largest magnitude {_worst:.4f}")

# %% [markdown]
# <a id="d-the-timing-contract"></a>
#
# ## D. 时序约定
#
# <a id="d1-what-each-construction-reads"></a>
#
# ### D.1 各种构造方法读取哪些数据
#
# 上文用了四类操作。**滚动**窗口用于计算各期限的已实现波动率、各时间尺度的聚合量、Amihud 均值，以及构造 Kyle λ 的四个矩。每个窗口都以当前 K 线为终点，在**同一只股票的同一交易时段内**回看固定数量的 K 线，因此不会跨夜。**移位**出现在两处，用途不同：在特征构造过程中用于对序列求差分，在 `publish_with_lag` 中则把算好的值推迟到实际能读到它的那根 K 线。**同期**关系包括买卖价差、深度失衡、微观价格偏差和报价区间，仅读取当前 K 线自身的报价。**横截面**统计量，即 z 分数，用 `.over("timestamp")` 计算，读取该分钟内所有有报价的股票，不涉及此前或此后的数据。这一步在按发布延迟移位之后执行，因此每分钟的横截面排序只使用当时可读的信息。
#
# **三个特征族延迟发布，三个不延迟，划分依据是特征登记表。** 报价流动性、微观价格和波动率读取报价数据，报价一有变化便会即时传送。订单流、价格冲击和隐性流动性读取逐笔成交记录，其中的场外成交可能尚未公布，因此成交价区间也随之延迟。在两种价格区间中，只有成交价区间无法同期获得。
#
# 交易时钟是第五类操作。它读取交易所公布的日程，开盘前就已可知，计算完全不依赖面板中的任何一行。这五类操作都不涉及拟合：这里没有哪项边界、缩放器或编码器先估计一次参数，再将其应用于每一行。D.2 节检查窗口，D.3 节一次检查全部五类操作。
#
# <a id="d2-warmup"></a>
#
# ### D.2 预热
#
# 回溯窗口必须积累足够多的 K 线才能产生数值。由于计算以单只股票的单个交易时段为单位，每个窗口每天早晨都要重新预热。审计会实际检查预热长度：如果窗口尚不可能填满，某列却已有数值，就说明它读取了并不存在的 K 线，此时检查会报错。凡是输入本身为差分的情况，下面所列的 K 线数都比相应窗口长度多一根，因为每个交易时段的第一根 K 线都没有前一根可供求差。

# %%
warmup_audit(
    built,
    {
        "kyle_lambda": W["hour"] + 1,
        "finra_share_60m": W["hour"] + 1,
        "signed_vol_share_60m": W["hour"],
        "rel_spread_60m": W["hour"],
        "illiq": W["slow"] + 1,
        f"rv_{W['slow']}m": W["slow"] + 1,
        f"rv_{W['decision']}m": W["decision"] + 1,
        "microprice_dev_15m": W["decision"],
        f"rv_{W['fast']}m": W["fast"] + 1,
        "r1m": 2,
    },
    entity=ENTITY,
)

# %% [markdown]
# <a id="d3-withholding-the-holdout-changes-nothing"></a>
#
# ### D.3 排除留出集不改变任何特征值
#
# 回溯统计量、同期统计量和分钟内统计量有一个值得直接检验的共同性质：将面板截断在留出集开始之前，重新计算后，两个面板共有的行应得到相同的值。在整列上拟合的参数没有这个性质，因为截短该列会改变参数，进而改变应用过该参数的每一行。比较两次构建的结果，可以一次检验所有输出列，无须事先有人标出哪些变换涉及拟合。如果一边有值而另一边为空，也算有差异。
#
# 这项检查专门针对横截面 z 分数列。z 分数在每一分钟内计算，因此按日期截断面板时，删去的是完整的分钟，保留下来的每一分钟仍包含原来那些股票。如果误在整个样本上计算 z 分数，这项检查就能发现：截短面板会改变其均值和标准差，进而改变每一行的结果。

# %%
_before = pl.col("timestamp").dt.date() < HOLDOUT_START
_emitted = [*PANEL_KEY, *feature_cols]
pre_holdout = built.filter(_before).select(_emitted)
# 只有确实存在可留出的行，留出检验才有意义。如果面板在留出集边界之前就已结束，两次构建使用的就是同一批行，下面的比较即使通过，也没有真正留出任何数据。
assert pre_holdout.height < built.height, (
    "no row falls on or after the holdout, so this comparison withholds nothing"
)
agreement = assert_values_agree(
    pre_holdout,
    build_features(bars.filter(_before)).select(_emitted),
    columns=feature_cols,
    keys=PANEL_KEY,
)
agreement.filter(pl.col("column").is_in(["kyle_lambda", f"{PRIMARY_SIGNAL}_xs", "finra_share_60m"]))

# %% [markdown]
# <a id="e-matrix-assembly-and-coverage"></a>
#
# ## E. 矩阵组装与覆盖率
#
# 面板的键为 `symbol` + `timestamp`。加载器提供的原始数据全部从特征中排除，包括买卖双方的报价和挂单量、按成交价相对报价的位置划分的成交量、成交总量、成交量加权平均价（VWAP）和报价次数。原因是，如果一边给模型同期价格，一边给它从同一中间价序列推导出的标签，就等于让它看到了自己的答案。构造各特征族所用的五个中间变量也一并排除。
#
# 空值规则只执行一次：一分钟收益率、已实现波动率和 Kyle λ 这三列都完成预热后，才保留该行。这三列决定波动率和价格冲击特征是否就绪，其中起决定作用的是需要一小时窗口的 Kyle λ。满足这个要求时，该族所有较短窗口也都已预热完毕，C.5 节中使用较长窗口的特征族也在同一根 K 线上就绪，如 F1 所示。
#
# 按此规则保留的矩阵仍有缺失值，缺失的原因都相同。如果一根 K 线上场内和场外都没有成交，就没有美元成交额、Amihud 值，也没有按成交量加权的成交价与中间价之差。由于 Amihud 均值遇到一根缺失的 K 线就会使整个窗口为空，即使这样的 K 线占比很小，受影响的行数也远多于这些 K 线本身的数量。下面的结果单元格同时报告这两项占比。受影响的行保留空值，不填入臆造的数值，这正是 F1 中两个由成交数据构造的特征族覆盖率不足的原因。
#
# 这项规则还会使一个特征完全失去作用，下面的计算直接说明了原因。Kyle λ 需要一小时的 K 线，因此每个交易时段都从开盘一小时后才有数据进入矩阵。`is_first_30m` 标记开盘后的前半小时，所有可能使它为真的 K 线都已被剔除，输出列因而恒为零。交易时钟特征族按定义包含四个指标，有标志也有时间占比，这一列是其中之一，因此保留。下面的断言明确记录了它在这里不携带信息，无须等到建模时才由读者发现。

# %% [markdown]
# 输出特征采用 Float32，而非 Float64。一个有 16.9 百万行、66 个特征列的分钟面板，使用 Float64 占 8.9 GB，使用 Float32 占 4.5 GB，而每个下游程序在拟合前都要把整个面板载入内存。Float32 约有七位十进制有效数字，已超过这里所有指标的实际精度：这些指标是比率、经秩归一化的横截面值，以及用精确到美分的报价计算的滚动矩。真正需要较高精度的是构造特征时较早执行的滚动求和，这些运算仍使用 Float64，只有输出结果才降低精度。需要 Float64 的估计器会自行做一次类型提升，这样各下游程序就无须都为双精度数据付出磁盘和面板内存开销。

# %%
WARMUP_GATE = ["r1m", f"rv_{W['slow']}m", "kyle_lambda"]
features = (
    built.select([*PANEL_KEY, *feature_cols])
    .drop_nulls(subset=WARMUP_GATE)
    .sort(PANEL_KEY)
    .with_columns(pl.col(feature_cols).cast(pl.Float32))
)
assert features.select(PANEL_KEY).is_duplicated().sum() == 0, "duplicate panel key"
assert {features.schema[c] for c in feature_cols} == {pl.Float32}, "features must emit Float32"

# %% [markdown]
# 如果输出特征是常数，本笔记本必须说明原因。只有一个取值的列既无法给股票排序，也无法区分信号所处的条件。数值截断尤其容易掩盖这个问题：上游任何一步的算术错误，经过 `.clip(0, 1)` 都可能变成一个貌似合理的常数，而不触发报错。这里的其他检查也发现不了它：常数列能按时完成预热，排除较晚日期后仍能精确复现，也没有空值。因此需要显式检查。

# %%
DEAD_BY_WARMUP = ["is_first_30m"]
assert W["hour"] >= W["edge_block"], "the open block is inside the warmup only if it is shorter"
assert features["is_first_30m"].max() == 0, "the open block survived a 60-bar warmup"
_variety = features.select(pl.col(c).n_unique().alias(c) for c in feature_cols)
_flat = [c for c in feature_cols if _variety[c][0] <= 1 and c not in DEAD_BY_WARMUP]
assert not _flat, f"features that take a single value across the emitted matrix: {_flat}"
# 显示文字：`{len(feature_cols) - len(DEAD_BY_WARMUP)}` 个特征的取值有变化，`{DEAD_BY_WARMUP}` 因预热而失去作用
print(f"{len(feature_cols) - len(DEAD_BY_WARMUP)} features vary; {DEAD_BY_WARMUP} dead by warmup")
# 策略在这些决策时点调仓，F3 和 F6 使用的也是这些时点。如果逐分钟绘图，图中呈现的频率就与实际决策频率不符。
DECISION_TIMES = (
    features.filter(pl.col("timestamp").dt.minute() % DECISION_MINUTES == 0)["timestamp"]
    .unique()
    .sort()
)
decisions = features.filter(pl.col("timestamp").is_in(DECISION_TIMES))
register_frame(FAMILIES, feature_cols).select(["family", "columns", "role", "representation"])

# %%
WARMUP_BARS = max(f.lookback for f in FAMILIES)
coverage = family_coverage(features, assignment, every="1mo")
dropped = built.height - features.height
# 显示文字：`{len(feature_cols)}` 个特征，`{features.height:,}` 行，`{features['symbol'].n_unique()}` 只股票
print(
    f"{len(feature_cols)} features, {features.height:,} rows, {features['symbol'].n_unique()} symbols"
)
# 显示文字：从 `{features['timestamp'].min()}` 至 `{features['timestamp'].max()}`，预热期为 `{WARMUP_BARS}` 根 K 线
print(f"{features['timestamp'].min()} to {features['timestamp'].max()}, warmup {WARMUP_BARS} bars")
# 显示文字：空值规则剔除了 `{dropped:,}` 行（`{dropped / built.height:.1%}`）
print(f"{dropped:,} rows dropped by the null policy ({dropped / built.height:.1%})")
# 显示文字：各特征族按月统计的最低覆盖率为 `{min((coverage[c].min() for c in set(assignment.values()))):.3f}`
print(f"thinnest family-month {min(coverage[c].min() for c in set(assignment.values())):.3f}")
# 显示文字：`{len(DECISION_TIMES):,}` 个决策分钟，共含 `{decisions.height:,}` 行
print(f"{len(DECISION_TIMES):,} decision minutes carrying {decisions.height:,} rows")
# 场内和场外均无成交的 K 线会带来两项影响：该 K 线本身没有美元成交额，包含它的整个 Amihud 窗口也会变为空值。
_untraded = features["dollar_vol"].null_count() / features.height
# 显示文字：无成交的 K 线占总行数的 `{_untraded:.2%}`，而 illiq 为空的行占 `{features['illiq'].null_count() / features.height:.2%}`
print(
    f"bars with no prints {_untraded:.2%} of rows, but illiq null on {features['illiq'].null_count() / features.height:.2%}"
)

# %% [markdown] tags=["results"]
# 矩阵包含 **66 个特征**、**16,871,167 行**，覆盖 **115 只股票**和 **505 个交易时段**，时间从 **2020-01-02 10:31** 至 **2021-12-31 15:59**。空值规则剔除了 **3,153,863 行**，占 **15.7%**。这些行对应每个交易时段计算 Kyle λ 前所需的一小时预热，再加上因延迟发布而多等的一根 K 线。这就是面板从 10:31 而非开盘时开始的原因。按特征族和月份统计，最低覆盖率为 **0.996**，出现在价格冲击特征族。矩阵中有 **1,076,821** 行落在 15 分钟决策网格的 **10,562** 个决策分钟上，F3 和 F6 使用的就是这个子集。
#
# 场内和场外均无成交的 K 线占矩阵的 **0.05%**，导致矩阵中 **0.00%** 的行缺少 Amihud 值。Amihud (2002) 仅对有成交的时段取比率的平均值，因此无成交的 K 线只会被排除在窗口计算之外，不会使整个窗口为空。如果使用普通滚动平均，缺失值就会传播到窗口包含该 K 线的全部三十根 K 线上。

# %% [markdown]
# <a id="f1-coverage-through-time"></a>
#
# ### F1. 覆盖率随时间的变化
#
# 这里的预热在日内完成，无须跨日积累历史数据。每天早晨都要重新预热，而且任何一行进入矩阵时，预热都已结束。因此预热边界落在面板的第一个月，无须等上一年，也没有哪个特征族的覆盖率需要逐步爬升到位。纵轴只覆盖数据实际所在的范围，没有从零画到一，因为这张图要展示的全部变化都集中在靠近一的狭小区间。
#
# 图中呈现的差别与特征登记表的划分一致。七个特征族中有五个在每一行都有完整数据：三个直接来自报价数据的特征族、交易时钟，以及平滑后的场外成交占比。最后一项是两个成交量的比值，这两个量不会同时缺失。另外两个读取逐笔成交记录的特征族存在缺失，因为场内和场外均无成交的 K 线无法给出这两族所需的成交指标。

# %%
plot_coverage_through_time(
    coverage,
    warmup_boundary=features["timestamp"].min(),
    title="Only what a trade defines is ever missing",
    subtitle="Monthly non-null share per feature family, after the null policy",
    alt=(
        "Line chart of non-null share by feature family by month, on a y-axis spanning "
        "roughly 0.990 to 1.0. Five families - quote liquidity, microprice, volatility, hidden "
        "liquidity and session clock - lie exactly on one for the whole sample, drawn on top "
        "of each other as a single flat line at the top. The order flow family runs below it "
        "between about 0.9957 and 0.9990, and the price impact family is the lowest and most "
        "ragged, between about 0.9913 and 0.9993, dipping hardest in the first month and "
        "again in mid-2020. The two lower lines track each other closely and both fall away "
        "in the final month."
    ),
)

# %% [markdown]
# <a id="f4-the-timing-contract"></a>
#
# ### F4. 时序约定

# %%
plot_timing_contract(
    FAMILIES,
    bar_unit="minute bars",
    title="Everything read off the trade tape waits a bar; the quotes do not",
    subtitle="Register lookback per family; a gap at the right edge is a lag",
    alt=(
        "Horizontal bars, one per feature family, each extending leftward from the decision "
        "line by that family's lookback: 60 minute bars for quote liquidity, volatility, "
        "order flow, price impact and hidden liquidity, 15 for the microprice family, and "
        "none for the session clock. The quote liquidity, volatility and microprice bars run "
        "flush to the decision line. The order flow, price impact and hidden liquidity bars "
        "each stop one bar short of it, and the gap is hatched - the delay with which a "
        "TRF print becomes public."
    ),
)

# %% [markdown]
# <a id="f-what-the-features-look-like"></a>
#
# ## F. 特征呈现出怎样的特性
#
# 这个矩阵能否使用，取决于四个方面：各特征采用什么尺度，横截面差异是否足以给股票排序，有多少特征只是用不同的名字表达同一种排序，以及特征值能维持多久。至于哪些特征有预测力，由 `05_evaluation` 在交叉验证中逐折检验，此处不在整个样本上检验。
#
# <a id="f2-feature-distributions"></a>
#
# ### F2. 特征分布
#
# 订单流特征族按便于判断的几种尺度展示：单根 K 线的订单流失衡，同一指标在短窗口、决策窗口和一小时窗口上的取值，以及决策窗口指标的横截面形式。聚合的 K 线越多，失衡占比就越向零集中。z 分数则将一个取值有界、并列值很多的量映射到无界尺度上，这正是同时保留两种形式的用意。

# %%
plot_feature_distributions(
    features,
    [
        "signed_vol_share",
        "signed_vol_share_5m",
        PRIMARY_SIGNAL,
        "signed_vol_share_60m",
        f"{PRIMARY_SIGNAL}_xs",
        "tick_imb_share_15m",
    ],
    title="Aggregating order flow over more bars concentrates it toward zero",
    subtitle="Order-flow family across all symbol-minutes, display tails clipped",
    alt=(
        "Six histograms in two rows. The per-bar signed volume share fills its full range "
        "from minus one to one, a broad symmetric peak at zero with tails that reach the "
        "bounds. The five-minute, fifteen-minute and sixty-minute aggregates are the same "
        "shape over progressively narrower ranges - about plus or minus 0.75, 0.5 and 0.3 - "
        "so each is a taller, tighter bell than the one before it. The cross-sectional "
        "z-score of the fifteen-minute share spans about minus three to three, and the "
        "fifteen-minute tick imbalance is close to its signed-volume twin."
    ),
)

# %% [markdown]
# <a id="f3-cross-sectional-dispersion-through-time"></a>
#
# ### F3. 横截面离散程度随时间的变化
#
# 横截面策略需要股票之间存在差异。如果某一分钟的分位数带收窄到零，那么无论订单流的平均水平如何，都无从给股票排序。这里只使用决策网格上的时点。如果按每一分钟绘制分位数带，图中呈现的频率就与实际决策频率不符。

# %%
plot_cross_sectional_dispersion(
    decisions,
    PRIMARY_SIGNAL,
    every="1mo",
    title="The cross-section of order flow never collapses to one view",
    subtitle=f"Interdecile band of {PRIMARY_SIGNAL} on the decision grid, by month",
    alt=(
        "Shaded band of the 10th to 90th percentile of the fifteen-minute signed volume "
        "share across the universe, by month, with the median drawn through it. The median "
        "runs flat along zero for the whole sample. The band is roughly symmetric about it "
        "at plus or minus 0.18, holds that width from the start of 2020 to the end of 2021 "
        "with a slight bulge around late 2020, and never narrows toward the median."
    ),
)

# %% [markdown]
# <a id="f5-redundancy-structure"></a>
#
# ### F5. 冗余结构
#
# 以 $1 - |\rho|$ 为距离进行聚类，会把反映同一种排序关系的特征归为一组，无论相关性是正是负。相关性强度超过阈值的两个特征足够接近，线性模型无法区分各自的贡献。这张图只展示聚类结果。接下来的 `05_evaluation` 也没有从每个簇中选出一个成员，只统计超过同一阈值的特征对数，并逐个独立评估特征。因此，保留哪个成员属于建模决策，留到第 11 章处理。

# %%
CUT = 0.7
clusters = plot_redundancy_clusters(
    features,
    feature_cols,
    cut=CUT,
    title="Each level and its z-score are one ordering under two names",
    subtitle=rf"Average linkage on $1 - |\rho_s|$, cut drawn at $|\rho_s| = {CUT}$",
    alt=(
        "Dendrogram of all 66 features, leaves labelled on the right. The dominant structure "
        "is that almost every level joins its own cross-sectional z-score at a distance near "
        "zero, so the tree reads as a column of tight pairs. Those pairs then group by "
        "family: the four spread windows with the quote rate and the quote range, the "
        "signed-volume and tick imbalance horizons together, the three nested realized "
        "volatilities with the EWMA, and the microprice deviations with the depth imbalance. "
        "The trade range and the impact regression join the volatility group well above the "
        "cut, and the off-exchange share pairs with its z-score and joins the dollar-volume "
        "and Amihud pair only far above the cut. At the foot, time "
        "since open and time to close form one pair at distance zero, because each is one "
        "minus the other; the last-30-minutes flag joins them around 0.5; and the "
        "first-30-minutes flag stands alone against the root, sharing an ordering with "
        "nothing because it is constant in this matrix."
    ),
)

# %% [markdown] tags=["results"]
# 在 $|\rho_s| = 0.7$ 处切分冗余树，**66** 列被分为 **28 个簇**，因此矩阵中重复其他列排序的列远超半数。这种重复几乎都来自特征原始值与其 z 分数的配对，这是有意保留的：两者在不同尺度上表达同一假设，能使用任一形式的模型可以自行选择。本节和 `05_evaluation` 都不剔除簇成员。下一阶段报告相关特征对，并逐个独立评估特征，至于保留哪个成员，则由第 11 章决定。

# %%
# 显示文字：在阈值 `{CUT}` 处切分，`{len(feature_cols)}` 个特征共形成 `{len(set(clusters.values()))}` 个簇
print(f"{len(set(clusters.values()))} clusters over {len(feature_cols)} features at cut {CUT}")

# %% [markdown]
# <a id="f6-persistence-and-rank-stability"></a>
#
# ### F6. 持续性与排名稳定性
#
# 左图展示特征值自身的自相关，最长滞后为按 15 分钟计划调仓十次的间隔。自相关在同一只股票的同一交易时段内估计，因为矩阵中的每个窗口都在每天早晨重新开始，隔夜的两根 K 线不能当作日内滞后对。右图考察的是相邻决策时点之间特征排序的持续性。
#
# 两图合起来说明，随着一次次决策过去，特征还能保留多少信息：左图看其自身的数值，右图看它给股票排出的次序。这与换手率有关，但没有直接衡量换手率。策略实际交易什么，还取决于多空两侧各选多少只股票、如何分配权重，以及股票池本身如何变动，这些都不在此处决定。这里能判断的是方向：如果特征的排序保持稳定，下次决策时排在相应位置上的大致还是那些股票，使用该特征的策略就没有多少调仓的理由。如果原有排序已经消失，策略选出的就是一批新股票，由此产生的交易成本将在第 18 章估算。这两种情况都不能说明特征是否有预测力，那是 `05_evaluation` 要检验的问题。
#
# 决定哪些股票入选的是排序，而数值和排序的持续性可能并不一致。下图中的相对价差在几次调仓后，与自身原有水平几乎不再相关，但给股票排出的次序仍与上一次调仓时十分接近。这就是两幅图都要画的原因，也是订单流失衡要保留四种窗口长度而不只用一种的原因。

# %%
plot_persistence(
    decisions.with_columns(pl.col("timestamp").dt.date().alias("session_date")),
    ["signed_vol_share", PRIMARY_SIGNAL, "rel_spread_close", f"rv_{W['slow']}m", "kyle_lambda"],
    entity=ENTITY,
    max_lag=10,
    decision_dates=DECISION_TIMES.to_list(),
    title="Order flow is spent by the first rebalance; the state variables are not",
    subtitle=f"Within symbol-session, to 10 rebalances of the {DECISION_MINUTES}-minute schedule",
    alt=(
        "Two panels. On the left, autocorrelation against lag in decision bars, one to ten. "
        "Kyle's lambda and the thirty-minute realized volatility start near 0.8 at the first "
        "lag and fall steeply, reaching zero by about the seventh. The relative spread starts "
        "near 0.2 and decays gently to zero. Both order-flow series start below 0.1 and stay "
        "flat along zero for every lag. The bootstrap ribbons are too narrow to "
        "read. On the right, the cross-sectional rank correlation between consecutive "
        "rebalances: Kyle's lambda, the realized volatility and the relative spread form a "
        "tight group between about 0.75 and 0.85, the fifteen-minute signed volume share "
        "reaches about 0.3, and the per-bar one is close to zero."
    ),
)

# %% [markdown]
# <a id="g-emit"></a>
#
# ## G. 输出
#
# 写出 parquet 文件时，同时写入一个伴随文件，记录输出数据值的摘要、行数、键列，以及构建它所用输入数据的摘要。本阶段不读取案例研究的上游产物，标签要到 `05_evaluation` 中才合并。因此，伴随文件中的输入记录只涵盖已加载的分钟面板，并限定在实际使用的列和时间窗口内。摘要根据数据内容计算，因此行顺序和 parquet 元数据不会影响它，而任何一个特征值的变化都会使摘要改变。注册表自身的哈希不具备这一性质，因为注册表只收到特征集的*名称*，并未收到特征集的*数值*。

# %%
record = write_artifact(
    features,
    FEATURES_DIR / "financial.parquet",
    keys=PANEL_KEY,
    written_by="case_studies/nasdaq100_microstructure/03_financial_features.py",
    inputs={"load_nasdaq100_bars": value_digest(bars.select(READ))},
)
# 显示文字：已写入 `{display_path(FEATURES_DIR / 'financial.parquet')}`，摘要为 `{record['digest']}`
print(f"Wrote {display_path(FEATURES_DIR / 'financial.parquet')}, digest {record['digest']}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - **每个窗口都要限定在同一交易时段内，只按股票分组还不够。** 跨夜的日内统计量会把隔夜跳空也计入，而在分钟尺度上，跳空的幅度比该特征原本要捕捉的任何变化都大。以单只股票的单个交易时段为计算单位，D.2 节的预热断言对每一行才有相同的含义。
# - **用交易所日程衡量交易时段的长度，不能按实际收到的 K 线计数。** 实际 K 线数是对整个时段的汇总，因此，依此构造的特征在收盘前无人能知。遇到提前收盘，供应商还会补齐 K 线网格，使这个数既无法事先获知，又不能正确反映时段长度。
# - **延迟发布的输入必须滞后使用，无论延迟看起来多短。** 与一分钟 K 线相比，十秒虽短，却并非零。把六十分钟均值推迟一根 K 线使用，代价微不足道。
# - **已发表指标的名称有明确的计算定义。** Amihud 非流动性指标是在一个窗口内，对每美元成交额对应的绝对收益率取平均。只用一根 K 线计算两者之比，得到的是尺度不同的另一种统计量。沿用同一个名称，会使它与其他按该名称计算的结果都无法比较。要么调用库中的估计器，要么给这一列另取名字。
# - **实际验证排除较晚日期后数值不变，不能只凭推理认定如此。** 在较短的面板上重建矩阵并比较数值，可以发现任何在整个样本上拟合的变换，包括那些无人想到要标记的变换。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 矩阵的分辨率为一分钟，决策间隔则为十五分钟，因此使用每一行训练的模型会看到每个 15 分钟标签十五次。这种重叠的影响由 `05_evaluation` 评估，下游模型在加权时也须予以考虑。本阶段不做子采样，因为降低矩阵的时间密度会丢掉它本来要保留的快速变化特征族。
# - 输出矩阵中的 `is_first_30m` 恒为零。价格冲击回归需要一小时预热，它标记的所有 K 线都因此被剔除。于是，开盘初段，也就是全天最繁忙的时段，在这里完全无法表示。E 节通过断言明确检查了这一列已失去作用，但矩阵仍无法以开盘状态为条件来解释信号。
# - 在提前收盘的交易日，供应商仍会输出时间戳晚于交易所收盘的 K 线，因此本时间窗口内的半日市在原始数据中都被补齐为全天。B 节按公布的交易日程剔除这部分 K 线，所以恰好在这些日期，矩阵比原始面板短。
# - 成交位置根据当时的报价判定，因此即使一根 K 线的报价已经陈旧，其成交量仍会被归到买卖某一方，而不会保持未归类。陈旧报价的连续根数上限限制了这种情况能持续多久，却无法纠正上限以内各根 K 线上已有的归类。
# - 这里每个特征的计算规则都预先写好。`04_model_based_features` 增加的特征本身就是模型输出，其计算规则由数据估计得到。
