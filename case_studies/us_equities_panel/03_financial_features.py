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
# <a id="us-equities-panel-feature-engineering"></a>
#
# # 美国股票面板：特征工程
#
# 这是全书横截面最宽的面板，特征的任务是把数千只股票相互排序。本笔记本在此构建八类价格衍生特征，将合格性筛选放在不会改变保留行回看窗口的位置，按特征实际测量时的横截面进行截尾，最后仅在开发窗口内对照主标签为全部特征评分。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 安排逐股票窗口、合格性筛选和横截面排名的先后顺序，确保每项计算使用能赋予它预期含义的数据框
# - 在特征实际参与排序的横截面上缩尾，避免从策略尚未经历的样本中估计边界
# - 按标签结果的实现终点隔离特征评估，确保此处不在留出期评分
# - 区分多重检验校正与自相关校正，并把主动管理基本定律的两个输入理解为它们各自给出的界限
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 书中对应内容、前置条件与产物
#
# 第 8 章第 8.2 节。通过 `load_us_equities()` 读取复权日频面板，从 `config/setup.yaml` 读取留出期边界，并读取 [`02_labels`](02_labels.ipynb) 写出的 `labels/fwd_ret_1d.parquet`。写入 `features/financial.parquet`。[`04_model_based_features`](04_model_based_features.ipynb) 会在旁边写入第二份矩阵，但不读取本矩阵；到建模阶段加载数据集时，`utils/modeling.py::load_modeling_dataset` 才将两者连接。

# %%
# 中文说明
# 美国股票面板的特征工程。
"""US Equities Panel: Feature Engineering."""

import warnings
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
import yaml
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import compute_ic_hac_stats
from ml4t.diagnostic.splitters.calendar import TradingCalendar
from ml4t.engineer.features.momentum import adx, cci, macd, rsi, stochastic
from ml4t.engineer.features.trend import ema, kama, sma
from ml4t.engineer.features.volatility import natr

from case_studies.utils.artifact_digest import read_digest, value_digest, write_artifact
from case_studies.utils.coverage import assert_sessions_complete
from case_studies.utils.feature_engineering import contiguous_run
from data import load_us_equities
from utils.artifact_specs import resolve_label_horizon
from utils.paths import display_path, get_case_study_dir
from utils.style import (
    COLORS,
    FIGSIZE,
    add_message_title,
    ml4t_diverging,
    show_plotly_with_alt,
    show_with_alt,
)

CASE_DIR = get_case_study_dir("us_equities_panel")
FEATURES_DIR = CASE_DIR / "features"

# 特征的回看期以交易日为单位。这些回看期定义的是特征，而非策略，因此在此声明。
# 所有定义策略的配置项都在下文从 setup.yaml 读取并赋值。
MOMENTUM_HORIZONS = [5, 10, 21, 42, 63, 126, 189, 252]
VOLATILITY_HORIZONS = [21, 63, 126, 252]
MA_HORIZONS = [10, 20, 50, 100, 200]
# 12-1 动量，是本案例声明的处理变量。`02_labels` 的 G 节采用相同的两个数字，对该构造按基准评分。
MOMENTUM_LOOKBACK, MOMENTUM_SKIP = 252, 21

# 可交易性筛选在第 1 节声明、第 6 节应用。`02_labels` 采用相同的三项常量重建筛选。
MIN_PRICE, MIN_ADV_USD, ADV_WINDOW = 5.0, 1_000_000, 21

# 缩尾与冗余阈值只命名一次，防止说明和代码发生分歧。
WINSOR_LOWER, WINSOR_UPPER = 0.01, 0.99
REDUNDANT_CORR = 0.7
FDR_ALPHA = 0.05

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
START_DATE = "1990-01-01"

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 留出期边界和主标签来自 `config/setup.yaml`，[`02_labels`](02_labels.ipynb) 也是读取该配置才写出本笔记本要对照评分的标签文件。决策频率决定主动管理基本定律的广度项要乘多少次调仓：主标签是下一交易日收益，因此交易该标签的策略在每个收盘时作决定。

# %%
SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

PRIMARY_LABEL = SETUP["labels"]["primary"]
# 主标签实现结果的期限，以交易日计，从 `02_labels` 使用的同一位置读取。第 9 节据其决定终点并校正 IC 标准误；若在此把 1 写死，主标签改变时两者都会无声出错。
PRIMARY_HORIZON = int(resolve_label_horizon(CASE_STUDY_ID, PRIMARY_LABEL, SETUP).rstrip("Dd"))
HOLDOUT_START = date.fromisoformat(SETUP["evaluation"]["holdout_start"])
END_DATE = str(SETUP["evaluation"]["holdout_end"])
REBALANCES_PER_YEAR = SETUP["evaluation"]["periods_per_year"]
CALENDAR = SETUP["evaluation"]["calendar"]

# 显示文字：主标签 `{PRIMARY_LABEL}`，留出期始于 `{HOLDOUT_START}`，面板止于 `{END_DATE}`
print(f"Primary label {PRIMARY_LABEL}, holdout opens {HOLDOUT_START}, panel ends {END_DATE}")
# 显示文字：筛选：实际收盘报价高于 `{MIN_PRICE:.0f}` 美元，`{ADV_WINDOW}` 个交易日的日均成交额高于 `{MIN_ADV_USD:,}` 美元
print(
    f"Screen: printed close over ${MIN_PRICE:.0f}, {ADV_WINDOW}-session ADV over ${MIN_ADV_USD:,}"
)

# %% [markdown]
# <a id="connecting-to-the-edge-hypothesis"></a>
#
# ## 与策略优势假设的联系
#
# [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 未在面板中发现值得交易的时间序列信号。只有一日滞后超出其区间，而且只是弱反转。因此若存在优势，应来自横截面。下面这些特征将该假设具体化：信息在数千只股票之间扩散较慢，用它对股票排序，而非预测单只股票的走势。
#
# 主动管理基本定律 $IR = IC \cdot \sqrt{BR}$ 解释了为何值得构建单只股票上小到无法单独交易的相关信号：广度可以放大它。第 9 节计算公式的两个输入，并说明各自实际给出了什么界限。

# %% [markdown]
# <a id="1-load-data"></a>
#
# ## 1. 加载数据
#
# 通过正式加载器读取数据，声明与 [`02_labels`](02_labels.ipynb) 相同的合格性筛选：实际收盘报价超过 5 美元，且 21 个交易日平均美元成交额 `close * volume` 超过 100 万美元。两项都使用当日行情带上已有的数字，不依赖未来公司行动。[`02_labels`](02_labels.ipynb) 的 B 节推导了为何不可使用复权收盘价。两本笔记本在相同列上使用相同的三项常量重建筛选，训练面板与标签文件的股票池因而一致。
#
# **先给交易日编号，与 [`02_labels`](02_labels.ipynb) 和 [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 相同。** 归档中有少数交易所并未开市日期的零星成交，`get_sessions` 能识别：映射到自身的是交易日，零星成交会映射到相邻交易日。删除它们后依次编号，行间编号差便等于实际相隔交易日数。本笔记本两处依赖它。筛选所用平均成交额只有在连续窗口上才有意义，否则停牌后复牌的股票能凭停牌前成交量入选。第 9 节还会把本阶段索引与同一计数器生成的标签索引对账；若特征行落在标签文件不可能存在的日期，两个阶段就会显示不一致。
#
# **这里声明，到第 6 节才应用。** 筛选会删除整行，如果先筛选再做逐股票移位或滚动计算，窗口计数的就只是幸存行。第 6 节说明这会造成什么，并在逐股票特征与横截面特征计算之间应用筛选，这是两者都能保持预期含义的顺序。第三个条件 `adv_covered` 是 [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 与 [`02_labels`](02_labels.ipynb) 也采用的覆盖要求：求平均的 21 行必须是截至该行的连续 21 个交易日，否则所得平均值会跨过股票实际并未连续交易的日历区间。
#
# 下方打印本阶段读取面板的摘要，对与 [`02_labels`](02_labels.ipynb) 相同的五列计算。两个阶段只有在读取同一次下载时才真正筛选了同一股票池。这里的摘要必须等于标签伴随文件中的 `market_data` 摘要，才能确认第 9 节的断言确实在对账两份对应文件，不会把其中一份与另一份的旧副本比较。
#
# 下面的收益及所有价格衍生特征仍读取 `adj_close`，因为只有排除拆股、股息等影响，收益率才有意义。
#
# **对齐检查**：两份索引并不要求完全相同。标签
# 需要的前瞻窗口在股票序列最后几个交易日可能不完整，而特征的预热窗口在最初几个交易日不足。第 9 节将两侧每个不匹配行都归入相应原因，并**断言没有其他余项**。这样，只要两阶段筛选产生意外偏离，就会直接失败，而不会仅打印一个更大的差值后继续。该检查依赖两个阶段对交易日采用同一定义，因此下方以相同方法构建计数器。

# %%
raw_df = load_us_equities(start_date=START_DATE, end_date=END_DATE)

# 统一数据类型
if raw_df.schema["timestamp"] == pl.Datetime:
    raw_df = raw_df.with_columns(pl.col("timestamp").dt.date().alias("timestamp"))

raw_df = raw_df.sort(["symbol", "timestamp"])

MARKET_DATA_DIGEST = value_digest(raw_df, ["symbol", "timestamp", "close", "volume", "adj_close"])
LABEL_INPUT_DIGEST = read_digest(CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet")["inputs"][
    "market_data"
]
print(f"market_data digest: {MARKET_DATA_DIGEST}")
assert MARKET_DATA_DIGEST == LABEL_INPUT_DIGEST, (
    f"the labels were written against market_data {LABEL_INPUT_DIGEST} and this stage read "
    f"{MARKET_DATA_DIGEST}. Re-run 02_labels before scoring features against its output."
)

# 交易日计数器与 `02_labels` 构建方法完全相同：在交易所日历中找出映射到其自身的日期，按顺序编号。连接会删除零星成交，因此这里不会在标签文件不可能包含的日期产生记录。
dates = raw_df.select("timestamp").unique().sort("timestamp")
settling_session = pl.Series(
    TradingCalendar(CALENDAR)
    .get_sessions(pd.DatetimeIndex(dates["timestamp"].to_list(), tz="UTC"))
    .to_numpy()
).cast(pl.Date)
sessions = (
    dates.filter(settling_session == pl.col("timestamp"))
    .with_row_index("session")
    .with_columns(pl.col("session").cast(pl.Int64))
)
_archive_rows = raw_df.height
raw_df = (
    raw_df.join(sessions, on="timestamp", how="inner")
    .with_columns(contiguous_run("session", "symbol").alias("_run"))
    .sort(["symbol", "timestamp"])
)
# 下方每个逐股票移位和滚动窗口都限定在同一股票的一段连续交易日内，原因见第 2 节。
SERIES = ["symbol", "_run"]
# 显示文字：归档共 `{dates.height:,}` 个日期，其中 `{sessions.height:,}` 个是 `{CALENDAR}` 的交易日；其余 `{dates.height - sessions.height}` 个日期只有零星成交，共排除 `{_archive_rows - raw_df.height:,}` 行
print(
    f"{sessions.height:,} of {dates.height:,} dates in the archive are {CALENDAR} sessions; "
    f"the other {dates.height - sessions.height} carry stray prints and take "
    f"{_archive_rows - raw_df.height:,} rows with them"
)

# %% [markdown]
# 上方过滤器只回答一个方向的问题：归档包含哪些交易所未开市的日期。反过来，如果交易所**确实**开市，归档却没有任何成交记录，就没有可检查的行。查询都会成功，不会抛错，只有整天的数据消失。下游滚动窗口按顺序读取输入，把相邻元素当成相邻交易日，结果会把漏掉这一日后的跨日跳变当成单日变化。
#
# 该归档恰好缺失一个交易日，即周三 `2017-11-08`。原始归档当天就没有任何记录，属于上游缺失。在 1962-01-02 至 2018-03-27 的整个归档中，它是 14,156 个纽约证券交易所交易日中唯一缺少的一个。在这里显式声明这一例外，允许它通过；若出现第二个，将在写入任何文件前拒绝继续。

# %%
KNOWN_ABSENT_SESSIONS = [date(2017, 11, 8)]

_session_dates = sessions["timestamp"]
_declared = assert_sessions_complete(
    _session_dates.to_list(),
    calendar=CALENDAR,
    known_absent=KNOWN_ABSENT_SESSIONS,
    source="03_financial_features session index",
)
# 显示文字：从 `{_session_dates.min()}` 至 `{_session_dates.max()}`，除前面明确声明的 `{_declared}` 外，所有 `{CALENDAR}` 交易日都在归档中
print(
    f"Every {CALENDAR} session between {_session_dates.min()} and {_session_dates.max()} is in "
    f"the archive except {_declared}, which is declared above"
)

# 计算基础列
raw_df = raw_df.with_columns(
    (pl.col("adj_close") / pl.col("adj_close").shift(1).over(SERIES) - 1).alias("returns"),
    (pl.col("close") * pl.col("volume")).alias("dollar_volume"),
)

raw_df = raw_df.with_columns(
    pl.col("dollar_volume").rolling_mean(ADV_WINDOW).over("symbol").alias("adv_21d"),
    (pl.col("session") - pl.col("session").shift(ADV_WINDOW - 1) == ADV_WINDOW - 1)
    .over("symbol")
    .alias("adv_covered"),
)

# 在此声明，到第 6 节才应用。
ELIGIBLE = pl.col("adv_covered") & (pl.col("close") > MIN_PRICE) & (pl.col("adv_21d") > MIN_ADV_USD)

# 显示文字：已加载 `{len(raw_df):,}` 行，涉及 `{raw_df['symbol'].n_unique()}` 个不同的股票代码
print(f"Loaded {len(raw_df):,} rows, {raw_df['symbol'].n_unique()} symbols")
# 显示文字：日期范围：`{raw_df['timestamp'].min()}` 至 `{raw_df['timestamp'].max()}`
print(f"Date range: {raw_df['timestamp'].min()} to {raw_df['timestamp'].max()}")

# %% [markdown]
# <a id="2-momentum-and-volatility-features"></a>
#
# ## 2. 动量与波动率特征
#
# 多期限原始收益、跳过最近一个月的动量、类夏普比率和波动率特征，是横截面股票预测的核心信号族。
#
# **跳月动量**沿用 Jegadeesh 与 Titman（1993）的构造，即从十二个月前到一个月前的收益 $P_{t-21}/P_{t-252} - 1$。剔除最近一个月可避开原始 12 个月收益中混入的短期反转。收益以复利相乘，所以排除最近一个月应通过价格相除，而不能从 $r_{12M}$ 中直接减去 $r_{1M}$。两个简单收益率之差只是一阶近似，并不等于任何一个明确窗口的收益。
#
# 此处的两段回看长度以**交易日计数器**计算，不以个股记录行数计算。它是这里唯一这样构造的特征。`setup.yaml` 将其声明为案例的因果处理变量，而 [`02_labels`](02_labels.ipynb) 的 G 节将它作为后续所有特征要超越的基准来测量收益。如果按行回看，只要某只股票漏一个交易日，就可能向前超过十二个月，使模型收到的特征与基准评分的信号不同。两者必须是同一信号，比较才成立。
#
# 本页其他窗口，包括单日收益、各期限原始收益、滚动波动率、库提供的振荡指标与移动平均线，都按行计数。只有在股票不缺交易日时，相邻行才代表连续交易日。归档中有 1,425 行与同代码的上一行相隔超过一个交易日，多数只缺一两天，但有些跨月甚至跨年，其中存在交易所把代码重新分给另一家企业的情形。若只按代码分组，WPP 在一次此类缺口后的第一行会算出 +742% 的单日收益，任何跨过缺口的 252 行窗口都会混合两家公司的价格。归档没有证券级标识可区分代码复用与长期停牌，因此对两种情况都适用的做法是：窗口按 `SERIES` 分组，即同时使用代码与连续交易日区段（`_run`，由前述交易日计数器编号）。上一行若不是上一交易日，收益为空；跨越缺口的窗口不输出，每个窗口都在缺口后重新预热。


# %%
def close_sessions_back(data: pl.DataFrame, lag: int, name: str) -> pl.DataFrame:
    # 中文说明
    # 给出各股票在 `lag` 个交易日前的收盘价，并将键重设为读取该价格的交易日。
    """Each stock's close `lag` sessions earlier, re-keyed to the session reading it."""
    return data.select(
        "symbol", (pl.col("session") + lag).alias("session"), pl.col("adj_close").alias(name)
    )


def compute_momentum_returns(data: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 多期限原始收益与跳月动量。
    """Multi-horizon raw returns and skip-month momentum."""
    data = data.sort(["symbol", "timestamp"])
    for h in MOMENTUM_HORIZONS:
        data = data.with_columns(
            (pl.col("adj_close") / pl.col("adj_close").shift(h).over(SERIES) - 1).alias(f"ret_{h}d")
        )
    # 跳月动量（12-1）：按 Jegadeesh 与 Titman（1993）的构造取 t-252 至 t-21 的收益，两端都像 `02_labels` 一样在市场交易日清单上计数。
    data = (
        data.join(
            close_sessions_back(data, MOMENTUM_SKIP, "_skip_close"),
            on=["symbol", "session"],
            how="left",
        )
        .join(
            close_sessions_back(data, MOMENTUM_LOOKBACK, "_start_close"),
            on=["symbol", "session"],
            how="left",
        )
        .with_columns(
            (pl.col("_skip_close") / pl.col("_start_close").clip(lower_bound=1e-8) - 1).alias(
                "ret_12m_skip"
            )
        )
        .drop("_skip_close", "_start_close")
        .sort(["symbol", "timestamp"])
    )
    return data


# %% [markdown]
# <a id="volatility-and-risk-adjusted-returns"></a>
#
# ### 波动率与风险调整收益
#
# 多期限年化波动率、波动率比值（短期相对长期的波动状态），以及截断在 ±10 之间的类夏普收益/波动率比值。


# %%
def compute_volatility_sharpe(data: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 波动率、波动率比值、夏普比率与动量加速度。
    """Volatility, vol ratios, Sharpe ratios, and momentum acceleration."""
    for h in VOLATILITY_HORIZONS:
        data = data.with_columns(
            (pl.col("returns").rolling_std(h).over(SERIES) * np.sqrt(252)).alias(f"vol_{h}d")
        )
    data = data.with_columns(
        (pl.col("vol_21d") / pl.col("vol_63d").clip(lower_bound=1e-6))
        .clip(upper_bound=10.0)
        .alias("vol_ratio_short"),
        (pl.col("vol_63d") / pl.col("vol_126d").clip(lower_bound=1e-6))
        .clip(upper_bound=10.0)
        .alias("vol_ratio_medium"),
    )
    # 类夏普比率（收益 / 波动率，并截尾）
    for h in MOMENTUM_HORIZONS:
        if h >= 21:
            vol_h = min(
                [v for v in VOLATILITY_HORIZONS if v <= h],
                default=21,
                key=lambda x: abs(x - h),
            )
            data = data.with_columns(
                (pl.col(f"ret_{h}d") / pl.col(f"vol_{vol_h}d").clip(lower_bound=0.01))
                .clip(lower_bound=-10.0, upper_bound=10.0)
                .alias(f"sharpe_{h}d")
            )
    # 动量加速度
    data = data.with_columns(
        (pl.col("ret_21d") - pl.col("ret_63d")).alias("mom_accel_short"),
        (pl.col("ret_63d") - pl.col("ret_126d")).alias("mom_accel_medium"),
        (pl.col("ret_126d") - pl.col("ret_252d")).alias("mom_accel_long"),
    )
    return data


# %% [markdown]
# <a id="3-technical-indicators"></a>
#
# ## 3. 技术指标
#
# 使用库计算 RSI、MACD、ADX、CCI、随机指标 Stochastic 和 NATR 等振荡指标，捕捉动量和波动状态信号。


# %%
def compute_oscillators(data: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 技术振荡指标：RSI、MACD、ADX、CCI、Stochastic、NATR。
    """Technical oscillators: RSI, MACD, ADX, CCI, Stochastic, NATR."""
    data = data.with_columns(
        rsi("adj_close", period=7).over(SERIES).alias("rsi_7"),
        rsi("adj_close", period=14).over(SERIES).alias("rsi_14"),
    )
    data = data.with_columns(
        (macd("adj_close", fast_period=12, slow_period=26).over(SERIES) / pl.col("adj_close") * 100)
        .clip(lower_bound=-50.0, upper_bound=50.0)
        .alias("macd_pct")
    )
    data = data.with_columns(
        adx("adj_high", "adj_low", "adj_close", period=14).over(SERIES).alias("adx_14"),
        cci("adj_high", "adj_low", "adj_close", period=20).over(SERIES).alias("cci_20"),
        stochastic("adj_high", "adj_low", "adj_close", fastk_period=14)
        .over(SERIES)
        .alias("stoch_k_14"),
        natr("adj_high", "adj_low", "adj_close", period=14)
        .over(SERIES)
        .clip(upper_bound=100.0)
        .alias("natr_14"),
    )
    return data


# %% [markdown]
# <a id="trend-and-distance-features"></a>
#
# ### 趋势与距离特征
#
# 多期限价格相对移动平均线的比值（SMA、EMA、KAMA），以及距 52 周高点和低点的距离，用于捕捉均值回归与趋势跟随信号。


# %%
def compute_trend_distance(data: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 移动平均线比值及距极值的距离特征。
    """MA ratios and distance-from-extreme features."""
    for period in MA_HORIZONS:
        data = data.with_columns(
            (pl.col("adj_close") / sma("adj_close", period=period).over(SERIES)).alias(
                f"sma_ratio_{period}"
            )
        )
    data = data.with_columns(
        (pl.col("adj_close") / ema("adj_close", period=12).over(SERIES)).alias("ema_ratio_12"),
        (pl.col("adj_close") / ema("adj_close", period=26).over(SERIES)).alias("ema_ratio_26"),
        (pl.col("adj_close") / kama("adj_close", timeperiod=10).over(SERIES)).alias(
            "kama_ratio_10"
        ),
    )
    # 将分母下限设为 1e-8，防止除以零得到 inf
    data = data.with_columns(
        (
            pl.col("adj_close")
            / pl.col("adj_high").rolling_max(252).over(SERIES).clip(lower_bound=1e-8)
        )
        .clip(lower_bound=0.1, upper_bound=1.0)
        .alias("dist_from_52w_high"),
        (
            pl.col("adj_close")
            / pl.col("adj_low").rolling_min(252).over(SERIES).clip(lower_bound=1e-8)
        )
        .clip(lower_bound=1.0, upper_bound=10.0)
        .alias("dist_from_52w_low"),
    )
    return data


# %% [markdown]
# <a id="4-cross-sectional-ranks-liquidity-and-composites"></a>
#
# ## 4. 横截面排名、流动性与组合特征
#
# 原始特征水平包含当日整个面板共有的变化，因此其分布随市场状态改变。同一特征在当日横截面内的排名却始终落在单位区间，所以同一个模型系数在 1997 年和 2009 年可以具有相同的相对排名含义。
#
# Amihud（2002）的非流动性指标衡量每单位成交额引起的价格冲击：
#
# $$\text{ILLIQ}_{i,t} = \frac{1}{D} \sum_{d=1}^{D} \frac{|r_{i,d}|}{\text{DVOL}_{i,d}}$$
#
# 其中窗口为 $D = 21$ 天，$r_{i,d}$ 是日收益，$\text{DVOL}_{i,d}$ 是美元成交额。数值越大，股票的流动性越差。Amihud（2002）发现，预期非流动性可以正向预测横截面收益。


# %%
def compute_xs_ranks(data: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 动量、波动率和夏普比率的横截面排名及 z 分数。
    """Cross-sectional ranks and z-scores for momentum, volatility, and Sharpe."""
    # 动量排名
    for h in [21, 63, 126, 252]:
        data = data.with_columns(
            (
                pl.col(f"ret_{h}d").rank().over("timestamp")
                / pl.col(f"ret_{h}d").count().over("timestamp")
            ).alias(f"mom_rank_{h}d")
        )
    # 夏普比率排名
    for h in [63, 126, 252]:
        data = data.with_columns(
            (
                pl.col(f"sharpe_{h}d").rank().over("timestamp")
                / pl.col(f"sharpe_{h}d").count().over("timestamp")
            ).alias(f"sharpe_rank_{h}d")
        )
    # 波动率排名
    data = data.with_columns(
        (
            pl.col("vol_63d").rank().over("timestamp") / pl.col("vol_63d").count().over("timestamp")
        ).alias("vol_rank")
    )
    # z 分数
    data = data.with_columns(
        (
            (pl.col("ret_126d") - pl.col("ret_126d").mean().over("timestamp"))
            / (pl.col("ret_126d").std().over("timestamp") + 1e-8)
        ).alias("mom_zscore_6m"),
        (
            (pl.col("vol_63d") - pl.col("vol_63d").mean().over("timestamp"))
            / (pl.col("vol_63d").std().over("timestamp") + 1e-8)
        ).alias("vol_zscore"),
    )
    return data


# %% [markdown]
# <a id="liquidity-and-reversion-features"></a>
#
# ### 流动性与反转特征
#
# Amihud 非流动性指标衡量成交额对应的价格冲击，是一项重要的横截面预测变量（Amihud，2002）。均值回归信号通过 5 日收益和 RSI 排名捕捉短期反转。


# %%
def compute_rolling_liquidity(data: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 逐股票计算流动性指标。因使用滚动窗口，须用完整时间序列。
    """Per-symbol liquidity measures. Rolling, so the complete series."""
    data = data.with_columns((pl.col("dollar_volume") / pl.col("adv_21d")).alias("volume_ratio"))
    # Amihud 非流动性：|收益| / dollar_volume（滚动 21 个交易日均值）
    data = data.with_columns(
        (pl.col("returns").abs() / (pl.col("dollar_volume") + 1))
        .rolling_mean(21)
        .over(SERIES)
        .alias("amihud_illiq")
    )
    return data


# %% [markdown]
# 以下排名是同一处理区块的横截面部分，须在合格股票上计算。只有相对于策略当日确实可以排序的其他股票，某只股票的排名才有实际意义。


# %%
def compute_xs_liquidity_reversion(data: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 流动性、反转与规模信号的横截面排名。
    """Cross-sectional ranks of the liquidity, reversion, and size signals."""
    return data.with_columns(
        (
            pl.col("adv_21d").rank().over("timestamp") / pl.col("adv_21d").count().over("timestamp")
        ).alias("liq_rank"),
        (
            pl.col("amihud_illiq").rank().over("timestamp")
            / pl.col("amihud_illiq").count().over("timestamp")
        ).alias("illiq_rank"),
        (
            pl.col("ret_5d").rank().over("timestamp") / pl.col("ret_5d").count().over("timestamp")
        ).alias("reversal_rank"),
        (
            pl.col("rsi_14").rank().over("timestamp") / pl.col("rsi_14").count().over("timestamp")
        ).alias("rsi_rank"),
    )


# %% [markdown]
# <a id="composite-and-interaction-features"></a>
#
# ### 组合特征与交互特征
#
# 组合特征将相关排名合成单个信号。动量–反转之差利用趋势信号与反转信号的负相关。交互项把动量排名与美元成交额排名相乘，让模型能对交易活跃和几乎无人交易的股票赋予不同的动量效应。
#
# 面板只有价格与成交股数，缺少流通在外股数，因此无法求出市值。这里的交互反映流动性，不能等同于 Fama 和 French（1992）中以规模为条件的动量。先对美元成交额取对数再排名，也恢复不了市值信息，因为任何严格递增变换都不改变排序，`rank(log(ADV))` 与 `rank(ADV)` 两列会逐位相同。


# %%
def compute_composites(data: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 组合因子与以规模为条件的交互特征。（译注：原文此处称“以规模为条件”，但按上文所述，实际交互项使用美元成交额排名，条件变量是流动性。）
    """Composite factors and size-conditional interaction features."""
    data = data.with_columns(
        ((pl.col("mom_rank_63d") + pl.col("mom_rank_126d") + pl.col("mom_rank_252d")) / 3).alias(
            "momentum_composite"
        ),
        ((1 - pl.col("vol_rank")) * 0.5 + pl.col("liq_rank") * 0.5).alias("quality_composite"),
        ((1 - pl.col("reversal_rank")) * 0.5 + (1 - pl.col("rsi_rank")) * 0.5).alias(
            "contrarian_composite"
        ),
    )
    # 动量–反转之差：高动量与低反转相结合，表示趋势强
    data = data.with_columns(
        (pl.col("momentum_composite") - pl.col("contrarian_composite")).alias("mom_rev_spread")
    )
    # 以流动性为条件的动量
    data = data.with_columns(
        (pl.col("mom_rank_126d") * pl.col("liq_rank")).alias("mom_x_liq"),
        (pl.col("mom_rank_252d") * pl.col("liq_rank")).alias("mom12m_x_liq"),
    )
    return data


# %% [markdown]
# <a id="5-winsorization"></a>
#
# ## 5. 缩尾处理
#
# 如果数据供应商漏调拆股，或价格只有一美分的很小一部分，收益特征中就可能出现数千个百分点的变动。在各特征的第 1 和第 99 百分位截尾，可以保留这些行，同时避免它们决定衡量其余全部数据的尺度。
#
# **百分位数按当天横截面计算。** 若用所有日期估计上下界，边界会部分来自策略尚未到达的日期，甚至包含留出期，并被用于更早的行。这样，某股票在 1994 年被如何截尾就取决于面板在 2017 年的表现。统一边界的尺度也不对：日度横截面宽度并非面板常数。[`02_labels`](02_labels.ipynb) 已直接测得，最平静年份与最动荡年份的横截面离散程度相差超过一倍，故一套界限在危机时几乎截不掉任何值，在平静年代却会切进分布主体。下图用主要动量特征展示这第二种影响。
#
# 图上只使用开发窗口。两条水平界限是反事实参照，因为计算全样本真正的界限正是留出期隔离所禁止的行为，所以这组反事实界限只在开发行上估计。这会低估问题，因为若把留出的两年也纳入，统一界限还会进一步受那两年的数据影响。实际按日期截尾仍应用于文件中的所有行：某天的分位数只读取当天数据，不会越过任何时间边界。
#
# 按日期求百分位同时解决信息泄漏和尺度失配，用的就是横截面排名本身所在的数据框。


# %%
def winsorize_features(
    data: pl.DataFrame,
    feature_cols: list[str],
    lower: float = WINSOR_LOWER,
    upper: float = WINSOR_UPPER,
) -> pl.DataFrame:
    # 中文说明
    # 将各特征截断在其当日分位数内，使边界不会跨越决策日期。
    """Clip each feature at per-date quantiles, so no bound crosses a decision date."""
    present = [c for c in feature_cols if c in data.columns]
    return data.with_columns(
        pl.col(col)
        .clip(
            pl.col(col).quantile(lower).over("timestamp"),
            pl.col(col).quantile(upper).over("timestamp"),
        )
        .alias(col)
        for col in present
    )


# %% [markdown]
# <a id="6-run-feature-pipeline"></a>
#
# ## 6. 运行特征流程
#
# 所有逐股票特征都是在 `SERIES` 上做移位或滚动窗口，按行计数。如果先筛选，计算就会数*合格行*而非交易日：股票若曾跌破门槛，恢复后窗口可能跨过整段不合格时期；跳月动量甚至可能往前追溯 252 个合格行，跨越数年。因此先用完整序列计算个股特征，再应用筛选。[`02_labels`](02_labels.ipynb) 的 B 节从前瞻窗口说明同一道理；这里是向后回看，两种计算对交易日的定义必须一致。
#
# 横截面排名则在筛选后的数据框上计算，因为只有放在策略当日确实可以排序的那批股票中，排名才有含义。

# %%
print("Computing features...")

raw_df = raw_df.pipe(compute_momentum_returns).pipe(compute_volatility_sharpe)
# 显示文字：已完成动量与波动率计算
print("  Momentum and volatility done")

raw_df = raw_df.pipe(compute_oscillators).pipe(compute_trend_distance)
# 显示文字：已完成技术指标计算
print("  Technical indicators done")

raw_df = raw_df.pipe(compute_rolling_liquidity)
# 显示文字：已完成滚动流动性计算
print("  Rolling liquidity done")

# 在两种特征计算之间执行合格性筛选。
df = raw_df.filter(ELIGIBLE)
# 显示文字：`{raw_df.height:,}` 行中有 `{df.height:,}` 行合格，涵盖 `{df['symbol'].n_unique()}` 只股票
print(f"  Eligible: {df.height:,} of {raw_df.height:,} rows, {df['symbol'].n_unique()} stocks")
# 显示文字：其中有 `{raw_df.filter(~pl.col('adv_covered').fill_null(False)).height:,}` 行缺少连续 `{ADV_WINDOW}` 个交易日的成交量数据，因而无法按平均每日成交额进行筛选
print(
    f"  {raw_df.filter(~pl.col('adv_covered').fill_null(False)).height:,} of those rows carry no "
    f"unbroken {ADV_WINDOW}-session volume window and cannot be screened on turnover at all"
)

df = df.pipe(compute_xs_ranks).pipe(compute_xs_liquidity_reversion).pipe(compute_composites)
# 显示文字：已完成横截面排名与组合特征计算
print("  Cross-sectional ranks and composites done")

# %% [markdown]
# <a id="7-select-and-clean-features"></a>
#
# ## 7. 选择并清理特征
#
# 这里有两项处理，单看行数看不出来。
#
# **缺失值应使用 null，但库中的部分振荡指标返回浮点 NaN**，例如平坦窗口上的效率比率或真实波幅可能遇到除零。Polars 区别处理两者：`drop_nulls` 会保留 NaN，汇总时只要遇到它就返回 NaN，而不会跳过该行。真正损失的可能是整个*日期*：`spearmanr` 会传播 NaN，只要当日横截面有一只股票带着它，该特征全横截面的相关系数都会受影响；评分将只在碰巧剩下的日期进行。在此统一把 NaN 转为空值，后面既有的缺失处理才能覆盖这些情况。
#
# **缩尾前先测量边界**，以便下图展示如果在每个横截面上套用同一对水平界限会怎样。两者都只在开发期行上测量；下文说明为何反事实参照不用真正的全样本边界。

# %%
# 不纳入特征的元数据列
metadata_cols = {
    "symbol",
    "timestamp",
    # 原始价格（非平稳）
    "open",
    "high",
    "low",
    "close",
    "volume",
    "adj_close",
    "adj_open",
    "adj_high",
    "adj_low",
    "adj_volume",
    # 派生辅助列
    "dollar_volume",
    "returns",
    "adv_21d",
    "adv_covered",
    "session",
    "_run",
    "amihud_illiq",
    # 公司行动
    "split_ratio",
    "ex-dividend",
}

feature_cols = [c for c in df.columns if c not in metadata_cols]

# 删除关键短回看特征为空的行
essential_cols = ["symbol", "timestamp", "ret_5d", "ret_21d", "vol_21d"]
essential_cols = [c for c in essential_cols if c in df.columns]

output_cols = ["symbol", "timestamp"] + feature_cols
available_cols = [c for c in output_cols if c in df.columns]
output_df = df.select(available_cols).drop_nulls(subset=essential_cols)

# `df` 在特征之外还持有价格列和辅助列，到这里已被新表替代。完整面板上的 `df` 约占八 GB；第 9 节会按日期给评估表分区，而所有仍被引用的旧表继续占内存，笔记本正是在这里达到内存峰值。
del df

_nan_counts = {
    c: int(output_df[c].is_nan().sum())
    for c in feature_cols
    if output_df.schema[c] in (pl.Float32, pl.Float64)
}
_nan_columns = {c: n for c, n in _nan_counts.items() if n}
output_df = output_df.with_columns(
    pl.col(c).fill_nan(None)
    for c in feature_cols
    if output_df.schema[c] in (pl.Float32, pl.Float64)
)
# 显示文字：已在 `{len(_nan_counts)}` 个浮点特征中的 `{len(_nan_columns)}` 个特征内将 NaN 转为 null，共 `{sum(_nan_columns.values()):,}` 个数值：`{sorted(_nan_columns)}`
print(
    f"NaN converted to null in {len(_nan_columns)} of {len(_nan_counts)} float features, "
    f"{sum(_nan_columns.values()):,} values: {sorted(_nan_columns)}"
)

WINSOR_EXAMPLE = "ret_21d"
_winsor_dev = output_df.filter(pl.col("timestamp") < HOLDOUT_START)
per_date_bounds = (
    _winsor_dev.group_by("timestamp")
    .agg(
        pl.col(WINSOR_EXAMPLE).quantile(WINSOR_LOWER).alias("lower"),
        pl.col(WINSOR_EXAMPLE).quantile(WINSOR_UPPER).alias("upper"),
    )
    .sort("timestamp")
)
flat_lower = _winsor_dev[WINSOR_EXAMPLE].quantile(WINSOR_LOWER)
flat_upper = _winsor_dev[WINSOR_EXAMPLE].quantile(WINSOR_UPPER)

# 显示文字：正在按各特征当日横截面进行缩尾……
print("Winsorizing each feature against its own cross-section...")
output_df = winsorize_features(output_df, feature_cols)

# %% [markdown]
# 两条起伏曲线是每个交易日实际缩尾所用的百分位边界；两条水平线则代表若只估计一次，再对所有日期套用会如何。统一边界若在当日界限之外，会几乎截不掉值；若在其以内，则会切入当天横截面分布的主体。两者差距随危机变化，属于状态效应。下方打印最窄和最宽的单日边界跨度，供与统一边界比较。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
ax.plot(per_date_bounds["timestamp"], per_date_bounds["upper"], color=COLORS["blue"], lw=0.7)
ax.plot(per_date_bounds["timestamp"], per_date_bounds["lower"], color=COLORS["blue"], lw=0.7)
ax.fill_between(
    per_date_bounds["timestamp"],
    per_date_bounds["lower"],
    per_date_bounds["upper"],
    color=COLORS["blue"],
    alpha=0.15,
)
for bound in (flat_lower, flat_upper):
    ax.axhline(bound, color=COLORS["copper"], ls="--", lw=1.4)
ax.axhline(0, color=COLORS["neutral"], lw=0.6)
# 显示文字：日期
ax.set_xlabel("Date")
# 显示文字：`{WINSOR_EXAMPLE}` 的缩尾边界
ax.set_ylabel(f"Clip bounds on {WINSOR_EXAMPLE}")
# 显示文字：同一套缩尾边界在平静年份过宽、在危机中过紧
# 显示文字：开发窗口内各日期的第 1 与第 99 百分位数，对照统一的水平界限（虚线）
add_message_title(
    ax,
    "One flat clip bound is too wide in calm years and too tight in crises",
    subtitle="Per-date first and ninety-ninth percentile against a single flat pair (dashed), "
    "development window",
)
# 显示文字：开发期中，一正一负两条起伏曲线分别追踪示例收益的每日上下百分位数。2000 和 2008 年危机前后显著扩张，两次危机之间的平静时段收窄。阴影标示统一边界会保留的区域，两条水平虚线标出该边界。每日曲线在平静期长时间位于其内，危机时则明显突破。
show_with_alt(
    fig,
    "Two ragged lines run across the development window, one above zero and one below, "
    "tracing the per-date upper and lower percentile of the example return. Both widen "
    "sharply around the 2000 and 2008 crises and narrow in the calm stretches between. A "
    "shaded band between them marks the region a single flat pair of clip bounds would "
    "keep, and two dashed horizontal lines draw those flat bounds; the ragged lines spend "
    "long periods well inside them and spike far outside them in the crises.",
)

# 显示文字：`{WINSOR_EXAMPLE}`：统一界限为 `{flat_lower:.4f}` 至 `{flat_upper:.4f}`；每日宽度从 `{(per_date_bounds['upper'] - per_date_bounds['lower']).min():.4f}` 至 `{(per_date_bounds['upper'] - per_date_bounds['lower']).max():.4f}`，中位数 `{(per_date_bounds['upper'] - per_date_bounds['lower']).median():.4f}`，统一宽度为 `{flat_upper - flat_lower:.4f}`
print(
    f"{WINSOR_EXAMPLE}: flat bounds {flat_lower:.4f} to {flat_upper:.4f} | per-date "
    f"width from {(per_date_bounds['upper'] - per_date_bounds['lower']).min():.4f} to "
    f"{(per_date_bounds['upper'] - per_date_bounds['lower']).max():.4f}, median "
    f"{(per_date_bounds['upper'] - per_date_bounds['lower']).median():.4f} against the "
    f"flat {flat_upper - flat_lower:.4f}"
)

# 重命名回顾性收益特征，避免与前瞻标签重名。标签以 ret_1d/ret_5d/ret_21d 表示*前瞻*收益，特征以 ret_5d/ret_21d 表示*历史*收益。直接连接可能无声破坏数据。
ret_renames = {c: f"past_{c}" for c in feature_cols if c.startswith("ret_")}
if ret_renames:
    output_df = output_df.rename(ret_renames)
    feature_cols = [ret_renames.get(c, c) for c in feature_cols]
    # 显示文字：已重命名 `{len(ret_renames)}` 列历史收益（ret_* -> past_ret_*）
    print(f"  Renamed {len(ret_renames)} backward-looking return columns (ret_* -> past_ret_*)")

n_features = len(feature_cols)
# 显示文字：特征：`{n_features}` 项（`{len(output_df):,}` 行，涉及 `{output_df['symbol'].n_unique()}` 个不同的股票代码）
print(
    f"\nFeatures: {n_features} ({len(output_df):,} rows, {output_df['symbol'].n_unique()} symbols)"
)
# 显示文字：日期范围：`{output_df['timestamp'].min()}` 至 `{output_df['timestamp'].max()}`
print(f"Date range: {output_df['timestamp'].min()} to {output_df['timestamp'].max()}")

# 特征类别明细
momentum_feats = [c for c in feature_cols if c.startswith("past_ret_") or c.startswith("mom_")]
vol_feats = [c for c in feature_cols if c.startswith("vol_")]
sharpe_feats = [c for c in feature_cols if c.startswith("sharpe_")]
tech_feats = [
    c
    for c in feature_cols
    if any(c.startswith(p) for p in ["rsi_", "macd", "adx_", "cci_", "stoch_", "natr_"])
]
trend_feats = [
    c
    for c in feature_cols
    if any(c.startswith(p) for p in ["sma_", "ema_", "kama_", "dist_from_52w"])
]
rank_feats = [c for c in feature_cols if "rank" in c]
composite_feats = [c for c in feature_cols if "composite" in c or "spread" in c or "x_liq" in c]
liquidity_feats = [c for c in feature_cols if "liq" in c or "illiq" in c or "volume_ratio" in c]

print("\nFeature breakdown:")
for _family, _members in (
    ("Momentum/returns", momentum_feats),
    ("Volatility", vol_feats),
    ("Sharpe", sharpe_feats),
    ("Technical", tech_feats),
    ("Trend/MA", trend_feats),
    ("Ranks", rank_feats),
    ("Composites/interactions", composite_feats),
    ("Liquidity", liquidity_feats),
):
    print(f"  {_family}: {len(_members)}")

# 矩阵中的每个特征都应有可命名的类别；无法与上述任何前缀匹配的列，在下游也无人能解释。
_unfamilied = sorted(
    set(feature_cols)
    - set(momentum_feats + vol_feats + sharpe_feats + tech_feats)
    - set(trend_feats + rank_feats + composite_feats + liquidity_feats)
)
assert not _unfamilied, f"features in no family: {_unfamilied}"

# %% [markdown]
# <a id="what-the-matrix-is-made-of"></a>
#
# ### 特征矩阵由什么构成
#
# 八类特征旨在表征不同来源的横截面变异，上述计数可看出矩阵偏重哪些类别。这些类别允许重叠，所以计数之和不会等于总列数。例如动量排名既算入“动量与收益”，也算入“排名”。
#
# - **动量与收益**数量最多，这与优势假设一致：Jegadeesh 和 Titman（1993）的跳月构造将中期延续与最近一个月的短期反转分开。
# - **排名与组合**是第二大类。1997 年某个原始动量水平与 2009 年的同一个数，含义可能不同；但在当天横截面内的相对排名具有一致含义，所以可在跨 28 年的样本中使用。
# - **Amihud 非流动性**体现超额收益与可交易性之间的张力：每一美元交易推动价格变化最大的股票，也是建仓时最容易让价格向对自己不利的方向移动的股票。将动量排名与美元成交额排名相乘，让模型能在真正可交易的那部分面板中，对动量赋予不同作用。
# - **技术振荡指标**按构造就与动量有重合。第 9 节实际测量这种重合程度。

# %% [markdown]
# <a id="8-save-features"></a>
#
# ## 8. 保存特征
#
# 除 Parquet 文件外，`write_artifact` 还会在同一目录写出一个文件名相同、另加 `.digest.json` 后缀的小型 JSON 文件，做法与 [`02_labels`](02_labels.ipynb) 写出标签文件时相同。它记录了矩阵的来源，读者日后可以据此确认某项结果使用的是哪一次构建的特征。
#
# 该 JSON 文件记录了根据文件中各数据值计算的哈希、行数、标识每一行的列（此处为股票代码和时间戳）、写出这些数据的笔记本，以及构建这些数据值时所用的每项输入的哈希。价格是唯一的输入。标签要到本次写入之后的第 9 节才会读取，仅用于给特征评分，不参与特征构建。

# %%
output_path = FEATURES_DIR / "financial.parquet"
# 不允许有 NaN 写入产物。某列若含 NaN，它就可能在与其他列不同的一组日期上评分，而下游不会主动指出这一点。
_still_nan = [
    c
    for c in feature_cols
    if output_df.schema[c] in (pl.Float32, pl.Float64) and output_df[c].is_nan().any()
]
assert not _still_nan, f"features reaching the artifact with NaN: {_still_nan}"

record = write_artifact(
    output_df,
    output_path,
    keys=["symbol", "timestamp"],
    written_by="03_financial_features",
    inputs={"market_data": MARKET_DATA_DIGEST},
)
# 显示文字：已将 `{n_features}` 项特征保存至 `{display_path(output_path)}`
print(f"Saved {n_features} features to {display_path(output_path)}")
# 显示文字：financial.parquet：`{record['n_rows']:,}` 行，摘要 `{record['digest']}`
print(f"financial.parquet: {record['n_rows']:,} rows, digest {record['digest']}")
# %% [markdown]
# <a id="9-feature-evaluation"></a>
#
# ## 9. 特征评估
#
# 对照主标签评估每个特征时使用四项统计量。它们各自回答不同的问题，不能相互替代。
#
# - **信息系数**：逐日计算特征与标签的横截面 Spearman 秩相关系数，再对各日结果取平均。这是给排序模型评分所用的指标。
# - **HAC 标准误**：采用 Newey-West 标准误，因为即使标签窗口没有重叠，IC 序列本身也存在自相关。
# - **Benjamini-Hochberg 校正**：面板中有数十个特征同时接受检验，其中一些仅凭偶然就可能达到名义显著性门槛。
# - **两两相关性**：判断哪些特征相似到可以视为同一个特征。
#
# **评估的截止依据是标签窗口的终点**，而非观测日期。留出期开始前一个交易日的观测，其标签要到留出期内才确定。因此，仅按观测日期筛选，看似避开了留出期，实际却读取了留出期的价格。[`02_labels`](02_labels.ipynb) 的 E 节推导的正是这条边界。上面写出的特征文件保留全部合格行，包括留出期的行，因为这条边界约束的是本笔记本读取的数据。后续建模阶段需要留出期特征，以便对留出集进行唯一一次评分；本节评估不得查看这些特征。


# %%
def assign_feature_family(feature_name: str) -> str:
    # 中文说明
    # 将美国股票面板的特征名映射到所属族。
    #
    # 优先匹配组合与交互特征，从而把动量排名的组合归入组合类。之后按原始构造分类，因此相关矩阵对角线上的区块才有明确含义：原始水平与由它生成的排名属于同一族。所有列都应被覆盖，下方会用断言核实。
    """Map feature name to family for US equities panel.

    The blends and the interactions are matched first, so a composite of momentum
    ranks is filed as a composite rather than as momentum. Everything after that is
    the construction the feature comes from, which is what makes a diagonal block of
    the correlation matrix mean anything: a rank and the level it ranks belong to the
    same family. The classification is total, and the cell below asserts it is.
    """
    family_map = [
        (["composite", "quality_", "spread", "_x_liq"], "composite"),
        (["mom_", "ret_", "skip_recent", "cumret"], "momentum"),
        (["rev_", "reversal", "str_"], "reversal"),
        (["vol_", "rv_", "realized", "natr", "range_", "mdd_"], "volatility"),
        (["sharpe_", "risk_adj"], "sharpe"),
        (["rsi", "macd", "adx", "cci", "stoch", "bb_", "aroon"], "technical"),
        (["sma_", "ema_", "kama_", "dist_from_52w", "trend"], "trend"),
        (["liq", "turnover", "volume", "amihud"], "liquidity"),
    ]
    for prefixes, family in family_map:
        if any(p in feature_name.lower() for p in prefixes):
            return family
    return "other"


# 归入“其他”的特征会落到相关热图中没有共同构造的区块，并在按族绘制的图中产生无法解释的条形。
_unfamilied_eval = sorted(f for f in feature_cols if assign_feature_family(f) == "other")
assert not _unfamilied_eval, f"features in no evaluation family: {_unfamilied_eval}"


# %% [markdown]
# <a id="load-labels-join-and-stop-on-the-label-endpoint"></a>
#
# ### 加载标签，连接并按标签实现终点截止
#
# 标签终点是交易日序号比当前大 `PRIMARY_HORIZON` 的那一天，要在该股票自己的序列里查找。这与 [`02_labels`](02_labels.ipynb) 写标签时的构造完全相同，故本笔记本按每个标签真正的实现日期截止。若按下一*行*读取终点，股票只要漏掉一个交易日就会返回较晚日期；若按筛选后的数据框读取，又会变成下一个*合格*交易日，而其合格性取决于决策后发生的事。后一个原因决定了必须在完整价格面板上推导终点。

# %%
_label_col = PRIMARY_LABEL
_label_df = pl.read_parquet(CASE_DIR / "labels" / f"{_label_col}.parquet")


def rows_sessions_ahead(data: pl.DataFrame, horizon: int) -> pl.DataFrame:
    # 中文说明
    # 查找每只股票在 `horizon` 个交易日后的记录，并将键改为窗口开始的交易日。
    """Each stock's row `horizon` sessions later, re-keyed to the session the window opens on."""
    return data.select(
        "symbol",
        (pl.col("session") - horizon).alias("session"),
        pl.col("session").alias("_end_session"),
        pl.col("timestamp").alias("_label_end"),
        pl.col("adj_close").alias("_end_close"),
    )


_panel_ends = (
    raw_df.select("symbol", "timestamp", "session", "adj_close")
    .with_columns((pl.col("session").max().over("symbol") - pl.col("session")).alias("_from_end"))
    .join(rows_sessions_ahead(raw_df, PRIMARY_HORIZON), on=["symbol", "session"], how="left")
)

_joined = output_df.join(_label_df, on=["timestamp", "symbol"], how="inner")
eval_df = (
    _joined.join(
        _panel_ends.select("symbol", "timestamp", "_label_end"),
        on=["symbol", "timestamp"],
        how="left",
    )
    .filter(pl.col("_label_end") < HOLDOUT_START)
    .drop("_label_end")
)
assert eval_df["timestamp"].max() < HOLDOUT_START, "a scored row resolves inside the holdout"

_n_joined = _joined.height
del _joined  # 已由 eval_df 替代，见第 7 节结尾说明

# 显示文字：有 `{_n_joined:,}` 行特征成功连到标签，标签列为 `{_label_col}`
print(f"Feature rows joined to a label: {_n_joined:,}, label column {_label_col}")
# 显示文字：按终点限制后，评估集共 `{eval_df.height:,}` 行，截至 `{eval_df['timestamp'].max()}`；留出期始于 `{HOLDOUT_START}`
print(
    f"Evaluation set after the endpoint restriction: {eval_df.height:,} rows through "
    f"{eval_df['timestamp'].max()}, holdout opens {HOLDOUT_START}"
)

# %% [markdown]
# <a id="reconciling-the-feature-index-against-the-label-index"></a>
#
# ### 核对特征索引与标签索引
#
# 这是第 1 节承诺的核查。对两个方向的残差都必须给出具体原因，并断言没有无法解释的行。仅打印不匹配计数没有核查作用：即使两个阶段按不同价格筛选，也只是打印较大数字后顺利通过；本检查要针对的两项缺陷就分别这样逃过了一轮审查。
#
# 特征行只有在 [`02_labels`](02_labels.ipynb) 没有写出标签时才会缺标签。该笔记本 D 节列出三项具体原因：窗口超出该股票最后一个交易日；窗口应结束的交易日该股票没有观测；窗口两端至少一端缺少价格。下方在与其相同的交易日计数器上复现这三项。遗漏一个原因就难以区分是不是两套筛选真的发生偏离；若用自然日代替交易日，只能近似复现规则。
#
# 当筛选所需的某特征仍为空，即个股序列起始阶段尚在预热时，标签行才可能没有特征行。决定这一点的特征集合是 `essential_cols`，所以按完全相同的条件重新计算被删除的行，无需猜测。

# %%
_feature_orphans = output_df.join(_label_df, on=["timestamp", "symbol"], how="anti").join(
    _panel_ends, on=["symbol", "timestamp"], how="left"
)
_past_last_session = pl.col("_from_end") < PRIMARY_HORIZON
_missed_the_closing_session = ~_past_last_session & pl.col("_end_session").is_null()
_no_price_at_an_end = (
    ~_past_last_session
    & ~_missed_the_closing_session
    & (pl.col("adj_close").is_null() | pl.col("_end_close").is_null())
)
_unexplained_features = _feature_orphans.filter(
    ~(_past_last_session | _missed_the_closing_session | _no_price_at_an_end)
)

_essential_features = [c for c in essential_cols if c not in ("symbol", "timestamp")]
_warmup = raw_df.filter(ELIGIBLE).filter(
    pl.any_horizontal(pl.col(c).is_null() for c in _essential_features)
)
_label_orphans = _label_df.join(output_df, on=["timestamp", "symbol"], how="anti")
_unexplained_labels = _label_orphans.join(
    _warmup.select("symbol", "timestamp"), on=["symbol", "timestamp"], how="anti"
)

# 显示文字：有特征无标签：共 `{_feature_orphans.height:,}` 行，其中 `{_feature_orphans.filter(_past_last_session).height:,}` 行距离股票序列终点不超过 `{PRIMARY_HORIZON}` 个交易日，`{_feature_orphans.filter(_missed_the_closing_session).height:,}` 行在窗口终点当日没有交易，`{_feature_orphans.filter(_no_price_at_an_end).height:,}` 行在窗口一端缺少价格
print(
    f"  features with no label: {_feature_orphans.height:,} — "
    f"{_feature_orphans.filter(_past_last_session).height:,} within {PRIMARY_HORIZON} session(s) "
    f"of the end of a stock's series, "
    f"{_feature_orphans.filter(_missed_the_closing_session).height:,} whose stock did not trade "
    f"on the session that closes the window, "
    f"{_feature_orphans.filter(_no_price_at_an_end).height:,} with no price at an end of it"
)
# 显示文字：有标签无特征：共 `{_label_orphans.height:,}` 行，其中 `{_label_orphans.height - _unexplained_labels.height:,}` 行仍在特征预热期
print(
    f"  labels with no feature: {_label_orphans.height:,} — "
    f"{_label_orphans.height - _unexplained_labels.height:,} still inside the feature warm-up"
)

assert _unexplained_features.height == 0, (
    f"{_unexplained_features.height} feature rows have no label, and none of the three causes "
    "02_labels enumerates explains them. The two stages are screening different universes."
)
assert _unexplained_labels.height == 0, (
    f"{_unexplained_labels.height} label rows have no feature row and are not explained by "
    "the feature warm-up. The two stages are screening different universes."
)
# 显示文字：核对通过：两边都没有无法解释的行
print("  reconciled: no unexplained rows on either side")

# 索引核对是最后一个需要读取完整价格面板及其衍生数据框的步骤。
# 下面的 IC 循环按日期对评估数据框分区，因此此处仍被引用的数据框在笔记本内存占用达到峰值时仍须驻留内存。
del raw_df, _panel_ends, _feature_orphans, _label_orphans, _warmup

# %% [markdown]
# <a id="per-feature-ic-with-a-hac-standard-error"></a>
#
# ### 各特征的 IC 及其 HAC 标准误
#
# 这个循环的两项处理决定了标准误是否有意义。
#
# **按时间顺序遍历日期。** Newey-West 校正使用输入序列的自协方差。如果按分区碰巧返回的顺序拼接序列，时间就会被重新排列，得到的滞后结构也只是这一排列的产物。`partition_by` 不保证返回顺序，因此在进入循环前先对日期键排序。
#
# **最低横截面股票数取各日横截面股票数中位数的一半**，与 [`02_labels`](02_labels.ipynb) 的 G 节相同。仅用几只股票计算的秩相关大多反映噪声，而同一个固定的数量门槛在一百只股票的面板和三千只股票的面板中含义不同。

# %%
ic_results = {}

# 通过对时间轴排序确定处理次序，不依赖分区扫描顺序。
_partitions = eval_df.partition_by("timestamp", as_dict=True)
_dates_in_order = [
    (d,) for d in eval_df.select("timestamp").unique().sort("timestamp")["timestamp"].to_list()
]
assert set(_dates_in_order) == set(_partitions), "the scored dates and the partitions disagree"
_min_cross_section = int(eval_df.group_by("timestamp").len()["len"].median() // 2)
# 显示文字：对 `{len(_dates_in_order):,}` 个日期评分，最小横截面为 `{_min_cross_section:,}` 只股票
print(
    f"Scoring {len(_dates_in_order):,} dates, minimum cross-section {_min_cross_section:,} stocks"
)

ic_series = {}  # 按特征保留，因此下方的稳定性图读取相同数值

for feat in feature_cols:
    ic_vals, ic_dates = [], []
    for _key in _dates_in_order:
        vals = _partitions[_key].select([feat, _label_col]).drop_nulls()
        if len(vals) >= _min_cross_section:
            ic, _ = spearmanr(vals[feat].to_numpy(), vals[_label_col].to_numpy())
            if not np.isnan(ic):
                ic_vals.append(ic)
                ic_dates.append(_key[0])
    if len(ic_vals) >= 20:
        ic_results[feat] = compute_ic_hac_stats(np.array(ic_vals), label_horizon=PRIMARY_HORIZON)
        ic_series[feat] = pl.DataFrame({"timestamp": ic_dates, "ic": ic_vals})

# 显示文字：`{len(feature_cols)}` 个特征中有 `{len(ic_results)}` 个算出了 IC
print(f"IC computed for {len(ic_results)} of {len(feature_cols)} features")
assert ic_results, "no feature carried enough scored dates to compute an IC"

# %% [markdown]
# <a id="bh-fdr-correction-the-hac-effect-and-the-fundamental-laws-two-inputs"></a>
#
# ### BH-FDR 校正、HAC 的影响及主动管理基本定律的两个输入
#
# 有三个量容易混淆，因此分别计算并命名。**FDR 发现数之比**比较 Benjamini–Hochberg 校正前后达到显著性门槛的特征数。两次计数都基于同一组经 HAC 校正的 p 值，因此该比率单独衡量多重检验校正的影响。**HAC 的影响**通过比较 HAC t 统计量与朴素 t 统计量来衡量，反映自相关校正的影响。二者不能相互替代。
#
# **主动管理基本定律** $IR = IC \cdot \sqrt{BR}$ 的两个输入都容易被高估，因此这里分别按其实际含义报告，也不把公式算出的乘积作为可实现的信息比率报告。
#
# *广度*不能用面板中的股票代码总数衡量。这些股票分布在 28 年间，从未全部同时可交易，而 $BR$ 计量的是**每年**的**独立**下注次数。合理的起点是同一时点合格股票的横截面规模。将这个规模乘以调仓频率，只有在每笔下注都独立时才能得到独立下注次数。实际上，同一横截面中的股票共享因子暴露，相邻交易日也会依据同样的慢变信号反复下注。本笔记本没有估计这种依赖程度，因此输出的只是上界的上界。
#
# *预测能力*不能用上述特征中最大的 $|IC|$ 衡量。这个最大值是在测量它的同一样本上挑出来的，因而带有选择效应，会高估该特征在样本外可重复达到的表现。典型特征的 $|IC|$ 更适合作为概括指标。列出最大值只是为了让两者的差距可见。
#
# 发现数之比的两次计数都使用同一组 HAC p 值，因此比率只反映多重检验校正的影响。这里的“名义显著”指尚未对多重检验作校正。比率两侧的每个 p 值都已校正自相关。如果 HAC 与朴素 $|t|$ 之比小于一，说明 HAC 校正增大了标准误。
#
# 一项断言用于检查特征排名是否可比。各特征要相互比较，评分就必须覆盖足够接近的时段。某特征只在一小部分日期上得到评分，说明评分样本不同，不能据此认定信号较弱，它的排名也没有意义。每个特征的 IC 序列都要等自身的滚动窗口填满后才开始，因此覆盖日期数最多和最少的特征之间，差距不会超过整组特征中最长的窗口。断言就采用这个上限，按定义窗口时所用的交易日数计量，而不取样本长度的固定比例。在本面板中，股票在数十年间陆续加入，早期日期的横截面规模对所有特征都未达门槛，因此实际差距远小于上限。在股票全都从同一天开始的较密集面板中，单是最长窗口的特征就会缺少开头一个窗口的评分。两种情况都正常。这项断言仍能捕捉它原本针对的缺陷：在第 7 节进行 NaN 转换前，某特征只在部分日期得到评分，缺少的交易日达数千个，远超一个窗口的长度。

# %%
if ic_results:
    _feat_names = list(ic_results.keys())
    _p_values = [ic_results[f]["p_value"] for f in _feat_names]

    fdr_result = benjamini_hochberg_fdr(_p_values, alpha=FDR_ALPHA, return_details=True)

    eval_summary = pl.DataFrame(
        {
            "feature": _feat_names,
            "family": [assign_feature_family(f) for f in _feat_names],
            "n_dates": [ic_series[f].height for f in _feat_names],
            "ic_mean": [ic_results[f]["mean_ic"] for f in _feat_names],
            "hac_se": [ic_results[f]["hac_se"] for f in _feat_names],
            "hac_tstat": [ic_results[f]["t_stat"] for f in _feat_names],
            "p_value": _p_values,
            "adjusted_p": list(fdr_result["adjusted_p_values"]),
            "significant_fdr05": list(fdr_result["rejected"]),
            "naive_tstat": [ic_results[f]["naive_t_stat"] for f in _feat_names],
        }
    ).sort("ic_mean", descending=True)

    n_significant = int(fdr_result["n_rejected"])
    n_nominal_sig = sum(1 for p in _p_values if p < FDR_ALPHA)
    fdr_discovery_ratio = n_nominal_sig / max(n_significant, 1)
    _t_ratio = (eval_summary["hac_tstat"].abs() / eval_summary["naive_tstat"].abs()).drop_nans()
    hac_t_ratio_median = float(_t_ratio.median())
    n_t_grew = int((_t_ratio > 1).sum())

    _max_warmup = max(*MOMENTUM_HORIZONS, *VOLATILITY_HORIZONS, *MA_HORIZONS)
    _date_floor, _date_ceiling = eval_summary["n_dates"].min(), eval_summary["n_dates"].max()
    _short = (
        eval_summary.filter(pl.col("n_dates") < _date_ceiling - _max_warmup)
        .sort("n_dates")
        .select("feature", "n_dates")
    )
    assert _date_floor >= _date_ceiling - _max_warmup, (
        f"features were scored on {_date_floor:,} to {_date_ceiling:,} dates, a spread the "
        f"{_max_warmup}-session longest window cannot explain, so their ICs are not measured "
        f"on comparable samples. Short of it: {_short.rows()}"
    )

    # 显示文字：检验的特征数：`{len(_feat_names)}`
    print(f"Features tested: {len(_feat_names)}")
    # 显示文字：各特征覆盖日期：共 `{len(_dates_in_order):,}` 个评分日，各自覆盖 `{_date_floor:,}` 至 `{_date_ceiling:,}` 个
    print(
        f"Support per feature: {_date_floor:,} to {_date_ceiling:,} dates of the "
        f"{len(_dates_in_order):,} scored"
    )
    # 显示文字：名义显著（p < `{FDR_ALPHA}`，未作多重校正）：`{n_nominal_sig}`
    print(f"Nominally significant (p < {FDR_ALPHA}, no multiplicity correction): {n_nominal_sig}")
    # 显示文字：错误发现率校正后显著：`{n_significant}`
    print(f"FDR-corrected significant: {n_significant}")
    # 显示文字：FDR 发现数之比：`{fdr_discovery_ratio:.2f}` 倍（仅衡量多重检验校正）
    print(f"FDR discovery ratio: {fdr_discovery_ratio:.2f}x (multiple testing, not HAC)")
    # 显示文字：HAC 对 |t| 的影响：比率中位数 `{hac_t_ratio_median:.3f}`，范围 `{_t_ratio.min():.3f}` 至 `{_t_ratio.max():.3f}`；`{len(_t_ratio)}` 项特征中有 `{n_t_grew}` 项在 HAC 下 |t| 更大
    print(
        f"HAC effect on |t|: median ratio {hac_t_ratio_median:.3f}, "
        f"range {_t_ratio.min():.3f} to {_t_ratio.max():.3f}; "
        f"{n_t_grew} of {len(_t_ratio)} features have a larger |t| under HAC"
    )
    print(eval_summary.select("feature", "family", "ic_mean", "hac_tstat", "significant_fdr05"))

    xs_per_date = eval_df.group_by("timestamp").len()["len"]
    breadth_date = int(xs_per_date.median())
    br_independent = breadth_date * REBALANCES_PER_YEAR
    typical_ic = float(eval_summary["ic_mean"].abs().mean())
    best = eval_summary.sort(pl.col("ic_mean").abs(), descending=True).row(0, named=True)

    # 显示文字：主动管理基本定律的输入：IR = IC x sqrt(BR)
    print("\nFundamental Law inputs, IR = IC x sqrt(BR)")
    # 显示文字：每个决策日的横截面：合格股票数中位数 `{breadth_date:,}` 只（整个样本共有 `{output_df['symbol'].n_unique():,}` 只）
    print(
        f"  cross-section per decision date: median {breadth_date:,} eligible stocks "
        f"(the panel holds {output_df['symbol'].n_unique():,} across the whole sample)"
    )
    # 显示文字：典型特征的 |IC|：基于 `{len(eval_summary)}` 个特征为 `{typical_ic:.4f}`
    print(f"  typical feature |IC|: {typical_ic:.4f} over {len(eval_summary)} features")
    # 显示文字：样本内最大 |IC|：`{abs(best['ic_mean']):.4f}`（`{best['feature']}`），这是 `{len(eval_summary)}` 项中的最大值，不能等同于某信号真实的预测能力
    print(
        f"  largest |IC| in sample: {abs(best['ic_mean']):.4f} ({best['feature']}) "
        f"- a maximum over {len(eval_summary)}, not a signal's skill"
    )
    # 显示文字：如果 `{breadth_date:,}` 只股票 × `{REBALANCES_PER_YEAR}` 次调仓全部是独立决策，广度 BR 将为 `{br_independent:,}`，典型特征对应的信息比率 IR 为 `{typical_ic * np.sqrt(br_independent):.1f}`。
    print(
        f"  if all {breadth_date:,} names x {REBALANCES_PER_YEAR} rebalances were independent "
        f"bets, BR would be {br_independent:,} and the typical feature would imply "
        f"IR {typical_ic * np.sqrt(br_independent):.1f}."
    )
    # 显示文字：实际决策并不独立，本笔记本也未估计所需折减，因此这个数字只是上界的上界，不能据此主张策略可以实现该 IR。
    print(
        "  They are not independent, and this notebook does not estimate the discount, "
        "so that figure is an upper bound on an upper bound and no IR is claimed here."
    )

# %% [markdown]
# <a id="the-twenty-strongest-features-and-which-of-them-clear-the-correction"></a>
#
# ### 排名前二十的特征，以及哪些通过了校正
#
# 保留条形的正负号，因为方向本身就是要辨别的性质：顺向与逆向给股票排序的是不同信号，按幅度排序却可能掩盖方向。每根条形标签为 HAC t 统计量，颜色表示 Benjamini–Hochberg 校正后是否仍拒绝原假设。排名靠前的这二十个全部通过，所以区分它们的是方向，不是显著性。全体中实际有所变化的计数已在上方打印。

# %%
top_20 = eval_summary.sort(pl.col("ic_mean").abs(), descending=True).head(20)

fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=top_20["feature"].to_list(),
        y=top_20["ic_mean"].to_list(),
        marker_color=[
            COLORS["blue"] if sig else COLORS["silver_muted"]
            for sig in top_20["significant_fdr05"].to_list()
        ],
        marker_line=dict(color=COLORS["neutral"], width=0.6),
        text=[f"{t:.1f}" for t in top_20["hac_tstat"].to_list()],
        textposition="outside",
    )
)
# 显示文字：最强特征方向各异，关联幅度却都不大
# 显示文字：特征按信息系数绝对值排列
# 显示文字：平均 IC（Spearman）
fig.update_layout(
    title="The strongest features point in both directions, and none is large",
    xaxis_title="Feature, ordered by the size of its information coefficient",
    yaxis_title="Mean IC (Spearman)",
    xaxis_tickangle=-45,
    height=620,
    margin=dict(b=190),
)
# 显示文字：柱状图列出与下一交易日收益之平均秩相关最强的二十个特征，依关联幅度排序并注明名称。多数条形向零线以下延伸，仅三根向上。相对于坐标轴，所有条形都很短，两种方向上最大的条形长度也相近，说明最强特征方向不一，却没有任何特征具有很大的相关系数。
show_plotly_with_alt(
    fig,
    "A bar chart of the mean rank correlation of each of the twenty strongest features "
    "against the next session's return, ordered by the size of that correlation and "
    "labelled with each feature's name. Most bars hang below the zero line and only three "
    "rise above it. Every bar is short against the axis, and the largest in each direction "
    "are of similar length, so the strongest features disagree on sign without any of them "
    "being large.",
)

# %% [markdown]
# <a id="pairwise-feature-correlation"></a>
#
# ### 特征间的两两相关
#
# 从同一价格序列构建六十多列特征，并不等于有六十多个信号。热图按族排列，对角区块呈现同一构造的不同期限，非对角区块则显示哪两个族在衡量同一事物。每二十个日期抽样一次；在开发面板所有行上计算 Spearman 矩阵需要数小时，对于本图要辨认的区块结构却没有实质增益。

# %%
_sample_dates = eval_df["timestamp"].unique().sort().gather_every(20)
_corr_order = [
    f
    for f, _ in sorted(
        ((c, assign_feature_family(c)) for c in feature_cols), key=lambda p: (p[1], p[0])
    )
]
_corr_data = (
    eval_df.filter(pl.col("timestamp").is_in(_sample_dates))
    .select(_corr_order)
    .to_pandas()
    .corr(method="spearman")
)

high_corr_pairs = [
    (f1, f2, float(_corr_data.iloc[i, j]))
    for i, f1 in enumerate(_corr_data.columns)
    for j, f2 in enumerate(_corr_data.columns)
    if i < j and abs(_corr_data.iloc[i, j]) > REDUNDANT_CORR
]
# 显示文字：从 `{eval_df['timestamp'].n_unique():,}` 个日期抽取 `{len(_sample_dates):,}` 个；相关强度超过 `{REDUNDANT_CORR}` 的特征对有 `{len(high_corr_pairs):,}` 对，总数 `{len(feature_cols) * (len(feature_cols) - 1) // 2:,}` 对
print(
    f"Sampled {len(_sample_dates):,} of {eval_df['timestamp'].n_unique():,} dates | feature pairs "
    f"correlated above {REDUNDANT_CORR}: {len(high_corr_pairs):,} of "
    f"{len(feature_cols) * (len(feature_cols) - 1) // 2:,}"
)

fig = go.Figure(
    data=go.Heatmap(
        z=_corr_data.values,
        x=_corr_data.columns.tolist(),
        y=_corr_data.columns.tolist(),
        colorscale=ml4t_diverging(),
        zmid=0,
        zmin=-1,
        zmax=1,
    )
)
# 显示文字：特征聚成多个区块，因此独立信号数少于特征列数
fig.update_layout(
    title="The features cluster into blocks, so they carry fewer signals than columns",
    height=900,
    width=1000,
    xaxis=dict(tickfont=dict(size=8)),
    yaxis=dict(tickfont=dict(size=8)),
    margin=dict(l=170, b=170),
)
# 显示文字：方形相关系数热图的两轴都将相关构造放在一起，发散色标从正一的绿色到负一的红色。对角线上有几个实绿方块：一个大块涵盖移动平均线、振荡指标、夏普与历史收益；一个较小块涵盖波动率；另一个仅两列，涵盖流动性排名。区块以外大多颜色很淡，几道细红条标出与某块反向移动的列。
show_plotly_with_alt(
    fig,
    "A square correlation heat map over the feature set, with the features on both axes "
    "ordered so that related ones sit together, and a diverging green-to-red colour scale "
    "running from one to minus one. Solid green squares stand along the diagonal: a large "
    "block covering the moving-average, oscillator, Sharpe and past-return columns, a "
    "smaller one over the volatility columns, and a two-column one over the liquidity "
    "ranks. Away from those blocks most of the map is pale, and a few narrow red stripes "
    "mark the columns that move opposite to a block.",
)

# %% [markdown]
# <a id="the-hac-correction-against-the-naive-one"></a>
#
# ### 将 HAC 校正与朴素计算比较

# %%
fig = go.Figure()
_max_t = max(abs(eval_summary["naive_tstat"]).max(), abs(eval_summary["hac_tstat"]).max()) * 1.1
fig.add_trace(
    go.Scatter(
        x=[-_max_t, _max_t],
        y=[-_max_t, _max_t],
        mode="lines",
        line=dict(dash="dash", color=COLORS["neutral"], width=1),
        name="no correction",
        hoverinfo="skip",
    )
)
fig.add_trace(
    go.Scatter(
        x=eval_summary["naive_tstat"].to_list(),
        y=eval_summary["hac_tstat"].to_list(),
        mode="markers",
        text=eval_summary["feature"].to_list(),
        name="feature",
        marker=dict(
            color=[
                COLORS["blue"] if s else COLORS["copper"]
                for s in eval_summary["significant_fdr05"].to_list()
            ],
            size=8,
        ),
    )
)
# 显示文字：校正自相关后，几乎所有特征的 t 统计量都向零靠近
# 显示文字：采用朴素标准误的 t 统计量
# 显示文字：采用 HAC 标准误的 t 统计量
fig.update_layout(
    title="The autocorrelation correction pulls almost every feature toward zero",
    xaxis_title="t-statistic under the naive standard error",
    yaxis_title="t-statistic under the HAC standard error",
    height=500,
)
# 显示文字：散点图对照每个特征用朴素标准误和自相关一致标准误算出的 t 统计量，对角虚线表示两者相等，两轴均有零值参考线。各点按是否通过错误发现率校正着色。点云接近对角线，横跨正负两侧，离原点越远越稀疏。大部分落在对角线靠横轴的一侧，即考虑序列相关后统计量缩小；少量落在另一侧，即统计量反而增大。图上方的输出统计两类各有多少。
show_plotly_with_alt(
    fig,
    "A scatter of each feature's t-statistic computed with the naive standard error "
    "against the same statistic computed with the autocorrelation-consistent one, with a "
    "dashed diagonal marking where the two would agree and reference lines at zero on both "
    "axes, with points shaded by whether the feature survives the false-discovery "
    "correction. The points lie close to the diagonal and span both signs, thinning out "
    "away from the origin. Most sit just inside it, where allowing for serial correlation "
    "has shrunk the statistic; a small number sit just outside, where it has grown "
    "instead. The line above the chart reports how many go each way.",
)

# %% [markdown]
# **解读**
# - 几乎每项特征都落在对角线与横轴之间：朴素统计量为负时在对角线上方，为正时在对角线下方，两种情况下都更接近零。日度 IC 序列的持续性使朴素标准误偏窄，自相关校正在这里发挥了作用。但影响不大，因为不重叠的单交易日收益几乎不引入此类持续性。上方同时给出比率中位数及统计量反而增大的特征数。旁边的 FDR 发现数之比另行衡量多重检验，二者不可替代。
# - 前二十个特征的条形有正有负，且幅度都小，这符合横截面优势的典型形态。因此着色比高度更值得关注：能够在 Benjamini–Hochberg 校正后保持显著才是这里支持的结论，按幅度排第几并不是。
# - 热图沿对角线形成宽大的区块，旁边的输出给出超过冗余阈值的配对数量。矩阵的独立信号少于列数，如何据此筛选则由下游处理。
#
# **主动管理基本定律在这里能支持什么结论？** 这是全书广度最高的案例，$IR = IC \cdot \sqrt{BR}$ 给出了为何值得开发如此微小信息系数的理由。但上面的计算有意停在上界的上界：广度只计*独立*决策，而同一天的股票共享因子暴露，相邻日期又会再次下注相同的慢变信号。笔记本没有估计这些依赖，因此打印的数字只是公式容许的边界，不能当作策略实际收益。下图还展示了这条公式本身说不出的事实：各族对面板的排序方向相反，尚未在它们之间选择的模型会继承这种分歧，并不会直接得到最强成员的力量；最强成员自身的强度在年份间还相差超过一个数量级。广度能放大既定方向，却不会提供方向，也不能让它稳定。

# %% [markdown]
# <a id="what-the-families-are-worth-signed"></a>
#
# ### 从带符号 IC 看各特征族的预测能力
#
# 上文的解读基于一个判断：面板中各特征给出的排序方向并不一致。前二十名图按绝对值排序，无法据此判定这一点。直接的检验方法是在每个特征族内对成员的带符号 IC 求平均。在这里，一个族的均值接近零，并不意味着整个族没有信号，而是其成员的信号方向不一致。尚未选定方向的模型会继承这种分歧，不能直接获得族内最强成员的预测能力。

# %%
family_ic = {}
for feat, stats in ic_results.items():
    family_ic.setdefault(assign_feature_family(feat), []).append(stats["mean_ic"])
family_summary = pl.DataFrame(
    {
        "family": list(family_ic),
        "mean_ic": [float(np.mean(v)) for v in family_ic.values()],
        "n_features": [len(v) for v in family_ic.values()],
    }
).sort("mean_ic")

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.barh(
    family_summary["family"],
    family_summary["mean_ic"],
    color=[
        COLORS["blue"] if v > 0 else COLORS["copper"] for v in family_summary["mean_ic"].to_list()
    ],
)
ax.axvline(0, color=COLORS["neutral"], lw=0.8)
# 显示文字：相对于 `{_label_col}` 的平均带符号 IC
ax.set_xlabel(f"Mean signed IC against {_label_col}")
# 显示文字：各族的预测方向不同，负向一侧幅度更大
# 显示文字：每个族所有成员的带符号信息系数均值
add_message_title(
    ax,
    "The families split on direction, and the negative side is the larger",
    subtitle="Mean of the signed information coefficients of each family's members",
)
# 显示文字：水平条形图每个特征族一行，表示该族成员与未来一天收益的带符号 IC 均值，竖线表示零值。组合、流动性与夏普三个族向零的右侧延伸，用深色标出；其余五个族向左，用铜色标出，以反转和波动率族最突出。负向的最长条形比正向的最长条形离零更远。
show_with_alt(
    fig,
    "A horizontal bar for each feature family, giving the mean signed information "
    "coefficient of its members against the one-day forward return, with a vertical line "
    "at zero. Three families - composite, liquidity and sharpe - extend to the right of "
    "zero and are shaded dark; the remaining five, led by reversal and volatility, extend "
    "to the left and are shaded copper. The longest bars on the negative side reach "
    "further from zero than the longest on the positive side.",
)

print(family_summary)
# 显示文字：全部 `{len(ic_results)}` 项特征的带符号均值为 `{float(np.mean([s['mean_ic'] for s in ic_results.values()])):+.5f}`，对应的 IC 绝对值均值为 `{typical_ic:.5f}`
print(
    f"  signed mean across all {len(ic_results)} features "
    f"{float(np.mean([s['mean_ic'] for s in ic_results.values()])):+.5f}, against a mean "
    f"absolute IC of {typical_ic:.5f}"
)

# %% [markdown]
# <a id="how-stable-the-strongest-feature-is"></a>
#
# ### 最强特征有多稳定
#
# 用一个数字概括 26 年样本，无法说明某一具体时段是否值得交易。最省事的检查，是对前述统计使用的每日 IC 序列按年求均值。由此可区分总体均值无法辨别的两件事：效应方向是否保持，以及幅度是否保持。两者可以独立失效，“符号稳定”仅指前者。
#
# 柱状图的起始日期晚于面板。因为只有合格横截面达到上述最低规模后才对一个日期评分，而面板最初几年未达到门槛。

# %%
_strongest = best["feature"]
annual_ic = (
    ic_series[_strongest]
    .with_columns(pl.col("timestamp").dt.year().alias("year"))
    .group_by("year")
    .agg(pl.col("ic").mean())
    .sort("year")
)
_full_sample = float(ic_series[_strongest]["ic"].mean())

fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
ax.bar(
    annual_ic["year"],
    annual_ic["ic"],
    color=[COLORS["blue"] if v > 0 else COLORS["copper"] for v in annual_ic["ic"].to_list()],
    width=0.7,
)
# 显示文字：全样本均值
ax.axhline(_full_sample, color=COLORS["amber"], ls="--", lw=1.4, label="full-sample mean")
ax.axhline(0, color=COLORS["neutral"], lw=0.8)
ax.set_xticks(annual_ic["year"].to_list()[::4])
# 显示文字：年份
ax.set_xlabel("Year")
# 显示文字：`{_strongest}` 的平均 IC
ax.set_ylabel(f"Mean IC of {_strongest}")
ax.legend(frameon=False, fontsize=8, loc="lower right")
# 显示文字：最强特征的年际符号稳定，但幅度不稳定
# 显示文字：构成全样本均值的日度信息系数，按年取平均
add_message_title(
    ax,
    "The strongest feature holds its sign between years but not its size",
    subtitle="Annual mean of the daily information coefficient behind its full-sample average",
)
# 显示文字：每年一根柱子，表示最强特征的日度 IC 年均值。所有柱子都低于零线，符号从未改变；但绝对长度相差超过一个数量级。早期年份的柱子向下伸得很远，较晚年份较短。水平虚线为全样本均值，柱子分布在虚线两侧。
show_with_alt(
    fig,
    "One bar per year giving the mean daily information coefficient of the strongest "
    "feature. Every bar hangs below the zero line, so the sign never changes, but their "
    "lengths vary by more than an order of magnitude: the earliest years reach far down "
    "the axis and the later ones are short. A dashed horizontal line marks the "
    "full-sample mean, and the bars sit on both sides of it.",
)

_negative_years = int((annual_ic["ic"] < 0).sum())
_by_size = annual_ic["ic"].abs()
# 显示文字：`{_strongest}`：全样本平均 IC 为 `{_full_sample:+.5f}`；年度均值从 `{annual_ic['ic'].min():+.4f}` 至 `{annual_ic['ic'].max():+.4f}`，`{annual_ic.height}` 年中有 `{_negative_years}` 年为负，幅度最大的年份是最小年份的 `{_by_size.max() / _by_size.min():.0f}` 倍
print(
    f"{_strongest}: full-sample mean IC {_full_sample:+.5f} | annual means from "
    f"{annual_ic['ic'].min():+.4f} to {annual_ic['ic'].max():+.4f}, negative in "
    f"{_negative_years} of {annual_ic.height} years, and the largest year is "
    f"{_by_size.max() / _by_size.min():.0f}x the smallest"
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# 1. **先计算个股窗口，再筛选股票，最后计算横截面排名。** 按股票代码进行的移位和滚动窗口计算都按行计数，因此要使用完整价格序列。横截面排名则要以当天有资格参与排序的股票为参照，因此要在筛选后的面板上计算。[`02_labels`](02_labels.ipynb) 出于同一原因采用相同的筛选条件。
# 2. **按当日横截面缩尾。** 用全样本的所有日期估计缩尾界限，会用到当时尚未发生的数据。不同市场状态下，面板的横截面离散程度可相差一倍以上，因此统一的缩尾区间在几乎所有日期都宽窄失当。
# 3. **按标签窗口的终点确定特征评估的截止位置。** 开发期最后一个交易日的标签要到留出期内才能确定。仅按观测日期筛选，看似避开了留出期，实际仍会读取留出期的价格。
# 4. **先将 IC 序列按日期排序，再做校正。** Newey-West 标准误使用输入序列的自协方差。`partition_by` 不保证分组的返回顺序，省略排序就可能打乱时间次序，使校正依据错误的滞后关系。
# 5. **多重检验校正与自相关校正衡量不同的量。** 前者比较多重检验校正前后达到显著性门槛的特征数，以衡量同时检验多个特征对显著发现数的影响。后者衡量对单个特征的 IC 序列自身的持续性作出调整后，其检验统计量还剩多大。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 所有特征均由价格数据衍生，没有使用基本面、持股或文本数据。
# - 各特征族因构造方式而高度相关。本笔记本衡量这种相关性，特征筛选留到下游进行。
# - 这里依据主动管理基本定律算出的是上界的上界，因为计算中没有估计各笔下注之间的依赖程度。
#
# **下一步**：[`04_model_based_features`](04_model_based_features.ipynb) 拟合的特征依赖于从数据中估计的参数。这些参数按预定日程重新估计，特征值无法仅凭闭式公式直接算出。该笔记本将这些特征写入单独的矩阵，建模阶段加载数据集时再连接两份矩阵。
