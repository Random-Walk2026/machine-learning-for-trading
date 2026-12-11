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
# <a id="etfs-feature-engineering"></a>
#
# # ETF：特征工程
#
# 这里每个模型都要借助这张矩阵观察市场。现在能计算什么，限定了后续有机会学到什么。设计每个特征时都要问：在决定仓位的那一刻，哪些观测已经出现，它们如何被转换成这个特征？
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 在编写计算代码前，说明特征的时间约定，包括回看长度与信息滞后。
# - 计算只读取决策时间戳或更早观测的历史统计量与截面统计量；输入当时尚不可用时，明确声明滞后。
# - 通过移除较晚日期后特征值不变，区分滚动历史统计量与在全样本上拟合的变换。
# - 在模型接触数据前，检查特征的尺度、离散程度、冗余和衰减。
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 对应章节、准备工作与产物
#
# 第 8 章第 8.1–8.6 节。通过 `load_etfs()` 读取经拆股及股息复权的日线，通过 `load_macro()` 读取美国国债固定期限利率序列，同时读取 [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 生成的可交易资格表 `eligibility.csv` 和 `config/setup.yaml`。写出 `features/financial.parquet` 及其配套的 `.digest.json`，供 [`05_evaluation`](05_evaluation.ipynb) 逐折检验预测能力。[`04_model_based_features`](04_model_based_features.ipynb) 用相同的价格构建另一张矩阵，其特征本身就是模型输出。`05_evaluation` 将两组特征一同评估。

# %%
# 中文说明
# ETF：特征工程。
"""ETFs: Feature Engineering."""

import logging
from datetime import date

import polars as pl
import yaml
from ml4t.engineer.features.momentum import adx, aroon, cci, macd, rsi, stochastic
from ml4t.engineer.features.regime import choppiness_index, hurst_exponent
from ml4t.engineer.features.trend import ema, sma
from ml4t.engineer.features.volatility import bollinger_bands, natr
from ml4t.engineer.features.volume import obv

from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.artifact_quality import (
    label_universe,
    quality_report,
    render_quality_report,
)
from case_studies.utils.feature_engineering import (
    EPS,
    assert_values_agree,
    assign_families,
    clip_within_date,
    cross_sectional_percentile,
    drawdown_block,
    families_from_config,
    family_coverage,
    momentum_volatility_block,
    plot_coverage_through_time,
    plot_cross_sectional_dispersion,
    plot_feature_distributions,
    plot_persistence,
    plot_redundancy_clusters,
    plot_timing_contract,
    register_frame,
    rolling_zscore,
    trailing_volume_ratio,
    warmup_audit,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_etfs, load_macro
from utils.artifact_specs import resolve_label_horizon
from utils.paths import display_path, get_case_study_dir

apply_notebook_warning_policy()
logging.disable(logging.INFO)

CASE_DIR = get_case_study_dir("etfs")
FEATURES_DIR = CASE_DIR / "features"

# %% [markdown]
# 样本起始日作为参数，因此无需修改笔记本就能用较短窗口重建矩阵；不设置则读取完整历史。

# %% tags=["parameters"]
START_DATE = None

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 所有窗口、需计算排名的特征清单、市场状态阈值、决策期限及留出边界均在 `config/setup.yaml` 中声明，并在此绑定。若笔记本自行另设一个值，就会让本来统一读取的设置出现第二种定义。决策期限决定持续性图至少要观察多远：一个特征的排序至少应维持一个决策周期，策略才能按该频率使用它。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
FAMILIES = families_from_config(setup)
WINDOWS = setup["features"]["windows"]
OSCILLATORS = setup["features"]["oscillators"]
STATE = setup["features"]["state"]
RANKED = setup["features"]["ranked"]
REGIME_THRESHOLD = setup["features"]["regime_threshold"]
MACRO_LAG_DAYS = setup["modeling"]["latent_factors"]["macro_context"]["availability_lag_days"]
DECISION_CYCLE = int(resolve_label_horizon("etfs", setup["labels"]["primary"], setup).rstrip("Dd"))
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])

# 显示文字：已声明 `{len(FAMILIES)}` 类特征，各有自己的回看长度及信息滞后
print(f"{len(FAMILIES)} feature families are declared, each with its own lookback and lag")
# 显示文字：每 `{DECISION_CYCLE}` 个交易日重新决定仓位，特征的排序应维持相应时长，才适用于这一频率
print(
    f"Positions are re-decided every {DECISION_CYCLE} sessions, so a feature has to hold its "
    f"ordering that long to be usable at this cadence"
)
# 显示文字：自 `{HOLDOUT_START}` 起的日期属于留出期；D.3 会排除这些日期重建矩阵，逐值比较两个版本
print(
    f"Dates from {HOLDOUT_START} onward are the holdout; D.3 rebuilds the matrix without them "
    f"and compares the two builds value by value"
)

# %% [markdown]
# <a id="a-what-the-thesis-says-should-carry-information"></a>
#
# ## A. 策略假设认为哪些信息有用
#
# 假设针对截面排序及其持续性：在涵盖股票、债券、商品和货币的高流动性 ETF 中，过去相对其他 ETF 升幅较大的基金在随后一个月有望继续领先。由此引出三点。
#
# 排名依据是历史相对表现，所以矩阵使用八个期限的收益与风险调整收益。动量效应出现在哪个期限，是实证问题。六个月和十二个月的动量窗口都另行计算跳过最近一个月的版本，因为最近一个月可能反转，而更早的走势则延续。
#
# **条件信息**来自市场状态。只有不同资产之间表现分化，跨资产轮动才有发挥空间，因此矩阵还包括波动率、回撤、趋势强度、股债相关性及收益率曲线形态。这组信息不直接将基金相互排名，而是刻画形成排名时的市场环境。特征登记表的 `role` 列记录了这些角色，无法仅靠断言从数值本身还原。
#
# 特征的**表示方式**与所测量的量同样重要。原始收益的分布会随各期波动率漂移，因此 `config/setup.yaml` 声明需排名的三项特征——六个月收益、其风险调整版本以及三个月波动率——除原值外还保留截面百分位，使不同日期的数值具有可比性。
#
# 特征登记表在 `config/setup.yaml` 声明，每个特征族一行，列出读取的输入、回看长度及可用滞后。`lag` 等于零，表示决策时输入已经可见。本例在收盘决策、次日开盘执行，因此所有由价格推导的特征族均为零滞后。唯一例外是收益率曲线，滞后一个交易日：标记为 t 的国债观测从 t+1 的收盘时刻起才允许使用，这就是 `config/setup.yaml` 规定的宏观政策。因此它单独作为一个特征族，不与直接读价格的跨资产相关性合并。

# %%
register_frame(FAMILIES).select(
    ["family", "role", "inputs", "lookback (bars)", "lag (bars)", "frame"]
)

# %% [markdown]
# <a id="b-inputs-and-their-observability"></a>
#
# ## B. 输入及其何时可得
#
# 一共三类输入。日线已做拆股和股息复权，所以历史收益不会因公司行动而人为跳变。可交易资格表由 [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 按基金与年份生成，根据上一年的平均成交额，决定基金在当年是否合资格。这意味着 2019 年才上市的基金不可能出现在 2011 年的排名中。第三类是 10 年期减 2 年期美国国债利差，也是唯一在决策时尚不可用的输入，C.4 将说明其处理方式。

# %%
prices = (
    load_etfs()
    .select(["symbol", "timestamp", "open", "high", "low", "close", "volume"])
    .sort(["symbol", "timestamp"])
)
if START_DATE is not None:
    prices = prices.filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())

eligibility = pl.read_csv(CASE_DIR / "eligibility.csv")
yield_curve = (
    load_macro()
    .select("timestamp", ((pl.col("dgs10") - pl.col("dgs2")) / 100).alias("slope"))
    .drop_nulls()
    .sort("timestamp")
)
# 显示文字：`{len(prices):,}` 根日线，覆盖 `{len(setup['universe']['assets'])}` 只预设基金中的 `{prices['symbol'].n_unique()}` 只，日期自 `{prices['timestamp'].min()}` 至 `{prices['timestamp'].max()}`
print(
    f"{len(prices):,} daily bars covering {prices['symbol'].n_unique()} of the "
    f"{len(setup['universe']['assets'])} declared funds, {prices['timestamp'].min()} to "
    f"{prices['timestamp'].max()}"
)
# 显示文字：可交易资格门槛共纳入 `{len(eligibility):,}` 个基金—年份组合
print(f"The tradability gate admits {len(eligibility):,} fund-years")
# 显示文字：国债利差有 `{len(yield_curve):,}` 行，自 `{yield_curve['timestamp'].min()}` 至 `{yield_curve['timestamp'].max()}` 每个日历日一行，周末及节假日沿用上次发布值
print(
    f"The Treasury spread carries {len(yield_curve):,} rows, one per calendar day from "
    f"{yield_curve['timestamp'].min()} to {yield_curve['timestamp'].max()}, repeating the last "
    f"published value on weekends and holidays"
)

# %% [markdown]
# 最长窗口为 252 个交易日，约一个交易年，因此一只基金有多长历史，决定它何时开始产生相应特征。按首根日线所在年份把基金分组，就能找出约束最明显之处。注意区分两类：开头就在样本中的基金在第一年内填满全部窗口，此后不再缺少历史；后来每次只新增少数基金，它们各自在第一年会有长窗口特征空值。这些零星的新加入者解释了 F1 图中覆盖率的下探、第 E 节空值政策排掉的部分，也解释了特征矩阵为何比价格历史晚约一年开始。

# %%
prices.group_by("symbol").agg(
    pl.col("timestamp").min().alias("first"), pl.len().alias("sessions")
).with_columns(pl.col("first").dt.year().alias("first traded")).group_by("first traded").agg(
    pl.len().alias("funds"),
    pl.col("sessions").min().alias("fewest sessions"),
    pl.col("sessions").median().cast(pl.Int32).alias("median sessions"),
).sort("first traded")

# %% [markdown]
# <a id="c-feature-construction-one-subsection-per-family"></a>
#
# ## C. 分特征族构建
#
# <a id="c1-momentum-volatility-and-their-differences"></a>
#
# ### C.1 动量、波动率及其跨期限差异
#
# 历史收益、波动率和风险调整收益的基础模块来自 `case_studies/utils`，与其他面板案例共享。因此 `ret_126d` 在各处采用相同构造和相同的分母保护。此处只保留本标的池特有的计算：跳过近期的窗口、不同期限的差分、短期与长期波动率之比。跳过近期的两个特征，其窗口起点和排除的区段都用 `config/setup.yaml` 定义的每月交易日数换算，确保“排除一个月”与窗口的月份尺度一致。


# %%
def momentum_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 共享的历史窗口模块，以及本案例在此基础上构造的差值。
    """The shared trailing block, plus the differences this case study builds on it."""
    df = momentum_volatility_block(
        df,
        entity="symbol",
        return_windows=WINDOWS["momentum"],
        volatility_windows=WINDOWS["volatility"],
    )
    month = WINDOWS["skip_recent"]
    held = pl.col("close").shift(month).over("symbol")
    return df.with_columns(
        (held / pl.col("close").shift(12 * month).over("symbol").clip(lower_bound=EPS) - 1).alias(
            "skip_recent_12_1"
        ),
        (held / pl.col("close").shift(6 * month).over("symbol").clip(lower_bound=EPS) - 1).alias(
            "skip_recent_6_1"
        ),
        (pl.col("ret_21d") - pl.col("ret_63d")).alias("mom_accel_short"),
        (pl.col("ret_63d") - pl.col("ret_126d")).alias("mom_accel_medium"),
        (pl.col("ret_126d") - pl.col("ret_252d")).alias("mom_accel_long"),
        (pl.col("vol_21d") / pl.col("vol_63d").clip(lower_bound=EPS)).alias("vol_ratio_short"),
        (pl.col("vol_63d") / pl.col("vol_126d").clip(lower_bound=EPS)).alias("vol_ratio_medium"),
    )


# %% [markdown]
# <a id="c2-oscillators-trend-ratios-and-range"></a>
#
# ### C.2 振荡指标、趋势比率与价格振幅
#
# 本模块的每项特征都将单只基金当前价格与其近期走势比较。指标分成四组，解读矩阵前先要了解各组衡量什么。
#
# **价格在近期区间中的位置。** 相对强弱指标（RSI）比较窗口内收涨与收跌的变动幅度，取值范围为 0 至 100，50 表示涨跌力度相当。随机指标在同一尺度上表示收盘价位于窗口最低价与最高价之间的什么位置。商品通道指数（CCI）不设上下界：它计算当日高、低、收盘价均值与其窗口均值的差，按窗口内的平均偏差标准化。第四项是布林带 %B，本篇用上下轨自行构造：0 对应收盘价窗口均值以下两个标准差，1 对应均值以上两个标准差，数值反映收盘价在两轨之间的位置。
#
# **价格趋势有多强。** 平均趋向指数（ADX）衡量相邻交易日之间的变动多大程度上沿同一方向、而非来回波动。指标本身不判断方向，只区分趋势与盘整。Aroon 衡量窗口的最高价和最低价距今有多久，两者相减，若高点更近则为正。指数平滑移动平均线的收敛与发散指标（MACD）取收盘价快、慢两条指数均线之差，行情加速时差值扩大，转向时穿过零点。
#
# **净位移有多远，过程中又走了多长的路。** 归一化平均真实波幅按价格百分比表示典型交易日的高低振幅，并计入隔夜跳空，因此不同价格水平的基金可以比较。震荡指数将逐日真实波幅之和除以整个窗口的价格区间：绕了很远却回到起点附近时读数高，沿直线移动时读数低。Hurst 指数考察区间延长时，波动尺度的增长比独立增量情形快还是慢。高于二分之一表示走势较可能延续，低于二分之一表示更可能反转，随机游走则为二分之一。估计时要在多种区间长度下比较累积变动的极差与离散程度，因此所需窗口比本组其余指标长数倍。
#
# **价格与自身均线的相对位置。** 收盘价分别除以 50 日及 200 日简单均线，以及 26 日指数均线。大于一表示基金在相应均线之上交易。用比值表示，与真实波幅按价格归一化的道理相同，能跨基金比较。
#
# 上述指标都来自 `ml4t.engineer.features`。不同实现使用同一振荡指标名称却得出不同数字，往往是因为内部平滑约定不同，例如对同样一组涨幅使用 Wilder 递推平均或简单移动平均。共享实现，才能使 `rsi_14` 在全部九个案例中含义一致。


# %%
def oscillator_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 有界振荡指标、均线比率、归一化振幅及衡量市场状态的指数。
    """Bounded oscillators, moving-average ratios, normalized range and regime exponents."""
    adx_p, stoch_p, aroon_p = OSCILLATORS["adx"], OSCILLATORS["stochastic"], OSCILLATORS["aroon"]
    natr_p, chop_p, hurst_p = OSCILLATORS["natr"], OSCILLATORS["choppiness"], OSCILLATORS["hurst"]
    ema_p, bb_p = OSCILLATORS["ema"], OSCILLATORS["bollinger"]
    df = df.with_columns(
        *[rsi("close", period=p).over("symbol").alias(f"rsi_{p}") for p in OSCILLATORS["rsi"]],
        macd("close", fast_period=OSCILLATORS["macd_fast"], slow_period=OSCILLATORS["macd_slow"])
        .over("symbol")
        .alias("macd_line"),
        adx("high", "low", "close", period=adx_p).over("symbol").alias(f"adx_{adx_p}"),
        *[
            cci("high", "low", "close", period=p).over("symbol").alias(f"cci_{p}")
            for p in OSCILLATORS["cci"]
        ],
        stochastic("high", "low", "close", fastk_period=stoch_p).over("symbol").alias("stoch_k"),
        aroon("high", "low", timeperiod=aroon_p).over("symbol").alias("_aroon"),
        natr("high", "low", "close", period=natr_p).over("symbol").alias(f"natr_{natr_p}"),
        choppiness_index("high", "low", "close", period=chop_p)
        .over("symbol")
        .alias(f"chop_{chop_p}"),
        hurst_exponent("close", period=hurst_p).over("symbol").alias(f"hurst_{hurst_p}"),
        *[
            (pl.col("close") / sma("close", period=p).over("symbol")).alias(f"sma_ratio_{p}")
            for p in OSCILLATORS["sma"]
        ],
        (pl.col("close") / ema("close", period=ema_p).over("symbol")).alias(f"ema_ratio_{ema_p}"),
        bollinger_bands("close", period=bb_p).over("symbol").alias("_bb"),
    )
    band = pl.col("_bb").struct.field("upper") - pl.col("_bb").struct.field("lower")
    return df.with_columns(
        (pl.col("_aroon").struct.field("up") - pl.col("_aroon").struct.field("down")).alias(
            "aroon_diff"
        ),
        pl.when(band > 0)
        .then((pl.col("close") - pl.col("_bb").struct.field("lower")) / band)
        .alias(f"bb_pctb_{bb_p}"),
    ).drop(["_aroon", "_bb"])


# %% [markdown]
# <a id="c3-drawdown-volume-and-distance-from-extremes"></a>
#
# ### C.3 回撤、成交量及距价格极值的距离
#
# `max_dd_63d` 表示当前价格距过去一个季度最高收盘价的相对差距，创出新高时为零，否则为负。它是*当前*回撤，与窗口中曾出现过的最大跌幅是两个统计量。
#
# 能量潮指标（OBV）是累计量：收涨时加上当日成交股数，收跌时扣除。买方压力占优时通常上升，卖方压力占优时则下降。累计值本身取决于基金已交易多久、交易量多大，单看没有意义。因此使用其相对历史均值的距离，以滚动标准差为单位表达，以便跨基金和跨日期比较。
#
# 最后两项直接使用 52 周价格极值：收盘价除以过去一年的最高收盘价，在创新高时为一，低于新高时下降；收盘价除以最低收盘价，在创新低时为一，之后可以上升。旁边还列出过去一季收涨交易日的比例，换一种不依赖极值的方法衡量走势。
#
# 相对成交量等于当日成交量除以自身历史均量，也在这个逐基金模块计算。C.7 会解释为何要在同一日期内才截断极端值。


# %%
def drawdown_and_extremes(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 回撤、能量潮及价格在 52 周区间的位置。
    """Drawdown, on-balance volume and position in the 52-week range."""
    obv_w, share_w, range_w = STATE["obv_zscore"], STATE["positive_share"], STATE["extremes"]
    df = drawdown_block(df, entity="symbol", windows=WINDOWS["drawdown"])
    df = df.with_columns(obv("close", "volume").over("symbol").alias("_obv"))
    return df.with_columns(
        rolling_zscore("_obv", obv_w, "symbol").alias(f"obv_zscore_{obv_w}d"),
        (pl.col("log_return") > 0)
        .cast(pl.Float64)
        .rolling_mean(share_w)
        .over("symbol")
        .alias(f"pct_positive_{share_w}d"),
        (
            pl.col("close")
            / pl.col("close").rolling_max(range_w).over("symbol").clip(lower_bound=EPS)
        ).alias("dist_52w_high"),
        (
            pl.col("close")
            / pl.col("close").rolling_min(range_w).over("symbol").clip(lower_bound=EPS)
        ).alias("dist_52w_low"),
    ).drop("_obv")


# %% [markdown]
# <a id="c4-cross-asset-state-and-macro-state"></a>
#
# ### C.4 跨资产状态与宏观状态
#
# SPY 与 TLT 的相关性、收益率曲线斜率都是每天一个数值，各只 ETF 共用。滚动窗口依赖行顺序，因此构建配对并连接后须重新排序。收益率曲线则按时间向后查找最近可用数据，使市场假日延用上一交易日的利差，绝不引用之后的观测。


# %%
def equity_bond_correlation(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # SPY 与 TLT 历史收益的滚动相关，每个日期一行。
    """The trailing SPY-TLT return correlation, one row per date."""
    corr_w = STATE["correlation"]
    return (
        df.filter(pl.col("symbol") == "SPY")
        .select("timestamp", pl.col("log_return").alias("_spy"))
        .join(
            df.filter(pl.col("symbol") == "TLT").select(
                "timestamp", pl.col("log_return").alias("_tlt")
            ),
            on="timestamp",
            how="inner",
        )
        .sort("timestamp")
        .select(
            "timestamp",
            pl.rolling_corr(pl.col("_spy"), pl.col("_tlt"), window_size=corr_w).alias(
                f"corr_spy_tlt_{corr_w}d"
            ),
        )
    )


# %% [markdown]
# 国债利差是唯一在作出决策时尚未发布的输入：描述某一日的数值在该日结束后才公布，当天收盘时无法读取。`config/setup.yaml` 声明宏观数据政策 `alfred_initial_release_close_lagged`，规定数值发布后需再等多久才能进入决策。每项数据的时间戳会重新标为可读日期。F4 展示两者之间的时差，这是登记表中唯一有这种时差的特征族。
#
# 更新时间戳后，先把序列缩至交易日历，再计算 z 分数的窗口。登记表的回看长度都以交易日计，而国债表包含每个日历日；若在缩减前滚动，就会把周末也计入窗口。


# %%
def yield_curve_state(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 按交易日历计算的曲线水平、市场状态标记和滚动 z 分数。
    """Curve level, regime flag and trailing z-score, on the session calendar."""
    zscore_w = STATE["curve_zscore"]
    available = yield_curve.select(
        pl.col("timestamp").dt.offset_by(f"{MACRO_LAG_DAYS}d"), "slope"
    ).sort("timestamp")
    return (
        df.select("timestamp")
        .unique()
        .sort("timestamp")
        .join_asof(available, on="timestamp", strategy="backward")
        .select(
            "timestamp",
            pl.when(pl.col("slope") > REGIME_THRESHOLD).then(1).otherwise(0).alias("regime"),
            pl.col("slope").alias("yield_curve_slope"),
            (
                (pl.col("slope") - pl.col("slope").rolling_mean(zscore_w))
                / pl.col("slope").rolling_std(zscore_w).clip(lower_bound=EPS)
            ).alias("yield_curve_zscore"),
        )
    )


# %% [markdown]
# 两张状态表都是每日一行，因此可用左连接把它们分别复制到当日每只交易中的 ETF 上，面板行数不变。


# %%
def regime_and_state(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 将股债相关性与收益率曲线状态广播到每一行。
    """Equity-bond correlation and yield-curve state, broadcast to every row."""
    return (
        df.join(equity_bond_correlation(df), on="timestamp", how="left")
        .join(yield_curve_state(df), on="timestamp", how="left")
        .sort(["symbol", "timestamp"])
    )


# %% [markdown]
# <a id="c5-the-tradability-gate"></a>
#
# ### C.5 可交易资格门槛
#
# `01_feasibility_analysis` 已逐个基金—年份判定哪些 ETF 的交易量足以纳入排名。这里按各行所属日历年份作半连接，只过滤而不会复制行。


# %%
def gate_to_eligible(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 在任何排名之前，丢弃按年度可交易门槛排除的行。
    """Drop the rows the annual tradability gate excludes, before anything ranks them."""
    return (
        df.with_columns(pl.col("timestamp").dt.year().alias("_year"))
        .join(
            eligibility.select("symbol", pl.col("eligible_year").alias("_year")),
            on=["symbol", "_year"],
            how="semi",
        )
        .drop("_year")
    )


# %% [markdown]
# <a id="c6-what-is-computable-before-the-gate"></a>
#
# ### C.6 应在资格筛选前计算什么
#
# 前四个模块都不依赖合资格截面：三个使用单只基金自身历史，第四个使用两只特定基金及国债序列，生成每日共用的状态数值。所以它们先在每只 ETF 的全部日线上计算，再用门槛删行。相对成交量同理：其滚动均量需要读取全部历史日线；否则，新进入标的池的基金只会以最初几天的合资格成交量为分母，时隔一段时间后重新进入的基金还会跨越缺口取平均。


# %%
def per_entity_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 资格筛选前可计算的全部内容：逐基金历史特征及每天共享的状态。
    """Everything computable before the gate: per-fund history plus the broadcast state."""
    return (
        df.pipe(momentum_features)
        .pipe(oscillator_features)
        .pipe(drawdown_and_extremes)
        .pipe(regime_and_state)
        .pipe(trailing_volume_ratio, entity="symbol", windows=WINDOWS["volume"])
    )


# %% [markdown]
# <a id="c7-the-two-steps-taken-within-a-date"></a>
#
# ### C.7 在同一日期内进行的两项运算
#
# 百分位和限幅所用的边界都取决于参与计算的截面，因此两项运算都在资格筛选后进行。若把策略无法交易的 ETF 也纳入排名，每只可交易 ETF 的排名值都会受影响。`config/setup.yaml` 的 `ranked` 清单规定哪些特征要同时保留原值和当日截面百分位，确保读取登记表的各阶段都对相同的特征排名。
#
# 对相对成交量逐日缩尾：低于当日第 1 百分位的值调至第 1 百分位，高于第 99 百分位的值调至第 99 百分位。指数调仓可能使某只基金在单个交易日的成交量比自身滚动均量高出数个数量级。若保留原值，仅这一行就可能决定所有模型看到的整列特征的尺度。逐日确定边界可以避免用整列样本拟合边界，D.3 检查的就是这一性质。


# %%
def clip_and_rank(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 只在合资格截面上执行的两项日期内运算。
    """The two within-date steps, over the eligible cross-section only."""
    clipped = clip_within_date(
        df, columns=[f"vol_ratio_{w}d" for w in WINDOWS["volume"]], time="timestamp"
    )
    return clipped.with_columns(
        cross_sectional_percentile(col, "timestamp").alias(f"{col}_rank") for col in RANKED
    )


# %% [markdown]
# <a id="c8-the-construction-as-one-function"></a>
#
# ### C.8 将整个构造封装成一个函数
#
# 三组步骤依次为逐标的计算、资格筛选、同日期截面计算。将它们统一封装后，D.3 就能在较短面板上重复完全相同的构造，逐值比较结果。


# %%
def build_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 把全部构造放入一个函数，供第 D 节在较短面板上重复运行。
    """The whole construction, as one function Section D can re-run on a shorter panel."""
    return df.pipe(per_entity_features).pipe(gate_to_eligible).pipe(clip_and_rank)


# %% [markdown]
# 这里分两步生成一次面板，因为 D.2 要在尚未筛选的记录上核查预热期：资格筛选会去掉本应构成预热区间的早期行。


# %%
EXCLUDED = {"symbol", "timestamp", "open", "high", "low", "close", "volume", "log_return"}
per_entity = per_entity_features(prices)
built = per_entity.pipe(gate_to_eligible).pipe(clip_and_rank)
feature_cols = [c for c in built.columns if c not in EXCLUDED]
# 显示文字：`{len(built):,}` 根合资格日线，包含 `{len(feature_cols)}` 项特征
print(f"{len(built):,} eligible bars carrying {len(feature_cols)} features")

# %% [markdown]
# <a id="d-the-timing-contract"></a>
#
# ## D. 时间约定
#
# <a id="d1-what-each-construction-reads"></a>
#
# ### D.1 各类运算读取什么
#
# 上文有三类运算。**滚动**窗口截至当前行，向前回看固定数量的日线。**截面**统计量包括三个百分位和相对成交量的缩尾处理，都通过 `.over("timestamp")` 读取当日所有 ETF 的数据，读取范围仅限该日。**时点连接（as-of join）**取截至该行时间戳最近可用的宏观值。D.2 和 D.3 将验证这三类运算都不会读取未来数据。
#
# <a id="d2-warmup"></a>
#
# ### D.2 预热期
#
# 回看窗口积累足够的日线后才能输出数值，因此每个特征族开头都有一段与其回看长度相应的空值区间。审计会实际检查这段区间的长度。若某列在窗口尚不可能填满时就已有值，便意味着计算读取了并不存在的历史日线，审计会为此报错。检查在资格筛选前的面板上进行，因为筛选会删去构成预热区间的早期行。核查长度直接取自声明的窗口，因此每列的核查依据都是构建该列时实际采用的窗口长度。

# %%
longest_return = max(WINDOWS["momentum"])
longest_vol = max(WINDOWS["volatility"])
longest_drawdown = max(WINDOWS["drawdown"])
trend_slow, hurst_p, obv_w = max(OSCILLATORS["sma"]), OSCILLATORS["hurst"], STATE["obv_zscore"]
warmup_audit(
    per_entity,
    {
        f"ret_{longest_return}d": longest_return,
        "skip_recent_12_1": 12 * WINDOWS["skip_recent"],
        f"sharpe_{longest_return}d": longest_return,
        f"vol_{longest_vol}d": longest_vol,
        "dist_52w_high": STATE["extremes"],
        f"sma_ratio_{trend_slow}": trend_slow,
        f"max_dd_{longest_drawdown}d": longest_drawdown,
        f"hurst_{hurst_p}": hurst_p,
        f"obv_zscore_{obv_w}d": obv_w,
    },
    entity="symbol",
)

# %% [markdown]
# <a id="d3-withholding-the-holdout-changes-nothing"></a>
#
# ### D.3 移除留出期不影响较早数据
#
# 历史窗口与当日截面统计量拥有共同性质：若只用留出期之前的数据重新计算，两张面板共享的每一行应给出相同数值。若某参数是按整列拟合的，例如缩尾边界、缩放器或编码器，截短数据就会改变参数，继而影响采用该参数的每一行。构建两遍并逐值比较，能同时验证所有输出列，无需预先猜中哪种变换可能使用了全样本。一边有值、一边为空也算差异，以免漏掉跳过空值的比较本来会隐藏的错误。

# %%
seal = assert_values_agree(
    built.filter(pl.col("timestamp") < HOLDOUT_START),
    build_features(prices.filter(pl.col("timestamp") < HOLDOUT_START)),
    columns=feature_cols,
    keys=["timestamp", "symbol"],
)
seal.filter(pl.col("column").is_in(["ret_126d", "ret_126d_rank", "yield_curve_zscore"]))

# %% [markdown]
# <a id="e-matrix-assembly-and-coverage"></a>
#
# ## E. 矩阵组装及覆盖率
#
# 面板键为 `symbol` + `timestamp`。原始 OHLC、成交量及中间计算的对数收益均排除：它们本来是构建特征的输入；若同时交给模型由同批价格推导的标签及同期对数收益，便可能等于提供答案。空值政策只应用一次：六个月风险调整收益完成预热后才保留该行。可交易门槛最早从基金第二年起才准入，已去掉大部分预热区间。因此覆盖相对较薄的是使用 252 个交易日窗口的特征族，见 F1。

# %%
features = (
    built.select(["timestamp", "symbol", *feature_cols])
    .drop_nulls(subset=["sharpe_126d"])
    .sort(["timestamp", "symbol"])
)
assert features.select(["timestamp", "symbol"]).is_duplicated().sum() == 0, "duplicate panel key"
assignment = assign_families(feature_cols, FAMILIES)
register_frame(FAMILIES, feature_cols).select(["family", "columns", "role", "representation"])

# %% [markdown]
# <a id="f1-coverage-through-time"></a>
#
# ### F1. 覆盖率随时间的变化
#
# 纵轴按数据范围缩放。本矩阵几乎处处稠密，从零起画会使每个特征族都挤成顶部的一条平线。剩余的少量覆盖缺口主要集中于最长窗口的特征族：年中才符合资格的 ETF 可能尚未积累 252 个交易日的回看数据。

# %%
plot_coverage_through_time(
    family_coverage(features, assignment, every="1mo"),
    warmup_boundary=features["timestamp"].min(),
    title="Only the longest-window families are ever thin, and only early",
    subtitle="Monthly non-null share per feature family, on an axis scaled to the data",
    alt=(
        "Line chart of non-null share by feature family on a y-axis that starts at about 0.985 "
        "and ends just above one. Six of the ten families sit exactly at one throughout. The "
        "four that do not - "
        "extremes and consistency, momentum, volatility, risk-adjusted momentum, all built on "
        "252-session windows - dip in three or four months before 2012 and nowhere else, the "
        "deepest to about 0.987, and no family is ever materially incomplete."
    ),
)

# %% [markdown]
# <a id="f4-the-timing-contract"></a>
#
# ### F4. 时间约定

# %%
plot_timing_contract(
    FAMILIES,
    bar_unit="trading sessions",
    title="Only the yield curve waits for its input to publish",
    subtitle="Register lookback per family; a gap at the right edge is an information lag",
    alt=(
        "Horizontal bars, one per feature family, each extending leftward from the decision "
        "line by that family's lookback, from 63 sessions for volume and the cross-asset "
        "correlation to 252 for momentum and the yield curve. Every bar reaches the decision "
        "line except the yield curve, which stops one session short of it."
    ),
)

# %% [markdown]
# <a id="f-what-the-features-look-like"></a>
#
# ## F. 观察特征矩阵
#
# 有四项性质决定矩阵能否使用：各特征以何种尺度出现、截面是否分化到足以排名、是否有多个名称实际携带相同排序，以及每个数值能持续多久。`05_evaluation` 会逐折检验矩阵中哪些信息具备预测力。
#
# <a id="f2-feature-distributions"></a>
#
# ### F2. 特征分布

# %%
plot_feature_distributions(
    features,
    ["ret_21d", "ret_126d", "ret_252d", "sharpe_21d", "sharpe_126d", "sharpe_252d"],
    title="A longer window widens the return and narrows the ratio",
    subtitle="Trailing return and risk-adjusted return, display tails clipped at 0.5%",
    alt=(
        "Six histograms in two rows. Along the top the trailing returns broaden from a narrow "
        "spike spanning about minus 0.22 to 0.21 at 21 sessions to a wide body running from "
        "about minus 0.55 to 0.88 at 252, every one of them sharply peaked with long tails "
        "either side. Below, the annualized risk-adjusted returns move the other way, from "
        "roughly minus eight to eleven at 21 sessions in to about minus two to four at 252, "
        "and all three are broad single-peaked bells rather than spikes."
    ),
)

# %% [markdown]
# <a id="f3-cross-sectional-dispersion-through-time"></a>
#
# ### F3. 截面离散程度随时间的变化
#
# 截面策略需要标的之间存在差异。某日若分布带收窄为零，无论特征的平均水平是多少，都没有差别可用于排名。

# %%
plot_cross_sectional_dispersion(
    features,
    "ret_126d",
    every="1mo",
    title="The gap between leading and lagging ETFs widens in stress",
    subtitle="10th-90th percentile of the six-month trailing return across the eligible universe",
    alt=(
        "Shaded band of the 10th to 90th percentile of six-month trailing return by month, with "
        "the median drawn through it. In most months the band is between about 0.15 and 0.30 "
        "wide. It is widest through 2008 and 2009, reaching about 0.62, when the median also "
        "falls to about minus 0.4, and it widens again to about 0.44 in 2020. The 2022 widening "
        "is smaller, about 0.34, and more than a tenth of all months are at least that wide."
    ),
)

# %% [markdown]
# <a id="f5-redundancy-structure"></a>
#
# ### F5. 冗余结构
#
# 按距离 $1 - |\rho|$ 聚类，可以把携带相同排序信息的特征归为一组，无论相关方向是正是负。当两项特征的相似程度高于切割阈值时，它们足够相近，线性模型无法区分各自的贡献。这里仅列出聚类结果。`05_evaluation` 会逐折衡量每项特征的预测信息，指出哪些特征对重复计算了同一份证据。保留哪些特征，由后续建模笔记本决定。

# %%
clusters = plot_redundancy_clusters(
    features,
    feature_cols,
    cut=0.7,
    title="Adjacent horizons pair off; short and long momentum stay apart",
    subtitle=r"Average linkage on rank-correlation distance, cut drawn at $|\rho| = 0.7$",
    alt=(
        "Dendrogram of every feature in the matrix. Neighbouring horizons join at very small "
        "distances - the five- and ten-day returns with their risk-adjusted twins, the six-month "
        "return with its risk-adjusted twin, its skip-recent version and the 200-day trend ratio "
        "- and the bounded oscillators join that shortest-horizon block rather than standing "
        "apart from it. The nine- and twelve-month returns form a block of their own that stays "
        "separate from the six-month one at the cut and joins it only further out; the "
        "short-horizon and long-horizon blocks join later still. Volatility and the macro "
        "features attach as separate branches."
    ),
)

# %% [markdown]
# <a id="f6-persistence-and-rank-stability"></a>
#
# ### F6. 持续性与排名稳定性
#
# 右图比较相邻两次**调仓**的排序。`config/setup.yaml` 将调仓安排声明为 `monthly_month_end`，间隔的交易日数并不恒定。用固定滞后会把策略实际不会相邻比较的日期拿来计算相关。
#
# 左图是特征本身的自相关，覆盖范围超过一个完整决策周期。特征值若在周期内已经衰减，无论计算当天多能预测，也难以支撑该调仓频率。对每只 ETF 使用恰好相隔指定滞后的日期对估计自相关，取各 ETF 的中位数，并通过对 ETF 自助抽样给出区间。如果把所有基金—日期对汇总后一次计算，只要不同基金有系统性的水平差异，就会得到较高相关，即使每只基金自身都没有持续性。

# %%
DECISION_DATES = (
    features.group_by(pl.col("timestamp").dt.truncate("1mo"))
    .agg(pl.col("timestamp").max().alias("decision"))["decision"]
    .sort()
    .to_list()
)

plot_persistence(
    features,
    ["ret_21d", "ret_126d", "sharpe_126d", "vol_63d", "rsi_14"],
    entity="symbol",
    max_lag=2 * DECISION_CYCLE,
    decision_dates=DECISION_DATES,
    title="Six-month features hold their ordering a month out; one-month ones do not",
    subtitle=(
        f"Median over ETFs to {2 * DECISION_CYCLE} sessions; rank correlation across rebalances"
    ),
    alt=(
        "Two panels. On the left, autocorrelation against lag: the six-month return, the "
        "three-month volatility and the six-month risk-adjusted return decay slowly and are all "
        "still above 0.6 at 42 sessions, while the one-month return reaches zero at about 21 "
        "sessions - the length of its own window - and the 14-day oscillator falls below 0.1. The "
        "bootstrap ribbon around each curve is only a few hundredths wide. On the right, the "
        "cross-sectional rank correlation between consecutive rebalances separates the features "
        "sharply: about 0.98 for the three-month volatility and 0.83 for the two six-month "
        "features, against 0.2 for the oscillator and almost nothing for the one-month return, "
        "whose window is about one rebalance long."
    ),
)

# %% [markdown]
# <a id="g-emit"></a>
#
# ## G. 输出
#
# 矩阵写入 parquet 文件，旁边的小型 JSON 记录所写内容，使后续步骤无需重读整份文件即可判断当前矩阵是否就是当初检验过的版本。它包含数值内容摘要、行数、键列以及本篇读取的每个输入的摘要。
#
# 摘要是由内容计算的短字符串；同样数值应得到同一摘要，任一数值不同，摘要便会变化。这里基于数值而非文件字节计算，因此改变行序或压缩方式后重写 parquet，摘要仍保持一致；哪怕只订正一个特征值也会改变摘要。同时记录输入摘要，可形成连续的溯源记录：下游能查出矩阵改变，也能看出是否因输入改变而改变。

# %%
FEATURES_DIR.mkdir(parents=True, exist_ok=True)
record = write_artifact(
    features,
    FEATURES_DIR / "financial.parquet",
    keys=["symbol", "timestamp"],
    written_by="case_studies/etfs/03_financial_features.py",
    inputs={
        "eligibility.csv": value_digest(eligibility),
        "load_etfs": value_digest(prices),
        "load_macro:dgs10-dgs2": value_digest(yield_curve),
    },
)
print(f"Wrote {display_path(FEATURES_DIR / 'financial.parquet')}")

# %% [markdown] tags=["results"]
# 本矩阵含 **57 项特征**，覆盖 **99 只 ETF**，共 **404,500 行**，从 **2007-01-03** 到 **2025-12-31**，内容摘要为 **9c02a41ef4364257**。在设定阈值切割冗余树后得到 **22 个簇**，因而远超过半数的列重复了其他列已有的排序。

# %%
# 显示文字：`{len(feature_cols)}` 项特征，`{len(features):,}` 行，`{features['symbol'].n_unique()}` 只 ETF
print(f"{len(feature_cols)} features, {len(features):,} rows, {features['symbol'].n_unique()} ETFs")
# 显示文字：自 `{features['timestamp'].min()}` 至 `{features['timestamp'].max()}`，摘要 `{record['digest']}`
print(f"{features['timestamp'].min()} to {features['timestamp'].max()}, digest {record['digest']}")
# 显示文字：`{len(set(clusters.values()))}` 个冗余簇
print(f"{len(set(clusters.values()))} redundancy clusters")

# %% [markdown]
# <a id="what-the-matrix-holds-and-what-it-owes"></a>
#
# ## 矩阵实际提供什么，又应当覆盖什么
#
# 检查刚写出的文件要问两个问题。首先，每一列中有多少空值，多少恰好为零，极端值离主体多远，有无常量列？超过阈值时需要解释，却不能单凭阈值定性。例如价格缺 45% 是缺陷，但一只只有三年历史的基金，其 252 日窗口特征出现同样的空值比例可能符合预期。
#
# 第二个问题仅靠空值计数无法回答。**应以标签声明的键为参照衡量覆盖，而不能只看矩阵已经输出的行。** 如果原本应有一百万行的矩阵只输出一千行，它可以一个空值也没有，但仍然有问题，因为缺少的行根本无从在矩阵内部计数。标签之所以是适当参照，是因为带标签却无特征行的 `(symbol, timestamp)` 无法交给任何模型评分，训练开始前就已对所有模型族一并丢失。
#
# 相对该参照缺行也不一定是缺陷，因此打印数量前，先声明哪些情况允许缺失。有两种机制，只有一种是窗口预热。空值政策要求六个月风险调整收益完成预热，成本为 `sharpe_126d` 的窗口长度。**资格筛选丢掉的行更多，而且各基金不一样**：它按年份决定是否准入。因此上市较早却增长缓慢的基金可能开头缺几年；中途一度失去流动性的基金可能在中间断档；从未满足条件的基金甚至全部缺失。这些都无法用固定交易日数界定，所以这里只命名机制。随后逐个将缺失键与资格表实际准入的基金—年份核对，才使声明变得可验证。

# %%
LEADING_BUDGET = WINDOWS["volatility"][2]
# 显示文字：预热预算 `{LEADING_BUDGET}` 个交易日，即空值政策作为保留标准的 sharpe_126d 窗口
print(f"warmup budget {LEADING_BUDGET} sessions = the sharpe_126d window the null policy keeps on")

report = quality_report(
    features,
    name="financial features",
    key_columns=["symbol", "timestamp"],
    expected=label_universe(CASE_DIR, keys=["symbol", "timestamp"]),
    keys=["symbol", "timestamp"],
    entity="symbol",
    session="timestamp",
    expected_missing={
        "leading": (
            None,
            "the eligibility gate's first admitted year, then the 126-session warmup",
        ),
        "interior": (None, "a year the eligibility gate did not admit"),
        "trailing": (None, "a year the eligibility gate did not admit"),
        "absent": (None, "a fund the eligibility gate never admitted"),
    },
)
render_quality_report(report)

# %% [markdown]
# 四类声明、同一机制，可用一次检查全部核验。只有当某基金在该键所在年度获准进入，*且*已完成预热时，该键才应具有特征行。其余缺失键来自资格门槛，无论出现在基金历史的哪个位置。应直接对照资格表：表面看来是四类问题的缺行，实际上可能同出一因。

# %%
admitted = eligibility.select("symbol", pl.col("eligible_year").alias("_year"))
missing = report["missing_classified"].with_columns(pl.col("timestamp").dt.year().alias("_year"))
outside = missing.join(admitted, on=["symbol", "_year"], how="anti")
# 显示文字：`{missing.height:,}` 个缺失键中，`{outside.height:,}` 个（`{outside.height / missing.height:.2%}`）属于未获准入的基金—年份
print(
    f"of {missing.height:,} missing keys, {outside.height:,} "
    f"({outside.height / missing.height:.2%}) fall in a fund-year the gate did not admit"
)
inside = missing.join(admitted, on=["symbol", "_year"], how="semi")
if inside.height:
    per_fund = inside.group_by("symbol").len().sort("len", descending=True)
    # 显示文字：有 `{inside.height:,}` 个键、涉及 `{per_fund.height}` 只基金，位于已准入年度；缺失最多的基金少 `{per_fund['len'].max()}` 个交易日，中位数 `{int(per_fund['len'].median())}`
    print(
        f"  {inside.height:,} key(s) across {per_fund.height} fund(s) sit in an admitted year; "
        f"worst fund short {per_fund['len'].max()} session(s), median {int(per_fund['len'].median())}"
    )

# %% [markdown]
# <a id="sign-off"></a>
#
# ### 核验结论
#
# **覆盖率为 85.93%。原文称标签声明的 470,162 个键中覆盖了 404,500 个，全部 66,132 个缺失键都落在资格门槛未准入的基金—年份中。**〔译注：404,500 是特征矩阵的总行数，其中 470 行没有标签。实际匹配的键数为 404,500 − 470 = 404,030，覆盖率为 404,030 / 470,162 ≈ 85.93%，缺失键数为 470,162 − 404,030 = 66,132。〕全部缺失键均由资格门槛解释，无须先扣除预热期。门槛按年度判定，基金从首次满足条件的年份进入矩阵，在未满足条件的年份退出。对照资格表之前，缺口看起来像四个不同的问题：46,795 个键位于各基金首条特征记录之前，10,319 个位于十一只基金各自首末记录之间，3,992 个位于五只基金各自的末条记录之后，还有一只基金完全没有特征行。四种缺失位置都由同一个机制解释。
#
# 空值政策确实要求 126 个交易日的预热，但预热在这里几乎看不出单独的影响，因为资格门槛已经剔除了原本要用于预热的区间。基金取得准入资格时已有足够的流动性历史，六个月窗口早已填满。因此，虽然列出了预热预算，解释实际缺口时却无须动用它。这一点可以直接核验：如果预热造成了缺口，已准入的年份内就会有缺失键，而这里一个也没有。
#
# **另有 470 个键有特征行却没有标签**，占矩阵的 0.1%，属于相反的情形。没有标签的特征行不会在后续连接中匹配，因此保留在矩阵中即可。
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点回顾
#
# - **先声明时间约定，再编写特征。** 配置在登记表中固定各特征族的回看期和滞后，并规定构建所需的每个窗口。时间图与预热断言都从这些声明读取，避免在代码中重复手填。
# - **重建面板，检查是否读取了较晚日期。** 移除留出期后再计算一次，逐项比较全部数值，就能发现任何跨越样本拟合的变换，包括此前未想到应检查的变换。
# - **在同一日期内排名。** 同时间戳内得到的百分位具有跨日期可比性，避免原始数值分布随市场波动状态漂移。
# - **建模之前先读矩阵。** 分布、离散度、冗余和衰减各自能排除不适用的用法：没有截面离散度的特征不能排序，排序在调仓周期内已衰减的特征难以按该频率交易。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 跨资产状态特征只使用 SPY 与 TLT 这一对，描述股债关系，不能说明标的池中商品和货币基金的关系。
# - 可交易资格按年判定，某 ETF 即使六月流动性下降，仍会留在截面中直至十二月。
# - 收益率曲线特征使用设定的一个交易日可用滞后，但读取的是修订后国债历史。事后修订的值不同于决策当时可见的值，无论其时间戳如何标示。
# - 本篇所有特征都按预先写定的规则计算。`04_model_based_features` 添加特征本身为模型输出的情况，规则由数据估计。
