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
# <a id="fx-pairs-feature-engineering"></a>
#
# # 外汇货币对：特征工程
#
# 对二十个货币对，每天在纽约时间下午 5 点收盘时做一次决策。下面每一列都回答同一个问题：决定头寸的那一刻，哪些 K 线已经记录在行情中，特征又从中提取了什么信息？
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 在编写特征代码前，说明特征回看多长时间，以及从输入数据对应的时段结束到数据发布需要多久
# - 按决策日历聚合日内 K 线，使日频特征的数据恰好截止于做决策的下午 5 点收盘时刻，不取用更晚的数据
# - 验证移除较晚日期的数据后，此前的每个值都保持不变，据此区分回看统计量与用全样本拟合的统计量
# - 在将特征交给模型之前，考察特征集的尺度、离散程度、冗余性和衰减速度
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 书中对应内容、先修要求与产物
#
# 本笔记本对应第 8 章第 8.2-8.4 节，这也是唯一的先修内容。本笔记本通过 `load_fx_pairs()` 读取 OANDA 的四小时外汇现货 K 线，从 `config/setup.yaml` 读取配置，不读取其他笔记本的输出。它写出 `features/financial.parquet`，并在同一目录写出一个 `.digest.json` 伴随文件。[`05_evaluation`](05_evaluation.ipynb) 读取该 Parquet 文件，逐折检验是否有列具备预测能力。[`12_model_analysis`](12_model_analysis.ipynb) 也会读取该文件，以分析拟合后的模型利用了哪些特征。从 [`06_linear`](06_linear.ipynb) 到 [`11_causal_dml`](11_causal_dml.ipynb) 的六个建模笔记本都通过共享加载器 `utils.modeling.load_modeling_dataset` 读取该文件。加载器将它与标签以及 [`04_model_based_features`](04_model_based_features.ipynb) 用同一组价格按折构建的特征连接起来。

# %%
# 中文说明
# 外汇货币对：特征工程。
"""FX Pairs: Feature Engineering."""

from datetime import date

import pandas as pd
import polars as pl
import yaml
from IPython.display import display
from ml4t.diagnostic.splitters.calendar import TradingCalendar
from ml4t.engineer.features.momentum import rsi
from ml4t.engineer.features.volatility.garman_klass_volatility import garman_klass_volatility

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
    warmup_audit,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_fx_pairs
from utils.artifact_specs import resolve_label_horizon
from utils.paths import display_path, get_case_study_dir

apply_notebook_warning_policy()

CASE_DIR = get_case_study_dir("fx_pairs")
FEATURES_DIR = CASE_DIR / "features"

# %% [markdown]
# 运行笔记本的人可以调整一项设置。`START_DATE` 取 `None` 时会使用 OANDA 的全部历史数据，生产运行采用的就是这一设置。缩短运行区间时，可通过 Papermill 覆盖该设置，固定精简数据集所覆盖的时间窗口。加载的货币对数量不设上限，因为百分位数列需要在横截面内排名，而整个交易池本来就只有二十个货币对。

# %% tags=["parameters"]
START_DATE = None

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 所有窗口、需要计算百分位数的列清单、交易日历和留出集边界都定义在 `config/setup.yaml` 中，并在此赋给相应变量。流程的其余部分也读取同一文件，在这个笔记本里再手动输入一次数值，就会让同一项设置有两个来源。各项设置的作用将在使用时说明。下面打印的四项决定了后续处理的基本安排。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
FAMILIES = families_from_config(setup)
WINDOWS = setup["features"]["windows"]
RANKED = setup["features"]["ranked"]
CARRIER = setup["features"]["null_policy_carrier"]
PERSISTENCE_HORIZON = setup["features"]["persistence_horizon"]
REDUNDANCY_CUT = setup["features"]["redundancy_cut"]
SESSION_CALENDAR = setup["decision"]["session_calendar"]
PERIODS_PER_YEAR = setup["evaluation"]["periods_per_year"]
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])
CYCLE = int(resolve_label_horizon("fx_pairs", setup["labels"]["primary"], setup).rstrip("Dd"))

# 显示文字：共声明 `{len(FAMILIES)}` 个特征族，A 节会打印每个特征族的假设
print(f"{len(FAMILIES)} feature families are declared, and Section A prints what each one claims")
# 显示文字：每隔 `{CYCLE}` 个交易时段重新对头寸排名，特征的作用需要维持这么久
print(f"The position is re-ranked every {CYCLE} session(s), the gap a feature has to survive")
# 显示文字：从 `{CARRIER}` 首次有值的那一行开始保留数据，该列的预热期在矩阵中最长
print(f"Rows begin where {CARRIER} can first hold a value, the longest warmup in the matrix")
# 显示文字：从 `{HOLDOUT_START}` 起的日期属于留出集，D 节会排除这些日期后重建面板
print(f"Dates from {HOLDOUT_START} are the holdout; Section D rebuilds the panel without them")

# %% [markdown]
# <a id="a-what-the-thesis-says-should-carry-information"></a>
#
# ## A. 按策略假设，哪些特征应当包含信息
#
# 策略根据二十个货币对的排名调整多空头寸，因此假设也必须针对横截面：当一个货币对的价格相对自身近期区间偏离过远时，它相对于其他货币对的表现会出现回归，而能偏离多远取决于当时的市场状态。
#
# 特征列由此分为两类，各列的用途记录在登记表的 `role` 列中。**信号**列可用作货币对的排名依据，包括不同期限收益率的回看 z 分数，以及价格在近期交易通道中的位置。效应体现在哪个期限，需要实证检验，因此矩阵为这两类指标各保留三个期限，同时保留用于标准化的原始收益率。均值回归与动量是对同一测量结果取相反符号的两种解读。**状态**列描述策略形成排名时的市场环境，策略从不以这些列为依据给货币对排名。这些列包括波动率、价格低于回看窗口峰值的幅度、日内振幅以及美元的整体走势。单看一列的取值无法判定其用途，因此在这里明确声明每列的角色。
#
# 一个量的表示方式与这个量本身同样重要。因此，对于从信号列和状态列中选出的八列，矩阵还各保留一份按决策日期计算的横截面百分位数。这样的百分位数可以跨日期比较，原始水平值不具备同样的可比性。
#
# 登记表在 `config/setup.yaml` 中声明，每个特征族占一行，列出所用输入、回看长度和发布滞后。所有发布滞后都为零，因为这里没有需要等待发布的数据。在这个市场上，零滞后是关于交易时段日历的判断，并非对数据供应商的假定，B 节将对此加以检验。

# %%
register_frame(FAMILIES).select(
    ["family", "role", "driver hypothesis", "inputs", "lookback (bars)", "lag (bars)", "frame"]
)

# %% [markdown]
# <a id="b-inputs-and-their-observability"></a>
#
# ## B. 输入及其可观测性
#
# 外汇现货从周日傍晚到周五傍晚连续交易，因此“一天”如何划分取决于约定，而且必须与决策采用的约定一致。`config/setup.yaml` 将分界点定在纽约时间下午 5 点的换日时刻，并指定采用这一划分的交易场所日历。`02_labels` 也按同一日历聚合数据。
#
# 日频外汇特征若发生信息泄漏，问题就出在这一步聚合上。一个交易时段由该时段内记录的 K 线组成，以最后一根 K 线收盘，再往后一根就属于下一个时段。下面每个特征之所以在决策时可知，靠的是这条时段边界，而非日历日期，因此代码用断言检查边界。相应地，时段收盘价取快照前最后记录的成交价，不要求恰好在快照时刻有成交：美国市场休市日的行情会提前数小时变得稀疏，最后一笔成交的价格就是收盘价，也是快照时做决策实际能看到的价格。K 线时间戳保存在 `bar_ts` 中，按它排序后再取开盘价和收盘价，因为分组操作不保证保留行序。

# %%
bars = load_fx_pairs(frequency="4h", start_date=START_DATE).select(
    ["symbol", "timestamp", "open", "high", "low", "close", "volume"]
)
sessions = TradingCalendar(SESSION_CALENDAR).get_sessions(
    pd.DatetimeIndex(bars["timestamp"].to_pandas())
)
bars = (
    bars.rename({"timestamp": "bar_ts"})
    .with_columns(pl.Series("timestamp", sessions.values).cast(pl.Date))
    .drop_nulls("timestamp")
)
prices = (
    bars.group_by(["symbol", "timestamp"])
    .agg(
        pl.col("open").sort_by("bar_ts").first().alias("open"),
        pl.col("high").max().alias("high"),
        pl.col("low").min().alias("low"),
        pl.col("close").sort_by("bar_ts").last().alias("close"),
        pl.col("volume").sum().alias("volume"),
        pl.col("bar_ts").max().alias("_last"),
    )
    .sort(["symbol", "timestamp"])
)
assert prices.filter(pl.col("_last").dt.date() > pl.col("timestamp")).height == 0, (
    "a session absorbed a bar dated after its own decision date"
)
# 只有当一根 K 线的开盘价和收盘价都位于最低价与最高价之间时，Garman-Klass 方差代理量才保证非负。异常 K 线会使窗口均值变成负数，开平方时就会在不报错的情况下得到空值，因此这里直接检查输入，不等到下游再处理输出。
assert prices.select(
    (
        (pl.col("high") >= pl.max_horizontal("open", "close"))
        & (pl.col("low") <= pl.min_horizontal("open", "close"))
    ).all()
).item(), "an OHLC bar does not bracket its own open and close"
prices = prices.drop("_last")
# 显示文字：`{len(prices):,}` 条交易时段记录，涵盖 `{prices['symbol'].n_unique()}` 个货币对
print(f"{len(prices):,} sessions over {prices['symbol'].n_unique()} pairs")
print(f"{prices['timestamp'].min()} to {prices['timestamp'].max()}")

# %% [markdown]
# 这二十个货币对并非二十个独立市场。它们在市场中如何联动，也决定了下面的特征会如何表现。其中七个货币对都包含美元，因此都会受到美元走势的影响，这就是 C.5 节要衡量的共同成分。美元在报价中处于哪一侧很重要，七个货币对的情况也不相同：在 `EUR_USD` 中美元是第二种货币，在 `USD_JPY` 中则是第一种，因此同一美元走势会推动这两个报价向相反方向变动。C.5 节必须先统一各货币对收益率的正负方向，再求平均。其余货币对中有六个是日元交叉盘，在日本利率周期的推动下共同变动，日内振幅在三组中最大。最后七个是欧洲及澳新货币之间的交叉盘。每个货币对的交易时段数相同，因此面板是平衡的，下面的特征都无须处理中途加入或退出的货币对。
#
# 振幅列以基点为单位，一个基点是一个百分点的百分之一。计算这一列时已经除以价格水平，下面所有特征也出于同样的理由采用收益率或比率，而不直接采用价格。不同货币对的报价尺度相差多个数量级，变动一个单位对每个货币对的意义都不同。表中还可以看到，即使经过尺度调整，它们在一个交易时段内的波动幅度也不相同。

# %%
_base, _quote = pl.col("symbol").str.head(3), pl.col("symbol").str.tail(3)
universe = (
    prices.with_columns(
        pl.when((_base == "USD") | (_quote == "USD"))
        .then(pl.lit("dollar pair"))
        .when((_base == "JPY") | (_quote == "JPY"))
        .then(pl.lit("yen cross"))
        .otherwise(pl.lit("other cross"))
        .alias("block"),
        (1e4 * (pl.col("high") - pl.col("low")) / pl.col("close")).alias("_range_bp"),
    )
    .group_by(["symbol", "block"])
    .agg(
        pl.len().alias("sessions"),
        pl.col("_range_bp").median().round(0).alias("median daily range (bp)"),
    )
    .sort("symbol")
)
with pl.Config(tbl_rows=universe.height):
    display(universe)

# %% [markdown]
# <a id="c-feature-construction-one-subsection-per-family"></a>
#
# ## C. 特征构建：每个特征族一节
#
# <a id="c1-momentum-volatility-and-their-differences"></a>
#
# ### C.1 动量、波动率及其差值
#
# 一个共享辅助函数从同一回看窗口同时计算三个量：窗口内的收益率、窗口内日对数收益率的年化标准差，以及两者之比，即回看夏普比率。从三个角度观察同一窗口，可以区分一段走势是稳步形成的，还是由一次跳涨或跳跌造成的。
#
# 留在本笔记本中计算的部分是这个交易池特有的。`mom_skip_recent` 计算过去一年剔除决策前最后一个月后的收益率，因为一段外汇走势中，最近一个月的变动最可能反转。剔除它，可以考察较慢的趋势是否仍然存在。`accel_21_63` 和 `accel_63_126` 是不同期限收益率之间的差值，反映趋势是在加速还是逐渐减弱。


# %%
def momentum_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 计算共享的回看窗口特征，以及本案例在此基础上构建的差值。
    """The shared trailing block, plus the differences this case study builds on it."""
    df = momentum_volatility_block(
        df,
        entity="symbol",
        return_windows=WINDOWS["momentum"],
        volatility_windows=WINDOWS["close_to_close_volatility"],
        periods_per_year=PERIODS_PER_YEAR,
    ).rename({f"vol_{w}d": f"vol_cc_{w}d" for w in WINDOWS["close_to_close_volatility"]})
    held = pl.col("close").shift(WINDOWS["skip_recent"]).over("symbol")
    start = pl.col("close").shift(WINDOWS["momentum"][-1]).over("symbol")
    return df.with_columns(
        (held / start.clip(lower_bound=EPS) - 1).alias("mom_skip_recent"),
        (pl.col("ret_21d") - pl.col("ret_63d")).alias("accel_21_63"),
        (pl.col("ret_63d") - pl.col("ret_126d")).alias("accel_63_126"),
    )


# %% [markdown]
# <a id="c2-garman-klass-volatility"></a>
#
# ### C.2 Garman-Klass 波动率
#
# 按收盘到收盘收益率计算的标准差只用到相隔一个交易时段的两个价格，忽略期间的全部走势。因此，即使价格在时段内大幅波动，只要最终回到原位，看起来也会风平浪静。Garman-Klass 估计量使用 K 线的全部四个价格，将最高价至最低价的振幅与开盘至收盘的变动结合起来：
#
# $$\sigma^2_{GK} = \tfrac{1}{2}\left(\ln\tfrac{H}{L}\right)^2 - (2\ln 2 - 1)\left(\ln\tfrac{C}{O}\right)^2$$
#
# 在真实波动率相同的交易时段内，这一估计量的噪声仅为收盘到收盘估计量的几分之一。这就是第 8 章在这里采用它的原因：外汇交易时段内有关价格离散程度的信息，大多体现在振幅中。各列先对这个方差取窗口均值，再开平方并年化，因此与旁边按收盘到收盘收益率计算的标准差尺度相同。两个比率反映的是市场状态，而非波动率水平：将短窗口与较长窗口比较，就能看出离散程度正在上升还是下降，单个窗口无法给出这个判断。


# %%
def volatility_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 计算四个窗口的 Garman-Klass 标准差，以及由它们构成的两个比率。
    """Garman-Klass deviation at four windows, and the two ratios between them."""
    short, mid, long = (WINDOWS["garman_klass"][i] for i in (0, 1, -1))
    return df.with_columns(
        garman_klass_volatility(
            "open", "high", "low", "close", period=w, trading_periods=PERIODS_PER_YEAR
        )
        .over("symbol")
        .alias(f"vol_gk_{w}d")
        for w in WINDOWS["garman_klass"]
    ).with_columns(
        (pl.col(f"vol_gk_{short}d") / pl.col(f"vol_gk_{mid}d").clip(lower_bound=EPS)).alias(
            f"vol_ratio_{short}_{mid}"
        ),
        (pl.col(f"vol_gk_{mid}d") / pl.col(f"vol_gk_{long}d").clip(lower_bound=EPS)).alias(
            f"vol_ratio_{mid}_{long}"
        ),
    )


# %% [markdown]
# <a id="c3-mean-reversion-z-scores-channel-position-and-bollinger-b"></a>
#
# ### C.3 均值回归：z 分数、通道位置与布林带 %B
#
# 排名依据这些列形成。每个期限的收益率都用其自身过去一年的收益率序列进行标准化，因此 z 分数表示这次变动对该货币对而言有多反常，而非价格变动的绝对幅度。上面的交易池表说明了这一点为何重要：同样的变动对日内振幅最大的货币对来说很寻常，对振幅最小的货币对却是大幅变动。用各货币对自身的历史数据进行标准化，才能在排名当天比较两者。
#
# 通道位置与布林带 %B 对价格水平而非价格变动提出同一个问题：当前价格处于近期交易区间的什么位置？通道位置以窗口内的最高和最低收盘价为基准，在区间底部取零，在顶部取一。布林带改用收盘价移动平均线上下各两个标准差来界定区间。货币对波动加剧时，带宽随之扩大，不会在整个窗口期内一直受某个历史极值牵制。%B 表示收盘价在上下轨之间的位置，同样以下轨为零、上轨为一：
#
# $$\%B = \frac{C - (\mu - 2\sigma)}{4\sigma}$$
#
# 只要价格偏离均值超过两个标准差，%B 就会超出这个区间。因此，该列有些值略低于零，有些略高于一，并不会在两端截断。这三类指标都是在单个货币对内部计算的回看统计量，没有任何一项是跨货币对或用全样本估计的。


# %%
def mean_reversion_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 计算不同期限收益率的回看 z 分数，以及两种区间位置指标。
    """Trailing z-scores of the multi-horizon returns, and two range positions."""
    bb, close = WINDOWS["bollinger"], pl.col("close")
    hi = {w: close.rolling_max(w).over("symbol") for w in WINDOWS["channel"]}
    lo = {w: close.rolling_min(w).over("symbol") for w in WINDOWS["channel"]}
    mid = close.rolling_mean(bb).over("symbol")
    sd = close.rolling_std(bb).over("symbol")
    return df.with_columns(
        *[
            rolling_zscore(f"ret_{h}d", WINDOWS["zscore"], "symbol").alias(f"zscore_{h}d")
            for h in WINDOWS["zscore_horizons"]
        ],
        *[
            ((close - lo[w]) / (hi[w] - lo[w]).clip(lower_bound=EPS)).alias(f"channel_pos_{w}d")
            for w in WINDOWS["channel"]
        ],
        pl.when(sd > 0).then((close - (mid - 2 * sd)) / (4 * sd)).alias(f"bollinger_pctb_{bb}d"),
    )


# %% [markdown]
# <a id="c4-drawdown-range-and-oscillators"></a>
#
# ### C.4 回撤、振幅与振荡指标
#
# `max_dd_63d` 表示当前价格低于过去一个季度最高收盘价的相对幅度，创新高时为零，其余时候为负。这是*当前*回撤，与窗口内最严重的一次峰谷跌幅是两个不同的统计量。如果某个货币对在季初遭遇抛售，随后又收复全部跌幅，那么当前回撤为零，而最大回撤仍会记录当时的全部跌幅。
#
# 相对强弱指数（RSI）比较回看窗口内收涨时段的涨幅与收跌时段的跌幅，并将比较结果映射到零至一百的尺度上，五十表示上涨和下跌的幅度相当。它采用 Wilder 的递推平均法，以 `1/period` 的权重将每个新交易时段的数据纳入已有均值，而不是对最近 `period` 个时段取简单平均。两种方法在相同数据上会得到不同结果，库中实现的是通行的 Wilder 算法。
#
# 最后两个特征族更为直观。`avg_range_*` 先将最高价与最低价之差除以收盘价，再对窗口内的结果取平均，反映一个货币对在单个交易时段内通常波动多大。`price_to_ma_*` 衡量价格高于或低于自身移动平均线的幅度。


# %%
def drawdown_range_and_oscillators(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 计算价格低于回看窗口峰值的幅度、归一化振幅、RSI 和趋势比率。
    """Distance below the trailing peak, normalized range, RSI and trend ratios."""
    close = pl.col("close")
    rng = (pl.col("high") - pl.col("low")) / close.clip(lower_bound=EPS)
    return drawdown_block(df, entity="symbol", windows=WINDOWS["drawdown"]).with_columns(
        *[rng.rolling_mean(w).over("symbol").alias(f"avg_range_{w}d") for w in WINDOWS["range"]],
        *[rsi("close", period=p).over("symbol").alias(f"rsi_{p}d") for p in WINDOWS["rsi"]],
        *[
            (close / close.rolling_mean(w).over("symbol").clip(lower_bound=EPS) - 1).alias(
                f"price_to_ma_{w}d"
            )
            for w in WINDOWS["moving_average"]
        ],
    )


# %% [markdown]
# <a id="c5-the-dollar-factor"></a>
#
# ### C.5 美元因子
#
# 二十个货币对中有七个包含美元，因此其走势都有一个并非任何单个货币对所特有的共同成分。美元代理指标是这七个货币对收益率调整符号后的平均值，符号正是 B 节提醒注意的问题：`EUR_USD` 上涨表示美元贬值，`USD_JPY` 上涨则表示美元升值，因此对美元排在第二位的货币对，要先将收益率取负再求平均。这七个货币对直接根据交易代码识别，无须在这里手工列出，因此代理指标会随交易池调整。
#
# 这个平均值的算法清晰可见，并未通过估计得到因子：既不拟合因子载荷，也不做回归。取平均的是对数收益率，因此计算某一期限内的累计变动只需逐期相加，所得的就是代理指标本身的累计变动，而非近似值。
#
# 随后，用过去一年的滚动相关系数衡量各货币对与代理指标的联动程度。计算时读取两者的历史数据，两组数据都截止于决策时刻。列名必须体现这里算的是相关系数，而非回归斜率：`usd_corr_63d` 的取值介于负一和一之间，反映货币对跟随美元走势的*稳定程度*。贝塔系数衡量的则是跟随变动的幅度，即使两者关系不变，它也会随货币对自身的波动率而变化。连接后要重新对数据框排序，因为滚动窗口依照行序读取数据，不会按时间戳列自动排序，而连接操作不保证行序。


# %%
def dollar_factor(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 计算三个期限上经符号调整的美元代理指标，以及各货币对与该指标的相关系数。
    """The signed dollar proxy at three horizons, and each pair's correlation with it."""
    base, quote = pl.col("symbol").str.head(3), pl.col("symbol").str.tail(3)
    signed = (
        df.filter((base == "USD") | (quote == "USD"))
        .with_columns(
            pl.when(base == "USD")
            .then(pl.col("log_return"))
            .otherwise(-pl.col("log_return"))
            .alias("_usd")
        )
        .group_by("timestamp")
        .agg(pl.col("_usd").mean().alias("usd_factor_1d"))
        .sort("timestamp")
    )
    signed = signed.with_columns(
        pl.col("usd_factor_1d").rolling_sum(h).alias(f"usd_factor_{h}d") for h in WINDOWS["dollar"]
    )
    return (
        df.join(signed, on="timestamp", how="left")
        .sort(["symbol", "timestamp"])
        .with_columns(
            pl.rolling_corr(
                pl.col(f"ret_{h}d"),
                pl.col(f"usd_factor_{h}d"),
                window_size=WINDOWS["dollar_exposure"],
            )
            .over("symbol")
            .alias(f"usd_corr_{h}d")
            for h in WINDOWS["dollar"]
        )
    )


# %% [markdown]
# <a id="c6-cross-sectional-position-and-the-whole-construction"></a>
#
# ### C.6 横截面位置与完整构建流程
#
# 参与排名的列被转换为各自决策日期内的百分位数。策略根据排名建立多空头寸，因此可以据以交易的是相对位置。与原始水平相比，百分位数可以跨日期比较。计算时只按决策时间戳分组，因此每个统计量只读取当天的二十行，不涉及其他日期。


# %%
def build_features(df: pl.DataFrame) -> pl.DataFrame:
    # 中文说明
    # 将完整构建流程封装为一个函数，供 D 节在较短的面板上重新运行。
    #
    # 最后一步将 NaN 转换为 null。有些库函数用 NaN 填充预热期，有些则用 null。NaN 实际上是以数值形式表示的缺失值，但 `is_not_null` 会将其判为有值，导致预热期检查和覆盖率图把一段没有数据的区间计为已覆盖。
    """The whole construction, as one function Section D can re-run on a shorter panel.

    The last step converts NaN to null. Some library calls fill their warmup with NaN and
    others with null, and a NaN is a missing value dressed as a number: `is_not_null` reads
    it as present, so the warmup audit and the coverage figure would score an empty stretch
    as covered.
    """
    df = (
        df.pipe(momentum_features)
        .pipe(volatility_features)
        .pipe(mean_reversion_features)
        .pipe(drawdown_range_and_oscillators)
        .pipe(dollar_factor)
        .with_columns(
            cross_sectional_percentile(col, "timestamp").alias(f"rank_{col}") for col in RANKED
        )
    )
    return df.with_columns(pl.col(pl.Float32, pl.Float64).fill_nan(None))


EXCLUDED = {"symbol", "timestamp", "open", "high", "low", "close", "volume", "log_return"}
built = build_features(prices)
feature_cols = [c for c in built.columns if c not in EXCLUDED]
# 显示文字：`{len(built):,}` 条交易时段记录，每条包含 `{len(feature_cols)}` 个特征
print(f"{len(built):,} sessions carrying {len(feature_cols)} features")

# %% [markdown]
# <a id="d-the-timing-contract"></a>
#
# ## D. 时序约定
#
# 每个特征都有两项时间约定：往回读取多少根 K 线，以及输入所描述的时段结束后，多久才能取得这些输入。两者共同决定特征最早可用于哪一次决策，A 节的登记表声明的就是这两项约定。本节检查三个方面：各项计算实际读取了什么，是否有列在窗口尚未填满时就产生了值，以及是否有值依赖其所在日期之后的数据。
#
# <a id="d1-what-each-construction-reads"></a>
#
# ### D.1 各项计算读取的数据
#
# 上文使用了三类操作。**滚动**窗口截止于当前行，在同一货币对内向前读取固定数量的 K 线。**横截面**统计量包括百分位数和美元代理指标，按决策时间戳计算，读取该日期的所有货币对，不涉及其他日期。**连接**操作将代理指标按日期分配给面板中对应的各行，随后显式排序，使后续滚动相关系数计算所读取的行序与它假定的顺序一致。
#
# 下图将登记表画成条形图：每个横条从决策时刻向左延伸，长度等于该特征族读取的交易时段数，左端落在最早一项输入所在的位置。读图时要留意右端。如果某个特征族的输入延迟发布，例如调查结果、重述的基本面数据或次日早晨才能收到的交易所文件，那么横条右端与决策线之间就会留出一段与延迟等长的空隙，其中的信息在决策时都不可得。这里的每项输入都是下午 5 点收盘时已经记录在行情中的现货 K 线，因此所有横条都延伸到决策线。

# %%
plot_timing_contract(
    FAMILIES,
    bar_unit="trading sessions",
    title="Nothing waits to publish: every family reads up to the decision",
    subtitle="Register lookback per family; a gap at the right edge would be an information lag",
    alt=(
        "Horizontal bars, one per family, each extending leftward from the decision line by that "
        "family's declared lookback - shortest for range and drawdown, longest for the dollar "
        "factor and mean reversion. Every bar reaches the line, so no family shows a lag gap."
    ),
)

# %% [markdown]
# <a id="d2-warmup"></a>
#
# ### D.2 预热期
#
# 回看窗口只有在积累了足够多的 K 线后才能产生数值。这里直接检查预热长度：如果某列在窗口本应填满之前就有值，意味着它读取了不存在的 K 线，检查就会报错。预热期最长的两列都串联了多个窗口：`zscore_126d` 用额外一年的同期限收益率对当前收益率进行标准化，`usd_corr_63d` 则用一年的交易时段计算给定期限收益率的相关系数。检查返回的汇总表逐列列出声明的预热期，以及实际从哪根 K 线开始有值。如果某个货币对自身的历史较短，一列首次有值的时间可以晚于窗口所要求的时间，但绝不能更早。

# %%
warmup_audit(
    built,
    {
        "zscore_126d": WINDOWS["zscore"] + WINDOWS["zscore_horizons"][-1],
        "usd_corr_63d": WINDOWS["dollar_exposure"] + WINDOWS["dollar"][-1],
        "ret_252d": WINDOWS["momentum"][-1],
        "sharpe_252d": WINDOWS["momentum"][-1],
        "vol_gk_252d": WINDOWS["garman_klass"][-1],
        "price_to_ma_252d": WINDOWS["moving_average"][-1],
        "channel_pos_126d": WINDOWS["channel"][-1],
        "max_dd_63d": WINDOWS["drawdown"][0],
        "rsi_14d": WINDOWS["rsi"][0],
    },
    entity="symbol",
)

# %% [markdown]
# <a id="d3-withholding-the-holdout-changes-nothing"></a>
#
# ### D.3 排除留出集不影响已有结果
#
# 回看统计量和按日期计算的横截面统计量有一个共同性质，值得直接检验：将面板截断在留出集开始之前再重新计算，两个面板的共有行应得到相同的值。在整列上拟合的参数则不具备这种性质，例如缩尾处理的界限、缩放器或编码器。截断列会改变参数，进而改变使用该参数的每一行。构建两次面板并比较结果，可以一次检验整个构建流程，覆盖每个输出列，无须抽样，也不依赖事先有人标出哪些变换涉及拟合。如果一侧有值而另一侧为空，也算作差异。跳过空值的比较恰好会漏掉这类问题。
#
# 只要有一列发生变化，比较就会报错，因此能运行到下一个单元格就表示检查通过。这里展示三行结果，分别对应一个回看统计量、一个在同一日期内计算的百分位数和一个滚动相关系数。每行都报告比较了多少行，以及两次构建之间的最大差值。

# %%
seal = assert_values_agree(
    built.filter(pl.col("timestamp") < HOLDOUT_START),
    build_features(prices.filter(pl.col("timestamp") < HOLDOUT_START)),
    columns=feature_cols,
    keys=["timestamp", "symbol"],
)
seal.filter(pl.col("column").is_in(["zscore_126d", "rank_ret_126d", "usd_corr_63d"]))

# %% [markdown]
# <a id="e-matrix-assembly-and-coverage"></a>
#
# ## E. 矩阵组装与覆盖率
#
# 面板的键为 `symbol` + `timestamp`。矩阵不包含原始 OHLC、成交量和中间计算得到的对数收益率。这些都是构建特征的输入，而且日期为 `t` 的对数收益率正是前一个交易时段的主要标签。如果把它和该标签一起交给模型，就等于让模型读到前一行要求它预测的答案。输出矩阵中期限最短的回看收益率覆盖一个交易周。
#
# 这里只应用一次空值处理规则，直接截去预热行，不做插补、前向填充或零填充，因为填入预热期的数值并非窗口实际算出的结果。对每个货币对，从回看窗口链最长的那列首次有值时开始保留记录。这一列是 126 个交易时段收益率的 z 分数，计算标准分数还需要额外回看一年的收益率。到这时，所有更短的窗口也都已经填满。下面的断言会验证这一点。

# %%
features = (
    built.select(["timestamp", "symbol", *feature_cols])
    .drop_nulls(subset=[CARRIER])
    .sort(["timestamp", "symbol"])
)
assert features.select(["timestamp", "symbol"]).is_duplicated().sum() == 0, "duplicate panel key"
assert features.null_count().sum_horizontal().item() == 0, "the null policy left a gap behind"
assignment = assign_families(feature_cols, FAMILIES)
# 显示文字：`{len(feature_cols)}` 个特征，`{len(features):,}` 行，`{features['symbol'].n_unique()}` 个货币对
print(
    f"{len(feature_cols)} features, {len(features):,} rows, {features['symbol'].n_unique()} pairs"
)
print(f"{features['timestamp'].min()} to {features['timestamp'].max()}")
# 显示文字：空值处理规则删除了 `{len(built) - len(features):,}` 行预热数据
print(f"null policy dropped {len(built) - len(features):,} warmup rows")
register_frame(FAMILIES, feature_cols).select(["family", "columns", "role", "representation"])

# %% [markdown] tags=["results"]
# 矩阵包含 **53 个特征**，共 **69,940 行**，覆盖 **20 个货币对**，日期从 **2012-06-19** 到 **2025-12-31**。空值处理规则删除了 **7,540 行**，每一行都位于相应货币对历史记录开头的预热期内。

# %% [markdown]
# <a id="f1-coverage-through-time"></a>
#
# ### F1. 覆盖率随时间的变化
#
# 此图使用应用空值处理规则*之前*的面板绘制，因此可以看出这条规则的作用。随着各特征族最长的窗口逐渐填满，其覆盖率也逐步升至完全覆盖。虚线标出了输出矩阵保留的第一个交易时段。应分别看虚线两侧：左侧的上升段是规则删除的区间，右侧恒定在一的水平段则逐月展示了上方单元格中断言所验证的结果。

# %%
plot_coverage_through_time(
    family_coverage(built.select(["timestamp", *feature_cols]), assignment, every="1mo"),
    warmup_boundary=features["timestamp"].min(),
    title="Each family fills as its longest window does, and never thins again",
    subtitle="Monthly non-null share per family before the policy, with the boundary drawn",
    alt=(
        "Non-null share by feature family, on an axis from zero to one. Every family starts at "
        "zero and climbs to one during the first eighteen months as its longest window fills, "
        "the short-window families first and mean reversion last. A dashed line in mid-2012 marks "
        "where the null policy starts, and every line is flat at one from there to the end."
    ),
)

# %% [markdown]
# <a id="f-what-the-features-look-like"></a>
#
# ## F. 特征的表现
#
# 矩阵能否使用取决于四个方面：各特征的取值尺度、同一天各货币对的特征值是否有足够差异可供排序、有多少特征只是名称不同却给出相同的排序，以及特征值本身能持续多久。`05_evaluation` 将逐折检验矩阵中是否有特征具备预测能力。
#
# <a id="f2-feature-distributions"></a>
#
# ### F2. 特征分布

# %%
plot_feature_distributions(
    features,
    ["zscore_21d", "zscore_63d", "zscore_126d"] + [f"channel_pos_{w}d" for w in WINDOWS["channel"]],
    title="Z-scores stay centred; channel position banks against its edges",
    subtitle="The mean-reversion family the ranking is formed on, display tails clipped",
    alt=(
        "Six histograms in two rows. The top row holds the trailing z-scores of the three "
        "horizon returns, each a broad single-peaked body roughly centred on zero. The bottom row "
        "holds channel position at the same windows, bounded by zero and one with mass banked "
        "against both ends."
    ),
)

# %% [markdown]
# <a id="f3-cross-sectional-dispersion-through-time"></a>
#
# ### F3. 横截面离散程度随时间的变化
#
# 横截面策略需要各货币对之间存在差异。如果某一天分位数带的宽度收窄至零，那么无论特征的平均水平如何，都无从排名。这里从未出现这种情况，但这只说明满足了必要条件，还谈不上前景如何：这样的带宽说明可以形成排名，并不说明排名具有预测能力。

# %%
plot_cross_sectional_dispersion(
    features,
    "zscore_63d",
    every="1mo",
    title="The band never narrows: there is always a ranking to form",
    subtitle="Tenth to ninetieth percentile of the three-month return z-score across the pairs",
    alt=(
        "Shaded band of the tenth to ninetieth percentile of the three-month return z-score by "
        "month, with the median drawn through it. The band is between two and three units wide in "
        "every year of the sample and never approaches zero width. The median wanders between "
        "roughly minus one and plus one and a half, and shows no trend."
    ),
)

# %% [markdown]
# <a id="f5-redundancy-structure"></a>
#
# ### F5. 冗余结构
#
# 只要两列给出的排序相同，无论公式看起来有多大差异，它们就是冗余的。因此，聚类采用的距离是 $1 - |\rho_s|$。$\rho_s$ 是两列之间的秩相关系数，取绝对值意味着把一个特征及其相反数视为等价。按配置中声明的秩相关阈值切分聚类树，图中用虚线标出切分位置，副标题给出了阈值。聚类采用平均连接法，因此簇内成员的接近程度是*平均而言*达到这一水平，并不要求每两列的秩相关都达到阈值。这棵树只能用来筛查重复信息。这些列对哪些货币对排名靠前、哪些排名靠后的判断大体一致，因此有理由怀疑它们是同一度量的不同名称。
#
# 聚类树主要按窗口期限分组，而非按特征族分组。最大的三个簇分别对应短、中、长期窗口，每个簇都包含多个特征族。短窗口簇包含收益率、风险调整后收益率、z 分数、通道位置、布林带 %B、振荡指标、趋势比率和两个百分位数列，期限都在一个月左右。有两列跨期限归类：季度回撤归入中期簇，窗口较长的振荡指标归入长期簇。这说明这两列给出的排序与另一个期限的特征一致，而与自身窗口对应的特征不一致。
#
# 波动率列是例外。各个窗口的波动率列聚在一起，而没有与同窗口的信号聚在一起。哪些列没有归入其他簇，与哪些列聚在一起同样值得关注。三个美元因子汇总指标、两个波动率比率、两个加速度列和窗口最长的 z 分数在切分后各自成簇，因此矩阵中只有这些列给出的排序没有被其他列重复。簇中应保留哪一列，聚类树无法回答，因为这需要用样本外数据衡量的准则。`05_evaluation` 逐折衡量了这样一项准则。

# %%
clusters = plot_redundancy_clusters(
    features,
    feature_cols,
    cut=REDUNDANCY_CUT,
    title="Horizon groups the signal families; volatility groups on its own",
    subtitle=(
        r"Average linkage on $1 - |\rho_s|$, cut at a rank correlation of "
        f"{REDUNDANCY_CUT}"
    ),
    alt=(
        "Dendrogram of every feature in the matrix. Three large clusters each hold one horizon "
        "and mix every signal family in it: the short-window return, risk-adjusted return, "
        "z-score, channel position, Bollinger %B, oscillator, trend ratio and percentile columns "
        "join together, and the medium and long windows do the same. A fourth cluster holds the "
        "volatility levels and the average range from every window. Eight columns sit alone above "
        "the cut - the three dollar-factor aggregates, the two volatility ratios, the two "
        "acceleration columns and the 126-session z-score."
    ),
)
# 显示文字：按图示阈值切分得到 `{len(set(clusters.values()))}` 个冗余簇
print(f"{len(set(clusters.values()))} redundancy clusters at the drawn cut")

# %% [markdown] tags=["results"]
# 切分冗余聚类树后，**53 个特征**分为 **16 个簇**，因此矩阵中大多数列给出的排序已由其他列给出。

# %% [markdown]
# <a id="f6-persistence-and-rank-stability"></a>
#
# ### F6. 持续性与排名稳定性
#
# 策略每天调仓，因此右图比较相邻交易日的排序，与调仓频率一致。在这一频率下，右图无法区分各特征：相隔一个交易日足够短，每个特征都能保持原有排序。真正能看出差异的是左图，它展示了特征本身在最长一个季度滞后期内的自相关。对每个货币对，只用恰好相隔指定滞后期的交易日估计自相关，再取各货币对的中位数，并对货币对进行自助抽样以估计区间。如果把所有货币对在所有日期的观测混合起来计算相关性，只要各货币对的特征水平不同，相关系数就会偏高，无论单个货币对的特征是否具有持续性。这样读图就能看出哪些列反映市场状态，哪些列提供信号。短窗口 z 分数的自相关在滞后期等于其自身窗口长度时降至零，此时的取值已无法说明一个窗口之前的取值。

# %%
plot_persistence(
    features,
    ["zscore_21d", "zscore_126d", "channel_pos_63d", "vol_gk_63d", "rsi_14d"],
    entity="symbol",
    max_lag=PERSISTENCE_HORIZON,
    decision_dates=features["timestamp"].unique().sort().to_list(),
    title="Every feature survives a session; only the long windows survive a quarter",
    subtitle=f"Median over pairs; rank correlation across consecutive {CYCLE}-session rebalances",
    alt=(
        "Two panels. On the left, autocorrelation against lag out to a quarter. Three-month "
        "Garman-Klass volatility decays slowest and is still near a half at the right edge, the "
        "126-session z-score is around a third, and the 63-session channel position, the "
        "21-session z-score and the 14-day oscillator have all reached zero by then - the short "
        "z-score crossing zero at a lag equal to its own window and staying slightly negative. "
        "The bootstrap ribbons are narrow throughout. On the right, the cross-sectional rank "
        "correlation between consecutive sessions is close to one for all five features, with "
        "volatility highest and the oscillator lowest."
    ),
)

# %% [markdown]
# <a id="g-emit"></a>
#
# ## G. 输出
#
# 写入 Parquet 文件时，还会在同一目录下写入一个小型 JSON 伴随文件。伴随文件记录表中数据的哈希值、行数、键列，以及用同一方法对构建此表所用的价格面板计算的哈希值。哈希按数据值计算，而非按文件字节计算，因此重写 Parquet 文件、调整行序或改变压缩方式都不会改变哈希值，但哪怕只改动一个特征值，哈希值也会变化。这样，任何人只需读取两个文件，就能核实“磁盘上的产物是否就是这段代码生成的产物”，无需重新计算整张表再逐列比较。

# %%
FEATURES_DIR.mkdir(parents=True, exist_ok=True)
record = write_artifact(
    features,
    FEATURES_DIR / "financial.parquet",
    keys=["symbol", "timestamp"],
    written_by="case_studies/fx_pairs/03_financial_features.py",
    inputs={"load_fx_pairs:4h": value_digest(prices)},
)
# 显示文字：已写入 `{display_path(FEATURES_DIR / 'financial.parquet')}`，摘要值为 `{record['digest']}`
print(f"Wrote {display_path(FEATURES_DIR / 'financial.parquet')} under digest {record['digest']}")

# %% [markdown]
# <a id="what-the-matrix-holds-and-what-it-owes"></a>
#
# ## 矩阵包含哪些值，应覆盖哪些键
#
# 对于本阶段刚写入的文件，需要回答两个问题。首先，每列包含哪些值：有多少空值，恰好为零的值占多大比例，极端值离大部分观测值有多远，是否有列取值恒定。某项指标越过阈值时，需要用一句话说明原因，但单凭越过阈值还不能下结论。
#
# 第二个问题靠统计空值无法回答。**覆盖率以标签声明的键为基准，而不是以矩阵碰巧包含的行为基准。** 如果本应输出一百万行，却只输出了一千行，即使矩阵里一个空值也没有，结果仍然有误。单看矩阵无法发现问题，因为缺失的行根本无从计数。某个 `(symbol, timestamp)` 如果有标签却没有对应的特征行，就没有模型能为它评分，而且在任何模型拟合之前，所有模型族就都已失去了这条观测。
#
# 相对于这一基准存在缺口，本身不一定是缺陷，因此矩阵先声明哪些行可以合理缺失。矩阵采用一项空值处理规则，指定每行必须具备的一个特征。得到这个特征所需的历史长度取决于两个窗口之和，而不是单个窗口：`zscore_126d` 使用过去 252 个交易日的窗口对 126 个交易日的收益率作标准化。因此，在两个窗口都有足够数据之前，货币对无需提供特征行。它需要此前 377 个交易日的数据，而不是单看 z 分数窗口得出的 252 个交易日。如果只声明外层窗口，内层窗口带来的缺口就会在所有货币对上被误报为缺陷。下面根据该特征的名称和配置中的窗口计算允许缺失的行数，无需手工输入，并按货币对分别计数。最终验收要核实的是剩余缺口，即货币对自身覆盖时段内缺失、又无法用任何窗口解释的键。

# %%
CARRIER_HORIZON = int(CARRIER.split("_")[1].rstrip("d"))
LEADING_BUDGET = WINDOWS["zscore"] + CARRIER_HORIZON - 1
# 显示文字：起始阶段允许缺失 `{LEADING_BUDGET}` 个交易日 = 计算收益率所需的 `{CARRIER_HORIZON}` 个交易日（用于 `{CARRIER}`）加上将其标准化所需的 `{WINDOWS['zscore']}` 个交易日，再减去两个窗口共用的一行
print(
    f"leading budget {LEADING_BUDGET} sessions = {CARRIER_HORIZON} of return behind {CARRIER} "
    f"plus {WINDOWS['zscore']} standardizing it, less the row they share"
)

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
            LEADING_BUDGET,
            f"the return horizon and standardizing window behind {CARRIER}",
        )
    },
)
render_quality_report(report)

# %% [markdown]
# <a id="sign-off"></a>
#
# ### 验收结论
#
# **矩阵覆盖了标签所声明键的 90.27%，缺失的 7,540 个键全部来自该特征的预热期。** 20 个货币对各自恰好损失 377 个交易日，没有一个损失 378 个交易日。缺失天数的中位数和最大值相同，各货币对之间没有差异需要解读。`zscore_126d` 需要 126 个交易日计算收益率，再用 252 个交易日的窗口将其标准化。这解释了全部缺口。**剩余缺口为零。**
#
# 各货币对的缺失数量一致，使这个数字易于解读。面板中的每个货币对在每个交易日都有报价，因此各货币对的预热期理应相同。如果某个货币对缺失的行数不同，就意味着它的价格历史起步较晚或中途有缺口。这里的货币对都没有这种情况。**有 20 个键有特征行却没有标签**，每个货币对各一个，都出现在最后一个交易日，因为缺少下一交易日的价格，无法计算从当日到下一交易日的收益率。
#
# 90.27% 的含义值得说得更具体些：在包含 3,874 个交易日的面板中，377 个交易日的预热期耗去了十分之一的样本，换来的是建模阶段用于排序的标准化多期限收益率。这是本笔记本做出的设计选择，读者现在可以看到它的代价。
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# - **编写特征代码之前，先声明每个特征需要回看多远。** 配置为每个特征族记录一个回看窗口和一个时滞。预热期断言、时序图和特征登记表都直接读取这些声明值，无需从代码中重新推导，因此实际窗口一旦与声明不符，就会报错，不会悄然通过。
# - **在连续交易的市场中，聚合方式决定了决策时能否获知特征值。** 日频外汇特征之所以在决策时可用，是因为交易日边界与决策采用的是同一个换日时点。因此，B 节用断言检验该边界，而不止于文字说明。
# - **通过重新构建面板来检查是否存在拟合过的变换，不能只靠阅读代码。** 删除较晚日期的数据后重新计算整个面板，再逐值比较，就能发现所有利用全样本估计的变换，包括那些没人想到要标记的变换。
# - **建模之前，先读懂矩阵。** 分布、离散度、冗余和衰减分别限制了特征的用途：没有横截面差异的特征无法用于排序，排序在调仓周期内就已衰减的特征也无法用于按该频率交易。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 矩阵没有套息特征，而套息是这一资产类别中文献记录最充分的效应。构建该特征需要货币对中两种货币的利差，OANDA 现货行情不提供这一数据，因此矩阵无法反映持有头寸本身获得的收益。后续得出的所有结论都只涉及即期汇率的变动。
# - 美元代理指标是对七个货币对的收益率按方向调整符号后取等权平均得到的，并非估计出的因子。它无法反映欧元或日元货币群的情况，而这里的交叉货币对对这些货币群的暴露也同样大。
# - 现货行情中的成交量是单一交易场所的报价跳动次数，而非名义成交金额，因此这里只通过日内振幅加以利用，不将其用作衡量市场参与度的特征。
# - 这里的每个特征都由预先编写的规则定义。`04_model_based_features` 增加了一类本身就是模型输出的特征，其规则由数据估计得出。
